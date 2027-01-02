# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared Shortcut Latent MoE layers for Mistral 5 (routed W4A8 + shared MXFP8 or BF16)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

from .config import MoEConfig
from .mlp import PreparedUngatedMLP, UngatedMLPScratch
from .weights import LatentMoEWeights

_INT64_MIN = tl.constexpr(-(2**63))

from triton.language.extra.cuda import libdevice as _ip652_moe_libdevice


# ip652-stepH-v1-moe
# ip652-stepH-v2-optin
@triton.jit
def _ip652_up_norm_add_kernel(
    z_ptr, w_ptr, nw_ptr, sh_ptr, out_ptr,
    M, eps,
    D: tl.constexpr, H: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    DO_ADD: tl.constexpr,
    GROUP_M: tl.constexpr = 1,
    SCALE_A: tl.constexpr = False,
    O_CS: tl.constexpr = False,
):
    pid = tl.program_id(0)
    num_n = H // BN
    if GROUP_M > 1:
        num_m = M // BM
        num_g = GROUP_M * num_n
        gid = pid // num_g
        first_m = gid * GROUP_M
        gs = min(num_m - first_m, GROUP_M)
        pm = first_m + (pid % gs)
        pn = (pid % num_g) // gs
    else:
        pm = pid // num_n
        pn = pid % num_n
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    var = tl.zeros((BM,), dtype=tl.float32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(z_ptr + rm[:, None] * D + rk[None, :])
        af = a.to(tl.float32)
        var += tl.sum(af * af, axis=1)
        b = tl.load(w_ptr + rn[:, None] * D + rk[None, :])
        nw = tl.load(nw_ptr + rk).to(tl.float32)
        if SCALE_A:
            anw = (af * nw[None, :]).to(tl.bfloat16)
            acc = tl.dot(anw, tl.trans(b), acc)
        else:
            bf = (b.to(tl.float32) * nw[None, :]).to(tl.bfloat16)
            acc = tl.dot(a, tl.trans(bf), acc)
    rstd = _ip652_moe_libdevice.rsqrt(_ip652_moe_libdevice.div_rn(var, tl.full([], D, tl.float32)) + eps)
    y = acc * rstd[:, None]
    if DO_ADD:
        y = y + tl.load(sh_ptr + rm[:, None] * H + rn[None, :], cache_modifier=".cs").to(tl.float32)
    if O_CS:
        tl.store(out_ptr + rm[:, None] * H + rn[None, :], y.to(tl.bfloat16), cache_modifier=".cs")
    else:
        tl.store(out_ptr + rm[:, None] * H + rn[None, :], y.to(tl.bfloat16))

@triton.jit
def _ip652_q_mx_rm_kernel(x_ptr, rstd_ptr, q_ptr, s_ptr, M, D: tl.constexpr, BM: tl.constexpr, HAS_RSTD: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < M
    ng: tl.constexpr = D // 32
    cols = tl.arange(0, 1024)
    cm = cols < D
    xv = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=rm[:, None] & cm[None, :], other=0.0).to(tl.float32)
    if HAS_RSTD:
        rr = tl.load(rstd_ptr + rows, mask=rm, other=0.0).to(tl.float32)
        xv = xv * rr[:, None]
    xs = tl.reshape(xv, (BM, 32, 32))
    amax = tl.max(tl.abs(xs), axis=2)
    smax = _ip652_moe_libdevice.div_rn(amax, 448.0)
    bits = smax.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    rup = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = tl.where(amax == 0.0, 127, tl.minimum(exp + rup.to(tl.int32), 254))
    ib = tl.where(e8m0 == 254, 0x00400000, (254 - e8m0) << 23)
    inv_s = tl.where(amax == 0.0, 0.0, ib.to(tl.float32, bitcast=True))
    qv = tl.maximum(tl.minimum(xs * inv_s[:, :, None], 448.0), -448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(q_ptr + rows[:, None] * D + cols[None, :], tl.reshape(qv, (BM, 1024)), mask=rm[:, None] & cm[None, :])
    g = tl.arange(0, 32)
    tl.store(s_ptr + rows[:, None] * ng + g[None, :], e8m0.to(tl.uint8), mask=rm[:, None] & (g[None, :] < ng))



@triton.jit
def _logit_bias_sigmoid_topk_kernel(
    logits_ptr,
    bias_ptr,
    valid_tokens_ptr,
    selected_logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    rstd_ptr,
    LOGITS_STRIDE: tl.constexpr,
    SELECTED_LOGITS_STRIDE: tl.constexpr,
    TOPK_IDS_STRIDE: tl.constexpr,
    TOPK_WEIGHTS_STRIDE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    ROUTED_SCALE: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    HAS_RSTD: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Normalized sigmoid routing with logit-space load-balancing bias and smallest-ID tie breaking."""
    row = tl.program_id(0).to(tl.int64)
    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOP_K
    if HAS_VALID_TOKENS:
        valid_tokens = tl.load(valid_tokens_ptr).to(tl.int64)
        if row >= valid_tokens:
            tl.store(selected_logits_ptr + row * SELECTED_LOGITS_STRIDE + k_cols, 0.0, mask=k_mask)
            tl.store(topk_ids_ptr + row * TOPK_IDS_STRIDE + k_cols, -1, mask=k_mask)
            tl.store(topk_weights_ptr + row * TOPK_WEIGHTS_STRIDE + k_cols, 0.0, mask=k_mask)
            return

    row_ptr = logits_ptr + row * LOGITS_STRIDE
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    if HAS_RSTD:
        rstd_row = tl.load(rstd_ptr + row).to(tl.float32)
        logits = logits * rstd_row
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    keys = logits + bias
    valid_key = col_mask & (keys == keys)
    safe_keys = tl.where(valid_key, keys, float("-inf"))
    bits = safe_keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(valid_key, packed, _INT64_MIN)

    topk_ids = tl.full((BLOCK_K,), -1, dtype=tl.int32)
    for k in tl.static_range(TOP_K):
        best = tl.max(packed, axis=0)
        best_valid = best != _INT64_MIN
        packed = tl.where(best_valid & (packed == best), _INT64_MIN, packed)
        best_id = tl.where(best_valid, (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32), -1)
        topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    valid_sel = k_mask & (topk_ids >= 0) & (topk_ids < NUM_EXPERTS)
    safe_ids = tl.where(valid_sel, topk_ids, 0)
    sel_logits = tl.load(row_ptr + safe_ids, mask=valid_sel, other=0.0).to(tl.float32)
    if HAS_RSTD:
        sel_logits = sel_logits * rstd_row
    raw_weights = tl.where(valid_sel, tl.sigmoid(sel_logits), 0.0)
    weight_sum = tl.sum(raw_weights, axis=0)
    weights = tl.where(valid_sel & (weight_sum > 0.0), raw_weights / weight_sum * ROUTED_SCALE, 0.0)

    tl.store(selected_logits_ptr + row * SELECTED_LOGITS_STRIDE + k_cols, sel_logits, mask=k_mask)
    tl.store(topk_ids_ptr + row * TOPK_IDS_STRIDE + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK_WEIGHTS_STRIDE + k_cols, weights, mask=k_mask)


class _PreparedLogitBiasRouter:
    """Prepared normalized-sigmoid top-k router selecting by ``logits + correction_bias``.

    Weights are normalized unbiased ``sigmoid(logits) * routed_scaling_factor``;
    padded rows at or beyond ``num_valid_tokens`` receive expert ID ``-1`` and
    zero weights.
    """

    def __init__(
        self,
        logits: torch.Tensor,
        scratch: RouterScratch,
        *,
        routed_scaling_factor: float,
        correction_bias: torch.Tensor,
        num_valid_tokens: torch.Tensor | None = None,
        rstd: torch.Tensor | None = None,
    ) -> None:
        if logits.ndim != 2 or logits.dtype not in (torch.bfloat16, torch.float32) or logits.stride(1) != 1:
            raise ValueError("router logits must be BF16 or FP32 [tokens, experts] with contiguous expert columns")
        tokens, experts = (int(d) for d in logits.shape)
        shape = scratch.ids.shape
        if len(shape) != 2 or shape[0] != tokens or not 0 < shape[1] <= experts <= 1024:
            raise ValueError("router output geometry must match tokens and top_k <= experts <= 1024")
        top_k = int(shape[1])
        for tensor, dtype in (
            (scratch.selected_logits, torch.float32),
            (scratch.ids, torch.int32),
            (scratch.weights, torch.float32),
        ):
            if (
                tensor.shape != shape
                or tensor.dtype != dtype
                or tensor.device != logits.device
                or tensor.stride(1) != 1
            ):
                raise ValueError("router outputs require matched shapes, native dtypes/device, and contiguous columns")
        if (
            correction_bias.ndim != 1
            or int(correction_bias.shape[0]) != experts
            or correction_bias.dtype not in (torch.bfloat16, torch.float32)
            or not correction_bias.is_contiguous()
            or correction_bias.device != logits.device
        ):
            raise ValueError("logit-space router correction_bias must be contiguous 1D BF16/FP32 [experts] on device")
        if num_valid_tokens is not None and (
            num_valid_tokens.numel() != 1
            or num_valid_tokens.dtype not in (torch.int32, torch.int64)
            or num_valid_tokens.device != logits.device
        ):
            raise ValueError("router num_valid_tokens must be a 1-element int32/int64 tensor on the logits device")

        self.logits: torch.Tensor | None = logits
        self.scratch: RouterScratch | None = scratch
        self.device = logits.device
        self.dtype = logits.dtype
        self.shape = tuple(logits.shape)
        self.stride = tuple(logits.stride())
        self.correction_bias = correction_bias
        self._rstd = rstd
        self._has_rstd = rstd is not None
        self._dummy_rstd = torch.ones((1,), dtype=torch.float32, device=logits.device)
        self._has_valid_tokens = num_valid_tokens is not None
        self._valid_tokens_dtype = None if num_valid_tokens is None else num_valid_tokens.dtype
        self._bound_valid_tokens = num_valid_tokens
        self._dummy_valid_tokens = (
            correction_bias.view(torch.int32)[:1]
            if correction_bias.dtype == torch.float32
            else torch.zeros((1,), dtype=torch.int32, device=logits.device)
        )
        self._output_layouts: tuple[tuple[tuple[int, ...], tuple[int, ...], torch.dtype], ...] | None = None

        self._grid = (tokens, 1, 1)
        self._options = dict(
            LOGITS_STRIDE=int(logits.stride(0)),
            SELECTED_LOGITS_STRIDE=int(scratch.selected_logits.stride(0)),
            TOPK_IDS_STRIDE=int(scratch.ids.stride(0)),
            TOPK_WEIGHTS_STRIDE=int(scratch.weights.stride(0)),
            NUM_EXPERTS=experts,
            TOP_K=top_k,
            ROUTED_SCALE=float(routed_scaling_factor),
            HAS_VALID_TOKENS=self._has_valid_tokens,
            HAS_RSTD=self._has_rstd,
            BLOCK_E=triton.next_power_of_2(experts),
            BLOCK_K=max(triton.next_power_of_2(top_k), 2),
            num_warps=4,
        )
        valid_arg = self._dummy_valid_tokens if num_valid_tokens is None else num_valid_tokens
        self._compiled = prepare_triton(
            _logit_bias_sigmoid_topk_kernel,
            (
                logits,
                correction_bias,
                valid_arg,
                scratch.selected_logits,
                scratch.ids,
                scratch.weights,
                self._dummy_rstd if self._rstd is None else self._rstd,
            ),
            self._grid,
            **self._options,
        ).compiled

    def functional(self, *, session: PreparationSession) -> _PreparedLogitBiasRouter:
        """Return route destinations allocated within the traced forward."""
        del session
        if self.scratch is not None:
            self._output_layouts = tuple(
                (tuple(t.shape), tuple(t.stride()), t.dtype)
                for t in (self.scratch.selected_logits, self.scratch.ids, self.scratch.weights)
            )
            self._bound_valid_tokens = None
            self.logits = None
            self.scratch = None
        return self

    def __call__(
        self,
        logits: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> RouterScratch | None:
        if (
            logits.dtype != self.dtype
            or tuple(logits.shape) != self.shape
            or tuple(logits.stride()) != self.stride
            or logits.device != self.device
        ):
            raise ValueError("router logits must preserve the prepared dtype, shape, strides, and device")
        scratch = self.scratch
        if scratch is None:
            assert self._output_layouts is not None
            scratch = RouterScratch(
                *(
                    torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
                    for shape, stride, dtype in self._output_layouts
                )
            )
            if self._has_valid_tokens:
                if num_valid_tokens is None:
                    raise ValueError("functional router requires num_valid_tokens")
                if (
                    num_valid_tokens.numel() != 1
                    or num_valid_tokens.dtype != self._valid_tokens_dtype
                    or num_valid_tokens.device != self.device
                ):
                    raise ValueError("functional router num_valid_tokens must preserve prepared dtype and device")
                valid_arg = num_valid_tokens
            else:
                if num_valid_tokens is not None:
                    raise ValueError("router was prepared without num_valid_tokens")
                valid_arg = self._dummy_valid_tokens
        else:
            if num_valid_tokens is not None and num_valid_tokens is not self._bound_valid_tokens:
                raise ValueError("Runtime num_valid_tokens override requires functional router")
            valid_arg = self._dummy_valid_tokens if self._bound_valid_tokens is None else self._bound_valid_tokens

        launch_triton(
            _logit_bias_sigmoid_topk_kernel,
            self._compiled,
            (
                logits,
                self.correction_bias,
                valid_arg,
                scratch.selected_logits,
                scratch.ids,
                scratch.weights,
                self._dummy_rstd if self._rstd is None else self._rstd,
            ),
            self._grid,
            **self._options,
        )
        if self.scratch is None:
            return scratch
        return None


@dataclass(frozen=True)
class LatentMoEScratch:
    """Caller-owned graph scratch reusable across serialized Shortcut Latent MoE layers."""

    router_logits: torch.Tensor
    routes: RouterScratch
    latent: torch.Tensor
    expert_out: torch.Tensor
    reduced_expert_out: torch.Tensor
    normed_latent: torch.Tensor
    routed_output: torch.Tensor
    shared: UngatedMLPScratch
    reduced_shared_output: torch.Tensor
    tiered_local_ids: torch.Tensor | None = None
    tiered_local_weights: torch.Tensor | None = None
    tiered_prefill_acc: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        tokens: int,
        hidden: int,
        moe: MoEConfig,
        device: torch.device | str,
        *,
        world_size: int = 1,
        routed_buffers=None,
        shared_buffers=None,
        allocate_w2_mx: bool = False,
        allocate_intermediate: bool | None = None,
        allocate_tiered_scratch: bool = False,
        allocate_tiered_prefill_acc: bool = False,
    ) -> LatentMoEScratch:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("LatentMoEScratch token capacity must be a positive integer")
        if world_size <= 0 or moe.shared_intermediate_dim % world_size:
            raise ValueError(
                f"shared_intermediate_dim={moe.shared_intermediate_dim} must be divisible by world_size={world_size}"
            )

        def make_routed(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if routed_buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return routed_buffers.zeros(shape, dtype)

        def make_shared(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            if shared_buffers is None:
                return torch.zeros(shape, dtype=dtype, device=device)
            return shared_buffers.zeros(shape, dtype)

        expert_out = make_routed((tokens, moe.expert_latent_dim), torch.bfloat16)
        reduced_expert_out = (
            expert_out if world_size == 1 else make_routed((tokens, moe.expert_latent_dim), torch.bfloat16)
        )
        shared = UngatedMLPScratch.allocate(
            tokens,
            hidden,
            moe.shared_intermediate_dim // world_size,
            device,
            buffers=shared_buffers,
            allocate_w2_mx=allocate_w2_mx,
            allocate_intermediate=allocate_intermediate,
        )
        reduced_shared_output = shared.output if world_size == 1 else make_shared((tokens, hidden), torch.bfloat16)
        return cls(
            router_logits=make_routed((tokens, moe.num_experts), torch.float32),
            routes=RouterScratch.allocate(
                tokens,
                device,
                experts=moe.num_experts,
                top_k=moe.num_experts_per_tok,
                buffers=routed_buffers,
            ),
            latent=make_routed((tokens, moe.expert_latent_dim), torch.bfloat16),
            expert_out=expert_out,
            reduced_expert_out=reduced_expert_out,
            normed_latent=make_routed((tokens, moe.expert_latent_dim), torch.bfloat16),
            routed_output=make_routed((tokens, hidden), torch.bfloat16),
            shared=shared,
            reduced_shared_output=reduced_shared_output,
            tiered_local_ids=(
                make_routed((tokens, moe.num_experts_per_tok), torch.int32) if allocate_tiered_scratch else None
            ),
            tiered_local_weights=(
                make_routed((tokens, moe.num_experts_per_tok), torch.float32) if allocate_tiered_scratch else None
            ),
            tiered_prefill_acc=(
                make_routed((tokens, moe.expert_latent_dim), torch.float32) if allocate_tiered_prefill_acc else None
            ),
        )

    def rows(self, tokens: int) -> LatentMoEScratch:
        if type(tokens) is not int or not 0 < tokens <= self.router_logits.shape[0]:
            raise ValueError("LatentMoEScratch rows exceed allocated capacity")
        return LatentMoEScratch(
            router_logits=self.router_logits[:tokens],
            routes=self.routes.rows(tokens),
            latent=self.latent[:tokens],
            expert_out=self.expert_out[:tokens],
            reduced_expert_out=self.reduced_expert_out[:tokens],
            normed_latent=self.normed_latent[:tokens],
            routed_output=self.routed_output[:tokens],
            shared=self.shared.rows(tokens),
            reduced_shared_output=self.reduced_shared_output[:tokens],
            tiered_local_ids=None if self.tiered_local_ids is None else self.tiered_local_ids[:tokens],
            tiered_local_weights=None if self.tiered_local_weights is None else self.tiered_local_weights[:tokens],
            tiered_prefill_acc=None if self.tiered_prefill_acc is None else self.tiered_prefill_acc[:tokens],
        )


_IP652_SHARED_LAT_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_shared_ip652_lat(tokens: int, lat_d: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if device.type != "cuda":
        return (
            torch.empty((tokens, lat_d), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((tokens, lat_d // 32), dtype=torch.uint8, device=device),
        )
    key = (device.index or 0, int(tokens), int(lat_d))
    pair = _IP652_SHARED_LAT_CACHE.get(key)
    if pair is None:
        pair = (
            torch.empty((tokens, lat_d), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((tokens, lat_d // 32), dtype=torch.uint8, device=device),
        )
        _IP652_SHARED_LAT_CACHE[key] = pair
    return pair


class PreparedLatentMoE:
    """Prepared Mistral 5 Shortcut Latent MoE with decoupled routed and shared execution.

    With ``shortcut_moe_pos1=True``, the routed branch consumes the pre-mixer
    shortcut wide-residual read and can execute concurrently with the mixer on a
    side stream, while the shared expert consumes the post-mixer FFN read.

    Routed path:
      ``gate [num_experts, dim]`` (FP32 logits) -> normalized sigmoid with
      score-space or logit-space ``router_biases`` (``top_k``, ``routed_scale``);
      ``routed_expert_down_proj [d_lat, dim]`` -> ``b12x.moe.fused_moe`` W4A8
      ``clamped_relu2`` -> TP all-reduce (``d_lat``-wide when TP > 1)
      -> ``routed_expert_norm`` RMSNorm(``d_lat``) -> ``routed_expert_up_proj [dim, d_lat]``.

    Shared path:
      ``PreparedUngatedMLP`` (``shared_intermediate_dim // tp``, MXFP8 or BF16,
      ``clamped_relu2``) -> TP all-reduce (when TP > 1).
    """

    def __init__(
        self,
        weights: LatentMoEWeights,
        moe: MoEConfig,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        scratch: LatentMoEScratch,
        *,
        session: PreparationSession,
        name: str,
        routed_workspace: ScratchArena | torch.Tensor | None,
        shared_workspace: ScratchArena | torch.Tensor | None = None,
        clamp_scale: float = 16.0,
        norm_eps: float = 1e-5,
        num_valid_tokens: torch.Tensor | None = None,
        shared_encoded=None,
        activation_mode: str = "auto",
        reserve_sms: int = 0,
        runtime=None,
        coordinator=None,
        shortcut_rstd: torch.Tensor | None = None,
        shortcut_norm_weight: torch.Tensor | None = None,
    ) -> None:
        if moe.renorm_strategy != "NORMALIZED_SIGMOID":
            raise ValueError(f"Unsupported MoE renorm_strategy: {moe.renorm_strategy!r}")
        if moe.router_bias_space not in ("score", "logit"):
            raise ValueError(
                f"PreparedLatentMoE requires 'score' or 'logit' router bias space, got {moe.router_bias_space!r}"
            )
        if shortcut_source.ndim != 2 or ffn_source.ndim != 2:
            raise ValueError("PreparedLatentMoE sources must be 2D [tokens, dim] tensors")
        if shortcut_source.shape != ffn_source.shape or shortcut_source.dtype != torch.bfloat16:
            raise ValueError("PreparedLatentMoE requires matching BF16 shortcut and FFN sources")
        is_offloaded = bool(getattr(weights.experts, "_is_offloaded_layer_scales", False))
        _is_ws_bank = bool(getattr(weights.experts, "_is_ip652_ws", False))
        if not is_offloaded and not _is_ws_bank and not hasattr(weights.experts, "plan"):
            raise TypeError(
                "PreparedLatentMoE requires b12x-prepared experts (load with prepare_b12x=True) or OffloadedLayerScales"
            )

        self.weights = weights
        self.moe = moe
        self.device = shortcut_source.device
        self.tokens = int(shortcut_source.shape[0])
        self.hidden = int(shortcut_source.shape[1])
        self.scratch = scratch
        self.num_valid_tokens = num_valid_tokens
        shared_ws = routed_workspace if shared_workspace is None else shared_workspace
        has_tp = runtime is not None and getattr(runtime, "world_size", 1) > 1

        if weights.router_biases is not None:
            record_numeric_tensor(weights.router_biases)
        if weights.routed_expert_norm is not None:
            record_numeric_tensor(weights.routed_expert_norm)

        import os as _os_mr0
        _lat_d0 = int(scratch.latent.shape[1])
        self._ip652_fold_sc_rstd = (
            shortcut_rstd is not None
            and shortcut_norm_weight is not None
            and _os_mr0.environ.get("IP652_MOE_EXT_ROUTE") == "1"
            and not is_offloaded
            and self.tokens >= 1024
            and _lat_d0 == 768
            and self.device.type == "cuda"
            and moe.router_bias_space == "logit"
            and weights.router_biases is not None
        )
        self._ip652_sc_rstd = shortcut_rstd if self._ip652_fold_sc_rstd else None
        self._ip652_dummy_rstd = torch.ones((1,), dtype=torch.float32, device=self.device)
        if self._ip652_fold_sc_rstd:
            _nw_f = shortcut_norm_weight.float().unsqueeze(0)
            self._ip652_gate_w_nw2 = (weights.gate.float() * _nw_f).to(weights.gate.dtype).contiguous()
            self._ip652_down_w_nw2 = (weights.routed_expert_down_proj.float() * _nw_f).to(weights.routed_expert_down_proj.dtype).contiguous()
            _gate_w = self._ip652_gate_w_nw2
            _down_w = self._ip652_down_w_nw2
        else:
            self._ip652_gate_w_nw2 = None
            self._ip652_down_w_nw2 = None
            _gate_w = weights.gate
            _down_w = weights.routed_expert_down_proj
        self.proj_gate = UnquantizedProjection(
            shortcut_source,
            _gate_w,
            scratch.router_logits,
            session=session,
            name=f"{name}.gate",
        )
        if moe.router_bias_space == "logit" and weights.router_biases is not None:
            self.router: PreparedRouter | _PreparedLogitBiasRouter = _PreparedLogitBiasRouter(
                scratch.router_logits,
                scratch.routes,
                routed_scaling_factor=float(moe.routed_scale),
                correction_bias=weights.router_biases,
                num_valid_tokens=num_valid_tokens,
                rstd=self._ip652_sc_rstd,
            )
        else:
            self.router = PreparedRouter(
                scratch.router_logits,
                scratch.routes,
                session=session,
                name=f"{name}.router",
                score_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=float(moe.routed_scale),
                correction_bias=weights.router_biases,
                num_valid_tokens=num_valid_tokens,
            )
        self.proj_down = UnquantizedProjection(
            shortcut_source,
            _down_w,
            scratch.latent,
            session=session,
            name=f"{name}.routed_down",
        )
        tiered_kwargs = (
            {
                "local_ids": scratch.tiered_local_ids,
                "local_weights": scratch.tiered_local_weights,
            }
            if is_offloaded
            else {}
        )
        import os as _os_mr
        _lat_d = int(scratch.latent.shape[1])
        # ip652-w4a8-ws-v2-moe
        self._is_ip652_ws = bool(getattr(weights.experts, "_is_ip652_ws", False))
        self._ip652_moe_ext_route = (
            _os_mr.environ.get("IP652_MOE_EXT_ROUTE") == "1"
            and not is_offloaded
            and self.tokens >= 1024
            and _lat_d == 768
            and self.device.type == "cuda"
        )
        if self._is_ip652_ws:
            if is_offloaded or has_tp or _lat_d != 768 or self.device.type != "cuda":
                raise ValueError("IP652WSBank requires TP=1, on-device CUDA, latent_dim=768")
        if self._ip652_moe_ext_route or self._is_ip652_ws:
            self._ip652_lat_q, self._ip652_lat_s = _get_shared_ip652_lat(self.tokens, _lat_d, self.device)
            self._ip652_q_grid = (triton.cdiv(self.tokens, 8), 1, 1)
            self._ip652_q_opts = dict(D=_lat_d, BM=8, num_warps=8, HAS_RSTD=self._ip652_fold_sc_rstd)
            self._ip652_q_compiled = prepare_triton(
                _ip652_q_mx_rm_kernel,
                (
                    scratch.latent,
                    self._ip652_dummy_rstd if self._ip652_sc_rstd is None else self._ip652_sc_rstd,
                    self._ip652_lat_q,
                    self._ip652_lat_s,
                    self.tokens,
                ),
                self._ip652_q_grid,
                **self._ip652_q_opts,
            ).compiled
        if self._is_ip652_ws:
            from ._ip652_w4a8_ws import IP652WSRoutedExperts
            self.experts = IP652WSRoutedExperts(
                self._ip652_lat_q,
                self._ip652_lat_s,
                weights.experts,
                scratch.routes.ids,
                scratch.routes.weights,
                scratch.expert_out,
                num_valid_tokens=num_valid_tokens,
                device=self.device,
            )
        elif self._ip652_moe_ext_route:
            self.experts = PreparedRoutedExperts(
                self._ip652_lat_q,
                weights.experts,
                scratch.routes.ids,
                scratch.routes.weights,
                scratch.expert_out,
                session=session,
                name=f"{name}.experts",
                workspace=routed_workspace,
                reserve_sms=reserve_sms,
                a_scales=self._ip652_lat_s,
                **tiered_kwargs,
            )
        else:
            self._ip652_lat_q = None
            self._ip652_lat_s = None
            self._ip652_q_compiled = None
            self.experts = PreparedRoutedExperts(
                scratch.latent,
                weights.experts,
                scratch.routes.ids,
                scratch.routes.weights,
                scratch.expert_out,
                session=session,
                name=f"{name}.experts",
                workspace=routed_workspace,
                reserve_sms=reserve_sms,
                **tiered_kwargs,
            )
        self._is_tiered_experts = bool(getattr(self.experts, "_is_tiered_routed_experts", False))
        import os as _os_ua
        _h_ua = int(weights.routed_expert_up_proj.shape[0])
        _d_ua = int(weights.routed_expert_up_proj.shape[1])
        self._ip652_fuse_up_add = (
            _os_ua.environ.get("IP652_FUSE_UP_ADD") == "1"
            and not has_tp
            and moe.expert_latent_rms_norm
            and weights.routed_expert_norm is not None
            and weights.routed_expert_up_proj.dtype == torch.bfloat16
            and self.tokens % 128 == 0
            and _h_ua % 256 == 0
            and _d_ua % 32 == 0
            and self.device.type == "cuda"
        )
        self._ip652_ua_eps = float(norm_eps)
        self._ip652_ua_grid = ((self.tokens // 128) * (_h_ua // 256), 1, 1)
        self._ip652_ua_opts = (
            dict(D=_d_ua, H=_h_ua, BM=128, BN=256, BK=32, DO_ADD=True, GROUP_M=6, SCALE_A=True, O_CS=True, num_warps=8, num_stages=4)
            if _os_ua.environ.get("IP652_UP_ADD_V2", "0").strip() == "1"
            else dict(D=_d_ua, H=_h_ua, BM=128, BN=256, BK=32, DO_ADD=True, num_warps=8, num_stages=3)
        )
        self._ip652_ua_compiled = (
            prepare_triton(
                _ip652_up_norm_add_kernel,
                (scratch.reduced_expert_out, weights.routed_expert_up_proj, weights.routed_expert_norm, scratch.reduced_shared_output, scratch.reduced_shared_output, self.tokens, self._ip652_ua_eps),
                self._ip652_ua_grid,
                **self._ip652_ua_opts,
            ).compiled
            if self._ip652_fuse_up_add
            else None
        )
        self.routed_all_reduce = (
            PreparedAllReduce(
                scratch.expert_out,
                scratch.reduced_expert_out,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.routed_all_reduce",
            )
            if has_tp
            else None
        )
        self.routed_norm = (
            PreparedTorchRMSNorm(
                scratch.reduced_expert_out,
                weights.routed_expert_norm,
                scratch.normed_latent,
                eps=norm_eps,
                session=session,
                name=f"{name}.routed_norm",
            )
            if moe.expert_latent_rms_norm
            else None
        )
        up_source = scratch.normed_latent if self.routed_norm is not None else scratch.reduced_expert_out
        self.proj_up = UnquantizedProjection(
            up_source,
            weights.routed_expert_up_proj,
            scratch.routed_output,
            session=session,
            name=f"{name}.routed_up",
        )

        self.shared_mlp = PreparedUngatedMLP(
            ffn_source,
            weights.shared_experts.w1,
            weights.shared_experts.w2,
            scratch.shared.projected,
            scratch.shared.intermediate,
            scratch.shared.output,
            session=session,
            name=f"{name}.shared",
            workspace=shared_ws,
            clamp_scale=clamp_scale,
            activation_mode=activation_mode,
            encoded=shared_encoded,
            w2_mx=scratch.shared.w2_mx,
        )
        self.shared_all_reduce = (
            PreparedAllReduce(
                scratch.shared.output,
                scratch.reduced_shared_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.shared_all_reduce",
            )
            if has_tp
            else None
        )
        self._routed_functional = False
        self._shared_functional = False

    @property
    def has_routed_collective(self) -> bool:
        return self.routed_all_reduce is not None

    def functional(
        self,
        *,
        session: PreparationSession,
        routed: bool = True,
        shared: bool = True,
    ) -> PreparedLatentMoE:
        """Convert routed and/or shared subgraphs to functional invocation-local storage."""
        if routed and not self._routed_functional:
            self._routed_functional = True
            self.proj_gate.functional(session=session)
            self.router.functional(session=session)
            self.proj_down.functional(session=session)
            self.experts.functional(session=session)
            if self.routed_all_reduce is not None:
                self.routed_all_reduce.functional(session=session)
            if self.routed_norm is not None:
                self.routed_norm.functional(session=session)
            self.proj_up.functional(session=session)
        if shared and not self._shared_functional:
            self._shared_functional = True
            self.shared_mlp.functional(session=session)
            if self.shared_all_reduce is not None:
                self.shared_all_reduce.functional(session=session)
        if self._routed_functional and self._shared_functional:
            self.scratch = None
        return self

    def run_routed_local(
        self,
        shortcut_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute rank-local routed MoE up to latent reduction (zero collectives)."""
        if self._routed_functional:
            logits = self.proj_gate(shortcut_source)
            valid = self.num_valid_tokens if num_valid_tokens is None else num_valid_tokens
            routes = self.router(logits, num_valid_tokens=valid)
            if self._is_tiered_experts:
                if self.experts.can_split_demand:
                    local_ids, local_weights = self.experts.launch_demand(
                        routes.ids, routes.weights, num_valid_tokens=valid
                    )
                    latent = self.proj_down(shortcut_source)
                    local = self.experts.finish_staged(latent, local_ids, local_weights)
                else:
                    latent = self.proj_down(shortcut_source)
                    local = self.experts(latent, routes.ids, routes.weights, num_valid_tokens=valid)
                if output is not None and output is not local:
                    output.copy_(local)
                    return output
                return local
            latent = self.proj_down(shortcut_source)
            return self.experts(latent, routes.ids, routes.weights, output=output)

        if num_valid_tokens is not None and num_valid_tokens is not self.num_valid_tokens:
            raise ValueError("Runtime num_valid_tokens override requires functional routed MoE")
        logits = self.proj_gate(shortcut_source)
        self.router(logits)
        if self._is_tiered_experts:
            assert self.scratch is not None
            valid = self.num_valid_tokens
            if self.experts.can_split_demand:
                # Exact pre-mixer demand fetch launched before proj_down overlaps PCIe H2D DMA
                # with latent down-projection as well as the concurrent main-stream mixer.
                local_ids, local_weights = self.experts.launch_demand(
                    self.scratch.routes.ids,
                    self.scratch.routes.weights,
                    num_valid_tokens=valid,
                )
                latent = self.proj_down(shortcut_source)
                local = self.experts.finish_staged(latent, local_ids, local_weights)
            else:
                latent = self.proj_down(shortcut_source)
                local = self.experts(
                    latent,
                    self.scratch.routes.ids,
                    self.scratch.routes.weights,
                    num_valid_tokens=valid,
                    prefill_acc=self.scratch.tiered_prefill_acc,
                )
        else:
            self.proj_down(shortcut_source)
            if self._ip652_moe_ext_route or self._is_ip652_ws:
                assert self.scratch is not None and self._ip652_lat_q is not None and self._ip652_lat_s is not None
                launch_triton(
                    _ip652_q_mx_rm_kernel,
                    self._ip652_q_compiled,
                    (
                        self.scratch.latent,
                        self._ip652_dummy_rstd if self._ip652_sc_rstd is None else self._ip652_sc_rstd,
                        self._ip652_lat_q,
                        self._ip652_lat_s,
                        self.tokens,
                    ),
                    self._ip652_q_grid,
                    **self._ip652_q_opts,
                )
            local = self.experts()
        if output is not None and output is not local:
            output.copy_(local)
            return output
        return local

    def finish_routed_add(self, local_latent: torch.Tensor, shared_out: torch.Tensor) -> torch.Tensor:
        assert self._ip652_ua_compiled is not None and self.weights.routed_expert_norm is not None
        launch_triton(
            _ip652_up_norm_add_kernel,
            self._ip652_ua_compiled,
            (local_latent, self.weights.routed_expert_up_proj, self.weights.routed_expert_norm, shared_out, shared_out, self.tokens, self._ip652_ua_eps),
            self._ip652_ua_grid,
            **self._ip652_ua_opts,
        )
        return shared_out

    def finish_routed(
        self,
        local_latent: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """All-reduce (if TP > 1), normalize, and up-project routed latent outputs."""
        reduced = local_latent if self.routed_all_reduce is None else self.routed_all_reduce(local_latent)
        normed = reduced if self.routed_norm is None else self.routed_norm(reduced)
        return self.proj_up(normed) if output is None else self.proj_up(normed, output=output)

    def run_routed(
        self,
        shortcut_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the full routed branch (router -> latent down -> experts -> norm -> up)."""
        local = self.run_routed_local(shortcut_source, num_valid_tokens=num_valid_tokens)
        return self.finish_routed(local, output=output)

    def run_shared(
        self,
        ffn_source: torch.Tensor,
        *,
        encoded_bases=None,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute the post-mixer shared expert MLP and optional TP all-reduce."""
        if self.shared_all_reduce is None:
            return self.shared_mlp(ffn_source, encoded_bases=encoded_bases, output=output)
        local = self.shared_mlp(ffn_source, encoded_bases=encoded_bases)
        reduced = self.shared_all_reduce(local)
        if output is not None and output is not reduced:
            output.copy_(reduced)
            return output
        return reduced

    def __call__(
        self,
        shortcut_source: torch.Tensor,
        ffn_source: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        shared_encoded_bases=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run both routed and shared branches serially and return ``(routed_out, shared_out)``."""
        routed = self.run_routed(shortcut_source, num_valid_tokens=num_valid_tokens)
        shared = self.run_shared(ffn_source, encoded_bases=shared_encoded_bases)
        return routed, shared


__all__ = [
    "LatentMoEScratch",
    "PreparedLatentMoE",
]
