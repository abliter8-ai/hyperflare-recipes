# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused Triton wide-residual stream kernels for Mistral 5.

Implements Mistral 5's 3-stream static-logit wide residual architecture
(``num_residuals=3``, ``wide_embedding=False``, ``max_forget=0.1``) with
single-pass stream updates, dual pre-mixer/shortcut reads with RMSNorm, and
optional fused MXFP8 activation emission in b12x's canonical dense MMA scale
layout.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, prepare_triton


@dataclass(frozen=True)
class MXFP8Activation:
    """MXFP8 activation planes matching ``b12x.quantization.mxfp8.dense_rows_from_bases``."""

    values: torch.Tensor
    scale_rows: torch.Tensor
    scale_mma: torch.Tensor

    @property
    def bases(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.values, self.scale_rows, self.scale_mma)

    def as_mxfp8_rows(self):
        from b12x.quantization import mxfp8

        return mxfp8.dense_rows_from_bases(self.values, self.scale_rows, self.scale_mma)

    def rows(self, tokens: int) -> MXFP8Activation:
        if type(tokens) is not int or not 0 < tokens <= self.values.shape[0]:
            raise ValueError("MXFP8Activation rows exceed allocated capacity")
        from b12x.quantization import mxfp8

        hidden = int(self.values.shape[1])
        v_shape, r_shape, m_shape = mxfp8.dense_rows_storage_shapes(tokens, hidden)
        v_n = 1
        for d in v_shape:
            v_n *= d
        r_n = 1
        for d in r_shape:
            r_n *= d
        m_n = 1
        for d in m_shape:
            m_n *= d
        return MXFP8Activation(
            values=self.values.view(-1)[:v_n].view(v_shape),
            scale_rows=self.scale_rows.view(-1)[:r_n].view(r_shape),
            scale_mma=self.scale_mma.view(-1)[:m_n].view(m_shape),
        )


_IP652_SHARED_MX_CACHE: dict[tuple[int, str, int, int], MXFP8Activation] = {}


def get_shared_mxfp8_activation(
    tag: str,
    tokens: int,
    hidden: int,
    device: torch.device | str,
) -> MXFP8Activation:
    """Return a reusable MXFP8Activation buffer shared across sequential layers of the same shape."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return allocate_mxfp8_activation(tokens, hidden, dev)
    key = (dev.index or 0, str(tag), int(tokens), int(hidden))
    buf = _IP652_SHARED_MX_CACHE.get(key)
    if buf is None:
        buf = allocate_mxfp8_activation(tokens, hidden, dev)
        _IP652_SHARED_MX_CACHE[key] = buf
    return buf


def allocate_mxfp8_activation(
    tokens: int,
    hidden: int,
    device: torch.device | str,
    *,
    allocator=None,
    scale_mma_allocator=None,
) -> MXFP8Activation:
    """Allocate contiguous MXFP8 activation buffers compatible with ``QuantizedProjection``.

    Zero-initializes ``scale_mma`` when ``tokens`` is not 128-aligned so padded M-tail
    rows cannot contain reclaimed UE8M0 NaN (0xFF) bytes.
    """
    from b12x.quantization import mxfp8

    n_tokens = int(tokens)
    values_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(n_tokens, int(hidden))
    make = (lambda shape, dtype: torch.empty(shape, dtype=dtype, device=device)) if allocator is None else allocator
    make_scale_mma = make if scale_mma_allocator is None else scale_mma_allocator
    scale_mma = make_scale_mma(mma_shape, torch.uint8)
    if n_tokens % 128 != 0 and scale_mma.device.type != "meta":
        scale_mma.zero_()
    return MXFP8Activation(
        values=make(values_shape, torch.float8_e4m3fn),
        scale_rows=make(row_shape, torch.uint8),
        scale_mma=scale_mma,
    )


def should_emit_fused_mxfp8(
    tokens: int,
    *,
    activation_mode: str,
    session=None,
    device: torch.device | str | None = None,
) -> bool:
    """Return whether dense MXFP8 producers should fuse MXFP8 activation quantization.

    In ``auto`` mode on SM120/SM121, ``b12x`` selects single-launch BF16-activation
    A16 kernels below ``SWIGLU_QUANT_MIN_AUTO_ROWS`` (29) without quantizing activations.
    Gating fused MXFP8 emission to ``tokens >= SWIGLU_QUANT_MIN_AUTO_ROWS`` (or explicit
    quantized activations via ``activation_mode="quantized"`` or
    ``session.native_dense_activations``) preserves the A16 path at small batch sizes
    and avoids padded 128-row scale stores.
    """
    from hyperflare_recipes.components.dense_epilogues import uses_quantized_dense_activation

    if activation_mode not in ("auto", "a16", "quantized"):
        raise ValueError(f"Unsupported activation_mode: {activation_mode!r}")
    return uses_quantized_dense_activation(
        tokens,
        activation_mode=activation_mode,
        session=session,
        device=device,
    )


@triton.jit
def _expand_embedding_kernel(
    x_ptr,
    out_ptr,
    x_row_stride,
    out_row_stride,
    out_stream_stride,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0)
    base = out_ptr + row * out_row_stride
    for s in tl.static_range(NUM_STREAMS):
        tl.store(base + s * out_stream_stride + cols, x, mask=mask)


@triton.jit
def _write_stream_kernel(
    streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    out_ptr,
    streams_row_stride,
    streams_stream_stride,
    update_row_stride,
    extra_update_row_stride,
    out_row_stride,
    out_stream_stride,
    max_forget,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    update = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if EXTRA_UPDATE:
        update += tl.load(
            extra_update_ptr + row * extra_update_row_stride + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    in_base = streams_ptr + row * streams_row_stride
    out_base = out_ptr + row * out_row_stride
    for s in tl.static_range(NUM_STREAMS):
        r = tl.load(in_base + s * streams_stream_stride + cols, mask=mask, other=0.0)
        w_logit = tl.load(write_logit_ptr + s).to(tl.float32)
        ret_logit = tl.load(retention_logit_ptr + s).to(tl.float32)
        write = tl.sigmoid(w_logit) * 2.0
        retention = tl.fma(tl.sigmoid(-ret_logit), -max_forget, 1.0)
        updated = tl.fma(update, write, r.to(tl.float32) * retention).to(r.dtype)
        tl.store(out_base + s * out_stream_stride + cols, updated, mask=mask)


@triton.jit
def _store_padded_mxfp8_row(
    scale_mma_ptr,
    row,
    K_TILES: tl.constexpr,
    SF_GROUPS: tl.constexpr,
):
    groups = tl.arange(0, SF_GROUPS)
    group_mask = groups < (K_TILES * 4)
    sf_offs = (
        (row // 128) * (K_TILES * 512)
        + (groups // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (groups % 4)
    )
    pad_u8 = tl.full((SF_GROUPS,), 127, dtype=tl.uint8)
    tl.store(scale_mma_ptr + sf_offs, pad_u8, mask=group_mask)


@triton.jit
def _rms_norm_and_store(
    mix,
    weight_ptr,
    out_ptr,
    q_ptr,
    scale_rows_ptr,
    scale_mma_ptr,
    row,
    cols,
    mask,
    out_row_stride,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_TILES: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    # Round stream mixture to weight dtype before RMSNorm to match norm(read(streams)).
    x = mix.to(w.dtype).to(tl.float32)
    variance = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32))
    out = (x * libdevice.rsqrt(variance + eps) * w.to(tl.float32)).to(w.dtype)
    if STORE_NORMED:
        tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)
    if QUANTIZE:
        num_groups: tl.constexpr = BLOCK_SIZE // 32
        groups = tl.arange(0, num_groups)
        offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        y = tl.reshape(out.to(tl.float32), (num_groups, 32))
        amax = tl.max(tl.abs(y), axis=1)
        scaled_max = libdevice.div_rn(amax, 448.0)
        bits = scaled_max.to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.where(amax == 0.0, 127, tl.minimum(exponent + round_up.to(tl.int32), 254))
        inv_bits = tl.where(e8m0 == 254, 0x00400000, (254 - e8m0) << 23)
        inv_scale = tl.where(amax == 0.0, 0.0, inv_bits.to(tl.float32, bitcast=True))
        q = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            q_ptr + row * HIDDEN_SIZE + offs,
            q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            mask=offs < HIDDEN_SIZE,
        )
        sf_k: tl.constexpr = HIDDEN_SIZE // 32
        e8m0_u8 = tl.where(groups < sf_k, e8m0, 127).to(tl.uint8)
        tl.store(scale_rows_ptr + row * sf_k + groups, e8m0_u8, mask=groups < sf_k)
        sf_offs = (
            (row // 128) * (K_TILES * 512)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (groups % 4)
        )
        tl.store(scale_mma_ptr + sf_offs, e8m0_u8, mask=groups < (K_TILES * 4))


@triton.jit(do_not_specialize=["num_tokens"])
def _wide_write_read_rms_norm_kernel(
    streams_ptr,
    read_logit1_ptr,
    weight1_ptr,
    out1_ptr,
    q1_ptr,
    scale_rows1_ptr,
    scale_mma1_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    q2_ptr,
    scale_rows2_ptr,
    scale_mma2_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    new_streams_ptr,
    prev_update_ptr,
    prev_write_logit_ptr,
    prev_retention_logit_ptr,
    num_tokens,
    streams_row_stride,
    streams_stream_stride,
    new_streams_row_stride,
    new_streams_stream_stride,
    out1_row_stride,
    out2_row_stride,
    update_row_stride,
    extra_update_row_stride,
    prev_update_row_stride,
    eps1,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_TILES: tl.constexpr,
    STORE_NORMED1: tl.constexpr,
    QUANTIZE1: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    QUANTIZE2: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    STORE_STREAMS: tl.constexpr = True,
    PREV_WRITE: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        if QUANTIZE1:
            _store_padded_mxfp8_row(scale_mma1_ptr, row, K_TILES, BLOCK_SIZE // 32)
        if QUANTIZE2:
            _store_padded_mxfp8_row(scale_mma2_ptr, row, K_TILES, BLOCK_SIZE // 32)
        return

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    in_base = streams_ptr + row * streams_row_stride
    out_base = new_streams_ptr + row * new_streams_row_stride

    if PREV_WRITE:
        prev_update = tl.load(prev_update_ptr + row * prev_update_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if WRITE:
        update = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        if EXTRA_UPDATE:
            update += tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)

    mix1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(in_base + s * streams_stream_stride + cols, mask=mask, other=0.0)
        if PREV_WRITE:
            pw_logit = tl.load(prev_write_logit_ptr + s).to(tl.float32)
            pret_logit = tl.load(prev_retention_logit_ptr + s).to(tl.float32)
            pwrite = tl.sigmoid(pw_logit) * 2.0
            pret = tl.fma(tl.sigmoid(-pret_logit), -max_forget, 1.0)
            x = tl.fma(prev_update, pwrite, x.to(tl.float32) * pret).to(x.dtype)
        if WRITE:
            w_logit = tl.load(write_logit_ptr + s).to(tl.float32)
            ret_logit = tl.load(retention_logit_ptr + s).to(tl.float32)
            write = tl.sigmoid(w_logit) * 2.0
            retention = tl.fma(tl.sigmoid(-ret_logit), -max_forget, 1.0)
            x = tl.fma(update, write, x.to(tl.float32) * retention).to(x.dtype)
            if STORE_STREAMS:
                tl.store(out_base + s * new_streams_stream_stride + cols, x, mask=mask)
        logit1 = tl.load(read_logit1_ptr + s).to(tl.float32)
        factor1 = libdevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit1))
        mix1 = tl.fma(factor1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = libdevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit2))
            mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)

    _rms_norm_and_store(
        mix1,
        weight1_ptr,
        out1_ptr,
        q1_ptr,
        scale_rows1_ptr,
        scale_mma1_ptr,
        row,
        cols,
        mask,
        out1_row_stride,
        eps1,
        HIDDEN_SIZE,
        BLOCK_SIZE,
        K_TILES,
        STORE_NORMED1,
        QUANTIZE1,
    )
    if READ2:
        _rms_norm_and_store(
            mix2,
            weight2_ptr,
            out2_ptr,
            q2_ptr,
            scale_rows2_ptr,
            scale_mma2_ptr,
            row,
            cols,
            mask,
            out2_row_stride,
            eps2,
            HIDDEN_SIZE,
            BLOCK_SIZE,
            K_TILES,
            STORE_NORMED2,
            QUANTIZE2,
        )


def _validate_streams(streams: torch.Tensor) -> tuple[int, int, int, int, int]:
    """Validate ``[T, S, H]`` residual streams and return ``(T, S, H, row_stride, stream_stride)``."""
    if streams.ndim != 3:
        raise ValueError(f"Wide residual streams must have shape [T, S, H], got {tuple(streams.shape)}")
    if streams.stride(2) != 1:
        raise ValueError(f"Wide residual streams must be contiguous in hidden dim, got stride {streams.stride()}")
    tokens, num_streams, hidden = (int(d) for d in streams.shape)
    return tokens, num_streams, hidden, int(streams.stride(0)), int(streams.stride(1))


def _num_warps_for_block(block_size: int, tokens: int = 1) -> int:
    if block_size >= 4096 and tokens >= 1024:
        return 32
    return min(max(block_size // 256, 4), 16)


def expand_embedding(
    x: torch.Tensor,
    num_streams: int = 3,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Broadcast token embeddings ``[T, H]`` into ``[T, num_streams, H]`` residual streams."""
    if x.ndim != 2 or x.stride(1) != 1:
        raise ValueError(f"expand_embedding requires [T, H] row-contiguous input, got {tuple(x.shape)} stride={x.stride()}")
    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    if out is None:
        out = torch.empty((tokens, num_streams, hidden), dtype=x.dtype, device=x.device)
    else:
        if out.shape != (tokens, num_streams, hidden) or out.dtype != x.dtype or out.device != x.device or out.stride(2) != 1:
            raise ValueError("expand_embedding output must match [T, num_streams, H], dtype, device, and unit last stride")
    if tokens == 0:
        return out
    if not x.is_cuda:
        out.copy_(x.unsqueeze(1).expand(tokens, num_streams, hidden))
        return out
    block_size = triton.next_power_of_2(hidden)
    grid = (tokens, 1, 1)
    options = dict(
        HIDDEN_SIZE=hidden,
        NUM_STREAMS=num_streams,
        BLOCK_SIZE=block_size,
        num_warps=_num_warps_for_block(block_size, tokens),
    )
    args = (x, out, x.stride(0), out.stride(0), out.stride(1))
    if torch.compiler.is_compiling():
        launch_triton(_expand_embedding_kernel, None, args, grid, **options)
    else:
        _expand_embedding_kernel[grid](*args, **options)
    return out


def write_stream(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    *,
    max_forget: float = 0.1,
    extra_update: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update wide residual streams: ``R_s <- (1 - max_forget * sigmoid(-rho_s)) * R_s + 2 * sigmoid(w_s) * u``."""
    tokens, num_streams, hidden, row_stride, stream_stride = _validate_streams(streams)
    if update.shape != (tokens, hidden) or update.stride(1) != 1:
        raise ValueError(f"update must have shape {(tokens, hidden)} with stride(-1)==1, got {tuple(update.shape)}")
    if extra_update is not None and (extra_update.shape != (tokens, hidden) or extra_update.stride(1) != 1):
        raise ValueError(f"extra_update must have shape {(tokens, hidden)} with stride(-1)==1")
    if write_logit.shape != (num_streams,) or retention_logit.shape != (num_streams,):
        raise ValueError(f"write_logit and retention_logit must have shape {(num_streams,)}")
    if out is None:
        out = torch.empty((tokens, num_streams, hidden), dtype=streams.dtype, device=streams.device)
    else:
        if out.shape != streams.shape or out.dtype != streams.dtype or out.device != streams.device or out.stride(2) != 1:
            raise ValueError("write_stream output must match streams geometry, dtype, device, and unit last stride")
    if tokens == 0:
        return out
    if not streams.is_cuda:
        u = update.float()
        if extra_update is not None:
            u = u + extra_update.float()
        write = (2.0 * torch.sigmoid(write_logit.float())).view(1, num_streams, 1)
        retention = (1.0 - float(max_forget) * torch.sigmoid(-retention_logit.float())).view(1, num_streams, 1)
        out.copy_((streams.float() * retention + u.unsqueeze(1) * write).to(streams.dtype))
        return out

    block_size = triton.next_power_of_2(hidden)
    grid = (tokens, 1, 1)
    options = dict(
        HIDDEN_SIZE=hidden,
        NUM_STREAMS=num_streams,
        BLOCK_SIZE=block_size,
        EXTRA_UPDATE=extra_update is not None,
        num_warps=_num_warps_for_block(block_size, tokens),
        enable_fp_fusion=False,
    )
    args = (
        streams,
        update,
        update if extra_update is None else extra_update,
        write_logit.contiguous(),
        retention_logit.contiguous(),
        out,
        row_stride,
        stream_stride,
        update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        out.stride(0),
        out.stride(1),
        float(max_forget),
    )
    if torch.compiler.is_compiling():
        launch_triton(_write_stream_kernel, None, args, grid, **options)
    else:
        _write_stream_kernel[grid](*args, **options)
    return out


def _launch_fused_wide(
    streams: torch.Tensor,
    read_logit_1: torch.Tensor,
    norm_weight_1: torch.Tensor,
    *,
    eps_1: float = 1e-5,
    store_normed_1: bool = True,
    emit_mxfp8_1: bool = False,
    out_1: torch.Tensor | None = None,
    mxfp8_out_1: MXFP8Activation | None = None,
    read_logit_2: torch.Tensor | None = None,
    norm_weight_2: torch.Tensor | None = None,
    eps_2: float = 1e-5,
    store_normed_2: bool = True,
    emit_mxfp8_2: bool = False,
    out_2: torch.Tensor | None = None,
    mxfp8_out_2: MXFP8Activation | None = None,
    update: torch.Tensor | None = None,
    extra_update: torch.Tensor | None = None,
    write_logit: torch.Tensor | None = None,
    retention_logit: torch.Tensor | None = None,
    max_forget: float = 0.1,
    out_streams: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    MXFP8Activation | None,
    torch.Tensor | None,
    MXFP8Activation | None,
]:
    tokens, num_streams, hidden, row_stride, stream_stride = _validate_streams(streams)
    write = update is not None
    read2 = read_logit_2 is not None
    if read2 and norm_weight_2 is None:
        raise ValueError("read_logit_2 requires norm_weight_2")
    if write and (write_logit is None or retention_logit is None):
        raise ValueError("write requires write_logit and retention_logit")
    if norm_weight_1.shape != (hidden,) or not norm_weight_1.is_contiguous():
        raise ValueError(f"norm_weight_1 must be contiguous with shape {(hidden,)}")
    if read_logit_1.shape != (num_streams,):
        raise ValueError(f"read_logit_1 must have shape {(num_streams,)}")
    if read2:
        assert norm_weight_2 is not None
        if norm_weight_2.shape != (hidden,) or not norm_weight_2.is_contiguous():
            raise ValueError(f"norm_weight_2 must be contiguous with shape {(hidden,)}")
        if read_logit_2.shape != (num_streams,):
            raise ValueError(f"read_logit_2 must have shape {(num_streams,)}")
    if (emit_mxfp8_1 or (read2 and emit_mxfp8_2)) and hidden % 32 != 0:
        raise ValueError(f"MXFP8 emission requires hidden divisible by 32, got {hidden}")
    if (emit_mxfp8_1 or (read2 and emit_mxfp8_2)) and norm_weight_1.dtype != torch.bfloat16:
        raise ValueError("MXFP8 emission requires BF16 norm weights")

    new_streams = streams
    if write:
        assert update is not None
        if update.shape != (tokens, hidden) or update.stride(1) != 1:
            raise ValueError(f"update must have shape {(tokens, hidden)} with stride(-1)==1")
        if extra_update is not None and (extra_update.shape != (tokens, hidden) or extra_update.stride(1) != 1):
            raise ValueError(f"extra_update must have shape {(tokens, hidden)} with stride(-1)==1")
        new_streams = (
            torch.empty((tokens, num_streams, hidden), dtype=streams.dtype, device=streams.device)
            if out_streams is None
            else out_streams
        )

    res_out_1: torch.Tensor | None = None
    if store_normed_1:
        res_out_1 = (
            torch.empty((tokens, hidden), dtype=norm_weight_1.dtype, device=streams.device)
            if out_1 is None
            else out_1
        )
    res_mx_1: MXFP8Activation | None = None
    if emit_mxfp8_1:
        res_mx_1 = allocate_mxfp8_activation(tokens, hidden, streams.device) if mxfp8_out_1 is None else mxfp8_out_1

    res_out_2: torch.Tensor | None = None
    res_mx_2: MXFP8Activation | None = None
    if read2:
        assert norm_weight_2 is not None
        if store_normed_2:
            res_out_2 = (
                torch.empty((tokens, hidden), dtype=norm_weight_2.dtype, device=streams.device)
                if out_2 is None
                else out_2
            )
        if emit_mxfp8_2:
            res_mx_2 = allocate_mxfp8_activation(tokens, hidden, streams.device) if mxfp8_out_2 is None else mxfp8_out_2

    if tokens == 0:
        return new_streams, res_out_1, res_mx_1, res_out_2, res_mx_2

    if not streams.is_cuda:
        if write:
            assert update is not None and write_logit is not None and retention_logit is not None
            new_streams = write_stream(
                streams, update, write_logit, retention_logit,
                max_forget=max_forget, extra_update=extra_update, out=new_streams,
            )
        if emit_mxfp8_1 or (read2 and emit_mxfp8_2):
            raise RuntimeError("Fused MXFP8 activation emission requires a CUDA device")

        def _cpu_read_norm(r_logit: torch.Tensor, w: torch.Tensor, eps: float, dst: torch.Tensor) -> None:
            factors = torch.sigmoid(r_logit.float()).to(new_streams.dtype).view(1, num_streams, 1)
            mix = (new_streams * factors).sum(dim=1).to(w.dtype).float()
            inv = torch.rsqrt(mix.square().mean(dim=-1, keepdim=True) + eps)
            dst.copy_((mix * inv * w.float()).to(w.dtype))

        if res_out_1 is not None:
            _cpu_read_norm(read_logit_1, norm_weight_1, eps_1, res_out_1)
        if read2 and res_out_2 is not None:
            assert read_logit_2 is not None and norm_weight_2 is not None
            _cpu_read_norm(read_logit_2, norm_weight_2, eps_2, res_out_2)
        return new_streams, res_out_1, res_mx_1, res_out_2, res_mx_2

    quantize2 = bool(read2 and emit_mxfp8_2)
    num_rows = ((tokens + 127) // 128) * 128 if (emit_mxfp8_1 or quantize2) else tokens
    block_size = triton.next_power_of_2(hidden)
    k_tiles = (hidden + 127) // 128

    dummy = streams
    rl1 = read_logit_1.contiguous()
    rl2 = rl1 if read_logit_2 is None else read_logit_2.contiguous()
    w2 = norm_weight_1 if norm_weight_2 is None else norm_weight_2
    wl = rl1 if write_logit is None else write_logit.contiguous()
    retl = rl1 if retention_logit is None else retention_logit.contiguous()

    args = (
        streams,
        rl1,
        norm_weight_1,
        dummy if res_out_1 is None else res_out_1,
        dummy if res_mx_1 is None else res_mx_1.values,
        dummy if res_mx_1 is None else res_mx_1.scale_rows,
        dummy if res_mx_1 is None else res_mx_1.scale_mma,
        rl2,
        w2,
        dummy if res_out_2 is None else res_out_2,
        dummy if res_mx_2 is None else res_mx_2.values,
        dummy if res_mx_2 is None else res_mx_2.scale_rows,
        dummy if res_mx_2 is None else res_mx_2.scale_mma,
        dummy if update is None else update,
        dummy if extra_update is None else extra_update,
        wl,
        retl,
        new_streams,
        dummy,
        wl,
        retl,
        tokens,
        row_stride,
        stream_stride,
        new_streams.stride(0),
        new_streams.stride(1),
        0 if res_out_1 is None else res_out_1.stride(0),
        0 if res_out_2 is None else res_out_2.stride(0),
        0 if update is None else update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        0,
        float(eps_1),
        float(eps_2),
        float(max_forget) if write else 0.0,
    )
    options = dict(
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden,
        BLOCK_SIZE=block_size,
        K_TILES=k_tiles,
        STORE_NORMED1=store_normed_1,
        QUANTIZE1=emit_mxfp8_1,
        READ2=read2,
        STORE_NORMED2=bool(read2 and store_normed_2),
        QUANTIZE2=quantize2,
        WRITE=write,
        EXTRA_UPDATE=extra_update is not None,
        num_warps=_num_warps_for_block(block_size, tokens),
        enable_fp_fusion=False,
    )
    grid = (num_rows, 1, 1)
    if torch.compiler.is_compiling():
        launch_triton(_wide_write_read_rms_norm_kernel, None, args, grid, **options)
    else:
        _wide_write_read_rms_norm_kernel[grid](*args, **options)
    return new_streams, res_out_1, res_mx_1, res_out_2, res_mx_2


def read_rms_norm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    emit_mxfp8: bool = False,
    store_normed: bool = True,
    out: torch.Tensor | None = None,
    mxfp8_out: MXFP8Activation | None = None,
) -> torch.Tensor | tuple[torch.Tensor | None, MXFP8Activation]:
    """Read ``sum_s sigmoid(r_s) * R_s`` and apply RMSNorm, with optional fused MXFP8 output.

    Returns the BF16 normalized tensor when ``emit_mxfp8=False``, or
    ``(normed_bf16_or_none, mxfp8_activation)`` when ``emit_mxfp8=True``.
    """
    _, out_1, mx_1, _, _ = _launch_fused_wide(
        streams,
        read_logit,
        norm_weight,
        eps_1=eps,
        store_normed_1=store_normed,
        emit_mxfp8_1=emit_mxfp8,
        out_1=out,
        mxfp8_out_1=mxfp8_out,
    )
    if emit_mxfp8:
        assert mx_1 is not None
        return out_1, mx_1
    assert out_1 is not None
    return out_1


def readout_norm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Final ``wide_residual_readout`` + ``norm.weight`` collapse ``[T, 3, H] -> [T, H]`` BF16."""
    result = read_rms_norm(
        streams,
        read_logit,
        norm_weight,
        eps=eps,
        emit_mxfp8=False,
        store_normed=True,
        out=out,
    )
    assert isinstance(result, torch.Tensor)
    return result


def write_and_dual_read_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    read_logit_1: torch.Tensor,
    norm_weight_1: torch.Tensor,
    *,
    max_forget: float = 0.1,
    extra_update: torch.Tensor | None = None,
    eps_1: float = 1e-5,
    store_normed_1: bool = True,
    emit_mxfp8_1: bool = False,
    read_logit_2: torch.Tensor | None = None,
    norm_weight_2: torch.Tensor | None = None,
    eps_2: float = 1e-5,
    store_normed_2: bool = True,
    emit_mxfp8_2: bool = False,
    out_streams: torch.Tensor | None = None,
    out_1: torch.Tensor | None = None,
    mxfp8_out_1: MXFP8Activation | None = None,
    out_2: torch.Tensor | None = None,
    mxfp8_out_2: MXFP8Activation | None = None,
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor | None, MXFP8Activation | None],
    tuple[torch.Tensor | None, MXFP8Activation | None] | None,
]:
    """Fused stream write plus one or two ``read + RMSNorm (+ MXFP8 quant)`` passes.

    For Shortcut MoE blocks, supplies both the mixer input (read 1) and the
    shortcut routed-MoE input (read 2) in a single pass over the 3-stream
    residual tensor. Passing ``update=None`` performs a pure dual read without
    modifying streams.

    Returns ``(new_streams, (out_1, mx_1), (out_2, mx_2) | None)``.
    """
    new_streams, res_out_1, res_mx_1, res_out_2, res_mx_2 = _launch_fused_wide(
        streams,
        read_logit_1,
        norm_weight_1,
        eps_1=eps_1,
        store_normed_1=store_normed_1,
        emit_mxfp8_1=emit_mxfp8_1,
        out_1=out_1,
        mxfp8_out_1=mxfp8_out_1,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        eps_2=eps_2,
        store_normed_2=store_normed_2,
        emit_mxfp8_2=emit_mxfp8_2,
        out_2=out_2,
        mxfp8_out_2=mxfp8_out_2,
        update=update,
        extra_update=extra_update,
        write_logit=write_logit,
        retention_logit=retention_logit,
        max_forget=max_forget,
        out_streams=out_streams,
    )
    second = (res_out_2, res_mx_2) if read_logit_2 is not None else None
    return new_streams, (res_out_1, res_mx_1), second



_FUSED_DB_SCRATCH_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_fused_db_scratch(device: torch.device, grid: int, bm: int, h: int, need_r2: bool) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, grid, bm, h)
    pair = _FUSED_DB_SCRATCH_CACHE.get(key)
    if pair is None:
        s1 = torch.empty((grid, bm, h), dtype=torch.bfloat16, device=device)
        s2 = torch.empty((grid, bm, h), dtype=torch.bfloat16, device=device)
        pair = (s1, s2)
        _FUSED_DB_SCRATCH_CACHE[key] = pair
    return pair



@triton.jit
def _ip652_wr_q_db_1p_kernel(
    streams_ptr, update_ptr, extra_ptr, prev_ptr,
    w_logit_ptr, ret_logit_ptr, pw_logit_ptr, pret_logit_ptr,
    r_logit_ptr, r2_logit_ptr,
    norm_w_ptr, norm_w2_ptr,
    new_streams_ptr, q_ptr, scale_mma_ptr, rstd_ptr,
    out2_ptr, rstd2_ptr,
    proj_w_ptr, proj_out_ptr,
    M, sr, ss, nsr, nss, ur, er, pr, o2r, pwn, pwk, por,
    eps, eps2, max_forget,
    H: tl.constexpr, K_TILES: tl.constexpr, N_OUT: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
    WRITE: tl.constexpr, EXTRA: tl.constexpr, PREV: tl.constexpr,
    STORE_S: tl.constexpr, READ2: tl.constexpr, DO_L2_OUT2: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    rl0 = tl.load(r_logit_ptr + 0).to(tl.float32)
    rl1 = tl.load(r_logit_ptr + 1).to(tl.float32)
    rl2 = tl.load(r_logit_ptr + 2).to(tl.float32)
    f0 = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-rl0)).to(tl.bfloat16).to(tl.float32)
    f1 = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-rl1)).to(tl.bfloat16).to(tl.float32)
    f2 = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-rl2)).to(tl.bfloat16).to(tl.float32)
    if READ2:
        g0 = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-tl.load(r2_logit_ptr + 0).to(tl.float32))).to(tl.bfloat16).to(tl.float32)
        g1 = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-tl.load(r2_logit_ptr + 1).to(tl.float32))).to(tl.bfloat16).to(tl.float32)
        g2 = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-tl.load(r2_logit_ptr + 2).to(tl.float32))).to(tl.bfloat16).to(tl.float32)
    if PREV:
        pwr0 = tl.sigmoid(tl.load(pw_logit_ptr + 0).to(tl.float32)) * 2.0
        prt0 = tl.fma(tl.sigmoid(-tl.load(pret_logit_ptr + 0).to(tl.float32)), -max_forget, 1.0)
        pwr1 = tl.sigmoid(tl.load(pw_logit_ptr + 1).to(tl.float32)) * 2.0
        prt1 = tl.fma(tl.sigmoid(-tl.load(pret_logit_ptr + 1).to(tl.float32)), -max_forget, 1.0)
        pwr2 = tl.sigmoid(tl.load(pw_logit_ptr + 2).to(tl.float32)) * 2.0
        prt2 = tl.fma(tl.sigmoid(-tl.load(pret_logit_ptr + 2).to(tl.float32)), -max_forget, 1.0)
    if WRITE:
        wr0 = tl.sigmoid(tl.load(w_logit_ptr + 0).to(tl.float32)) * 2.0
        rt0 = tl.fma(tl.sigmoid(-tl.load(ret_logit_ptr + 0).to(tl.float32)), -max_forget, 1.0)
        wr1 = tl.sigmoid(tl.load(w_logit_ptr + 1).to(tl.float32)) * 2.0
        rt1 = tl.fma(tl.sigmoid(-tl.load(ret_logit_ptr + 1).to(tl.float32)), -max_forget, 1.0)
        wr2 = tl.sigmoid(tl.load(w_logit_ptr + 2).to(tl.float32)) * 2.0
        rt2 = tl.fma(tl.sigmoid(-tl.load(ret_logit_ptr + 2).to(tl.float32)), -max_forget, 1.0)

    acc0 = tl.zeros((BM, BN), dtype=tl.float32)
    var = tl.zeros((BM,), dtype=tl.float32)
    if READ2:
        var2 = tl.zeros((BM,), dtype=tl.float32)
    ng: tl.constexpr = BK // 32
    n0 = tl.arange(0, BN)
    for k0 in range(0, H, BK):
        cols = k0 + tl.arange(0, BK)
        nw = tl.load(norm_w_ptr + cols).to(tl.float32)
        x0 = tl.load(streams_ptr + rows[:, None] * sr + 0 * ss + cols[None, :], mask=rmask[:, None], other=0.0)
        x1 = tl.load(streams_ptr + rows[:, None] * sr + 1 * ss + cols[None, :], mask=rmask[:, None], other=0.0)
        x2 = tl.load(streams_ptr + rows[:, None] * sr + 2 * ss + cols[None, :], mask=rmask[:, None], other=0.0)
        if PREV:
            pu = tl.load(prev_ptr + rows[:, None] * pr + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            x0 = tl.fma(pu, pwr0, x0.to(tl.float32) * prt0).to(tl.bfloat16)
            x1 = tl.fma(pu, pwr1, x1.to(tl.float32) * prt1).to(tl.bfloat16)
            x2 = tl.fma(pu, pwr2, x2.to(tl.float32) * prt2).to(tl.bfloat16)
        if WRITE:
            u = tl.load(update_ptr + rows[:, None] * ur + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            if EXTRA:
                u += tl.load(extra_ptr + rows[:, None] * er + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
            x0 = tl.fma(u, wr0, x0.to(tl.float32) * rt0).to(tl.bfloat16)
            x1 = tl.fma(u, wr1, x1.to(tl.float32) * rt1).to(tl.bfloat16)
            x2 = tl.fma(u, wr2, x2.to(tl.float32) * rt2).to(tl.bfloat16)
            if STORE_S:
                tl.store(new_streams_ptr + rows[:, None] * nsr + 0 * nss + cols[None, :], x0, mask=rmask[:, None])
                tl.store(new_streams_ptr + rows[:, None] * nsr + 1 * nss + cols[None, :], x1, mask=rmask[:, None])
                tl.store(new_streams_ptr + rows[:, None] * nsr + 2 * nss + cols[None, :], x2, mask=rmask[:, None])
        mix_bf = tl.fma(f2, x2.to(tl.float32), tl.fma(f1, x1.to(tl.float32), f0 * x0.to(tl.float32))).to(tl.bfloat16)
        mf = mix_bf.to(tl.float32)
        var += tl.sum(mf * mf, axis=1)
        yg = mf * nw[None, :]
        ys = tl.reshape(yg, (BM, ng, 32))
        amax = tl.max(tl.abs(ys), axis=2)
        smax = libdevice.div_rn(amax, 448.0)
        bits = smax.to(tl.int32, bitcast=True)
        exp = (bits >> 23) & 0xFF
        mant = bits & 0x7FFFFF
        rup = (mant != 0) & ((exp != 0) | (mant > 0x400000))
        e8m0 = tl.where(amax == 0.0, 127, tl.minimum(exp + rup.to(tl.int32), 254))
        ib = tl.where(e8m0 == 254, 0x00400000, (254 - e8m0) << 23)
        inv_s = tl.where(amax == 0.0, 0.0, ib.to(tl.float32, bitcast=True))
        qv = tl.maximum(tl.minimum(ys * inv_s[:, :, None], 448.0), -448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
        tl.store(q_ptr + rows[:, None] * H + cols[None, :], tl.reshape(qv, (BM, BK)), mask=rmask[:, None])
        grps = (k0 // 32) + tl.arange(0, ng)
        sf_offs = (rows[:, None] // 128) * (K_TILES * 512) + (grps[None, :] // 4) * 512 + (rows[:, None] % 32) * 16 + ((rows[:, None] % 128) // 32) * 4 + (grps[None, :] % 4)
        tl.store(scale_mma_ptr + sf_offs, e8m0.to(tl.uint8), mask=rmask[:, None])
        if READ2:
            mix2_bf = tl.fma(g2, x2.to(tl.float32), tl.fma(g1, x1.to(tl.float32), g0 * x0.to(tl.float32))).to(tl.bfloat16)
            m2f = mix2_bf.to(tl.float32)
            var2 += tl.sum(m2f * m2f, axis=1)
            tl.store(out2_ptr + rows[:, None] * o2r + cols[None, :], mix2_bf, mask=rmask[:, None])
        w0t = tl.load(proj_w_ptr + n0[:, None] * pwn + cols[None, :] * pwk)
        acc0 = tl.dot(mix_bf, tl.trans(w0t), acc0)
    rstd = libdevice.rsqrt(libdevice.div_rn(var, tl.full([], H, tl.float32)) + eps)
    tl.store(rstd_ptr + rows, rstd, mask=rmask)
    o0 = acc0 * rstd[:, None]
    tl.store(proj_out_ptr + rows[:, None] * por + n0[None, :], o0, mask=rmask[:, None] & (n0[None, :] < N_OUT))
    if READ2:
        rstd2 = libdevice.rsqrt(libdevice.div_rn(var2, tl.full([], H, tl.float32)) + eps2)
        tl.store(rstd2_ptr + rows, rstd2, mask=rmask)
        if DO_L2_OUT2:
            for k0 in range(0, H, BK):
                cols = k0 + tl.arange(0, BK)
                nw2 = tl.load(norm_w2_ptr + cols).to(tl.float32)
                m2v = tl.load(out2_ptr + rows[:, None] * o2r + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
                tl.store(out2_ptr + rows[:, None] * o2r + cols[None, :], (m2v * rstd2[:, None] * nw2[None, :]).to(tl.bfloat16), mask=rmask[:, None])

@triton.jit
def _wr_fused_db_mx8_pers(
    s_ptr,
    u_ptr,
    ext_ptr,
    prev_ptr,
    wl_ptr,
    ret_ptr,
    pwl_ptr,
    pret_ptr,
    rl1_ptr,
    rl2_ptr,
    wn1_ptr,
    wn2_ptr,
    w_db_folded_ptr,
    db_ptr,
    ns_ptr,
    out2_ptr,
    l2_s1_ptr,
    l2_s2_ptr,
    q_ptr,
    sr_ptr,
    sm_ptr,
    M,
    eps1,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    H: tl.constexpr,
    DB: tl.constexpr,
    DB_REAL: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GRID: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    PREV_WRITE: tl.constexpr,
    STORE_STREAMS: tl.constexpr,
    READ2: tl.constexpr,
):
    slot = tl.program_id(0)
    num_tiles = tl.cdiv(M, BLOCK_M)
    r1base = l2_s1_ptr + slot * (BLOCK_M * H)
    r2base = l2_s2_ptr + slot * (BLOCK_M * H)
    rloc = tl.arange(0, BLOCK_M)
    db_cols = tl.arange(0, DB)
    db_mask = db_cols < DB_REAL
    sf_k: tl.constexpr = H // 32
    ng: tl.constexpr = BLOCK_K // 32

    for tile in range(slot, num_tiles, GRID):
        rows = tile * BLOCK_M + rloc
        rm = rows < M
        var1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
        var2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, DB), dtype=tl.float32)
        for k0 in range(0, H, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            cm = cols < H
            rc_m = rm[:, None] & cm[None, :]
            if PREV_WRITE:
                pu = tl.load(prev_ptr + rows[:, None] * H + cols[None, :], mask=rc_m, other=0.0, eviction_policy="evict_first").to(tl.float32)
            if WRITE:
                u = tl.load(u_ptr + rows[:, None] * H + cols[None, :], mask=rc_m, other=0.0, eviction_policy="evict_first").to(tl.float32)
                if EXTRA_UPDATE:
                    u += tl.load(ext_ptr + rows[:, None] * H + cols[None, :], mask=rc_m, other=0.0, eviction_policy="evict_first").to(tl.float32)
            mix1 = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
            mix2 = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
            for s in tl.static_range(NUM_STREAMS):
                x = tl.load(s_ptr + (rows[:, None] * NUM_STREAMS + s) * H + cols[None, :], mask=rc_m, other=0.0, eviction_policy="evict_first")
                if PREV_WRITE:
                    pwl = tl.load(pwl_ptr + s).to(tl.float32)
                    prl = tl.load(pret_ptr + s).to(tl.float32)
                    pw = tl.sigmoid(pwl) * 2.0
                    pr = tl.fma(tl.sigmoid(-prl), -max_forget, 1.0)
                    x = tl.fma(pu, pw, x.to(tl.float32) * pr).to(x.dtype)
                if WRITE:
                    wl = tl.load(wl_ptr + s).to(tl.float32)
                    rl = tl.load(ret_ptr + s).to(tl.float32)
                    wv = tl.sigmoid(wl) * 2.0
                    rv = tl.fma(tl.sigmoid(-rl), -max_forget, 1.0)
                    x = tl.fma(u, wv, x.to(tl.float32) * rv).to(x.dtype)
                    if STORE_STREAMS:
                        tl.store(ns_ptr + (rows[:, None] * NUM_STREAMS + s) * H + cols[None, :], x, mask=rc_m, eviction_policy="evict_first")
                l1 = tl.load(rl1_ptr + s).to(tl.float32)
                f1 = libdevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-l1))
                mix1 = tl.fma(f1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
                if READ2:
                    l2 = tl.load(rl2_ptr + s).to(tl.float32)
                    f2 = libdevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-l2))
                    mix2 = tl.fma(f2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)
            mb1 = mix1.to(tl.bfloat16)
            tl.store(r1base + rloc[:, None] * H + cols[None, :], mb1, mask=cm[None, :], eviction_policy="evict_last")
            m1f = mb1.to(tl.float32)
            var1 += tl.sum(m1f * m1f, axis=1)
            wd = tl.load(w_db_folded_ptr + cols[:, None] * DB + db_cols[None, :])
            acc += tl.dot(mb1, wd)
            if READ2:
                mb2 = mix2.to(tl.bfloat16)
                tl.store(r2base + rloc[:, None] * H + cols[None, :], mb2, mask=cm[None, :], eviction_policy="evict_last")
                m2f = mb2.to(tl.float32)
                var2 += tl.sum(m2f * m2f, axis=1)
        rstd1 = tl.rsqrt(var1 / H + eps1)
        tl.store(db_ptr + rows[:, None] * DB_REAL + db_cols[None, :], acc * rstd1[:, None], mask=rm[:, None] & db_mask[None, :])
        if READ2:
            rstd2 = tl.rsqrt(var2 / H + eps2)
        for k0 in range(0, H, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            mb1 = tl.load(r1base + rloc[:, None] * H + cols[None, :], eviction_policy="evict_last")
            wn1 = tl.load(wn1_ptr + cols).to(tl.float32)
            out1 = (mb1.to(tl.float32) * rstd1[:, None] * wn1[None, :]).to(tl.bfloat16)
            y = tl.reshape(out1.to(tl.float32), (BLOCK_M, ng, 32))
            amax = tl.max(tl.abs(y), axis=2)
            scaled_max = libdevice.div_rn(amax, 448.0)
            bits = scaled_max.to(tl.int32, bitcast=True)
            exp = (bits >> 23) & 0xFF
            man = bits & 0x7FFFFF
            rup = (man != 0) & ((exp != 0) | (man > 0x400000))
            e8m0 = tl.where(amax == 0.0, 127, tl.minimum(exp + rup.to(tl.int32), 254))
            inv_bits = tl.where(e8m0 == 254, 0x00400000, (254 - e8m0) << 23)
            inv_scale = tl.where(amax == 0.0, 0.0, inv_bits.to(tl.float32, bitcast=True))
            q = tl.maximum(tl.minimum(y * inv_scale[:, :, None], 448.0), -448.0)
            q2 = tl.reshape(q, (BLOCK_M, BLOCK_K)).to(tl.float8e4nv, fp_downcast_rounding="rtne")
            tl.store(q_ptr + rows[:, None] * H + cols[None, :], q2, mask=rm[:, None], eviction_policy="evict_first")
            gidx = (k0 // 32) + tl.arange(0, ng)
            e8u = e8m0.to(tl.uint8)
            tl.store(sr_ptr + rows[:, None] * sf_k + gidx[None, :], e8u, mask=rm[:, None])
            sf_offs = (
                (rows[:, None] // 128) * (K_TILES * 512)
                + (gidx[None, :] // 4) * 512
                + (rows[:, None] % 32) * 16
                + ((rows[:, None] % 128) // 32) * 4
                + (gidx[None, :] % 4)
            )
            tl.store(sm_ptr + sf_offs, e8u, mask=rm[:, None])
            if READ2:
                mb2 = tl.load(r2base + rloc[:, None] * H + cols[None, :], eviction_policy="evict_last")
                wn2 = tl.load(wn2_ptr + cols).to(tl.float32)
                out2 = (mb2.to(tl.float32) * rstd2[:, None] * wn2[None, :]).to(tl.bfloat16)
                tl.store(out2_ptr + rows[:, None] * H + cols[None, :], out2, mask=rm[:, None], eviction_policy="evict_first")


class PreparedWideWriteDualRead:
    """Prepared Triton wrapper for fixed-capacity CUDA graph capture of wide-residual transitions."""

    def __init__(
        self,
        streams: torch.Tensor,
        read_logit_1: torch.Tensor,
        norm_weight_1: torch.Tensor,
        *,
        update: torch.Tensor | None = None,
        extra_update: torch.Tensor | None = None,
        write_logit: torch.Tensor | None = None,
        retention_logit: torch.Tensor | None = None,
        max_forget: float = 0.1,
        eps_1: float = 1e-5,
        store_normed_1: bool = True,
        emit_mxfp8_1: bool = False,
        read_logit_2: torch.Tensor | None = None,
        norm_weight_2: torch.Tensor | None = None,
        eps_2: float = 1e-5,
        store_normed_2: bool = True,
        emit_mxfp8_2: bool = False,
        store_streams: bool = True,
        prev_update: torch.Tensor | None = None,
        prev_write_logit: torch.Tensor | None = None,
        prev_retention_logit: torch.Tensor | None = None,
        decay_beta_weight: torch.Tensor | None = None,
        decay_beta_out: torch.Tensor | None = None,
        rstd_out: torch.Tensor | None = None,
        rstd2_out: torch.Tensor | None = None,
    ) -> None:
        tokens, num_streams, hidden, row_stride, stream_stride = _validate_streams(streams)
        self.tokens = tokens
        self.num_streams = num_streams
        self.hidden = hidden
        self.write = update is not None
        self.extra_update = extra_update is not None
        self.store_streams = bool(store_streams)
        self.prev_write = prev_update is not None
        self.read2 = read_logit_2 is not None
        self.max_forget = float(max_forget)
        self.eps_1 = float(eps_1)
        self.eps_2 = float(eps_2)
        self.store_normed_1 = bool(store_normed_1)
        self.emit_mxfp8_1 = bool(emit_mxfp8_1)
        self.store_normed_2 = bool(self.read2 and store_normed_2)
        self.emit_mxfp8_2 = bool(self.read2 and emit_mxfp8_2)

        self.read_logit_1 = read_logit_1.contiguous()
        self.norm_weight_1 = norm_weight_1.contiguous()
        self.read_logit_2 = self.read_logit_1 if read_logit_2 is None else read_logit_2.contiguous()
        self.norm_weight_2 = self.norm_weight_1 if norm_weight_2 is None else norm_weight_2.contiguous()
        self.write_logit = self.read_logit_1 if write_logit is None else write_logit.contiguous()
        self.retention_logit = self.read_logit_1 if retention_logit is None else retention_logit.contiguous()
        self.prev_write_logit = self.write_logit if prev_write_logit is None else prev_write_logit.contiguous()
        self.prev_retention_logit = self.retention_logit if prev_retention_logit is None else prev_retention_logit.contiguous()

        num_rows = ((tokens + 127) // 128) * 128 if (self.emit_mxfp8_1 or self.emit_mxfp8_2) else tokens
        block_size = triton.next_power_of_2(hidden)
        k_tiles = (hidden + 127) // 128
        self.grid = (num_rows, 1, 1)
        self.options = dict(
            NUM_STREAMS=num_streams,
            HIDDEN_SIZE=hidden,
            BLOCK_SIZE=block_size,
            K_TILES=k_tiles,
            STORE_NORMED1=self.store_normed_1,
            QUANTIZE1=self.emit_mxfp8_1,
            READ2=self.read2,
            STORE_NORMED2=self.store_normed_2,
            QUANTIZE2=self.emit_mxfp8_2,
            WRITE=self.write,
            EXTRA_UPDATE=self.extra_update,
            STORE_STREAMS=self.store_streams,
            PREV_WRITE=self.prev_write,
            num_warps=_num_warps_for_block(block_size, tokens),
            enable_fp_fusion=False,
        )

        # Warm up specialization with declaration-shaped temporary views.
        dev = streams.device
        out1 = torch.empty((tokens, hidden), dtype=norm_weight_1.dtype, device=dev) if self.store_normed_1 else streams
        mx1 = allocate_mxfp8_activation(tokens, hidden, dev) if self.emit_mxfp8_1 else None
        out2 = torch.empty((tokens, hidden), dtype=self.norm_weight_2.dtype, device=dev) if self.store_normed_2 else streams
        mx2 = allocate_mxfp8_activation(tokens, hidden, dev) if self.emit_mxfp8_2 else None
        upd = streams if update is None else update
        ext = streams if extra_update is None else extra_update
        pupd = streams if prev_update is None else prev_update
        new_s = torch.empty_like(streams) if (self.write and self.store_streams) else streams
        warm_args = (
            streams,
            self.read_logit_1,
            self.norm_weight_1,
            out1,
            streams if mx1 is None else mx1.values,
            streams if mx1 is None else mx1.scale_rows,
            streams if mx1 is None else mx1.scale_mma,
            self.read_logit_2,
            self.norm_weight_2,
            out2,
            streams if mx2 is None else mx2.values,
            streams if mx2 is None else mx2.scale_rows,
            streams if mx2 is None else mx2.scale_mma,
            upd,
            ext,
            self.write_logit,
            self.retention_logit,
            new_s,
            pupd,
            self.prev_write_logit,
            self.prev_retention_logit,
            tokens,
            row_stride,
            stream_stride,
            new_s.stride(0),
            new_s.stride(1),
            out1.stride(0) if self.store_normed_1 else 0,
            out2.stride(0) if self.store_normed_2 else 0,
            upd.stride(0) if self.write else 0,
            ext.stride(0) if self.extra_update else 0,
            pupd.stride(0) if self.prev_write else 0,
            self.eps_1,
            self.eps_2,
            self.max_forget if (self.write or self.prev_write) else 0.0,
        )
        self._ip652_fused_db = (
            decay_beta_weight is not None
            and decay_beta_out is not None
            and self.emit_mxfp8_1
            and not self.store_normed_1
            and not self.emit_mxfp8_2
            and streams.is_cuda
            and tokens >= 1024
            and tokens % 128 == 0
            and hidden % 128 == 0
            and int(decay_beta_weight.shape[0]) <= 128
            and decay_beta_out.dtype == torch.float32
        )
        import os as _os_fdb_mode
        _want_1p = _os_fdb_mode.environ.get("IP652_FUSED_DB_1P") == "1"
        _ext_route = _os_fdb_mode.environ.get("IP652_MOE_EXT_ROUTE") == "1" and _os_fdb_mode.environ.get("IP652_FDB_NO_RSTD2") != "1"
        self._ip652_fdb_1p = (
            self._ip652_fused_db
            and _want_1p
            and rstd_out is not None
            and (not self.read2 or rstd2_out is not None)
            and num_streams == 3
        )
        self._fdb_compiled = None
        self._fdb_1p_compiled = None
        if self._ip652_fdb_1p:
            db_real = int(decay_beta_weight.shape[0])
            w_db_pad = torch.zeros((128, hidden), dtype=torch.bfloat16, device=dev)
            w_db_pad[:db_real] = (decay_beta_weight.float() * self.norm_weight_1.float().unsqueeze(0)).to(torch.bfloat16)
            self._fdb_w_1p = w_db_pad
            self._fdb_out = decay_beta_out
            self._fdb_rstd = rstd_out
            self._fdb_rstd2 = rstd_out if rstd2_out is None else rstd2_out
            bm = 32
            bk = 128
            self._fdb_1p_grid = (triton.cdiv(tokens, bm), 1, 1)
            self._fdb_1p_options = dict(
                H=hidden,
                K_TILES=hidden // 128,
                N_OUT=db_real,
                BM=bm,
                BK=bk,
                BN=128,
                WRITE=self.write,
                EXTRA=self.extra_update,
                PREV=self.prev_write,
                STORE_S=self.store_streams,
                READ2=self.read2,
                DO_L2_OUT2=bool(self.read2 and not _ext_route),
                num_warps=8,
                num_stages=2,
            )
            warm_1p = (
                streams, upd, ext, pupd,
                self.write_logit, self.retention_logit,
                self.prev_write_logit, self.prev_retention_logit,
                self.read_logit_1, self.read_logit_2,
                self.norm_weight_1, self.norm_weight_2,
                new_s,
                mx1.values, mx1.scale_mma, self._fdb_rstd,
                out2, self._fdb_rstd2,
                self._fdb_w_1p, self._fdb_out,
                tokens,
                streams.stride(0), streams.stride(1),
                new_s.stride(0), new_s.stride(1),
                upd.stride(0) if self.write else 0,
                ext.stride(0) if self.extra_update else 0,
                pupd.stride(0) if self.prev_write else 0,
                out2.stride(0) if self.read2 else 0,
                self._fdb_w_1p.stride(0), self._fdb_w_1p.stride(1),
                self._fdb_out.stride(0),
                self.eps_1, self.eps_2,
                self.max_forget if (self.write or self.prev_write) else 0.0,
            )
            self._fdb_1p_compiled = prepare_triton(_ip652_wr_q_db_1p_kernel, warm_1p, self._fdb_1p_grid, **self._fdb_1p_options).compiled
            self.compiled = None
        elif self._ip652_fused_db and not _want_1p:
            import os as _os_fdb
            db_real = int(decay_beta_weight.shape[0])
            db_pad = max(16, triton.next_power_of_2(db_real))
            grid_n = int(_os_fdb.environ.get("IP652_FUSED_DB_GRID", "64" if self.read2 else "96"))
            bm = 16
            bk = 128
            w_db_f = torch.zeros((hidden, db_pad), dtype=torch.bfloat16, device=dev)
            w_db_f[:, :db_real] = (decay_beta_weight.float() * self.norm_weight_1.float().unsqueeze(0)).to(torch.bfloat16).T
            self._fdb_w = w_db_f
            self._fdb_out = decay_beta_out
            s1, s2 = _get_fused_db_scratch(dev, grid_n, bm, hidden, self.read2)
            self._fdb_s1 = s1
            self._fdb_s2 = s2
            self._fdb_grid = (grid_n, 1, 1)
            self._fdb_options = dict(
                NUM_STREAMS=num_streams,
                H=hidden,
                DB=db_pad,
                DB_REAL=db_real,
                K_TILES=hidden // 128,
                BLOCK_M=bm,
                BLOCK_K=bk,
                GRID=grid_n,
                WRITE=self.write,
                EXTRA_UPDATE=self.extra_update,
                PREV_WRITE=self.prev_write,
                STORE_STREAMS=self.store_streams,
                READ2=self.read2,
                num_warps=4,
                num_stages=int(_os_fdb.environ.get("IP652_FUSED_DB_STAGES", "3")),
            )
            warm_db = (
                streams, upd, ext, pupd,
                self.write_logit, self.retention_logit,
                self.prev_write_logit, self.prev_retention_logit,
                self.read_logit_1, self.read_logit_2,
                self.norm_weight_1, self.norm_weight_2,
                self._fdb_w, self._fdb_out, new_s, out2,
                self._fdb_s1, self._fdb_s2,
                mx1.values, mx1.scale_rows, mx1.scale_mma,
                tokens, self.eps_1, self.eps_2,
                self.max_forget if (self.write or self.prev_write) else 0.0,
            )
            self._fdb_compiled = prepare_triton(_wr_fused_db_mx8_pers, warm_db, self._fdb_grid, **self._fdb_options).compiled
            self.compiled = None
        else:
            self.compiled = prepare_triton(_wide_write_read_rms_norm_kernel, warm_args, self.grid, **self.options).compiled

    def __call__(
        self,
        streams: torch.Tensor,
        update: torch.Tensor | None = None,
        *,
        extra_update: torch.Tensor | None = None,
        out_streams: torch.Tensor | None = None,
        out_1: torch.Tensor | None = None,
        mxfp8_out_1: MXFP8Activation | None = None,
        out_2: torch.Tensor | None = None,
        mxfp8_out_2: MXFP8Activation | None = None,
        prev_update: torch.Tensor | None = None,
    ):
        if (update is not None) != self.write:
            raise ValueError("PreparedWideWriteDualRead write mode differs from prepared configuration")
        if (extra_update is not None) != self.extra_update:
            raise ValueError("PreparedWideWriteDualRead extra_update mode differs from prepared configuration")
        dev = streams.device
        if (prev_update is not None) != self.prev_write:
            raise ValueError("PreparedWideWriteDualRead prev_update mode differs from prepared configuration")
        new_s = (
            (torch.empty_like(streams) if out_streams is None else out_streams)
            if (self.write and self.store_streams)
            else streams
        )
        res_out_1 = (
            (torch.empty((self.tokens, self.hidden), dtype=self.norm_weight_1.dtype, device=dev) if out_1 is None else out_1)
            if self.store_normed_1
            else None
        )
        res_mx_1 = (
            (allocate_mxfp8_activation(self.tokens, self.hidden, dev) if mxfp8_out_1 is None else mxfp8_out_1)
            if self.emit_mxfp8_1
            else None
        )
        res_out_2 = (
            (torch.empty((self.tokens, self.hidden), dtype=self.norm_weight_2.dtype, device=dev) if out_2 is None else out_2)
            if self.store_normed_2
            else None
        )
        res_mx_2 = (
            (allocate_mxfp8_activation(self.tokens, self.hidden, dev) if mxfp8_out_2 is None else mxfp8_out_2)
            if self.emit_mxfp8_2
            else None
        )
        args = (
            streams,
            self.read_logit_1,
            self.norm_weight_1,
            streams if res_out_1 is None else res_out_1,
            streams if res_mx_1 is None else res_mx_1.values,
            streams if res_mx_1 is None else res_mx_1.scale_rows,
            streams if res_mx_1 is None else res_mx_1.scale_mma,
            self.read_logit_2,
            self.norm_weight_2,
            streams if res_out_2 is None else res_out_2,
            streams if res_mx_2 is None else res_mx_2.values,
            streams if res_mx_2 is None else res_mx_2.scale_rows,
            streams if res_mx_2 is None else res_mx_2.scale_mma,
            streams if update is None else update,
            streams if extra_update is None else extra_update,
            self.write_logit,
            self.retention_logit,
            new_s,
            streams if prev_update is None else prev_update,
            self.prev_write_logit,
            self.prev_retention_logit,
            self.tokens,
            streams.stride(0),
            streams.stride(1),
            new_s.stride(0),
            new_s.stride(1),
            0 if res_out_1 is None else res_out_1.stride(0),
            0 if res_out_2 is None else res_out_2.stride(0),
            0 if update is None else update.stride(0),
            0 if extra_update is None else extra_update.stride(0),
            0 if prev_update is None else prev_update.stride(0),
            self.eps_1,
            self.eps_2,
            self.max_forget if (self.write or self.prev_write) else 0.0,
        )
        if self._ip652_fdb_1p and self._fdb_1p_compiled is not None:
            assert res_mx_1 is not None
            args_1p = (
                streams,
                streams if update is None else update,
                streams if extra_update is None else extra_update,
                streams if prev_update is None else prev_update,
                self.write_logit, self.retention_logit,
                self.prev_write_logit, self.prev_retention_logit,
                self.read_logit_1, self.read_logit_2,
                self.norm_weight_1, self.norm_weight_2,
                new_s,
                res_mx_1.values, res_mx_1.scale_mma, self._fdb_rstd,
                streams if res_out_2 is None else res_out_2, self._fdb_rstd2,
                self._fdb_w_1p, self._fdb_out,
                self.tokens,
                streams.stride(0), streams.stride(1),
                new_s.stride(0), new_s.stride(1),
                0 if update is None else update.stride(0),
                0 if extra_update is None else extra_update.stride(0),
                0 if prev_update is None else prev_update.stride(0),
                0 if res_out_2 is None else res_out_2.stride(0),
                self._fdb_w_1p.stride(0), self._fdb_w_1p.stride(1),
                self._fdb_out.stride(0),
                self.eps_1, self.eps_2,
                self.max_forget if (self.write or self.prev_write) else 0.0,
            )
            launch_triton(_ip652_wr_q_db_1p_kernel, self._fdb_1p_compiled, args_1p, self._fdb_1p_grid, **self._fdb_1p_options)
        elif self._ip652_fused_db and self._fdb_compiled is not None:
            assert res_mx_1 is not None
            fdb_args = (
                streams,
                streams if update is None else update,
                streams if extra_update is None else extra_update,
                streams if prev_update is None else prev_update,
                self.write_logit,
                self.retention_logit,
                self.prev_write_logit,
                self.prev_retention_logit,
                self.read_logit_1,
                self.read_logit_2,
                self.norm_weight_1,
                self.norm_weight_2,
                self._fdb_w,
                self._fdb_out,
                new_s,
                streams if res_out_2 is None else res_out_2,
                self._fdb_s1,
                self._fdb_s2,
                res_mx_1.values,
                res_mx_1.scale_rows,
                res_mx_1.scale_mma,
                self.tokens,
                self.eps_1,
                self.eps_2,
                self.max_forget if (self.write or self.prev_write) else 0.0,
            )
            launch_triton(_wr_fused_db_mx8_pers, self._fdb_compiled, fdb_args, self._fdb_grid, **self._fdb_options)
        else:
            launch_triton(_wide_write_read_rms_norm_kernel, self.compiled, args, self.grid, **self.options)
        second = (res_out_2, res_mx_2) if self.read2 else None
        return new_s, (res_out_1, res_mx_1), second
