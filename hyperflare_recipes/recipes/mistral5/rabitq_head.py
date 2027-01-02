# SPDX-License-Identifier: Apache-2.0
"""Split-RaBitQ target lm_head & reduced draft vocab helpers for Mistral 5.

Clean-room Apache-2.0 integration over the standalone pure-CUDA librabitq_cuda_tp_sm121.so
library. Supports zero-host-sync CUDA-graph execution with device-side fail-closed BF16 fallback
on NaN, overflow, logprobs, grammar, penalties, or wide sampling policies.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.linear import UnquantizedProjection

_DEFAULT_SO = os.path.expanduser("~/ip652-rabitq/librabitq_cuda_tp_sm121_v3.so")
_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def _load_lib(so_path: str | None = None) -> ctypes.CDLL:
    path = so_path or os.environ.get("HF_RABITQ_SO", _DEFAULT_SO)
    cached = _LIB_CACHE.get(path)
    if cached is not None:
        return cached
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Split-RaBitQ CUDA library not found at {path}; build rabitq_cuda_tp.cu first"
        )
    lib = ctypes.CDLL(path)
    lib.rq_create.restype = ctypes.c_void_p
    lib.rq_create.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.rq_calc_sizes.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.rq_create_external.restype = ctypes.c_void_p
    lib.rq_create_external.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_char_p, ctypes.c_int,
    ]
    lib.rq_destroy_external.argtypes = [ctypes.c_void_p]
    lib.rq_destroy.argtypes = [ctypes.c_void_p]
    if hasattr(lib, "rq_set_ovf_mode"):
        lib.rq_set_ovf_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    if hasattr(lib, "rq_imma_sizes"):
        lib.rq_imma_sizes.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ]
        lib.rq_enable_imma.restype = ctypes.c_int32
        lib.rq_enable_imma.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_uint64,
        ]
        lib.rq_set_imma_mode.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    if hasattr(lib, "rq_sub_imma_sizes"):
        lib.rq_sub_imma_sizes.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ]
        lib.rq_enable_sub_imma.restype = ctypes.c_int32
        lib.rq_enable_sub_imma.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
        ]
    lib.rq_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.rq_forward_ex.restype = ctypes.c_int
    lib.rq_forward_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint64,
    ]
    lib.rq_ptrs.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    _LIB_CACHE[path] = lib
    return lib


def rabitq_env_config() -> dict[str, Any]:
    """Read active Split-RaBitQ knobs from env for consistent preparation identity hashing."""
    basis_path = os.environ.get("HF_RABITQ_BASIS", "").strip() or None
    basis_sha = None
    if basis_path is not None and os.path.exists(basis_path):
        basis_sha = hashlib.sha256(Path(basis_path).read_bytes()).hexdigest()[:16]
    so_path = os.environ.get("HF_RABITQ_SO", _DEFAULT_SO)
    so_sha = hashlib.sha256(Path(so_path).read_bytes()).hexdigest()[:16] if os.path.exists(so_path) else None
    default_r = 64 if basis_path is not None else 0
    return {
        "p": int(os.environ.get("HF_RABITQ_P", "1536")),
        "r": int(os.environ.get("HF_RABITQ_R", str(default_r))),
        "z": float(os.environ.get("HF_RABITQ_Z", "8.5")),
        "max_rows": int(os.environ.get("HF_RABITQ_MAX_ROWS", "24")),
        "max_t": int(os.environ.get("HF_RABITQ_MAX_T", os.environ.get("HF_RABITQ_MAX_ROWS", "24"))),
        "basis_path": basis_path,
        "basis_sha": basis_sha,
        "so_path": so_path,
        "so_sha": so_sha,
        "ovf_mode": int(os.environ.get("HF_RABITQ_OVF_MODE", "1")),
        "default_margin": float(os.environ.get("HF_RABITQ_MARGIN", "-5.303")),
        "surv1_cap": int(os.environ.get("HF_RABITQ_SURV1_CAP", "16384")),
        "surv2_cap": int(os.environ.get("HF_RABITQ_SURV2_CAP", "16384")),
        "audit_disable_fallback": int(os.environ.get("HF_RABITQ_AUDIT", "0")),
        "imma_mode": int(os.environ.get("HF_RABITQ_IMMA", "0")),
        "sub_imma": int(os.environ.get("HF_RABITQ_SUB_IMMA", "0")),
    }


def file_sha256_prefix(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


@dataclass
class DraftVocabHead:
    """Lossless reduced-vocabulary draft head mapped back into full local shard columns."""

    weight: object | None  # quantized b12x head or BF16 tensor [compact_n, K]; None when shard empty
    columns: torch.Tensor  # [real_count] int64 local indices in [0, full_out_features)
    full_out_features: int
    real_count: int
    device: torch.device

    @property
    def out_features(self) -> int:
        return self.full_out_features


def load_draft_vocab_head(
    lm_head_bf16: torch.Tensor,
    fmt: str | None,
    vocab_file: str | Path,
    *,
    shard,
    norm_weight: torch.Tensor | None = None,
) -> DraftVocabHead:
    """Build a shard-local DraftVocabHead from a JSON token-ID map (128-row padded for b12x)."""
    from .weights import _quantize_draft_head

    data = json.loads(Path(vocab_file).read_text())
    ids = data["ids"] if isinstance(data, dict) else data
    local_vocab = int(lm_head_bf16.shape[0])
    hidden = int(lm_head_bf16.shape[1])
    device = lm_head_bf16.device
    start = int(shard.rank) * local_vocab
    stop = start + local_vocab
    local_ids = sorted({int(gid) - start for gid in ids if start <= int(gid) < stop})
    n_real = len(local_ids)
    if n_real == 0:
        return DraftVocabHead(
            weight=None,
            columns=torch.empty((0,), dtype=torch.int64, device=device),
            full_out_features=local_vocab,
            real_count=0,
            device=device,
        )
    col_t = torch.tensor(local_ids, dtype=torch.int64, device=device)
    w_sub = lm_head_bf16.index_select(0, col_t).contiguous()
    rem = n_real % 128
    if fmt is not None and rem != 0:
        pad = 128 - rem
        w_pad = torch.cat(
            (w_sub, torch.zeros((pad, hidden), dtype=w_sub.dtype, device=device)),
            dim=0,
        )
    else:
        w_pad = w_sub
    qw = (
        _quantize_draft_head(w_pad, fmt, norm_weight=norm_weight)
        if fmt is not None
        else w_pad
    )
    return DraftVocabHead(
        weight=qw,
        columns=col_t,
        full_out_features=local_vocab,
        real_count=n_real,
        device=device,
    )


class RabitqTargetHead:
    """Wraps exact BF16 target lm_head with a lazily built persistent Split-RaBitQ CUDA index."""

    def __init__(self, w_bf16: torch.Tensor, *, cfg: dict[str, Any] | None = None):
        if w_bf16.dtype != torch.bfloat16 or not w_bf16.is_cuda:
            raise ValueError("RabitqTargetHead requires a CUDA BF16 lm_head tensor")
        self.w_bf16 = w_bf16.contiguous()
        self.cfg = rabitq_env_config() if cfg is None else dict(cfg)
        self.out_features = int(self.w_bf16.shape[0])
        self.in_features = int(self.w_bf16.shape[1])
        self.shape = self.w_bf16.shape
        self.dtype = self.w_bf16.dtype
        self.device = self.w_bf16.device
        self.max_rows = int(self.cfg["max_rows"])
        self._lib: ctypes.CDLL | None = None
        self._handle: int | None = None
        self._sub_e: torch.Tensor | None = None
        # All CUDA buffers owned as PyTorch tensors so ignition export tracks & relocates every pointer!
        self._idx_tensors: list[torch.Tensor | None] = []
        self._imma_tensors: list[torch.Tensor] = []
        self._ws_tensor: torch.Tensor | None = None
        self.index_bytes = 0
        self.stage0_bytes = 0
        self.ws_bytes = 0

    def ensure_index(self) -> tuple[ctypes.CDLL, int]:
        if self._handle is not None and self._lib is not None:
            return self._lib, self._handle
        lib = _load_lib(self.cfg["so_path"])
        p = int(self.cfg["p"])
        r = int(self.cfg["r"])
        z = float(self.cfg["z"])
        sub_e_ptr = 0
        if r > 0:
            basis_path = self.cfg["basis_path"]
            if not basis_path or not os.path.exists(basis_path):
                raise FileNotFoundError(
                    f"HF_RABITQ_R={r} requires valid HF_RABITQ_BASIS file (got {basis_path!r})"
                )
            blob = torch.load(basis_path, map_location=self.device, weights_only=True)
            mat = blob["sub_e_bf16"] if isinstance(blob, dict) else blob
            self._sub_e = mat[:r].to(device=self.device, dtype=torch.bfloat16).contiguous()
            if tuple(self._sub_e.shape) != (r, self.in_features):
                raise ValueError(
                    f"sub_e_bf16 shape {tuple(self._sub_e.shape)} != ({r}, {self.in_features})"
                )
            sub_e_ptr = int(self._sub_e.data_ptr())
        max_t = max(self.max_rows, int(self.cfg.get("max_t", self.max_rows)))
        s1_cap = int(self.cfg.get("surv1_cap", 16384))
        s2_cap = int(self.cfg["surv2_cap"])
        idx_sizes = (ctypes.c_int64 * 12)()
        ws_size = ctypes.c_int64(0)
        lib.rq_calc_sizes(self.out_features, self.in_features, p, r, max_t, s1_cap, s2_cap, idx_sizes, ctypes.byref(ws_size))
        self._idx_tensors = []
        idx_ptrs = (ctypes.c_void_p * 12)()
        for i in range(12):
            nb = int(idx_sizes[i])
            if nb > 0:
                t = torch.empty((nb,), dtype=torch.uint8, device=self.device)
                self._idx_tensors.append(t)
                idx_ptrs[i] = int(t.data_ptr())
            else:
                self._idx_tensors.append(None)
                idx_ptrs[i] = 0
        self._ws_tensor = torch.empty((int(ws_size.value),), dtype=torch.uint8, device=self.device)
        w_sum_tmp = torch.zeros((self.in_features,), dtype=torch.float64, device=self.device)
        err = ctypes.create_string_buffer(512)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        handle = lib.rq_create_external(
            int(self.w_bf16.data_ptr()),
            sub_e_ptr,
            self.out_features,
            self.in_features,
            p,
            r,
            z,
            1.0,
            1,
            max_t,
            s1_cap,
            s2_cap,
            idx_ptrs,
            int(self._ws_tensor.data_ptr()),
            int(ws_size.value),
            int(w_sum_tmp.data_ptr()),
            stream,
            err,
            512,
        )
        del w_sum_tmp
        if not handle:
            raise RuntimeError(f"rq_create_external failed: {err.value.decode()}")
        if hasattr(lib, "rq_set_ovf_mode"):
            lib.rq_set_ovf_mode(handle, int(self.cfg.get("ovf_mode", 1)))
        imma_mode = int(self.cfg.get("imma_mode", 0))
        if imma_mode > 0:
            if not hasattr(lib, "rq_enable_imma"):
                raise RuntimeError("HF_RABITQ_IMMA > 0 requires a v6_imma library exposing rq_enable_imma")
            pm_b, qf_b, bt_b = ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int64(0)
            lib.rq_imma_sizes(self.out_features, p, max_t, ctypes.byref(pm_b), ctypes.byref(qf_b), ctypes.byref(bt_b))
            pm_t = torch.empty((int(pm_b.value),), dtype=torch.uint8, device=self.device)
            qf_t = torch.empty((int(qf_b.value),), dtype=torch.uint8, device=self.device)
            bti2_t = torch.empty((int(bt_b.value),), dtype=torch.uint8, device=self.device)
            bte2_t = torch.empty((int(bt_b.value),), dtype=torch.uint8, device=self.device)
            self._imma_tensors = [pm_t, qf_t, bti2_t, bte2_t]
            rc_im = lib.rq_enable_imma(handle, int(pm_t.data_ptr()), int(qf_t.data_ptr()), int(bti2_t.data_ptr()), int(bte2_t.data_ptr()), imma_mode, stream)
            if rc_im != 0:
                raise RuntimeError(f"rq_enable_imma failed rc={rc_im}")
            print(f"[rabitq-imma] enabled mode={imma_mode} pm={pm_b.value/1e6:.2f}MB qf={qf_b.value/1e3:.1f}KB bt2={2*bt_b.value/1e6:.2f}MB", flush=True)
            if int(self.cfg.get("sub_imma", 0)) > 0 and r > 0:
                if not hasattr(lib, "rq_enable_sub_imma"):
                    raise RuntimeError("HF_RABITQ_SUB_IMMA > 0 requires a v6b_imma library exposing rq_enable_sub_imma")
                sm_b, sqn_b, zf_b, zs_b = ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int64(0)
                lib.rq_sub_imma_sizes(self.out_features, r, max_t, ctypes.byref(sm_b), ctypes.byref(sqn_b), ctypes.byref(zf_b), ctypes.byref(zs_b))
                sm_t = torch.empty((int(sm_b.value),), dtype=torch.uint8, device=self.device)
                sqn_t = torch.empty((int(sqn_b.value),), dtype=torch.uint8, device=self.device)
                zf_t = torch.empty((int(zf_b.value),), dtype=torch.uint8, device=self.device)
                zsc_t = torch.empty((int(zs_b.value),), dtype=torch.uint8, device=self.device)
                zqe_t = torch.empty((int(zs_b.value),), dtype=torch.uint8, device=self.device)
                self._imma_tensors.extend([sm_t, sqn_t, zf_t, zsc_t, zqe_t])
                rc_sub = lib.rq_enable_sub_imma(handle, int(sm_t.data_ptr()), int(sqn_t.data_ptr()), int(zf_t.data_ptr()), int(zsc_t.data_ptr()), int(zqe_t.data_ptr()), stream)
                if rc_sub != 0:
                    raise RuntimeError(f"rq_enable_sub_imma failed rc={rc_sub}")
                print(f"[rabitq-sub-imma] enabled r={r} sm={sm_b.value/1e6:.2f}MB sqn={sqn_b.value/1e6:.2f}MB zf={zf_b.value/1e3:.1f}KB", flush=True)
        ib, s0b, wb = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
        lib.rq_info(handle, ctypes.byref(ib), ctypes.byref(s0b), ctypes.byref(wb))
        self.index_bytes = int(ib.value)
        self.stage0_bytes = int(s0b.value)
        self.ws_bytes = int(wb.value)
        self._lib = lib
        self._handle = int(handle)
        return lib, int(handle)

    def get_dev_ptrs(self) -> dict[str, int]:
        lib, h = self.ensure_index()
        fields = [ctypes.c_uint64() for _ in range(9)]
        lib.rq_ptrs(h, *(ctypes.byref(f) for f in fields))
        names = (
            "thr_key", "s2_cnt", "s3_vals", "s3_ids",
            "fb", "u_miss", "top1_id", "top1_val", "draft_logit",
        )
        return {k: int(v.value) for k, v in zip(names, fields)}

    def __del__(self) -> None:
        if getattr(self, "_handle", None) is not None and getattr(self, "_lib", None) is not None:
            try:
                self._lib.rq_destroy_external(self._handle)
            except Exception:
                pass
            self._handle = None


@triton.jit
def _rq_policy_and_draft_kernel(
    params_ptr,        # [cap, 6] float32: temp, top_p, min_p, rep, pres, freq
    grammar_ptr,       # [cap] bool/int8
    row_slots_ptr,     # [batch] int64
    drafts_ptr,        # [batch, width - 1] int64 (may be dummy when width==1)
    lp_req_ptr,        # [cap] bool/int32 (when HAS_LP)
    gram_rmi_ptr,      # [batch * width] int32 row_mask_index >= 0 when dynamic grammar active (HAS_GRAM_RMI)
    active_ptr,        # [batch] bool/int8 active sequence mask (HAS_ACTIVE)
    out_margin_ptr,    # [batch * width] float32
    out_fb_ptr,        # [batch * width] int32 (-1 inactive pad, 0 fast, 1 dense fallback)
    out_draft_ptr,     # [batch * width] int32
    batch: tl.constexpr,
    width: tl.constexpr,
    rank_offset,
    local_vocab,
    HAS_LP: tl.constexpr,
    HAS_DRAFTS: tl.constexpr,
    HAS_GRAM_RMI: tl.constexpr,
    HAS_ACTIVE: tl.constexpr,
):
    idx = tl.program_id(0)
    total = batch * width
    if idx >= total:
        return
    b = idx // width
    s = idx - b * width
    is_active = (tl.load(active_ptr + b).to(tl.int32) != 0) if HAS_ACTIVE else True
    if not is_active:
        tl.store(out_margin_ptr + idx, 0.0)
        tl.store(out_fb_ptr + idx, -1)
        tl.store(out_draft_ptr + idx, -1)
        return
    slot = tl.load(row_slots_ptr + b).to(tl.int32)
    base = slot * 6
    temp = tl.load(params_ptr + base + 0).to(tl.float32)
    min_p = tl.load(params_ptr + base + 2).to(tl.float32)
    rep = tl.load(params_ptr + base + 3).to(tl.float32)
    pres = tl.load(params_ptr + base + 4).to(tl.float32)
    freq = tl.load(params_ptr + base + 5).to(tl.float32)
    gram_sync = tl.load(grammar_ptr + slot).to(tl.int32) != 0
    gram_async = (tl.load(gram_rmi_ptr + idx).to(tl.int32) >= 0) if HAS_GRAM_RMI else False
    gram = gram_sync | gram_async
    lp = tl.load(lp_req_ptr + slot).to(tl.int32) if HAS_LP else 0

    bad = (rep != 1.0) | (pres != 0.0) | (freq != 0.0) | (gram != 0) | (lp != 0)
    is_greedy = temp <= 1e-3
    # At T<=1.0 and min_p>=0.005, temp*log(min_p)-1e-3 >= -5.303 guarantees full min_p support.
    safe_minp = (temp > 0.0) & (temp <= 1.0) & (min_p >= 0.005)
    fb = tl.where(bad | ((~is_greedy) & (~safe_minp)), 1, 0)
    m_minp = temp * tl.log(tl.maximum(min_p, 1e-6)) - 1e-3
    margin = tl.where(is_greedy, 0.0, tl.maximum(m_minp, -5.303))

    d_local = -1
    if HAS_DRAFTS and (s > 0):
        dg = tl.load(drafts_ptr + b * (width - 1) + (s - 1)).to(tl.int64)
        dl = dg - rank_offset
        d_local = tl.where((dl >= 0) & (dl < local_vocab), dl.to(tl.int32), -1)

    tl.store(out_margin_ptr + idx, margin)
    tl.store(out_fb_ptr + idx, fb)
    tl.store(out_draft_ptr + idx, d_local)


class RabitqProjection:
    """Drop-in projection for PreparedVocabularyProjection using Split-RaBitQ + exact BF16 fallback."""

    def __init__(self, source: torch.Tensor, weight: RabitqTargetHead, output: torch.Tensor, *, session, name: str):
        if output.dtype != torch.float32 or output.shape != (source.shape[0], weight.out_features):
            raise ValueError(
                f"RabitqProjection requires FP32 output {(source.shape[0], weight.out_features)}, got {output.dtype} {tuple(output.shape)}"
            )
        self.weight = weight
        self.output = output
        self.output_layout = (tuple(output.shape), output.stride(), output.dtype)
        self.dtype = output.dtype
        self.rows = int(source.shape[0])
        self.name = name
        self.use_rabitq = self.rows <= weight.max_rows
        assert_no_bypass = os.environ.get("HF_RABITQ_ASSERT_NO_BYPASS", "0").strip() == "1"
        dispatch_mode = "rabitq" if self.use_rabitq else "bf16_bypass"
        print(f"[rabitq-dispatch] name={name} rows={self.rows} max_rows={weight.max_rows} mode={dispatch_mode}", flush=True)
        if assert_no_bypass and not self.use_rabitq:
            raise RuntimeError(f"HF_RABITQ_ASSERT_NO_BYPASS=1 blocked bf16_bypass for {name} rows={self.rows} > max_rows={weight.max_rows}")
        self._bf16_proj: UnquantizedProjection | None = None
        if not self.use_rabitq:
            self._bf16_proj = UnquantizedProjection(source, weight.w_bf16, output, session=session, name=f"{name}.bf16")
        else:
            weight.ensure_index()
            self._bf16_proj = UnquantizedProjection(source, weight.w_bf16, output, session=session, name=f"{name}.bf16_unbound")
        self._policy_bound = False
        self._margin_buf: torch.Tensor | None = None
        self._fb_buf: torch.Tensor | None = None
        self._draft_buf: torch.Tensor | None = None
        self._batch = 0
        self._width = 1
        self._rank_offset = 0
        self._has_lp = False

    def bind_policy_buffers(self, *, batch: int, width: int, rank_offset: int, device: torch.device) -> None:
        if not self.use_rabitq:
            return
        if batch * width != self.rows:
            raise ValueError(f"RabitqProjection batch*width {batch*width} != rows {self.rows}")
        self._batch = int(batch)
        self._width = int(width)
        self._rank_offset = int(rank_offset)
        self._margin_buf = torch.full((self.rows,), float(self.weight.cfg["default_margin"]), dtype=torch.float32, device=device)
        self._fb_buf = torch.zeros((self.rows,), dtype=torch.int32, device=device)
        self._draft_buf = torch.full((self.rows,), -1, dtype=torch.int32, device=device)
        self._policy_bound = True

    def prepare_call(
        self,
        *,
        parameters: torch.Tensor,
        top_k: torch.Tensor,  # reserved for future top_k>0 w/o min_p support
        grammar_enabled: torch.Tensor,
        row_slots: torch.Tensor,
        drafts: torch.Tensor | None,
        logprob_requested: torch.Tensor | None,
        grammar_row_mask_index: torch.Tensor | None = None,
        active_lanes: torch.Tensor | None = None,
    ) -> None:
        del top_k
        if not self.use_rabitq or not self._policy_bound:
            return
        has_lp = logprob_requested is not None
        has_d = drafts is not None and self._width > 1
        has_rmi = grammar_row_mask_index is not None
        has_act = active_lanes is not None
        dummy_d = self._draft_buf if not has_d else drafts
        dummy_lp = self._fb_buf if not has_lp else logprob_requested
        dummy_rmi = self._fb_buf if not has_rmi else grammar_row_mask_index
        dummy_act = self._fb_buf if not has_act else active_lanes
        _rq_policy_and_draft_kernel[(self.rows,)](
            parameters,
            grammar_enabled,
            row_slots,
            dummy_d,
            dummy_lp,
            dummy_rmi,
            dummy_act,
            self._margin_buf,
            self._fb_buf,
            self._draft_buf,
            batch=self._batch,
            width=self._width,
            rank_offset=self._rank_offset,
            local_vocab=self.weight.out_features,
            HAS_LP=has_lp,
            HAS_DRAFTS=has_d,
            HAS_GRAM_RMI=has_rmi,
            HAS_ACTIVE=has_act,
        )

    def functional(self, *, session):
        """Allocate each forward's output buffer dynamically when called functionally."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        if self._bf16_proj is not None:
            self._bf16_proj.functional(session=session)
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        if not self.use_rabitq or not self._policy_bound:
            assert self._bf16_proj is not None
            return self._bf16_proj(source)
        if self.output is not None:
            out = self.output
        else:
            shape, stride, dtype = self.output_layout
            out = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        lib, handle = self.weight.ensure_index()
        stream = torch.cuda.current_stream(source.device).cuda_stream
        x = source if source.is_contiguous() else source.contiguous()
        do_fb = 0 if int(self.weight.cfg["audit_disable_fallback"]) != 0 else 1
        rc = lib.rq_forward_ex(
            handle,
            int(x.data_ptr()),
            int(self._draft_buf.data_ptr()),
            int(out.data_ptr()),
            self.rows,
            self.weight.out_features,
            float(self.weight.cfg["default_margin"]),
            int(self._margin_buf.data_ptr()),
            0,
            do_fb,
            0,
            int(self._fb_buf.data_ptr()),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"rq_forward_ex failed with cudaError={rc}")
        return out
