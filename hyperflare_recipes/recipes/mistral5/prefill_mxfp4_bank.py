"""Opt-in dual-resident native Mistral MXFP4 prefill expert bank for IP-652.

Keeps unmodified upstream Mistral MXFP4 routed experts (E2M1 + UE8M0/32,
44.625 GiB across 28 trunk MoE layers) resident alongside the EXL3 decode bank.
Only prefill decoders receive the swapped ``block.ffn.experts`` view; decode and
verify decoders retain the exact 3.16 bpw EXL3 Trellis experts untouched.

Fail-closed guarantees:
- Validates exact upstream layer mapping (28 layers: [5, 7, 9, ..., 66]).
- Validates exact tensor shapes/dtypes (uint8, E=512, D=768, I=4096, K/32 scales).
- Validates clamped_relu2 scale == 16.0 and routed_scale == 3.16.
- Computes deterministic SHA-256 identity from consolidated.safetensors.index.json,
  precision tag, layer subset, and dispatch policy for export / prefix-cache keys.
- Streams layer by layer (~0.13 GiB transient overhead) with zero runtime bank swaps.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

UPSTREAM_MOE_LAYERS: tuple[int, ...] = (
    5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34,
    36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66,
)
EXPECTED_NUM_EXPERTS = 512
EXPECTED_LATENT_DIM = 768
EXPECTED_INTER_DIM = 4096
EXPECTED_CLAMP_SCALE = 16.0
EXPECTED_ROUTED_SCALE = 3.16


def mxfp4_prefill_env_config() -> dict[str, Any] | None:
    """Return active opt-in MXFP4 prefill config from env, or None when disabled."""
    raw_dir = os.environ.get("HF_IP652_MXFP4_PREFILL_DIR", "").strip()
    if not raw_dir:
        return None
    root = Path(raw_dir).expanduser().resolve()
    idx_path = root / "consolidated.safetensors.index.json"
    params_path = root / "params.json"
    if not idx_path.is_file() or not params_path.is_file():
        raise FileNotFoundError(
            f"HF_IP652_MXFP4_PREFILL_DIR={raw_dir!r} missing consolidated.safetensors.index.json or params.json"
        )
    max_layers_raw = os.environ.get("HF_IP652_MXFP4_MAX_LAYERS", "28").strip()
    max_layers = int(max_layers_raw)
    if not (1 <= max_layers <= len(UPSTREAM_MOE_LAYERS)):
        raise ValueError(f"HF_IP652_MXFP4_MAX_LAYERS must be in 1..28, got {max_layers}")
    min_m = int(os.environ.get("HF_IP652_MXFP4_MIN_M", "0").strip())
    if min_m < 0:
        raise ValueError(f"HF_IP652_MXFP4_MIN_M must be >= 0, got {min_m}")
    # Support comma-separated layer ranks (0..27) for partial-residency experiments.
    subset_raw = os.environ.get("HF_IP652_MXFP4_LAYER_RANKS", "").strip()
    if subset_raw:
        ranks = tuple(sorted({int(x) for x in subset_raw.split(",") if x.strip()}))
        if not ranks or any(r < 0 or r >= len(UPSTREAM_MOE_LAYERS) for r in ranks):
            raise ValueError(f"Invalid HF_IP652_MXFP4_LAYER_RANKS={subset_raw!r}")
    else:
        ranks = tuple(range(max_layers))
    idx_sha = hashlib.sha256(idx_path.read_bytes()).hexdigest()
    params_sha = hashlib.sha256(params_path.read_bytes()).hexdigest()
    # Record shard sizes + names (fast) alongside index hash; full shard SHA checked if requested.
    wm = json.loads(idx_path.read_text())["weight_map"]
    shard_names = sorted({fn for k, fn in wm.items() if k.startswith("layers.") and ".experts." in k})
    shard_stats = []
    for fn in shard_names:
        sp = root / fn
        if not sp.is_file():
            raise FileNotFoundError(f"Missing upstream MXFP4 shard: {sp}")
        shard_stats.append((fn, int(sp.stat().st_size)))
    return {
        "dir": str(root),
        "index_sha256": idx_sha,
        "params_sha256": params_sha,
        "shard_stats": shard_stats,
        # ip652-w4a8-ws-v1-bank
        "precision": (
            "mxfp4_e2m1_ue8m0_x_mxfp8_w4a8_mx_ws"
            if os.environ.get("IP652_W4A8_WS", "0").strip() == "1"
            else "mxfp4_e2m1_ue8m0_x_mxfp8_w4a8_mx"
        ),
        "clamp_scale": EXPECTED_CLAMP_SCALE,
        "routed_scale": EXPECTED_ROUTED_SCALE,
        "layer_ranks": list(ranks),
        "upstream_layers": [UPSTREAM_MOE_LAYERS[r] for r in ranks],
        "min_m": min_m,
        "dispatch_policy": (
            f"prefill_cap>={min_m}->mxfp4_w4a8_mx_ws;decode/verify->exl3"
            if os.environ.get("IP652_W4A8_WS", "0").strip() == "1"
            else f"prefill_cap>={min_m}->mxfp4_w4a8_mx;decode/verify->exl3"
        ),
    }


_BUILD_FLAG_PREFIXES = ("IP652_", "B12X_", "HF_RABITQ_")
_EXCLUDE_FLAGS = frozenset({"HF_IP652_VERIFY_PROVENANCE"})


def collect_build_flags() -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in sorted(os.environ.items()):
        if k in _EXCLUDE_FLAGS or not v.strip():
            continue
        if k.startswith(_BUILD_FLAG_PREFIXES) or k.startswith("HF_IP652_"):
            out[k] = v.strip()
    return out


def mxfp4_prefill_identity_tag(*, world_size: int = 1, rank: int = 0) -> dict[str, Any] | None:
    """Return deterministic identity metadata for tuning_payload / prefix-cache keys."""
    cfg = mxfp4_prefill_env_config()
    if cfg is None:
        return None
    return {
        "index_sha256": cfg["index_sha256"],
        "params_sha256": cfg["params_sha256"],
        "shard_stats": cfg["shard_stats"],
        "precision": cfg["precision"],
        "clamp_scale": cfg["clamp_scale"],
        "routed_scale": cfg["routed_scale"],
        "layer_ranks": cfg["layer_ranks"],
        "min_m": cfg["min_m"],
        "dispatch_policy": cfg["dispatch_policy"],
        "world_size": int(world_size),
        "rank": int(rank),
        "build_flags": collect_build_flags(),
    }


def attach_mxfp4_prefill_experts(
    weights,
    *,
    model_cfg,
    device: torch.device,
    world_size: int = 1,
    rank: int = 0,
):
    """Build a shallow ``Mistral5Weights`` view replacing routed MoE experts with native MXFP4.

    Only MoE blocks whose ordered MoE rank is in ``cfg["layer_ranks"]`` are replaced.
    All other weights (embeddings, GDP, attention, norms, router, latent projections,
    shared experts, lm_head, MTP) remain aliased to ``weights`` with zero extra memory.
    """
    cfg = mxfp4_prefill_env_config()
    if cfg is None:
        return weights, None
    if world_size not in (1, 2) or not (0 <= rank < world_size):
        raise ValueError(f"HF_IP652_MXFP4_PREFILL_DIR supports TP=1/2 only, got world_size={world_size} rank={rank}")
    if world_size > 1 and os.environ.get("IP652_W4A8_WS", "0").strip() == "1":
        raise ValueError("IP652_W4A8_WS=1 currently supports TP=1 only; unset IP652_W4A8_WS for TP=2 b12x w4a8_mx")
    if int(model_cfg.moe.num_experts) != EXPECTED_NUM_EXPERTS:
        raise ValueError(f"Expected {EXPECTED_NUM_EXPERTS} experts, got {model_cfg.moe.num_experts}")
    if int(model_cfg.moe.expert_latent_dim) != EXPECTED_LATENT_DIM:
        raise ValueError(f"Expected latent dim {EXPECTED_LATENT_DIM}, got {model_cfg.moe.expert_latent_dim}")
    if int(model_cfg.moe.expert_hidden_dim) != EXPECTED_INTER_DIM:
        raise ValueError(f"Expected inter dim {EXPECTED_INTER_DIM}, got {model_cfg.moe.expert_hidden_dim}")
    clamp_scale = getattr(model_cfg, "squared_relu_tanh_clamp_scale", None)
    if clamp_scale is None or abs(float(clamp_scale) - EXPECTED_CLAMP_SCALE) > 1e-6:
        raise ValueError(f"Expected clamped_relu2 scale {EXPECTED_CLAMP_SCALE}, got {clamp_scale!r}")
    if abs(float(model_cfg.moe.routed_scale) - EXPECTED_ROUTED_SCALE) > 1e-6:
        raise ValueError(f"Expected routed_scale {EXPECTED_ROUTED_SCALE}, got {model_cfg.moe.routed_scale!r}")

    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components.weights import (
        persistent_copy,
        persistent_empty,
        prepare_experts_weights,
    )
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    from pathlib import Path
    import struct

    root = Path(cfg["dir"])
    wm = json.loads((root / "consolidated.safetensors.index.json").read_text())["weight_map"]
    moe_block_indices = [i for i, b in enumerate(weights.blocks) if b.spec.is_moe]
    if len(moe_block_indices) != len(UPSTREAM_MOE_LAYERS):
        raise ValueError(
            f"Expected {len(UPSTREAM_MOE_LAYERS)} trunk MoE blocks, got {len(moe_block_indices)}"
        )

    target_ranks = set(cfg["layer_ranks"])
    activation = moe.ActivationSpec(
        mode="a8",
        nonlinearity="clamped_relu2",
        io_dtype=torch.bfloat16,
        relu2_clamp_scale=EXPECTED_CLAMP_SCALE,
    )
    inter_local = EXPECTED_INTER_DIM // world_size
    if EXPECTED_INTER_DIM % world_size != 0 or inter_local % 128 != 0:
        raise ValueError(f"TP={world_size} inter_local={inter_local} must be divisible by 128")
    i0 = rank * inter_local
    i1 = i0 + inter_local
    weight_plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=activation,
        geometry=moe.MoEGeometry(
            num_experts=EXPECTED_NUM_EXPERTS,
            hidden_size=EXPECTED_LATENT_DIM,
            intermediate_size=inter_local,
        ),
    )

    # Parse safetensors headers directly without mmap so Linux page cache never retains 59 GiB.
    needed_shards = sorted({
        wm[f"layers.{UPSTREAM_MOE_LAYERS[r]}.experts.{e}.{suf}"]
        for r in target_ranks
        for e in range(EXPECTED_NUM_EXPERTS)
        for suf in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
    })
    shard_fds: dict[str, int] = {}
    shard_hdrs: dict[str, tuple[int, dict[str, Any]]] = {}
    for fn in needed_shards:
        sp = root / fn
        fd = os.open(str(sp), os.O_RDONLY)
        hdr_len_bytes = os.pread(fd, 8, 0)
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr = json.loads(os.pread(fd, hdr_len, 8))
        shard_fds[fn] = fd
        shard_hdrs[fn] = (8 + hdr_len, hdr)

    def _mem_avail_gib() -> float:
        try:
            with open("/proc/meminfo") as mf:
                for line in mf:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / (1024 * 1024)
        except Exception:
            pass
        return -1.0

    def _read_tensor_into(
        key: str,
        dst_gpu: torch.Tensor,
        cpu_buf: torch.Tensor,
        cpu_mv: memoryview,
        *,
        full_shape: tuple[int, ...] | None = None,
        row_slice: slice | None = None,
        col_slice: slice | None = None,
    ) -> None:
        if key not in wm:
            raise KeyError(f"Missing upstream MXFP4 tensor key: {key}")
        fn = wm[key]
        data_base, hdr = shard_hdrs[fn]
        meta_t = hdr[key]
        if meta_t["dtype"] != "U8":
            raise ValueError(f"{key}: expected safetensors dtype U8, got {meta_t['dtype']}")
        exp_full = tuple(dst_gpu.shape) if full_shape is None else full_shape
        if tuple(meta_t["shape"]) != exp_full:
            raise ValueError(f"{key}: expected shape {exp_full}, got {meta_t['shape']}")
        s_off, e_off = meta_t["data_offsets"]
        nbytes = int(e_off - s_off)
        fd = shard_fds[fn]
        mv_slice = cpu_mv[:nbytes]
        pos = 0
        while pos < nbytes:
            chunk = os.pread(fd, nbytes - pos, data_base + s_off + pos)
            if not chunk:
                raise IOError(f"Unexpected EOF reading {key} from {fn}")
            mv_slice[pos : pos + len(chunk)] = chunk
            pos += len(chunk)
        if row_slice is None and col_slice is None:
            if nbytes != int(dst_gpu.numel()):
                raise ValueError(f"{key}: expected {dst_gpu.numel()} bytes, got {nbytes}")
            dst_gpu.copy_(cpu_buf[:nbytes].view(dst_gpu.shape), non_blocking=False)
        else:
            full_t = cpu_buf[:nbytes].view(exp_full)
            part = full_t[row_slice if row_slice is not None else slice(None), col_slice if col_slice is not None else slice(None)].contiguous()
            if tuple(part.shape) != tuple(dst_gpu.shape):
                raise ValueError(f"{key}: sliced shape {tuple(part.shape)} != dst {tuple(dst_gpu.shape)}")
            dst_gpu.copy_(part, non_blocking=False)

    t_start = time.monotonic()
    new_blocks = list(weights.blocks)
    loaded_bytes = 0
    ones_cpu = torch.ones((EXPECTED_NUM_EXPERTS,), dtype=torch.float32, device=device)

    E, D, I = EXPECTED_NUM_EXPERTS, EXPECTED_LATENT_DIM, EXPECTED_INTER_DIM
    max_t_bytes = I * (D // 2)  # 1,572,864 B (w1 and w2 are equal size)
    # Single reusable 1.5 MiB staging buffer keeps CPU overhead negligible and avoids 59 GiB mmap.
    cpu_stage = torch.empty((max_t_bytes,), dtype=torch.uint8, pin_memory=False)
    cpu_mv = memoryview(cpu_stage.numpy())

    print(
        f"[ip652-mxfp4-bank] Loading {len(target_ranks)}/{len(UPSTREAM_MOE_LAYERS)} unmodified "
        f"MXFP4 MoE layers from {root} (direct pread + DONTNEED, w4a8_mx, clamped_relu2={EXPECTED_CLAMP_SCALE})...",
        flush=True,
    )
    try:
        for mrank, bidx in enumerate(moe_block_indices):
            if mrank not in target_ranks:
                continue
            ulid = UPSTREAM_MOE_LAYERS[mrank]
            tl0 = time.monotonic()
            _use_ws = os.environ.get("IP652_W4A8_WS", "0").strip() == "1"
            # Pre-allocate in unified memory; prepare_experts_weights repacks in place.
            w1 = persistent_empty((E, inter_local, D // 2), torch.uint8, device) if _use_ws else torch.empty((E, inter_local, D // 2), dtype=torch.uint8, device=device)
            s1 = torch.empty((E, inter_local, D // 32), dtype=torch.uint8, device=device)
            w2 = persistent_empty((E, D, inter_local // 2), torch.uint8, device=device) if _use_ws else torch.empty((E, D, inter_local // 2), dtype=torch.uint8, device=device)
            s2 = torch.empty((E, D, inter_local // 32), dtype=torch.uint8, device=device)
            touched_ranges: dict[str, tuple[int, int]] = {}
            for e in range(E):
                ep = f"layers.{ulid}.experts.{e}"
                _rs_w1 = slice(i0, i1) if world_size > 1 else None
                _cs_w2 = slice(i0 // 2, i1 // 2) if world_size > 1 else None
                _cs_s2 = slice(i0 // 32, i1 // 32) if world_size > 1 else None
                for suf, dst, fsh, rs, cs in (
                    ("w1.weight", w1[e], (I, D // 2), _rs_w1, None),
                    ("w1.weight_scale", s1[e], (I, D // 32), _rs_w1, None),
                    ("w2.weight", w2[e], (D, I // 2), None, _cs_w2),
                    ("w2.weight_scale", s2[e], (D, I // 32), None, _cs_s2),
                ):
                    key = f"{ep}.{suf}"
                    fn = wm[key]
                    data_base, hdr = shard_hdrs[fn]
                    s_off, e_off = hdr[key]["data_offsets"]
                    a0, a1 = data_base + s_off, data_base + e_off
                    prev = touched_ranges.get(fn)
                    touched_ranges[fn] = (a0, a1) if prev is None else (min(prev[0], a0), max(prev[1], a1))
                    _read_tensor_into(key, dst, cpu_stage, cpu_mv, full_shape=fsh, row_slice=rs, col_slice=cs)
            # Evict the layer's source bytes from Linux page cache immediately.
            for fn, (a0, a1) in touched_ranges.items():
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        os.posix_fadvise(shard_fds[fn], a0, a1 - a0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
            torch.cuda.synchronize(device)
            layer_bytes = int(w1.numel() + s1.numel() + w2.numel() + s2.numel())
            loaded_bytes += layer_bytes
            if _use_ws:
                from ._ip652_w4a8_ws import IP652WSBank, pack_sf_128x128
                _s1p_t = pack_sf_128x128(s1)
                _s1p = persistent_empty(_s1p_t.shape, torch.uint8, device)
                _s1p.copy_(_s1p_t)
                del s1, _s1p_t
                _s2p_t = pack_sf_128x128(s2)
                _s2p = persistent_empty(_s2p_t.shape, torch.uint8, device)
                _s2p.copy_(_s2p_t)
                del s2, _s2p_t
                for _t in (w1, _s1p, w2, _s2p):
                    record_numeric_tensor(_t)
                prepared = IP652WSBank(
                    w1=w1.view(E * I, D // 2),
                    s1_p=_s1p,
                    w2=w2.view(E * D, I // 2),
                    s2_p=_s2p,
                    num_experts=E,
                    hidden_size=D,
                    intermediate_size=I,
                )
                del w1, w2, _s1p, _s2p
            else:
                ones_l = persistent_copy(ones_cpu)
                record_numeric_tensor(ones_l)
                packed = moe.PackedWeights(
                    w13=w1,
                    w2=w2,
                    w13_block_scales=s1,
                    w2_block_scales=s2,
                    w13_global_scales=ones_l,
                    w2_global_scales=ones_l,
                )
                prepared = prepare_experts_weights(
                    plan=weight_plan,
                    weights=packed,
                    allocate=persistent_empty,
                )
                del w1, s1, w2, s2, packed
            torch.cuda.empty_cache()

            blk = new_blocks[bidx]
            new_ffn = replace(blk.ffn, experts=prepared, expert_trellis=None)
            new_blocks[bidx] = replace(blk, ffn=new_ffn)
            if mrank in (0, 6, 13, 20, 27) or len(target_ranks) <= 4:
                alloc_gib = torch.cuda.memory_allocated(device) / (1 << 30)
                print(
                    f"  [ip652-mxfp4-bank] moerank={mrank:2d} (block={bidx:2d} <-> upstream={ulid:2d}): "
                    f"{layer_bytes/1e9:.3f} GB in {time.monotonic()-tl0:.2f}s "
                    f"(cuda_alloc={alloc_gib:.2f} GiB, MemAvail={_mem_avail_gib():.2f} GiB)",
                    flush=True,
                )
    finally:
        for fd in shard_fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        del cpu_mv, cpu_stage

    dt = time.monotonic() - t_start
    print(
        f"[ip652-mxfp4-bank] Ready (TP={world_size} rank={rank}, inter_local={inter_local}): {len(target_ranks)} layers, {loaded_bytes/(1<<30):.3f} GiB "
        f"resident in {dt:.2f}s (decode/verify banks untouched on EXL3).",
        flush=True,
    )
    meta = dict(cfg)
    meta["loaded_bytes"] = loaded_bytes
    meta["load_seconds"] = round(dt, 3)
    return replace(weights, blocks=tuple(new_blocks)), meta
