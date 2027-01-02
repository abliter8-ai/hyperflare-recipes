"""Opt-in warp-specialized 288-thread W4A8 MXFP4xMXFP8 fused P1_q+P2 MoE (IP652_W4A8_WS=1).

Consumes unmodified upstream Mistral MXFP4 weights (Float4E2M1FN, 44.625 GiB across 28 layers,
zero b12x nibble-split repacking) with packed 128x128 UE8M0 scale atoms.
Single fused kernel (G=3 SMs/tile, NG=16 groups, 1.57 MiB x_ring + 8.4 MiB ring, L2-resident):
- Zero 154 MiB x_pad buffer, zero 308 MiB intermediate BF16 output.
- Direct red.relaxed.gpu.global.add.noftz.v4.bf16x2 scatter-add into output[M, 768].
- Device-side n_tiles_m + in-kernel counter/barrier resets -> 100% CUDA-Graph safe.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
import triton
import triton.language as tl

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm120_utils
import cutlass.utils.blockscaled_layout as bsu
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib import pipeline
from b12x._lib.intrinsics.atomics import red_add_global_v4_bf16x2
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    round_satfinite_bf16_f32,
)
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
    bfloat2_to_float2_scaled,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


@dsl_user_op
def _st_shared_bf16x2(saddr: Int32, a: Float32, b: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(saddr).ir_value(loc=loc, ip=ip), Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 p; cvt.rn.bf16x2.f32 p, $2, $1; st.shared.b32 [$0], p; }",
        "r,f,f",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _ld_global_acq_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(
        T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.acquire.gpu.b32 $0, [$1];", "=r,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    ))


@dsl_user_op
def _atom_add_rel_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(
        T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "atom.add.acq_rel.gpu.global.s32 $0, [$1], $2;", "=r,l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    ))


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [], "fence.acq_rel.gpu;", "",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [], "fence.proxy.async.global;", "",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _st_global_l2last_v4_u32(addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v0).ir_value(loc=loc, ip=ip),
         Uint32(v1).ir_value(loc=loc, ip=ip), Uint32(v2).ir_value(loc=loc, ip=ip), Uint32(v3).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
        "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol; }",
        "l,r,r,r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _st_global_l2last_u8(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 pol; createpolicy.fractional.L2::evict_last.b64 pol, 1.0; "
        "st.global.L1::no_allocate.L2::cache_hint.u8 [$0], $1, pol; }",
        "l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _ld_shared_i32(saddr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.inline_asm(
        T.i32(), [Int32(saddr).ir_value(loc=loc, ip=ip)],
        "ld.shared.b32 $0, [$1];", "=r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    ))


@dsl_user_op
def _st_shared_u32(saddr: Int32, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [Int32(saddr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;", "r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def _ld_global_u32_pred(gaddr: Int64, pred: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Int64(gaddr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; .reg .u32 v; mov.u32 v, 0; setp.ne.s32 p, $2, 0; @p ld.global.u32 v, [$1]; mov.u32 $0, v; }",
        "=r,l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    ))


@dsl_user_op
def _st_global_u32(gaddr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None, [Int64(gaddr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;", "l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@cute.jit
def _unpack_b(frg):
    w = cute.recast_tensor(frg, Uint32)
    w.store(w.load() * Uint32(4))


@cute.jit
def _clamp_relu2_exact(gate: Float32) -> Float32:
    out = Float32(0.0)
    if gate > Float32(0.0):
        clamped = round_satfinite_bf16_f32(Float32(16.0) * cute.math.tanh(gate * Float32(1.0 / 16.0), fastmath=True))
        rg = fmax_f32(clamped, Float32(0.0))
        out = rg * rg
    return out


def pack_sf_128x128(s_raw: torch.Tensor) -> torch.Tensor:
    """Repack (E, N, K//32) uint8 UE8M0 scales into (E * N//128 * K//128 * 512,) atom layout."""
    E, N, Kb = s_raw.shape
    assert N % 128 == 0 and Kb % 4 == 0, f"bad SF shape {tuple(s_raw.shape)}"
    return (
        s_raw.view(E, N // 128, 4, 32, Kb // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .view(-1)
    )


@dataclass(frozen=True)
class IP652WSBank:
    """Unmodified upstream MXFP4 weights (raw E2M1) + atom-packed UE8M0 scales."""
    w1: torch.Tensor       # (E*4096, 384) uint8 (raw Float4E2M1FN view)
    s1_p: torch.Tensor     # (E*32*6*512,) uint8
    w2: torch.Tensor       # (E*768, 2048) uint8 (raw Float4E2M1FN view)
    s2_p: torch.Tensor     # (E*6*32*512,) uint8
    num_experts: int = 512
    hidden_size: int = 768
    intermediate_size: int = 4096
    _is_ip652_ws: bool = True


# ---- Triton CUDA-Graph-safe routing kernels (~24 us/layer) ----

@triton.jit
def _ws_count_kernel(ids_ptr, counts_ptr, valid_ptr, n_total, topk: tl.constexpr, has_valid: tl.constexpr, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    mask = offs < n_total
    if has_valid:
        nv = tl.load(valid_ptr)
        tok = offs // topk
        mask = mask & (tok < nv)
    e = tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    tl.atomic_add(counts_ptr + e, 1, mask=mask)


@triton.jit
def _ws_prefix_kernel(counts_ptr, cnt_save_ptr, base_t_ptr, cur_off_ptr, n_tiles_ptr, bar_ptr, n_bar: tl.constexpr, E: tl.constexpr):
    offs = tl.arange(0, E)
    c = tl.load(counts_ptr + offs)
    pc = (c + 127) // 128
    bt = tl.cumsum(pc, axis=0) - pc
    tot = tl.sum(pc, axis=0)
    tl.store(cnt_save_ptr + offs, c)
    tl.store(base_t_ptr + offs, bt)
    tl.store(cur_off_ptr + offs, bt * 128)
    tl.store(counts_ptr + offs, 0)
    tl.store(n_tiles_ptr, tot)
    b_offs = tl.arange(0, 64)
    tl.store(bar_ptr + b_offs, 0, mask=b_offs < n_bar)


@triton.jit
def _ws_fill_tiles_pad_kernel(cnt_save_ptr, base_t_ptr, tile_e_ptr, tile_m_ptr, tok_map_ptr):
    e = tl.program_id(0)
    c = tl.load(cnt_save_ptr + e)
    if c == 0:
        return
    bt = tl.load(base_t_ptr + e)
    pc = (c + 127) // 128
    t_off = tl.arange(0, 128)
    # Write tile_e/tile_m for all tiles owned by expert e (pc <= 128 for up to 16K tok!)
    t_i = 0
    while t_i < pc:
        idx = t_i + t_off
        tm = idx < pc
        tl.store(tile_e_ptr + bt + idx, e, mask=tm)
        tl.store(tile_m_ptr + bt + idx, bt + idx, mask=tm)
        t_i += 128
    # Mark tail-tile padding rows as -1
    rem = c - (pc - 1) * 128
    pad_row = (bt + pc - 1) * 128 + t_off
    tl.store(tok_map_ptr + pad_row, -1, mask=t_off >= rem)


@triton.jit
def _ws_scatter_ids_kernel(ids_ptr, wt_ptr, cur_off_ptr, tok_map_ptr, tok_wt_ptr, valid_ptr, n_total, topk: tl.constexpr, has_valid: tl.constexpr, BS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BS + tl.arange(0, BS)
    mask = offs < n_total
    tok = offs // topk
    if has_valid:
        nv = tl.load(valid_ptr)
        mask = mask & (tok < nv)
    e = tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    w = tl.load(wt_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    pos = tl.atomic_add(cur_off_ptr + e, 1, mask=mask)
    tl.store(tok_map_ptr + pos, tok.to(tl.int32), mask=mask)
    tl.store(tok_wt_ptr + pos, w, mask=mask)


class _MegaW4A8Kernel:
    """288-thread (8 MMA + 1 DMA) G=3 NG=16 128x128x128 fused P1_q + P2 MoE kernel."""

    def __init__(self, G: int = 3, stride: int = 72):
        self.G = G
        self.NG = 48 // G
        self.ST = stride
        self.a_dtype = cutlass.Float8E4M3FN
        self.b_dtype = cutlass.Float4E2M1FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        self.sched_sync_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=288)
        self.epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=256)

    @cute.jit
    def __call__(self, mLatQ, mLatS, mXRing, mXSFRing, mW1, dW1SF, mW2, dW2SF, mRing, mRingSF, mOut, tok_map, tok_wt, tile_e, tile_m, bar, n_tiles_buf, stream):
        mma_op = cute.nvgpu.warp.MmaMXF8F6F4Op(self.a_dtype, self.b_dtype, Float32, self.sf_dtype)
        tiled_mma = cute.make_tiled_mma(
            mma_op,
            cute.make_ordered_layout((4, 2, 1), order=(0, 1, 2)),
            permutation_mnk=sm120_utils.get_permutation_mnk((128, 128, 128), 32, True),
        )
        sA_l = cute.tile_to_shape(cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, self.a_dtype, 128), self.a_dtype), (128, 128, 2), order=(0, 1, 2))
        sB_l = cute.tile_to_shape(cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, cutlass.Int8, 128), cutlass.Int8), (128, 128, 2), order=(0, 1, 2))
        sSFA_l = cute.append(cute.slice_(bsu.sm120_make_smem_layout_sfa(tiled_mma, (128, 128, 128), 32, 1), (None, None, 0)), cute.make_layout(2, stride=512))
        sSFB_l = cute.append(cute.slice_(bsu.sm120_make_smem_layout_sfb(tiled_mma, (128, 128, 128), 32, 1), (None, None, 0)), cute.make_layout(2, stride=512))
        sC_l = cute.tile_to_shape(cute.nvgpu.warpgroup.make_smem_layout_atom(
            sm90_utils.get_smem_layout_atom(utils.LayoutEnum.ROW_MAJOR, BFloat16, 64), BFloat16), (64, 64, 2), order=(0, 1, 2))
        tma_x, tma_tX = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mXRing, cute.slice_(sA_l, (None, None, 0)), (128, 128), num_multicast=1)
        tma_r, tma_tR = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mRing, cute.slice_(sA_l, (None, None, 0)), (128, 128), num_multicast=1)
        tma_w1, tma_tW1 = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mW1, cute.slice_(sB_l, (None, None, 0)), (128, 128), num_multicast=1, internal_type=cutlass.Int8)
        tma_w2, tma_tW2 = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mW2, cute.slice_(sB_l, (None, None, 0)), (128, 128), num_multicast=1, internal_type=cutlass.Int8)
        sc_elems = max(cute.cosize(sC_l), 128 * self.ST)

        @cute.struct
        class SS:
            sA: cute.struct.Align[cute.struct.MemRange[self.a_dtype, cute.cosize(sA_l)], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, cute.cosize(sB_l)], 1024]
            sC: cute.struct.Align[cute.struct.MemRange[BFloat16, sc_elems], 1024]
            sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sSFA_l)], 128]
            sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sSFB_l)], 128]
            sTok: cute.struct.Align[cute.struct.MemRange[Int32, 128], 128]
            mbar: cute.struct.MemRange[Int64, 4]

        self.SS = SS
        self.kernel(
            tiled_mma, tma_x, tma_tX, tma_r, tma_tR, tma_w1, tma_tW1, tma_w2, tma_tW2,
            mLatQ, mLatS, mXRing, mXSFRing, dW1SF, dW2SF, mRing, mRingSF, mOut,
            tok_map, tok_wt, tile_e, tile_m, bar, n_tiles_buf,
            sA_l, sB_l, sC_l, sSFA_l, sSFB_l,
        ).launch(grid=(self.G * self.NG, 1, 1), block=(288, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self, tiled_mma, tma_x, tma_tX, tma_r, tma_tR, tma_w1, tma_tW1, tma_w2, tma_tW2,
        mLatQ, mLatS, mXRing, mXSFRing, dW1SF, dW2SF, mRing, mRingSF, mOut,
        tok_map, tok_wt, tile_e, tile_m, bar, n_tiles_buf,
        sA_l, sB_l, sC_l, sSFA_l, sSFB_l,
    ):
        tidx = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx & Int32(31)
        G_C = self.G
        NG_C = self.NG
        ST = Int32(self.ST)
        grp = bid // Int32(G_C)
        rk = bid - grp * Int32(G_C)
        n_tiles_m = n_tiles_buf[Int32(0)]
        if warp_idx == Int32(0):
            cpasync.prefetch_descriptor(tma_x)
            cpasync.prefetch_descriptor(tma_r)
            cpasync.prefetch_descriptor(tma_w1)
            cpasync.prefetch_descriptor(tma_w2)
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(self.SS)
        pipe = pipeline.PipelineTmaAsync.create(
            num_stages=2,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
            tx_count=128 * 128 + 128 * 64,
            barrier_storage=st.mbar.data_ptr(),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        sA = st.sA.get_tensor(sA_l.outer, swizzle=sA_l.inner)
        sB = st.sB.get_tensor(sB_l.outer, swizzle=sB_l.inner)
        sC_base = shared_ptr_to_u32(st.sC.data_ptr())
        sTok_base = shared_ptr_to_u32(st.sTok.data_ptr())
        sSFA = st.sSFA.get_tensor(sSFA_l)
        sSFB = st.sSFB.get_tensor(sSFB_l)
        ssfa_base = shared_ptr_to_u32(st.sSFA.data_ptr())
        ssfb_base = shared_ptr_to_u32(st.sSFB.data_ptr())
        gX_all = cute.local_tile(tma_tX, (128, 128), (None, None))
        gR_all = cute.local_tile(tma_tR, (128, 128), (None, None))
        gW1_all = cute.local_tile(tma_tW1, (128, 128), (None, None))
        gW2_all = cute.local_tile(tma_tW2, (128, 128), (None, None))
        bar_p0_addr = get_ptr_as_int64(bar, grp)
        bar_p1_addr = get_ptr_as_int64(bar, Int32(NG_C) + grp)
        bar_p2_addr = get_ptr_as_int64(bar, Int32(2 * NG_C) + grp)
        cute.arch.sync_threads()

        if warp_idx == Int32(8):
            cute.arch.setmaxregister_decrease(40)
            tAsA_x, tAgX = cpasync.tma_partition(tma_x, Int32(0), cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gX_all, 0, 2))
            tAsA_r, tAgR = cpasync.tma_partition(tma_r, Int32(0), cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gR_all, 0, 2))
            tBsB_1, tBgW1 = cpasync.tma_partition(tma_w1, Int32(0), cute.make_layout(1), cute.group_modes(sB, 0, 2), cute.group_modes(gW1_all, 0, 2))
            tBsB_2, tBgW2 = cpasync.tma_partition(tma_w2, Int32(0), cute.make_layout(1), cute.group_modes(sB, 0, 2), cute.group_modes(gW2_all, 0, 2))
            ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 2)
            tm_i = grp
            target = Int32(G_C)
            while tm_i < n_tiles_m:
                e_id = tile_e[tm_i]
                self.sched_sync_barrier.arrive_and_wait()
                if lane == Int32(0):
                    _fence_proxy_async_global()
                    _fence_acq_rel_gpu()
                    _atom_add_rel_i32(bar_p0_addr, Int32(1))
                    while _ld_global_acq_i32(bar_p0_addr) < target:
                        pass
                cute.arch.sync_warp()
                sfa_b1 = grp * Int32(6 * 512) + lane * Int32(16)
                bn1 = rk
                while bn1 < Int32(32):
                    bn_g = e_id * Int32(32) + bn1
                    sfb_b1 = bn_g * Int32(6 * 512) + lane * Int32(16)
                    for k in cutlass.range_constexpr(6):
                        pipe.producer_acquire(ps)
                        cute.arch.fence_view_async_shared()
                        mb = pipe.producer_get_barrier(ps)
                        st_i = ps.index
                        cute.copy(tma_x, tAgX[(None, grp, k)], tAsA_x[(None, st_i)], tma_bar_ptr=mb)
                        cute.copy(tma_w1, tBgW1[(None, bn_g, k)], tBsB_1[(None, st_i)], tma_bar_ptr=mb)
                        a0, a1, a2, a3 = ld_global_v4_u32(get_ptr_as_int64(mXSFRing, sfa_b1 + Int32(k * 512)))
                        b0, b1, b2, b3 = ld_global_v4_u32(get_ptr_as_int64(dW1SF, sfb_b1 + Int32(k * 512)))
                        st_shared_v4_u32(ssfa_base + st_i * Int32(512) + lane * Int32(16), a0, a1, a2, a3)
                        st_shared_v4_u32(ssfb_base + st_i * Int32(512) + lane * Int32(16), b0, b1, b2, b3)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb)
                        ps.advance()
                    bn1 += Int32(G_C)
                self.sched_sync_barrier.arrive_and_wait()
                if lane == Int32(0):
                    _fence_proxy_async_global()
                    _fence_acq_rel_gpu()
                    _atom_add_rel_i32(bar_p1_addr, Int32(1))
                    while _ld_global_acq_i32(bar_p1_addr) < target:
                        pass
                cute.arch.sync_warp()
                sfa_b2 = grp * Int32(32 * 512) + lane * Int32(16)
                bn2 = rk
                while bn2 < Int32(6):
                    bn_g = e_id * Int32(6) + bn2
                    sfb_b2 = bn_g * Int32(32 * 512) + lane * Int32(16)
                    for k in range(32):
                        pipe.producer_acquire(ps)
                        cute.arch.fence_view_async_shared()
                        mb = pipe.producer_get_barrier(ps)
                        st_i = ps.index
                        cute.copy(tma_r, tAgR[(None, grp, k)], tAsA_r[(None, st_i)], tma_bar_ptr=mb)
                        cute.copy(tma_w2, tBgW2[(None, bn_g, k)], tBsB_2[(None, st_i)], tma_bar_ptr=mb)
                        a0, a1, a2, a3 = ld_global_v4_u32(get_ptr_as_int64(mRingSF, sfa_b2 + k * Int32(512)))
                        b0, b1, b2, b3 = ld_global_v4_u32(get_ptr_as_int64(dW2SF, sfb_b2 + k * Int32(512)))
                        st_shared_v4_u32(ssfa_base + st_i * Int32(512) + lane * Int32(16), a0, a1, a2, a3)
                        st_shared_v4_u32(ssfb_base + st_i * Int32(512) + lane * Int32(16), b0, b1, b2, b3)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(mb)
                        ps.advance()
                    bn2 += Int32(G_C)
                self.sched_sync_barrier.arrive_and_wait()
                if lane == Int32(0):
                    _atom_add_rel_i32(bar_p2_addr, Int32(1))
                    while _ld_global_acq_i32(bar_p2_addr) < target:
                        pass
                cute.arch.sync_warp()
                target += Int32(G_C)
                tm_i += Int32(NG_C)
            pipe.producer_tail(ps)
        elif warp_idx < Int32(8):
            cute.arch.setmaxregister_increase(232)
            thr = tiled_mma.get_slice(tidx)
            tCsA = thr.partition_A(sA)
            tCsB = thr.partition_B(sB)
            tCrA_t = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
            tCrB_t = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
            tCrSFA = sm120_utils.partition_fragment_SFA(sSFA[None, None, 0], thr, tidx)
            tCrSFB = sm120_utils.partition_fragment_SFB(sSFB[None, None, 0], thr, tidx)
            tCrA_1k = cute.make_rmem_tensor(cute.make_layout((tCrA_t.shape[0], tCrA_t.shape[1], 2)), self.a_dtype)
            tCrB_1k = cute.make_rmem_tensor(cute.make_layout((tCrB_t.shape[0], tCrB_t.shape[1], 2)), cutlass.Int8)
            s2r_a = cute.make_tiled_copy_A(cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), self.a_dtype), tiled_mma)
            s2r_b = cute.make_tiled_copy_B(cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x16x8bOp(False, 4, unpack_bits=4), cutlass.Int8), tiled_mma)
            sf_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.sf_dtype)
            s2r_sfa = cute.make_tiled_copy(sf_atom, sm120_utils.get_layoutSFA_TV(tiled_mma), (cute.size(tiled_mma.permutation_mnk[0]), cute.size(tiled_mma.permutation_mnk[2])))
            s2r_sfb = cute.make_tiled_copy(sf_atom, sm120_utils.get_layoutSFB_TV(tiled_mma), (cute.size(tiled_mma.permutation_mnk[1]), cute.size(tiled_mma.permutation_mnk[2])))
            ta, tb = s2r_a.get_slice(tidx), s2r_b.get_slice(tidx)
            tsfa, tsfb = s2r_sfa.get_slice(tidx), s2r_sfb.get_slice(tidx)
            tCrA_v, tCrB_v = ta.retile(tCrA_1k), tb.retile(tCrB_1k)
            tCsA_v, tCsB_v = ta.partition_S(sA), tb.partition_S(sB)
            tCsSFA_v, tCsSFB_v = tsfa.partition_S(sSFA), tsfb.partition_S(sSFB)
            tCrSFA_v, tCrSFB_v = tsfa.retile(tCrSFA), tsfb.retile(tCrSFB)
            acc = tiled_mma.make_fragment_C(thr.partition_C(cute.local_tile(mOut, (128, 128), (0, 0))))
            cs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)
            tm_i = grp
            wm = warp_idx & Int32(3)
            wn = warp_idx >> Int32(2)
            l4 = lane >> Int32(2)
            lc = (lane & Int32(3)) << Int32(1)
            while tm_i < n_tiles_m:
                bm_phys = tile_m[tm_i]
                if tidx < Int32(128):
                    _st_shared_u32(sTok_base + tidx * Int32(4), Uint32(tok_map[bm_phys * Int32(128) + tidx]))
                self.epilog_sync_barrier.arrive_and_wait()
                c_vec = (tidx & Int32(15)) << Int32(4)
                r_g0 = tidx >> Int32(4)
                for rp in cutlass.range_constexpr(3):
                    rr = rk * Int32(48) + r_g0 + Int32(rp * 16)
                    if rr < Int32(128):
                        tok = _ld_shared_i32(sTok_base + rr * Int32(4))
                        pred = tok >= Int32(0)
                        safe_tok = tok if pred else Int32(0)
                        dst_row = grp * Int32(128) + rr
                        for cp in cutlass.range_constexpr(3):
                            cc = Int32(cp * 256) + c_vec
                            if pred:
                                v0, v1, v2, v3 = ld_global_v4_u32(get_ptr_as_int64(mLatQ, safe_tok * Int32(768) + cc))
                                _st_global_l2last_v4_u32(get_ptr_as_int64(mXRing, dst_row * Int32(768) + cc), v0, v1, v2, v3)
                            else:
                                _st_global_l2last_v4_u32(get_ptr_as_int64(mXRing, dst_row * Int32(768) + cc), Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                idx_sf = rk * Int32(256) + tidx
                rr = idx_sf // Int32(6)
                kk = idx_sf - rr * Int32(6)
                tok = _ld_shared_i32(sTok_base + rr * Int32(4))
                pred = Int32(1) if tok >= Int32(0) else Int32(0)
                safe_tok = tok if tok >= Int32(0) else Int32(0)
                sv = _ld_global_u32_pred(get_ptr_as_int64(mLatS, safe_tok * Int32(24) + kk * Int32(4)), pred)
                sf_off = (grp * Int32(6) + kk) * Int32(512) + (rr & Int32(31)) * Int32(16) + (rr >> Int32(5)) * Int32(4)
                _st_global_u32(get_ptr_as_int64(mXSFRing, sf_off), sv)
                self.sched_sync_barrier.arrive_and_wait()

                bn1 = rk
                while bn1 < Int32(32):
                    acc.fill(0.0)
                    pipe.consumer_wait(cs)
                    st_i = cs.index
                    cute.copy(s2r_sfa, cute.filter_zeros(tCsSFA_v[None, None, None, st_i]), cute.filter_zeros(tCrSFA_v))
                    cute.copy(s2r_sfb, cute.filter_zeros(tCsSFB_v[None, None, None, st_i]), cute.filter_zeros(tCrSFB_v))
                    cute.copy(s2r_a, tCsA_v[None, None, 0, st_i], tCrA_v[None, None, 0])
                    cute.copy(s2r_b, tCsB_v[None, None, 0, st_i], tCrB_v[None, None, 0])
                    _unpack_b(tCrB_1k[None, None, 0])
                    for k in cutlass.range_constexpr(5):
                        st_i = cs.index
                        for kb in cutlass.range_constexpr(3):
                            cur = kb & 1
                            nxt = (kb + 1) & 1
                            cute.copy(s2r_a, tCsA_v[None, None, kb + 1, st_i], tCrA_v[None, None, nxt])
                            cute.copy(s2r_b, tCsB_v[None, None, kb + 1, st_i], tCrB_v[None, None, nxt])
                            _unpack_b(tCrB_1k[None, None, nxt])
                            cute.gemm(tiled_mma, acc, [tCrA_1k[None, None, cur], tCrSFA[None, None, kb]], [cute.recast_tensor(tCrB_1k[None, None, cur], self.b_dtype), tCrSFB[None, None, kb]], acc)
                        pipe.consumer_release(cs)
                        cs.advance()
                        cute.gemm(tiled_mma, acc, [tCrA_1k[None, None, 1], tCrSFA[None, None, 3]], [cute.recast_tensor(tCrB_1k[None, None, 1], self.b_dtype), tCrSFB[None, None, 3]], acc)
                        pipe.consumer_wait(cs)
                        st_i = cs.index
                        cute.copy(s2r_sfa, cute.filter_zeros(tCsSFA_v[None, None, None, st_i]), cute.filter_zeros(tCrSFA_v))
                        cute.copy(s2r_sfb, cute.filter_zeros(tCsSFB_v[None, None, None, st_i]), cute.filter_zeros(tCrSFB_v))
                        cute.copy(s2r_a, tCsA_v[None, None, 0, st_i], tCrA_v[None, None, 0])
                        cute.copy(s2r_b, tCsB_v[None, None, 0, st_i], tCrB_v[None, None, 0])
                        _unpack_b(tCrB_1k[None, None, 0])
                    st_i = cs.index
                    for kb in cutlass.range_constexpr(3):
                        cur = kb & 1
                        nxt = (kb + 1) & 1
                        cute.copy(s2r_a, tCsA_v[None, None, kb + 1, st_i], tCrA_v[None, None, nxt])
                        cute.copy(s2r_b, tCsB_v[None, None, kb + 1, st_i], tCrB_v[None, None, nxt])
                        _unpack_b(tCrB_1k[None, None, nxt])
                        cute.gemm(tiled_mma, acc, [tCrA_1k[None, None, cur], tCrSFA[None, None, kb]], [cute.recast_tensor(tCrB_1k[None, None, cur], self.b_dtype), tCrSFB[None, None, kb]], acc)
                    pipe.consumer_release(cs)
                    cs.advance()
                    cute.gemm(tiled_mma, acc, [tCrA_1k[None, None, 1], tCrSFA[None, None, 3]], [cute.recast_tensor(tCrB_1k[None, None, 1], self.b_dtype), tCrSFB[None, None, 3]], acc)
                    sf_atom_base = (grp * Int32(32) + bn1) * Int32(512)
                    for n_half in cutlass.range_constexpr(2):
                        self.epilog_sync_barrier.arrive_and_wait()
                        for mi in cutlass.range_constexpr(2):
                            for rh in cutlass.range_constexpr(2):
                                row_l = wm * Int32(16) + Int32(mi * 64 + rh * 8) + l4
                                for nj in cutlass.range_constexpr(4):
                                    ni = n_half * 4 + nj
                                    col_l = wn * Int32(16) + Int32((nj & 1) * 8 + (nj >> 1) * 32) + lc
                                    _st_shared_bf16x2(sC_base + (row_l * ST + col_l) * Int32(2), _clamp_relu2_exact(acc[(rh * 2, mi, ni)]), _clamp_relu2_exact(acc[(rh * 2 + 1, mi, ni)]))
                        self.epilog_sync_barrier.arrive_and_wait()
                        row_q = tidx >> Int32(1)
                        blk_q = tidx & Int32(1)
                        s_rp = sC_base + (row_q * ST + blk_q * Int32(32)) * Int32(2)
                        p0, p1, p2, p3 = ld_shared_v4_u32(s_rp + Int32(0))
                        p4, p5, p6, p7 = ld_shared_v4_u32(s_rp + Int32(16))
                        p8, p9, p10, p11 = ld_shared_v4_u32(s_rp + Int32(32))
                        p12, p13, p14, p15 = ld_shared_v4_u32(s_rp + Int32(48))
                        mx = bfloat2_hmax2(bfloat2_hmax2(bfloat2_hmax2(p0, p1), bfloat2_hmax2(p2, p3)), bfloat2_hmax2(bfloat2_hmax2(p4, p5), bfloat2_hmax2(p6, p7)))
                        mx2 = bfloat2_hmax2(bfloat2_hmax2(bfloat2_hmax2(p8, p9), bfloat2_hmax2(p10, p11)), bfloat2_hmax2(bfloat2_hmax2(p12, p13), bfloat2_hmax2(p14, p15)))
                        am = bfloat2_hmax_to_f32(bfloat2_hmax2(mx, mx2))
                        sc_f32, sc_u8 = pow2_ceil_ue8m0(am * Float32(1.0 / 448.0))
                        inv = (Float32(1.0) / sc_f32) if am > Float32(0.0) else Float32(0.0)
                        g_base = (grp * Int32(128) + row_q) * Int32(4096) + bn1 * Int32(128) + Int32(n_half * 64) + blk_q * Int32(32)
                        a0, b0 = bfloat2_to_float2_scaled(p0, inv); c0, d0 = bfloat2_to_float2_scaled(p1, inv)
                        a1, b1 = bfloat2_to_float2_scaled(p2, inv); c1, d1 = bfloat2_to_float2_scaled(p3, inv)
                        a2, b2 = bfloat2_to_float2_scaled(p4, inv); c2, d2 = bfloat2_to_float2_scaled(p5, inv)
                        a3, b3 = bfloat2_to_float2_scaled(p6, inv); c3, d3 = bfloat2_to_float2_scaled(p7, inv)
                        q00 = cvt_f32x4_to_e4m3x4(a0, b0, c0, d0); q01 = cvt_f32x4_to_e4m3x4(a1, b1, c1, d1)
                        q02 = cvt_f32x4_to_e4m3x4(a2, b2, c2, d2); q03 = cvt_f32x4_to_e4m3x4(a3, b3, c3, d3)
                        a4, b4 = bfloat2_to_float2_scaled(p8, inv); c4, d4 = bfloat2_to_float2_scaled(p9, inv)
                        a5, b5 = bfloat2_to_float2_scaled(p10, inv); c5, d5 = bfloat2_to_float2_scaled(p11, inv)
                        a6, b6 = bfloat2_to_float2_scaled(p12, inv); c6, d6 = bfloat2_to_float2_scaled(p13, inv)
                        a7, b7 = bfloat2_to_float2_scaled(p14, inv); c7, d7 = bfloat2_to_float2_scaled(p15, inv)
                        q10 = cvt_f32x4_to_e4m3x4(a4, b4, c4, d4); q11 = cvt_f32x4_to_e4m3x4(a5, b5, c5, d5)
                        q12 = cvt_f32x4_to_e4m3x4(a6, b6, c6, d6); q13 = cvt_f32x4_to_e4m3x4(a7, b7, c7, d7)
                        sf_off = sf_atom_base + (row_q & Int32(31)) * Int32(16) + (row_q >> Int32(5)) * Int32(4) + Int32(n_half * 2) + blk_q
                        _st_global_l2last_v4_u32(get_ptr_as_int64(mRing, g_base), q00, q01, q02, q03)
                        _st_global_l2last_v4_u32(get_ptr_as_int64(mRing, g_base + Int32(16)), q10, q11, q12, q13)
                        _st_global_l2last_u8(get_ptr_as_int64(mRingSF, sf_off), sc_u8 if am > Float32(0.0) else Uint32(0))
                    bn1 += Int32(G_C)
                self.sched_sync_barrier.arrive_and_wait()
                bn2 = rk
                while bn2 < Int32(6):
                    acc.fill(0.0)
                    pipe.consumer_wait(cs)
                    st_i = cs.index
                    cute.copy(s2r_sfa, cute.filter_zeros(tCsSFA_v[None, None, None, st_i]), cute.filter_zeros(tCrSFA_v))
                    cute.copy(s2r_sfb, cute.filter_zeros(tCsSFB_v[None, None, None, st_i]), cute.filter_zeros(tCrSFB_v))
                    cute.copy(s2r_a, tCsA_v[None, None, 0, st_i], tCrA_v[None, None, 0])
                    cute.copy(s2r_b, tCsB_v[None, None, 0, st_i], tCrB_v[None, None, 0])
                    _unpack_b(tCrB_1k[None, None, 0])
                    for k in range(31):
                        st_i = cs.index
                        for kb in cutlass.range_constexpr(3):
                            cur = kb & 1
                            nxt = (kb + 1) & 1
                            cute.copy(s2r_a, tCsA_v[None, None, kb + 1, st_i], tCrA_v[None, None, nxt])
                            cute.copy(s2r_b, tCsB_v[None, None, kb + 1, st_i], tCrB_v[None, None, nxt])
                            _unpack_b(tCrB_1k[None, None, nxt])
                            cute.gemm(tiled_mma, acc, [tCrA_1k[None, None, cur], tCrSFA[None, None, kb]], [cute.recast_tensor(tCrB_1k[None, None, cur], self.b_dtype), tCrSFB[None, None, kb]], acc)
                        pipe.consumer_release(cs)
                        cs.advance()
                        cute.gemm(tiled_mma, acc, [tCrA_1k[None, None, 1], tCrSFA[None, None, 3]], [cute.recast_tensor(tCrB_1k[None, None, 1], self.b_dtype), tCrSFB[None, None, 3]], acc)
                        pipe.consumer_wait(cs)
                        st_i = cs.index
                        cute.copy(s2r_sfa, cute.filter_zeros(tCsSFA_v[None, None, None, st_i]), cute.filter_zeros(tCrSFA_v))
                        cute.copy(s2r_sfb, cute.filter_zeros(tCsSFB_v[None, None, None, st_i]), cute.filter_zeros(tCrSFB_v))
                        cute.copy(s2r_a, tCsA_v[None, None, 0, st_i], tCrA_v[None, None, 0])
                        cute.copy(s2r_b, tCsB_v[None, None, 0, st_i], tCrB_v[None, None, 0])
                        _unpack_b(tCrB_1k[None, None, 0])
                    st_i = cs.index
                    for kb in cutlass.range_constexpr(3):
                        cur = kb & 1
                        nxt = (kb + 1) & 1
                        cute.copy(s2r_a, tCsA_v[None, None, kb + 1, st_i], tCrA_v[None, None, nxt])
                        cute.copy(s2r_b, tCsB_v[None, None, kb + 1, st_i], tCrB_v[None, None, nxt])
                        _unpack_b(tCrB_1k[None, None, nxt])
                        cute.gemm(tiled_mma, acc, [tCrA_1k[None, None, cur], tCrSFA[None, None, kb]], [cute.recast_tensor(tCrB_1k[None, None, cur], self.b_dtype), tCrSFB[None, None, kb]], acc)
                    pipe.consumer_release(cs)
                    cs.advance()
                    cute.gemm(tiled_mma, acc, [tCrA_1k[None, None, 1], tCrSFA[None, None, 3]], [cute.recast_tensor(tCrB_1k[None, None, 1], self.b_dtype), tCrSFB[None, None, 3]], acc)
                    for n_half in cutlass.range_constexpr(2):
                        self.epilog_sync_barrier.arrive_and_wait()
                        for mi in cutlass.range_constexpr(2):
                            for rh in cutlass.range_constexpr(2):
                                row_l = wm * Int32(16) + Int32(mi * 64 + rh * 8) + l4
                                w_tok = tok_wt[bm_phys * Int32(128) + row_l]
                                for nj in cutlass.range_constexpr(4):
                                    ni = n_half * 4 + nj
                                    col_l = wn * Int32(16) + Int32((nj & 1) * 8 + (nj >> 1) * 32) + lc
                                    _st_shared_bf16x2(
                                        sC_base + (row_l * ST + col_l) * Int32(2),
                                        acc[(rh * 2, mi, ni)] * w_tok,
                                        acc[(rh * 2 + 1, mi, ni)] * w_tok,
                                    )
                        self.epilog_sync_barrier.arrive_and_wait()
                        col_o = (tidx & Int32(7)) << Int32(3)
                        r0 = tidx >> Int32(3)
                        for rp in cutlass.range_constexpr(4):
                            rr = r0 + Int32(rp * 32)
                            dst_row = _ld_shared_i32(sTok_base + rr * Int32(4))
                            if dst_row >= Int32(0):
                                v0, v1, v2, v3 = ld_shared_v4_u32(sC_base + (rr * ST + col_o) * Int32(2))
                                red_add_global_v4_bf16x2(
                                    get_ptr_as_int64(mOut, dst_row * Int32(768) + bn2 * Int32(128) + Int32(n_half * 64) + col_o),
                                    v0, v1, v2, v3,
                                )
                    bn2 += Int32(G_C)
                self.sched_sync_barrier.arrive_and_wait()
                tm_i += Int32(NG_C)


_KERNEL_OBJ = _MegaW4A8Kernel(G=3, stride=72)
_COMPILED_CACHE: dict[tuple[int, int, int, int], Any] = {}
_WS_CACHE: dict[tuple[int, int], dict[str, torch.Tensor]] = {}


def _ptr(t: torch.Tensor, dt):
    return make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


@cute.jit
def _launch_ws(
    plq: cute.Pointer, pls: cute.Pointer, pxr: cute.Pointer, pxsr: cute.Pointer,
    pw1: cute.Pointer, pw1sf: cute.Pointer, pw2: cute.Pointer, pw2sf: cute.Pointer,
    pr: cute.Pointer, prsf: cute.Pointer, po: cute.Pointer,
    ptm_: cute.Pointer, ptw_: cute.Pointer, pte: cute.Pointer, ptm: cute.Pointer,
    pbar: cute.Pointer, pnt: cute.Pointer, n_tok: Int32, max_rows: Int32, max_tiles: Int32, st_,
):
    _KERNEL_OBJ(
        cute.make_tensor(plq, cute.make_layout((n_tok, 768), stride=(768, 1))),
        cute.make_tensor(pls, cute.make_layout((n_tok, 24), stride=(24, 1))),
        cute.make_tensor(pxr, cute.make_layout((16 * 128, 768), stride=(768, 1))),
        cute.make_tensor(pxsr, cute.make_layout((16 * 6 * 512,), stride=(1,))),
        cute.make_tensor(pw1, cute.make_layout((512 * 4096, 768), stride=(768, 1))),
        cute.make_tensor(pw1sf, cute.make_layout((512 * 32 * 6 * 512,), stride=(1,))),
        cute.make_tensor(pw2, cute.make_layout((512 * 768, 4096), stride=(4096, 1))),
        cute.make_tensor(pw2sf, cute.make_layout((512 * 6 * 32 * 512,), stride=(1,))),
        cute.make_tensor(pr, cute.make_layout((16 * 128, 4096), stride=(4096, 1))),
        cute.make_tensor(prsf, cute.make_layout((16 * 32 * 512,), stride=(1,))),
        cute.make_tensor(po, cute.make_layout((n_tok, 768), stride=(768, 1))),
        cute.make_tensor(ptm_, cute.make_layout((max_rows,), stride=(1,))),
        cute.make_tensor(ptw_, cute.make_layout((max_rows,), stride=(1,))),
        cute.make_tensor(pte, cute.make_layout((max_tiles,), stride=(1,))),
        cute.make_tensor(ptm, cute.make_layout((max_tiles,), stride=(1,))),
        cute.make_tensor(pbar, cute.make_layout((48,), stride=(1,))),
        cute.make_tensor(pnt, cute.make_layout((1,), stride=(1,))),
        st_,
    )


def _get_ws(device: torch.device, max_tiles: int) -> dict[str, torch.Tensor]:
    key = (device.index or 0, max_tiles)
    ws = _WS_CACHE.get(key)
    if ws is None:
        max_rows = max_tiles * 128
        ws = {
            "x_ring": torch.zeros((16 * 128, 768), dtype=torch.uint8, device=device),
            "xsf_ring": torch.zeros((16 * 6 * 512,), dtype=torch.uint8, device=device),
            "ring": torch.zeros((16 * 128, 4096), dtype=torch.uint8, device=device),
            "ring_sf": torch.zeros((16 * 32 * 512,), dtype=torch.uint8, device=device),
            "counts": torch.zeros((512,), dtype=torch.int32, device=device),
            "cnt_save": torch.zeros((512,), dtype=torch.int32, device=device),
            "base_t": torch.zeros((512,), dtype=torch.int32, device=device),
            "cur_off": torch.zeros((512,), dtype=torch.int32, device=device),
            "n_tiles_buf": torch.zeros((1,), dtype=torch.int32, device=device),
            "bar": torch.zeros((64,), dtype=torch.int32, device=device),
            "tile_e": torch.zeros((max_tiles,), dtype=torch.int32, device=device),
            "tile_m": torch.zeros((max_tiles,), dtype=torch.int32, device=device),
            "tok_map": torch.full((max_rows,), -1, dtype=torch.int32, device=device),
            "tok_wt": torch.zeros((max_rows,), dtype=torch.float32, device=device),
        }
        _WS_CACHE[key] = ws
    return ws


class IP652WSRoutedExperts:
    """Drop-in replacement for PreparedRoutedExperts when IP652_W4A8_WS=1."""

    _is_tiered_routed_experts = False

    def __init__(
        self,
        lat_q: torch.Tensor,
        lat_s: torch.Tensor,
        bank: IP652WSBank,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        num_valid_tokens: torch.Tensor | None = None,
        device: torch.device | None = None,
    ):
        self.lat_q = lat_q
        self.lat_s = lat_s
        self.bank = bank
        self.topk_ids = topk_ids
        self.topk_weights = topk_weights
        self.output = output
        self.num_valid_tokens = num_valid_tokens
        self.device = lat_q.device if device is None else device
        self.n_tok = int(lat_q.shape[0])
        self.topk = int(topk_ids.shape[1])
        self.n_total = self.n_tok * self.topk
        self.max_tiles = (self.n_total + 127) // 128 + 512
        self.max_rows = self.max_tiles * 128
        self.ws = _get_ws(self.device, self.max_tiles)
        self.has_valid = num_valid_tokens is not None
        self.valid_buf = num_valid_tokens if num_valid_tokens is not None else self.ws["n_tiles_buf"]
        ckey = (self.device.index or 0, self.n_tok, self.max_tiles, int(bank.num_experts))
        ck = _COMPILED_CACHE.get(ckey)
        if ck is None:
            ck = cute.compile(
                _launch_ws,
                _ptr(self.lat_q, cutlass.Float8E4M3FN),
                _ptr(self.lat_s, cutlass.Uint8),
                _ptr(self.ws["x_ring"], cutlass.Float8E4M3FN),
                _ptr(self.ws["xsf_ring"], cutlass.Float8E8M0FNU),
                _ptr(bank.w1, cutlass.Float4E2M1FN),
                _ptr(bank.s1_p, cutlass.Float8E8M0FNU),
                _ptr(bank.w2, cutlass.Float4E2M1FN),
                _ptr(bank.s2_p, cutlass.Float8E8M0FNU),
                _ptr(self.ws["ring"], cutlass.Float8E4M3FN),
                _ptr(self.ws["ring_sf"], cutlass.Uint8),
                _ptr(self.output, BFloat16),
                _ptr(self.ws["tok_map"], Int32),
                _ptr(self.ws["tok_wt"], Float32),
                _ptr(self.ws["tile_e"], Int32),
                _ptr(self.ws["tile_m"], Int32),
                _ptr(self.ws["bar"], Int32),
                _ptr(self.ws["n_tiles_buf"], Int32),
                Int32(self.n_tok),
                Int32(self.max_rows),
                Int32(self.max_tiles),
                current_cuda_stream(),
            )
            _COMPILED_CACHE[ckey] = ck
        self._compiled = ck

    def __call__(self) -> torch.Tensor:
        ws = self.ws
        self.output.zero_()
        bs = 512
        grid_r = (triton.cdiv(self.n_total, bs),)
        _ws_count_kernel[grid_r](
            self.topk_ids, ws["counts"], self.valid_buf, self.n_total,
            topk=self.topk, has_valid=self.has_valid, BS=bs, num_warps=4,
        )
        _ws_prefix_kernel[(1,)](
            ws["counts"], ws["cnt_save"], ws["base_t"], ws["cur_off"],
            ws["n_tiles_buf"], ws["bar"], n_bar=48, E=512, num_warps=8,
        )
        _ws_fill_tiles_pad_kernel[(512,)](
            ws["cnt_save"], ws["base_t"], ws["tile_e"], ws["tile_m"], ws["tok_map"], num_warps=4,
        )
        _ws_scatter_ids_kernel[grid_r](
            self.topk_ids, self.topk_weights, ws["cur_off"], ws["tok_map"], ws["tok_wt"],
            self.valid_buf, self.n_total, topk=self.topk, has_valid=self.has_valid, BS=bs, num_warps=4,
        )
        self._compiled(
            _ptr(self.lat_q, cutlass.Float8E4M3FN),
            _ptr(self.lat_s, cutlass.Uint8),
            _ptr(ws["x_ring"], cutlass.Float8E4M3FN),
            _ptr(ws["xsf_ring"], cutlass.Float8E8M0FNU),
            _ptr(self.bank.w1, cutlass.Float4E2M1FN),
            _ptr(self.bank.s1_p, cutlass.Float8E8M0FNU),
            _ptr(self.bank.w2, cutlass.Float4E2M1FN),
            _ptr(self.bank.s2_p, cutlass.Float8E8M0FNU),
            _ptr(ws["ring"], cutlass.Float8E4M3FN),
            _ptr(ws["ring_sf"], cutlass.Uint8),
            _ptr(self.output, BFloat16),
            _ptr(ws["tok_map"], Int32),
            _ptr(ws["tok_wt"], Float32),
            _ptr(ws["tile_e"], Int32),
            _ptr(ws["tile_m"], Int32),
            _ptr(ws["bar"], Int32),
            _ptr(ws["n_tiles_buf"], Int32),
            Int32(self.n_tok),
            Int32(self.max_rows),
            Int32(self.max_tiles),
            current_cuda_stream(),
        )
        return self.output
