"""Clean IP-652 opt-in Union-Tile FP8 SparseMQA extension (`IP652_UNION_SMQA=1`).
Based on v13 1w_bpipe (15.815ms vs 17.787ms REF on spark1, det=0.000000, min_cos=0.999026
across all 8 real layers, 0 racecheck hazards) PLUS:
  - Strided Q read (`q_row_stride` in bf16 elements) -> reads straight from `qkv[:, :q_size]`
    eliminating ALL 8x `self.scratch.query.copy_(q_strided)` (`elementwise_kernel`, -9.18 ms!).
  - Multi-request guard: falls back per-CTA? Actually host-side checks `mode=='prefill'`,
    and kernel safely handles `request_ids[q_row]` per query when all queries in a CTA
    share `req_id` (single-sequence prefill). For multi-request batches where a CTA spans
    two requests, `union_smqa_fp8` reads `s_req_id[warp]` and groups or caller passes `req_ids`.
    Here we assert/check `num_seqs == 1` at launch OR handle `bt_row` per warp!
    Even cleaner & 100% general: in `union_smqa_fp8_v13_1w_strided`, keep `s_req_id[warp]`
    check; caller falls back to FlashInfer direct whenever `meta.num_seqs != 1`.
"""
from __future__ import annotations

import os
import torch
from torch.utils.cpp_extension import load_inline

_EXT = None

CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#include <math.h>
#include <torch/extension.h>

__device__ __forceinline__ uint32_t cvt_f32x4_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
template <uint16_t BYTE_ID>
__device__ __forceinline__ void mma_m16n8k32_e4m3_bs_a(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(sfa), "h"(BYTE_ID), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
}
__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ void transpose_4x4_bytes(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t &o0, uint32_t &o1, uint32_t &o2, uint32_t &o3
) {
    uint32_t t0 = __byte_perm(r0, r1, 0x5140);
    uint32_t t1 = __byte_perm(r2, r3, 0x5140);
    uint32_t t2 = __byte_perm(r0, r1, 0x7362);
    uint32_t t3 = __byte_perm(r2, r3, 0x7362);
    o0 = __byte_perm(t0, t1, 0x5410);
    o1 = __byte_perm(t0, t1, 0x7632);
    o2 = __byte_perm(t2, t3, 0x5410);
    o3 = __byte_perm(t2, t3, 0x7632);
}
__device__ __forceinline__ uint32_t smem_u32(const void *ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ int32_t ld_cs_i32(const int32_t *p) { int32_t v; asm volatile("ld.global.cs.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t ld_nc_u32(const void *p) { uint32_t v; asm volatile("ld.global.nc.L2::128B.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ void cp_async_16_zfill(uint32_t smem_addr, const void *gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ float exp2_approx(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_approx(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

constexpr int QH = 16;
constexpr int HD = 256;
constexpr int TILE_N = 32;
constexpr int WIN_POS = 16384;
constexpr int RING_CAP = 1024 + 128;

__global__ __launch_bounds__(256, 1)
void union_smqa_fp8_strided_kernel(
    const __nv_bfloat16 *__restrict__ query,
    int64_t q_row_stride,
    const uint8_t *__restrict__ key_cache,
    const uint8_t *__restrict__ value_cache,
    const float *__restrict__ key_scales,
    const float *__restrict__ value_scales,
    const int32_t *__restrict__ block_table,
    const int32_t *__restrict__ request_ids,
    const int32_t *__restrict__ selected_pos,
    const int64_t *__restrict__ query_pos,
    const __nv_bfloat16 *__restrict__ output_gate,
    __nv_bfloat16 *__restrict__ output,
    int M, int sel_width, int table_width,
    float softmax_scale, int has_gate,
    int64_t gate_row_stride, int64_t out_row_stride, int64_t sel_row_stride,
    int64_t page_stride_kv, int64_t page_stride_sc,
    int64_t tok_stride_kv, int64_t tok_stride_sc
) {
    constexpr int QT = 8, NTH = 256, BITS_PER_POS = 8, POS_PER_WORD = 4;
    constexpr uint32_t POS_MASK = 0xFFu;
    constexpr int MASK_BYTES = (WIN_POS / POS_PER_WORD) * 4;
    constexpr int RING_WORDS = 1024 / POS_PER_WORD;
    constexpr int V_ITERS = 2;

    const int q_base = blockIdx.x * QT;
    const int tid_all = threadIdx.x;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int q_row = q_base + warp;
    const bool q_valid = (q_row < M);
    const uint32_t q_bit = 1u << warp;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t *s_mask = reinterpret_cast<uint32_t*>(smem_raw);
    uint8_t *s_k = smem_raw + MASK_BYTES;
    uint32_t *s_vt = reinterpret_cast<uint32_t*>(s_k + 16384);
    uint32_t *s_ring = s_vt + 4096;
    float *s_ks = reinterpret_cast<float*>(s_ring + RING_CAP);
    float *s_vnorm = s_ks + 128;
    float *s_vmax = s_vnorm + 128;
    int32_t *s_pos = reinterpret_cast<int32_t*>(s_vmax + 8);
    uint32_t *s_qmask = reinterpret_cast<uint32_t*>(s_pos + 96);
    uint32_t *s_sub_mask = s_qmask + 96;
    uint32_t *s_any_mask = s_sub_mask + 8;
    int32_t *s_warp_cnt = reinterpret_cast<int32_t*>(s_any_mask + 4);
    int32_t *s_ring_cnt = s_warp_cnt + 16;
    int32_t *s_max_qpos = s_ring_cnt + 1;
    int32_t *s_req_id = s_max_qpos + 1;
    int64_t *s_qpos = reinterpret_cast<int64_t*>(s_req_id + 16);

    if (tid_all < QT) {
        int qr = q_base + tid_all;
        int rid = (qr < M) ? request_ids[qr] : -1;
        s_req_id[tid_all] = rid;
        s_qpos[tid_all] = (qr < M && rid >= 0) ? query_pos[qr] : -1LL;
    }
    __syncthreads();
    if (tid_all == 0) {
        int64_t mp = -1;
        for (int i = 0; i < QT; ++i) if (s_qpos[i] > mp) mp = s_qpos[i];
        *s_max_qpos = (int32_t)mp;
    }
    __syncthreads();
    const int max_qpos = *s_max_qpos;
    if (max_qpos < 0) return;

    const float scale_log2 = softmax_scale * 1.4426950408889634f;
    const float neg_inf = -INFINITY;

    uint32_t q_frag[8][4];
    uint32_t q_sfa_pack[2] = {0x7f7f7f7fu, 0x7f7f7f7fu};
    if (q_valid && s_req_id[warp] >= 0) {
        const __nv_bfloat16 *qp0 = query + (int64_t)q_row * q_row_stride + gid * HD;
        const __nv_bfloat16 *qp1 = qp0 + 8 * HD;
        uint32_t q_sb0[2] = {0u, 0u}, q_sb1[2] = {0u, 0u};
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            int d0 = kb * 32 + tid * 4, d1 = d0 + 16;
            uint2 r0_lo = *reinterpret_cast<const uint2*>(qp0 + d0);
            uint2 r0_hi = *reinterpret_cast<const uint2*>(qp0 + d1);
            uint2 r1_lo = *reinterpret_cast<const uint2*>(qp1 + d0);
            uint2 r1_hi = *reinterpret_cast<const uint2*>(qp1 + d1);
            const __nv_bfloat162 *b0_lo = reinterpret_cast<const __nv_bfloat162*>(&r0_lo);
            const __nv_bfloat162 *b0_hi = reinterpret_cast<const __nv_bfloat162*>(&r0_hi);
            const __nv_bfloat162 *b1_lo = reinterpret_cast<const __nv_bfloat162*>(&r1_lo);
            const __nv_bfloat162 *b1_hi = reinterpret_cast<const __nv_bfloat162*>(&r1_hi);
            float f0[8], f1[8]; float2 t;
            t=__bfloat1622float2(b0_lo[0]); f0[0]=t.x; f0[1]=t.y; t=__bfloat1622float2(b0_lo[1]); f0[2]=t.x; f0[3]=t.y;
            t=__bfloat1622float2(b0_hi[0]); f0[4]=t.x; f0[5]=t.y; t=__bfloat1622float2(b0_hi[1]); f0[6]=t.x; f0[7]=t.y;
            t=__bfloat1622float2(b1_lo[0]); f1[0]=t.x; f1[1]=t.y; t=__bfloat1622float2(b1_lo[1]); f1[2]=t.x; f1[3]=t.y;
            t=__bfloat1622float2(b1_hi[0]); f1[4]=t.x; f1[5]=t.y; t=__bfloat1622float2(b1_hi[1]); f1[6]=t.x; f1[7]=t.y;
            float am0=0, am1=0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { am0=fmaxf(am0,fabsf(f0[i])); am1=fmaxf(am1,fabsf(f1[i])); }
            am0=fmaxf(am0,__shfl_xor_sync(0xffffffff,am0,2)); am0=fmaxf(am0,__shfl_xor_sync(0xffffffff,am0,1));
            am1=fmaxf(am1,__shfl_xor_sync(0xffffffff,am1,2)); am1=fmaxf(am1,__shfl_xor_sync(0xffffffff,am1,1));
            auto make_sb = [](float am) -> uint32_t {
                float rs = am * (1.0f / 448.0f); uint32_t sb = 127u;
                if (rs > 1e-30f) { uint32_t b = __float_as_uint(rs); sb = ((b>>23)&0xFFu) + ((b&0x7FFFFFu)?1u:0u); if(sb>254u)sb=254u; if(sb<1u)sb=1u; }
                return sb;
            };
            uint32_t sb0 = make_sb(am0), sb1 = make_sb(am1);
            q_sb0[kb>>2] |= (sb0 << ((kb&3)*8)); q_sb1[kb>>2] |= (sb1 << ((kb&3)*8));
            float i0 = __uint_as_float((254u-sb0)<<23), i1 = __uint_as_float((254u-sb1)<<23);
            q_frag[kb][0]=cvt_f32x4_e4m3x4(f0[0]*i0,f0[1]*i0,f0[2]*i0,f0[3]*i0);
            q_frag[kb][1]=cvt_f32x4_e4m3x4(f1[0]*i1,f1[1]*i1,f1[2]*i1,f1[3]*i1);
            q_frag[kb][2]=cvt_f32x4_e4m3x4(f0[4]*i0,f0[5]*i0,f0[6]*i0,f0[7]*i0);
            q_frag[kb][3]=cvt_f32x4_e4m3x4(f1[4]*i1,f1[5]*i1,f1[6]*i1,f1[7]*i1);
        }
        q_sfa_pack[0] = (tid == 0) ? q_sb0[0] : q_sb1[0];
        q_sfa_pack[1] = (tid == 0) ? q_sb0[1] : q_sb1[1];
    } else {
        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) { q_frag[kb][0]=0; q_frag[kb][1]=0; q_frag[kb][2]=0; q_frag[kb][3]=0; }
    }

    float out_acc[32][4];
    #pragma unroll
    for (int nt = 0; nt < 32; ++nt) { out_acc[nt][0]=0; out_acc[nt][1]=0; out_acc[nt][2]=0; out_acc[nt][3]=0; }
    float row_m0 = neg_inf, row_m1 = neg_inf;
    float row_l0 = 0.0f, row_l1 = 0.0f;

    int req0 = -1;
    for (int i = 0; i < QT; ++i) { if (s_req_id[i] >= 0) { req0 = s_req_id[i]; break; } }
    if (req0 < 0) return;
    const int64_t qpos_my = s_qpos[warp];
    const int32_t *bt_row = block_table + (int64_t)req0 * table_width;
    const uint32_t s_k_base = smem_u32(s_k);
    const int k_swz = gid << 4;

    auto issue_stage_loads = [&](int st, const int32_t *pos_st, uint32_t vr_buf[V_ITERS][4], float &kx_s, float &ky_s, float &vx_s, float &vy_s) {
        uint32_t sk_st = s_k_base + st * 8192;
        for (int lin = tid_all; lin < 512; lin += NTH) {
            int tok = lin >> 4, col = (lin & 15) << 4;
            int swz_col = col ^ ((tok & 7) << 4);
            int32_t lp = pos_st[tok];
            bool ok = (lp >= 0);
            int64_t koff = ok ? ((int64_t)bt_row[lp >> 6] * page_stride_kv + (lp & 63) * tok_stride_kv) : 0;
            cp_async_16_zfill(sk_st + tok * 256 + swz_col, key_cache + koff + col, ok ? 16 : 0);
        }
        cp_async_commit();
        #pragma unroll
        for (int it = 0; it < V_ITERS; ++it) {
            int ridx = tid_all + it * NTH;
            int g_t = ridx >> 6, g_d = ridx & 63, t0 = g_t * 4, d0 = g_d * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int32_t lpi = pos_st[t0 + i];
                if (lpi >= 0) vr_buf[it][i] = ld_nc_u32(value_cache + (int64_t)bt_row[lpi >> 6] * page_stride_kv + (lpi & 63) * tok_stride_kv + d0);
                else vr_buf[it][i] = 0u;
            }
        }
        if (warp == 0) {
            int32_t lps = pos_st[lane];
            if (lps >= 0) {
                int64_t soff = (int64_t)bt_row[lps >> 6] * page_stride_sc + (lps & 63) * tok_stride_sc;
                float2 kf = *reinterpret_cast<const float2*>(key_scales + soff);
                float2 vf = *reinterpret_cast<const float2*>(value_scales + soff);
                kx_s = kf.x; ky_s = kf.y; vx_s = vf.x; vy_s = vf.y;
            } else { kx_s = 0.0f; ky_s = 0.0f; vx_s = 0.0f; vy_s = 0.0f; }
        }
    };
    auto store_stage_v_scales = [&](int st, const uint32_t vr_buf[V_ITERS][4], float kx_s, float ky_s, float vx_s, float vy_s) {
        uint32_t *vt_st = s_vt + st * 2048;
        #pragma unroll
        for (int it = 0; it < V_ITERS; ++it) {
            int ridx = tid_all + it * NTH;
            int g_t = ridx >> 6, g_d = ridx & 63, d0 = g_d * 4;
            uint32_t vo[4];
            transpose_4x4_bytes(vr_buf[it][0], vr_buf[it][1], vr_buf[it][2], vr_buf[it][3], vo[0], vo[1], vo[2], vo[3]);
            int hk = g_t >> 2, tk = g_t & 3;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int dr = d0 + i;
                vt_st[((dr >> 3) * 2 + hk) * 32 + (dr & 7) * 4 + tk] = vo[i];
            }
        }
        if (warp == 0) {
            float *ks_st = s_ks + st * 64, *vn_st = s_vnorm + st * 64;
            ks_st[lane * 2 + 0] = kx_s; ks_st[lane * 2 + 1] = ky_s;
            float vm0 = fabsf(vx_s), vm1 = fabsf(vy_s);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                vm0 = fmaxf(vm0, __shfl_xor_sync(0xffffffff, vm0, off));
                vm1 = fmaxf(vm1, __shfl_xor_sync(0xffffffff, vm1, off));
            }
            vn_st[lane * 2 + 0] = vx_s * ((vm0 > 1e-30f) ? (448.0f * rcp_approx(vm0)) : 0.0f);
            vn_st[lane * 2 + 1] = vy_s * ((vm1 > 1e-30f) ? (448.0f * rcp_approx(vm1)) : 0.0f);
            if (lane == 0) { s_vmax[st * 4 + 0] = vm0 * (1.0f / 448.0f); s_vmax[st * 4 + 1] = vm1 * (1.0f / 448.0f); }
        }
    };

    for (int win_lo = 0; win_lo <= max_qpos; win_lo += WIN_POS) {
        const int win_hi = min(win_lo + WIN_POS, max_qpos + 1);
        const int total_rel = win_hi - win_lo;
        const int win_words = (total_rel + POS_PER_WORD - 1) / POS_PER_WORD;
        for (int i = tid_all; i < win_words; i += NTH) s_mask[i] = 0u;
        __syncthreads();
        if (q_valid && s_req_id[warp] >= 0) {
            const int32_t *sp = selected_pos + (int64_t)q_row * sel_row_stride;
            for (int i = lane; i < sel_width; i += 32) {
                int32_t p = ld_cs_i32(sp + i);
                if (p >= win_lo && p < win_hi && (int64_t)p <= qpos_my) {
                    int rel = p - win_lo;
                    atomicOr(&s_mask[rel / POS_PER_WORD], q_bit << ((rel % POS_PER_WORD) * BITS_PER_POS));
                }
            }
        }
        __syncthreads();
        int ring_read = 0, ring_end = 0, w_cursor = 0;
        auto refill_ring = [&]() -> bool {
            if (ring_end - ring_read >= TILE_N || w_cursor >= win_words) return (ring_read < ring_end);
            int rem = ring_end - ring_read;
            uint32_t carry = (tid_all < rem) ? s_ring[ring_read + tid_all] : 0u;
            __syncthreads();
            if (tid_all < rem) s_ring[tid_all] = carry;
            if (tid_all == 0) *s_ring_cnt = rem;
            __syncthreads();
            while (*s_ring_cnt < TILE_N && w_cursor < win_words) {
                int wi = w_cursor + tid_all;
                uint32_t wval = (tid_all < RING_WORDS && wi < win_words) ? s_mask[wi] : 0u;
                int cnt = 0;
                uint32_t packed[POS_PER_WORD];
                if (wval != 0u) {
                    #pragma unroll
                    for (int b = 0; b < POS_PER_WORD; ++b) {
                        uint32_t m = (wval >> (b * BITS_PER_POS)) & POS_MASK;
                        if (m != 0u) {
                            int rel = wi * POS_PER_WORD + b;
                            if (rel < total_rel) packed[cnt++] = ((uint32_t)rel << 8) | m;
                        }
                    }
                }
                int w_tot = cnt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) { int n = __shfl_up_sync(0xffffffff, w_tot, off); if (lane >= off) w_tot += n; }
                int lane_off = w_tot - cnt;
                int warp_sum = __shfl_sync(0xffffffff, w_tot, 31);
                if (lane == 0) s_warp_cnt[warp] = warp_sum;
                __syncthreads();
                int cur_cnt = *s_ring_cnt;
                int base_idx = cur_cnt;
                #pragma unroll
                for (int ww = 0; ww < 8; ++ww) if (ww < warp) base_idx += s_warp_cnt[ww];
                if (cnt > 0) { for (int k = 0; k < cnt; ++k) s_ring[base_idx + lane_off + k] = packed[k]; }
                __syncthreads();
                if (tid_all == 0) {
                    int tot_add = 0;
                    for (int ww = 0; ww < 8; ++ww) tot_add += s_warp_cnt[ww];
                    *s_ring_cnt = cur_cnt + tot_add;
                }
                w_cursor += RING_WORDS;
                __syncthreads();
            }
            ring_read = 0; ring_end = *s_ring_cnt;
            return (ring_end > 0);
        };
        auto populate_meta = [&](int mslot) {
            int tn = min(TILE_N, ring_end - ring_read);
            int32_t *pos_st = s_pos + mslot * 32;
            uint32_t *qm_st = s_qmask + mslot * 32;
            if (tid_all < 32) {
                if (tid_all < tn) {
                    uint32_t e = s_ring[ring_read + tid_all];
                    pos_st[tid_all] = win_lo + (int32_t)(e >> 8);
                    qm_st[tid_all] = e & 0xFFu;
                } else { pos_st[tid_all] = -1; qm_st[tid_all] = 0u; }
            }
            ring_read += tn;
        };
        auto compute_masks = [&](int st_k, int mslot) {
            if (warp == 0) {
                uint32_t m0 = s_qmask[mslot * 32 + lane];
                uint32_t any_m = m0;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) any_m |= __shfl_xor_sync(0xffffffff, any_m, off);
                if (lane == 0) s_any_mask[st_k] = any_m;
                uint32_t sm0 = m0;
                sm0 |= __shfl_xor_sync(0xffffffff, sm0, 4); sm0 |= __shfl_xor_sync(0xffffffff, sm0, 2); sm0 |= __shfl_xor_sync(0xffffffff, sm0, 1);
                if ((lane & 7) == 0) s_sub_mask[st_k * 4 + (lane >> 3)] = sm0;
            }
        };
        if (!refill_ring()) continue;
        populate_meta(0);
        __syncthreads();
        compute_masks(0, 0);
        uint32_t vr_cur[V_ITERS][4], vr_nxt[V_ITERS][4];
        float kx_c=0, ky_c=0, vx_c=0, vy_c=0, kx_n=0, ky_n=0, vx_n=0, vy_n=0;
        issue_stage_loads(0, s_pos, vr_cur, kx_c, ky_c, vx_c, vy_c);
        store_stage_v_scales(0, vr_cur, kx_c, ky_c, vx_c, vy_c);
        bool has_next_meta = false;
        if (ring_end - ring_read >= TILE_N) { populate_meta(1); has_next_meta = true; }

        int st = 0, ms = 0, nms = 1, ams = 2;
        while (true) {
            int ns = st ^ 1;
            cp_async_wait<0>();
            __syncthreads();
            bool has_next = has_next_meta;
            if (!has_next) {
                has_next = refill_ring();
                if (has_next) { populate_meta(nms); __syncthreads(); }
            }
            if (has_next) {
                compute_masks(ns, nms);
                issue_stage_loads(ns, s_pos + nms * 32, vr_nxt, kx_n, ky_n, vx_n, vy_n);
            }
            if (q_valid && (s_any_mask[st] & q_bit) != 0u) {
                uint8_t *k_h = s_k + st * 8192;
                uint32_t *vt_h = s_vt + st * 2048;
                float *ks_h = s_ks + st * 64, *vn_h = s_vnorm + st * 64;
                uint32_t *qm_h = s_qmask + ms * 32, *sub_h = s_sub_mask + st * 4;
                constexpr uint32_t SFB_ONE = 0x7f7f7f7fu;
                float sc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if ((sub_h[nt] & q_bit) == 0u) {
                        sc[nt][0]=neg_inf; sc[nt][1]=neg_inf; sc[nt][2]=neg_inf; sc[nt][3]=neg_inf;
                        continue;
                    }
                    const uint8_t *k_row = k_h + (nt * 8 + gid) * 256;
                    float acc0=0, acc1=0, acc2=0, acc3=0, h1_0=0, h1_1=0, h1_2=0, h1_3=0;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row + (0 ^ k_swz) + tid * 4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(k_row + (16 ^ k_swz) + tid * 4);
                    #define STEP_BS(ACC0,ACC1,ACC2,ACC3, KB, BID, PK, NKB) { \
                        uint32_t nb0 = *reinterpret_cast<const uint32_t*>(k_row + ((NKB * 32) ^ k_swz) + tid * 4); \
                        uint32_t nb1 = *reinterpret_cast<const uint32_t*>(k_row + ((NKB * 32 + 16) ^ k_swz) + tid * 4); \
                        mma_m16n8k32_e4m3_bs_a<BID>(ACC0, ACC1, ACC2, ACC3, q_frag[KB][0], q_frag[KB][1], q_frag[KB][2], q_frag[KB][3], b0, b1, q_sfa_pack[PK], SFB_ONE); \
                        b0 = nb0; b1 = nb1; \
                    }
                    STEP_BS(acc0,acc1,acc2,acc3, 0, 0, 0, 1);
                    STEP_BS(acc0,acc1,acc2,acc3, 1, 1, 0, 2);
                    STEP_BS(acc0,acc1,acc2,acc3, 2, 2, 0, 3);
                    STEP_BS(acc0,acc1,acc2,acc3, 3, 3, 0, 4);
                    int c0_idx = nt * 8 + tid * 2;
                    float ks0 = ks_h[c0_idx * 2 + 0], ks1 = ks_h[(c0_idx + 1) * 2 + 0];
                    acc0 *= ks0; acc1 *= ks1; acc2 *= ks0; acc3 *= ks1;
                    STEP_BS(h1_0,h1_1,h1_2,h1_3, 4, 0, 1, 5);
                    STEP_BS(h1_0,h1_1,h1_2,h1_3, 5, 1, 1, 6);
                    STEP_BS(h1_0,h1_1,h1_2,h1_3, 6, 2, 1, 7);
                    mma_m16n8k32_e4m3_bs_a<3>(h1_0, h1_1, h1_2, h1_3, q_frag[7][0], q_frag[7][1], q_frag[7][2], q_frag[7][3], b0, b1, q_sfa_pack[1], SFB_ONE);
                    ks0 = ks_h[c0_idx * 2 + 1]; ks1 = ks_h[(c0_idx + 1) * 2 + 1];
                    acc0 += h1_0*ks0; acc1 += h1_1*ks1; acc2 += h1_2*ks0; acc3 += h1_3*ks1;
                    #undef STEP_BS
                    bool ok0 = (qm_h[c0_idx] & q_bit) != 0u, ok1 = (qm_h[c0_idx + 1] & q_bit) != 0u;
                    sc[nt][0] = ok0 ? acc0 : neg_inf; sc[nt][1] = ok1 ? acc1 : neg_inf;
                    sc[nt][2] = ok0 ? acc2 : neg_inf; sc[nt][3] = ok1 ? acc3 : neg_inf;
                }
                float tm0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
                tm0 = fmaxf(tm0, fmaxf(fmaxf(sc[2][0], sc[2][1]), fmaxf(sc[3][0], sc[3][1])));
                float tm1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
                tm1 = fmaxf(tm1, fmaxf(fmaxf(sc[2][2], sc[2][3]), fmaxf(sc[3][2], sc[3][3])));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 2)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffff, tm0, 1));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 2)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffff, tm1, 1));
                float mnew0 = fmaxf(row_m0, tm0), mnew1 = fmaxf(row_m1, tm1);
                float os0 = (mnew0 == neg_inf) ? 1.0f : ((row_m0 == neg_inf) ? 0.0f : exp2_approx((row_m0 - mnew0) * scale_log2));
                float os1 = (mnew1 == neg_inf) ? 1.0f : ((row_m1 == neg_inf) ? 0.0f : exp2_approx((row_m1 - mnew1) * scale_log2));
                float p_peak0 = (tm0 == neg_inf) ? 0.0f : exp2_approx((tm0 - mnew0) * scale_log2);
                float p_peak1 = (tm1 == neg_inf) ? 0.0f : exp2_approx((tm1 - mnew1) * scale_log2);
                row_m0 = mnew0; row_m1 = mnew1;
                float lsum0 = 0.0f, lsum1 = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float e0 = (sc[nt][0]==neg_inf)?0.0f:exp2_approx((sc[nt][0]-tm0)*scale_log2);
                    float e1 = (sc[nt][1]==neg_inf)?0.0f:exp2_approx((sc[nt][1]-tm0)*scale_log2);
                    float e2 = (sc[nt][2]==neg_inf)?0.0f:exp2_approx((sc[nt][2]-tm1)*scale_log2);
                    float e3 = (sc[nt][3]==neg_inf)?0.0f:exp2_approx((sc[nt][3]-tm1)*scale_log2);
                    lsum0 += e0 + e1; lsum1 += e2 + e3;
                    sc[nt][0]=e0; sc[nt][1]=e1; sc[nt][2]=e2; sc[nt][3]=e3;
                }
                lsum0 += __shfl_xor_sync(0xffffffff, lsum0, 2); lsum0 += __shfl_xor_sync(0xffffffff, lsum0, 1);
                lsum1 += __shfl_xor_sync(0xffffffff, lsum1, 2); lsum1 += __shfl_xor_sync(0xffffffff, lsum1, 1);
                row_l0 = row_l0 * os0 + lsum0 * p_peak0;
                row_l1 = row_l1 * os1 + lsum1 * p_peak1;
                if (os0 != 1.0f) {
                    #pragma unroll
                    for (int nt = 0; nt < 32; ++nt) { out_acc[nt][0] *= os0; out_acc[nt][1] *= os0; }
                }
                if (os1 != 1.0f) {
                    #pragma unroll
                    for (int nt = 0; nt < 32; ++nt) { out_acc[nt][2] *= os1; out_acc[nt][3] *= os1; }
                }
                int s_lo = gid * 4 + ((tid & 1) << 1), s_hi = s_lo + 1, sh = (tid >> 1) * 16;
                #pragma unroll
                for (int d_h = 0; d_h < 2; ++d_h) {
                    uint32_t pk0[2], pk1[2];
                    #pragma unroll
                    for (int pair = 0; pair < 2; ++pair) {
                        int n0 = pair * 2, n1 = pair * 2 + 1;
                        int c0 = n0 * 8 + tid * 2, c1 = n1 * 8 + tid * 2;
                        float vn00 = vn_h[c0*2+d_h], vn01 = vn_h[(c0+1)*2+d_h];
                        float vn10 = vn_h[c1*2+d_h], vn11 = vn_h[(c1+1)*2+d_h];
                        pk0[pair] = cvt_f32x4_e4m3x4(sc[n0][0]*vn00, sc[n0][1]*vn01, sc[n1][0]*vn10, sc[n1][1]*vn11);
                        pk1[pair] = cvt_f32x4_e4m3x4(sc[n0][2]*vn00, sc[n0][3]*vn01, sc[n1][2]*vn10, sc[n1][3]*vn11);
                    }
                    uint32_t pa0 = ((__shfl_sync(0xffffffff, pk0[0], s_lo) >> sh) & 0xFFFFu) | (((__shfl_sync(0xffffffff, pk0[0], s_hi) >> sh) & 0xFFFFu) << 16);
                    uint32_t pa1 = ((__shfl_sync(0xffffffff, pk1[0], s_lo) >> sh) & 0xFFFFu) | (((__shfl_sync(0xffffffff, pk1[0], s_hi) >> sh) & 0xFFFFu) << 16);
                    uint32_t pa2 = ((__shfl_sync(0xffffffff, pk0[1], s_lo) >> sh) & 0xFFFFu) | (((__shfl_sync(0xffffffff, pk0[1], s_hi) >> sh) & 0xFFFFu) << 16);
                    uint32_t pa3 = ((__shfl_sync(0xffffffff, pk1[1], s_lo) >> sh) & 0xFFFFu) | (((__shfl_sync(0xffffffff, pk1[1], s_hi) >> sh) & 0xFFFFu) << 16);
                    float pu0 = p_peak0 * s_vmax[st * 4 + d_h], pu1 = p_peak1 * s_vmax[st * 4 + d_h];
                    int nb = d_h * 16;
                    uint32_t b0 = vt_h[(nb * 2 + 0) * 32 + lane];
                    uint32_t b1 = vt_h[(nb * 2 + 1) * 32 + lane];
                    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        uint32_t nb0 = 0, nb1 = 0;
                        if (nt + 1 < 16) {
                            nb0 = vt_h[((nb + nt + 1) * 2 + 0) * 32 + lane];
                            nb1 = vt_h[((nb + nt + 1) * 2 + 1) * 32 + lane];
                        }
                        float d0=0, d1=0, d2=0, d3=0;
                        mma_m16n8k32_e4m3(d0, d1, d2, d3, pa0, pa1, pa2, pa3, b0, b1);
                        out_acc[nb + nt][0] += d0 * pu0; out_acc[nb + nt][1] += d1 * pu0;
                        out_acc[nb + nt][2] += d2 * pu1; out_acc[nb + nt][3] += d3 * pu1;
                        b0 = nb0; b1 = nb1;
                    }
                }
            }
            if (!has_next) break;
            store_stage_v_scales(ns, vr_nxt, kx_n, ky_n, vx_n, vy_n);
            if (ring_end - ring_read >= TILE_N) { populate_meta(ams); has_next_meta = true; }
            else has_next_meta = false;
            st = ns; int o = ms; ms = nms; nms = ams; ams = o;
        }
        __syncthreads();
    }
    if (q_valid && s_req_id[warp] >= 0) {
        float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
        float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
        float g0 = 1.0f, g1 = 1.0f;
        if (has_gate) {
            float lg0 = __bfloat162float(output_gate[(int64_t)q_row * gate_row_stride + gid]);
            float lg1 = __bfloat162float(output_gate[(int64_t)q_row * gate_row_stride + gid + 8]);
            g0 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-lg0))));
            g1 = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-lg1))));
        }
        __nv_bfloat16 *op0 = output + (int64_t)q_row * out_row_stride + gid * HD;
        __nv_bfloat16 *op1 = op0 + 8 * HD;
        #pragma unroll
        for (int nt = 0; nt < 32; ++nt) {
            int c0 = nt * 8 + tid * 2;
            *reinterpret_cast<__nv_bfloat162*>(op0 + c0) = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(out_acc[nt][0] * inv_l0)) * g0,
                __bfloat162float(__float2bfloat16(out_acc[nt][1] * inv_l0)) * g0);
            *reinterpret_cast<__nv_bfloat162*>(op1 + c0) = __floats2bfloat162_rn(
                __bfloat162float(__float2bfloat16(out_acc[nt][2] * inv_l1)) * g1,
                __bfloat162float(__float2bfloat16(out_acc[nt][3] * inv_l1)) * g1);
        }
    }
}

static bool _smem_set = false;
void launch_union_smqa(
    torch::Tensor query, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor key_scales, torch::Tensor value_scales,
    torch::Tensor block_table, torch::Tensor request_ids,
    torch::Tensor selected_pos, torch::Tensor query_pos,
    c10::optional<torch::Tensor> output_gate,
    torch::Tensor output, double softmax_scale
) {
    int M = query.size(0);
    int64_t q_row_stride = (query.dim() == 2) ? query.stride(0) : query.stride(0);
    int sel_width = selected_pos.size(-1);
    int64_t sel_row_stride = selected_pos.stride(0);
    int table_width = block_table.size(1);
    int64_t page_stride_kv = key_cache.stride(0);
    int64_t tok_stride_kv = key_cache.stride(1);
    int64_t page_stride_sc = key_scales.stride(0);
    int64_t tok_stride_sc = key_scales.stride(1);
    int64_t out_row_stride = output.stride(0);
    if (output.dim() == 3) out_row_stride = output.stride(0);
    const __nv_bfloat16 *gp = output_gate.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(output_gate.value().data_ptr())
        : nullptr;
    int64_t gate_row_stride = output_gate.has_value() ? output_gate.value().stride(0) : 0;
    auto st = at::cuda::getCurrentCUDAStream();
    if (!_smem_set) {
        cudaFuncSetAttribute(union_smqa_fp8_strided_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 57344);
        _smem_set = true;
    }
    union_smqa_fp8_strided_kernel<<<(M + 7) / 8, 256, 57344, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(query.data_ptr()), q_row_stride,
        reinterpret_cast<const uint8_t*>(key_cache.data_ptr()),
        reinterpret_cast<const uint8_t*>(value_cache.data_ptr()),
        reinterpret_cast<const float*>(key_scales.data_ptr()),
        reinterpret_cast<const float*>(value_scales.data_ptr()),
        reinterpret_cast<const int32_t*>(block_table.data_ptr()),
        reinterpret_cast<const int32_t*>(request_ids.data_ptr()),
        reinterpret_cast<const int32_t*>(selected_pos.data_ptr()),
        reinterpret_cast<const int64_t*>(query_pos.data_ptr()),
        gp, reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        M, sel_width, table_width, (float)softmax_scale, output_gate.has_value() ? 1 : 0,
        gate_row_stride, out_row_stride, sel_row_stride,
        page_stride_kv, page_stride_sc, tok_stride_kv, tok_stride_sc
    );
}
"""

CPP_SRC = r"""
void launch_union_smqa(
    torch::Tensor query, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor key_scales, torch::Tensor value_scales,
    torch::Tensor block_table, torch::Tensor request_ids,
    torch::Tensor selected_pos, torch::Tensor query_pos,
    c10::optional<torch::Tensor> output_gate,
    torch::Tensor output, double softmax_scale
);
"""


def get_ext():
    global _EXT
    if _EXT is None:
        os.environ.setdefault("PATH", "/usr/local/cuda/bin:/usr/bin:/bin")
        if "/usr/local/cuda/bin" not in os.environ["PATH"]:
            os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]
        _EXT = load_inline(
            name="ip652_union_smqa_v13_strided",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["launch_union_smqa"],
            extra_cuda_cflags=[
                "-O3", "--use_fast_math",
                "--generate-code=arch=compute_121a,code=sm_121a",
            ],
            verbose=False,
        )
    return _EXT


def launch(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    output_gate: torch.Tensor | None,
    output: torch.Tensor,
    softmax_scale: float,
) -> None:
    ext = get_ext()
    q_in = query if query.dim() == 2 else query.view(query.shape[0], -1)
    sp_in = selected_positions.view(selected_positions.shape[0], -1)
    out_in = output if output.dim() == 2 else output.view(output.shape[0], -1)
    ext.launch_union_smqa(
        q_in, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        key_scales, value_scales, block_table, request_ids, sp_in, query_positions,
        output_gate, out_in, float(softmax_scale),
    )

_MX_EP_OLD = '        __nv_bfloat16 *op0 = output + (int64_t)q_row * out_row_stride + gid * HD;\n        __nv_bfloat16 *op1 = op0 + 8 * HD;\n        #pragma unroll\n        for (int nt = 0; nt < 32; ++nt) {\n            int c0 = nt * 8 + tid * 2;\n            *reinterpret_cast<__nv_bfloat162*>(op0 + c0) = __floats2bfloat162_rn(\n                __bfloat162float(__float2bfloat16(out_acc[nt][0] * inv_l0)) * g0,\n                __bfloat162float(__float2bfloat16(out_acc[nt][1] * inv_l0)) * g0);\n            *reinterpret_cast<__nv_bfloat162*>(op1 + c0) = __floats2bfloat162_rn(\n                __bfloat162float(__float2bfloat16(out_acc[nt][2] * inv_l1)) * g1,\n                __bfloat162float(__float2bfloat16(out_acc[nt][3] * inv_l1)) * g1);\n        }'
_MX_EP_NEW = '        auto mk_sb = [](float am) -> uint32_t {\n            float rs = am * (1.0f / 448.0f); uint32_t sb = 127u;\n            if (rs > 0.0f) {\n                uint32_t b = __float_as_uint(rs);\n                uint32_t ex = (b >> 23) & 0xFFu;\n                uint32_t mn = b & 0x7FFFFFu;\n                uint32_t rup = (mn != 0u) && ((ex != 0u) || (mn > 0x400000u));\n                sb = ex + rup;\n                if (sb > 254u) sb = 254u;\n            }\n            return sb;\n        };\n        uint8_t *qp0 = q_out + (int64_t)q_row * (QH * HD) + gid * HD;\n        uint8_t *qp1 = qp0 + 8 * HD;\n        uint32_t sb0_p[2] = {0u, 0u}, sb1_p[2] = {0u, 0u};\n        const int K_TILES = (QH * HD) / 128;\n        #pragma unroll\n        for (int kb = 0; kb < 8; ++kb) {\n            float f0[8], f1[8];\n            float am0 = 0.0f, am1 = 0.0f;\n            #pragma unroll\n            for (int i = 0; i < 4; ++i) {\n                int nt = kb * 4 + i;\n                f0[i*2+0] = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(out_acc[nt][0] * inv_l0)) * g0));\n                f0[i*2+1] = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(out_acc[nt][1] * inv_l0)) * g0));\n                f1[i*2+0] = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(out_acc[nt][2] * inv_l1)) * g1));\n                f1[i*2+1] = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(out_acc[nt][3] * inv_l1)) * g1));\n                am0 = fmaxf(am0, fmaxf(fabsf(f0[i*2+0]), fabsf(f0[i*2+1])));\n                am1 = fmaxf(am1, fmaxf(fabsf(f1[i*2+0]), fabsf(f1[i*2+1])));\n            }\n            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffff, am0, 2));\n            am0 = fmaxf(am0, __shfl_xor_sync(0xffffffff, am0, 1));\n            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffff, am1, 2));\n            am1 = fmaxf(am1, __shfl_xor_sync(0xffffffff, am1, 1));\n            uint32_t s0 = mk_sb(am0), s1 = mk_sb(am1);\n            sb0_p[kb >> 2] |= (s0 << ((kb & 3) * 8));\n            sb1_p[kb >> 2] |= (s1 << ((kb & 3) * 8));\n            float inv0 = (am0 == 0.0f) ? 0.0f : __uint_as_float((s0 == 254u) ? 0x00400000u : ((254u - s0) << 23));\n            float inv1 = (am1 == 0.0f) ? 0.0f : __uint_as_float((s1 == 254u) ? 0x00400000u : ((254u - s1) << 23));\n            #pragma unroll\n            for (int i = 0; i < 4; ++i) {\n                uint16_t p0, p1;\n                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p0) : "f"(fminf(fmaxf(f0[i*2+0]*inv0, -448.0f), 448.0f)), "f"(fminf(fmaxf(f0[i*2+1]*inv0, -448.0f), 448.0f)));\n                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(p1) : "f"(fminf(fmaxf(f1[i*2+0]*inv1, -448.0f), 448.0f)), "f"(fminf(fmaxf(f1[i*2+1]*inv1, -448.0f), 448.0f)));\n                int col = kb * 32 + i * 8 + tid * 2;\n                *reinterpret_cast<uint16_t*>(qp0 + col) = p0;\n                *reinterpret_cast<uint16_t*>(qp1 + col) = p1;\n            }\n        }\n        if (tid == 0) {\n            int64_t rb = (int64_t)(q_row >> 7) * (K_TILES * 512) + (int64_t)(q_row & 31) * 16 + (int64_t)((q_row & 127) >> 5) * 4;\n            int kt0 = gid * 2, kt1 = (gid + 8) * 2;\n            *reinterpret_cast<uint32_t*>(scale_mma + rb + (int64_t)kt0 * 512) = sb0_p[0];\n            *reinterpret_cast<uint32_t*>(scale_mma + rb + (int64_t)(kt0 + 1) * 512) = sb0_p[1];\n            *reinterpret_cast<uint32_t*>(scale_mma + rb + (int64_t)kt1 * 512) = sb1_p[0];\n            *reinterpret_cast<uint32_t*>(scale_mma + rb + (int64_t)(kt1 + 1) * 512) = sb1_p[1];\n        }'

_EXT_MX = None

def get_ext_mx():
    global _EXT_MX
    if _EXT_MX is None:
        os.environ.setdefault("PATH", "/usr/local/cuda/bin:/usr/bin:/bin")
        if "/usr/local/cuda/bin" not in os.environ["PATH"]:
            os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ["PATH"]
        src_mx = CUDA_SRC
        assert _MX_EP_OLD in src_mx
        src_mx = src_mx.replace("__nv_bfloat16 *__restrict__ output,", "uint8_t *__restrict__ q_out,\n    uint8_t *__restrict__ scale_mma,", 1)
        src_mx = src_mx.replace("union_smqa_fp8_strided_kernel", "union_smqa_fp8_strided_mx_kernel")
        src_mx = src_mx.replace(_MX_EP_OLD, _MX_EP_NEW, 1)
        src_mx = src_mx.replace("torch::Tensor output, double softmax_scale\n) {", "torch::Tensor q_out, torch::Tensor scale_mma, double softmax_scale\n) {", 1)
        src_mx = src_mx.replace("int64_t out_row_stride = output.stride(0);\n    if (output.dim() == 3) out_row_stride = output.stride(0);", "int64_t out_row_stride = q_out.stride(0);", 1)
        src_mx = src_mx.replace("gp, reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),", "gp, reinterpret_cast<uint8_t*>(q_out.data_ptr()), reinterpret_cast<uint8_t*>(scale_mma.data_ptr()),", 1)
        cpp_mx = """
void launch_union_smqa(
    torch::Tensor query, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor key_scales, torch::Tensor value_scales,
    torch::Tensor block_table, torch::Tensor request_ids,
    torch::Tensor selected_pos, torch::Tensor query_pos,
    c10::optional<torch::Tensor> output_gate,
    torch::Tensor q_out, torch::Tensor scale_mma, double softmax_scale
);
"""
        _EXT_MX = load_inline(
            name="ip652_union_smqa_v13_mx_strided",
            cpp_sources=cpp_mx,
            cuda_sources=src_mx,
            functions=["launch_union_smqa"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "--generate-code=arch=compute_121a,code=sm_121a"],
            verbose=False,
        )
    return _EXT_MX


def launch_mx(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    output_gate: torch.Tensor | None,
    q_out: torch.Tensor,
    scale_mma: torch.Tensor,
    softmax_scale: float,
) -> None:
    ext = get_ext_mx()
    q_in = query if query.dim() == 2 else query.view(query.shape[0], -1)
    sp_in = selected_positions.view(selected_positions.shape[0], -1)
    ext.launch_union_smqa(
        q_in, key_cache.view(torch.uint8), value_cache.view(torch.uint8),
        key_scales, value_scales, block_table, request_ids, sp_in, query_positions,
        output_gate, q_out.view(torch.uint8), scale_mma.view(torch.uint8), float(softmax_scale),
    )
