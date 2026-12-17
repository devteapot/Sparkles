/*
 * SM121 Tensor Core Prefill Kernels for Mistral 5 (Nano & Flash — NemotronShortcut):
 *   1. cuBLASLt Tensor Core Dense Prefill (BF16 direct + vectorized MXFP8/FP8/FP4 -> BF16 staging)
 *      with bounded lazy workspace/staging allocation and leak-free teardown (0 bytes leaked).
 *   2. Zero-Host-Sync Token-Grouped SM121 HMMA.16816 (mma.sync.aligned.m16n8k16) MXFP4 MoE Prefill:
 *      - Single-CTA GPU histogram + prefix sum + tile builder + token/weight scatter
 *      - Up-proj (`W_up [inter, latent]`): reads each active expert's MXFP4 weights ONCE per tile,
 *        bank-conflict-free swizzled SMEM activation staging, fused Clamped Squared-ReLU + routing weight
 *      - Down-proj (`W_down [latent, inter]`): reads each active expert's MXFP4 weights ONCE per tile,
 *        BF16-rounded partial atomicAdd into FP32 `acc_scratch` -> vectorized FP32 -> BF16 cast
 */

#include "m5_common.cuh"
#include "m5_kernels.h"

#include <cublasLt.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace sparkles {
namespace m5 {
namespace {

/* ============================================================================
 * 1. Device Helpers (SM121 BF16x2 Scale & Bank-Conflict-Free SMEM Swizzle)
 * ============================================================================ */

__device__ __forceinline__ uint32_t m5_mul_bf16x2_sm121(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

/* Convert MXFP8 / MXFP4 UE8M0 scale byte 2^(s - 127) to packed BF16x2 (exact power of 2). */
__device__ __forceinline__ uint32_t m5_ue8m0_to_bf16x2(uint8_t s) {
    const uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : ((uint32_t)s << 7));
    return h | (h << 16);
}

/* Belady L2 policy selector for multi-tile expert passes:
 *   evict_w == true  -> L2::evict_first (last/only pass over expert)
 *   evict_w == false -> L2::evict_normal (keep warm for next tile of same expert) */
__device__ __forceinline__ uint64_t m5_l2_policy_for_tile(bool evict_w) {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    if (evict_w) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    }
#else
    (void)evict_w;
#endif
    return (uint64_t)pol;
}

/* Zero-bank-conflict uint4 SMEM swizzle for K_TILE = 128 (16 uint4s/row). */
__device__ __forceinline__ uint32_t m5_swiz_k128_u4(uint32_t tok, uint32_t c8) {
    return c8 ^ ((c8 & 8u) >> 2) ^ (tok & 1u);
}

/* ============================================================================
 * 2. Vectorized On-the-Fly Dense Weight Dequantization -> BF16 Staging
 * ============================================================================ */

/* MXFP8 (E4M3 + UE8M0 block-32) -> BF16: 1 thread = 16 elements (1x uint4 read -> 2x uint4 store).
 * 2D grid ((cols/16 + 255)/256, chunk_rows) -> zero 64-bit integer division, 0 CALL.REL! */
__global__ void __launch_bounds__(256) k_mxfp8_to_bf16_vec(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ scale_u8,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r     = row_off + lr;
    const uint32_t n_blk = cols >> 5;
    const uint64_t vid   = (uint64_t)lr * vec16_per_row + c16;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
    const uint4  q16    = ld_cs_u4(src_u4 + (uint64_t)r * vec16_per_row + c16);
    const uint32_t sc   = m5_ue8m0_to_bf16x2(scale_u8[(uint64_t)r * n_blk + (c16 >> 1)]);

    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    e4m3x4_to_bf16x2x2_sm121(q16.x, b0, b1);
    e4m3x4_to_bf16x2x2_sm121(q16.y, b2, b3);
    e4m3x4_to_bf16x2x2_sm121(q16.z, b4, b5);
    e4m3x4_to_bf16x2x2_sm121(q16.w, b6, b7);

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
    dst_u4[0] = make_uint4(
        m5_mul_bf16x2_sm121(b0, sc), m5_mul_bf16x2_sm121(b1, sc),
        m5_mul_bf16x2_sm121(b2, sc), m5_mul_bf16x2_sm121(b3, sc));
    dst_u4[1] = make_uint4(
        m5_mul_bf16x2_sm121(b4, sc), m5_mul_bf16x2_sm121(b5, sc),
        m5_mul_bf16x2_sm121(b6, sc), m5_mul_bf16x2_sm121(b7, sc));
}

/* FP8 (TENSOR / CHANNEL / BLOCK128) -> BF16: 1 thread = 16 elements (1x uint4 read -> 2x uint4 store). */
template <M5WeightFormat FMT>
__global__ void __launch_bounds__(256) k_fp8_to_bf16_vec(
    const uint8_t* __restrict__ src_e4m3,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r   = row_off + lr;
    const uint64_t vid = (uint64_t)lr * vec16_per_row + c16;

    float sc = 1.0f;
    if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
        sc = scale_tensor;
    } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
        sc = scale_f32[r];
    } else if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
        const uint32_t s_cols = (cols + 127u) >> 7;
        sc = scale_f32[(uint64_t)(r >> 7) * s_cols + (c16 >> 3)];
    }

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
    const uint4  q16    = ld_cs_u4(src_u4 + (uint64_t)r * vec16_per_row + c16);

    const float4 f0 = e4m3x4_to_f32x4(q16.x);
    const float4 f1 = e4m3x4_to_f32x4(q16.y);
    const float4 f2 = e4m3x4_to_f32x4(q16.z);
    const float4 f3 = e4m3x4_to_f32x4(q16.w);

    const uint2 o0 = pack_bf16x4(make_float4(f0.x * sc, f0.y * sc, f0.z * sc, f0.w * sc));
    const uint2 o1 = pack_bf16x4(make_float4(f1.x * sc, f1.y * sc, f1.z * sc, f1.w * sc));
    const uint2 o2 = pack_bf16x4(make_float4(f2.x * sc, f2.y * sc, f2.z * sc, f2.w * sc));
    const uint2 o3 = pack_bf16x4(make_float4(f3.x * sc, f3.y * sc, f3.z * sc, f3.w * sc));

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
    dst_u4[0] = make_uint4(o0.x, o0.y, o1.x, o1.y);
    dst_u4[1] = make_uint4(o2.x, o2.y, o3.x, o3.y);
}

/* NVFP4 / MXFP4 -> BF16: 1 thread = 16 elements (1x uint2 read -> 2x uint4 store). */
template <bool IS_MXFP4>
__global__ void __launch_bounds__(256) k_fp4_to_bf16_vec(
    const uint8_t* __restrict__ src_packed,
    const uint8_t* __restrict__ scale_u8,
    float scale2,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r   = row_off + lr;
    const uint64_t vid = (uint64_t)lr * vec16_per_row + c16;

    const uint2* src_u2 = reinterpret_cast<const uint2*>(src_packed);
    const uint2  q16    = ld_stream_256b_u2(src_u2 + (uint64_t)r * vec16_per_row + c16);

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (IS_MXFP4) {
        const uint32_t n_blk32 = cols >> 5;
        const uint32_t sc      = m5_ue8m0_to_bf16x2(scale_u8[(uint64_t)r * n_blk32 + (c16 >> 1)]);
        e2m1x8_scaled_to_bf16x2x4_sm121(q16.x, sc, w0, w1, w2, w3);
        e2m1x8_scaled_to_bf16x2x4_sm121(q16.y, sc, w4, w5, w6, w7);
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
        dst_u4[0] = make_uint4(w0, w1, w2, w3);
        dst_u4[1] = make_uint4(w4, w5, w6, w7);
    } else {
        const float sc = m5_e4m3_to_f32(scale_u8[(uint64_t)r * vec16_per_row + c16]) * scale2;
        e2m1x8_to_bf16x2x4_sm121(q16.x, w0, w1, w2, w3);
        e2m1x8_to_bf16x2x4_sm121(q16.y, w4, w5, w6, w7);
        const uint2 o0 = pack_bf16x4(make_float4(
            bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
            bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc));
        const uint2 o1 = pack_bf16x4(make_float4(
            bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
            bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));
        const uint2 o2 = pack_bf16x4(make_float4(
            bf16x2_lo_f32(w4) * sc, bf16x2_hi_f32(w4) * sc,
            bf16x2_lo_f32(w5) * sc, bf16x2_hi_f32(w5) * sc));
        const uint2 o3 = pack_bf16x4(make_float4(
            bf16x2_lo_f32(w6) * sc, bf16x2_hi_f32(w6) * sc,
            bf16x2_lo_f32(w7) * sc, bf16x2_hi_f32(w7) * sc));
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
        dst_u4[0] = make_uint4(o0.x, o0.y, o1.x, o1.y);
        dst_u4[1] = make_uint4(o2.x, o2.y, o3.x, o3.y);
    }
}

/* ============================================================================
 * 3. Token-Grouped SM121 HMMA.16816 MXFP4 MoE Prefill Kernels
 * ============================================================================ */

struct M5MoeTileMeta {
    uint16_t expert;     /* bits 0..14: expert id; bit 15: 1 if final tile of expert (evict_first) */
    uint16_t tok_cnt;    /* 1..BM */
    uint32_t tok_start;  /* starting index in sorted token array [0..P-1] */
};

static constexpr uint32_t M5_PREFILL_MOE_MAX_EXP = 512u;

/* Single-CTA (512 threads) GPU histogram + prefix sum + tile builder + token/weight scatter.
 * Zero host synchronization, CUDA-Graph safe, 6 KiB SMEM. */
template <uint32_t BM>
__global__ void __launch_bounds__(512) k_m5_moe_build_and_scatter(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    M5MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ d_sorted_w,
    uint32_t P,
    uint32_t top_k,
    uint32_t E)
{
    __shared__ uint32_t s_counts[M5_PREFILL_MOE_MAX_EXP];
    __shared__ uint32_t s_write_pos[M5_PREFILL_MOE_MAX_EXP];

    const uint32_t tid = threadIdx.x;
    s_counts[tid] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < P; p += 512u) {
        const uint32_t e = (uint32_t)topk_ids[p];
        if (e < E) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t acc     = 0u;
        uint32_t n_tiles = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t c = s_counts[e];
            s_write_pos[e]   = acc;
            if (c > 0u) {
                for (uint32_t off = 0u; off < c; off += BM) {
                    const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
                    M5MoeTileMeta tm;
                    tm.expert    = (uint16_t)(e | ((off + BM >= c) ? 0x8000u : 0u));
                    tm.tok_cnt   = (uint16_t)cnt;
                    tm.tok_start = acc + off;
                    d_tiles[n_tiles++] = tm;
                }
                acc += c;
            }
        }
        d_num_tiles[0] = n_tiles;
    }
    __syncthreads();

    for (uint32_t mk = tid; mk < P; mk += 512u) {
        const uint32_t e = (uint32_t)topk_ids[mk];
        if (e < E) {
            const uint32_t pos = atomicAdd(&s_write_pos[e], 1u);
            d_sorted_tok[pos]  = (int32_t)(mk / top_k);
            d_sorted_w[pos]    = topk_weights[mk];
        }
    }
}

/* 8-weight x NS_RUN*8-token HMMA.16816 MMA step (zero warp shuffles, bank-conflict-free SMEM). */
template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void m5_mxfp4_mma_step8_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t q0_w, uint32_t q1_w, uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][16], uint32_t g, uint32_t t, uint32_t p)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0_w, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1_w, sc1, a1_0, a3_0, a1_1, a3_1);
    const uint32_t cs = m5_swiz_k128_u4(g, t * 4u + p);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS_RUN; ++ns) {
        const uint4 xv = s_x[ns * 8u + g][cs];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
    }
}

template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void m5_mxfp4_mma_block_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    const uint4& q0, const uint4& q1, uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][16], uint32_t g, uint32_t t)
{
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.x, q1.x, sc0, sc1, s_x, g, t, 0u);
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.y, q1.y, sc0, sc1, s_x, g, t, 1u);
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.z, q1.z, sc0, sc1, s_x, g, t, 2u);
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.w, q1.w, sc0, sc1, s_x, g, t, 3u);
}

/* Stage 1: Token-Grouped MXFP4 Up-Proj + Clamped ReLU² + Routing Weight.
 * Grid:  (ceil(inter_dim / 64), max_tiles)
 * Block: 128 threads (4 warps x 16 rows = 64 output rows/CTA) */
template <uint32_t BM>
__global__ void __launch_bounds__(128) k_m5_moe_mxfp4_up_tc(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t latent_dim,
    uint32_t inter_dim,
    float clamp_val)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0     = m_base + g;
    const uint32_t r1     = r0 + 8u;
    const bool     v0     = (r0 < inter_dim);
    const bool     v1     = (r1 < inter_dim);

    const uint32_t half_k  = latent_dim >> 1;
    const uint32_t n_blk32 = latent_dim >> 5;
    const uint8_t* wr0 = up_data  + ((uint64_t)e * inter_dim + r0) * half_k;
    const uint8_t* wr1 = up_data  + ((uint64_t)e * inter_dim + r1) * half_k;
    const uint8_t* sr0 = up_scale + ((uint64_t)e * inter_dim + r0) * n_blk32;
    const uint8_t* sr1 = up_scale + ((uint64_t)e * inter_dim + r1) * n_blk32;

    __shared__ uint32_t s_toks[BM];
    __shared__ float    s_w[BM];
    __shared__ uint4    s_x[BM][16];

    if (tid < BM) {
        if (tid < batch) {
            s_toks[tid] = (uint32_t)d_sorted_tok[tok_start + tid];
            s_w[tid]    = d_sorted_w[tok_start + tid];
        } else {
            s_toks[tid] = 0u;
            s_w[tid]    = 0.0f;
        }
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol     = m5_l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */

    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        const uint4    q0     = v0 ? ld_evict_first_u4(wr0 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint4    q1     = v1 ? ld_evict_first_u4(wr1 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sc0    = v0 ? m5_ue8m0_to_bf16x2(sr0[k_lane >> 5]) : 0u;
        const uint32_t sc1    = v1 ? m5_ue8m0_to_bf16x2(sr1[k_lane >> 5]) : 0u;

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if (rb >= batch) break;
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = m5_swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(x_latent + (uint64_t)s_toks[tok] * latent_dim + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 4u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else if constexpr (NS == 8u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 32u) {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<8u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else {
            m5_mxfp4_mma_block_k128<NS>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            const float rw = s_w[ta];
            __nv_bfloat16* dst = mid_out + (uint64_t)(tok_start + ta) * inter_dim;
            if (v0) {
                const float x0 = __bfloat162float(__float2bfloat16_rn(d0[ns]));
                const float a0 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x0, clamp_val)));
                dst[r0] = __float2bfloat16_rn(a0 * rw);
            }
            if (v1) {
                const float x2 = __bfloat162float(__float2bfloat16_rn(d2[ns]));
                const float a2 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x2, clamp_val)));
                dst[r1] = __float2bfloat16_rn(a2 * rw);
            }
        }
        if (tb < batch) {
            const float rw = s_w[tb];
            __nv_bfloat16* dst = mid_out + (uint64_t)(tok_start + tb) * inter_dim;
            if (v0) {
                const float x1 = __bfloat162float(__float2bfloat16_rn(d1[ns]));
                const float a1 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x1, clamp_val)));
                dst[r0] = __float2bfloat16_rn(a1 * rw);
            }
            if (v1) {
                const float x3 = __bfloat162float(__float2bfloat16_rn(d3[ns]));
                const float a3 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x3, clamp_val)));
                dst[r1] = __float2bfloat16_rn(a3 * rw);
            }
        }
    }
}

/* Stage 2: Token-Grouped MXFP4 Down-Proj + FP32 atomicAdd into acc_scratch[T, latent_dim].
 * Grid:  (ceil(latent_dim / 64), max_tiles)
 * Block: 128 threads (4 warps x 16 rows = 64 output rows/CTA) */
template <uint32_t BM>
__global__ void __launch_bounds__(128) k_m5_moe_mxfp4_down_tc(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0     = m_base + g;
    const uint32_t r1     = r0 + 8u;
    const bool     v0     = (r0 < latent_dim);
    const bool     v1     = (r1 < latent_dim);

    const uint32_t half_k  = inter_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;
    const uint8_t* wr0 = down_data  + ((uint64_t)e * latent_dim + r0) * half_k;
    const uint8_t* wr1 = down_data  + ((uint64_t)e * latent_dim + r1) * half_k;
    const uint8_t* sr0 = down_scale + ((uint64_t)e * latent_dim + r0) * n_blk32;
    const uint8_t* sr1 = down_scale + ((uint64_t)e * latent_dim + r1) * n_blk32;

    __shared__ uint32_t s_toks[BM];
    __shared__ uint4    s_x[BM][16];

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? (uint32_t)d_sorted_tok[tok_start + tid] : 0u;
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol     = m5_l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */

    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        const uint4    q0     = v0 ? ld_evict_first_u4(wr0 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint4    q1     = v1 ? ld_evict_first_u4(wr1 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sc0    = v0 ? m5_ue8m0_to_bf16x2(sr0[k_lane >> 5]) : 0u;
        const uint32_t sc1    = v1 ? m5_ue8m0_to_bf16x2(sr1[k_lane >> 5]) : 0u;

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if (rb >= batch) break;
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = m5_swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(mid_in + (uint64_t)(tok_start + tok) * inter_dim + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 4u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else if constexpr (NS == 8u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 32u) {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<8u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else {
            m5_mxfp4_mma_block_k128<NS>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
        }
        __syncthreads();
    }

    /* Round each expert's partial to BF16 then accumulate in FP32 (matching k_m5_expert_down_sum). */
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            float* dst = acc_scratch + (uint64_t)s_toks[ta] * latent_dim;
            if (v0) atomicAdd(dst + r0, __bfloat162float(__float2bfloat16_rn(d0[ns])));
            if (v1) atomicAdd(dst + r1, __bfloat162float(__float2bfloat16_rn(d2[ns])));
        }
        if (tb < batch) {
            float* dst = acc_scratch + (uint64_t)s_toks[tb] * latent_dim;
            if (v0) atomicAdd(dst + r0, __bfloat162float(__float2bfloat16_rn(d1[ns])));
            if (v1) atomicAdd(dst + r1, __bfloat162float(__float2bfloat16_rn(d3[ns])));
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_f32_to_bf16_vec(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint64_t N)
{
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = N >> 2;
    if (i4 < n4) {
        const float4 v = reinterpret_cast<const float4*>(src)[i4];
        reinterpret_cast<uint2*>(dst)[i4] = pack_bf16x4(v);
    } else if (i4 == n4) {
        for (uint64_t j = n4 << 2; j < N; ++j) {
            dst[j] = __float2bfloat16_rn(src[j]);
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_bf16_to_f32_vec(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    uint64_t N)
{
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = N >> 2;
    if (i4 < n4) {
        const uint2 b = reinterpret_cast<const uint2*>(src)[i4];
        reinterpret_cast<float4*>(dst)[i4] = make_float4(
            bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x),
            bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
    } else if (i4 == n4) {
        for (uint64_t j = n4 << 2; j < N; ++j) {
            dst[j] = __bfloat162float(src[j]);
        }
    }
}

/* Exact top-k + logsigmoid softmax + ascending expert-id sort from precomputed FP32 router logits [T, E].
 * Matches k_m5_moe_router in kernels_moe.cu identically (1 warp per token -> 32 threads/CTA). */
__global__ void __launch_bounds__(32) k_m5_moe_router_topk_from_logits(
    const float* __restrict__ logits,
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane = threadIdx.x;
    const float* row = logits + (uint64_t)t * E;

    extern __shared__ float smem[];
    float* s_logits = smem;      /* [E] */
    float* s_select = smem + E;  /* [E] */

    for (uint32_t e = lane; e < E; e += 32u) {
        const float acc  = row[e];
        const float sig  = fast_sigmoid_f32(acc);
        const float bias = e_score_bias ? e_score_bias[e] : 0.0f;
        s_logits[e] = acc;
        s_select[e] = (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) ? (acc + bias) : (sig + bias);
    }
    __syncwarp();

    if (lane == 0u) {
        int32_t* out_id = topk_ids     + (uint64_t)t * top_k;
        float*   out_wt = topk_weights + (uint64_t)t * top_k;

        float max_ls = -FLT_MAX;
        for (uint32_t r = 0u; r < top_k; ++r) {
            float   best_s = -FLT_MAX;
            int32_t best_e = 0;
            for (uint32_t e = 0u; e < E; ++e) {
                const float sv = s_select[e];
                if (sv > best_s) {
                    best_s = sv;
                    best_e = (int32_t)e;
                }
            }
            s_select[best_e] = -FLT_MAX;
            out_id[r] = best_e;
            const float ls = -dev_softplus(-s_logits[best_e]);
            out_wt[r] = ls;
            if (ls > max_ls) max_ls = ls;
        }

        float w_sum = 0.0f;
        for (uint32_t r = 0u; r < top_k; ++r) {
            const float p = expf(out_wt[r] - max_ls);
            out_wt[r] = p;
            w_sum += p;
        }
        const float norm = routed_scale * fast_rcp_f32(w_sum + 1.0e-20f);
        for (uint32_t r = 0u; r < top_k; ++r) {
            out_wt[r] *= norm;
        }

        for (uint32_t i = 1u; i < top_k; ++i) {
            const int32_t kid = out_id[i];
            const float   kwt = out_wt[i];
            int32_t j = (int32_t)i - 1;
            while (j >= 0 && out_id[j] > kid) {
                out_id[j + 1] = out_id[j];
                out_wt[j + 1] = out_wt[j];
                --j;
            }
            out_id[j + 1] = kid;
            out_wt[j + 1] = kwt;
        }
    }
}

/* ============================================================================
 * 4. Lazy Reusable Prefill State with Leak-Free RAII Teardown (0 bytes leaked)
 * ============================================================================ */

struct M5LtAlgoKey {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t ld_out;
    uint32_t kind; /* 0 = BF16->BF16, 1 = BF16->F32, 2 = F32->F32 */
    bool operator==(const M5LtAlgoKey& o) const {
        return m == o.m && n == o.n && k == o.k && ld_out == o.ld_out && kind == o.kind;
    }
};

struct M5LtAlgoKeyHash {
    size_t operator()(const M5LtAlgoKey& k) const {
        size_t h = (size_t)k.m * 2654435761u;
        h ^= (size_t)k.n * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.k * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.ld_out * 668265263u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.kind * 374761393u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct M5PrefillState {
    static constexpr size_t LT_WORKSPACE_BYTES = 32ull * 1024ull * 1024ull; /* 32 MiB */
    static constexpr size_t MAX_DEQUANT_ELEMS  = 64ull * 1024ull * 1024ull; /* 128 MiB BF16 cap */

    std::mutex mu;

    /* cuBLASLt handle + workspace + algo cache */
    cublasLtHandle_t lt_handle       = nullptr;
    void*            d_lt_workspace  = nullptr;
    size_t           lt_ws_bytes     = 0u;
    std::unordered_map<M5LtAlgoKey, cublasLtMatmulAlgo_t, M5LtAlgoKeyHash> algo_cache;

    /* Reusable BF16 staging buffer for MXFP8/FP8/FP4 dense prefill */
    __nv_bfloat16*   d_dequant_buf   = nullptr;
    size_t           dequant_cap     = 0u; /* in BF16 elements */

    /* Reusable GPU scratch for token-grouped MXFP4 MoE prefill & TC router logits */
    uint32_t*        d_num_tiles       = nullptr;
    M5MoeTileMeta*   d_tiles           = nullptr;
    int32_t*         d_sorted_tok      = nullptr;
    float*           d_sorted_w        = nullptr;
    uint32_t         moe_cap_P         = 0u;
    uint32_t         moe_cap_tiles     = 0u;
    float*           d_router_logits   = nullptr;
    size_t           router_logits_cap = 0u;

    ~M5PrefillState() {
        release_all();
    }

    static bool is_stream_capturing(cudaStream_t stream) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        return (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
    }

    void release_moe_locked() {
        if (d_num_tiles)  { cudaFree(d_num_tiles);  d_num_tiles  = nullptr; }
        if (d_tiles)      { cudaFree(d_tiles);      d_tiles      = nullptr; }
        if (d_sorted_tok) { cudaFree(d_sorted_tok); d_sorted_tok = nullptr; }
        if (d_sorted_w)   { cudaFree(d_sorted_w);   d_sorted_w   = nullptr; }
        moe_cap_P     = 0u;
        moe_cap_tiles = 0u;
    }

    void release_all() {
        std::lock_guard<std::mutex> lk(mu);
        int dev = 0;
        const cudaError_t dev_st = cudaGetDevice(&dev);
        if (dev_st == cudaErrorCudartUnloading) {
            lt_handle       = nullptr;
            d_lt_workspace  = nullptr;
            d_dequant_buf   = nullptr;
            d_num_tiles     = nullptr;
            d_tiles         = nullptr;
            d_sorted_tok    = nullptr;
            d_sorted_w      = nullptr;
            d_router_logits = nullptr;
            algo_cache.clear();
            return;
        }
        if (lt_handle || d_lt_workspace || d_dequant_buf || d_tiles || d_num_tiles ||
            d_sorted_tok || d_sorted_w || d_router_logits) {
            cudaDeviceSynchronize();
        }
        release_moe_locked();
        if (d_router_logits) { cudaFree(d_router_logits); d_router_logits = nullptr; router_logits_cap = 0u; }
        if (d_dequant_buf)   { cudaFree(d_dequant_buf);   d_dequant_buf   = nullptr; dequant_cap = 0u; }
        if (d_lt_workspace)  { cudaFree(d_lt_workspace);  d_lt_workspace  = nullptr; lt_ws_bytes = 0u; }
        if (lt_handle)       { cublasLtDestroy(lt_handle); lt_handle = nullptr; }
        algo_cache.clear();
    }

    bool ensure_lt_locked(cudaStream_t stream) {
        if (lt_handle != nullptr && d_lt_workspace != nullptr) return true;
        if (is_stream_capturing(stream)) return false;
        if (lt_handle == nullptr) {
            if (cublasLtCreate(&lt_handle) != CUBLAS_STATUS_SUCCESS) {
                lt_handle = nullptr;
                return false;
            }
        }
        if (d_lt_workspace == nullptr) {
            if (cudaMalloc(&d_lt_workspace, LT_WORKSPACE_BYTES) != cudaSuccess) {
                d_lt_workspace = nullptr;
                lt_ws_bytes    = 0u;
                return false;
            }
            lt_ws_bytes = LT_WORKSPACE_BYTES;
        }
        return true;
    }

    bool ensure_dequant_locked(size_t need_elems, cudaStream_t stream) {
        const size_t clamped = std::min(need_elems, MAX_DEQUANT_ELEMS);
        if (d_dequant_buf != nullptr && dequant_cap >= clamped) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_dequant_buf != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_dequant_buf);
            d_dequant_buf = nullptr;
            dequant_cap   = 0u;
        }
        if (cudaMalloc(&d_dequant_buf, clamped * sizeof(__nv_bfloat16)) != cudaSuccess) {
            d_dequant_buf = nullptr;
            dequant_cap   = 0u;
            return false;
        }
        dequant_cap = clamped;
        return true;
    }

    bool ensure_moe_locked(uint32_t P, uint32_t max_tiles, cudaStream_t stream) {
        if (d_tiles != nullptr && moe_cap_P >= P && moe_cap_tiles >= max_tiles) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_tiles != nullptr) {
            cudaStreamSynchronize(stream);
            release_moe_locked();
        }
        const uint32_t new_P     = std::max(P, 2048u);
        const uint32_t new_tiles = std::max(max_tiles, 1024u);
        if (cudaMalloc(&d_num_tiles,  sizeof(uint32_t))                != cudaSuccess ||
            cudaMalloc(&d_tiles,      (size_t)new_tiles * sizeof(M5MoeTileMeta)) != cudaSuccess ||
            cudaMalloc(&d_sorted_tok, (size_t)new_P * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_sorted_w,   (size_t)new_P * sizeof(float))   != cudaSuccess) {
            release_moe_locked();
            return false;
        }
        moe_cap_P     = new_P;
        moe_cap_tiles = new_tiles;
        return true;
    }

    bool ensure_router_logits_locked(size_t need_floats, cudaStream_t stream) {
        if (d_router_logits != nullptr && router_logits_cap >= need_floats) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_router_logits != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_router_logits);
            d_router_logits   = nullptr;
            router_logits_cap = 0u;
        }
        if (cudaMalloc(&d_router_logits, need_floats * sizeof(float)) != cudaSuccess) {
            d_router_logits   = nullptr;
            router_logits_cap = 0u;
            return false;
        }
        router_logits_cap = need_floats;
        return true;
    }

    bool lookup_or_find_algo_locked(
        uint32_t m, uint32_t n, uint32_t k, uint32_t ld_out, uint32_t kind,
        cublasLtMatmulDesc_t desc,
        cublasLtMatrixLayout_t layA,
        cublasLtMatrixLayout_t layB,
        cublasLtMatrixLayout_t layC,
        cublasLtMatrixLayout_t layD,
        cublasLtMatmulAlgo_t& out_algo)
    {
        const M5LtAlgoKey key{m, n, k, ld_out, kind};
        auto it = algo_cache.find(key);
        if (it != algo_cache.end()) {
            out_algo = it->second;
            return true;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        size_t max_ws = lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        cublasLtMatmulHeuristicResult_t heur[8];
        int returned = 0;
        bool found = false;
        if (cublasLtMatmulAlgoGetHeuristic(
                lt_handle, desc, layA, layB, layC, layD, pref, 8, heur, &returned) == CUBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < returned; ++i) {
                if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                    out_algo = heur[i].algo;
                    found    = true;
                    break;
                }
            }
        }
        cublasLtMatmulPreferenceDestroy(pref);
        if (found) {
            algo_cache[key] = out_algo;
        }
        return found;
    }
};

/* Function-local static: constructed lazily AFTER cudart init -> destroyed BEFORE cudart teardown! */
M5PrefillState& get_prefill_state() {
    static M5PrefillState s_state;
    return s_state;
}

bool run_bf16_lt_gemm_locked(
    M5PrefillState& st,
    const __nv_bfloat16* d_w_bf16, /* [m_rows, k_cols] row-major */
    const __nv_bfloat16* d_x_bf16, /* [n_toks, k_cols] row-major */
    __nv_bfloat16* d_y_bf16,       /* [n_toks, ld_out] row-major, writing cols [0..m_rows-1] */
    uint32_t m_rows,
    uint32_t n_toks,
    uint32_t k_cols,
    uint32_t ld_out,
    bool accumulate,
    cudaStream_t stream)
{
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;

    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const cublasOperation_t opA = CUBLAS_OP_T;
    const cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    bool ok = false;
    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, k_cols, m_rows, k_cols) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, k_cols, n_toks, k_cols) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, m_rows, n_toks, ld_out) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, m_rows, n_toks, ld_out) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulAlgo_t algo{};
        if (st.lookup_or_find_algo_locked(m_rows, n_toks, k_cols, ld_out, 0u, desc, layA, layB, layC, layD, algo)) {
            const float alpha = 1.0f;
            const float beta  = accumulate ? 1.0f : 0.0f;
            const cublasStatus_t status = cublasLtMatmul(
                st.lt_handle,
                desc,
                &alpha,
                d_w_bf16, layA,
                d_x_bf16, layB,
                &beta,
                d_y_bf16, layC,
                d_y_bf16, layD,
                &algo,
                st.d_lt_workspace,
                st.lt_ws_bytes,
                stream);
            ok = (status == CUBLAS_STATUS_SUCCESS);
        }
    }

    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatmulDescDestroy(desc);
    return ok;
}

} /* anonymous namespace */

/* ============================================================================
 * 5. Host Dispatchers (called from kernels_core.cu and kernels_moe.cu)
 * ============================================================================ */

bool try_launch_linear_bf16_prefill_tc(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    cudaStream_t stream)
{
    if (T < 8u || W.rows < 16u || W.cols < 32u || !X || !W.data || !Y) return false;
    if (M5PrefillState::is_stream_capturing(stream)) return false;
    if ((((uintptr_t)X | (uintptr_t)W.data | (uintptr_t)Y) & 15u) != 0u) return false;

    const bool need_dequant = (W.format != M5_WEIGHT_BF16);
    if (need_dequant) {
        if (W.format == M5_WEIGHT_MXFP8 || W.format == M5_WEIGHT_MXFP4 || W.format == M5_WEIGHT_NVFP4) {
            if ((W.cols & 31u) != 0u || !W.scale) return false;
        } else {
            if ((W.cols & 15u) != 0u) return false;
            if ((W.format == M5_WEIGHT_FP8_CHANNEL || W.format == M5_WEIGHT_FP8_BLOCK128) && !W.scale_f32) {
                return false;
            }
        }
    }

    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_lt_locked(stream)) return false;

    if (!need_dequant) {
        return run_bf16_lt_gemm_locked(
            st,
            reinterpret_cast<const __nv_bfloat16*>(W.data),
            X, Y,
            W.rows, T, W.cols, W.rows,
            accumulate, stream);
    }

    const size_t total_elems = (size_t)W.rows * (size_t)W.cols;
    if (!st.ensure_dequant_locked(total_elems, stream)) return false;

    /* Compute row slab size (multiple of 128 so Y + row_off stays 256B aligned if chunked). */
    uint32_t max_rows_per_slab = (uint32_t)(st.dequant_cap / (size_t)W.cols);
    if (max_rows_per_slab < W.rows) {
        max_rows_per_slab &= ~127u;
        if (max_rows_per_slab == 0u) return false;
    }

    const uint32_t vec16_per_row = W.cols >> 4;
    const uint32_t grid_x        = (vec16_per_row + 255u) / 256u;
    for (uint32_t row_off = 0u; row_off < W.rows; row_off += max_rows_per_slab) {
        const uint32_t chunk_rows = std::min(W.rows - row_off, max_rows_per_slab);
        const dim3     grid(grid_x, chunk_rows);

        switch (W.format) {
            case M5_WEIGHT_MXFP8:
                k_mxfp8_to_bf16_vec<<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_FP8_TENSOR:
                k_fp8_to_bf16_vec<M5_WEIGHT_FP8_TENSOR><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_FP8_CHANNEL:
                k_fp8_to_bf16_vec<M5_WEIGHT_FP8_CHANNEL><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_FP8_BLOCK128:
                k_fp8_to_bf16_vec<M5_WEIGHT_FP8_BLOCK128><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_MXFP4:
                k_fp4_to_bf16_vec<true><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale, 1.0f,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_NVFP4:
                k_fp4_to_bf16_vec<false><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            default:
                return false;
        }

        if (!run_bf16_lt_gemm_locked(
                st,
                st.d_dequant_buf,
                X,
                Y + row_off,
                chunk_rows, T, W.cols, W.rows,
                accumulate, stream)) {
            return false;
        }
    }
    return true;
}

bool try_launch_m5_routed_experts_mxfp4_prefill_tc(
    const __nv_bfloat16* x_latent,
    const M5ExpertWeights& experts,
    const int32_t* topk_ids,
    const float* topk_weights,
    __nv_bfloat16* out_latent,
    __nv_bfloat16* mid_scratch,
    float* acc_scratch,
    uint32_t T, uint32_t top_k,
    float clamp_val,
    cudaStream_t stream)
{
    if (T < 16u || top_k == 0u || experts.format != M5_WEIGHT_MXFP4) return false;
    if (M5PrefillState::is_stream_capturing(stream)) return false;
    if (experts.n_experts == 0u || experts.n_experts > M5_PREFILL_MOE_MAX_EXP) return false;
    if ((experts.latent_dim & 127u) != 0u || (experts.inter_dim & 127u) != 0u) return false;
    if (experts.latent_dim == 0u || experts.inter_dim == 0u) return false;
    if (!x_latent || !experts.up_data || !experts.up_scale || !experts.down_data || !experts.down_scale ||
        !topk_ids || !topk_weights || !out_latent || !mid_scratch || !acc_scratch) {
        return false;
    }
    if ((((uintptr_t)x_latent | (uintptr_t)experts.up_data | (uintptr_t)experts.down_data |
          (uintptr_t)mid_scratch) & 15u) != 0u) {
        return false;
    }

    const uint32_t P         = T * top_k;
    const bool     use_bm64  = (T >= 1024u);
    const uint32_t BM        = use_bm64 ? 64u : 32u;
    const uint32_t max_tiles = std::min(P, experts.n_experts + (P / BM));

    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_moe_locked(P, max_tiles, stream)) return false;

    const uint32_t up_grid_x = (experts.inter_dim  + 63u) / 64u;
    const uint32_t dn_grid_x = (experts.latent_dim + 63u) / 64u;

    cudaMemsetAsync(acc_scratch, 0, (size_t)T * (size_t)experts.latent_dim * sizeof(float), stream);

    if (use_bm64) {
        k_m5_moe_build_and_scatter<64u><<<1u, 512u, 0, stream>>>(
            topk_ids, topk_weights,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
            P, top_k, experts.n_experts);

        k_m5_moe_mxfp4_up_tc<64u><<<dim3(up_grid_x, max_tiles), 128u, 0, stream>>>(
            x_latent,
            reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
            mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);

        k_m5_moe_mxfp4_down_tc<64u><<<dim3(dn_grid_x, max_tiles), 128u, 0, stream>>>(
            mid_scratch,
            reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
            acc_scratch, experts.latent_dim, experts.inter_dim);
    } else {
        k_m5_moe_build_and_scatter<32u><<<1u, 512u, 0, stream>>>(
            topk_ids, topk_weights,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
            P, top_k, experts.n_experts);

        k_m5_moe_mxfp4_up_tc<32u><<<dim3(up_grid_x, max_tiles), 128u, 0, stream>>>(
            x_latent,
            reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
            mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);

        k_m5_moe_mxfp4_down_tc<32u><<<dim3(dn_grid_x, max_tiles), 128u, 0, stream>>>(
            mid_scratch,
            reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
            acc_scratch, experts.latent_dim, experts.inter_dim);
    }

    const uint64_t total_out = (uint64_t)T * (uint64_t)experts.latent_dim;
    const uint32_t cast_grid = (uint32_t)(((total_out >> 2) + 1ull + 255ull) / 256ull);
    k_m5_f32_to_bf16_vec<<<cast_grid, 256u, 0, stream>>>(acc_scratch, out_latent, total_out);
    return true;
}

bool try_launch_m5_moe_router_prefill_tc(
    const __nv_bfloat16* x_routed,
    const __nv_bfloat16* gate_w_bf16,
    const float* gate_w_fp32,
    const float* e_score_bias,
    int32_t* topk_ids,
    float* topk_weights,
    uint32_t T, uint32_t H, uint32_t E, uint32_t top_k,
    float routed_scale,
    M5RouterBiasSpace bias_space,
    cudaStream_t stream)
{
    if (T < 16u || E < 16u || E > 2048u || H < 64u || top_k == 0u) return false;
    if (M5PrefillState::is_stream_capturing(stream)) return false;
    if (!x_routed || (!gate_w_bf16 && !gate_w_fp32)) return false;

    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_lt_locked(stream)) return false;
    if (!st.ensure_router_logits_locked((size_t)T * (size_t)E, stream)) return false;

    const bool is_f32 = (gate_w_fp32 != nullptr);
    const void* ptrA  = is_f32 ? reinterpret_cast<const void*>(gate_w_fp32)
                               : reinterpret_cast<const void*>(gate_w_bf16);
    const void* ptrB  = nullptr;

    if (is_f32) {
        const size_t x_f32_bf16_equiv = (size_t)T * (size_t)H * 2u; /* 4B/elem = 2 BF16 elems */
        if (x_f32_bf16_equiv > M5PrefillState::MAX_DEQUANT_ELEMS) return false;
        if (!st.ensure_dequant_locked(x_f32_bf16_equiv, stream)) return false;
        float* d_x_f32 = reinterpret_cast<float*>(st.d_dequant_buf);
        const uint64_t total_x = (uint64_t)T * (uint64_t)H;
        const uint32_t cgrid   = (uint32_t)(((total_x >> 2) + 1ull + 255ull) / 256ull);
        k_m5_bf16_to_f32_vec<<<cgrid, 256u, 0, stream>>>(x_routed, d_x_f32, total_x);
        ptrB = d_x_f32;
    } else {
        ptrB = x_routed;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const cublasOperation_t opA = CUBLAS_OP_T;
    const cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    const cudaDataType_t in_dt = is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    const uint32_t       kind  = is_f32 ? 2u : 1u;

    bool ok = false;
    if (cublasLtMatrixLayoutCreate(&layA, in_dt,      H, E, H) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB, in_dt,      H, T, H) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, E, T, E) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_32F, E, T, E) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulAlgo_t algo{};
        if (st.lookup_or_find_algo_locked(E, T, H, E, kind, desc, layA, layB, layC, layD, algo)) {
            const float alpha = 1.0f;
            const float beta  = 0.0f;
            ok = (cublasLtMatmul(
                      st.lt_handle, desc,
                      &alpha,
                      ptrA, layA,
                      ptrB, layB,
                      &beta,
                      st.d_router_logits, layC,
                      st.d_router_logits, layD,
                      &algo,
                      st.d_lt_workspace, st.lt_ws_bytes,
                      stream) == CUBLAS_STATUS_SUCCESS);
        }
    }

    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatmulDescDestroy(desc);

    if (!ok) return false;

    const size_t smem_bytes = (size_t)E * 2u * sizeof(float);
    k_m5_moe_router_topk_from_logits<<<T, 32u, smem_bytes, stream>>>(
        st.d_router_logits, e_score_bias, topk_ids, topk_weights,
        T, E, top_k, routed_scale, (uint32_t)bias_space);
    return true;
}

} /* namespace m5 */
} /* namespace sparkles */
