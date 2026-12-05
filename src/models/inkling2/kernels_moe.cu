/*
 * Bespoke SM121 MoE Kernels for thinkingmachines/Inkling-2-Mini:
 *   - FP32 Sigmoid Top-8 Router (biased selection, unbiased normalized weights * 8.0)
 *   - Native NVFP4 (L0..19) fused interleaved w13 + SoftcappedSwiGLU(4, 25) & w2 reduce
 *   - Native MXFP8 (L20..23) fused interleaved w13 + SoftcappedSwiGLU(4, 25) & w2 reduce
 */

#include "inkling2_common.cuh"
#include "inkling2_kernels.h"

namespace sparkles {
namespace ink2 {

/* ============================================================================
 * 1. Parallel Multi-CTA MoE Router (128 experts, top-8, FP32, sigmoid + bias)
 *    Stage 1: 32 CTAs/token (4 warps/CTA = 1 warp/expert, 256-bit loads) -> all 48 SMs active!
 *    Stage 2: 1 CTA/token (128 threads = 1 thread/expert) -> warp-reduced top-8 in ~1 us!
 * ============================================================================ */
__global__ void __launch_bounds__(128) k_moe_router_scores(const __nv_bfloat16* __restrict__ x,
                                                           const __nv_bfloat16* __restrict__ w,
                                                           const float* __restrict__ bias,
                                                           float* __restrict__ out_scores,
                                                           float* __restrict__ out_biased,
                                                           uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t e = blockIdx.x * 4u + warp;
    if (m >= M || e >= INK2_N_EXP) return;

    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const __nv_bfloat16* wp = w + (size_t)e * INK2_H;
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < INK2_H; k += 512u) {
        const uint4 xv0 = *(const uint4*)(xp + k);
        const uint4 xv1 = *(const uint4*)(xp + k + 8u);
        uint4 wa, wb;
        ld_stream_256b_u8(wp + k, wa, wb);
        acc += bf16_oct_dot(wa,
                            make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)),
                            make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)));
        acc += bf16_oct_dot(wb,
                            make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)),
                            make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        float sc = dev_sigmoid(acc);
        out_scores[(size_t)m * INK2_N_EXP + e] = sc;
        out_biased[(size_t)m * INK2_N_EXP + e] = sc + bias[e];
    }
}

__global__ void __launch_bounds__(128) k_moe_router_topk(const float* __restrict__ in_scores,
                                                         const float* __restrict__ in_biased,
                                                         int32_t* __restrict__ top_idx,
                                                         float* __restrict__ top_w,
                                                         uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x; /* 0..127 */
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_sc[INK2_N_EXP];
    __shared__ float wv[4];
    __shared__ int32_t wi[4];
    __shared__ int32_t sel[INK2_TOP_K];
    __shared__ float sel_w[INK2_TOP_K];

    float bval = in_biased[(size_t)m * INK2_N_EXP + tid];
    s_sc[tid] = in_scores[(size_t)m * INK2_N_EXP + tid];
    __syncthreads();

    for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
        float bv = bval;
        int32_t bi = (int32_t)tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { wv[warp] = bv; wi[warp] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float mv = wv[0]; int32_t mi = wi[0];
            for (uint32_t w = 1u; w < 4u; ++w) {
                if (wv[w] > mv || (wv[w] == mv && wi[w] < mi)) { mv = wv[w]; mi = wi[w]; }
            }
            sel[k] = mi;
            sel_w[k] = s_sc[mi];
        }
        __syncthreads();
        if ((int32_t)tid == sel[k]) bval = -FLT_MAX;
    }

    if (tid == 0u) {
        float sum_w = 0.0f;
        for (uint32_t k = 0u; k < INK2_TOP_K; ++k) sum_w += sel_w[k];
        const float scale = INK2_ROUTE_SCALE / (sum_w + 1.0e-20f);
        for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
            top_idx[(size_t)m * INK2_TOP_K + k] = sel[k];
            top_w[(size_t)m * INK2_TOP_K + k] = sel_w[k] * scale;
        }
    }
}

void launch_moe_router(const __nv_bfloat16* d_x,
                       const __nv_bfloat16* d_w,
                       const float* d_bias,
                       float* d_router_scores,
                       float* d_router_biased,
                       int32_t* d_top_idx,
                       float* d_top_w,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    dim3 g1(INK2_N_EXP / 4u, M);
    k_moe_router_scores<<<g1, 128, 0, stream>>>(d_x, d_w, d_bias, d_router_scores, d_router_biased, M);
    k_moe_router_topk<<<M, 128, 0, stream>>>(d_router_scores, d_router_biased, d_top_idx, d_top_w, M);
}

/* ============================================================================
 * 2. Native NVFP4 Experts (L0..19) — Tail-Free Exact-9-Iter Half/Quarter-Warp:
 *    - w13: 144 blocks of 16 -> 16 threads (half-warp) per i -> EXACTLY 9 iters/lane (100% util!)
 *           8 channels/CTA (128 threads), 128B coalesced half-warp loads!
 *    - w2 :  72 blocks of 16 ->  8 threads (quarter-warp) per 2 rows -> EXACTLY 9 iters/lane (100% util!)
 *           16 half-pairs = 32 rows/CTA (128 threads), 64B coalesced quarter-warp loads!
 * ============================================================================ */
__device__ __forceinline__ float subwarp_sum16(float v, uint32_t hmask) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(hmask, v, off);
    return v;
}

__device__ __forceinline__ float subwarp_sum8(float v, uint32_t qmask) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(qmask, v, off);
    return v;
}

__global__ void __launch_bounds__(128) k_moe_nvfp4_w13(const __nv_bfloat16* __restrict__ x,
                                                       const int32_t* __restrict__ top_idx,
                                                       const uint8_t* __restrict__ w13,
                                                       const uint8_t* __restrict__ w13_scale,
                                                       const float* __restrict__ w13_factor,
                                                       __nv_bfloat16* __restrict__ act_buf,
                                                       uint32_t M) {
    const uint32_t mk = blockIdx.y;
    const uint32_t m  = mk / INK2_TOP_K;
    const uint32_t slot_k = mk % INK2_TOP_K;
    const uint32_t hw = threadIdx.x >> 4;   /* 0..7 */
    const uint32_t hl = threadIdx.x & 15u;  /* 0..15 */
    const uint32_t i = blockIdx.x * 8u + hw;
    if (m >= M || i >= INK2_I) return;

    const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
    const float factor = w13_factor[e];
    const uint64_t pol = l2_evict_first_policy();

    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = w13 + g_row * (INK2_H / 2u);
    const uint8_t* wu = w13 + u_row * (INK2_H / 2u);
    const uint8_t* sg = w13_scale + g_row * (INK2_H / 16u);
    const uint8_t* su = w13_scale + u_row * (INK2_H / 16u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    /* 144 / 16 = EXACTLY 9 iterations -> 100.0% lane utilization, zero tail! */
    #pragma unroll 3
    for (uint32_t blk = hl; blk < (INK2_H / 16u); blk += 16u) {
        const __nv_bfloat16* xb = xp + blk * 16u;
        const uint4 xv0 = *(const uint4*)(xb + 0u);
        const uint4 xv1 = *(const uint4*)(xb + 8u);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));

        const uint2 qg = ld_evict_first_u2(wg + blk * 8u, pol);
        const uint2 qu = ld_evict_first_u2(wu + blk * 8u, pol);
        acc_g = fmaf(fp4_block16_dot_reg(qg.x, qg.y, x0, x1, x2, x3), e4m3_to_f32(sg[blk]), acc_g);
        acc_u = fmaf(fp4_block16_dot_reg(qu.x, qu.y, x0, x1, x2, x3), e4m3_to_f32(su[blk]), acc_u);
    }

    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    acc_g = subwarp_sum16(acc_g, hmask) * factor;
    acc_u = subwarp_sum16(acc_u, hmask) * factor;
    if (hl == 0u) {
        act_buf[(size_t)mk * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(acc_g, acc_u));
    }
}

__global__ void __launch_bounds__(128) k_moe_nvfp4_w2(const __nv_bfloat16* __restrict__ act_buf,
                                                      const int32_t* __restrict__ top_idx,
                                                      const float* __restrict__ top_w,
                                                      const uint8_t* __restrict__ w2,
                                                      const uint8_t* __restrict__ w2_scale,
                                                      const float* __restrict__ w2_factor,
                                                      __nv_bfloat16* __restrict__ out,
                                                      uint32_t M) {
    /* 16 quarter-warps (8 threads each) x 2 rows = 32 output rows/CTA -> 72 CTAs = 1.5 waves on 48 SMs;
     * use 1 row per quarter-warp (16 rows/CTA -> 144 CTAs = 3 waves on 48 SMs!) with EXACTLY 9 iters/lane! */
    const uint32_t m = blockIdx.y;
    const uint32_t qw = threadIdx.x >> 3;   /* 0..15 */
    const uint32_t ql = threadIdx.x & 7u;   /* 0..7 */
    const uint32_t r = blockIdx.x * 16u + qw;
    if (m >= M || r >= INK2_H) return;
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t qmask = 0xffu << (threadIdx.x & 24u);

    float total = 0.0f;
    for (uint32_t slot_k = 0u; slot_k < INK2_TOP_K; ++slot_k) {
        const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
        const float rw = top_w[(size_t)m * INK2_TOP_K + slot_k];
        const float factor = w2_factor[e];

        const __nv_bfloat16* ap = act_buf + ((size_t)m * INK2_TOP_K + slot_k) * INK2_I;
        const size_t w_row = (size_t)e * INK2_H + r;
        const uint8_t* wp = w2 + w_row * (INK2_I / 2u);
        const uint8_t* sp = w2_scale + w_row * (INK2_I / 16u);

        float acc = 0.0f;
        /* 72 / 8 = EXACTLY 9 iterations -> 100.0% lane utilization, zero tail! */
        #pragma unroll 3
        for (uint32_t blk = ql; blk < (INK2_I / 16u); blk += 8u) {
            const __nv_bfloat16* ab = ap + blk * 16u;
            const uint4 av0 = *(const uint4*)(ab + 0u);
            const uint4 av1 = *(const uint4*)(ab + 8u);
            const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
            const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
            const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
            const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
            const uint2 qv = ld_evict_first_u2(wp + blk * 8u, pol);
            acc = fmaf(fp4_block16_dot_reg(qv.x, qv.y, a0, a1, a2, a3), e4m3_to_f32(sp[blk]), acc);
        }
        total = fmaf(subwarp_sum8(acc, qmask), factor * rw, total);
    }

    if (ql == 0u) {
        out[(size_t)m * INK2_H + r] = f32_to_bf16(total);
    }
}

void launch_moe_nvfp4(const __nv_bfloat16* d_x,
                      const int32_t* d_top_idx,
                      const float* d_top_w,
                      const uint8_t* d_w13,
                      const uint8_t* d_w13_scale,
                      const float* d_w13_factor,
                      const uint8_t* d_w2,
                      const uint8_t* d_w2_scale,
                      const float* d_w2_factor,
                      __nv_bfloat16* d_act_buf,
                      __nv_bfloat16* d_out,
                      uint32_t M,
                      cudaStream_t stream) {
    if (M == 0u) return;
    dim3 g1((INK2_I + 7u) / 8u, M * INK2_TOP_K);
    k_moe_nvfp4_w13<<<g1, 128, 0, stream>>>(d_x, d_top_idx, d_w13, d_w13_scale, d_w13_factor, d_act_buf, M);
    dim3 g2((INK2_H + 15u) / 16u, M);
    k_moe_nvfp4_w2<<<g2, 128, 0, stream>>>(d_act_buf, d_top_idx, d_top_w, d_w2, d_w2_scale, d_w2_factor, d_out, M);
}

/* ============================================================================
 * 3. Native MXFP8 Experts (L20..23):
 *    w13[128, 2304, 2304] E4M3 (interleaved [gate_i, up_i]), w13_scale[128, 2304, 72] UE8M0
 *    w2 [128, 2304, 1152] E4M3,                               w2_scale [128, 2304, 36] UE8M0
 *    Vectorized 256-bit L2::evict_first loads (1 full 32-byte MXFP8 block/load)!
 * ============================================================================ */
__device__ __forceinline__ float fp8_block32_dot_reg(
    const uint4& wv0, const uint4& wv1,
    const float4& x0, const float4& x1, const float4& x2, const float4& x3,
    const float4& x4, const float4& x5, const float4& x6, const float4& x7) {
    return fp8_quad_dot(wv0.x, x0) + fp8_quad_dot(wv0.y, x1) +
           fp8_quad_dot(wv0.z, x2) + fp8_quad_dot(wv0.w, x3) +
           fp8_quad_dot(wv1.x, x4) + fp8_quad_dot(wv1.y, x5) +
           fp8_quad_dot(wv1.z, x6) + fp8_quad_dot(wv1.w, x7);
}

__global__ void __launch_bounds__(128) k_moe_mxfp8_w13(const __nv_bfloat16* __restrict__ x,
                                                       const int32_t* __restrict__ top_idx,
                                                       const uint8_t* __restrict__ w13,
                                                       const uint8_t* __restrict__ w13_scale,
                                                       __nv_bfloat16* __restrict__ act_buf,
                                                       uint32_t M) {
    const uint32_t mk = blockIdx.y;
    const uint32_t m  = mk / INK2_TOP_K;
    const uint32_t slot_k = mk % INK2_TOP_K;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * 4u + warp;
    if (m >= M || i >= INK2_I) return;

    const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
    const uint64_t pol = l2_evict_first_policy();
    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = w13 + g_row * INK2_H;
    const uint8_t* wu = w13 + u_row * INK2_H;
    const uint8_t* sg = w13_scale + g_row * (INK2_H / 32u);
    const uint8_t* su = w13_scale + u_row * (INK2_H / 32u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t blk = lane; blk < (INK2_H / 32u); blk += 32u) {
        const __nv_bfloat16* xb = xp + blk * 32u;
        const uint4 xv0 = *(const uint4*)(xb + 0u);
        const uint4 xv1 = *(const uint4*)(xb + 8u);
        const uint4 xv2 = *(const uint4*)(xb + 16u);
        const uint4 xv3 = *(const uint4*)(xb + 24u);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
        const float4 x4 = make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y));
        const float4 x5 = make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w));
        const float4 x6 = make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y));
        const float4 x7 = make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w));

        uint4 wg0, wg1, wu0, wu1;
        ld_evict_first_256b_u8(wg + blk * 32u, pol, wg0, wg1);
        ld_evict_first_256b_u8(wu + blk * 32u, pol, wu0, wu1);
        acc_g = fmaf(fp8_block32_dot_reg(wg0, wg1, x0, x1, x2, x3, x4, x5, x6, x7), ue8m0_to_f32(sg[blk]), acc_g);
        acc_u = fmaf(fp8_block32_dot_reg(wu0, wu1, x0, x1, x2, x3, x4, x5, x6, x7), ue8m0_to_f32(su[blk]), acc_u);
    }

    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0u) {
        act_buf[(size_t)mk * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(acc_g, acc_u));
    }
}

__global__ void __launch_bounds__(128) k_moe_mxfp8_w2(const __nv_bfloat16* __restrict__ act_buf,
                                                      const int32_t* __restrict__ top_idx,
                                                      const float* __restrict__ top_w,
                                                      const uint8_t* __restrict__ w2,
                                                      const uint8_t* __restrict__ w2_scale,
                                                      __nv_bfloat16* __restrict__ out,
                                                      uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (m >= M || r0 >= INK2_H) return;
    const uint64_t pol = l2_evict_first_policy();

    float total0 = 0.0f, total1 = 0.0f;
    for (uint32_t slot_k = 0u; slot_k < INK2_TOP_K; ++slot_k) {
        const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
        const float rw = top_w[(size_t)m * INK2_TOP_K + slot_k];
        const __nv_bfloat16* ap = act_buf + ((size_t)m * INK2_TOP_K + slot_k) * INK2_I;
        const size_t w_row0 = (size_t)e * INK2_H + r0;
        const uint8_t* wp0 = w2 + w_row0 * INK2_I;
        const uint8_t* wp1 = wp0 + INK2_I;
        const uint8_t* sp0 = w2_scale + w_row0 * (INK2_I / 32u);
        const uint8_t* sp1 = sp0 + (INK2_I / 32u);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t blk = lane; blk < (INK2_I / 32u); blk += 32u) {
            const __nv_bfloat16* ab = ap + blk * 32u;
            const uint4 av0 = *(const uint4*)(ab + 0u);
            const uint4 av1 = *(const uint4*)(ab + 8u);
            const uint4 av2 = *(const uint4*)(ab + 16u);
            const uint4 av3 = *(const uint4*)(ab + 24u);
            const float4 x0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
            const float4 x4 = make_float4(bf16x2_lo_f32(av2.x), bf16x2_hi_f32(av2.x), bf16x2_lo_f32(av2.y), bf16x2_hi_f32(av2.y));
            const float4 x5 = make_float4(bf16x2_lo_f32(av2.z), bf16x2_hi_f32(av2.z), bf16x2_lo_f32(av2.w), bf16x2_hi_f32(av2.w));
            const float4 x6 = make_float4(bf16x2_lo_f32(av3.x), bf16x2_hi_f32(av3.x), bf16x2_lo_f32(av3.y), bf16x2_hi_f32(av3.y));
            const float4 x7 = make_float4(bf16x2_lo_f32(av3.z), bf16x2_hi_f32(av3.z), bf16x2_lo_f32(av3.w), bf16x2_hi_f32(av3.w));

            uint4 w0a, w0b, w1a, w1b;
            ld_evict_first_256b_u8(wp0 + blk * 32u, pol, w0a, w0b);
            ld_evict_first_256b_u8(wp1 + blk * 32u, pol, w1a, w1b);
            acc0 = fmaf(fp8_block32_dot_reg(w0a, w0b, x0, x1, x2, x3, x4, x5, x6, x7), ue8m0_to_f32(sp0[blk]), acc0);
            acc1 = fmaf(fp8_block32_dot_reg(w1a, w1b, x0, x1, x2, x3, x4, x5, x6, x7), ue8m0_to_f32(sp1[blk]), acc1);
        }
        total0 = fmaf(warp_sum(acc0), rw, total0);
        total1 = fmaf(warp_sum(acc1), rw, total1);
    }

    if (lane == 0u) {
        out[(size_t)m * INK2_H + r0]      = f32_to_bf16(total0);
        out[(size_t)m * INK2_H + r0 + 1u] = f32_to_bf16(total1);
    }
}

void launch_moe_mxfp8(const __nv_bfloat16* d_x,
                      const int32_t* d_top_idx,
                      const float* d_top_w,
                      const uint8_t* d_w13,
                      const uint8_t* d_w13_scale,
                      const uint8_t* d_w2,
                      const uint8_t* d_w2_scale,
                      __nv_bfloat16* d_act_buf,
                      __nv_bfloat16* d_out,
                      uint32_t M,
                      cudaStream_t stream) {
    if (M == 0u) return;
    dim3 g1((INK2_I + 3u) / 4u, M * INK2_TOP_K);
    k_moe_mxfp8_w13<<<g1, 128, 0, stream>>>(d_x, d_top_idx, d_w13, d_w13_scale, d_act_buf, M);
    dim3 g2((INK2_H + 7u) / 8u, M);
    k_moe_mxfp8_w2<<<g2, 128, 0, stream>>>(d_act_buf, d_top_idx, d_top_w, d_w2, d_w2_scale, d_out, M);
}

} /* namespace ink2 */
} /* namespace sparkles */
