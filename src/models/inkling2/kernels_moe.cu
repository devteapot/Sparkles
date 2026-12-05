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
 * 1. MoE Router (128 experts, top-8, FP32, sigmoid + bias selection)
 * ============================================================================ */
__global__ void k_moe_router(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ w,
                             const float* __restrict__ bias,
                             int32_t* __restrict__ top_idx,
                             float* __restrict__ top_w,
                             uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    __shared__ float scores[INK2_N_EXP];
    __shared__ float biased[INK2_N_EXP];

    /* 4 warps = 128 threads -> 1 thread per expert? No, 1 warp computes 32 experts sequentially
     * with coalesced 128-bit loads across lanes! */
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    for (uint32_t e = warp; e < INK2_N_EXP; e += 4u) {
        const __nv_bfloat16* wp = w + (size_t)e * INK2_H;
        float acc = 0.0f;
        for (uint32_t k = lane * 8u; k < INK2_H; k += 256u) {
            const uint4 wv = ld_cs_u4(wp + k);
            const uint4 xv = *(const uint4*)(xp + k);
            const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                          bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                          bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
            acc += bf16_oct_dot(wv, x0, x1);
        }
        acc = warp_sum(acc);
        if (lane == 0u) {
            float sc = dev_sigmoid(acc);
            scores[e] = sc;
            biased[e] = sc + bias[e];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        int32_t sel[INK2_TOP_K];
        float   sel_w[INK2_TOP_K];
        float   sum_w = 0.0f;

        for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
            float best_b = -FLT_MAX;
            int32_t best_e = 0;
            for (uint32_t e = 0u; e < INK2_N_EXP; ++e) {
                float b = biased[e];
                if (b > best_b) {
                    best_b = b;
                    best_e = (int32_t)e;
                }
            }
            biased[best_e] = -FLT_MAX;
            sel[k] = best_e;
            sel_w[k] = scores[best_e];
            sum_w += sel_w[k];
        }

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
                       int32_t* d_top_idx,
                       float* d_top_w,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    k_moe_router<<<M, 128, 0, stream>>>(d_x, d_w, d_bias, d_top_idx, d_top_w, M);
}

/* ============================================================================
 * 2. Native NVFP4 Experts (L0..19):
 *    w13[128, 2304, 1152] U8 (interleaved [gate_i, up_i]), w13_scale[128, 2304, 144] E4M3
 *    w2 [128, 2304,  576] U8,                               w2_scale [128, 2304,  72] E4M3
 * ============================================================================ */
__global__ void k_moe_nvfp4_w13(const __nv_bfloat16* __restrict__ x,
                                const int32_t* __restrict__ top_idx,
                                const uint8_t* __restrict__ w13,
                                const uint8_t* __restrict__ w13_scale,
                                const float* __restrict__ w13_factor,
                                __nv_bfloat16* __restrict__ act_buf,
                                uint32_t M) {
    /* 4 warps/block -> 1 warp per intermediate output i in 0..1151, grid.y = M * 8 */
    const uint32_t mk = blockIdx.y;
    const uint32_t m  = mk / INK2_TOP_K;
    const uint32_t slot_k = mk % INK2_TOP_K;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * 4u + warp;
    if (m >= M || i >= INK2_I) return;

    const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
    const float factor = w13_factor[e];

    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = w13 + g_row * (INK2_H / 2u);
    const uint8_t* wu = w13 + u_row * (INK2_H / 2u);
    const uint8_t* sg = w13_scale + g_row * (INK2_H / 16u);
    const uint8_t* su = w13_scale + u_row * (INK2_H / 16u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    /* 144 blocks of 16 along K=2304 */
    for (uint32_t blk = lane; blk < (INK2_H / 16u); blk += 32u) {
        const __nv_bfloat16* xb = xp + blk * 16u;
        const uint4 xv0 = *(const uint4*)(xb + 0u);
        const uint4 xv1 = *(const uint4*)(xb + 8u);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                      bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                      bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                      bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                      bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));

        const uint2 qg = ld_stream_256b_u2(wg + blk * 8u);
        const uint2 qu = ld_stream_256b_u2(wu + blk * 8u);
        const float sc_g = e4m3_to_f32(sg[blk]);
        const float sc_u = e4m3_to_f32(su[blk]);

        acc_g = fmaf(fp4_block16_dot_reg(qg.x, qg.y, x0, x1, x2, x3), sc_g, acc_g);
        acc_u = fmaf(fp4_block16_dot_reg(qu.x, qu.y, x0, x1, x2, x3), sc_u, acc_u);
    }

    acc_g = warp_sum(acc_g) * factor;
    acc_u = warp_sum(acc_u) * factor;
    if (lane == 0u) {
        act_buf[(size_t)mk * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(acc_g, acc_u));
    }
}

__global__ void k_moe_nvfp4_w2(const __nv_bfloat16* __restrict__ act_buf,
                               const int32_t* __restrict__ top_idx,
                               const float* __restrict__ top_w,
                               const uint8_t* __restrict__ w2,
                               const uint8_t* __restrict__ w2_scale,
                               const float* __restrict__ w2_factor,
                               __nv_bfloat16* __restrict__ out,
                               uint32_t M) {
    /* 4 warps/block -> 1 warp per output dim r in 0..2303, reduces all 8 experts in FP32 */
    const uint32_t m = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (m >= M || r >= INK2_H) return;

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
        /* 72 blocks of 16 along K=1152 */
        for (uint32_t blk = lane; blk < (INK2_I / 16u); blk += 32u) {
            const __nv_bfloat16* ab = ap + blk * 16u;
            const uint4 av0 = *(const uint4*)(ab + 0u);
            const uint4 av1 = *(const uint4*)(ab + 8u);
            const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x),
                                          bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
            const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z),
                                          bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
            const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x),
                                          bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
            const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z),
                                          bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
            const uint2 qw = ld_stream_256b_u2(wp + blk * 8u);
            const float sc = e4m3_to_f32(sp[blk]);
            acc = fmaf(fp4_block16_dot_reg(qw.x, qw.y, a0, a1, a2, a3), sc, acc);
        }
        acc = warp_sum(acc) * factor;
        total = fmaf(acc, rw, total);
    }

    if (lane == 0u) {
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
    dim3 g1((INK2_I + 3u) / 4u, M * INK2_TOP_K);
    k_moe_nvfp4_w13<<<g1, 128, 0, stream>>>(d_x, d_top_idx, d_w13, d_w13_scale, d_w13_factor, d_act_buf, M);
    dim3 g2((INK2_H + 3u) / 4u, M);
    k_moe_nvfp4_w2<<<g2, 128, 0, stream>>>(d_act_buf, d_top_idx, d_top_w, d_w2, d_w2_scale, d_w2_factor, d_out, M);
}

/* ============================================================================
 * 3. Native MXFP8 Experts (L20..23):
 *    w13[128, 2304, 2304] E4M3 (interleaved [gate_i, up_i]), w13_scale[128, 2304, 72] UE8M0
 *    w2 [128, 2304, 1152] E4M3,                               w2_scale [128, 2304, 36] UE8M0
 * ============================================================================ */
__device__ __forceinline__ float fp8_block32_dot(const uint8_t* __restrict__ w32,
                                                 const __nv_bfloat16* __restrict__ x32) {
    const uint4 wv0 = ld_cs_u4(w32 + 0u);
    const uint4 wv1 = ld_cs_u4(w32 + 16u);
    const uint4 xv0 = *(const uint4*)(x32 + 0u);
    const uint4 xv1 = *(const uint4*)(x32 + 8u);
    const uint4 xv2 = *(const uint4*)(x32 + 16u);
    const uint4 xv3 = *(const uint4*)(x32 + 24u);

    float p = 0.0f;
    p += fp8_quad_dot(wv0.x, make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)));
    p += fp8_quad_dot(wv0.y, make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)));
    p += fp8_quad_dot(wv0.z, make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)));
    p += fp8_quad_dot(wv0.w, make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
    p += fp8_quad_dot(wv1.x, make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y)));
    p += fp8_quad_dot(wv1.y, make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w)));
    p += fp8_quad_dot(wv1.z, make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y)));
    p += fp8_quad_dot(wv1.w, make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w)));
    return p;
}

__global__ void k_moe_mxfp8_w13(const __nv_bfloat16* __restrict__ x,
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
    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = w13 + g_row * INK2_H;
    const uint8_t* wu = w13 + u_row * INK2_H;
    const uint8_t* sg = w13_scale + g_row * (INK2_H / 32u);
    const uint8_t* su = w13_scale + u_row * (INK2_H / 32u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    /* 72 blocks of 32 along K=2304 */
    for (uint32_t blk = lane; blk < (INK2_H / 32u); blk += 32u) {
        const __nv_bfloat16* xb = xp + blk * 32u;
        acc_g = fmaf(fp8_block32_dot(wg + blk * 32u, xb), ue8m0_to_f32(sg[blk]), acc_g);
        acc_u = fmaf(fp8_block32_dot(wu + blk * 32u, xb), ue8m0_to_f32(su[blk]), acc_u);
    }

    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0u) {
        act_buf[(size_t)mk * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(acc_g, acc_u));
    }
}

__global__ void k_moe_mxfp8_w2(const __nv_bfloat16* __restrict__ act_buf,
                               const int32_t* __restrict__ top_idx,
                               const float* __restrict__ top_w,
                               const uint8_t* __restrict__ w2,
                               const uint8_t* __restrict__ w2_scale,
                               __nv_bfloat16* __restrict__ out,
                               uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (m >= M || r >= INK2_H) return;

    float total = 0.0f;
    for (uint32_t slot_k = 0u; slot_k < INK2_TOP_K; ++slot_k) {
        const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
        const float rw = top_w[(size_t)m * INK2_TOP_K + slot_k];
        const __nv_bfloat16* ap = act_buf + ((size_t)m * INK2_TOP_K + slot_k) * INK2_I;
        const size_t w_row = (size_t)e * INK2_H + r;
        const uint8_t* wp = w2 + w_row * INK2_I;
        const uint8_t* sp = w2_scale + w_row * (INK2_I / 32u);

        float acc = 0.0f;
        /* 36 blocks of 32 along K=1152 */
        for (uint32_t blk = lane; blk < (INK2_I / 32u); blk += 32u) {
            acc = fmaf(fp8_block32_dot(wp + blk * 32u, ap + blk * 32u), ue8m0_to_f32(sp[blk]), acc);
        }
        acc = warp_sum(acc);
        total = fmaf(acc, rw, total);
    }

    if (lane == 0u) {
        out[(size_t)m * INK2_H + r] = f32_to_bf16(total);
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
    dim3 g2((INK2_H + 3u) / 4u, M);
    k_moe_mxfp8_w2<<<g2, 128, 0, stream>>>(d_act_buf, d_top_idx, d_top_w, d_w2, d_w2_scale, d_out, M);
}

} /* namespace ink2 */
} /* namespace sparkles */
