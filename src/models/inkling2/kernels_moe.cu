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
 *    Vectorized 128-bit L2::evict_first loads (32 FP4 weights = 2 blocks of 16) + 16-bit 2-scale!
 * ============================================================================ */
__global__ void __launch_bounds__(128) k_moe_nvfp4_w13(const __nv_bfloat16* __restrict__ x,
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

    /* 72 pairs of blocks (32 weights/iter) along K=2304 -> 2-3 iters/lane! */
    for (uint32_t blk2 = lane; blk2 < (INK2_H / 32u); blk2 += 32u) {
        const __nv_bfloat16* xb = xp + blk2 * 32u;
        const uint4 xv0 = *(const uint4*)(xb + 0u);
        const uint4 xv1 = *(const uint4*)(xb + 8u);
        const uint4 xv2 = *(const uint4*)(xb + 16u);
        const uint4 xv3 = *(const uint4*)(xb + 24u);

        const float4 xa0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 xa1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 xa2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 xa3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
        const float4 xb0 = make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y));
        const float4 xb1 = make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w));
        const float4 xb2 = make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y));
        const float4 xb3 = make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w));

        const uint4 qg = ld_evict_first_u4(wg + blk2 * 16u, pol);
        const uint4 qu = ld_evict_first_u4(wu + blk2 * 16u, pol);
        const float2 sc_g = fp8x2_to_f32x2(ld_nc_u16(sg + blk2 * 2u));
        const float2 sc_u = fp8x2_to_f32x2(ld_nc_u16(su + blk2 * 2u));

        acc_g = fmaf(fp4_block16_dot_reg(qg.x, qg.y, xa0, xa1, xa2, xa3), sc_g.x, acc_g);
        acc_g = fmaf(fp4_block16_dot_reg(qg.z, qg.w, xb0, xb1, xb2, xb3), sc_g.y, acc_g);
        acc_u = fmaf(fp4_block16_dot_reg(qu.x, qu.y, xa0, xa1, xa2, xa3), sc_u.x, acc_u);
        acc_u = fmaf(fp4_block16_dot_reg(qu.z, qu.w, xb0, xb1, xb2, xb3), sc_u.y, acc_u);
    }

    acc_g = warp_sum(acc_g) * factor;
    acc_u = warp_sum(acc_u) * factor;
    if (lane == 0u) {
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
    /* 4 warps/block, 2 rows/warp -> 8 output dims/CTA, reduces all 8 experts in FP32 */
    const uint32_t m = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (m >= M || r0 >= INK2_H) return;
    const uint64_t pol = l2_evict_first_policy();

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint32_t slot_k = 0u; slot_k < INK2_TOP_K; ++slot_k) {
        const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
        const float rw = top_w[(size_t)m * INK2_TOP_K + slot_k];
        const float factor = w2_factor[e];

        const __nv_bfloat16* ap = act_buf + ((size_t)m * INK2_TOP_K + slot_k) * INK2_I;
        const size_t w_row0 = (size_t)e * INK2_H + r0;
        const uint8_t* wp0 = w2 + w_row0 * (INK2_I / 2u);
        const uint8_t* wp1 = wp0 + (INK2_I / 2u);
        const uint8_t* sp0 = w2_scale + w_row0 * (INK2_I / 16u);
        const uint8_t* sp1 = sp0 + (INK2_I / 16u);

        float acc0 = 0.0f, acc1 = 0.0f;
        /* 36 pairs of blocks (32 weights/iter) along K=1152 -> 1-2 iters/lane! */
        for (uint32_t blk2 = lane; blk2 < (INK2_I / 32u); blk2 += 32u) {
            const __nv_bfloat16* ab = ap + blk2 * 32u;
            const uint4 av0 = *(const uint4*)(ab + 0u);
            const uint4 av1 = *(const uint4*)(ab + 8u);
            const uint4 av2 = *(const uint4*)(ab + 16u);
            const uint4 av3 = *(const uint4*)(ab + 24u);
            const float4 aa0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
            const float4 aa1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
            const float4 aa2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
            const float4 aa3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
            const float4 ab0 = make_float4(bf16x2_lo_f32(av2.x), bf16x2_hi_f32(av2.x), bf16x2_lo_f32(av2.y), bf16x2_hi_f32(av2.y));
            const float4 ab1 = make_float4(bf16x2_lo_f32(av2.z), bf16x2_hi_f32(av2.z), bf16x2_lo_f32(av2.w), bf16x2_hi_f32(av2.w));
            const float4 ab2 = make_float4(bf16x2_lo_f32(av3.x), bf16x2_hi_f32(av3.x), bf16x2_lo_f32(av3.y), bf16x2_hi_f32(av3.y));
            const float4 ab3 = make_float4(bf16x2_lo_f32(av3.z), bf16x2_hi_f32(av3.z), bf16x2_lo_f32(av3.w), bf16x2_hi_f32(av3.w));

            const uint4 qw0 = ld_evict_first_u4(wp0 + blk2 * 16u, pol);
            const uint4 qw1 = ld_evict_first_u4(wp1 + blk2 * 16u, pol);
            const float2 sc0 = fp8x2_to_f32x2(ld_nc_u16(sp0 + blk2 * 2u));
            const float2 sc1 = fp8x2_to_f32x2(ld_nc_u16(sp1 + blk2 * 2u));

            acc0 = fmaf(fp4_block16_dot_reg(qw0.x, qw0.y, aa0, aa1, aa2, aa3), sc0.x, acc0);
            acc0 = fmaf(fp4_block16_dot_reg(qw0.z, qw0.w, ab0, ab1, ab2, ab3), sc0.y, acc0);
            acc1 = fmaf(fp4_block16_dot_reg(qw1.x, qw1.y, aa0, aa1, aa2, aa3), sc1.x, acc1);
            acc1 = fmaf(fp4_block16_dot_reg(qw1.z, qw1.w, ab0, ab1, ab2, ab3), sc1.y, acc1);
        }
        const float scale = factor * rw;
        total0 = fmaf(warp_sum(acc0), scale, total0);
        total1 = fmaf(warp_sum(acc1), scale, total1);
    }

    if (lane == 0u) {
        out[(size_t)m * INK2_H + r0]      = f32_to_bf16(total0);
        out[(size_t)m * INK2_H + r0 + 1u] = f32_to_bf16(total1);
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
    dim3 g2((INK2_H + 7u) / 8u, M);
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
