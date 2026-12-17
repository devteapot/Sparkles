/*
 * SM121 CUDA Kernels for Mistral 5 Shortcut Latent MoE:
 *   - Vectorized FP32 Router (512 experts, top-10, normalized sigmoid * routed_scale=3.16)
 *     supporting both SCORE-space and LOGIT-space load-balancing bias.
 *   - 128-bit (uint4) & 256-bit (v8.b32) vectorized routed experts in latent space
 *     (768 Nano / 1536 Flash) supporting MXFP4, NVFP4, MXFP8, BF16, and FP8 weights
 *     with CTA-level __shared__ activation caching and L2::evict_first streaming!
 *   - Routing weight applied after up-projection activation and before down-projection,
 *     with deterministic FP32 accumulation across sorted top-k routes (exact match to vLLM/Megatron).
 */

#include "m5_common.cuh"
#include "m5_kernels.h"

#include <float.h>
#include <stdint.h>
#include <type_traits>

namespace sparkles {
namespace m5 {

/* Defined in kernels_prefill.cu (token-grouped SM121 HMMA.16816 MXFP4 MoE & cuBLASLt router prefill). */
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
    cudaStream_t stream);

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
    cudaStream_t stream);

namespace {

/* ============================================================================
 * 1. Vectorized FP32 Router Kernel (512 experts -> top-10 sorted ascending)
 *    One CTA (256 threads) per token.
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_m5_moe_router(
    const __nv_bfloat16* __restrict__ x_routed,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_w_fp32,
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t H, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const __nv_bfloat16* x_row = x_routed + (uint64_t)t * H;

    /* Shared memory holds up to 512 (or dynamic E) FP32 logits & biased selection scores */
    extern __shared__ float smem[];
    float* s_logits = smem;      /* [E] */
    float* s_select = smem + E;  /* [E] */

    /* Each warp computes 1 expert dot product per iteration (8 warps in block=256). */
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t nwarps  = blockDim.x >> 5;

    const bool x_aligned16 = ((H & 7u) == 0u) && (((uintptr_t)x_row & 15u) == 0u);
    const uint32_t vcols   = H >> 3;

    for (uint32_t e = warp_id; e < E; e += nwarps) {
        float acc = 0.0f;
        if (gate_w_fp32) {
            const float* w_row = gate_w_fp32 + (uint64_t)e * H;
            if (x_aligned16 && (((uintptr_t)w_row & 15u) == 0u)) {
                const uint4*  xv = reinterpret_cast<const uint4*>(x_row);
                const float4* wv = reinterpret_cast<const float4*>(w_row);
                for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                    const uint4  x4 = xv[vi];
                    const float4 w0 = wv[vi * 2u];
                    const float4 w1 = wv[vi * 2u + 1u];
                    acc = fmaf(bf16x2_lo_f32(x4.x), w0.x, acc);
                    acc = fmaf(bf16x2_hi_f32(x4.x), w0.y, acc);
                    acc = fmaf(bf16x2_lo_f32(x4.y), w0.z, acc);
                    acc = fmaf(bf16x2_hi_f32(x4.y), w0.w, acc);
                    acc = fmaf(bf16x2_lo_f32(x4.z), w1.x, acc);
                    acc = fmaf(bf16x2_hi_f32(x4.z), w1.y, acc);
                    acc = fmaf(bf16x2_lo_f32(x4.w), w1.z, acc);
                    acc = fmaf(bf16x2_hi_f32(x4.w), w1.w, acc);
                }
            } else {
                for (uint32_t c = lane; c < H; c += 32u) {
                    acc = fmaf(__bfloat162float(x_row[c]), w_row[c], acc);
                }
            }
        } else {
            const __nv_bfloat16* w_row = gate_w_bf16 + (uint64_t)e * H;
            if (x_aligned16 && (((uintptr_t)w_row & 15u) == 0u)) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_row);
                const uint4* wv = reinterpret_cast<const uint4*>(w_row);
                for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                    acc = m5_bf16x8_fma_f32(acc, xv[vi], ld_cs_u4(wv + vi));
                }
            } else {
                for (uint32_t c = lane; c < H; c += 32u) {
                    acc = fmaf(__bfloat162float(x_row[c]), __bfloat162float(w_row[c]), acc);
                }
            }
        }
        acc = warp_sum(acc);
        if (lane == 0u) {
            const float sig  = fast_sigmoid_f32(acc);
            const float bias = e_score_bias ? e_score_bias[e] : 0.0f;
            /* Store raw FP32 logit for numerically exact softmax(logsigmoid(selected_logits)) */
            s_logits[e] = acc;
            if (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) {
                s_select[e] = acc + bias;
            } else {
                s_select[e] = sig + bias;
            }
        }
    }
    __syncthreads();

    /* Thread 0 selects exact top_k (top_k=10, E=512 -> ~5K ops in L1 SMEM, < 2 us). */
    if (threadIdx.x == 0u) {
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
            /* logsigmoid(x) = -softplus(-x) */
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

        /* Sort ascending by expert id (insertion sort on top_k <= 16) for deterministic FP32 sum. */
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
 * 2. Cooperative SMEM Activation Loader & Vectorized 2-Row / 4-Row Dot Helpers
 * ============================================================================ */

static constexpr uint32_t M5_MOE_SMEM_MAX_ELEMS = 16384u; /* 32 KiB BF16 cap */

__device__ __forceinline__ void load_bf16_vec_to_smem(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_smem,
    uint32_t K)
{
    if (((K & 7u) == 0u) && (((uintptr_t)src & 15u) == 0u)) {
        const uint32_t vcols = K >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       dv = reinterpret_cast<uint4*>(dst_smem);
        for (uint32_t i = threadIdx.x; i < vcols; i += blockDim.x) {
            dv[i] = sv[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < K; i += blockDim.x) {
            dst_smem[i] = src[i];
        }
    }
}

__device__ __forceinline__ void load_mxfp8_blk32_moe(
    const uint8_t* __restrict__ ptr, uint64_t l2_pol, bool aligned32, uint4& lo, uint4& hi)
{
    if (aligned32) {
        ld_evict_first_256b_u8(ptr, l2_pol, lo, hi);
    } else {
        lo = ld_evict_first_u4(ptr, l2_pol);
        hi = ld_evict_first_u4(ptr + 16u, l2_pol);
    }
}

/* Compute dot products for 2 consecutive expert rows (row0, row0 + 1) against x_vec[K]
 * (in SMEM when use_smem is true, or global memory otherwise).
 * Safe for arbitrary K and valid0/valid1 predicates; zero syncthreads inside. */
template <M5WeightFormat FMT>
__device__ __forceinline__ void dot_expert_2rows(
    const __nv_bfloat16* __restrict__ x_vec,
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_scale_f32,
    const float* __restrict__ w_scale2,
    int32_t e, uint32_t out_dim, uint32_t row0,
    bool valid0, bool valid1,
    uint32_t K, uint32_t lane, uint64_t l2_pol, bool x_aligned16,
    float& out0, float& out1)
{
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (!valid0 && !valid1) {
        out0 = 0.0f;
        out1 = 0.0f;
        return;
    }

    const uint64_t rg0 = (uint64_t)e * out_dim + row0;

    if constexpr (FMT == M5_WEIGHT_BF16) {
        const __nv_bfloat16* wp0 = reinterpret_cast<const __nv_bfloat16*>(w_data) + rg0 * K;
        const __nv_bfloat16* wp1 = wp0 + K;
        if (x_aligned16 && ((K & 7u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const uint32_t vcols = K >> 3;
            const uint4* xv  = reinterpret_cast<const uint4*>(x_vec);
            const uint4* wv0 = reinterpret_cast<const uint4*>(wp0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(wp1);
            for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                const uint4 x4 = xv[vi];
                if (valid0) acc0 = m5_bf16x8_fma_f32(acc0, x4, ld_evict_first_u4(wv0 + vi, l2_pol));
                if (valid1) acc1 = m5_bf16x8_fma_f32(acc1, x4, ld_evict_first_u4(wv1 + vi, l2_pol));
            }
        } else {
            for (uint32_t c = lane; c < K; c += 32u) {
                const float xv = __bfloat162float(x_vec[c]);
                if (valid0) acc0 = fmaf(xv, __bfloat162float(wp0[c]), acc0);
                if (valid1) acc1 = fmaf(xv, __bfloat162float(wp1[c]), acc1);
            }
        }
    } else if constexpr (FMT == M5_WEIGHT_MXFP4) {
        const uint32_t half_k  = K >> 1;
        const uint32_t n_blk32 = K >> 5;
        const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_data) + rg0 * half_k;
        const uint8_t* wp1 = wp0 + half_k;
        const uint8_t* sp0 = w_scale + rg0 * n_blk32;
        const uint8_t* sp1 = sp0 + n_blk32;

        if (x_aligned16 && ((K & 31u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const uint4* xv  = reinterpret_cast<const uint4*>(x_vec);
            const uint4* wv0 = reinterpret_cast<const uint4*>(wp0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(wp1);
            for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
                uint4 w0{}, w1{};
                float sc0 = 0.0f, sc1 = 0.0f;
                if (valid0) {
                    w0  = ld_evict_first_u4(wv0 + blk, l2_pol);
                    sc0 = ue8m0_to_f32(sp0[blk]);
                }
                if (valid1) {
                    w1  = ld_evict_first_u4(wv1 + blk, l2_pol);
                    sc1 = ue8m0_to_f32(sp1[blk]);
                }
                const uint4* xb = xv + (blk << 2);
                float d0 = 0.0f, d1 = 0.0f;
                {
                    const uint4 x0 = xb[0];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(0.0f, w0.x, x0);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(0.0f, w1.x, x0);
                }
                {
                    const uint4 x1 = xb[1];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(d0, w0.y, x1);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.y, x1);
                }
                {
                    const uint4 x2 = xb[2];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(d0, w0.z, x2);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.z, x2);
                }
                {
                    const uint4 x3 = xb[3];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(d0, w0.w, x3);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.w, x3);
                }
                if (valid0) acc0 = fmaf(d0, sc0, acc0);
                if (valid1) acc1 = fmaf(d1, sc1, acc1);
            }
        } else {
            for (uint32_t hi = lane; hi < half_k; hi += 32u) {
                const uint32_t blk = hi >> 4;
                const uint32_t c   = hi << 1;
                const float x0 = __bfloat162float(x_vec[c]);
                const float x1 = __bfloat162float(x_vec[c + 1u]);
                if (valid0) {
                    const float sc0 = ue8m0_to_f32(sp0[blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp0[hi]);
                    acc0 = fmaf(x0 * w2.x + x1 * w2.y, sc0, acc0);
                }
                if (valid1) {
                    const float sc1 = ue8m0_to_f32(sp1[blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp1[hi]);
                    acc1 = fmaf(x0 * w2.x + x1 * w2.y, sc1, acc1);
                }
            }
        }
    } else if constexpr (FMT == M5_WEIGHT_NVFP4) {
        const uint32_t half_k  = K >> 1;
        const uint32_t n_blk16 = K >> 4;
        const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_data) + rg0 * half_k;
        const uint8_t* wp1 = wp0 + half_k;
        const uint8_t* sp0 = w_scale + rg0 * n_blk16;
        const uint8_t* sp1 = sp0 + n_blk16;
        const float    s2  = w_scale2 ? w_scale2[e] : 1.0f;

        if (x_aligned16 && ((K & 31u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const uint32_t n_blk32 = K >> 5;
            const uint4* xv  = reinterpret_cast<const uint4*>(x_vec);
            const uint4* wv0 = reinterpret_cast<const uint4*>(wp0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(wp1);
            for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
                uint4 w0{}, w1{};
                float sc0_lo = 0.0f, sc0_hi = 0.0f, sc1_lo = 0.0f, sc1_hi = 0.0f;
                if (valid0) {
                    w0     = ld_evict_first_u4(wv0 + blk, l2_pol);
                    sc0_lo = m5_e4m3_to_f32(sp0[blk * 2u]);
                    sc0_hi = m5_e4m3_to_f32(sp0[blk * 2u + 1u]);
                }
                if (valid1) {
                    w1     = ld_evict_first_u4(wv1 + blk, l2_pol);
                    sc1_lo = m5_e4m3_to_f32(sp1[blk * 2u]);
                    sc1_hi = m5_e4m3_to_f32(sp1[blk * 2u + 1u]);
                }
                const uint4* xb = xv + (blk << 2);
                float d0_lo = 0.0f, d1_lo = 0.0f;
                {
                    const uint4 x0 = xb[0];
                    if (valid0) d0_lo = m5_e2m1x8_bf16x8_fma(0.0f, w0.x, x0);
                    if (valid1) d1_lo = m5_e2m1x8_bf16x8_fma(0.0f, w1.x, x0);
                }
                {
                    const uint4 x1 = xb[1];
                    if (valid0) d0_lo = m5_e2m1x8_bf16x8_fma(d0_lo, w0.y, x1);
                    if (valid1) d1_lo = m5_e2m1x8_bf16x8_fma(d1_lo, w1.y, x1);
                }
                if (valid0) acc0 = fmaf(d0_lo, sc0_lo, acc0);
                if (valid1) acc1 = fmaf(d1_lo, sc1_lo, acc1);

                float d0_hi = 0.0f, d1_hi = 0.0f;
                {
                    const uint4 x2 = xb[2];
                    if (valid0) d0_hi = m5_e2m1x8_bf16x8_fma(0.0f, w0.z, x2);
                    if (valid1) d1_hi = m5_e2m1x8_bf16x8_fma(0.0f, w1.z, x2);
                }
                {
                    const uint4 x3 = xb[3];
                    if (valid0) d0_hi = m5_e2m1x8_bf16x8_fma(d0_hi, w0.w, x3);
                    if (valid1) d1_hi = m5_e2m1x8_bf16x8_fma(d1_hi, w1.w, x3);
                }
                if (valid0) acc0 = fmaf(d0_hi, sc0_hi, acc0);
                if (valid1) acc1 = fmaf(d1_hi, sc1_hi, acc1);
            }
        } else {
            for (uint32_t hi = lane; hi < half_k; hi += 32u) {
                const uint32_t blk = hi >> 3;
                const uint32_t c   = hi << 1;
                const float x0 = __bfloat162float(x_vec[c]);
                const float x1 = __bfloat162float(x_vec[c + 1u]);
                if (valid0) {
                    const float sc0 = m5_e4m3_to_f32(sp0[blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp0[hi]);
                    acc0 = fmaf(x0 * w2.x + x1 * w2.y, sc0, acc0);
                }
                if (valid1) {
                    const float sc1 = m5_e4m3_to_f32(sp1[blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp1[hi]);
                    acc1 = fmaf(x0 * w2.x + x1 * w2.y, sc1, acc1);
                }
            }
        }
        acc0 *= s2;
        acc1 *= s2;
    } else if constexpr (FMT == M5_WEIGHT_MXFP8) {
        const uint32_t n_blk32 = K >> 5;
        const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_data) + rg0 * K;
        const uint8_t* wp1 = wp0 + K;
        const uint8_t* sp0 = w_scale + rg0 * n_blk32;
        const uint8_t* sp1 = sp0 + n_blk32;

        if (x_aligned16 && ((K & 31u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const bool aligned32_w = (((uintptr_t)w_data & 31u) == 0u);
            const uint4* xv = reinterpret_cast<const uint4*>(x_vec);
            for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
                uint4 w0a{}, w0b{}, w1a{}, w1b{};
                float sc0 = 0.0f, sc1 = 0.0f;
                if (valid0) {
                    load_mxfp8_blk32_moe(wp0 + (blk << 5), l2_pol, aligned32_w, w0a, w0b);
                    sc0 = ue8m0_to_f32(sp0[blk]);
                }
                if (valid1) {
                    load_mxfp8_blk32_moe(wp1 + (blk << 5), l2_pol, aligned32_w, w1a, w1b);
                    sc1 = ue8m0_to_f32(sp1[blk]);
                }
                const uint4* xb = xv + (blk << 2);
                float d0 = 0.0f, d1 = 0.0f;
                {
                    const uint4 x0 = xb[0];
                    const uint4 x1 = xb[1];
                    if (valid0) d0 = m5_e4m3x16_bf16x16_fma(0.0f, w0a, x0, x1);
                    if (valid1) d1 = m5_e4m3x16_bf16x16_fma(0.0f, w1a, x0, x1);
                }
                {
                    const uint4 x2 = xb[2];
                    const uint4 x3 = xb[3];
                    if (valid0) d0 = m5_e4m3x16_bf16x16_fma(d0, w0b, x2, x3);
                    if (valid1) d1 = m5_e4m3x16_bf16x16_fma(d1, w1b, x2, x3);
                }
                if (valid0) acc0 = fmaf(d0, sc0, acc0);
                if (valid1) acc1 = fmaf(d1, sc1, acc1);
            }
        } else {
            for (uint32_t b = 0u; b < n_blk32; ++b) {
                const uint32_t c = (b << 5) + lane;
                const float xv = __bfloat162float(x_vec[c]);
                if (valid0) acc0 = fmaf(xv, m5_e4m3_to_f32(wp0[c]) * ue8m0_to_f32(sp0[b]), acc0);
                if (valid1) acc1 = fmaf(xv, m5_e4m3_to_f32(wp1[c]) * ue8m0_to_f32(sp1[b]), acc1);
            }
        }
    } else if constexpr (FMT == M5_WEIGHT_FP8_TENSOR || FMT == M5_WEIGHT_FP8_CHANNEL || FMT == M5_WEIGHT_FP8_BLOCK128) {
        const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_data) + rg0 * K;
        const uint8_t* wp1 = wp0 + K;
        const uint32_t s_rows = (out_dim + 127u) >> 7;
        const uint32_t s_cols = (K + 127u) >> 7;
        /* row0 is even -> row0 >> 7 == (row0 + 1) >> 7 */
        const float* s_blk_row = (FMT == M5_WEIGHT_FP8_BLOCK128)
                               ? (w_scale_f32 + ((uint64_t)e * s_rows + (row0 >> 7)) * s_cols)
                               : nullptr;

        if (x_aligned16 && ((K & 15u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const uint32_t vec16 = K >> 4;
            const uint4* xv  = reinterpret_cast<const uint4*>(x_vec);
            const uint4* wv0 = reinterpret_cast<const uint4*>(wp0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(wp1);
            for (uint32_t vi = lane; vi < vec16; vi += 32u) {
                const uint4 x0 = xv[vi * 2u];
                const uint4 x1 = xv[vi * 2u + 1u];
                const float blk_sc = (FMT == M5_WEIGHT_FP8_BLOCK128) ? s_blk_row[vi >> 3] : 1.0f;
                if (valid0) {
                    const uint4 w0 = ld_evict_first_u4(wv0 + vi, l2_pol);
                    if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
                        acc0 = fmaf(m5_e4m3x16_bf16x16_fma(0.0f, w0, x0, x1), blk_sc, acc0);
                    } else {
                        acc0 = m5_e4m3x16_bf16x16_fma(acc0, w0, x0, x1);
                    }
                }
                if (valid1) {
                    const uint4 w1 = ld_evict_first_u4(wv1 + vi, l2_pol);
                    if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
                        acc1 = fmaf(m5_e4m3x16_bf16x16_fma(0.0f, w1, x0, x1), blk_sc, acc1);
                    } else {
                        acc1 = m5_e4m3x16_bf16x16_fma(acc1, w1, x0, x1);
                    }
                }
            }
        } else {
            for (uint32_t c = lane; c < K; c += 32u) {
                const float xv = __bfloat162float(x_vec[c]);
                const float blk_sc = (FMT == M5_WEIGHT_FP8_BLOCK128) ? s_blk_row[c >> 7] : 1.0f;
                if (valid0) {
                    const float wv = m5_e4m3_to_f32(wp0[c]);
                    acc0 = fmaf(xv, (FMT == M5_WEIGHT_FP8_BLOCK128) ? (wv * blk_sc) : wv, acc0);
                }
                if (valid1) {
                    const float wv = m5_e4m3_to_f32(wp1[c]);
                    acc1 = fmaf(xv, (FMT == M5_WEIGHT_FP8_BLOCK128) ? (wv * blk_sc) : wv, acc1);
                }
            }
        }

        if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
            const float sc = w_scale2 ? w_scale2[e] : 1.0f;
            acc0 *= sc;
            acc1 *= sc;
        } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
            if (valid0) acc0 *= w_scale_f32[rg0];
            if (valid1) acc1 *= w_scale_f32[rg0 + 1u];
        }
    }

    out0 = valid0 ? warp_sum(acc0) : 0.0f;
    out1 = valid1 ? warp_sum(acc1) : 0.0f;
}

/* ============================================================================
 * 3. Routed Expert Stage 1: Up-Proj + Clamped ReLU² + Routing Weight
 *    - Dedicated 4-rows/warp (16 rows/CTA) 128-bit MXFP4 kernel with SMEM x_latent
 *      (for H_latent=768: 1.5 KiB SMEM, 24 uint4 blocks = 1 single warp iter!)
 *    - Generic 2-rows/warp (8 rows/CTA) vectorized SMEM kernel for all other formats
 * ============================================================================ */

__global__ void __launch_bounds__(128) k_m5_expert_up_mxfp4(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val, bool use_smem)
{
    const uint32_t assign = blockIdx.y;
    if (assign >= T * top_k) return;

    const uint32_t t = assign / top_k;
    const __nv_bfloat16* x_global = x_latent + (uint64_t)t * latent_dim;

    extern __shared__ uint4 s_act_u4[];
    __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(s_act_u4);
    if (use_smem) {
        load_bf16_vec_to_smem(x_global, s_x, latent_dim);
        __syncthreads();
    }
    const __nv_bfloat16* x_vec = use_smem ? s_x : x_global;

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 4u;
    if (row0 >= inter_dim) return;

    const int32_t  e      = topk_ids[assign];
    const float    rw     = topk_weights[assign];
    const uint64_t l2_pol = l2_evict_first_policy();

    const uint32_t half_k  = latent_dim >> 1;
    const uint32_t n_blk32 = latent_dim >> 5;
    const uint64_t rg0     = (uint64_t)e * inter_dim + row0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool x_aligned16 = use_smem || (((uintptr_t)x_global & 15u) == 0u);
    const bool fast_u4     = x_aligned16 && ((latent_dim & 31u) == 0u) && (((uintptr_t)up_data & 15u) == 0u);

    if (fast_u4) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_vec);
        const uint8_t* wp0 = up_data + rg0 * half_k;
        const uint8_t* sp0 = up_scale + rg0 * n_blk32;

        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
            const uint4* xb = xv + (blk << 2);
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const uint32_t r_a = (uint32_t)(pair * 2);
                const uint32_t r_b = r_a + 1u;
                const bool va = (row0 + r_a < inter_dim);
                const bool vb = (row0 + r_b < inter_dim);
                uint4 wa{}, wb{};
                float sca = 0.0f, scb = 0.0f;
                if (va) {
                    wa  = ld_evict_first_u4(wp0 + (uint64_t)r_a * half_k + (blk << 4), l2_pol);
                    sca = ue8m0_to_f32(sp0[(uint64_t)r_a * n_blk32 + blk]);
                }
                if (vb) {
                    wb  = ld_evict_first_u4(wp0 + (uint64_t)r_b * half_k + (blk << 4), l2_pol);
                    scb = ue8m0_to_f32(sp0[(uint64_t)r_b * n_blk32 + blk]);
                }
                float da = 0.0f, db = 0.0f;
                {
                    const uint4 x0 = xb[0];
                    if (va) da = m5_e2m1x8_bf16x8_fma(0.0f, wa.x, x0);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(0.0f, wb.x, x0);
                }
                {
                    const uint4 x1 = xb[1];
                    if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.y, x1);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.y, x1);
                }
                {
                    const uint4 x2 = xb[2];
                    if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.z, x2);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.z, x2);
                }
                {
                    const uint4 x3 = xb[3];
                    if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.w, x3);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.w, x3);
                }
                if (va) acc[pair * 2]     = fmaf(da, sca, acc[pair * 2]);
                if (vb) acc[pair * 2 + 1] = fmaf(db, scb, acc[pair * 2 + 1]);
            }
        }
    } else {
        const uint8_t* wp0 = up_data + rg0 * half_k;
        const uint8_t* sp0 = up_scale + rg0 * n_blk32;
        for (uint32_t hi = lane; hi < half_k; hi += 32u) {
            const uint32_t blk = hi >> 4;
            const uint32_t c   = hi << 1;
            const float x0 = __bfloat162float(x_vec[c]);
            const float x1 = __bfloat162float(x_vec[c + 1u]);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (row0 + (uint32_t)r < inter_dim) {
                    const float sc = ue8m0_to_f32(sp0[(uint64_t)r * n_blk32 + blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp0[(uint64_t)r * half_k + hi]);
                    acc[r] = fmaf(x0 * w2.x + x1 * w2.y, sc, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t rr = row0 + (uint32_t)r;
        if (rr < inter_dim) {
            const float val = warp_sum(acc[r]);
            if (lane == 0u) {
                /* Exact match to NemotronShortcut moe/kernels.py:
                 * BF16 round -> clamped ReLU² -> BF16 round -> multiply by routing weight -> BF16 store */
                const float v_bf16 = __bfloat162float(__float2bfloat16_rn(val));
                const float act    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf16, clamp_val)));
                mid_out[(uint64_t)assign * inter_dim + rr] = __float2bfloat16_rn(act * rw);
            }
        }
    }
}

template <M5WeightFormat FMT>
__global__ void __launch_bounds__(128) k_m5_expert_up(
    const __nv_bfloat16* __restrict__ x_latent,
    const void* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const float* __restrict__ up_scale_f32,
    const float* __restrict__ up_scale2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val, bool use_smem)
{
    const uint32_t assign = blockIdx.y;
    if (assign >= T * top_k) return;

    const uint32_t t = assign / top_k;
    const __nv_bfloat16* x_global = x_latent + (uint64_t)t * latent_dim;

    extern __shared__ uint4 s_act_u4[];
    __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(s_act_u4);
    if (use_smem) {
        load_bf16_vec_to_smem(x_global, s_x, latent_dim);
        __syncthreads();
    }
    const __nv_bfloat16* x_vec = use_smem ? s_x : x_global;

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    if (row0 >= inter_dim) return;

    const bool     valid0 = true;
    const bool     valid1 = (row0 + 1u < inter_dim);
    const int32_t  e      = topk_ids[assign];
    const float    w      = topk_weights[assign];
    const uint64_t l2_pol = l2_evict_first_policy();
    const bool     x_aligned16 = use_smem || (((uintptr_t)x_global & 15u) == 0u);

    float val0 = 0.0f, val1 = 0.0f;
    dot_expert_2rows<FMT>(
        x_vec, up_data, up_scale, up_scale_f32, up_scale2,
        e, inter_dim, row0, valid0, valid1,
        latent_dim, lane, l2_pol, x_aligned16, val0, val1);

    if (lane == 0u) {
        const float v0_bf16 = __bfloat162float(__float2bfloat16_rn(val0));
        const float act0    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v0_bf16, clamp_val)));
        mid_out[(uint64_t)assign * inter_dim + row0] = __float2bfloat16_rn(act0 * w);
        if (valid1) {
            const float v1_bf16 = __bfloat162float(__float2bfloat16_rn(val1));
            const float act1    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v1_bf16, clamp_val)));
            mid_out[(uint64_t)assign * inter_dim + (row0 + 1u)] = __float2bfloat16_rn(act1 * w);
        }
    }
}

/* ============================================================================
 * 4. Routed Expert Stage 2: Down-Proj + Deterministic FP32 Top-K Reduction
 *    Grid:  (ceil(latent_dim / 8), T)
 *    Block: 128 threads (4 warps x 2 rows/warp = 8 latent output dims per CTA)
 *    Stages mid_in[assign, 0..inter_dim-1] in __shared__ ONCE per route r!
 *    Iterates r = 0 .. top_k - 1 in sorted expert-id order -> ZERO atomicAdd!
 * ============================================================================ */

template <M5WeightFormat FMT>
__global__ void __launch_bounds__(128) k_m5_expert_down_sum(
    const __nv_bfloat16* __restrict__ mid_in,
    const void* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    const float* __restrict__ down_scale_f32,
    const float* __restrict__ down_scale2,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ out_latent,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim,
    bool use_smem)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    const bool     valid0  = (row0 < latent_dim);
    const bool     valid1  = (row0 + 1u < latent_dim);

    extern __shared__ uint4 s_mid_u4[];
    __nv_bfloat16* s_mid = reinterpret_cast<__nv_bfloat16*>(s_mid_u4);

    const uint64_t l2_pol = l2_evict_first_policy();
    float total0 = 0.0f;
    float total1 = 0.0f;

    for (uint32_t r = 0u; r < top_k; ++r) {
        const uint32_t assign = t * top_k + r;
        const int32_t  e      = topk_ids[assign];
        const __nv_bfloat16* x_global = mid_in + (uint64_t)assign * inter_dim;

        if (use_smem) {
            load_bf16_vec_to_smem(x_global, s_mid, inter_dim);
            __syncthreads();
        }
        const __nv_bfloat16* x_vec = use_smem ? s_mid : x_global;
        const bool x_aligned16 = use_smem || (((uintptr_t)x_global & 15u) == 0u);

        float part0 = 0.0f, part1 = 0.0f;
        dot_expert_2rows<FMT>(
            x_vec, down_data, down_scale, down_scale_f32, down_scale2,
            e, latent_dim, row0, valid0, valid1,
            inter_dim, lane, l2_pol, x_aligned16, part0, part1);

        /* Round each expert's partial to BF16 then accumulate in FP32 (matching moe/kernels.py). */
        if (lane == 0u) {
            if (valid0) total0 += __bfloat162float(__float2bfloat16_rn(part0));
            if (valid1) total1 += __bfloat162float(__float2bfloat16_rn(part1));
        }

        if (use_smem) {
            __syncthreads();
        }
    }

    if (lane == 0u) {
        if (valid0) out_latent[(uint64_t)t * latent_dim + row0]      = __float2bfloat16_rn(total0);
        if (valid1) out_latent[(uint64_t)t * latent_dim + row0 + 1u] = __float2bfloat16_rn(total1);
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_m5_moe_router(
    const __nv_bfloat16* x_routed,
    const __nv_bfloat16* gate_w,
    const float* gate_w_fp32,
    const float* e_score_bias,
    int32_t* topk_ids,
    float* topk_weights,
    uint32_t T, uint32_t H, uint32_t E, uint32_t top_k,
    float routed_scale,
    M5RouterBiasSpace bias_space,
    cudaStream_t stream)
{
    if (T == 0u || E == 0u || top_k == 0u) return;
    if (T >= 16u && try_launch_m5_moe_router_prefill_tc(
            x_routed, gate_w, gate_w_fp32, e_score_bias,
            topk_ids, topk_weights, T, H, E, top_k,
            routed_scale, bias_space, stream)) {
        return;
    }
    const size_t smem_bytes = (size_t)E * 2u * sizeof(float);
    k_m5_moe_router<<<T, 256u, smem_bytes, stream>>>(
        x_routed, gate_w, gate_w_fp32, e_score_bias,
        topk_ids, topk_weights, T, H, E, top_k,
        routed_scale, (uint32_t)bias_space);
}

void launch_m5_routed_experts(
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
    if (T == 0u || top_k == 0u) return;

    /* Dispatch T >= 16 MXFP4 MoE prefill to token-grouped SM121 HMMA.16816 Tensor Core GEMM
     * (reads each active expert ONCE across all routed tokens in a tile instead of T*top_k times). */
    if (T >= 16u && experts.format == M5_WEIGHT_MXFP4 &&
        try_launch_m5_routed_experts_mxfp4_prefill_tc(
            x_latent, experts, topk_ids, topk_weights,
            out_latent, mid_scratch, acc_scratch,
            T, top_k, clamp_val, stream)) {
        return;
    }

    (void)acc_scratch; /* Deterministic sorted-order fallback needs zero atomic scratch */

    const bool   up_use_smem = (experts.latent_dim <= M5_MOE_SMEM_MAX_ELEMS);
    const size_t up_smem     = up_use_smem ? (((size_t)experts.latent_dim + 7u) & ~7u) * sizeof(__nv_bfloat16) : 0u;
    const bool   dn_use_smem = (experts.inter_dim <= M5_MOE_SMEM_MAX_ELEMS);
    const size_t dn_smem     = dn_use_smem ? (((size_t)experts.inter_dim + 7u) & ~7u) * sizeof(__nv_bfloat16) : 0u;

    dim3 up_grid_8((experts.inter_dim + 7u) / 8u, T * top_k);
    dim3 up_grid_16((experts.inter_dim + 15u) / 16u, T * top_k);
    dim3 dn_grid((experts.latent_dim + 7u) / 8u, T);
    dim3 block(128u);

    auto dispatch = [&](auto fmt_tag) {
        constexpr M5WeightFormat FMT = decltype(fmt_tag)::value;
        if constexpr (FMT == M5_WEIGHT_MXFP4) {
            k_m5_expert_up_mxfp4<<<up_grid_16, block, up_smem, stream>>>(
                x_latent, reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                topk_ids, topk_weights, mid_scratch, T, top_k,
                experts.latent_dim, experts.inter_dim, clamp_val, up_use_smem);
        } else {
            k_m5_expert_up<FMT><<<up_grid_8, block, up_smem, stream>>>(
                x_latent, experts.up_data, experts.up_scale, experts.up_scale_f32, experts.up_scale2,
                topk_ids, topk_weights, mid_scratch, T, top_k,
                experts.latent_dim, experts.inter_dim, clamp_val, up_use_smem);
        }
        k_m5_expert_down_sum<FMT><<<dn_grid, block, dn_smem, stream>>>(
            mid_scratch, experts.down_data, experts.down_scale, experts.down_scale_f32, experts.down_scale2,
            topk_ids, out_latent, T, top_k, experts.latent_dim, experts.inter_dim, dn_use_smem);
    };

    switch (experts.format) {
        case M5_WEIGHT_BF16:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_BF16>{});
            break;
        case M5_WEIGHT_MXFP8:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_MXFP8>{});
            break;
        case M5_WEIGHT_NVFP4:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_NVFP4>{});
            break;
        case M5_WEIGHT_MXFP4:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_MXFP4>{});
            break;
        case M5_WEIGHT_FP8_TENSOR:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_FP8_TENSOR>{});
            break;
        case M5_WEIGHT_FP8_CHANNEL:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_FP8_CHANNEL>{});
            break;
        case M5_WEIGHT_FP8_BLOCK128:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_FP8_BLOCK128>{});
            break;
    }
}

} /* namespace m5 */
} /* namespace sparkles */
