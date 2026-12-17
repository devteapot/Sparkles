/*
 * SM121 CUDA Kernels for Mistral 5 Shortcut Latent MoE:
 *   - FP32 Router (512 experts, top-10, normalized sigmoid * routed_scale=3.16)
 *     supporting both SCORE-space and LOGIT-space load-balancing bias!
 *   - Ungated Clamped Squared-ReLU routed experts in latent space (768 Nano / 1536 Flash)
 *     supporting BF16, MXFP8, MXFP4, and NVFP4 expert weights with L2::evict_first streaming!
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
namespace {

/* ============================================================================
 * 1. FP32 Router Kernel (512 experts -> top-10 sorted ascending by expert id)
 *    One CTA (256 threads) per token.
 * ============================================================================ */

__global__ void k_m5_moe_router(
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

    for (uint32_t e = warp_id; e < E; e += nwarps) {
        float acc = 0.0f;
        if (gate_w_fp32) {
            const float* w_row = gate_w_fp32 + (uint64_t)e * H;
            for (uint32_t c = lane; c < H; c += 32u) {
                acc += __bfloat162float(x_row[c]) * w_row[c];
            }
        } else {
            const __nv_bfloat16* w_row = gate_w_bf16 + (uint64_t)e * H;
            for (uint32_t c = lane; c < H; c += 32u) {
                acc += __bfloat162float(x_row[c]) * __bfloat162float(w_row[c]);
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
 * 2. Routed Expert Stage 1: Up-Proj + Clamped ReLU² + Routing Weight
 *    Grid:  (ceil(inter_dim / 4), T * top_k)
 *    Block: 128 threads (4 warps = 4 intermediate rows per CTA)
 * ============================================================================ */

__device__ __forceinline__ float dot_expert_row_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    uint32_t K, uint32_t lane, uint64_t l2_pol)
{
    float acc = 0.0f;
    const uint32_t vcols = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const uint4* wv = reinterpret_cast<const uint4*>(w);
    for (uint32_t vi = lane; vi < vcols; vi += 32u) {
        const uint4 x4 = xv[vi];
        const uint4 w4 = ld_evict_first_u4(wv + vi, l2_pol);
        const uint32_t xw[4] = {x4.x, x4.y, x4.z, x4.w};
        const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc += bf16x2_lo_f32(xw[k]) * bf16x2_lo_f32(ww[k]);
            acc += bf16x2_hi_f32(xw[k]) * bf16x2_hi_f32(ww[k]);
        }
    }
    for (uint32_t c = (vcols << 3) + lane; c < K; c += 32u) {
        acc += __bfloat162float(x[c]) * __bfloat162float(w[c]);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_expert_row_mxfp8(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    uint32_t K, uint32_t lane)
{
    float acc = 0.0f;
    const uint32_t n_blk = K >> 5;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const float sc = ue8m0_to_f32(s[b]);
        const uint32_t c = (b << 5) + lane;
        acc += __bfloat162float(x[c]) * (m5_e4m3_to_f32(w[c]) * sc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_expert_row_nvfp4(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    float scale2,
    uint32_t K, uint32_t lane)
{
    float acc = 0.0f;
    const uint32_t half_k = K >> 1;
    for (uint32_t hi = lane; hi < half_k; hi += 32u) {
        const uint32_t blk = hi >> 3; /* block-16 */
        const float sc = m5_e4m3_to_f32(s[blk]) * scale2;
        const float2 w2 = m5_fp4x2_to_f32x2(w[hi]);
        const uint32_t c = hi << 1;
        acc += __bfloat162float(x[c])      * (w2.x * sc);
        acc += __bfloat162float(x[c + 1u]) * (w2.y * sc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_expert_row_mxfp4(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    uint32_t K, uint32_t lane)
{
    float acc = 0.0f;
    const uint32_t half_k = K >> 1;
    for (uint32_t hi = lane; hi < half_k; hi += 32u) {
        const uint32_t blk = hi >> 4; /* block-32 */
        const float sc = ue8m0_to_f32(s[blk]);
        const float2 w2 = m5_fp4x2_to_f32x2(w[hi]);
        const uint32_t c = hi << 1;
        acc += __bfloat162float(x[c])      * (w2.x * sc);
        acc += __bfloat162float(x[c + 1u]) * (w2.y * sc);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float dot_expert_row_fp8_scalar(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    float sc, uint32_t K, uint32_t lane)
{
    float acc = 0.0f;
    for (uint32_t c = lane; c < K; c += 32u) {
        acc += __bfloat162float(x[c]) * m5_e4m3_to_f32(w[c]);
    }
    return warp_sum(acc * sc);
}

__device__ __forceinline__ float dot_expert_row_fp8_block128(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ s_row,
    uint32_t K, uint32_t lane)
{
    float acc = 0.0f;
    for (uint32_t c = lane; c < K; c += 32u) {
        acc += __bfloat162float(x[c]) * (m5_e4m3_to_f32(w[c]) * s_row[c >> 7]);
    }
    return warp_sum(acc);
}

template <M5WeightFormat FMT>
__global__ void k_m5_expert_up(
    const __nv_bfloat16* __restrict__ x_latent,
    const void* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const float* __restrict__ up_scale_f32,
    const float* __restrict__ up_scale2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t assign  = blockIdx.y;
    if (row >= inter_dim || assign >= T * top_k) return;

    const uint32_t t = assign / top_k;
    const int32_t  e = topk_ids[assign];
    const float    w = topk_weights[assign];
    const uint64_t l2_pol = l2_evict_first_policy();

    const __nv_bfloat16* x_row = x_latent + (uint64_t)t * latent_dim;
    const uint64_t row_global = (uint64_t)e * inter_dim + row;

    float val = 0.0f;
    if constexpr (FMT == M5_WEIGHT_BF16) {
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(up_data)
                                + row_global * latent_dim;
        val = dot_expert_row_bf16(x_row, wp, latent_dim, lane, l2_pol);
    } else if constexpr (FMT == M5_WEIGHT_MXFP8) {
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(up_data) + row_global * latent_dim;
        const uint8_t* sp = up_scale + row_global * (latent_dim >> 5);
        val = dot_expert_row_mxfp8(x_row, wp, sp, latent_dim, lane);
    } else if constexpr (FMT == M5_WEIGHT_NVFP4) {
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(up_data) + row_global * (latent_dim >> 1);
        const uint8_t* sp = up_scale + row_global * (latent_dim >> 4);
        const float s2 = up_scale2 ? up_scale2[e] : 1.0f;
        val = dot_expert_row_nvfp4(x_row, wp, sp, s2, latent_dim, lane);
    } else if constexpr (FMT == M5_WEIGHT_MXFP4) {
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(up_data) + row_global * (latent_dim >> 1);
        const uint8_t* sp = up_scale + row_global * (latent_dim >> 5);
        val = dot_expert_row_mxfp4(x_row, wp, sp, latent_dim, lane);
    } else if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(up_data) + row_global * latent_dim;
        const float sc = up_scale2 ? up_scale2[e] : 1.0f;
        val = dot_expert_row_fp8_scalar(x_row, wp, sc, latent_dim, lane);
    } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(up_data) + row_global * latent_dim;
        const float sc = up_scale_f32[row_global];
        val = dot_expert_row_fp8_scalar(x_row, wp, sc, latent_dim, lane);
    } else if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(up_data) + row_global * latent_dim;
        const uint32_t s_rows = (inter_dim + 127u) >> 7;
        const uint32_t s_cols = (latent_dim + 127u) >> 7;
        const float* s_row = up_scale_f32 + ((uint64_t)e * s_rows + (row >> 7)) * s_cols;
        val = dot_expert_row_fp8_block128(x_row, wp, s_row, latent_dim, lane);
    }

    if (lane == 0u) {
        /* Exact match to NemotronShortcut moe/kernels.py:
         * BF16 round -> clamped ReLU² -> BF16 round -> multiply by routing weight -> BF16 store */
        const float v_bf16 = __bfloat162float(__float2bfloat16_rn(val));
        const float act    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf16, clamp_val)));
        mid_out[(uint64_t)assign * inter_dim + row] = __float2bfloat16_rn(act * w);
    }
}

/* ============================================================================
 * 3. Routed Expert Stage 2: Down-Proj + Deterministic FP32 Top-K Reduction
 *    Grid:  (ceil(latent_dim / 4), T)
 *    Block: 128 threads (4 warps = 4 latent output dims per CTA)
 *    Iterates r = 0 .. top_k - 1 in sorted expert-id order -> ZERO atomicAdd!
 * ============================================================================ */

template <M5WeightFormat FMT>
__global__ void k_m5_expert_down_sum(
    const __nv_bfloat16* __restrict__ mid_in,
    const void* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    const float* __restrict__ down_scale_f32,
    const float* __restrict__ down_scale2,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ out_latent,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t t       = blockIdx.y;
    if (row >= latent_dim || t >= T) return;

    const uint64_t l2_pol = l2_evict_first_policy();
    float total = 0.0f;

    for (uint32_t r = 0u; r < top_k; ++r) {
        const uint32_t assign = t * top_k + r;
        const int32_t  e      = topk_ids[assign];
        const __nv_bfloat16* x_row = mid_in + (uint64_t)assign * inter_dim;
        const uint64_t row_global = (uint64_t)e * latent_dim + row;

        float part = 0.0f;
        if constexpr (FMT == M5_WEIGHT_BF16) {
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(down_data)
                                    + row_global * inter_dim;
            part = dot_expert_row_bf16(x_row, wp, inter_dim, lane, l2_pol);
        } else if constexpr (FMT == M5_WEIGHT_MXFP8) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(down_data) + row_global * inter_dim;
            const uint8_t* sp = down_scale + row_global * (inter_dim >> 5);
            part = dot_expert_row_mxfp8(x_row, wp, sp, inter_dim, lane);
        } else if constexpr (FMT == M5_WEIGHT_NVFP4) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(down_data) + row_global * (inter_dim >> 1);
            const uint8_t* sp = down_scale + row_global * (inter_dim >> 4);
            const float s2 = down_scale2 ? down_scale2[e] : 1.0f;
            part = dot_expert_row_nvfp4(x_row, wp, sp, s2, inter_dim, lane);
        } else if constexpr (FMT == M5_WEIGHT_MXFP4) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(down_data) + row_global * (inter_dim >> 1);
            const uint8_t* sp = down_scale + row_global * (inter_dim >> 5);
            part = dot_expert_row_mxfp4(x_row, wp, sp, inter_dim, lane);
        } else if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(down_data) + row_global * inter_dim;
            const float sc = down_scale2 ? down_scale2[e] : 1.0f;
            part = dot_expert_row_fp8_scalar(x_row, wp, sc, inter_dim, lane);
        } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(down_data) + row_global * inter_dim;
            const float sc = down_scale_f32[row_global];
            part = dot_expert_row_fp8_scalar(x_row, wp, sc, inter_dim, lane);
        } else if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(down_data) + row_global * inter_dim;
            const uint32_t s_rows = (latent_dim + 127u) >> 7;
            const uint32_t s_cols = (inter_dim + 127u) >> 7;
            const float* s_row = down_scale_f32 + ((uint64_t)e * s_rows + (row >> 7)) * s_cols;
            part = dot_expert_row_fp8_block128(x_row, wp, s_row, inter_dim, lane);
        }
        /* Round each expert's partial to BF16 then accumulate in FP32 (matching moe/kernels.py). */
        total += __bfloat162float(__float2bfloat16_rn(part));
    }

    if (lane == 0u) {
        out_latent[(uint64_t)t * latent_dim + row] = __float2bfloat16_rn(total);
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
    (void)acc_scratch; /* Deterministic sorted-order accumulation needs zero atomic scratch */
    if (T == 0u || top_k == 0u) return;

    dim3 up_grid((experts.inter_dim + 3u) / 4u, T * top_k);
    dim3 dn_grid((experts.latent_dim + 3u) / 4u, T);
    dim3 block(128u);

    auto dispatch = [&](auto fmt_tag) {
        constexpr M5WeightFormat FMT = decltype(fmt_tag)::value;
        k_m5_expert_up<FMT><<<up_grid, block, 0, stream>>>(
            x_latent, experts.up_data, experts.up_scale, experts.up_scale_f32, experts.up_scale2,
            topk_ids, topk_weights, mid_scratch, T, top_k,
            experts.latent_dim, experts.inter_dim, clamp_val);
        k_m5_expert_down_sum<FMT><<<dn_grid, block, 0, stream>>>(
            mid_scratch, experts.down_data, experts.down_scale, experts.down_scale_f32, experts.down_scale2,
            topk_ids, out_latent, T, top_k, experts.latent_dim, experts.inter_dim);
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
