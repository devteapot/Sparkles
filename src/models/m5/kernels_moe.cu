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

#include <algorithm>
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
 * 0. Static Fixed-Size Device Scratch (100% CUDA Graph Safe, 0 cudaMalloc/Leaks)
 * ============================================================================ */

static constexpr uint32_t M5_SPLIT_ROUTER_MAX_T = 64u;
static constexpr uint32_t M5_SPLIT_ROUTER_MAX_E = 1024u;
static constexpr uint32_t M5_SPLIT_ROUTER_MAX_K = 32u;
static constexpr size_t   M5_ROUTER_SMEM_CAP    = 48u * 1024u; /* 48 KiB default dynamic SMEM */

static constexpr uint32_t M5_DEDUP_MAX_T        = 32u;
static constexpr uint32_t M5_DEDUP_MAX_TOPK     = 16u;
static constexpr uint32_t M5_DEDUP_MAX_U        = 320u;
static constexpr uint32_t M5_DEDUP_MAX_E        = 1024u;
static constexpr size_t   M5_DEDUP_SMEM_CAP     = 48u * 1024u; /* 48 KiB default dynamic SMEM */

/* 256 KiB persistent static logits scratch for 48-SM Split-E Router */
__device__ float    g_m5_router_scores[M5_SPLIT_ROUTER_MAX_T * M5_SPLIT_ROUTER_MAX_E];

/* ~84 KiB persistent static active-expert dedup tables for T=2..32 MXFP4 MoE */
__device__ uint32_t g_m5_dedup_num[1];
__device__ int32_t  g_m5_dedup_e[M5_DEDUP_MAX_U];
__device__ uint32_t g_m5_dedup_cnt[M5_DEDUP_MAX_U];
__device__ uint32_t g_m5_dedup_off[M5_DEDUP_MAX_U];
__device__ uint32_t g_m5_dedup_tok[M5_DEDUP_MAX_U * M5_DEDUP_MAX_T];
__device__ float    g_m5_dedup_w[M5_DEDUP_MAX_U * M5_DEDUP_MAX_T];

__device__ __forceinline__ uint64_t m5_moe_l2_policy(bool evict_first) {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    if (evict_first) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    }
#else
    (void)evict_first;
#endif
    return (uint64_t)pol;
}

/* ============================================================================
 * 1. Vectorized FP32 Router Kernels (512 experts -> top-10 sorted ascending)
 *    - 1a: 48-SM Saturating Multi-Block Split-E Router (E >= 64, T <= 64):
 *          Kernel 1: k_m5_moe_router_gemv_split (Grid = (ceil(E/4), ceil(T/TT)), Block = 128)
 *                    Caches x[TT, H] in SMEM once per CTA, streams gate_w via 256b/128b L2-hinted loads.
 *          Kernel 2: k_m5_moe_router_topk_finalize (Grid = (T), Block = 256)
 *                    Parallel Top-K with exact lower-ID tie-break + logsigmoid softmax + ascending ID sort.
 *    - 1b: Single-CTA fallback k_m5_moe_router for small E < 64 or large T/E.
 * ============================================================================ */

template <uint32_t MAX_TT>
__global__ void __launch_bounds__(128) k_m5_moe_router_gemv_split(
    const __nv_bfloat16* __restrict__ x_routed,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_w_fp32,
    uint32_t T, uint32_t H, uint32_t E,
    bool use_smem)
{
    const uint32_t t_base = blockIdx.y * MAX_TT;
    if (t_base >= T) return;
    const uint32_t t_cnt  = (T - t_base < MAX_TT) ? (T - t_base) : MAX_TT;
    const uint32_t H_pad  = (H + 7u) & ~7u;

    extern __shared__ uint4 s_router_x_u4[];
    __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(s_router_x_u4);

    if (use_smem) {
        const bool h_mul8 = ((H & 7u) == 0u);
        const uint32_t vcols = H >> 3;
        const uint32_t stride_u4 = H_pad >> 3;
        #pragma unroll
        for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
            if (tt < t_cnt) {
                const __nv_bfloat16* x_src = x_routed + (uint64_t)(t_base + tt) * H;
                if (h_mul8 && (((uintptr_t)x_src & 15u) == 0u)) {
                    const uint4* sv = reinterpret_cast<const uint4*>(x_src);
                    uint4*       dv = s_router_x_u4 + (size_t)tt * stride_u4;
                    for (uint32_t i = threadIdx.x; i < vcols; i += blockDim.x) {
                        dv[i] = sv[i];
                    }
                } else {
                    __nv_bfloat16* dst = s_x + (size_t)tt * H_pad;
                    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
                        dst[i] = x_src[i];
                    }
                }
            }
        }
        __syncthreads();
    }

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t e       = blockIdx.x * 4u + warp_id;
    if (e >= E) return;

    const uint64_t l2_pol    = m5_moe_l2_policy(gridDim.y == 1u);
    const uint32_t vcols     = H >> 3;
    const uint32_t stride_u4 = H_pad >> 3;
    const bool     x_vec_ok  = ((H & 7u) == 0u) &&
                               (use_smem || (((uintptr_t)x_routed & 15u) == 0u));

    float acc[MAX_TT];
    #pragma unroll
    for (uint32_t tt = 0u; tt < MAX_TT; ++tt) acc[tt] = 0.0f;

    if (gate_w_fp32) {
        const float* w_row = gate_w_fp32 + (uint64_t)e * H;
        if (x_vec_ok && (((uintptr_t)w_row & 15u) == 0u)) {
            const bool w_aligned32 = (((uintptr_t)w_row & 31u) == 0u);
            for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                uint4 lo{}, hi{};
                const float* wp = w_row + (vi << 3);
                if (w_aligned32) {
                    ld_evict_first_256b_u8(wp, l2_pol, lo, hi);
                } else {
                    lo = ld_evict_first_u4(wp, l2_pol);
                    hi = ld_evict_first_u4(wp + 4u, l2_pol);
                }
                const float w0 = __uint_as_float(lo.x);
                const float w1 = __uint_as_float(lo.y);
                const float w2 = __uint_as_float(lo.z);
                const float w3 = __uint_as_float(lo.w);
                const float w4 = __uint_as_float(hi.x);
                const float w5 = __uint_as_float(hi.y);
                const float w6 = __uint_as_float(hi.z);
                const float w7 = __uint_as_float(hi.w);

                #pragma unroll
                for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
                    if (tt < t_cnt) {
                        const uint4 x4 = use_smem
                            ? s_router_x_u4[(size_t)tt * stride_u4 + vi]
                            : reinterpret_cast<const uint4*>(x_routed + (uint64_t)(t_base + tt) * H)[vi];
                        float a = acc[tt];
                        a = fmaf(bf16x2_lo_f32(x4.x), w0, a);
                        a = fmaf(bf16x2_hi_f32(x4.x), w1, a);
                        a = fmaf(bf16x2_lo_f32(x4.y), w2, a);
                        a = fmaf(bf16x2_hi_f32(x4.y), w3, a);
                        a = fmaf(bf16x2_lo_f32(x4.z), w4, a);
                        a = fmaf(bf16x2_hi_f32(x4.z), w5, a);
                        a = fmaf(bf16x2_lo_f32(x4.w), w6, a);
                        a = fmaf(bf16x2_hi_f32(x4.w), w7, a);
                        acc[tt] = a;
                    }
                }
            }
        } else {
            for (uint32_t c = lane; c < H; c += 32u) {
                const float wv = w_row[c];
                #pragma unroll
                for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
                    if (tt < t_cnt) {
                        const __nv_bfloat16 xv = use_smem
                            ? s_x[(size_t)tt * H_pad + c]
                            : x_routed[(uint64_t)(t_base + tt) * H + c];
                        acc[tt] = fmaf(__bfloat162float(xv), wv, acc[tt]);
                    }
                }
            }
        }
    } else {
        const __nv_bfloat16* w_row = gate_w_bf16 + (uint64_t)e * H;
        if (x_vec_ok && (((uintptr_t)w_row & 15u) == 0u)) {
            const uint4* wv = reinterpret_cast<const uint4*>(w_row);
            for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                const uint4 w4 = ld_evict_first_u4(wv + vi, l2_pol);
                #pragma unroll
                for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
                    if (tt < t_cnt) {
                        const uint4 x4 = use_smem
                            ? s_router_x_u4[(size_t)tt * stride_u4 + vi]
                            : reinterpret_cast<const uint4*>(x_routed + (uint64_t)(t_base + tt) * H)[vi];
                        acc[tt] = m5_bf16x8_fma_f32(acc[tt], x4, w4);
                    }
                }
            }
        } else {
            for (uint32_t c = lane; c < H; c += 32u) {
                const float wv = __bfloat162float(w_row[c]);
                #pragma unroll
                for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
                    if (tt < t_cnt) {
                        const __nv_bfloat16 xv = use_smem
                            ? s_x[(size_t)tt * H_pad + c]
                            : x_routed[(uint64_t)(t_base + tt) * H + c];
                        acc[tt] = fmaf(__bfloat162float(xv), wv, acc[tt]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
        if (tt < t_cnt) {
            const float sum = warp_sum(acc[tt]);
            if (lane == 0u) {
                g_m5_router_scores[(uint64_t)(t_base + tt) * E + e] = sum;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_moe_router_topk_finalize(
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const float* row = g_m5_router_scores + (uint64_t)t * E;

    extern __shared__ float s_select[]; /* [E] */
    __shared__ float   s_wv[8];
    __shared__ int32_t s_we[8];
    __shared__ int32_t s_out_id[M5_SPLIT_ROUTER_MAX_K];
    __shared__ float   s_out_wt[M5_SPLIT_ROUTER_MAX_K];

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t e = tid; e < E; e += 256u) {
        const float acc  = row[e];
        const float sig  = fast_sigmoid_f32(acc);
        const float bias = e_score_bias ? e_score_bias[e] : 0.0f;
        s_select[e] = (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) ? (acc + bias) : (sig + bias);
    }
    __syncthreads();

    for (uint32_t r = 0u; r < top_k; ++r) {
        float   best_v = -FLT_MAX;
        int32_t best_e = 0x7fffffff;
        for (uint32_t e = tid; e < E; e += 256u) {
            const float sv = s_select[e];
            if (sv > best_v || (sv > -FLT_MAX && sv == best_v && (int32_t)e < best_e)) {
                best_v = sv;
                best_e = (int32_t)e;
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }

        if (lane == 0u) {
            s_wv[wid] = best_v;
            s_we[wid] = best_e;
        }
        __syncthreads();

        if (wid == 0u) {
            float   wv = (lane < 8u) ? s_wv[lane] : -FLT_MAX;
            int32_t we = (lane < 8u) ? s_we[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int32_t oe = __shfl_xor_sync(0xffffffffu, we, off);
                if (ov > wv || (ov == wv && oe < we)) {
                    wv = ov;
                    we = oe;
                }
            }
            if (lane == 0u) {
                if (we == 0x7fffffff) we = 0;
                s_select[we] = -FLT_MAX;
                s_out_id[r]  = we;
                s_out_wt[r]  = -dev_softplus(-row[we]);
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float max_ls = -FLT_MAX;
        for (uint32_t r = 0u; r < top_k; ++r) {
            if (s_out_wt[r] > max_ls) max_ls = s_out_wt[r];
        }

        float w_sum = 0.0f;
        for (uint32_t r = 0u; r < top_k; ++r) {
            const float p = expf(s_out_wt[r] - max_ls);
            s_out_wt[r] = p;
            w_sum += p;
        }
        const float norm = routed_scale * fast_rcp_f32(w_sum + 1.0e-20f);
        for (uint32_t r = 0u; r < top_k; ++r) {
            s_out_wt[r] *= norm;
        }

        for (uint32_t i = 1u; i < top_k; ++i) {
            const int32_t kid = s_out_id[i];
            const float   kwt = s_out_wt[i];
            int32_t j = (int32_t)i - 1;
            while (j >= 0 && s_out_id[j] > kid) {
                s_out_id[j + 1] = s_out_id[j];
                s_out_wt[j + 1] = s_out_wt[j];
                --j;
            }
            s_out_id[j + 1] = kid;
            s_out_wt[j + 1] = kwt;
        }

        int32_t* out_id = topk_ids     + (uint64_t)t * top_k;
        float*   out_wt = topk_weights + (uint64_t)t * top_k;
        for (uint32_t r = 0u; r < top_k; ++r) {
            out_id[r] = s_out_id[r];
            out_wt[r] = s_out_wt[r];
        }
    }
}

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

/* ============================================================================
 * 5. T = 2..32 Active-Expert Deduplicated MXFP4 MoE (100% CUDA Graph Safe)
 *    - Step 1 (k_m5_moe_dedup_small_t): Single CTA <<<1, 256>>>, zero host sync!
 *      Zeros FP32 acc_scratch[T, latent_dim] + deduplicates active experts into
 *      compact static GPU tables (g_m5_dedup_*).
 *    - Step 2 (k_m5_expert_up_mxfp4_dedup): Fixed grid (ceil(inter/16), min(E, T*top_k)),
 *      early-exits if blockIdx.y >= g_m5_dedup_num[0]. Reads W_up[e] ONCE across up to 4
 *      tokens simultaneously in registers with bank-conflict-free SMEM activations.
 *    - Step 3 (k_m5_expert_down_mxfp4_dedup): Fixed grid (ceil(latent/16), min(E, T*top_k)),
 *      reads W_down[e] ONCE across up to 4 tokens, BF16-rounds partials, atomicAdd -> FP32.
 *    - Step 4 (k_m5_moe_acc_f32_to_bf16): Vectorized FP32 -> BF16 cast.
 * ============================================================================ */

__device__ __forceinline__ float m5_bf16x8_unpacked_fma(
    float acc, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const uint4& x8)
{
    acc = fmaf(bf16x2_lo_f32(w0), bf16x2_lo_f32(x8.x), acc);
    acc = fmaf(bf16x2_hi_f32(w0), bf16x2_hi_f32(x8.x), acc);
    acc = fmaf(bf16x2_lo_f32(w1), bf16x2_lo_f32(x8.y), acc);
    acc = fmaf(bf16x2_hi_f32(w1), bf16x2_hi_f32(x8.y), acc);
    acc = fmaf(bf16x2_lo_f32(w2), bf16x2_lo_f32(x8.z), acc);
    acc = fmaf(bf16x2_hi_f32(w2), bf16x2_hi_f32(x8.z), acc);
    acc = fmaf(bf16x2_lo_f32(w3), bf16x2_lo_f32(x8.w), acc);
    acc = fmaf(bf16x2_hi_f32(w3), bf16x2_hi_f32(x8.w), acc);
    return acc;
}

/* Unpacks 32 E2M1 weights for 2 rows ONCE and shares each 0-bank-conflict SMEM x load across both rows. */
template <int C_TILE>
__device__ __forceinline__ void m5_e2m1x32_2row_multitok_acc(
    const uint4& wa, float sca, bool va,
    const uint4& wb, float scb, bool vb,
    const uint4* __restrict__ s_x_u4, uint32_t n_blk32, uint32_t blk,
    float (&acc_a)[C_TILE], float (&acc_b)[C_TILE])
{
    float da[C_TILE];
    float db[C_TILE];
    #pragma unroll
    for (int i = 0; i < C_TILE; ++i) {
        da[i] = 0.0f;
        db[i] = 0.0f;
    }

    auto step_q = [&](uint32_t qa, uint32_t qb, int q) {
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        if (va) e2m1x8_to_bf16x2x4_sm121(qa, a0, a1, a2, a3);
        if (vb) e2m1x8_to_bf16x2x4_sm121(qb, b0, b1, b2, b3);
        #pragma unroll
        for (int i = 0; i < C_TILE; ++i) {
            const uint4 x8 = s_x_u4[(size_t)(i * 4 + q) * n_blk32 + blk];
            if (va) da[i] = m5_bf16x8_unpacked_fma(da[i], a0, a1, a2, a3, x8);
            if (vb) db[i] = m5_bf16x8_unpacked_fma(db[i], b0, b1, b2, b3, x8);
        }
    };

    step_q(wa.x, wb.x, 0);
    step_q(wa.y, wb.y, 1);
    step_q(wa.z, wb.z, 2);
    step_q(wa.w, wb.w, 3);

    #pragma unroll
    for (int i = 0; i < C_TILE; ++i) {
        if (va) acc_a[i] = fmaf(da[i], sca, acc_a[i]);
        if (vb) acc_b[i] = fmaf(db[i], scb, acc_b[i]);
    }
}

__global__ void __launch_bounds__(256) k_m5_moe_dedup_small_t(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ acc_scratch,
    uint32_t T, uint32_t top_k, uint32_t E, uint32_t latent_dim)
{
    extern __shared__ int32_t s_e_to_u[]; /* [E] */
    __shared__ int32_t  s_ids[M5_DEDUP_MAX_U];
    __shared__ float    s_w[M5_DEDUP_MAX_U];
    __shared__ int32_t  s_uniq_e[M5_DEDUP_MAX_U];
    __shared__ uint32_t s_uniq_cnt[M5_DEDUP_MAX_U];

    const uint32_t tid = threadIdx.x;
    const uint32_t P   = T * top_k;

    /* 1. Cooperatively zero FP32 acc_scratch[T * latent_dim] (saves a cudaMemsetAsync launch). */
    const uint32_t total_acc = T * latent_dim;
    if (((total_acc & 3u) == 0u) && (((uintptr_t)acc_scratch & 15u) == 0u)) {
        float4* dst4 = reinterpret_cast<float4*>(acc_scratch);
        const uint32_t n4 = total_acc >> 2;
        for (uint32_t i = tid; i < n4; i += 256u) {
            dst4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (uint32_t i = tid; i < total_acc; i += 256u) {
            acc_scratch[i] = 0.0f;
        }
    }

    /* 2. Init expert->unique map and stage topk_ids/weights into SMEM (handles P > 256, up to M5_DEDUP_MAX_U). */
    for (uint32_t e = tid; e < E; e += 256u) {
        s_e_to_u[e] = -1;
    }
    for (uint32_t p = tid; p < P; p += 256u) {
        s_ids[p] = topk_ids[p];
        s_w[p]   = topk_weights[p];
    }
    __syncthreads();

    /* 3. Thread 0 compacts unique active experts in O(P) (~0.1-2 us for P <= 320). */
    if (tid == 0u) {
        uint32_t U = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t r = 0u; r < top_k; ++r) {
                const uint32_t p = t * top_k + r;
                const int32_t  e = s_ids[p];
                if (e < 0 || (uint32_t)e >= E) continue;
                int32_t u = s_e_to_u[e];
                if (u < 0) {
                    if (U >= M5_DEDUP_MAX_U) continue;
                    u = (int32_t)U++;
                    s_e_to_u[e]   = u;
                    s_uniq_e[u]   = e;
                    s_uniq_cnt[u] = 0u;
                }
                const uint32_t idx = s_uniq_cnt[u];
                if (idx < M5_DEDUP_MAX_T) {
                    s_uniq_cnt[u] = idx + 1u;
                    g_m5_dedup_tok[(uint32_t)u * M5_DEDUP_MAX_T + idx] = t;
                    g_m5_dedup_w[(uint32_t)u * M5_DEDUP_MAX_T + idx]   = s_w[p];
                }
            }
        }
        uint32_t off = 0u;
        for (uint32_t u = 0u; u < U; ++u) {
            g_m5_dedup_e[u]   = s_uniq_e[u];
            g_m5_dedup_cnt[u] = s_uniq_cnt[u];
            g_m5_dedup_off[u] = off;
            off += s_uniq_cnt[u];
        }
        g_m5_dedup_num[0] = U;
    }
}

template <int C_TILE>
__device__ __forceinline__ void m5_dedup_up_tile(
    const uint4* __restrict__ s_x_u4,
    const uint8_t* __restrict__ wp0,
    const uint8_t* __restrict__ sp0,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t u, uint32_t tb, uint32_t off,
    uint32_t row0, uint32_t inter_dim, uint32_t half_k, uint32_t n_blk32,
    uint32_t lane, uint64_t l2_pol, float clamp_val)
{
    #pragma unroll 1
    for (int pair = 0; pair < 2; ++pair) {
        const uint32_t r_a = (uint32_t)(pair * 2);
        const uint32_t r_b = r_a + 1u;
        const bool va = (row0 + r_a < inter_dim);
        const bool vb = (row0 + r_b < inter_dim);
        if (!va && !vb) continue;

        float acc_a[C_TILE];
        float acc_b[C_TILE];
        #pragma unroll
        for (int i = 0; i < C_TILE; ++i) {
            acc_a[i] = 0.0f;
            acc_b[i] = 0.0f;
        }

        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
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
            m5_e2m1x32_2row_multitok_acc<C_TILE>(
                wa, sca, va, wb, scb, vb, s_x_u4, n_blk32, blk, acc_a, acc_b);
        }

        #pragma unroll
        for (int i = 0; i < C_TILE; ++i) {
            const float sum_a = va ? warp_sum(acc_a[i]) : 0.0f;
            const float sum_b = vb ? warp_sum(acc_b[i]) : 0.0f;
            if (lane == 0u) {
                const float rw = g_m5_dedup_w[u * M5_DEDUP_MAX_T + tb + (uint32_t)i];
                const uint64_t row_off = (uint64_t)(off + tb + (uint32_t)i) * inter_dim;
                if (va) {
                    const float v_bf16 = __bfloat162float(__float2bfloat16_rn(sum_a));
                    const float act    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf16, clamp_val)));
                    mid_out[row_off + row0 + r_a] = __float2bfloat16_rn(act * rw);
                }
                if (vb) {
                    const float v_bf16 = __bfloat162float(__float2bfloat16_rn(sum_b));
                    const float act    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf16, clamp_val)));
                    mid_out[row_off + row0 + r_b] = __float2bfloat16_rn(act * rw);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6) k_m5_expert_up_mxfp4_dedup(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val, uint32_t tile_cap)
{
    const uint32_t u = blockIdx.y;
    if (u >= g_m5_dedup_num[0]) return;

    const int32_t  e   = g_m5_dedup_e[u];
    const uint32_t cnt = g_m5_dedup_cnt[u];
    const uint32_t off = g_m5_dedup_off[u];
    if (cnt == 0u) return;

    const uint32_t warp_id   = threadIdx.x >> 5;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row0      = (blockIdx.x * 4u + warp_id) * 4u;
    const uint32_t half_k    = latent_dim >> 1;
    const uint32_t n_blk32   = latent_dim >> 5;
    const uint32_t stride_u4 = latent_dim >> 3;
    const uint64_t rg0       = (uint64_t)e * inter_dim + row0;
    const uint8_t* wp0       = up_data  + rg0 * half_k;
    const uint8_t* sp0       = up_scale + rg0 * n_blk32;

    extern __shared__ uint4 s_x_u4[];

    for (uint32_t tb = 0u; tb < cnt; tb += tile_cap) {
        const uint32_t rem    = cnt - tb;
        const uint32_t c_tile = (rem < tile_cap) ? rem : tile_cap;

        /* Cooperative SMEM load into bank-conflict-free (tok, sub_blk, blk) layout. */
        for (uint32_t i = 0u; i < c_tile; ++i) {
            const uint32_t tok = g_m5_dedup_tok[u * M5_DEDUP_MAX_T + tb + i];
            const uint4* src_u4 = reinterpret_cast<const uint4*>(x_latent + (uint64_t)tok * latent_dim);
            for (uint32_t vi = threadIdx.x; vi < stride_u4; vi += blockDim.x) {
                const uint32_t blk = vi >> 2;
                const uint32_t sub = vi & 3u;
                s_x_u4[(size_t)(i * 4u + sub) * n_blk32 + blk] = src_u4[vi];
            }
        }
        __syncthreads();

        if (row0 < inter_dim) {
            const uint64_t l2_pol = m5_moe_l2_policy(tb + c_tile >= cnt);
            switch (c_tile) {
                case 1u:
                    m5_dedup_up_tile<1>(s_x_u4, wp0, sp0, mid_out, u, tb, off,
                                        row0, inter_dim, half_k, n_blk32, lane, l2_pol, clamp_val);
                    break;
                case 2u:
                    m5_dedup_up_tile<2>(s_x_u4, wp0, sp0, mid_out, u, tb, off,
                                        row0, inter_dim, half_k, n_blk32, lane, l2_pol, clamp_val);
                    break;
                case 3u:
                    m5_dedup_up_tile<3>(s_x_u4, wp0, sp0, mid_out, u, tb, off,
                                        row0, inter_dim, half_k, n_blk32, lane, l2_pol, clamp_val);
                    break;
                default:
                    m5_dedup_up_tile<4>(s_x_u4, wp0, sp0, mid_out, u, tb, off,
                                        row0, inter_dim, half_k, n_blk32, lane, l2_pol, clamp_val);
                    break;
            }
        }

        if (tb + tile_cap < cnt) {
            __syncthreads();
        }
    }
}

template <int C_TILE>
__device__ __forceinline__ void m5_dedup_down_tile(
    const uint4* __restrict__ s_mid_u4,
    const uint8_t* __restrict__ wp0,
    const uint8_t* __restrict__ sp0,
    float* __restrict__ acc_scratch,
    uint32_t u, uint32_t tb,
    uint32_t row0, uint32_t latent_dim, uint32_t half_k, uint32_t n_blk32,
    uint32_t lane, uint64_t l2_pol)
{
    #pragma unroll 1
    for (int pair = 0; pair < 2; ++pair) {
        const uint32_t r_a = (uint32_t)(pair * 2);
        const uint32_t r_b = r_a + 1u;
        const bool va = (row0 + r_a < latent_dim);
        const bool vb = (row0 + r_b < latent_dim);
        if (!va && !vb) continue;

        float acc_a[C_TILE];
        float acc_b[C_TILE];
        #pragma unroll
        for (int i = 0; i < C_TILE; ++i) {
            acc_a[i] = 0.0f;
            acc_b[i] = 0.0f;
        }

        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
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
            m5_e2m1x32_2row_multitok_acc<C_TILE>(
                wa, sca, va, wb, scb, vb, s_mid_u4, n_blk32, blk, acc_a, acc_b);
        }

        #pragma unroll
        for (int i = 0; i < C_TILE; ++i) {
            const float sum_a = va ? warp_sum(acc_a[i]) : 0.0f;
            const float sum_b = vb ? warp_sum(acc_b[i]) : 0.0f;
            if (lane == 0u) {
                const uint32_t tok = g_m5_dedup_tok[u * M5_DEDUP_MAX_T + tb + (uint32_t)i];
                const uint64_t out_off = (uint64_t)tok * latent_dim;
                if (va) {
                    const float pa = __bfloat162float(__float2bfloat16_rn(sum_a));
                    atomicAdd(&acc_scratch[out_off + row0 + r_a], pa);
                }
                if (vb) {
                    const float pb = __bfloat162float(__float2bfloat16_rn(sum_b));
                    atomicAdd(&acc_scratch[out_off + row0 + r_b], pb);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 6) k_m5_expert_down_mxfp4_dedup(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim,
    uint32_t tile_cap)
{
    const uint32_t u = blockIdx.y;
    if (u >= g_m5_dedup_num[0]) return;

    const int32_t  e   = g_m5_dedup_e[u];
    const uint32_t cnt = g_m5_dedup_cnt[u];
    const uint32_t off = g_m5_dedup_off[u];
    if (cnt == 0u) return;

    const uint32_t warp_id   = threadIdx.x >> 5;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row0      = (blockIdx.x * 4u + warp_id) * 4u;
    const uint32_t half_k    = inter_dim >> 1;
    const uint32_t n_blk32   = inter_dim >> 5;
    const uint32_t stride_u4 = inter_dim >> 3;
    const uint64_t rg0       = (uint64_t)e * latent_dim + row0;
    const uint8_t* wp0       = down_data  + rg0 * half_k;
    const uint8_t* sp0       = down_scale + rg0 * n_blk32;

    extern __shared__ uint4 s_mid_u4[];

    for (uint32_t tb = 0u; tb < cnt; tb += tile_cap) {
        const uint32_t rem    = cnt - tb;
        const uint32_t c_tile = (rem < tile_cap) ? rem : tile_cap;

        /* Cooperative SMEM load of c_tile contiguous mid_in rows into bank-conflict-free layout. */
        for (uint32_t i = 0u; i < c_tile; ++i) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(
                mid_in + (uint64_t)(off + tb + i) * inter_dim);
            for (uint32_t vi = threadIdx.x; vi < stride_u4; vi += blockDim.x) {
                const uint32_t blk = vi >> 2;
                const uint32_t sub = vi & 3u;
                s_mid_u4[(size_t)(i * 4u + sub) * n_blk32 + blk] = src_u4[vi];
            }
        }
        __syncthreads();

        if (row0 < latent_dim) {
            const uint64_t l2_pol = m5_moe_l2_policy(tb + c_tile >= cnt);
            switch (c_tile) {
                case 1u:
                    m5_dedup_down_tile<1>(s_mid_u4, wp0, sp0, acc_scratch, u, tb,
                                          row0, latent_dim, half_k, n_blk32, lane, l2_pol);
                    break;
                case 2u:
                    m5_dedup_down_tile<2>(s_mid_u4, wp0, sp0, acc_scratch, u, tb,
                                          row0, latent_dim, half_k, n_blk32, lane, l2_pol);
                    break;
                case 3u:
                    m5_dedup_down_tile<3>(s_mid_u4, wp0, sp0, acc_scratch, u, tb,
                                          row0, latent_dim, half_k, n_blk32, lane, l2_pol);
                    break;
                default:
                    m5_dedup_down_tile<4>(s_mid_u4, wp0, sp0, acc_scratch, u, tb,
                                          row0, latent_dim, half_k, n_blk32, lane, l2_pol);
                    break;
            }
        }

        if (tb + tile_cap < cnt) {
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_moe_acc_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N)
{
    const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n4 = N >> 2;
    if (i4 < n4) {
        const float4 f = reinterpret_cast<const float4*>(src)[i4];
        reinterpret_cast<uint2*>(dst)[i4] = pack_bf16x4(f);
    } else if (i4 == n4) {
        for (uint32_t j = n4 << 2; j < N; ++j) {
            dst[j] = __float2bfloat16_rn(src[j]);
        }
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

    /* 48-SM Saturating Multi-Block Split-E Router (100% CUDA Graph safe via static device scratch). */
    if (E >= 64u && E <= M5_SPLIT_ROUTER_MAX_E &&
        T <= M5_SPLIT_ROUTER_MAX_T && top_k <= M5_SPLIT_ROUTER_MAX_K) {
        const uint32_t H_pad       = (H + 7u) & ~7u;
        const size_t   row_bytes   = (size_t)H_pad * sizeof(__nv_bfloat16);
        const uint32_t grid_x      = (E + 3u) / 4u;

        if (T >= 2u && (size_t)std::min(T, 4u) * row_bytes <= M5_ROUTER_SMEM_CAP) {
            const uint32_t tt_cap  = std::min(T, 4u);
            const uint32_t grid_y  = (T + 3u) / 4u;
            const size_t   smem_b  = (size_t)tt_cap * row_bytes;
            k_m5_moe_router_gemv_split<4u><<<dim3(grid_x, grid_y), 128u, smem_b, stream>>>(
                x_routed, gate_w, gate_w_fp32, T, H, E, true);
        } else {
            const bool   use_smem  = (row_bytes <= M5_ROUTER_SMEM_CAP);
            const size_t smem_b    = use_smem ? row_bytes : 0u;
            k_m5_moe_router_gemv_split<1u><<<dim3(grid_x, T), 128u, smem_b, stream>>>(
                x_routed, gate_w, gate_w_fp32, T, H, E, use_smem);
        }

        const size_t topk_smem = (size_t)E * sizeof(float);
        k_m5_moe_router_topk_finalize<<<T, 256u, topk_smem, stream>>>(
            e_score_bias, topk_ids, topk_weights, T, E, top_k,
            routed_scale, (uint32_t)bias_space);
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

    /* T = 2..32 Active-Expert Deduplicated MXFP4 MoE (MTP-3 verify & c2..c32 batched serving graphs;
     * 100% CUDA Graph safe via fixed-grid early-exit & static device dedup scratch).
     * Note: T >= 16 outside CUDA Graph capture stays on OMMA.SF.16864 prefill TC above (if eligible);
     * inside capture (c16..c32 serving graphs) or for T = 2..15, use the graph-safe dedup MXFP4 path. */
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_stream_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st != cudaStreamCaptureStatusNone);

    const bool can_dedup_mxfp4 =
        (T >= 2u && T <= M5_DEDUP_MAX_T) &&
        (T < 16u || is_stream_capturing) &&
        (experts.format == M5_WEIGHT_MXFP4) &&
        (top_k <= M5_DEDUP_MAX_TOPK) &&
        (T * top_k <= M5_DEDUP_MAX_U) &&
        (experts.n_experts > 0u && experts.n_experts <= M5_DEDUP_MAX_E) &&
        (experts.latent_dim > 0u && (experts.latent_dim & 31u) == 0u) &&
        (experts.inter_dim  > 0u && (experts.inter_dim  & 31u) == 0u) &&
        ((size_t)experts.latent_dim * sizeof(__nv_bfloat16) <= M5_DEDUP_SMEM_CAP) &&
        ((size_t)experts.inter_dim  * sizeof(__nv_bfloat16) <= M5_DEDUP_SMEM_CAP) &&
        (x_latent != nullptr && experts.up_data != nullptr && experts.up_scale != nullptr &&
         experts.down_data != nullptr && experts.down_scale != nullptr &&
         topk_ids != nullptr && topk_weights != nullptr &&
         out_latent != nullptr && mid_scratch != nullptr && acc_scratch != nullptr) &&
        ((((uintptr_t)x_latent | (uintptr_t)experts.up_data | (uintptr_t)experts.down_data |
           (uintptr_t)mid_scratch) & 15u) == 0u);

    if (can_dedup_mxfp4) {
        const uint32_t max_possible_U = std::min(experts.n_experts, T * top_k);

        const size_t up_row_bytes = (size_t)experts.latent_dim * sizeof(__nv_bfloat16);
        uint32_t up_tile_cap = std::min(T, 4u);
        while (up_tile_cap > 1u && (size_t)up_tile_cap * up_row_bytes > M5_DEDUP_SMEM_CAP) {
            --up_tile_cap;
        }
        const size_t up_smem = (size_t)up_tile_cap * up_row_bytes;

        const size_t dn_row_bytes = (size_t)experts.inter_dim * sizeof(__nv_bfloat16);
        uint32_t dn_tile_cap = std::min(T, 4u);
        while (dn_tile_cap > 1u && (size_t)dn_tile_cap * dn_row_bytes > M5_DEDUP_SMEM_CAP) {
            --dn_tile_cap;
        }
        const size_t dn_smem = (size_t)dn_tile_cap * dn_row_bytes;

        /* Step 1: Compact unique experts + zero FP32 acc_scratch in one CTA (< 3 us, zero host sync). */
        const size_t dedup_smem = (size_t)experts.n_experts * sizeof(int32_t);
        k_m5_moe_dedup_small_t<<<1u, 256u, dedup_smem, stream>>>(
            topk_ids, topk_weights, acc_scratch,
            T, top_k, experts.n_experts, experts.latent_dim);

        /* Step 2: Deduplicated W_up MXFP4 (16 rows/CTA, up to 4 tokens per weight load). */
        const dim3 up_grid((experts.inter_dim + 15u) / 16u, max_possible_U);
        k_m5_expert_up_mxfp4_dedup<<<up_grid, 128u, up_smem, stream>>>(
            x_latent,
            reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
            mid_scratch, experts.latent_dim, experts.inter_dim,
            clamp_val, up_tile_cap);

        /* Step 3: Deduplicated W_down MXFP4 (16 rows/CTA, up to 4 tokens per weight load). */
        const dim3 dn_grid((experts.latent_dim + 15u) / 16u, max_possible_U);
        k_m5_expert_down_mxfp4_dedup<<<dn_grid, 128u, dn_smem, stream>>>(
            mid_scratch,
            reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
            acc_scratch, experts.latent_dim, experts.inter_dim,
            dn_tile_cap);

        /* Step 4: Vectorized FP32 acc_scratch -> BF16 out_latent. */
        const uint32_t total_out = T * experts.latent_dim;
        const uint32_t cast_grid = (((total_out >> 2) + 1u) + 255u) / 256u;
        k_m5_moe_acc_f32_to_bf16<<<cast_grid, 256u, 0, stream>>>(
            acc_scratch, out_latent, total_out);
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
