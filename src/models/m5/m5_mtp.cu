/*
 * Wave 2: Native Single-Block MTP Speculative Draft Head for Mistral 5
 * (Nano & Flash — NemotronShortcut).
 *
 * Implements:
 *   - Single shared MTP block reused across speculative depths d = 1..3
 *   - Both Shortcut MoE-Attn (default) and plain MoE-Attn (moe_shortcut_disable_mtp)
 *   - Own per-slot KV cache for the single MTP attention layer + prefix-cache snapshot
 *   - Transactional lossless verification & exact GDP/KV rollback for slot-0 and batch
 *   - Optional CPU SuffixIndex n-gram draft integration & adaptive depth scheduling
 */

#include "m5_engine_internal.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

using namespace sparkles::m5;

struct M5MtpModule {
    bool     ready        = false;
    uint32_t max_depth    = 3u;
    bool     adaptive     = true;
    bool     disable_shortcut = false;
    uint32_t max_batch    = 1u;
    uint32_t max_ctx      = 4096u;
    uint32_t hidden_size  = 0u;
    uint32_t num_heads    = 0u;
    uint32_t head_dim     = 0u;
    uint32_t vocab_size   = 0u;
    float    rms_eps      = M5_RMS_EPS;
    float    act_clamp    = M5_ACT_CLAMP_DEFAULT;

    struct GpuAlloc {
        int   dev = 0;
        void* ptr = nullptr;
    };
    std::vector<GpuAlloc> gpu_allocs;
    size_t                gpu_bytes    = 0u;
    M5WeightFormat        dense_format = M5_WEIGHT_BF16;
    cudaStream_t          stream       = nullptr;

    /* MTP weights (single shared block reused for depth 1..3) */
    const __nv_bfloat16* enorm_w             = nullptr; /* [H] */
    const __nv_bfloat16* hnorm_w             = nullptr; /* [H] */
    M5LinearWeight       eh_proj{};                     /* [H, 2*H] */
    const __nv_bfloat16* input_ln_w          = nullptr; /* [H] */
    bool                 fused_qkv           = false;
    M5LinearWeight       qkv_proj{};
    M5LinearWeight       q_proj{};
    M5LinearWeight       k_proj{};
    M5LinearWeight       v_proj{};
    M5LinearWeight       o_proj{};
    /* Optional 4-head DSA / single-head SDSA Lightning Indexer */
    bool                 has_indexer         = false;
    bool                 idx_multi_head      = false;
    uint32_t             idx_n_heads         = 1u;
    uint32_t             idx_head_dim        = M5_SDSA_INDEX_DIM;
    uint32_t             idx_topk            = 0u;
    float                idx_norm_eps        = 1.0e-6f;
    const __nv_bfloat16* idx_q_norm_w        = nullptr; /* [H] LayerNorm weight */
    const __nv_bfloat16* idx_q_norm_b        = nullptr; /* [H] LayerNorm bias */
    M5LinearWeight       idx_q_proj{};                  /* [idx_n_heads * idx_head_dim, H] */
    M5LinearWeight       idx_k_proj{};                  /* [idx_head_dim, H] */
    const __nv_bfloat16* idx_k_norm_w        = nullptr; /* [idx_head_dim] LayerNorm weight */
    const __nv_bfloat16* idx_k_norm_b        = nullptr; /* [idx_head_dim] LayerNorm bias */
    M5LinearWeight       idx_w_proj{};                  /* [idx_n_heads, H] */
    const __nv_bfloat16* shortcut_input_ln_w = nullptr; /* [H] */
    const __nv_bfloat16* pre_moe_ln_w        = nullptr; /* [H] */
    const __nv_bfloat16* gate_w_bf16         = nullptr;
    const float*         gate_w_fp32         = nullptr;
    const float*         e_score_bias        = nullptr;
    M5LinearWeight       fc1_latent_proj{};
    M5ExpertWeights      experts{};
    const __nv_bfloat16* fc2_norm_w          = nullptr;
    M5LinearWeight       fc2_latent_proj{};
    M5LinearWeight       shared_up_proj{};
    M5LinearWeight       shared_down_proj{};
    const __nv_bfloat16* shortcut_post_norm_w = nullptr;
    const __nv_bfloat16* final_ln_w          = nullptr; /* [H] */

    /* Own contiguous BF16 KV cache + DSA indexer key cache for the single MTP attention layer:
     * k_cache/v_cache: [max_batch, max_ctx, head_dim] (HKV == 1 -> ~8 MiB at 16K ctx)
     * idx_k_cache:     [max_batch, max_ctx, idx_head_dim] (if has_indexer -> ~4 MiB at 16K ctx) */
    __nv_bfloat16*        k_cache       = nullptr;
    __nv_bfloat16*        v_cache       = nullptr;
    __nv_bfloat16*        idx_k_cache   = nullptr;
    __nv_bfloat16*        slot_hidden   = nullptr; /* [max_batch, H] latest accepted hidden */
    std::vector<uint32_t> slot_pos;                /* [max_batch] */
    std::vector<uint32_t> slot_kv_start;           /* [max_batch] first populated MTP KV pos (avoids attending to zero prefill slots) */
    std::vector<float>    accept_ema;              /* [max_batch] for adaptive kd */

    /* Scratch buffers for 1-token MTP draft steps + up to 8-token verification */
    __nv_bfloat16* d_tok_emb   = nullptr; /* [H] */
    __nv_bfloat16* d_eh_2h     = nullptr; /* [2*H] */
    __nv_bfloat16* d_h         = nullptr; /* [H] */
    __nv_bfloat16* d_h_out     = nullptr; /* [H] */
    __nv_bfloat16* d_h_alt     = nullptr; /* [H] ping-pong hidden buffer for zero-copy multi-depth draft */
    __nv_bfloat16* d_x_norm    = nullptr; /* [H] */
    __nv_bfloat16* d_qkv_buf   = nullptr; /* [(HQ+2)*D] */
    __nv_bfloat16* d_q         = nullptr; /* [HQ*D] */
    __nv_bfloat16* d_k         = nullptr; /* [D] */
    __nv_bfloat16* d_v         = nullptr; /* [D] */
    __nv_bfloat16* d_idx_q_in  = nullptr; /* [H] LayerNorm scratch for DSA indexer */
    __nv_bfloat16* d_idx_q     = nullptr; /* [idx_n_heads * idx_head_dim] */
    __nv_bfloat16* d_idx_k     = nullptr; /* [idx_head_dim] */
    __nv_bfloat16* d_idx_w     = nullptr; /* [idx_n_heads] */
    float*         d_idx_scores = nullptr; /* [max_ctx] */
    int32_t*       d_idx_topk  = nullptr; /* [idx_topk] */
    int32_t*       d_idx_valid = nullptr; /* [1] */
    __nv_bfloat16* d_attn_tmp  = nullptr; /* [HQ*D] */
    __nv_bfloat16* d_attn_out  = nullptr; /* [H] */
    __nv_bfloat16* d_routed_in = nullptr; /* [H] */
    __nv_bfloat16* d_shared_in = nullptr; /* [H] */
    __nv_bfloat16* d_lat_in    = nullptr; /* [latent] */
    __nv_bfloat16* d_lat_out   = nullptr; /* [latent] */
    __nv_bfloat16* d_moe_mid   = nullptr; /* [max(top_k*moe_I, shared_I)] */
    float*         d_moe_acc   = nullptr; /* [latent] */
    __nv_bfloat16* d_moe_out   = nullptr; /* [H] */
    int32_t*       d_topk_ids  = nullptr; /* [top_k] */
    float*         d_topk_w    = nullptr; /* [top_k] */
    float*         d_draft_logits  = nullptr; /* [V] */
    float*         d_verify_logits = nullptr; /* [8, V] */
    __nv_bfloat16* d_verify_hidden = nullptr; /* [8, H] */
    int32_t*          d_tok_scalar    = nullptr; /* [1] */
    int32_t*          d_draft_seq     = nullptr; /* [8] device token sequence [cur_tok, draft_1..kd] */
    M5SamplingParams* d_greedy_sp     = nullptr; /* [8] pre-initialized greedy params for draft & verify */
    M5SamplingParams* d_stoch_sp      = nullptr; /* [1] */
    M5SamplingParams* d_draft_sps     = nullptr; /* [4] per-depth sampling params for zero-sync draft loop */
    int32_t*          d_verify_toks   = nullptr; /* [8] */
    float*            d_draft_probs   = nullptr; /* [4, V] for lossless stochastic rejection sampling */
    float*            d_target_probs  = nullptr; /* [V] */
    float*            d_res_probs     = nullptr; /* [V] */
    float*            d_res_sum       = nullptr; /* [1] */
    uint32_t*         d_draft_seen    = nullptr; /* [seen_mask_words] */

    /* In-GPU per-token GDP verify checkpoint buffers (zero CPU D2H/H2D & zero re-forward rollback) */
    uint32_t          num_gdp_layers     = 0u;
    uint32_t          gdp_ckpt_max_steps = 0u;
    uint32_t          gdp_ssm_elems      = 0u;
    uint32_t          gdp_conv_elems     = 0u;
    float*            d_gdp_ssm_ckpts    = nullptr; /* [max_steps, num_gdp_layers, ssm_elems] */
    __nv_bfloat16*    d_gdp_conv_ckpts   = nullptr; /* [max_steps, num_gdp_layers, conv_elems] */
    float**           d_gdp_ssm_ptrs     = nullptr; /* [num_gdp_layers] -> eng->gdp_ssm_states[g] */
    __nv_bfloat16**   d_gdp_conv_ptrs    = nullptr; /* [num_gdp_layers] -> eng->gdp_conv_states[g] */

    /* Greedy & Stochastic Fork-Join MTP draft CUDA Graphs (kd = 1, 2, 3) + pinned staging */
    static constexpr uint32_t STOCH_GRID = 32u;
    __nv_bfloat16*    d_h_seed             = nullptr; /* [H] per-step seed hidden for graph draft d=0 */
    uint32_t*         d_mtp_meta           = nullptr; /* [4] {sess, kv_start, base_m_pos, 0} */
    uint32_t*         h_mtp_meta           = nullptr; /* pinned host [4] */
    int32_t*          h_draft_seq          = nullptr; /* pinned host [8] */
    int32_t*          h_verify_toks        = nullptr; /* pinned host [8] */
    M5SamplingParams* h_draft_sps          = nullptr; /* pinned host [4] */
    float*            d_target_probs_batch = nullptr; /* [4, V] unnormalized target weights for K<=4 */
    float*            d_blk_max            = nullptr; /* [4, 32] */
    int32_t*          d_blk_argmax         = nullptr; /* [4, 32] */
    float*            d_blk_sum            = nullptr; /* [4, 32] */
    float*            d_draft_invZ         = nullptr; /* [4] */
    int32_t*          d_draft_argmax       = nullptr; /* [4] */
    float*            d_target_invZ        = nullptr; /* [4] */
    int32_t*          d_target_argmax      = nullptr; /* [4] */
    float*            d_res_blk_sum        = nullptr; /* [32] */
    int32_t*          d_stoch_out          = nullptr; /* [8] {n_acc, out_tok[0..3], ...} */
    int32_t*          h_stoch_out          = nullptr; /* pinned host [8] */
    M5DecodeGraphSlot draft_graphs[4]{};              /* greedy, indexed by kd in [1..3] */
    M5DecodeGraphSlot stoch_draft_graphs[4]{};        /* min_p/temp stochastic, indexed by kd in [1..3] */

    template <typename T>
    T* alloc_gpu_on_device(size_t count, int dev) {
        if (count == 0u) return nullptr;
        void* p = nullptr;
        const size_t bytes = count * sizeof(T);
        if (dev != 0) cudaSetDevice(dev);
        const cudaError_t err = cudaMalloc(&p, bytes);
        if (dev != 0) cudaSetDevice(0);
        if (err != cudaSuccess) return nullptr;
        gpu_allocs.push_back(GpuAlloc{dev, p});
        gpu_bytes += bytes;
        return static_cast<T*>(p);
    }

    template <typename T>
    T* alloc_gpu(size_t count) {
        return alloc_gpu_on_device<T>(count, 0);
    }
};

namespace {

__device__ __forceinline__ float mtp_fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r);
    return r;
}

__device__ __forceinline__ float mtp_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float mtp_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float mtp_bf16x2_lo_f32(uint32_t b2) {
    return __uint_as_float(b2 << 16);
}

__device__ __forceinline__ float mtp_bf16x2_hi_f32(uint32_t b2) {
    return __uint_as_float(b2 & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t mtp_f32x2_to_bf16x2(float lo, float hi) {
    const uint16_t u0 = __bfloat16_as_ushort(__float2bfloat16_rn(lo));
    const uint16_t u1 = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return (uint32_t)u0 | ((uint32_t)u1 << 16);
}

__device__ __forceinline__ uint8_t mtp_f32_to_e4m3_rn(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    if ((c & 0x7Fu) == 0x7Fu) c = (uint8_t)((c & 0x80u) | 0x7Eu);
    return c;
}

/* Convert positive power-of-2 (or general positive) FP32 scale to OCP UE8M0 byte.
 * Exact bit-for-bit `(float_bits(s) >> 23) & 0xFF` for power-of-2 qscale_weight. */
__device__ __forceinline__ uint8_t mtp_f32_to_ue8m0_exact(float s) {
    const uint32_t bits = __float_as_uint(s);
    if ((bits & 0x80000000u) != 0u || (bits & 0x7FFFFFFFu) == 0u) return 255u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 255u) return 255u;
    if (exp == 0u)   return 0u;
    const uint32_t man = bits & 0x007FFFFFu;
    uint32_t e = exp + ((man >= 0x00400000u) ? 1u : 0u);
    if (e > 254u) e = 254u;
    return (uint8_t)e;
}

/* Exact reciprocal 1 / ue8m0_to_f32(e8m0) via exponent bit flip (0 divisions, 0 CALL.REL). */
__device__ __forceinline__ float mtp_ue8m0_inv_f32(uint8_t e8m0) {
    if (e8m0 == 255u) return 0.0f;
    if (e8m0 == 0u)   return 1.7014118346046923e+38f; /* 2^+127 */
    if (e8m0 == 254u) return 5.877471754111438e-39f;  /* 2^-127 */
    return __uint_as_float((uint32_t)(254u - e8m0) << 23);
}

/* Quantize BF16 [rows, cols] -> MXFP8 E4M3 [rows, cols] + UE8M0 [rows, cols/32].
 * 1 warp (32 lanes) = 1 MXFP8 block of 32 elements.
 * scale_mode: 0 = dynamic block-32 amax, 1 = per-block32 F32 qscale_weight,
 *             2 = per-row F32 qscale_weight, 3 = per-tensor F32 qscale_weight,
 *             4 = per-block32 U8 UE8M0. */
__global__ void mtp_quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const float* __restrict__ qscale_f32,
    const uint8_t* __restrict__ qscale_u8,
    uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_scale,
    uint32_t rows, uint32_t n_blocks,
    uint32_t scale_mode)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.y;
    const uint32_t blk     = blockIdx.x * 4u + warp_id;
    if (row >= rows || blk >= n_blocks) return;

    const uint64_t bid  = (uint64_t)row * n_blocks + blk;
    const uint64_t base = bid << 5;
    const float w = __bfloat162float(src_bf16[base + lane]);

    uint8_t e8m0 = 255u;
    if (scale_mode == 0u) {
        const float amax = mtp_warp_max(fabsf(w));
        if (amax > 0.0f) {
            const float need = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(fmaxf(need, 1.1754943508222875e-38f));
            uint32_t e = (bits >> 23) & 0xFFu;
            if ((bits & 0x007FFFFFu) != 0u && e < 254u) ++e;
            if (e > 254u) e = 254u;
            e8m0 = (uint8_t)e;
        }
    } else if (scale_mode == 1u) {
        e8m0 = mtp_f32_to_ue8m0_exact(qscale_f32[bid]);
    } else if (scale_mode == 2u) {
        e8m0 = mtp_f32_to_ue8m0_exact(qscale_f32[row]);
    } else if (scale_mode == 3u) {
        e8m0 = mtp_f32_to_ue8m0_exact(qscale_f32[0]);
    } else {
        e8m0 = qscale_u8[bid];
    }

    const float inv_s = mtp_ue8m0_inv_f32(e8m0);
    dst_e4m3[base + lane] = mtp_f32_to_e4m3_rn(w * inv_s);
    if (lane == 0u) dst_scale[bid] = e8m0;
}

/* Single-token 4-head DSA / single-head SDSA Lightning Indexer scoring on contiguous
 * MTP idx_k_slot [max_ctx, idx_dim]. Grid: ((ctx_len + 3) / 4), Block: (128 = 4 warps).
 * Matches kernels_attn.cu::k_sdsa_score_rows bit-for-bit:
 *   Multi-head DSA: score(s) = sum_{h=0..H_idx-1} max(q[h] . k[s], 0) * w[h] * (D * H_idx)^(-0.5)
 *   Single-head:    score(s) = q . k[s] */
__global__ void mtp_dsa_score_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ idx_k_slot,
    const __nv_bfloat16* __restrict__ idx_w,
    uint32_t kv_start, uint32_t ctx_len, uint32_t idx_n_heads, uint32_t idx_dim,
    float* __restrict__ d_scores)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t key_pos = blockIdx.x * 4u + warp_id;
    if (key_pos >= ctx_len) return;
    if (key_pos < kv_start) {
        if (lane == 0u) d_scores[key_pos] = -FLT_MAX;
        return;
    }

    const __nv_bfloat16* k_row = idx_k_slot + (size_t)key_pos * idx_dim;

    if (idx_w == nullptr && idx_n_heads <= 1u) {
        float dot = 0.0f;
        for (uint32_t d = lane; d < idx_dim; d += 32u) {
            dot += __bfloat162float(idx_q[d]) * __bfloat162float(k_row[d]);
        }
        dot = mtp_warp_sum(dot);
        if (lane == 0u) d_scores[key_pos] = dot;
    } else {
        const float w_scale = rsqrtf((float)idx_dim * (float)idx_n_heads);
        float total = 0.0f;
        for (uint32_t h = 0u; h < idx_n_heads; ++h) {
            const __nv_bfloat16* q_row = idx_q + (size_t)h * idx_dim;
            float dot = 0.0f;
            for (uint32_t d = lane; d < idx_dim; d += 32u) {
                dot += __bfloat162float(q_row[d]) * __bfloat162float(k_row[d]);
            }
            dot = mtp_warp_sum(dot);
            if (lane == 0u) {
                const float gate = __bfloat162float(idx_w[h]) * w_scale;
                total += fmaxf(dot, 0.0f) * gate;
            }
        }
        if (lane == 0u) d_scores[key_pos] = total;
    }
}

/* Exact 4-pass 8-bit MSB radix Top-K selection on FP32 scores[0..ctx_len-1].
 * Grid: (1), Block: (256). Matches kernels_attn.cu::k_sdsa_select_topk_rows with zero spills. */
__global__ void mtp_dsa_select_topk_kernel(
    const float* __restrict__ d_scores,
    uint32_t ctx_len, uint32_t top_k,
    int32_t* __restrict__ d_topk_indices,
    int32_t* __restrict__ d_valid_count)
{
    if (top_k == 0u || ctx_len <= top_k) {
        if (threadIdx.x == 0u) d_valid_count[0] = -1;
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;

    if (threadIdx.x == 0u) {
        s_prefix = 0u;
        s_rem    = top_k;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = (uint32_t)(24 - pass * 8);
        const uint32_t mask  = (pass == 0) ? 0u : (~0u << (32u - (uint32_t)(pass * 8)));
        s_hist[threadIdx.x] = 0u;
        __syncthreads();

        const uint32_t cur_pref = s_prefix;
        for (uint32_t i = threadIdx.x; i < ctx_len; i += blockDim.x) {
            const uint32_t bits = __float_as_uint(d_scores[i]);
            const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if ((key & mask) == cur_pref) {
                const uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0u) {
            uint32_t rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = s_hist[b];
                if (rem <= cnt) {
                    s_prefix |= ((uint32_t)b << shift);
                    s_rem = rem;
                    break;
                }
                rem -= cnt;
            }
        }
        __syncthreads();
    }

    const uint32_t kth_key = s_prefix;
    if (threadIdx.x == 0u) s_write_cnt = 0u;
    __syncthreads();

    /* Pass A: collect all keys strictly greater than kth_key. */
    for (uint32_t i = threadIdx.x; i < ctx_len; i += blockDim.x) {
        const uint32_t bits = __float_as_uint(d_scores[i]);
        const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        if (key > kth_key) {
            const uint32_t out_pos = atomicAdd(&s_write_cnt, 1u);
            if (out_pos < top_k) d_topk_indices[out_pos] = (int32_t)i;
        }
    }
    __syncthreads();

    /* Pass B: fill remaining slots with ties equal to kth_key. */
    const uint32_t base_cnt = s_write_cnt;
    __syncthreads();
    if (base_cnt < top_k) {
        for (uint32_t i = threadIdx.x; i < ctx_len; i += blockDim.x) {
            const uint32_t bits = __float_as_uint(d_scores[i]);
            const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (key == kth_key) {
                const uint32_t out_pos = atomicAdd(&s_write_cnt, 1u);
                if (out_pos < top_k) d_topk_indices[out_pos] = (int32_t)i;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        d_valid_count[0] = (int32_t)(s_write_cnt < top_k ? s_write_cnt : top_k);
    }
}

/* Warp-per-head 128-bit uint4-vectorized single-token NoPE MQA attention (dense or DSA Top-K)
 * on MTP's contiguous BF16 KV cache. Requires (D % 8 == 0), D <= 256 * VECS_PER_LANE, and 16B
 * aligned pointers. Zero __syncthreads(), zero SMEM, q_row cached in registers for all keys! */
template <int VECS_PER_LANE>
__global__ void __launch_bounds__(32) mtp_kv_write_and_attn_u4_kernel(
    const __nv_bfloat16* __restrict__ q_in,        /* [HQ, D] */
    const __nv_bfloat16* __restrict__ k_in,        /* [D] */
    const __nv_bfloat16* __restrict__ v_in,        /* [D] */
    __nv_bfloat16* __restrict__ k_cache_slot,      /* [max_ctx, D] */
    __nv_bfloat16* __restrict__ v_cache_slot,      /* [max_ctx, D] */
    const int32_t* __restrict__ topk_indices,      /* [top_k] or nullptr for dense */
    const int32_t* __restrict__ valid_count,       /* [1] or nullptr for dense */
    __nv_bfloat16* __restrict__ out,               /* [HQ, D] */
    uint32_t kv_start, uint32_t pos, uint32_t D, float scale)
{
    const uint32_t h     = blockIdx.x;
    const uint32_t lane  = threadIdx.x;
    const uint32_t vec_d = D >> 3; /* 8 BF16 per uint4 */

    const uint4* q_vec = reinterpret_cast<const uint4*>(q_in + (size_t)h * D);
    float q_r[VECS_PER_LANE][8];
    float a_r[VECS_PER_LANE][8];
    #pragma unroll
    for (int e = 0; e < VECS_PER_LANE; ++e) {
        const uint32_t vi = lane + (uint32_t)e * 32u;
        if (vi < vec_d) {
            const uint4 q4 = q_vec[vi];
            q_r[e][0] = mtp_bf16x2_lo_f32(q4.x);
            q_r[e][1] = mtp_bf16x2_hi_f32(q4.x);
            q_r[e][2] = mtp_bf16x2_lo_f32(q4.y);
            q_r[e][3] = mtp_bf16x2_hi_f32(q4.y);
            q_r[e][4] = mtp_bf16x2_lo_f32(q4.z);
            q_r[e][5] = mtp_bf16x2_hi_f32(q4.z);
            q_r[e][6] = mtp_bf16x2_lo_f32(q4.w);
            q_r[e][7] = mtp_bf16x2_hi_f32(q4.w);
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) q_r[e][c] = 0.0f;
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) a_r[e][c] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    const bool use_sparse = (topk_indices != nullptr && valid_count != nullptr && valid_count[0] > 0);
    const uint32_t k_beg  = (kv_start <= pos) ? kv_start : pos;
    const uint32_t n_keys = use_sparse ? (uint32_t)valid_count[0] : (pos - k_beg + 1u);

    for (uint32_t j = 0u; j < n_keys; ++j) {
        const int32_t key_pos = use_sparse ? topk_indices[j] : (int32_t)(k_beg + j);
        if (key_pos < (int32_t)k_beg || (uint32_t)key_pos > pos) continue;
        const uint32_t s = (uint32_t)key_pos;

        const uint4* k_vec = reinterpret_cast<const uint4*>((s == pos) ? k_in : (k_cache_slot + (size_t)s * D));
        const uint4* v_vec = reinterpret_cast<const uint4*>((s == pos) ? v_in : (v_cache_slot + (size_t)s * D));

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < VECS_PER_LANE; ++e) {
            const uint32_t vi = lane + (uint32_t)e * 32u;
            if (vi < vec_d) {
                const uint4 k4 = k_vec[vi];
                dot = fmaf(q_r[e][0], mtp_bf16x2_lo_f32(k4.x), dot);
                dot = fmaf(q_r[e][1], mtp_bf16x2_hi_f32(k4.x), dot);
                dot = fmaf(q_r[e][2], mtp_bf16x2_lo_f32(k4.y), dot);
                dot = fmaf(q_r[e][3], mtp_bf16x2_hi_f32(k4.y), dot);
                dot = fmaf(q_r[e][4], mtp_bf16x2_lo_f32(k4.z), dot);
                dot = fmaf(q_r[e][5], mtp_bf16x2_hi_f32(k4.z), dot);
                dot = fmaf(q_r[e][6], mtp_bf16x2_lo_f32(k4.w), dot);
                dot = fmaf(q_r[e][7], mtp_bf16x2_hi_f32(k4.w), dot);
            }
        }
        const float score = mtp_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        #pragma unroll
        for (int e = 0; e < VECS_PER_LANE; ++e) {
            const uint32_t vi = lane + (uint32_t)e * 32u;
            if (vi < vec_d) {
                const uint4 v4 = v_vec[vi];
                a_r[e][0] = fmaf(p, mtp_bf16x2_lo_f32(v4.x), a_r[e][0] * alpha);
                a_r[e][1] = fmaf(p, mtp_bf16x2_hi_f32(v4.x), a_r[e][1] * alpha);
                a_r[e][2] = fmaf(p, mtp_bf16x2_lo_f32(v4.y), a_r[e][2] * alpha);
                a_r[e][3] = fmaf(p, mtp_bf16x2_hi_f32(v4.y), a_r[e][3] * alpha);
                a_r[e][4] = fmaf(p, mtp_bf16x2_lo_f32(v4.z), a_r[e][4] * alpha);
                a_r[e][5] = fmaf(p, mtp_bf16x2_hi_f32(v4.z), a_r[e][5] * alpha);
                a_r[e][6] = fmaf(p, mtp_bf16x2_lo_f32(v4.w), a_r[e][6] * alpha);
                a_r[e][7] = fmaf(p, mtp_bf16x2_hi_f32(v4.w), a_r[e][7] * alpha);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? mtp_fast_rcp_f32(l_sum) : 0.0f;
    uint4* o_vec = reinterpret_cast<uint4*>(out + (size_t)h * D);
    #pragma unroll
    for (int e = 0; e < VECS_PER_LANE; ++e) {
        const uint32_t vi = lane + (uint32_t)e * 32u;
        if (vi < vec_d) {
            uint4 o4;
            o4.x = mtp_f32x2_to_bf16x2(a_r[e][0] * inv_l, a_r[e][1] * inv_l);
            o4.y = mtp_f32x2_to_bf16x2(a_r[e][2] * inv_l, a_r[e][3] * inv_l);
            o4.z = mtp_f32x2_to_bf16x2(a_r[e][4] * inv_l, a_r[e][5] * inv_l);
            o4.w = mtp_f32x2_to_bf16x2(a_r[e][6] * inv_l, a_r[e][7] * inv_l);
            o_vec[vi] = o4;
        }
    }

    if (h == 0u) {
        const uint4* k_src = reinterpret_cast<const uint4*>(k_in);
        const uint4* v_src = reinterpret_cast<const uint4*>(v_in);
        uint4* k_dst = reinterpret_cast<uint4*>(k_cache_slot + (size_t)pos * D);
        uint4* v_dst = reinterpret_cast<uint4*>(v_cache_slot + (size_t)pos * D);
        #pragma unroll
        for (int e = 0; e < VECS_PER_LANE; ++e) {
            const uint32_t vi = lane + (uint32_t)e * 32u;
            if (vi < vec_d) {
                k_dst[vi] = k_src[vi];
                v_dst[vi] = v_src[vi];
            }
        }
    }
}

/* Scalar fallback for unaligned or non-multiple-of-8 head_dim. */
__global__ void mtp_kv_write_and_attn_kernel(
    const __nv_bfloat16* __restrict__ q_in,        /* [HQ, D] */
    const __nv_bfloat16* __restrict__ k_in,        /* [D] */
    const __nv_bfloat16* __restrict__ v_in,        /* [D] */
    __nv_bfloat16* __restrict__ k_cache_slot,      /* [max_ctx, D] */
    __nv_bfloat16* __restrict__ v_cache_slot,      /* [max_ctx, D] */
    const int32_t* __restrict__ topk_indices,      /* [top_k] or nullptr for dense */
    const int32_t* __restrict__ valid_count,       /* [1] or nullptr for dense */
    __nv_bfloat16* __restrict__ out,               /* [HQ, D] */
    uint32_t kv_start, uint32_t pos, uint32_t D, float scale)
{
    const uint32_t h   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    const __nv_bfloat16* q_row = q_in + (size_t)h * D;

    /* Each thread handles up to 4 elements (D <= 512; D = 256 -> 2 elements/thread) in registers. */
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    __shared__ float smem[4]; /* 4 warps */

    const bool use_sparse = (topk_indices != nullptr && valid_count != nullptr && valid_count[0] > 0);
    const uint32_t k_beg  = (kv_start <= pos) ? kv_start : pos;
    const uint32_t n_keys = use_sparse ? (uint32_t)valid_count[0] : (pos - k_beg + 1u);

    for (uint32_t j = 0u; j < n_keys; ++j) {
        const int32_t key_pos = use_sparse ? topk_indices[j] : (int32_t)(k_beg + j);
        if (key_pos < (int32_t)k_beg || (uint32_t)key_pos > pos) continue;
        const uint32_t s = (uint32_t)key_pos;

        const __nv_bfloat16* k_row = (s == pos) ? k_in : (k_cache_slot + (size_t)s * D);
        const __nv_bfloat16* v_row = (s == pos) ? v_in : (v_cache_slot + (size_t)s * D);

        float dot = 0.0f;
        for (uint32_t d = tid; d < D; d += blockDim.x) {
            dot += __bfloat162float(q_row[d]) * __bfloat162float(k_row[d]);
        }
        /* Warp reduce */
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if ((tid & 31u) == 0u) smem[tid >> 5] = dot;
        __syncthreads();
        float total = 0.0f;
        if (tid < 4u) total = smem[tid];
        if (tid < 32u) {
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
            if (tid == 0u) smem[0] = total * scale;
        }
        __syncthreads();
        const float score = smem[0];
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t d = tid + e * blockDim.x;
            if (d < D) acc[e] = acc[e] * alpha + p * __bfloat162float(v_row[d]);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? mtp_fast_rcp_f32(l_sum) : 0.0f;
    __nv_bfloat16* o_row = out + (size_t)h * D;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        const uint32_t d = tid + e * blockDim.x;
        if (d < D) o_row[d] = __float2bfloat16(acc[e] * inv_l);
    }
    if (h == 0u) {
        for (uint32_t d = tid; d < D; d += blockDim.x) {
            k_cache_slot[(size_t)pos * D + d] = k_in[d];
            v_cache_slot[(size_t)pos * D + d] = v_in[d];
        }
    }
}

/* CUDA-Graph-safe dense MTP KV-write + MQA attention reading {sess, kv_start, base_m_pos}
 * from device memory d_mtp_meta[0..2] (with compile-time / launch-time depth_off in 0..2).
 * Also writes idx_k_in -> idx_k_cache[sess, pos, :] on head 0 when indexer is enabled (0 extra launches). */
template <int VECS_PER_LANE>
__global__ void __launch_bounds__(32) mtp_kv_write_and_attn_u4_devpos_kernel(
    const __nv_bfloat16* __restrict__ q_in,        /* [HQ, D] */
    const __nv_bfloat16* __restrict__ k_in,        /* [D] */
    const __nv_bfloat16* __restrict__ v_in,        /* [D] */
    __nv_bfloat16* __restrict__ k_cache,           /* [max_batch, max_ctx, D] */
    __nv_bfloat16* __restrict__ v_cache,           /* [max_batch, max_ctx, D] */
    const __nv_bfloat16* __restrict__ idx_k_in,    /* [idx_dim] or nullptr */
    __nv_bfloat16* __restrict__ idx_k_cache,       /* [max_batch, max_ctx, idx_dim] or nullptr */
    const uint32_t* __restrict__ d_mtp_meta,       /* [0]=sess, [1]=kv_start, [2]=base_m_pos */
    __nv_bfloat16* __restrict__ out,               /* [HQ, D] */
    uint32_t depth_off, uint32_t max_ctx, uint32_t D, uint32_t idx_dim, float scale)
{
    const uint32_t sess     = d_mtp_meta[0];
    const uint32_t kv_start = d_mtp_meta[1];
    const uint32_t pos      = d_mtp_meta[2] + depth_off;
    if (pos >= max_ctx) return;

    const uint32_t h     = blockIdx.x;
    const uint32_t lane  = threadIdx.x;
    const uint32_t vec_d = D >> 3;

    __nv_bfloat16* k_cache_slot = k_cache + (size_t)sess * max_ctx * D;
    __nv_bfloat16* v_cache_slot = v_cache + (size_t)sess * max_ctx * D;

    const uint4* q_vec = reinterpret_cast<const uint4*>(q_in + (size_t)h * D);
    float q_r[VECS_PER_LANE][8];
    float a_r[VECS_PER_LANE][8];
    #pragma unroll
    for (int e = 0; e < VECS_PER_LANE; ++e) {
        const uint32_t vi = lane + (uint32_t)e * 32u;
        if (vi < vec_d) {
            const uint4 q4 = q_vec[vi];
            q_r[e][0] = mtp_bf16x2_lo_f32(q4.x);
            q_r[e][1] = mtp_bf16x2_hi_f32(q4.x);
            q_r[e][2] = mtp_bf16x2_lo_f32(q4.y);
            q_r[e][3] = mtp_bf16x2_hi_f32(q4.y);
            q_r[e][4] = mtp_bf16x2_lo_f32(q4.z);
            q_r[e][5] = mtp_bf16x2_hi_f32(q4.z);
            q_r[e][6] = mtp_bf16x2_lo_f32(q4.w);
            q_r[e][7] = mtp_bf16x2_hi_f32(q4.w);
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) q_r[e][c] = 0.0f;
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) a_r[e][c] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    const uint32_t k_beg  = (kv_start <= pos) ? kv_start : pos;
    const uint32_t n_keys = pos - k_beg + 1u;

    for (uint32_t j = 0u; j < n_keys; ++j) {
        const uint32_t s = k_beg + j;
        const uint4* k_vec = reinterpret_cast<const uint4*>((s == pos) ? k_in : (k_cache_slot + (size_t)s * D));
        const uint4* v_vec = reinterpret_cast<const uint4*>((s == pos) ? v_in : (v_cache_slot + (size_t)s * D));

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < VECS_PER_LANE; ++e) {
            const uint32_t vi = lane + (uint32_t)e * 32u;
            if (vi < vec_d) {
                const uint4 k4 = k_vec[vi];
                dot = fmaf(q_r[e][0], mtp_bf16x2_lo_f32(k4.x), dot);
                dot = fmaf(q_r[e][1], mtp_bf16x2_hi_f32(k4.x), dot);
                dot = fmaf(q_r[e][2], mtp_bf16x2_lo_f32(k4.y), dot);
                dot = fmaf(q_r[e][3], mtp_bf16x2_hi_f32(k4.y), dot);
                dot = fmaf(q_r[e][4], mtp_bf16x2_lo_f32(k4.z), dot);
                dot = fmaf(q_r[e][5], mtp_bf16x2_hi_f32(k4.z), dot);
                dot = fmaf(q_r[e][6], mtp_bf16x2_lo_f32(k4.w), dot);
                dot = fmaf(q_r[e][7], mtp_bf16x2_hi_f32(k4.w), dot);
            }
        }
        const float score = mtp_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        #pragma unroll
        for (int e = 0; e < VECS_PER_LANE; ++e) {
            const uint32_t vi = lane + (uint32_t)e * 32u;
            if (vi < vec_d) {
                const uint4 v4 = v_vec[vi];
                a_r[e][0] = fmaf(p, mtp_bf16x2_lo_f32(v4.x), a_r[e][0] * alpha);
                a_r[e][1] = fmaf(p, mtp_bf16x2_hi_f32(v4.x), a_r[e][1] * alpha);
                a_r[e][2] = fmaf(p, mtp_bf16x2_lo_f32(v4.y), a_r[e][2] * alpha);
                a_r[e][3] = fmaf(p, mtp_bf16x2_hi_f32(v4.y), a_r[e][3] * alpha);
                a_r[e][4] = fmaf(p, mtp_bf16x2_lo_f32(v4.z), a_r[e][4] * alpha);
                a_r[e][5] = fmaf(p, mtp_bf16x2_hi_f32(v4.z), a_r[e][5] * alpha);
                a_r[e][6] = fmaf(p, mtp_bf16x2_lo_f32(v4.w), a_r[e][6] * alpha);
                a_r[e][7] = fmaf(p, mtp_bf16x2_hi_f32(v4.w), a_r[e][7] * alpha);
            }
        }
    }

    const float inv_l = (l_sum > 0.0f) ? mtp_fast_rcp_f32(l_sum) : 0.0f;
    uint4* o_vec = reinterpret_cast<uint4*>(out + (size_t)h * D);
    #pragma unroll
    for (int e = 0; e < VECS_PER_LANE; ++e) {
        const uint32_t vi = lane + (uint32_t)e * 32u;
        if (vi < vec_d) {
            uint4 o4;
            o4.x = mtp_f32x2_to_bf16x2(a_r[e][0] * inv_l, a_r[e][1] * inv_l);
            o4.y = mtp_f32x2_to_bf16x2(a_r[e][2] * inv_l, a_r[e][3] * inv_l);
            o4.z = mtp_f32x2_to_bf16x2(a_r[e][4] * inv_l, a_r[e][5] * inv_l);
            o4.w = mtp_f32x2_to_bf16x2(a_r[e][6] * inv_l, a_r[e][7] * inv_l);
            o_vec[vi] = o4;
        }
    }

    if (h == 0u) {
        const uint4* k_src = reinterpret_cast<const uint4*>(k_in);
        const uint4* v_src = reinterpret_cast<const uint4*>(v_in);
        uint4* k_dst = reinterpret_cast<uint4*>(k_cache_slot + (size_t)pos * D);
        uint4* v_dst = reinterpret_cast<uint4*>(v_cache_slot + (size_t)pos * D);
        #pragma unroll
        for (int e = 0; e < VECS_PER_LANE; ++e) {
            const uint32_t vi = lane + (uint32_t)e * 32u;
            if (vi < vec_d) {
                k_dst[vi] = k_src[vi];
                v_dst[vi] = v_src[vi];
            }
        }
        if (idx_k_in != nullptr && idx_k_cache != nullptr && idx_dim > 0u) {
            __nv_bfloat16* idx_dst = idx_k_cache + ((size_t)sess * max_ctx + pos) * idx_dim;
            if (((idx_dim & 7u) == 0u) && ((((uintptr_t)idx_k_in | (uintptr_t)idx_dst) & 15u) == 0u)) {
                const uint32_t idx_v = idx_dim >> 3;
                const uint4* isrc = reinterpret_cast<const uint4*>(idx_k_in);
                uint4*       idst = reinterpret_cast<uint4*>(idx_dst);
                for (uint32_t vi = lane; vi < idx_v; vi += 32u) {
                    idst[vi] = isrc[vi];
                }
            } else {
                for (uint32_t i = lane; i < idx_dim; i += 32u) {
                    idx_dst[i] = idx_k_in[i];
                }
            }
        }
    }
}

/* Scalar fallback for CUDA-Graph-safe dense MTP KV-write + MQA attention. */
__global__ void mtp_kv_write_and_attn_devpos_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ idx_k_in,
    __nv_bfloat16* __restrict__ idx_k_cache,
    const uint32_t* __restrict__ d_mtp_meta,
    __nv_bfloat16* __restrict__ out,
    uint32_t depth_off, uint32_t max_ctx, uint32_t D, uint32_t idx_dim, float scale)
{
    const uint32_t sess     = d_mtp_meta[0];
    const uint32_t kv_start = d_mtp_meta[1];
    const uint32_t pos      = d_mtp_meta[2] + depth_off;
    if (pos >= max_ctx) return;

    const uint32_t h   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    __nv_bfloat16* k_cache_slot = k_cache + (size_t)sess * max_ctx * D;
    __nv_bfloat16* v_cache_slot = v_cache + (size_t)sess * max_ctx * D;
    const __nv_bfloat16* q_row  = q_in + (size_t)h * D;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    __shared__ float smem[4];

    const uint32_t k_beg  = (kv_start <= pos) ? kv_start : pos;
    const uint32_t n_keys = pos - k_beg + 1u;

    for (uint32_t j = 0u; j < n_keys; ++j) {
        const uint32_t s = k_beg + j;
        const __nv_bfloat16* k_row = (s == pos) ? k_in : (k_cache_slot + (size_t)s * D);
        const __nv_bfloat16* v_row = (s == pos) ? v_in : (v_cache_slot + (size_t)s * D);

        float dot = 0.0f;
        for (uint32_t d = tid; d < D; d += blockDim.x) {
            dot += __bfloat162float(q_row[d]) * __bfloat162float(k_row[d]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if ((tid & 31u) == 0u) smem[tid >> 5] = dot;
        __syncthreads();
        float total = 0.0f;
        if (tid < 4u) total = smem[tid];
        if (tid < 32u) {
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
            if (tid == 0u) smem[0] = total * scale;
        }
        __syncthreads();
        const float score = smem[0];
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t d = tid + e * blockDim.x;
            if (d < D) acc[e] = acc[e] * alpha + p * __bfloat162float(v_row[d]);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? mtp_fast_rcp_f32(l_sum) : 0.0f;
    __nv_bfloat16* o_row = out + (size_t)h * D;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        const uint32_t d = tid + e * blockDim.x;
        if (d < D) o_row[d] = __float2bfloat16(acc[e] * inv_l);
    }
    if (h == 0u) {
        for (uint32_t d = tid; d < D; d += blockDim.x) {
            k_cache_slot[(size_t)pos * D + d] = k_in[d];
            v_cache_slot[(size_t)pos * D + d] = v_in[d];
        }
        if (idx_k_in != nullptr && idx_k_cache != nullptr && idx_dim > 0u) {
            __nv_bfloat16* idx_dst = idx_k_cache + ((size_t)sess * max_ctx + pos) * idx_dim;
            for (uint32_t i = tid; i < idx_dim; i += blockDim.x) {
                idx_dst[i] = idx_k_in[i];
            }
        }
    }
}

/* Device-pointer embedding gather (supports zero-sync multi-depth draft loop). */
__global__ void gather_embed_from_ptr_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ d_tok_ptr,
    __nv_bfloat16* __restrict__ out,
    uint32_t H, uint32_t V)
{
    const int32_t tok_id = *d_tok_ptr;
    const bool valid = (tok_id >= 0 && (uint32_t)tok_id < V);
    if (((H & 7u) == 0u) && ((((uintptr_t)table | (uintptr_t)out) & 15u) == 0u)) {
        const uint32_t vec_h = H >> 3;
        const uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
        if (vi >= vec_h) return;
        uint4* dst = reinterpret_cast<uint4*>(out);
        if (valid) {
            const uint4* src = reinterpret_cast<const uint4*>(table + (size_t)tok_id * H);
            dst[vi] = src[vi];
        } else {
            dst[vi] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        out[i] = valid ? table[(size_t)tok_id * H + i] : __float2bfloat16_rn(0.0f);
    }
}

__global__ void split_qkv_one_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    uint32_t q_dim, uint32_t kv_dim)
{
    const uint32_t total = q_dim + 2u * kv_dim;
    if (((q_dim & 7u) == 0u) && ((kv_dim & 7u) == 0u) &&
        ((((uintptr_t)qkv | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15u) == 0u)) {
        const uint32_t qv = q_dim >> 3;
        const uint32_t kv = kv_dim >> 3;
        const uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
        if (vi >= qv + 2u * kv) return;
        const uint4 val = reinterpret_cast<const uint4*>(qkv)[vi];
        if (vi < qv)            reinterpret_cast<uint4*>(q)[vi] = val;
        else if (vi < qv + kv)  reinterpret_cast<uint4*>(k)[vi - qv] = val;
        else                    reinterpret_cast<uint4*>(v)[vi - qv - kv] = val;
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (i < q_dim)                 q[i] = qkv[i];
    else if (i < q_dim + kv_dim)   k[i - q_dim] = qkv[i];
    else                           v[i - q_dim - kv_dim] = qkv[i];
}

/* Fast in-GPU batched rollback of all GDP layers' FP32 SSM states for slot `sess` from
 * checkpoint `ckpt_idx` (replaces 27.1 MiB CPU D2H/H2D snapshot + 44-layer trunk re-forward!). */
__global__ void mtp_restore_gdp_ssm_kernel(
    const float* __restrict__ d_ssm_ckpts,
    float* const* __restrict__ d_ssm_ptrs,
    uint32_t num_layers,
    uint32_t sess,
    uint32_t ckpt_idx,
    uint32_t ssm_elems)
{
    const uint32_t g = blockIdx.y;
    if (g >= num_layers) return;
    const float* src = d_ssm_ckpts + ((uint64_t)ckpt_idx * num_layers + g) * ssm_elems;
    float*       dst = d_ssm_ptrs[g] + (uint64_t)sess * ssm_elems;
    if (((ssm_elems & 3u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const uint32_t n4 = ssm_elems >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4*       d4 = reinterpret_cast<float4*>(dst);
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < ssm_elems; i += gridDim.x * blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void mtp_restore_gdp_conv_kernel(
    const __nv_bfloat16* __restrict__ d_conv_ckpts,
    __nv_bfloat16* const* __restrict__ d_conv_ptrs,
    uint32_t num_layers,
    uint32_t sess,
    uint32_t ckpt_idx,
    uint32_t conv_elems)
{
    const uint32_t g = blockIdx.y;
    if (g >= num_layers) return;
    const __nv_bfloat16* src = d_conv_ckpts + ((uint64_t)ckpt_idx * num_layers + g) * conv_elems;
    __nv_bfloat16*       dst = d_conv_ptrs[g] + (uint64_t)sess * conv_elems;
    if (((conv_elems & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const uint32_t n8 = conv_elems >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        uint4*       d8 = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
            d8[i] = s8[i];
        }
    } else {
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < conv_elems; i += gridDim.x * blockDim.x) {
            dst[i] = src[i];
        }
    }
}

void mtp_restore_gdp_checkpoint(M5MtpModule* mtp, uint32_t sess, uint32_t ckpt_idx, cudaStream_t st) {
    if (!mtp || mtp->num_gdp_layers == 0u || ckpt_idx >= mtp->gdp_ckpt_max_steps) return;
    if (mtp->d_gdp_ssm_ckpts && mtp->d_gdp_ssm_ptrs && mtp->gdp_ssm_elems > 0u) {
        const uint32_t gx = std::max(1u, std::min((mtp->gdp_ssm_elems + 1023u) / 1024u, 64u));
        mtp_restore_gdp_ssm_kernel<<<dim3(gx, mtp->num_gdp_layers), 256u, 0, st>>>(
            mtp->d_gdp_ssm_ckpts, mtp->d_gdp_ssm_ptrs,
            mtp->num_gdp_layers, sess, ckpt_idx, mtp->gdp_ssm_elems);
    }
    if (mtp->d_gdp_conv_ckpts && mtp->d_gdp_conv_ptrs && mtp->gdp_conv_elems > 0u) {
        const uint32_t gx = std::max(1u, std::min((mtp->gdp_conv_elems + 2047u) / 2048u, 32u));
        mtp_restore_gdp_conv_kernel<<<dim3(gx, mtp->num_gdp_layers), 256u, 0, st>>>(
            mtp->d_gdp_conv_ckpts, mtp->d_gdp_conv_ptrs,
            mtp->num_gdp_layers, sess, ckpt_idx, mtp->gdp_conv_elems);
    }
}

static constexpr uint32_t M5_MTP_TEKKEN_DRAFT_VOCAB = 65536u;
static constexpr uint32_t M5_MTP_BATCH_AR_THRESHOLD = 2u;

static inline float host_philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint64_t x = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)salt * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float mtp_dev_philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint64_t x = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)salt * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

/* Multi-CTA (32 blocks x R rows) vectorized float4 max + argmax per row.
 * Zero CALL.REL, zero spills, works for any V >= 1 (including small synthetic vocabs). */
__global__ void __launch_bounds__(256) mtp_row_max_p1_kernel(
    const float* __restrict__ logits,
    uint32_t V, uint32_t row_stride,
    float* __restrict__ d_blk_max,
    int32_t* __restrict__ d_blk_argmax)
{
    const uint32_t b = blockIdx.x; /* 0..31 */
    const uint32_t r = blockIdx.y; /* 0..R-1 */
    const uint32_t tid = threadIdx.x;

    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t beg   = b * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;

    const float* row = logits + (size_t)r * row_stride;
    float   best_v = -FLT_MAX;
    int32_t best_i = (int32_t)V;

    const bool vec_ok = (((uintptr_t)row & 15u) == 0u) && ((beg & 3u) == 0u);
    if (vec_ok && end >= beg + 4u) {
        const uint32_t end4 = beg + ((end - beg) & ~3u);
        const float4* row4  = reinterpret_cast<const float4*>(row);
        for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
            const float4 f = row4[i4];
            const uint32_t base = i4 << 2;
            if (f.x > best_v || (f.x == best_v && (int32_t)(base + 0u) < best_i)) { best_v = f.x; best_i = (int32_t)(base + 0u); }
            if (f.y > best_v || (f.y == best_v && (int32_t)(base + 1u) < best_i)) { best_v = f.y; best_i = (int32_t)(base + 1u); }
            if (f.z > best_v || (f.z == best_v && (int32_t)(base + 2u) < best_i)) { best_v = f.z; best_i = (int32_t)(base + 2u); }
            if (f.w > best_v || (f.w == best_v && (int32_t)(base + 3u) < best_i)) { best_v = f.w; best_i = (int32_t)(base + 3u); }
        }
        for (uint32_t i = end4 + tid; i < end; i += 256u) {
            const float v = row[i];
            if (v > best_v || (v == best_v && (int32_t)i < best_i)) { best_v = v; best_i = (int32_t)i; }
        }
    } else {
        for (uint32_t i = beg + tid; i < end; i += 256u) {
            const float v = row[i];
            if (v > best_v || (v == best_v && (int32_t)i < best_i)) { best_v = v; best_i = (int32_t)i; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float   mv = s_val[0];
        int32_t mi = s_idx[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_val[w] > mv || (s_val[w] == mv && s_idx[w] < mi)) {
                mv = s_val[w];
                mi = s_idx[w];
            }
        }
        d_blk_max[r * 32u + b]    = mv;
        d_blk_argmax[r * 32u + b] = mi;
    }
}

/* Multi-CTA (32 blocks x R rows) min_p / temperature filtered unnormalized exp weights + block sums.
 * Reads 32-block max from d_blk_max in warp 0 (no separate reduction launch!). */
__global__ void __launch_bounds__(256) mtp_minp_exp_sum_p2_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ d_blk_max,
    const M5SamplingParams* __restrict__ d_sp,
    uint32_t V, uint32_t in_stride, uint32_t out_stride,
    float* __restrict__ probs_out,
    float* __restrict__ d_blk_sum)
{
    const uint32_t b   = blockIdx.x;
    const uint32_t r   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    __shared__ float s_max;
    __shared__ float s_wsum[8];

    if (tid < 32u) {
        float mv = mtp_warp_max(d_blk_max[r * 32u + tid]);
        if (tid == 0u) s_max = mv;
    }
    __syncthreads();

    const M5SamplingParams sp = d_sp[0];
    const float max_logit = s_max;
    const float inv_t     = (sp.temperature > 0.0f) ? mtp_fast_rcp_f32(sp.temperature) : 0.0f;
    const float thr_minp  = (sp.min_p > 0.0f)
        ? (max_logit + sp.temperature * __logf(fminf(sp.min_p, 1.0f)))
        : -FLT_MAX;

    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t beg   = b * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;

    const float* row = logits + (size_t)r * in_stride;
    float*       dst = probs_out + (size_t)r * out_stride;

    float local_sum = 0.0f;
    const bool vec_ok = ((((uintptr_t)row | (uintptr_t)dst) & 15u) == 0u) && ((beg & 3u) == 0u);
    if (vec_ok && end >= beg + 4u) {
        const uint32_t end4 = beg + ((end - beg) & ~3u);
        const float4* row4  = reinterpret_cast<const float4*>(row);
        float4*       dst4  = reinterpret_cast<float4*>(dst);
        for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
            const float4 f = row4[i4];
            float4 o;
            o.x = (f.x >= thr_minp) ? __expf((f.x - max_logit) * inv_t) : 0.0f;
            o.y = (f.y >= thr_minp) ? __expf((f.y - max_logit) * inv_t) : 0.0f;
            o.z = (f.z >= thr_minp) ? __expf((f.z - max_logit) * inv_t) : 0.0f;
            o.w = (f.w >= thr_minp) ? __expf((f.w - max_logit) * inv_t) : 0.0f;
            dst4[i4] = o;
            local_sum += (o.x + o.y) + (o.z + o.w);
        }
        for (uint32_t i = end4 + tid; i < end; i += 256u) {
            const float lv = row[i];
            const float w  = (lv >= thr_minp) ? __expf((lv - max_logit) * inv_t) : 0.0f;
            dst[i] = w;
            local_sum += w;
        }
    } else {
        for (uint32_t i = beg + tid; i < end; i += 256u) {
            const float lv = row[i];
            const float w  = (lv >= thr_minp) ? __expf((lv - max_logit) * inv_t) : 0.0f;
            dst[i] = w;
            local_sum += w;
        }
    }

    local_sum = mtp_warp_sum(local_sum);
    if ((tid & 31u) == 0u) s_wsum[tid >> 5] = local_sum;
    __syncthreads();

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wsum[w];
        d_blk_sum[r * 32u + b] = tot;
    }
}

/* Single-CTA (256 threads) exact inverse-CDF categorical sampler over unnormalized probs_row[V]
 * using precomputed 32-block partial sums. Scans ONLY the winning 1/32nd slice (<= 16 floats/thread!). */
__device__ __forceinline__ int32_t mtp_sample_from_blk_sums_cta(
    const float* __restrict__ probs_row,
    const float* __restrict__ blk_sums,
    uint32_t V,
    float u01,
    int32_t fallback_argmax,
    float* s_bpref,     /* [32] */
    float* s_part,      /* [256] */
    float* s_pref,      /* [256] */
    float* s_total,     /* [1] */
    float* s_win_end,   /* [1] */
    uint32_t* s_win,    /* [1] */
    int32_t* s_chosen)  /* [1] */
{
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        float acc = 0.0f;
        uint32_t last_nz = 0u;
        for (uint32_t b = 0u; b < 32u; ++b) {
            s_bpref[b] = acc;
            const float bs = fmaxf(blk_sums[b], 0.0f);
            if (bs > 0.0f) last_nz = b;
            acc += bs;
        }
        s_total[0] = acc;
        uint32_t win = last_nz;
        if (acc > 0.0f) {
            const float tgt = u01 * acc;
            for (uint32_t b = 0u; b < 32u; ++b) {
                const float bs = fmaxf(blk_sums[b], 0.0f);
                if (bs > 0.0f && s_bpref[b] + bs > tgt) {
                    win = b;
                    break;
                }
            }
        }
        s_win[0]    = win;
        s_chosen[0] = -1;
    }
    __syncthreads();

    const float total = s_total[0];
    if (total <= 0.0f) {
        return fallback_argmax;
    }

    const uint32_t win_b = s_win[0];
    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t b_beg = win_b * chunk;
    const uint32_t b_end = (b_beg + chunk < V) ? (b_beg + chunk) : V;
    const uint32_t b_len = (b_end > b_beg) ? (b_end - b_beg) : 0u;

    const uint32_t sub   = (b_len + 255u) >> 8;
    const uint32_t t_beg = b_beg + tid * sub;
    const uint32_t t_end = (t_beg + sub < b_end) ? (t_beg + sub) : b_end;

    float local_s = 0.0f;
    for (uint32_t i = t_beg; i < t_end; ++i) {
        local_s += fmaxf(probs_row[i], 0.0f);
    }
    s_part[tid] = local_s;
    __syncthreads();

    if (tid == 0u) {
        float acc = s_bpref[win_b];
        for (uint32_t t = 0u; t < 256u; ++t) {
            s_pref[t] = acc;
            acc += s_part[t];
        }
        s_win_end[0] = acc;
    }
    __syncthreads();

    const float target = u01 * total;
    const float my_lo  = s_pref[tid];
    const float my_hi  = (tid + 1u < 256u) ? s_pref[tid + 1u] : s_win_end[0];
    if (t_beg < t_end && local_s > 0.0f && target >= my_lo &&
        (target < my_hi || tid == 255u)) {
        float c = my_lo;
        int32_t pick = -1;
        for (uint32_t i = t_beg; i < t_end; ++i) {
            const float p = fmaxf(probs_row[i], 0.0f);
            if (p <= 0.0f) continue;
            c += p;
            pick = (int32_t)i;
            if (c >= target) break;
        }
        if (pick >= 0) atomicCAS(s_chosen, -1, pick);
    }
    __syncthreads();

    int32_t tok = s_chosen[0];
    if (tok < 0) {
        if (tid == 0u) {
            int32_t fb = fallback_argmax;
            for (int32_t i = (int32_t)b_end - 1; i >= (int32_t)b_beg; --i) {
                if (probs_row[i] > 0.0f) { fb = i; break; }
            }
            s_chosen[0] = fb;
        }
        __syncthreads();
        tok = s_chosen[0];
    }
    return tok;
}

/* Draft step stochastic sample: records invZ + argmax and samples draft token into d_out_tok. */
__global__ void __launch_bounds__(256) mtp_stoch_draft_sample_kernel(
    const float* __restrict__ probs_row,
    const float* __restrict__ d_blk_max,
    const int32_t* __restrict__ d_blk_argmax,
    const float* __restrict__ d_blk_sum,
    const M5SamplingParams* __restrict__ d_sp,
    uint32_t V_draft, uint32_t salt,
    int32_t* __restrict__ d_out_tok,
    float* __restrict__ d_out_invZ,
    int32_t* __restrict__ d_out_argmax)
{
    __shared__ float    s_bpref[32];
    __shared__ float    s_part[256];
    __shared__ float    s_pref[256];
    __shared__ float    s_total;
    __shared__ float    s_win_end;
    __shared__ uint32_t s_win;
    __shared__ int32_t  s_chosen;
    __shared__ int32_t  s_argmax;

    const uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        float   mv = d_blk_max[tid];
        int32_t mi = d_blk_argmax[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (tid == 0u) s_argmax = (mi < (int32_t)V_draft) ? mi : 0;
    }
    __syncthreads();

    const M5SamplingParams sp = d_sp[0];
    const float u01 = mtp_dev_philox_u01(sp.seed, sp.counter, salt);
    const int32_t tok = mtp_sample_from_blk_sums_cta(
        probs_row, d_blk_sum, V_draft, u01, s_argmax,
        s_bpref, s_part, s_pref, &s_total, &s_win_end, &s_win, &s_chosen);

    if (tid == 0u) {
        *d_out_tok    = tok;
        *d_out_invZ   = (s_total > 0.0f) ? mtp_fast_rcp_f32(s_total) : 0.0f;
        *d_out_argmax = s_argmax;
    }
}

/* Single-warp Leviathan et al. exact acceptance check across all d = 0..actual_kd-1 on GPU. */
__global__ void __launch_bounds__(32) mtp_leviathan_accept_kernel(
    uint32_t actual_kd, uint32_t V, uint32_t V_draft,
    const int32_t* __restrict__ d_draft_seq,
    const float* __restrict__ d_target_probs_batch,
    const float* __restrict__ d_draft_probs,
    const float* __restrict__ d_blk_max,
    const int32_t* __restrict__ d_blk_argmax,
    const float* __restrict__ d_blk_sum,
    const float* __restrict__ d_draft_invZ,
    const int32_t* __restrict__ d_draft_argmax,
    const M5SamplingParams* __restrict__ d_sp,
    float* __restrict__ d_target_invZ,
    int32_t* __restrict__ d_target_argmax,
    int32_t* __restrict__ d_stoch_out)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t K    = actual_kd + 1u;

    for (uint32_t k = 0u; k < K; ++k) {
        const float z = mtp_warp_sum(d_blk_sum[k * 32u + lane]);
        float   mv = d_blk_max[k * 32u + lane];
        int32_t mi = d_blk_argmax[k * 32u + lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) {
            d_target_invZ[k]   = (z > 0.0f) ? mtp_fast_rcp_f32(z) : 0.0f;
            d_target_argmax[k] = (mi < (int32_t)V) ? mi : 0;
        }
    }

    if (lane == 0u) {
        const M5SamplingParams sp = d_sp[0];
        uint32_t n_acc = 0u;
        for (uint32_t d = 0u; d < actual_kd; ++d) {
            const int32_t xd = d_draft_seq[1u + d];
            const float inv_zp = d_target_invZ[d];
            const float inv_zq = d_draft_invZ[d];
            float p_x = 0.0f;
            if (inv_zp > 0.0f) {
                if (xd >= 0 && (uint32_t)xd < V) {
                    p_x = d_target_probs_batch[(size_t)d * V + (uint32_t)xd] * inv_zp;
                }
            } else {
                p_x = (xd == d_target_argmax[d]) ? 1.0f : 0.0f;
            }
            float q_x = 0.0f;
            if (inv_zq > 0.0f) {
                if (xd >= 0 && (uint32_t)xd < V_draft) {
                    q_x = d_draft_probs[(size_t)d * V + (uint32_t)xd] * inv_zq;
                }
            } else {
                q_x = (xd == d_draft_argmax[d]) ? 1.0f : 0.0f;
            }

            const float accept_prob = (q_x <= 0.0f)
                ? ((p_x > 0.0f) ? 1.0f : 0.0f)
                : fminf(1.0f, p_x * mtp_fast_rcp_f32(q_x));
            const float u = mtp_dev_philox_u01(sp.seed, sp.counter + d, 0xACCE0000u + d);
            if (u < accept_prob) {
                d_stoch_out[1u + n_acc] = xd;
                ++n_acc;
            } else {
                break;
            }
        }
        d_stoch_out[0] = (int32_t)n_acc;
    }
}

/* Multi-CTA (32 blocks) normalized residual max(0, p_d - q_d) for the first rejected step.
 * Early-exits in ~1 us when all drafts were accepted (n_acc == actual_kd). */
__global__ void __launch_bounds__(256) mtp_leviathan_residual_p1_kernel(
    uint32_t actual_kd, uint32_t V, uint32_t V_draft,
    const int32_t* __restrict__ d_stoch_out,
    const float* __restrict__ d_target_probs_batch,
    const float* __restrict__ d_draft_probs,
    const float* __restrict__ d_target_invZ,
    const float* __restrict__ d_draft_invZ,
    const int32_t* __restrict__ d_target_argmax,
    const int32_t* __restrict__ d_draft_argmax,
    float* __restrict__ d_res_probs,
    float* __restrict__ d_res_blk_sum)
{
    const uint32_t n_acc = (uint32_t)d_stoch_out[0];
    if (n_acc >= actual_kd) return;

    const uint32_t b   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t beg   = b * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;

    const float* p_row = d_target_probs_batch + (size_t)n_acc * V;
    const float* q_row = d_draft_probs        + (size_t)n_acc * V;
    const float  inv_zp = d_target_invZ[n_acc];
    const float  inv_zq = d_draft_invZ[n_acc];
    const int32_t p_am  = d_target_argmax[n_acc];
    const int32_t q_am  = d_draft_argmax[n_acc];

    float local_sum = 0.0f;
    for (uint32_t i = beg + tid; i < end; i += 256u) {
        const float p = (inv_zp > 0.0f) ? (p_row[i] * inv_zp) : (((int32_t)i == p_am) ? 1.0f : 0.0f);
        const float q = (inv_zq > 0.0f)
            ? ((i < V_draft) ? (q_row[i] * inv_zq) : 0.0f)
            : (((int32_t)i == q_am) ? 1.0f : 0.0f);
        const float r = fmaxf(0.0f, p - q);
        d_res_probs[i] = r;
        local_sum += r;
    }

    local_sum = mtp_warp_sum(local_sum);
    __shared__ float s_wsum[8];
    if ((tid & 31u) == 0u) s_wsum[tid >> 5] = local_sum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wsum[w];
        d_res_blk_sum[b] = tot;
    }
}

/* Single-CTA (256 threads) final token sample (corrected residual on rejection, or target bonus on
 * full accept) + seen-mask update for all emitted tokens. */
__global__ void __launch_bounds__(256) mtp_leviathan_sample_final_kernel(
    uint32_t actual_kd, uint32_t V,
    const float* __restrict__ d_target_probs_batch,
    const float* __restrict__ d_res_probs,
    const float* __restrict__ d_blk_sum,
    const float* __restrict__ d_res_blk_sum,
    const int32_t* __restrict__ d_target_argmax,
    const M5SamplingParams* __restrict__ d_sp,
    uint32_t* __restrict__ slot_mask,
    int32_t* __restrict__ d_stoch_out)
{
    __shared__ float    s_bpref[32];
    __shared__ float    s_part[256];
    __shared__ float    s_pref[256];
    __shared__ float    s_total;
    __shared__ float    s_win_end;
    __shared__ uint32_t s_win;
    __shared__ int32_t  s_chosen;
    __shared__ float    s_res_tot;

    const uint32_t tid   = threadIdx.x;
    const uint32_t n_acc = (uint32_t)d_stoch_out[0];
    const M5SamplingParams sp = d_sp[0];

    bool use_residual = false;
    if (n_acc < actual_kd) {
        if (tid < 32u) {
            const float rt = mtp_warp_sum(d_res_blk_sum[tid]);
            if (tid == 0u) s_res_tot = rt;
        }
        __syncthreads();
        use_residual = (s_res_tot > 1e-12f);
    }

    const float* probs_src = use_residual
        ? d_res_probs
        : (d_target_probs_batch + (size_t)n_acc * V);
    const float* blks_src  = use_residual
        ? d_res_blk_sum
        : (d_blk_sum + (size_t)n_acc * 32u);
    const uint32_t salt    = (n_acc < actual_kd)
        ? (0x2E510000u + n_acc)
        : (0xB0405000u + actual_kd);
    const float u01 = mtp_dev_philox_u01(sp.seed, sp.counter + n_acc, salt);
    const int32_t final_tok = mtp_sample_from_blk_sums_cta(
        probs_src, blks_src, V, u01, d_target_argmax[n_acc],
        s_bpref, s_part, s_pref, &s_total, &s_win_end, &s_win, &s_chosen);

    if (tid == 0u) {
        d_stoch_out[1u + n_acc] = final_tok;
        if (slot_mask != nullptr) {
            const uint32_t total_emit = n_acc + 1u;
            for (uint32_t i = 0u; i < total_emit; ++i) {
                const int32_t tok = d_stoch_out[1u + i];
                if (tok >= 0 && (uint32_t)tok < V) {
                    slot_mask[(uint32_t)tok >> 5] |= (1u << ((uint32_t)tok & 31u));
                }
            }
        }
    }
}

/* Execute 1 MTP draft step for slot `sess`, reading hidden `d_h_in` and device token `*d_tok_in`,
 * writing next hidden state to `d_h_out` and draft logits [0..v_draft-1] to `mtp->d_draft_logits`. */
bool mtp_step_one_logits(M5MtpModule* mtp, M5Engine* eng, uint32_t sess,
                         const int32_t* d_tok_in, const __nv_bfloat16* d_h_in, uint32_t pos,
                         __nv_bfloat16* d_h_out, uint32_t v_draft) {
    if (pos >= mtp->max_ctx) return false;
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = mtp->hidden_size;
    const uint32_t D = mtp->head_dim;
    const uint32_t q_dim = mtp->num_heads * D;
    cudaStream_t st = eng->stream;

    /* 1. Embed *d_tok_in -> enorm(e) || hnorm(h_prev) -> eh_proj */
    const bool emb_u4 = ((H & 7u) == 0u) && ((((uintptr_t)eng->embed_tokens | (uintptr_t)mtp->d_tok_emb) & 15u) == 0u);
    const uint32_t emb_threads = emb_u4 ? (H >> 3) : H;
    gather_embed_from_ptr_kernel<<<(emb_threads + 255u) / 256u, 256u, 0, st>>>(
        eng->embed_tokens, d_tok_in, mtp->d_tok_emb, H, mtp->vocab_size);
    launch_mtp_enorm_hnorm_concat(mtp->d_tok_emb, d_h_in, mtp->enorm_w, mtp->hnorm_w, mtp->d_eh_2h, 1u, H, mtp->rms_eps, st);
    launch_linear_bf16(mtp->d_eh_2h, mtp->eh_proj, mtp->d_h, 1u, false, st);

    /* 2. Shortcut MoE pre-attention norm (if enabled) */
    if (!mtp->disable_shortcut) {
        launch_rmsnorm_bf16(mtp->d_h, mtp->shortcut_input_ln_w, mtp->d_routed_in, 1u, H, mtp->rms_eps, st);
    }

    /* 3. Single-layer NoPE MQA Attention (+ optional 4-head DSA Lightning Indexer) with plain residual */
    launch_rmsnorm_bf16(mtp->d_h, mtp->input_ln_w, mtp->d_x_norm, 1u, H, mtp->rms_eps, st);
    if (mtp->fused_qkv) {
        launch_linear_bf16(mtp->d_x_norm, mtp->qkv_proj, mtp->d_qkv_buf, 1u, false, st);
        const bool qkv_u4 = ((q_dim & 7u) == 0u) && ((D & 7u) == 0u) &&
                            ((((uintptr_t)mtp->d_qkv_buf | (uintptr_t)mtp->d_q |
                               (uintptr_t)mtp->d_k | (uintptr_t)mtp->d_v) & 15u) == 0u);
        const uint32_t qkv_items = qkv_u4 ? ((q_dim + 2u * D) >> 3) : (q_dim + 2u * D);
        split_qkv_one_kernel<<<(qkv_items + 255u) / 256u, 256u, 0, st>>>(
            mtp->d_qkv_buf, mtp->d_q, mtp->d_k, mtp->d_v, q_dim, D);
    } else {
        launch_linear_bf16(mtp->d_x_norm, mtp->q_proj, mtp->d_q, 1u, false, st);
        launch_linear_bf16(mtp->d_x_norm, mtp->k_proj, mtp->d_k, 1u, false, st);
        launch_linear_bf16(mtp->d_x_norm, mtp->v_proj, mtp->d_v, 1u, false, st);
    }

    if (mtp->slot_kv_start[sess] == UINT32_MAX || pos < mtp->slot_kv_start[sess]) {
        mtp->slot_kv_start[sess] = pos;
    }
    const uint32_t kv_start = mtp->slot_kv_start[sess];
    const uint32_t valid_kv_len = pos - kv_start + 1u;

    const bool sdsa_enabled = (mtp->idx_topk > 0u && c.index_topk > 0u && !eng->opts.disable_sdsa);
    const bool use_indexer  = (sdsa_enabled && mtp->has_indexer && mtp->idx_k_cache != nullptr);
    const bool run_sparse   = (use_indexer && valid_kv_len > mtp->idx_topk);

    if (use_indexer) {
        const uint32_t idx_dim = mtp->idx_head_dim;
        __nv_bfloat16* idx_k_slot = mtp->idx_k_cache + (size_t)sess * mtp->max_ctx * idx_dim;
        __nv_bfloat16* idx_k_pos  = idx_k_slot + (size_t)pos * idx_dim;

        /* Always update idx_k_cache at pos so transitioning past index_topk (2048) is seamless */
        if (mtp->idx_multi_head && mtp->idx_k_norm_w) {
            launch_linear_bf16(mtp->d_x_norm, mtp->idx_k_proj, mtp->d_idx_k, 1u, false, st);
            launch_layernorm_bf16(mtp->d_idx_k, mtp->idx_k_norm_w, mtp->idx_k_norm_b,
                                  idx_k_pos, 1u, idx_dim, mtp->idx_norm_eps, st);
        } else {
            launch_linear_bf16(mtp->d_x_norm, mtp->idx_k_proj, idx_k_pos, 1u, false, st);
        }

        if (run_sparse) {
            const __nv_bfloat16* q_in = mtp->d_x_norm;
            if (mtp->idx_multi_head && mtp->idx_q_norm_w) {
                launch_layernorm_bf16(mtp->d_x_norm, mtp->idx_q_norm_w, mtp->idx_q_norm_b,
                                      mtp->d_idx_q_in, 1u, H, mtp->idx_norm_eps, st);
                q_in = mtp->d_idx_q_in;
            }
            launch_linear_bf16(q_in, mtp->idx_q_proj, mtp->d_idx_q, 1u, false, st);
            if (mtp->idx_multi_head) {
                launch_linear_bf16(mtp->d_x_norm, mtp->idx_w_proj, mtp->d_idx_w, 1u, false, st);
            }
            const uint32_t ctx_len = pos + 1u;
            mtp_dsa_score_kernel<<<(ctx_len + 3u) / 4u, 128u, 0, st>>>(
                mtp->d_idx_q, idx_k_slot,
                mtp->idx_multi_head ? mtp->d_idx_w : nullptr,
                kv_start, ctx_len, mtp->idx_n_heads, idx_dim, mtp->d_idx_scores);
            mtp_dsa_select_topk_kernel<<<1u, 256u, 0, st>>>(
                mtp->d_idx_scores, ctx_len, mtp->idx_topk,
                mtp->d_idx_topk, mtp->d_idx_valid);
        }
    }

    __nv_bfloat16* k_slot = mtp->k_cache + (size_t)sess * mtp->max_ctx * D;
    __nv_bfloat16* v_slot = mtp->v_cache + (size_t)sess * mtp->max_ctx * D;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const bool attn_u4 = ((D & 7u) == 0u) && (D <= 512u) &&
                         ((((uintptr_t)mtp->d_q | (uintptr_t)mtp->d_k | (uintptr_t)mtp->d_v |
                            (uintptr_t)k_slot | (uintptr_t)v_slot | (uintptr_t)mtp->d_attn_tmp) & 15u) == 0u);
    if (attn_u4 && D <= 256u) {
        mtp_kv_write_and_attn_u4_kernel<1><<<mtp->num_heads, 32u, 0, st>>>(
            mtp->d_q, mtp->d_k, mtp->d_v, k_slot, v_slot,
            run_sparse ? mtp->d_idx_topk : nullptr,
            run_sparse ? mtp->d_idx_valid : nullptr,
            mtp->d_attn_tmp, kv_start, pos, D, attn_scale);
    } else if (attn_u4) {
        mtp_kv_write_and_attn_u4_kernel<2><<<mtp->num_heads, 32u, 0, st>>>(
            mtp->d_q, mtp->d_k, mtp->d_v, k_slot, v_slot,
            run_sparse ? mtp->d_idx_topk : nullptr,
            run_sparse ? mtp->d_idx_valid : nullptr,
            mtp->d_attn_tmp, kv_start, pos, D, attn_scale);
    } else {
        mtp_kv_write_and_attn_kernel<<<mtp->num_heads, 128u, 0, st>>>(
            mtp->d_q, mtp->d_k, mtp->d_v, k_slot, v_slot,
            run_sparse ? mtp->d_idx_topk : nullptr,
            run_sparse ? mtp->d_idx_valid : nullptr,
            mtp->d_attn_tmp, kv_start, pos, D, attn_scale);
    }
    launch_linear_bf16(mtp->d_attn_tmp, mtp->o_proj, mtp->d_attn_out, 1u, false, st);
    launch_add_bf16(mtp->d_h, mtp->d_attn_out, H, st);

    /* 4. Latent MoE + Shared Experts with plain residual */
    launch_rmsnorm_bf16(mtp->d_h, mtp->pre_moe_ln_w, mtp->d_shared_in, 1u, H, mtp->rms_eps, st);
    const __nv_bfloat16* routed_in = mtp->disable_shortcut ? mtp->d_shared_in : mtp->d_routed_in;

    launch_m5_moe_router(routed_in, mtp->gate_w_bf16, mtp->gate_w_fp32, mtp->e_score_bias,
                         mtp->d_topk_ids, mtp->d_topk_w, 1u, H,
                         c.n_routed_experts, c.num_experts_per_tok,
                         c.routed_scaling_factor, c.router_bias_space, st);
    launch_linear_bf16(routed_in, mtp->fc1_latent_proj, mtp->d_lat_in, 1u, false, st);
    launch_m5_routed_experts(mtp->d_lat_in, mtp->experts, mtp->d_topk_ids, mtp->d_topk_w,
                             mtp->d_lat_out, mtp->d_moe_mid, mtp->d_moe_acc,
                             1u, c.num_experts_per_tok, mtp->act_clamp, st);
    if (c.moe_use_norm_before_up && mtp->fc2_norm_w) {
        launch_rmsnorm_bf16(mtp->d_lat_out, mtp->fc2_norm_w, mtp->d_lat_out, 1u, c.moe_latent_size, mtp->rms_eps, st);
    }
    launch_linear_bf16(mtp->d_lat_out, mtp->fc2_latent_proj, mtp->d_moe_out, 1u, false, st);

    launch_linear_bf16(mtp->d_shared_in, mtp->shared_up_proj, mtp->d_moe_mid, 1u, false, st);
    launch_clamped_relu2_inplace(mtp->d_moe_mid, c.shared_intermediate_size, mtp->act_clamp, st);
    launch_linear_bf16(mtp->d_moe_mid, mtp->shared_down_proj, mtp->d_moe_out, 1u, /*accumulate=*/true, st);

    if (c.moe_shortcut_post_norm && mtp->shortcut_post_norm_w) {
        launch_rmsnorm_bf16(mtp->d_moe_out, mtp->shortcut_post_norm_w, mtp->d_moe_out, 1u, H, mtp->rms_eps, st);
    }
    launch_add_bf16(mtp->d_h, mtp->d_moe_out, H, st);

    /* 5. Final layernorm + shared LM head (64K Tekken shortlist when V > 65536; 100% lossless
     * because the target verify pass evaluates all V rows). */
    launch_rmsnorm_bf16(mtp->d_h, mtp->final_ln_w, d_h_out, 1u, H, mtp->rms_eps, st);
    M5LinearWeight lm_draft = eng->lm_head;
    lm_draft.rows = std::min(v_draft, lm_draft.rows);
    launch_lm_head_fp32(d_h_out, lm_draft, mtp->d_draft_logits, 1u, st);
    return true;
}

/* Enqueue ALL kd in {1, 2, 3} repeated dense MTP draft steps inside ONE CUDA Graph.
 * Supports BOTH greedy (stochastic == false) and min_p/temperature stochastic (stochastic == true)!
 * Overlaps Shortcut MoE routed experts on moe_st concurrently with MTP Attention + pre_moe_ln on st! */
void enqueue_mtp_draft_graph_body(M5MtpModule* mtp, M5Engine* eng, uint32_t kd, uint32_t v_draft,
                                  bool stochastic,
                                  cudaStream_t st, cudaStream_t moe_st,
                                  cudaEvent_t ev_fork, cudaEvent_t ev_join) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = mtp->hidden_size;
    const uint32_t D = mtp->head_dim;
    const uint32_t q_dim = mtp->num_heads * D;
    const bool allow_fork = (!mtp->disable_shortcut && moe_st != nullptr && ev_fork != nullptr && ev_join != nullptr);
    const bool sdsa_enabled = (mtp->idx_topk > 0u && c.index_topk > 0u && !eng->opts.disable_sdsa);
    const bool use_indexer  = (sdsa_enabled && mtp->has_indexer && mtp->idx_k_cache != nullptr);
    const bool emb_u4 = ((H & 7u) == 0u) &&
                        ((((uintptr_t)eng->embed_tokens | (uintptr_t)mtp->d_tok_emb) & 15u) == 0u);
    const uint32_t emb_threads = emb_u4 ? (H >> 3) : H;
    const bool attn_u4 = ((D & 7u) == 0u) && (D <= 512u) &&
                         ((((uintptr_t)mtp->d_q | (uintptr_t)mtp->d_k | (uintptr_t)mtp->d_v |
                            (uintptr_t)mtp->k_cache | (uintptr_t)mtp->v_cache |
                            (uintptr_t)mtp->d_attn_tmp) & 15u) == 0u);
    const float attn_scale = 1.0f / std::sqrt((float)D);
    M5LinearWeight lm_draft = eng->lm_head;
    lm_draft.rows = std::min(v_draft, lm_draft.rows);

    for (uint32_t d = 0u; d < kd; ++d) {
        const int32_t* d_tok_in = mtp->d_draft_seq + d;
        const __nv_bfloat16* d_h_in = (d == 0u)
            ? mtp->d_h_seed
            : (((d & 1u) == 1u) ? mtp->d_h_out : mtp->d_h_alt);
        __nv_bfloat16* d_h_out = ((d & 1u) == 0u) ? mtp->d_h_out : mtp->d_h_alt;

        /* 1. Embed *d_tok_in -> enorm(e) || hnorm(h_prev) -> eh_proj */
        gather_embed_from_ptr_kernel<<<(emb_threads + 255u) / 256u, 256u, 0, st>>>(
            eng->embed_tokens, d_tok_in, mtp->d_tok_emb, H, mtp->vocab_size);
        launch_mtp_enorm_hnorm_concat(mtp->d_tok_emb, d_h_in, mtp->enorm_w, mtp->hnorm_w,
                                      mtp->d_eh_2h, 1u, H, mtp->rms_eps, st);
        launch_linear_bf16(mtp->d_eh_2h, mtp->eh_proj, mtp->d_h, 1u, false, st);

        /* 2. Shortcut MoE pre-attention norm + Fork Routed MoE onto moe_st */
        if (!mtp->disable_shortcut) {
            launch_rmsnorm_bf16(mtp->d_h, mtp->shortcut_input_ln_w, mtp->d_routed_in, 1u, H, mtp->rms_eps, st);
            if (allow_fork) {
                cudaEventRecord(ev_fork, st);
                cudaStreamWaitEvent(moe_st, ev_fork, 0);
                launch_m5_moe_router(mtp->d_routed_in, mtp->gate_w_bf16, mtp->gate_w_fp32, mtp->e_score_bias,
                                     mtp->d_topk_ids, mtp->d_topk_w, 1u, H,
                                     c.n_routed_experts, c.num_experts_per_tok,
                                     c.routed_scaling_factor, c.router_bias_space, moe_st);
                launch_linear_bf16(mtp->d_routed_in, mtp->fc1_latent_proj, mtp->d_lat_in, 1u, false, moe_st);
                launch_m5_routed_experts(mtp->d_lat_in, mtp->experts, mtp->d_topk_ids, mtp->d_topk_w,
                                         mtp->d_lat_out, mtp->d_moe_mid, mtp->d_moe_acc,
                                         1u, c.num_experts_per_tok, mtp->act_clamp, moe_st);
                if (c.moe_use_norm_before_up && mtp->fc2_norm_w) {
                    launch_rmsnorm_bf16(mtp->d_lat_out, mtp->fc2_norm_w, mtp->d_lat_out,
                                        1u, c.moe_latent_size, mtp->rms_eps, moe_st);
                }
                launch_linear_bf16(mtp->d_lat_out, mtp->fc2_latent_proj, mtp->d_moe_out, 1u, false, moe_st);
            }
        }

        /* 3. Single-layer dense NoPE MQA Attention (+ idx_k cache update) reading device d_mtp_meta */
        launch_rmsnorm_bf16(mtp->d_h, mtp->input_ln_w, mtp->d_x_norm, 1u, H, mtp->rms_eps, st);
        if (mtp->fused_qkv) {
            launch_linear_bf16(mtp->d_x_norm, mtp->qkv_proj, mtp->d_qkv_buf, 1u, false, st);
            const bool qkv_u4 = ((q_dim & 7u) == 0u) && ((D & 7u) == 0u) &&
                                ((((uintptr_t)mtp->d_qkv_buf | (uintptr_t)mtp->d_q |
                                   (uintptr_t)mtp->d_k | (uintptr_t)mtp->d_v) & 15u) == 0u);
            const uint32_t qkv_items = qkv_u4 ? ((q_dim + 2u * D) >> 3) : (q_dim + 2u * D);
            split_qkv_one_kernel<<<(qkv_items + 255u) / 256u, 256u, 0, st>>>(
                mtp->d_qkv_buf, mtp->d_q, mtp->d_k, mtp->d_v, q_dim, D);
        } else {
            launch_linear_bf16(mtp->d_x_norm, mtp->q_proj, mtp->d_q, 1u, false, st);
            launch_linear_bf16(mtp->d_x_norm, mtp->k_proj, mtp->d_k, 1u, false, st);
            launch_linear_bf16(mtp->d_x_norm, mtp->v_proj, mtp->d_v, 1u, false, st);
        }
        if (use_indexer) {
            launch_linear_bf16(mtp->d_x_norm, mtp->idx_k_proj, mtp->d_idx_k, 1u, false, st);
            if (mtp->idx_multi_head && mtp->idx_k_norm_w) {
                launch_layernorm_bf16(mtp->d_idx_k, mtp->idx_k_norm_w, mtp->idx_k_norm_b,
                                      mtp->d_idx_k, 1u, mtp->idx_head_dim, mtp->idx_norm_eps, st);
            }
        }
        if (attn_u4 && D <= 256u) {
            mtp_kv_write_and_attn_u4_devpos_kernel<1><<<mtp->num_heads, 32u, 0, st>>>(
                mtp->d_q, mtp->d_k, mtp->d_v, mtp->k_cache, mtp->v_cache,
                use_indexer ? mtp->d_idx_k : nullptr,
                use_indexer ? mtp->idx_k_cache : nullptr,
                mtp->d_mtp_meta, mtp->d_attn_tmp,
                d, mtp->max_ctx, D, mtp->idx_head_dim, attn_scale);
        } else if (attn_u4) {
            mtp_kv_write_and_attn_u4_devpos_kernel<2><<<mtp->num_heads, 32u, 0, st>>>(
                mtp->d_q, mtp->d_k, mtp->d_v, mtp->k_cache, mtp->v_cache,
                use_indexer ? mtp->d_idx_k : nullptr,
                use_indexer ? mtp->idx_k_cache : nullptr,
                mtp->d_mtp_meta, mtp->d_attn_tmp,
                d, mtp->max_ctx, D, mtp->idx_head_dim, attn_scale);
        } else {
            mtp_kv_write_and_attn_devpos_kernel<<<mtp->num_heads, 128u, 0, st>>>(
                mtp->d_q, mtp->d_k, mtp->d_v, mtp->k_cache, mtp->v_cache,
                use_indexer ? mtp->d_idx_k : nullptr,
                use_indexer ? mtp->idx_k_cache : nullptr,
                mtp->d_mtp_meta, mtp->d_attn_tmp,
                d, mtp->max_ctx, D, mtp->idx_head_dim, attn_scale);
        }
        launch_linear_bf16(mtp->d_attn_tmp, mtp->o_proj, mtp->d_attn_out, 1u, false, st);
        launch_add_bf16(mtp->d_h, mtp->d_attn_out, H, st);

        /* 4. Pre-MoE norm + Join Routed MoE + Shared Experts */
        launch_rmsnorm_bf16(mtp->d_h, mtp->pre_moe_ln_w, mtp->d_shared_in, 1u, H, mtp->rms_eps, st);
        if (allow_fork) {
            cudaEventRecord(ev_join, moe_st);
            cudaStreamWaitEvent(st, ev_join, 0);
        } else {
            const __nv_bfloat16* routed_in = mtp->disable_shortcut ? mtp->d_shared_in : mtp->d_routed_in;
            launch_m5_moe_router(routed_in, mtp->gate_w_bf16, mtp->gate_w_fp32, mtp->e_score_bias,
                                 mtp->d_topk_ids, mtp->d_topk_w, 1u, H,
                                 c.n_routed_experts, c.num_experts_per_tok,
                                 c.routed_scaling_factor, c.router_bias_space, st);
            launch_linear_bf16(routed_in, mtp->fc1_latent_proj, mtp->d_lat_in, 1u, false, st);
            launch_m5_routed_experts(mtp->d_lat_in, mtp->experts, mtp->d_topk_ids, mtp->d_topk_w,
                                     mtp->d_lat_out, mtp->d_moe_mid, mtp->d_moe_acc,
                                     1u, c.num_experts_per_tok, mtp->act_clamp, st);
            if (c.moe_use_norm_before_up && mtp->fc2_norm_w) {
                launch_rmsnorm_bf16(mtp->d_lat_out, mtp->fc2_norm_w, mtp->d_lat_out,
                                    1u, c.moe_latent_size, mtp->rms_eps, st);
            }
            launch_linear_bf16(mtp->d_lat_out, mtp->fc2_latent_proj, mtp->d_moe_out, 1u, false, st);
        }

        launch_linear_bf16(mtp->d_shared_in, mtp->shared_up_proj, mtp->d_moe_mid, 1u, false, st);
        launch_clamped_relu2_inplace(mtp->d_moe_mid, c.shared_intermediate_size, mtp->act_clamp, st);
        launch_linear_bf16(mtp->d_moe_mid, mtp->shared_down_proj, mtp->d_moe_out, 1u, /*accumulate=*/true, st);

        if (c.moe_shortcut_post_norm && mtp->shortcut_post_norm_w) {
            launch_rmsnorm_bf16(mtp->d_moe_out, mtp->shortcut_post_norm_w, mtp->d_moe_out, 1u, H, mtp->rms_eps, st);
        }
        launch_add_bf16(mtp->d_h, mtp->d_moe_out, H, st);

        /* 5. Final layernorm + shortlist LM head + greedy OR multi-CTA stochastic draft sample */
        launch_rmsnorm_bf16(mtp->d_h, mtp->final_ln_w, d_h_out, 1u, H, mtp->rms_eps, st);
        launch_lm_head_fp32(d_h_out, lm_draft, mtp->d_draft_logits, 1u, st);
        if (!stochastic) {
            launch_sample_tokens(mtp->d_draft_logits, 1u, lm_draft.rows, mtp->d_greedy_sp,
                                 mtp->d_draft_seq + 1u + d, st);
        } else {
            const uint32_t vd = lm_draft.rows;
            float* q_row = mtp->d_draft_probs + (size_t)d * mtp->vocab_size;
            mtp_row_max_p1_kernel<<<dim3(M5MtpModule::STOCH_GRID, 1u), 256u, 0, st>>>(
                mtp->d_draft_logits, vd, vd, mtp->d_blk_max, mtp->d_blk_argmax);
            mtp_minp_exp_sum_p2_kernel<<<dim3(M5MtpModule::STOCH_GRID, 1u), 256u, 0, st>>>(
                mtp->d_draft_logits, mtp->d_blk_max, mtp->d_draft_sps + d,
                vd, vd, mtp->vocab_size, q_row, mtp->d_blk_sum);
            mtp_stoch_draft_sample_kernel<<<1u, 256u, 0, st>>>(
                q_row, mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_blk_sum,
                mtp->d_draft_sps + d, vd, 0x51A7u + d,
                mtp->d_draft_seq + 1u + d, mtp->d_draft_invZ + d, mtp->d_draft_argmax + d);
        }
    }
}

bool ensure_mtp_draft_graph(M5Engine* eng, M5MtpModule* mtp, uint32_t kd, bool stochastic) {
    if (!eng || !mtp || !mtp->ready || !eng->opts.use_cuda_graph || kd == 0u || kd > 3u) return false;
    M5DecodeGraphSlot& slot = stochastic ? mtp->stoch_draft_graphs[kd] : mtp->draft_graphs[kd];
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!mtp->d_h_seed || !mtp->d_mtp_meta || !mtp->h_mtp_meta || !mtp->h_draft_seq ||
        !m5_engine_ensure_graph_resources(eng)) {
        slot.failed = true;
        return false;
    }
    if (stochastic && (!mtp->d_draft_probs || !mtp->d_blk_max || !mtp->d_blk_argmax ||
                       !mtp->d_blk_sum || !mtp->d_draft_invZ || !mtp->d_draft_argmax ||
                       !mtp->h_draft_sps)) {
        slot.failed = true;
        return false;
    }

    const uint32_t V = mtp->vocab_size;
    const uint32_t V_draft = (V > M5_MTP_TEKKEN_DRAFT_VOCAB) ? M5_MTP_TEKKEN_DRAFT_VOCAB : V;

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    enqueue_mtp_draft_graph_body(mtp, eng, kd, V_draft, stochastic, cap_st,
                                 eng->decode_graphs.moe_stream,
                                 eng->decode_graphs.ev_fork,
                                 eng->decode_graphs.ev_join);

    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    if (ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_mtp] %s Draft CUDA Graph capture failed for kd=%u; using eager fallback\n",
                     stochastic ? "Stochastic" : "Greedy", kd);
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    if (ie != cudaSuccess || !slot.exec) {
        cudaGraphDestroy(slot.graph);
        slot.graph  = nullptr;
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_mtp] %s Draft CUDA Graph instantiate failed for kd=%u; using eager fallback\n",
                     stochastic ? "Stochastic" : "Greedy", kd);
        return false;
    }

    if (eng->stream) {
        (void)cudaGraphUpload(slot.exec, eng->stream);
    }
    if (!eng->decode_graphs.in_warmup) {
        eng->lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
    }
    return true;
}

/* Transactional single-slot speculative verify & commit (reused by both slot0 and batch).
 * Supports BOTH exact greedy acceptance AND lossless Leviathan et al. stochastic rejection
 * sampling (temperature, top_k, top_p, min_p, presence_penalty). */
bool run_slot_spec_transactional(M5Engine* eng, M5MtpModule* mtp,
                                 uint32_t sess, int32_t cur_tok,
                                 uint32_t max_emit, uint32_t req_kd, bool allow_mtp,
                                 int32_t* out_tokens, uint32_t& out_count,
                                 uint64_t& drafted_cnt, uint64_t& accepted_cnt,
                                 const M5SamplingParams* sampling) {
    out_count = 0u;
    if (max_emit == 0u || sess >= eng->opts.max_batch) return false;

    const M5SamplingParams sp_in = sampling ? *sampling : M5SamplingParams{};
    const bool is_greedy = (sp_in.temperature <= 0.0f || sp_in.top_k == 1u);
    if (max_emit == 1u) {
        int32_t tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &sess, &cur_tok, sampling, &tok)) return false;
        out_tokens[0] = tok;
        out_count = 1u;
        return true;
    }

    const uint32_t pre_pos = eng->sess_pos[sess];
    uint32_t kd = (req_kd > 0u) ? std::min(req_kd, mtp->max_depth) : mtp->max_depth;
    if (mtp->adaptive && req_kd == 0u) {
        const float ema = mtp->accept_ema[sess];
        if (ema < 0.15f)      kd = 1u;
        else if (ema < 0.30f) kd = std::min(2u, mtp->max_depth);
    }
    kd = std::min(kd, max_emit - 1u);
    if (pre_pos + 1u + kd > eng->opts.max_ctx) {
        kd = (pre_pos + 1u < eng->opts.max_ctx) ? (eng->opts.max_ctx - pre_pos - 1u) : 0u;
    }
    if (kd == 0u) {
        int32_t tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &sess, &cur_tok, sampling, &tok)) return false;
        out_tokens[0] = tok;
        out_count = 1u;
        return true;
    }

    cudaStream_t st = eng->stream;
    uint32_t* slot_mask = (eng->d_seen_mask && eng->seen_mask_words > 0u)
                              ? (eng->d_seen_mask + (size_t)sess * eng->seen_mask_words)
                              : nullptr;
    if (slot_mask && sp_in.presence_reset) {
        cudaMemsetAsync(slot_mask, 0, eng->seen_mask_words * sizeof(uint32_t), st);
    }

    /* 1. Generate kd draft tokens (SuffixIndex fast-path or zero-sync repeated single-block MTP) */
    int32_t verify_seq[8]{};
    verify_seq[0] = cur_tok;
    uint32_t actual_kd = 0u;
    const uint32_t V = mtp->vocab_size;
    const uint32_t V_draft = (V > M5_MTP_TEKKEN_DRAFT_VOCAB) ? M5_MTP_TEKKEN_DRAFT_VOCAB : V;

    bool used_suffix = false;
    if (eng->opts.use_suffix && !allow_mtp) {
        const auto m = eng->suffix_indices[sess].lookup((int)kd);
        if (m.count > 0) {
            actual_kd = (uint32_t)std::min((int)kd, m.count);
            for (uint32_t i = 0u; i < actual_kd; ++i) verify_seq[1u + i] = m.tokens[i];
            used_suffix = true;
            /* For stochastic verification against a deterministic suffix draft, q_d is a point mass. */
            if (!is_greedy && mtp->d_draft_probs) {
                cudaMemsetAsync(mtp->d_draft_probs, 0, (size_t)actual_kd * V * sizeof(float), st);
                const float one = 1.0f;
                for (uint32_t d = 0u; d < actual_kd; ++d) {
                    if (verify_seq[1u + d] >= 0 && (uint32_t)verify_seq[1u + d] < V) {
                        cudaMemcpyAsync(mtp->d_draft_probs + (size_t)d * V + verify_seq[1u + d],
                                        &one, sizeof(float), cudaMemcpyHostToDevice, st);
                    }
                }
            }
        }
    }

    bool draft_on_device_unsynced = false;
    bool used_fast_stoch_draft    = false;
    const bool is_minp_only_stoch =
        !is_greedy &&
        (sp_in.presence_penalty == 0.0f) &&
        !(sp_in.top_k > 1u && sp_in.top_k < V) &&
        !(sp_in.top_p > 0.0f && sp_in.top_p < 1.0f) &&
        (mtp->d_target_probs_batch != nullptr) &&
        (mtp->d_blk_max != nullptr) &&
        (mtp->d_stoch_out != nullptr) &&
        (mtp->h_stoch_out != nullptr) &&
        (mtp->h_draft_sps != nullptr);

    if (!used_suffix && allow_mtp) {
        const uint32_t H = mtp->hidden_size;
        uint32_t m_pos = mtp->slot_pos[sess];

        /* Check if Fork-Join MTP draft CUDA Graph applies (BOTH greedy AND min_p/temp stochastic!) */
        uint32_t eff_kv_start = mtp->slot_kv_start[sess];
        if (eff_kv_start == UINT32_MAX || m_pos < eff_kv_start) eff_kv_start = m_pos;
        const bool sdsa_enabled = (mtp->idx_topk > 0u && eng->cfg.index_topk > 0u && !eng->opts.disable_sdsa);
        const bool use_indexer  = (sdsa_enabled && mtp->has_indexer && mtp->idx_k_cache != nullptr);
        const uint32_t max_valid_kv_len = (m_pos + kd - 1u) - eff_kv_start + 1u;
        const bool dense_graph_ok =
            eng->opts.use_cuda_graph &&
            (kd >= 1u && kd <= 3u) &&
            (m_pos + kd <= mtp->max_ctx) &&
            (!use_indexer || (max_valid_kv_len <= mtp->idx_topk));
        const bool can_greedy_graph = dense_graph_ok && is_greedy && (sp_in.presence_penalty == 0.0f);
        const bool can_stoch_graph  = dense_graph_ok && is_minp_only_stoch;

        if (can_greedy_graph && ensure_mtp_draft_graph(eng, mtp, kd, false)) {
            mtp->slot_kv_start[sess] = eff_kv_start;
            mtp->h_draft_seq[0] = cur_tok;
            mtp->h_mtp_meta[0]  = sess;
            mtp->h_mtp_meta[1]  = eff_kv_start;
            mtp->h_mtp_meta[2]  = m_pos;
            mtp->h_mtp_meta[3]  = 0u;
            cudaMemcpyAsync(mtp->d_draft_seq, mtp->h_draft_seq, sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_mtp_meta, mtp->h_mtp_meta, 4u * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_h_seed, mtp->slot_hidden + (size_t)sess * H,
                            (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
            if (cudaGraphLaunch(mtp->draft_graphs[kd].exec, st) != cudaSuccess) {
                return false;
            }
            /* Pipeline async D2H of drafted tokens with Verify Graph (ZERO mid-cycle host sync!). */
            cudaMemcpyAsync(mtp->h_draft_seq + 1u, mtp->d_draft_seq + 1u,
                            kd * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            actual_kd = kd;
            draft_on_device_unsynced = true;
        } else if (can_stoch_graph && ensure_mtp_draft_graph(eng, mtp, kd, true)) {
            mtp->slot_kv_start[sess] = eff_kv_start;
            mtp->h_draft_seq[0] = cur_tok;
            mtp->h_mtp_meta[0]  = sess;
            mtp->h_mtp_meta[1]  = eff_kv_start;
            mtp->h_mtp_meta[2]  = m_pos;
            mtp->h_mtp_meta[3]  = 0u;
            for (uint32_t d = 0u; d < kd; ++d) {
                mtp->h_draft_sps[d]                = sp_in;
                mtp->h_draft_sps[d].presence_reset = false;
                mtp->h_draft_sps[d].counter        = sp_in.counter + d;
            }
            cudaMemcpyAsync(mtp->d_draft_seq, mtp->h_draft_seq, sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_mtp_meta, mtp->h_mtp_meta, 4u * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_draft_sps, mtp->h_draft_sps, kd * sizeof(M5SamplingParams),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_h_seed, mtp->slot_hidden + (size_t)sess * H,
                            (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
            if (cudaGraphLaunch(mtp->stoch_draft_graphs[kd].exec, st) != cudaSuccess) {
                return false;
            }
            /* ZERO mid-cycle CPU sync! Verify Graph reads d_draft_seq directly on GPU,
             * and multi-CTA Leviathan rejection finishes everything in 1 final sync! */
            actual_kd = kd;
            draft_on_device_unsynced = true;
            used_fast_stoch_draft    = true;
        } else {
            /* Copy slot seen-mask into draft scratch so tentative draft tokens never pollute slot_mask. */
            uint32_t* draft_mask = nullptr;
            if (slot_mask && mtp->d_draft_seen && sp_in.presence_penalty != 0.0f) {
                draft_mask = mtp->d_draft_seen;
                cudaMemcpyAsync(draft_mask, slot_mask, eng->seen_mask_words * sizeof(uint32_t),
                                cudaMemcpyDeviceToDevice, st);
            }

            /* Upload seed token & per-depth sampling params ONCE before the draft loop -> ZERO mid-draft CPU syncs! */
            cudaMemcpyAsync(mtp->d_draft_seq, &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            const bool need_draft_sps = (!is_greedy) || (draft_mask != nullptr);
            if (need_draft_sps) {
                M5SamplingParams sp_arr[4]{};
                for (uint32_t d = 0u; d < kd; ++d) {
                    sp_arr[d] = sp_in;
                    sp_arr[d].presence_reset = false;
                    sp_arr[d].counter = sp_in.counter + d;
                }
                cudaMemcpyAsync(mtp->d_draft_sps, sp_arr, kd * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
            }

            const __nv_bfloat16* h_cur = mtp->slot_hidden + (size_t)sess * H;
            for (uint32_t d = 0u; d < kd; ++d) {
                __nv_bfloat16* h_next = ((d & 1u) == 0u) ? mtp->d_h_out : mtp->d_h_alt;
                if (!mtp_step_one_logits(mtp, eng, sess, mtp->d_draft_seq + d, h_cur, m_pos, h_next, V_draft)) break;

                int32_t* d_dst_tok = mtp->d_draft_seq + 1u + d;
                if (is_greedy) {
                    const M5SamplingParams* d_sp = need_draft_sps ? (mtp->d_draft_sps + d) : mtp->d_greedy_sp;
                    launch_sample_tokens(mtp->d_draft_logits, 1u, V_draft, d_sp, d_dst_tok, st,
                                         draft_mask, nullptr, draft_mask ? eng->seen_mask_words : 0u);
                } else if (is_minp_only_stoch) {
                    float* q_row = mtp->d_draft_probs + (size_t)d * V;
                    mtp_row_max_p1_kernel<<<dim3(M5MtpModule::STOCH_GRID, 1u), 256u, 0, st>>>(
                        mtp->d_draft_logits, V_draft, V_draft, mtp->d_blk_max, mtp->d_blk_argmax);
                    mtp_minp_exp_sum_p2_kernel<<<dim3(M5MtpModule::STOCH_GRID, 1u), 256u, 0, st>>>(
                        mtp->d_draft_logits, mtp->d_blk_max, mtp->d_draft_sps + d,
                        V_draft, V_draft, V, q_row, mtp->d_blk_sum);
                    mtp_stoch_draft_sample_kernel<<<1u, 256u, 0, st>>>(
                        q_row, mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_blk_sum,
                        mtp->d_draft_sps + d, V_draft, 0x51A7u + d,
                        d_dst_tok, mtp->d_draft_invZ + d, mtp->d_draft_argmax + d);
                } else {
                    float* q_row = mtp->d_draft_probs + (size_t)d * V;
                    if (V_draft < V) {
                        /* Ensure q(x) == 0 for rare x >= V_draft so residual (p - q)_+ is 100% lossless! */
                        cudaMemsetAsync(q_row + V_draft, 0, (size_t)(V - V_draft) * sizeof(float), st);
                    }
                    launch_compute_filtered_probs(mtp->d_draft_logits, V_draft, mtp->d_draft_sps + d, draft_mask, q_row, st);
                    launch_sample_from_probs(q_row, V_draft, sp_in.seed, sp_in.counter + d, 0x51A7u + d,
                                             draft_mask, d_dst_tok, st);
                }

                actual_kd = d + 1u;
                h_cur = h_next;
                ++m_pos;
            }

            if (actual_kd > 0u) {
                if (is_minp_only_stoch) {
                    used_fast_stoch_draft    = true;
                    draft_on_device_unsynced = true;
                } else {
                    cudaMemcpyAsync(verify_seq + 1u, mtp->d_draft_seq + 1u,
                                    actual_kd * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);
                }
            }
        }
    }

    if (actual_kd == 0u) {
        int32_t tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &sess, &cur_tok, sampling, &tok)) return false;
        out_tokens[0] = tok;
        out_count = 1u;
        return true;
    }

    /* 2. Verify all K = 1 + actual_kd tokens in ONE main-model pass (Fork-Join CUDA Graph for K=2..4) */
    const uint32_t K = 1u + actual_kd;
    float*         d_v_logits = eng->d_logits;
    __nv_bfloat16* d_v_hidden = eng->d_final_hidden;
    const bool verify_ok = m5_engine_forward_verify_slot(
        eng, sess,
        draft_on_device_unsynced ? nullptr : verify_seq,
        K, d_v_logits, d_v_hidden,
        draft_on_device_unsynced ? mtp->d_draft_seq : nullptr);
    if (!verify_ok) return false;

    /* 3. Exact acceptance: greedy match OR lossless Leviathan stochastic rejection sampling */
    uint32_t n_acc = 0u;
    if (is_greedy && sp_in.presence_penalty == 0.0f) {
        launch_sample_tokens(d_v_logits, K, V, mtp->d_greedy_sp, mtp->d_verify_toks, st);
        int32_t target_toks_fb[8]{};
        int32_t* h_tgt = mtp->h_verify_toks ? mtp->h_verify_toks : target_toks_fb;
        cudaMemcpyAsync(h_tgt, mtp->d_verify_toks, K * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        if (draft_on_device_unsynced) {
            for (uint32_t d = 0u; d < actual_kd; ++d) {
                verify_seq[1u + d] = mtp->h_draft_seq[1u + d];
            }
        }

        for (uint32_t d = 0u; d < actual_kd; ++d) {
            if (h_tgt[d] == verify_seq[1u + d]) {
                out_tokens[out_count++] = verify_seq[1u + d];
                ++n_acc;
            } else {
                out_tokens[out_count++] = h_tgt[d]; /* Bonus corrected token */
                break;
            }
        }
        if (n_acc == actual_kd) {
            out_tokens[out_count++] = h_tgt[actual_kd];
        }
        if (slot_mask) {
            for (uint32_t i = 0u; i < out_count; ++i) {
                launch_mark_seen_token(slot_mask, V, out_tokens[i], st);
            }
        }
    } else if (is_greedy) {
        /* Greedy with presence_penalty: evaluate sequentially so each emitted token updates slot_mask. */
        M5SamplingParams sp_step = sp_in;
        sp_step.presence_reset = false;
        cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        bool rejected = false;
        for (uint32_t d = 0u; d < actual_kd; ++d) {
            launch_sample_tokens(d_v_logits + (size_t)d * V, 1u, V, mtp->d_stoch_sp,
                                 mtp->d_tok_scalar, st, slot_mask, nullptr,
                                 slot_mask ? eng->seen_mask_words : 0u);
            int32_t tgt = 0;
            cudaMemcpyAsync(&tgt, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            if (tgt == verify_seq[1u + d]) {
                out_tokens[out_count++] = tgt;
                ++n_acc;
            } else {
                out_tokens[out_count++] = tgt;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            launch_sample_tokens(d_v_logits + (size_t)actual_kd * V, 1u, V, mtp->d_stoch_sp,
                                 mtp->d_tok_scalar, st, slot_mask, nullptr,
                                 slot_mask ? eng->seen_mask_words : 0u);
            int32_t bonus = 0;
            cudaMemcpyAsync(&bonus, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            out_tokens[out_count++] = bonus;
        }
    } else if (used_fast_stoch_draft && K <= 4u) {
        /* Ultra-fast all-in-GPU multi-CTA single-sync lossless Leviathan et al. rejection sampling
         * for canonical production sampling (temperature > 0, optional min_p, presence_penalty == 0). */
        mtp_row_max_p1_kernel<<<dim3(M5MtpModule::STOCH_GRID, K), 256u, 0, st>>>(
            d_v_logits, V, V, mtp->d_blk_max, mtp->d_blk_argmax);
        mtp_minp_exp_sum_p2_kernel<<<dim3(M5MtpModule::STOCH_GRID, K), 256u, 0, st>>>(
            d_v_logits, mtp->d_blk_max, mtp->d_draft_sps,
            V, V, V, mtp->d_target_probs_batch, mtp->d_blk_sum);
        mtp_leviathan_accept_kernel<<<1u, 32u, 0, st>>>(
            actual_kd, V, V_draft, mtp->d_draft_seq,
            mtp->d_target_probs_batch, mtp->d_draft_probs,
            mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_blk_sum,
            mtp->d_draft_invZ, mtp->d_draft_argmax, mtp->d_draft_sps,
            mtp->d_target_invZ, mtp->d_target_argmax, mtp->d_stoch_out);
        mtp_leviathan_residual_p1_kernel<<<M5MtpModule::STOCH_GRID, 256u, 0, st>>>(
            actual_kd, V, V_draft, mtp->d_stoch_out,
            mtp->d_target_probs_batch, mtp->d_draft_probs,
            mtp->d_target_invZ, mtp->d_draft_invZ,
            mtp->d_target_argmax, mtp->d_draft_argmax,
            mtp->d_res_probs, mtp->d_res_blk_sum);
        mtp_leviathan_sample_final_kernel<<<1u, 256u, 0, st>>>(
            actual_kd, V, mtp->d_target_probs_batch, mtp->d_res_probs,
            mtp->d_blk_sum, mtp->d_res_blk_sum, mtp->d_target_argmax,
            mtp->d_draft_sps, slot_mask, mtp->d_stoch_out);

        cudaMemcpyAsync(mtp->h_stoch_out, mtp->d_stoch_out, (size_t)(K + 1u) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        n_acc = (uint32_t)std::min<int32_t>(std::max<int32_t>(mtp->h_stoch_out[0], 0), (int32_t)actual_kd);
        const uint32_t emit_n = n_acc + 1u;
        for (uint32_t i = 0u; i < emit_n; ++i) {
            out_tokens[out_count++] = mtp->h_stoch_out[1u + i];
        }
    } else {
        /* General lossless Leviathan et al. stochastic rejection sampling (top_k, top_p, presence_penalty, suffix):
         * Accept x_d ~ q_d with prob min(1, p_d(x_d) / q_d(x_d)); on rejection sample from
         * residual norm(max(0, p_d - q_d)). Exact marginal == target distribution p_d! */
        M5SamplingParams sp_step = sp_in;
        sp_step.presence_reset = false;
        bool rejected = false;
        for (uint32_t d = 0u; d < actual_kd; ++d) {
            sp_step.counter = sp_in.counter + d;
            cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
            launch_compute_filtered_probs(d_v_logits + (size_t)d * V, V,
                                          mtp->d_stoch_sp, slot_mask, mtp->d_target_probs, st);
            const int32_t xd = verify_seq[1u + d];
            const float* q_row = mtp->d_draft_probs + (size_t)d * V;
            float p_x = 0.0f, q_x = 0.0f;
            if (xd >= 0 && (uint32_t)xd < V) {
                cudaMemcpyAsync(&p_x, mtp->d_target_probs + xd, sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(&q_x, q_row + xd, sizeof(float), cudaMemcpyDeviceToHost, st);
            }
            cudaStreamSynchronize(st);

            const float accept_prob = (q_x <= 0.0f) ? (p_x > 0.0f ? 1.0f : 0.0f)
                                                    : std::min(1.0f, p_x / q_x);
            const float u = host_philox_u01(sp_in.seed, sp_in.counter + d, 0xACCE0000u + d);
            if (u < accept_prob) {
                out_tokens[out_count++] = xd;
                if (slot_mask) launch_mark_seen_token(slot_mask, V, xd, st);
                ++n_acc;
            } else {
                /* Sample from normalized residual max(0, p_d - q_d). */
                launch_spec_residual_probs(mtp->d_target_probs, q_row, V,
                                           mtp->d_res_probs, mtp->d_res_sum, st);
                float res_sum = 0.0f;
                cudaMemcpyAsync(&res_sum, mtp->d_res_sum, sizeof(float), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                const float* sample_src = (res_sum > 1e-12f) ? mtp->d_res_probs : mtp->d_target_probs;
                launch_sample_from_probs(sample_src, V, sp_in.seed, sp_in.counter + d, 0x2E510000u + d,
                                         slot_mask, mtp->d_tok_scalar, st);
                int32_t corr = 0;
                cudaMemcpyAsync(&corr, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                out_tokens[out_count++] = corr;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            /* All drafts accepted -> sample bonus token from target p_{actual_kd}. */
            sp_step.counter = sp_in.counter + actual_kd;
            cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
            launch_compute_filtered_probs(d_v_logits + (size_t)actual_kd * V, V,
                                          mtp->d_stoch_sp, slot_mask, mtp->d_target_probs, st);
            launch_sample_from_probs(mtp->d_target_probs, V, sp_in.seed, sp_in.counter + actual_kd,
                                     0xB0405000u + actual_kd, slot_mask, mtp->d_tok_scalar, st);
            int32_t bonus = 0;
            cudaMemcpyAsync(&bonus, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            out_tokens[out_count++] = bonus;
        }
    }

    drafted_cnt  += actual_kd;
    accepted_cnt += n_acc;
    mtp->accept_ema[sess] = 0.7f * mtp->accept_ema[sess] + 0.3f * ((float)n_acc / (float)actual_kd);

    /* 4. Zero-re-forward in-GPU GDP rollback if any draft token was rejected */
    const uint32_t accepted_in_len = 1u + n_acc; /* [cur_tok, draft_1, ..., draft_{n_acc}] */
    if (n_acc < actual_kd) {
        if (mtp->num_gdp_layers > 0u) {
            mtp_restore_gdp_checkpoint(mtp, sess, n_acc, st);
        }
        eng->sess_pos[sess] = pre_pos + accepted_in_len;
    }

    /* Update last accepted hidden state + last logits + MTP pos (exact from d_v_hidden[n_acc]) */
    const uint32_t H = mtp->hidden_size;
    const __nv_bfloat16* d_last_h = d_v_hidden + (size_t)(accepted_in_len - 1u) * H;
    cudaMemcpyAsync(eng->d_slot_hidden + (size_t)sess * H, d_last_h, H * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(mtp->slot_hidden + (size_t)sess * H, d_last_h, H * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(eng->d_last_logits + (size_t)sess * mtp->vocab_size,
                    d_v_logits + (size_t)n_acc * mtp->vocab_size,
                    mtp->vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
    mtp->slot_pos[sess] = pre_pos + accepted_in_len;
    return true;
}

const StTensorInfo* mtp_find_scale_tensor(const M5SafetensorsReader& r, const std::string& prefix) {
    static const char* kSuffixes[] = {
        ".weight_scale", ".qscale_weight", ".weight_scale_inv", "_scale", ".scale"
    };
    for (const char* suf : kSuffixes) {
        if (const StTensorInfo* t = r.find_lm(prefix + suf)) return t;
        if (const StTensorInfo* t = r.find_exact(prefix + suf)) return t;
    }
    return nullptr;
}

const StTensorInfo* mtp_find_scale2_tensor(const M5SafetensorsReader& r, const std::string& prefix) {
    static const char* kSuffixes[] = {
        ".weight_scale_2", "_scale_2", ".scale_2"
    };
    for (const char* suf : kSuffixes) {
        if (const StTensorInfo* t = r.find_lm(prefix + suf)) return t;
        if (const StTensorInfo* t = r.find_exact(prefix + suf)) return t;
    }
    return nullptr;
}

/* Load one of MTP's 8 quantizable dense projections:
 * When eng->opts.dense_mode == M5_DENSE_FP8 and weight is BF16/F16/F32 with cols % 32 == 0,
 * quantize on GPU to M5_WEIGHT_MXFP8 using exact power-of-2 F32 *.qscale_weight
 * (e8m0 = (float_bits(s) >> 23) & 0xFF, q = round_e4m3(clamp(W / s, -448, 448))).
 * Otherwise preserve checkpoint format via eng->load_linear(..., allow_nvfp4_quant=false). */
bool mtp_load_dense_linear(M5Engine* eng,
                           M5MtpModule* mtp,
                           const M5SafetensorsReader& r,
                           const std::string& prefix,
                           uint32_t expected_rows,
                           uint32_t expected_cols,
                           M5LinearWeight& out) {
    const StTensorInfo* w_info = r.find_lm(prefix + ".weight");
    if (!w_info) w_info = r.find_exact(prefix + ".weight");
    if (!w_info) return false;

    const bool can_quant_mxfp8 =
        (eng->opts.dense_mode == M5_DENSE_FP8) &&
        ((expected_cols % 32u) == 0u) &&
        (w_info->dtype == StDtype::BF16 || w_info->dtype == StDtype::F16 || w_info->dtype == StDtype::F32);

    if (!can_quant_mxfp8) {
        if (!eng->load_linear(r, prefix, expected_rows, expected_cols, false, out)) return false;
        if (out.format != M5_WEIGHT_BF16) mtp->dense_format = out.format;
        return true;
    }

    const size_t total_elems = (size_t)expected_rows * expected_cols;
    if (w_info->numel() != total_elems) return false;

    const uint32_t n_blocks     = expected_cols >> 5;
    const size_t   total_blocks = (size_t)expected_rows * n_blocks;

    __nv_bfloat16* d_bf16   = nullptr;
    float*         d_qs_f32 = nullptr;
    uint8_t*       d_qs_u8  = nullptr;

    auto cleanup_tmp = [&]() {
        if (d_bf16)   cudaFree(d_bf16);
        if (d_qs_f32) cudaFree(d_qs_f32);
        if (d_qs_u8)  cudaFree(d_qs_u8);
    };

    if (cudaMalloc(&d_bf16, total_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
        cleanup_tmp();
        return false;
    }
    if (w_info->dtype == StDtype::BF16) {
        if (cudaMemcpy(d_bf16, r.data_ptr(w_info), total_elems * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup_tmp();
            return false;
        }
    } else {
        std::vector<uint16_t> h_bf16;
        if (!r.read_as_bf16_u16(w_info, h_bf16) || h_bf16.size() != total_elems ||
            cudaMemcpy(d_bf16, h_bf16.data(), total_elems * sizeof(uint16_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup_tmp();
            return false;
        }
    }

    const StTensorInfo* s_info = r.find_lm(prefix + ".qscale_weight");
    if (!s_info) s_info = r.find_exact(prefix + ".qscale_weight");

    uint32_t scale_mode = 0u; /* 0 = dynamic block-32 fallback */
    if (s_info != nullptr) {
        const size_t s_numel = s_info->numel();
        if (s_info->dtype == StDtype::U8 && s_numel == total_blocks) {
            scale_mode = 4u;
            if (cudaMalloc(&d_qs_u8, total_blocks) != cudaSuccess ||
                cudaMemcpy(d_qs_u8, r.data_ptr(s_info), total_blocks, cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup_tmp();
                return false;
            }
        } else if (s_numel == total_blocks || s_numel == (size_t)expected_rows || s_numel == 1u) {
            if (s_numel == total_blocks)             scale_mode = 1u;
            else if (s_numel == (size_t)expected_rows) scale_mode = 2u;
            else                                     scale_mode = 3u;

            if (cudaMalloc(&d_qs_f32, s_numel * sizeof(float)) != cudaSuccess) {
                cleanup_tmp();
                return false;
            }
            if (s_info->dtype == StDtype::F32) {
                if (cudaMemcpy(d_qs_f32, r.data_ptr(s_info), s_numel * sizeof(float),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    cleanup_tmp();
                    return false;
                }
            } else {
                std::vector<float> h_sf;
                if (!r.read_as_f32(s_info, h_sf) || h_sf.size() != s_numel ||
                    cudaMemcpy(d_qs_f32, h_sf.data(), s_numel * sizeof(float),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    cleanup_tmp();
                    return false;
                }
            }
        }
    }

    uint8_t* d_e4m3  = mtp->alloc_gpu<uint8_t>(total_elems);
    uint8_t* d_scale = mtp->alloc_gpu<uint8_t>(total_blocks);
    if (!d_e4m3 || !d_scale) {
        cleanup_tmp();
        return false;
    }

    const dim3 grid((n_blocks + 3u) / 4u, expected_rows);
    mtp_quantize_bf16_to_mxfp8_kernel<<<grid, 128u, 0, eng->stream>>>(
        d_bf16, d_qs_f32, d_qs_u8, d_e4m3, d_scale, expected_rows, n_blocks, scale_mode);
    const cudaError_t sync_err = cudaStreamSynchronize(eng->stream);
    cleanup_tmp();
    if (sync_err != cudaSuccess) return false;

    out = M5LinearWeight{};
    out.format = M5_WEIGHT_MXFP8;
    out.rows   = expected_rows;
    out.cols   = expected_cols;
    out.data   = d_e4m3;
    out.scale  = d_scale;
    mtp->dense_format = M5_WEIGHT_MXFP8;
    return true;
}

/* Load optional MTP DSA / SDSA Lightning Indexer tensors:
 *   Mistral-native (7 tensors):
 *     indexer.q_input_norm.{weight,bias} [H]
 *     indexer.k_norm.{weight,bias}       [D_idx]
 *     indexer.wq_b.weight (+qscale_weight) [H_idx * D_idx, H]  (MXFP8 in --dense-mode fp8)
 *     indexer.wk.weight                  [D_idx, H]            (BF16)
 *     indexer.weights_proj.weight        [H_idx, H]            (BF16)
 *   HF single-head SDSA fallback (2 tensors):
 *     indexer.q_proj.weight, indexer.k_proj.weight [D_idx, H]  (BF16)
 * Returns true if indexer was loaded cleanly OR omitted by checkpoint; false only on corrupt partial load. */
bool mtp_load_indexer(M5Engine* eng,
                      M5MtpModule* mtp,
                      const M5SafetensorsReader& r,
                      const std::string& attn_p) {
    const M5ModelConfig& c = eng->cfg;
    if (c.index_topk == 0u || eng->opts.disable_sdsa) {
        mtp->has_indexer = false;
        return true;
    }

    const uint32_t H = c.hidden_size;
    const std::string ip = attn_p + ".indexer";

    const StTensorInfo* wqb = r.find_lm(ip + ".wq_b.weight");
    const StTensorInfo* wk  = r.find_lm(ip + ".wk.weight");
    const StTensorInfo* wp  = r.find_lm(ip + ".weights_proj.weight");
    if (wqb && wk && wp) {
        uint32_t idx_dim   = c.index_head_dim;
        uint32_t idx_heads = c.index_num_heads;
        if (wk->shape.size() == 2u && wk->shape[0] > 0) idx_dim   = (uint32_t)wk->shape[0];
        if (wp->shape.size() == 2u && wp->shape[0] > 0) idx_heads = (uint32_t)wp->shape[0];
        if (idx_dim == 0u || idx_heads == 0u) return false;

        const StTensorInfo* qnw = r.find_lm(ip + ".q_input_norm.weight");
        const StTensorInfo* qnb = r.find_lm(ip + ".q_input_norm.bias");
        const StTensorInfo* knw = r.find_lm(ip + ".k_norm.weight");
        const StTensorInfo* knb = r.find_lm(ip + ".k_norm.bias");
        if (!qnw || !knw) return false;

        bool ok = eng->upload_bf16(r, qnw, mtp->idx_q_norm_w) &&
                  (!qnb || eng->upload_bf16(r, qnb, mtp->idx_q_norm_b)) &&
                  eng->upload_bf16(r, knw, mtp->idx_k_norm_w) &&
                  (!knb || eng->upload_bf16(r, knb, mtp->idx_k_norm_b)) &&
                  mtp_load_dense_linear(eng, mtp, r, ip + ".wq_b", idx_heads * idx_dim, H, mtp->idx_q_proj) &&
                  eng->load_linear(r, ip + ".wk", idx_dim, H, false, mtp->idx_k_proj) &&
                  eng->load_linear(r, ip + ".weights_proj", idx_heads, H, false, mtp->idx_w_proj);
        if (!ok) return false;

        mtp->has_indexer    = true;
        mtp->idx_multi_head = true;
        mtp->idx_n_heads    = idx_heads;
        mtp->idx_head_dim   = idx_dim;
        mtp->idx_topk       = c.index_topk;
        mtp->idx_norm_eps   = c.index_norm_eps;
        return true;
    }

    const StTensorInfo* qp = r.find_lm(ip + ".q_proj.weight");
    const StTensorInfo* kp = r.find_lm(ip + ".k_proj.weight");
    if (qp && kp) {
        uint32_t idx_dim = c.index_head_dim;
        if (kp->shape.size() == 2u && kp->shape[0] > 0) idx_dim = (uint32_t)kp->shape[0];
        if (idx_dim == 0u) return false;

        bool ok = eng->load_linear(r, ip + ".q_proj", idx_dim, H, false, mtp->idx_q_proj) &&
                  eng->load_linear(r, ip + ".k_proj", idx_dim, H, false, mtp->idx_k_proj);
        if (!ok) return false;

        mtp->has_indexer    = true;
        mtp->idx_multi_head = false;
        mtp->idx_n_heads    = 1u;
        mtp->idx_head_dim   = idx_dim;
        mtp->idx_topk       = c.index_topk;
        mtp->idx_norm_eps   = c.index_norm_eps;
        return true;
    }

    mtp->has_indexer = false;
    return true;
}

/* Fast offset-sorted, double-buffered pinned-staging loader for MTP's native per-expert packed FP4
 * routed experts (512 MXFP4 experts = 2,048 tensors, 1.594 GiB on Nano).
 * NEVER double-quantizes native MXFP4/NVFP4 experts. Falls back to eng->load_experts for
 * stacked or non-packed-FP4 synthetic checkpoints. */
bool mtp_load_experts_fast(M5Engine* eng,
                           M5MtpModule* mtp,
                           const M5SafetensorsReader& r,
                           const std::string& moe_prefix,
                           uint32_t n_exp,
                           uint32_t latent_dim,
                           uint32_t inter_dim,
                           M5ExpertWeights& out) {
    /* Stacked layout -> delegate directly to engine loader */
    if (r.find_lm(moe_prefix + ".experts.up_proj") ||
        r.find_lm(moe_prefix + ".experts.up_proj.weight")) {
        return eng->load_experts(r, moe_prefix, n_exp, latent_dim, inter_dim, out);
    }

    const bool has_hf_exp  = (r.find_lm(moe_prefix + ".experts.0.up_proj.weight") != nullptr);
    const bool has_mis_exp = !has_hf_exp && (r.find_lm(moe_prefix + ".experts.0.w1.weight") != nullptr);
    if (!has_hf_exp && !has_mis_exp) return false;

    const char* up_sfx = has_mis_exp ? ".w1" : ".up_proj";
    const char* dn_sfx = has_mis_exp ? ".w2" : ".down_proj";
    const StTensorInfo* pe0_up = r.find_lm(moe_prefix + ".experts.0" + up_sfx + ".weight");
    const size_t up_w_bytes = (size_t)inter_dim * (latent_dim / 2u);
    if (!pe0_up || pe0_up->dtype != StDtype::U8 || pe0_up->nbytes != up_w_bytes) {
        /* Non-packed-FP4 per-expert layout -> delegate to engine loader */
        return eng->load_experts(r, moe_prefix, n_exp, latent_dim, inter_dim, out);
    }

    const std::string ep0 = moe_prefix + ".experts.0";
    const StTensorInfo* s0_up  = mtp_find_scale_tensor(r, ep0 + up_sfx);
    const StTensorInfo* s2_up0 = mtp_find_scale2_tensor(r, ep0 + up_sfx);
    if (!s0_up || s0_up->dtype != StDtype::U8) return false;

    const bool is_nvfp4 = (s2_up0 != nullptr) ||
                          (s0_up->nbytes == (size_t)inter_dim * (latent_dim / 16u));
    const uint32_t blk = is_nvfp4 ? 16u : 32u;
    const size_t up_s_bytes = (size_t)inter_dim  * (latent_dim / blk);
    const size_t dn_w_bytes = (size_t)latent_dim * (inter_dim  / 2u);
    const size_t dn_s_bytes = (size_t)latent_dim * (inter_dim  / blk);
    const size_t est_bytes  = (size_t)n_exp * (up_w_bytes + up_s_bytes + dn_w_bytes + dn_s_bytes);
    const int exp_dev       = eng->pick_expert_device(est_bytes);

    uint8_t* d_up_pk = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * up_w_bytes, exp_dev);
    uint8_t* d_up_sc = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * up_s_bytes, exp_dev);
    uint8_t* d_dn_pk = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_w_bytes, exp_dev);
    uint8_t* d_dn_sc = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_s_bytes, exp_dev);
    if (!d_up_pk || !d_up_sc || !d_dn_pk || !d_dn_sc) return false;

    struct MtpCopyItem {
        uint32_t       shard_idx;
        size_t         file_off;
        const uint8_t* src;
        uint8_t*       dst;
        size_t         nbytes;
    };
    std::vector<MtpCopyItem> items;
    items.reserve((size_t)n_exp * 4u);

    std::vector<float> h_up_s2, h_dn_s2;
    if (is_nvfp4) {
        h_up_s2.assign(n_exp, 1.0f);
        h_dn_s2.assign(n_exp, 1.0f);
    }

    size_t max_item_bytes = 0u;
    size_t total_bytes    = 0u;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        const std::string ep = moe_prefix + ".experts." + std::to_string(e);
        const StTensorInfo* uw = r.find_lm(ep + up_sfx + ".weight");
        const StTensorInfo* us = mtp_find_scale_tensor(r, ep + up_sfx);
        const StTensorInfo* dw = r.find_lm(ep + dn_sfx + ".weight");
        const StTensorInfo* ds = mtp_find_scale_tensor(r, ep + dn_sfx);
        if (!uw || !us || !dw || !ds ||
            uw->dtype != StDtype::U8 || us->dtype != StDtype::U8 ||
            dw->dtype != StDtype::U8 || ds->dtype != StDtype::U8 ||
            uw->nbytes != up_w_bytes || us->nbytes != up_s_bytes ||
            dw->nbytes != dn_w_bytes || ds->nbytes != dn_s_bytes) {
            return false;
        }
        items.push_back(MtpCopyItem{uw->shard_idx, uw->data_off, r.data_ptr(uw), d_up_pk + (size_t)e * up_w_bytes, up_w_bytes});
        items.push_back(MtpCopyItem{us->shard_idx, us->data_off, r.data_ptr(us), d_up_sc + (size_t)e * up_s_bytes, up_s_bytes});
        items.push_back(MtpCopyItem{dw->shard_idx, dw->data_off, r.data_ptr(dw), d_dn_pk + (size_t)e * dn_w_bytes, dn_w_bytes});
        items.push_back(MtpCopyItem{ds->shard_idx, ds->data_off, r.data_ptr(ds), d_dn_sc + (size_t)e * dn_s_bytes, dn_s_bytes});
        max_item_bytes = std::max(max_item_bytes, std::max(std::max(up_w_bytes, up_s_bytes), std::max(dn_w_bytes, dn_s_bytes)));
        total_bytes   += up_w_bytes + up_s_bytes + dn_w_bytes + dn_s_bytes;

        if (is_nvfp4) {
            std::vector<float> tmp;
            if (const StTensorInfo* s2 = mtp_find_scale2_tensor(r, ep + up_sfx)) {
                if (r.read_as_f32(s2, tmp) && !tmp.empty()) h_up_s2[e] = tmp[0];
            }
            if (const StTensorInfo* s2 = mtp_find_scale2_tensor(r, ep + dn_sfx)) {
                if (r.read_as_f32(s2, tmp) && !tmp.empty()) h_dn_s2[e] = tmp[0];
            }
        }
    }

    /* Sort all 4 * n_exp (2,048) transfers by (shard_idx, file_off) for sequential disk/mmap reads. */
    std::sort(items.begin(), items.end(), [](const MtpCopyItem& a, const MtpCopyItem& b) {
        if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
        return a.file_off < b.file_off;
    });

    cudaStream_t st = eng->stream;
    const size_t stage_cap = std::max(max_item_bytes, std::min<size_t>(16ull << 20, total_bytes));
    uint8_t* h_stage[2] = {nullptr, nullptr};
    cudaEvent_t ev[2]   = {nullptr, nullptr};
    bool pinned_ok = (stage_cap > 0u) &&
                     (cudaHostAlloc(&h_stage[0], stage_cap, cudaHostAllocDefault) == cudaSuccess) &&
                     (cudaHostAlloc(&h_stage[1], stage_cap, cudaHostAllocDefault) == cudaSuccess) &&
                     (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess) &&
                     (cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess);

    bool copy_ok = true;
    if (pinned_ok) {
        struct StageChunk {
            size_t   stage_off;
            uint8_t* dst;
            size_t   nbytes;
        };
        std::vector<StageChunk> chunks[2];
        bool in_flight[2] = {false, false};
        uint32_t cur = 0u;
        size_t used  = 0u;

        auto flush_buf = [&](uint32_t b) -> bool {
            for (const StageChunk& ch : chunks[b]) {
                if (cudaMemcpyAsync(ch.dst, h_stage[b] + ch.stage_off, ch.nbytes,
                                    cudaMemcpyDefault, st) != cudaSuccess) {
                    return false;
                }
            }
            if (!chunks[b].empty()) {
                if (cudaEventRecord(ev[b], st) != cudaSuccess) return false;
                in_flight[b] = true;
                chunks[b].clear();
            }
            return true;
        };

        for (const MtpCopyItem& it : items) {
            if (used + it.nbytes > stage_cap) {
                if (!flush_buf(cur)) { copy_ok = false; break; }
                cur ^= 1u;
                used = 0u;
                if (in_flight[cur]) {
                    if (cudaEventSynchronize(ev[cur]) != cudaSuccess) { copy_ok = false; break; }
                    in_flight[cur] = false;
                }
            }
            std::memcpy(h_stage[cur] + used, it.src, it.nbytes);
            if (!chunks[cur].empty() &&
                chunks[cur].back().dst + chunks[cur].back().nbytes == it.dst &&
                chunks[cur].back().stage_off + chunks[cur].back().nbytes == used) {
                chunks[cur].back().nbytes += it.nbytes;
            } else {
                chunks[cur].push_back(StageChunk{used, it.dst, it.nbytes});
            }
            used += it.nbytes;
        }
        if (copy_ok && !flush_buf(cur)) copy_ok = false;
        if (cudaStreamSynchronize(st) != cudaSuccess) copy_ok = false;
    } else {
        /* Fallback if host pinned allocation fails: still use offset-sorted async copies */
        for (const MtpCopyItem& it : items) {
            if (cudaMemcpyAsync(it.dst, it.src, it.nbytes, cudaMemcpyDefault, st) != cudaSuccess) {
                copy_ok = false;
                break;
            }
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) copy_ok = false;
    }

    if (ev[0])      cudaEventDestroy(ev[0]);
    if (ev[1])      cudaEventDestroy(ev[1]);
    if (h_stage[0]) cudaFreeHost(h_stage[0]);
    if (h_stage[1]) cudaFreeHost(h_stage[1]);
    if (!copy_ok) return false;

    out = M5ExpertWeights{};
    out.format     = is_nvfp4 ? M5_WEIGHT_NVFP4 : M5_WEIGHT_MXFP4;
    out.n_experts  = n_exp;
    out.latent_dim = latent_dim;
    out.inter_dim  = inter_dim;
    out.up_data    = d_up_pk;
    out.up_scale   = d_up_sc;
    out.down_data  = d_dn_pk;
    out.down_scale = d_dn_sc;
    if (is_nvfp4) {
        float* d_us2 = mtp->alloc_gpu_on_device<float>(n_exp, exp_dev);
        float* d_ds2 = mtp->alloc_gpu_on_device<float>(n_exp, exp_dev);
        if (!d_us2 || !d_ds2 ||
            cudaMemcpy(d_us2, h_up_s2.data(), n_exp * sizeof(float), cudaMemcpyDefault) != cudaSuccess ||
            cudaMemcpy(d_ds2, h_dn_s2.data(), n_exp * sizeof(float), cudaMemcpyDefault) != cudaSuccess) {
            return false;
        }
        out.up_scale2   = d_us2;
        out.down_scale2 = d_ds2;
    }
    return true;
}

} /* anonymous namespace */

/* ============================================================================
 * Public Wave 2 MTP Lifecycle & Speculative API
 * ============================================================================ */

M5MtpModule* m5_mtp_create_from_engine(M5Engine* eng,
                                       const char* model_dir,
                                       uint32_t max_depth,
                                       bool adaptive) {
    if (!eng || !model_dir || max_depth == 0u) return nullptr;

    M5SafetensorsReader reader;
    std::string err;
    if (!reader.open(model_dir, err)) return nullptr;

    /* Probe for MTP weights under HF (`mtp.layers.0.*`, `mtp.0.*`) or Mistral-native (`mtp_linear.*`, `mtp_layers.0.*`) */
    bool is_mistral_native = false;
    std::string mp = "mtp.layers.0";
    if (!reader.find_lm(mp + ".eh_proj.weight")) {
        mp = "mtp.0";
        if (!reader.find_lm(mp + ".eh_proj.weight")) {
            if (reader.find_lm("mtp_linear.weight") && reader.find_lm("mtp_layers.0.attention_norm.weight")) {
                is_mistral_native = true;
            } else {
                return nullptr; /* Checkpoint has no MTP weights */
            }
        }
    }

    M5MtpModule* mtp = new M5MtpModule();
    const M5ModelConfig& c = eng->cfg;
    mtp->max_depth        = std::min(max_depth, 3u);
    mtp->adaptive         = adaptive;
    mtp->disable_shortcut = c.moe_shortcut_disable_mtp;
    mtp->max_batch        = eng->opts.max_batch;
    mtp->max_ctx          = eng->opts.max_ctx;
    mtp->hidden_size      = c.hidden_size;
    mtp->num_heads        = c.num_attention_heads;
    mtp->head_dim         = c.head_dim;
    mtp->vocab_size       = c.vocab_size;
    mtp->rms_eps          = c.rms_norm_eps;
    mtp->act_clamp        = c.activation_clamp_value;

    const uint32_t H = c.hidden_size;
    const uint32_t q_dim  = c.num_attention_heads * c.head_dim;
    const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;

    bool ok = false;
    if (is_mistral_native) {
        const std::string bp     = "mtp_layers.0";
        const std::string attn_p = bp + ".attention";
        ok = eng->upload_bf16(reader, reader.find_lm("mtp_norm_e.weight"), mtp->enorm_w) &&
             eng->upload_bf16(reader, reader.find_lm("mtp_norm_h.weight"), mtp->hnorm_w) &&
             mtp_load_dense_linear(eng, mtp, reader, "mtp_linear", H, 2u * H, mtp->eh_proj) &&
             eng->upload_bf16(reader, reader.find_lm("mtp_norm.weight"), mtp->final_ln_w) &&
             eng->upload_bf16(reader, reader.find_lm(bp + ".attention_norm.weight"), mtp->input_ln_w);
        if (ok) {
            mtp->fused_qkv = false;
            ok = mtp_load_dense_linear(eng, mtp, reader, attn_p + ".wq", q_dim, H, mtp->q_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, attn_p + ".wk", kv_dim, H, mtp->k_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, attn_p + ".wv", kv_dim, H, mtp->v_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, attn_p + ".wo", H, q_dim, mtp->o_proj) &&
                 mtp_load_indexer(eng, mtp, reader, attn_p);
        }
        if (ok) {
            ok = eng->upload_bf16(reader, reader.find_lm(bp + ".ffn_norm.weight"), mtp->pre_moe_ln_w);
            if (!mtp->disable_shortcut) {
                if (!eng->upload_bf16(reader, reader.find_lm(bp + ".shortcut_moe_pre_norm.weight"),
                                      mtp->shortcut_input_ln_w)) {
                    mtp->disable_shortcut = true;
                }
            }
            const StTensorInfo* gw = reader.find_lm(bp + ".gate.weight");
            if (!gw) ok = false;
            else if (gw->dtype == StDtype::F32) ok = ok && eng->upload_f32(reader, gw, mtp->gate_w_fp32);
            else                                ok = ok && eng->upload_bf16(reader, gw, mtp->gate_w_bf16);
            if (const StTensorInfo* eb = reader.find_lm(bp + ".router_biases")) {
                eng->upload_f32(reader, eb, mtp->e_score_bias);
            }
            ok = ok &&
                 eng->load_linear(reader, bp + ".routed_expert_down_proj", c.moe_latent_size, H, false, mtp->fc1_latent_proj) &&
                 mtp_load_experts_fast(eng, mtp, reader, bp, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, mtp->experts) &&
                 eng->load_linear(reader, bp + ".routed_expert_up_proj", H, c.moe_latent_size, false, mtp->fc2_latent_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, bp + ".shared_experts.w1", c.shared_intermediate_size, H, mtp->shared_up_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, bp + ".shared_experts.w2", H, c.shared_intermediate_size, mtp->shared_down_proj);
            if (const StTensorInfo* f2n = reader.find_lm(bp + ".routed_expert_norm.weight")) {
                eng->upload_bf16(reader, f2n, mtp->fc2_norm_w);
            }
        }
    } else {
        /* Load HF MTP weights using engine helpers (allocations tracked in eng/mtp gpu_allocs) */
        const std::string bp = mp + ".block";
        const std::string attn_p = reader.find_lm(bp + ".mixer.o_proj.weight") ? (bp + ".mixer") : (bp + ".self_attn");
        const std::string moe_p  = bp + ".moe";

        ok = eng->upload_bf16(reader, reader.find_lm(mp + ".enorm.weight"), mtp->enorm_w) &&
             eng->upload_bf16(reader, reader.find_lm(mp + ".hnorm.weight"), mtp->hnorm_w) &&
             mtp_load_dense_linear(eng, mtp, reader, mp + ".eh_proj", H, 2u * H, mtp->eh_proj) &&
             eng->upload_bf16(reader, reader.find_lm(mp + ".final_layernorm.weight"), mtp->final_ln_w) &&
             eng->upload_bf16(reader, reader.find_lm(bp + ".input_layernorm.weight"), mtp->input_ln_w);

        if (ok) {
            if (reader.find_lm(attn_p + ".qkv_proj.weight")) {
                mtp->fused_qkv = true;
                ok = mtp_load_dense_linear(eng, mtp, reader, attn_p + ".qkv_proj", q_dim + 2u * kv_dim, H, mtp->qkv_proj);
            } else {
                mtp->fused_qkv = false;
                ok = mtp_load_dense_linear(eng, mtp, reader, attn_p + ".q_proj", q_dim, H, mtp->q_proj) &&
                     mtp_load_dense_linear(eng, mtp, reader, attn_p + ".k_proj", kv_dim, H, mtp->k_proj) &&
                     mtp_load_dense_linear(eng, mtp, reader, attn_p + ".v_proj", kv_dim, H, mtp->v_proj);
            }
            ok = ok &&
                 mtp_load_dense_linear(eng, mtp, reader, attn_p + ".o_proj", H, q_dim, mtp->o_proj) &&
                 mtp_load_indexer(eng, mtp, reader, attn_p);
        }

        if (ok) {
            const StTensorInfo* pmln = reader.find_lm(bp + ".pre_moe_layernorm.weight");
            if (!pmln) pmln = reader.find_lm(bp + ".post_attention_layernorm.weight");
            ok = eng->upload_bf16(reader, pmln, mtp->pre_moe_ln_w);
            if (!mtp->disable_shortcut) {
                if (!eng->upload_bf16(reader, reader.find_lm(bp + ".shortcut_input_layernorm.weight"),
                                      mtp->shortcut_input_ln_w)) {
                    mtp->shortcut_input_ln_w = mtp->input_ln_w;
                }
            }
            const StTensorInfo* gw = reader.find_lm(moe_p + ".gate.weight");
            if (!gw) ok = false;
            else if (gw->dtype == StDtype::F32) ok = ok && eng->upload_f32(reader, gw, mtp->gate_w_fp32);
            else                                ok = ok && eng->upload_bf16(reader, gw, mtp->gate_w_bf16);
            if (const StTensorInfo* eb = reader.find_lm(moe_p + ".gate.e_score_correction_bias")) {
                eng->upload_f32(reader, eb, mtp->e_score_bias);
            }
            ok = ok &&
                 eng->load_linear(reader, moe_p + ".fc1_latent_proj", c.moe_latent_size, H, false, mtp->fc1_latent_proj) &&
                 mtp_load_experts_fast(eng, mtp, reader, moe_p, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, mtp->experts) &&
                 eng->load_linear(reader, moe_p + ".fc2_latent_proj", H, c.moe_latent_size, false, mtp->fc2_latent_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, moe_p + ".shared_experts.up_proj", c.shared_intermediate_size, H, mtp->shared_up_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, moe_p + ".shared_experts.down_proj", H, c.shared_intermediate_size, mtp->shared_down_proj);
            if (const StTensorInfo* f2n = reader.find_lm(moe_p + ".fc2_norm.weight")) {
                eng->upload_bf16(reader, f2n, mtp->fc2_norm_w);
            }
            if (const StTensorInfo* spn = reader.find_lm(bp + ".shortcut_post_norm.weight")) {
                eng->upload_bf16(reader, spn, mtp->shortcut_post_norm_w);
            }
        }
    }

    if (!ok) {
        std::fprintf(stderr, "[m5_mtp] warning: incomplete MTP weights in %s, disabling MTP\n", model_dir);
        m5_mtp_destroy(mtp);
        return nullptr;
    }

    /* Allocate MTP's own KV cache & scratch buffers */
    const uint32_t max_mid = std::max(c.num_experts_per_tok * c.moe_intermediate_size, c.shared_intermediate_size);
    mtp->stream          = eng->stream;
    mtp->k_cache         = mtp->alloc_gpu<__nv_bfloat16>((size_t)mtp->max_batch * mtp->max_ctx * c.head_dim);
    mtp->v_cache         = mtp->alloc_gpu<__nv_bfloat16>((size_t)mtp->max_batch * mtp->max_ctx * c.head_dim);
    mtp->slot_hidden     = mtp->alloc_gpu<__nv_bfloat16>((size_t)mtp->max_batch * H);
    mtp->d_tok_emb       = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_eh_2h         = mtp->alloc_gpu<__nv_bfloat16>(2u * H);
    mtp->d_h             = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_h_out         = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_h_alt         = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_x_norm        = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_qkv_buf       = mtp->alloc_gpu<__nv_bfloat16>(q_dim + 2u * kv_dim);
    mtp->d_q             = mtp->alloc_gpu<__nv_bfloat16>(q_dim);
    mtp->d_k             = mtp->alloc_gpu<__nv_bfloat16>(kv_dim);
    mtp->d_v             = mtp->alloc_gpu<__nv_bfloat16>(kv_dim);
    mtp->d_attn_tmp      = mtp->alloc_gpu<__nv_bfloat16>(q_dim);
    mtp->d_attn_out      = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_routed_in     = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_shared_in     = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_lat_in        = mtp->alloc_gpu<__nv_bfloat16>(c.moe_latent_size);
    mtp->d_lat_out       = mtp->alloc_gpu<__nv_bfloat16>(c.moe_latent_size);
    mtp->d_moe_mid       = mtp->alloc_gpu<__nv_bfloat16>(max_mid);
    mtp->d_moe_acc       = mtp->alloc_gpu<float>(c.moe_latent_size);
    mtp->d_moe_out       = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_topk_ids      = mtp->alloc_gpu<int32_t>(c.num_experts_per_tok);
    mtp->d_topk_w        = mtp->alloc_gpu<float>(c.num_experts_per_tok);
    mtp->d_draft_logits  = mtp->alloc_gpu<float>(c.vocab_size);
    mtp->d_verify_logits = mtp->alloc_gpu<float>((size_t)8u * c.vocab_size);
    mtp->d_verify_hidden = mtp->alloc_gpu<__nv_bfloat16>((size_t)8u * H);
    mtp->d_tok_scalar    = mtp->alloc_gpu<int32_t>(1u);
    mtp->d_draft_seq     = mtp->alloc_gpu<int32_t>(8u);
    mtp->d_greedy_sp     = mtp->alloc_gpu<M5SamplingParams>(8u);
    mtp->d_stoch_sp      = mtp->alloc_gpu<M5SamplingParams>(1u);
    mtp->d_draft_sps     = mtp->alloc_gpu<M5SamplingParams>(4u);
    mtp->d_verify_toks   = mtp->alloc_gpu<int32_t>(8u);
    mtp->d_draft_probs   = mtp->alloc_gpu<float>((size_t)4u * c.vocab_size);
    mtp->d_target_probs  = mtp->alloc_gpu<float>(c.vocab_size);
    mtp->d_res_probs     = mtp->alloc_gpu<float>(c.vocab_size);
    mtp->d_res_sum       = mtp->alloc_gpu<float>(1u);
    mtp->d_draft_seen    = mtp->alloc_gpu<uint32_t>((c.vocab_size + 31u) / 32u);
    mtp->d_h_seed             = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_mtp_meta           = mtp->alloc_gpu<uint32_t>(4u);
    mtp->d_target_probs_batch = mtp->alloc_gpu<float>((size_t)4u * c.vocab_size);
    mtp->d_blk_max            = mtp->alloc_gpu<float>(4u * M5MtpModule::STOCH_GRID);
    mtp->d_blk_argmax         = mtp->alloc_gpu<int32_t>(4u * M5MtpModule::STOCH_GRID);
    mtp->d_blk_sum            = mtp->alloc_gpu<float>(4u * M5MtpModule::STOCH_GRID);
    mtp->d_draft_invZ         = mtp->alloc_gpu<float>(4u);
    mtp->d_draft_argmax       = mtp->alloc_gpu<int32_t>(4u);
    mtp->d_target_invZ        = mtp->alloc_gpu<float>(4u);
    mtp->d_target_argmax      = mtp->alloc_gpu<int32_t>(4u);
    mtp->d_res_blk_sum        = mtp->alloc_gpu<float>(M5MtpModule::STOCH_GRID);
    mtp->d_stoch_out          = mtp->alloc_gpu<int32_t>(8u);
    if (cudaMallocHost(&mtp->h_mtp_meta, 4u * sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_mtp_meta = nullptr;
    } else {
        std::memset(mtp->h_mtp_meta, 0, 4u * sizeof(uint32_t));
    }
    if (cudaMallocHost(&mtp->h_draft_seq, 8u * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_draft_seq = nullptr;
    } else {
        std::memset(mtp->h_draft_seq, 0, 8u * sizeof(int32_t));
    }
    if (cudaMallocHost(&mtp->h_verify_toks, 8u * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_verify_toks = nullptr;
    } else {
        std::memset(mtp->h_verify_toks, 0, 8u * sizeof(int32_t));
    }
    if (cudaMallocHost(&mtp->h_draft_sps, 4u * sizeof(M5SamplingParams)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_draft_sps = nullptr;
    } else {
        for (uint32_t i = 0u; i < 4u; ++i) mtp->h_draft_sps[i] = M5SamplingParams{};
    }
    if (cudaMallocHost(&mtp->h_stoch_out, 8u * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_stoch_out = nullptr;
    } else {
        std::memset(mtp->h_stoch_out, 0, 8u * sizeof(int32_t));
    }

    if (mtp->d_target_probs_batch) {
        cudaMemset(mtp->d_target_probs_batch, 0, (size_t)4u * c.vocab_size * sizeof(float));
    }
    if (mtp->d_blk_max)       cudaMemset(mtp->d_blk_max,       0, 4u * M5MtpModule::STOCH_GRID * sizeof(float));
    if (mtp->d_blk_argmax)    cudaMemset(mtp->d_blk_argmax,    0, 4u * M5MtpModule::STOCH_GRID * sizeof(int32_t));
    if (mtp->d_blk_sum)       cudaMemset(mtp->d_blk_sum,       0, 4u * M5MtpModule::STOCH_GRID * sizeof(float));
    if (mtp->d_draft_invZ)    cudaMemset(mtp->d_draft_invZ,    0, 4u * sizeof(float));
    if (mtp->d_draft_argmax)  cudaMemset(mtp->d_draft_argmax,  0, 4u * sizeof(int32_t));
    if (mtp->d_target_invZ)   cudaMemset(mtp->d_target_invZ,   0, 4u * sizeof(float));
    if (mtp->d_target_argmax) cudaMemset(mtp->d_target_argmax, 0, 4u * sizeof(int32_t));
    if (mtp->d_res_blk_sum)   cudaMemset(mtp->d_res_blk_sum,   0, M5MtpModule::STOCH_GRID * sizeof(float));
    if (mtp->d_stoch_out)     cudaMemset(mtp->d_stoch_out,     0, 8u * sizeof(int32_t));

    if (mtp->k_cache) {
        cudaMemset(mtp->k_cache, 0, (size_t)mtp->max_batch * mtp->max_ctx * c.head_dim * sizeof(__nv_bfloat16));
    }
    if (mtp->v_cache) {
        cudaMemset(mtp->v_cache, 0, (size_t)mtp->max_batch * mtp->max_ctx * c.head_dim * sizeof(__nv_bfloat16));
    }
    if (mtp->slot_hidden) {
        cudaMemset(mtp->slot_hidden, 0, (size_t)mtp->max_batch * H * sizeof(__nv_bfloat16));
    }
    if (mtp->d_h_alt) {
        cudaMemset(mtp->d_h_alt, 0, (size_t)H * sizeof(__nv_bfloat16));
    }
    if (mtp->d_h_seed) {
        cudaMemset(mtp->d_h_seed, 0, (size_t)H * sizeof(__nv_bfloat16));
    }
    if (mtp->d_mtp_meta) {
        cudaMemset(mtp->d_mtp_meta, 0, 4u * sizeof(uint32_t));
    }
    if (mtp->d_draft_seq) {
        cudaMemset(mtp->d_draft_seq, 0, 8u * sizeof(int32_t));
    }
    if (mtp->d_draft_probs) {
        cudaMemset(mtp->d_draft_probs, 0, (size_t)4u * c.vocab_size * sizeof(float));
    }
    if (mtp->d_draft_seen) {
        cudaMemset(mtp->d_draft_seen, 0, ((c.vocab_size + 31u) / 32u) * sizeof(uint32_t));
    }

    /* Allocate in-GPU per-token GDP verify checkpoints (max_depth steps: t = 0 .. actual_kd - 1) */
    mtp->num_gdp_layers     = eng->num_gdp_layers;
    mtp->gdp_ckpt_max_steps = mtp->max_depth;
    mtp->gdp_ssm_elems      = (uint32_t)((size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim);
    mtp->gdp_conv_elems     = (uint32_t)((size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel > 0u ? (c.gdp_conv_kernel - 1u) : 0u));
    if (mtp->num_gdp_layers > 0u && mtp->gdp_ckpt_max_steps > 0u) {
        const size_t ssm_ckpt_total = (size_t)mtp->gdp_ckpt_max_steps * mtp->num_gdp_layers * mtp->gdp_ssm_elems;
        mtp->d_gdp_ssm_ckpts = mtp->alloc_gpu<float>(ssm_ckpt_total);
        mtp->d_gdp_ssm_ptrs  = mtp->alloc_gpu<float*>(mtp->num_gdp_layers);
        if (mtp->d_gdp_ssm_ckpts) {
            cudaMemset(mtp->d_gdp_ssm_ckpts, 0, ssm_ckpt_total * sizeof(float));
        }
        if (mtp->d_gdp_ssm_ptrs) {
            cudaMemcpy(mtp->d_gdp_ssm_ptrs, eng->gdp_ssm_states.data(),
                       mtp->num_gdp_layers * sizeof(float*), cudaMemcpyHostToDevice);
        }
        if (mtp->gdp_conv_elems > 0u) {
            const size_t conv_ckpt_total = (size_t)mtp->gdp_ckpt_max_steps * mtp->num_gdp_layers * mtp->gdp_conv_elems;
            mtp->d_gdp_conv_ckpts = mtp->alloc_gpu<__nv_bfloat16>(conv_ckpt_total);
            mtp->d_gdp_conv_ptrs  = mtp->alloc_gpu<__nv_bfloat16*>(mtp->num_gdp_layers);
            if (mtp->d_gdp_conv_ckpts) {
                cudaMemset(mtp->d_gdp_conv_ckpts, 0, conv_ckpt_total * sizeof(__nv_bfloat16));
            }
            if (mtp->d_gdp_conv_ptrs) {
                cudaMemcpy(mtp->d_gdp_conv_ptrs, eng->gdp_conv_states.data(),
                           mtp->num_gdp_layers * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice);
            }
        }
    }

    if (mtp->has_indexer) {
        const size_t idx_cache_elems = (size_t)mtp->max_batch * mtp->max_ctx * mtp->idx_head_dim;
        mtp->idx_k_cache  = mtp->alloc_gpu<__nv_bfloat16>(idx_cache_elems);
        mtp->d_idx_q_in   = mtp->idx_multi_head ? mtp->alloc_gpu<__nv_bfloat16>(H) : nullptr;
        mtp->d_idx_q      = mtp->alloc_gpu<__nv_bfloat16>((size_t)mtp->idx_n_heads * mtp->idx_head_dim);
        mtp->d_idx_k      = mtp->alloc_gpu<__nv_bfloat16>(mtp->idx_head_dim);
        mtp->d_idx_w      = mtp->idx_multi_head ? mtp->alloc_gpu<__nv_bfloat16>(mtp->idx_n_heads) : nullptr;
        mtp->d_idx_scores = mtp->alloc_gpu<float>(mtp->max_ctx);
        mtp->d_idx_topk   = mtp->alloc_gpu<int32_t>(mtp->idx_topk);
        mtp->d_idx_valid  = mtp->alloc_gpu<int32_t>(1u);
        if (mtp->idx_k_cache)  cudaMemset(mtp->idx_k_cache,  0, idx_cache_elems * sizeof(__nv_bfloat16));
        if (mtp->d_idx_q_in)   cudaMemset(mtp->d_idx_q_in,   0, H * sizeof(__nv_bfloat16));
        if (mtp->d_idx_q)      cudaMemset(mtp->d_idx_q,      0, (size_t)mtp->idx_n_heads * mtp->idx_head_dim * sizeof(__nv_bfloat16));
        if (mtp->d_idx_k)      cudaMemset(mtp->d_idx_k,      0, mtp->idx_head_dim * sizeof(__nv_bfloat16));
        if (mtp->d_idx_w)      cudaMemset(mtp->d_idx_w,      0, mtp->idx_n_heads * sizeof(__nv_bfloat16));
        if (mtp->d_idx_scores) cudaMemset(mtp->d_idx_scores, 0, (size_t)mtp->max_ctx * sizeof(float));
        if (mtp->d_idx_topk)   cudaMemset(mtp->d_idx_topk,   0, (size_t)mtp->idx_topk * sizeof(int32_t));
        if (mtp->d_idx_valid)  cudaMemset(mtp->d_idx_valid,  0, sizeof(int32_t));
    }

    if (mtp->d_greedy_sp) {
        M5SamplingParams greedy_arr[8]{};
        cudaMemcpy(mtp->d_greedy_sp, greedy_arr, 8u * sizeof(M5SamplingParams), cudaMemcpyHostToDevice);
    }
    mtp->slot_pos.assign(mtp->max_batch, 0u);
    mtp->slot_kv_start.assign(mtp->max_batch, UINT32_MAX);
    mtp->accept_ema.assign(mtp->max_batch, 0.75f);
    const bool gdp_ckpt_ok = (mtp->num_gdp_layers == 0u) ||
                             (mtp->d_gdp_ssm_ckpts && mtp->d_gdp_ssm_ptrs &&
                              (mtp->gdp_conv_elems == 0u || (mtp->d_gdp_conv_ckpts && mtp->d_gdp_conv_ptrs)));
    const bool idx_ok = !mtp->has_indexer ||
                        (mtp->idx_k_cache && mtp->d_idx_q && mtp->d_idx_k &&
                         mtp->d_idx_scores && mtp->d_idx_topk && mtp->d_idx_valid &&
                         (!mtp->idx_multi_head || (mtp->d_idx_q_in && mtp->d_idx_w)));
    mtp->ready = (mtp->k_cache && mtp->v_cache && mtp->d_h_alt && mtp->d_draft_seq &&
                  mtp->d_draft_sps && mtp->d_greedy_sp && gdp_ckpt_ok && idx_ok);
    return mtp;
}

void m5_mtp_destroy(M5MtpModule* mtp) {
    if (!mtp) return;
    for (uint32_t kd = 0u; kd < 4u; ++kd) {
        if (mtp->draft_graphs[kd].exec)  { cudaGraphExecDestroy(mtp->draft_graphs[kd].exec); mtp->draft_graphs[kd].exec  = nullptr; }
        if (mtp->draft_graphs[kd].graph) { cudaGraphDestroy(mtp->draft_graphs[kd].graph);    mtp->draft_graphs[kd].graph = nullptr; }
        mtp->draft_graphs[kd].failed = false;
        if (mtp->stoch_draft_graphs[kd].exec)  { cudaGraphExecDestroy(mtp->stoch_draft_graphs[kd].exec); mtp->stoch_draft_graphs[kd].exec  = nullptr; }
        if (mtp->stoch_draft_graphs[kd].graph) { cudaGraphDestroy(mtp->stoch_draft_graphs[kd].graph);    mtp->stoch_draft_graphs[kd].graph = nullptr; }
        mtp->stoch_draft_graphs[kd].failed = false;
    }
    if (mtp->h_mtp_meta)    { cudaFreeHost(mtp->h_mtp_meta);    mtp->h_mtp_meta    = nullptr; }
    if (mtp->h_draft_seq)   { cudaFreeHost(mtp->h_draft_seq);   mtp->h_draft_seq   = nullptr; }
    if (mtp->h_verify_toks) { cudaFreeHost(mtp->h_verify_toks); mtp->h_verify_toks = nullptr; }
    if (mtp->h_draft_sps)   { cudaFreeHost(mtp->h_draft_sps);   mtp->h_draft_sps   = nullptr; }
    if (mtp->h_stoch_out)   { cudaFreeHost(mtp->h_stoch_out);   mtp->h_stoch_out   = nullptr; }
    for (const M5MtpModule::GpuAlloc& a : mtp->gpu_allocs) {
        if (!a.ptr) continue;
        if (a.dev != 0) cudaSetDevice(a.dev);
        cudaFree(a.ptr);
        if (a.dev != 0) cudaSetDevice(0);
    }
    mtp->gpu_allocs.clear();
    delete mtp;
}

bool m5_mtp_arm_verify_checkpoints(const M5MtpModule* mtp, uint32_t verify_K) {
    if (!mtp || !mtp->ready) return false;
    if (mtp->num_gdp_layers == 0u) return true;
    if (verify_K < 2u || (verify_K - 1u) > mtp->gdp_ckpt_max_steps) return false;
    if (!mtp->d_gdp_ssm_ckpts || (mtp->gdp_conv_elems > 0u && !mtp->d_gdp_conv_ckpts)) return false;
    m5_gdp_arm_verify_checkpoints(mtp->d_gdp_ssm_ckpts, mtp->d_gdp_conv_ckpts,
                                  mtp->num_gdp_layers, mtp->gdp_ckpt_max_steps,
                                  mtp->gdp_ssm_elems, mtp->gdp_conv_elems);
    return true;
}

bool m5_mtp_warmup_draft_graphs(M5Engine* eng, M5MtpModule* mtp) {
    if (!eng || !mtp || !mtp->ready) return false;
    if (!eng->opts.use_cuda_graph) return true;
    if (mtp->d_draft_seq) cudaMemsetAsync(mtp->d_draft_seq, 0, 8u * sizeof(int32_t), eng->stream);
    if (mtp->d_mtp_meta)  cudaMemsetAsync(mtp->d_mtp_meta,  0, 4u * sizeof(uint32_t), eng->stream);
    if (mtp->d_h_seed)    cudaMemsetAsync(mtp->d_h_seed,    0, (size_t)mtp->hidden_size * sizeof(__nv_bfloat16), eng->stream);
    if (mtp->d_draft_sps) {
        M5SamplingParams warm_sp[4]{};
        for (uint32_t d = 0u; d < 4u; ++d) {
            warm_sp[d].temperature = 1.0f;
            warm_sp[d].min_p       = M5_DEFAULT_MIN_P;
            warm_sp[d].top_p       = 1.0f;
            warm_sp[d].top_k       = 0u;
        }
        cudaMemcpyAsync(mtp->d_draft_sps, warm_sp, 4u * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, eng->stream);
    }
    cudaStreamSynchronize(eng->stream);
    bool ok = true;
    const uint32_t max_kd = std::min(mtp->max_depth, 3u);
    for (uint32_t kd = 1u; kd <= max_kd; ++kd) {
        if (!ensure_mtp_draft_graph(eng, mtp, kd, false)) ok = false;
        if (!ensure_mtp_draft_graph(eng, mtp, kd, true))  ok = false;
    }
    return ok;
}

__nv_bfloat16* m5_mtp_slot_hidden_ptr(M5MtpModule* mtp) {
    return (mtp && mtp->ready) ? mtp->slot_hidden : nullptr;
}

void m5_mtp_note_ar_decode_slots(M5MtpModule* mtp, uint32_t B,
                                 const uint32_t* slot_ids,
                                 const uint32_t* new_positions) {
    if (!mtp || !mtp->ready || !slot_ids || !new_positions) return;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s < mtp->max_batch) {
            mtp->slot_pos[s]      = new_positions[b];
            /* AR decode does not populate MTP's own KV cache; reset kv_start so MTP-3
             * starts cleanly from the latest hidden state when draining back to B == 1. */
            mtp->slot_kv_start[s] = UINT32_MAX;
        }
    }
}

bool           m5_mtp_is_ready(const M5MtpModule* mtp)      { return mtp && mtp->ready; }
uint32_t       m5_mtp_depth(const M5MtpModule* mtp)         { return (mtp && mtp->ready) ? mtp->max_depth : 0u; }
bool           m5_mtp_is_adaptive(const M5MtpModule* mtp)   { return mtp && mtp->ready && mtp->adaptive; }
bool           m5_mtp_has_indexer(const M5MtpModule* mtp)   { return mtp && mtp->ready && mtp->has_indexer; }
M5WeightFormat m5_mtp_dense_format(const M5MtpModule* mtp)  { return mtp ? mtp->dense_format : M5_WEIGHT_BF16; }
double         m5_mtp_gpu_allocated_gb(const M5MtpModule* mtp) {
    return mtp ? (double)mtp->gpu_bytes / (1024.0 * 1024.0 * 1024.0) : 0.0;
}

void m5_mtp_reset_slot(M5MtpModule* mtp, uint32_t sess) {
    if (!mtp || sess >= mtp->max_batch) return;
    mtp->slot_pos[sess]      = 0u;
    mtp->slot_kv_start[sess] = UINT32_MAX;
    mtp->accept_ema[sess]    = 0.75f;
    const size_t kv_slot_elems = (size_t)mtp->max_ctx * mtp->head_dim;
    if (mtp->k_cache) {
        cudaMemsetAsync(mtp->k_cache + (size_t)sess * kv_slot_elems, 0,
                        kv_slot_elems * sizeof(__nv_bfloat16), mtp->stream);
    }
    if (mtp->v_cache) {
        cudaMemsetAsync(mtp->v_cache + (size_t)sess * kv_slot_elems, 0,
                        kv_slot_elems * sizeof(__nv_bfloat16), mtp->stream);
    }
    if (mtp->idx_k_cache) {
        const size_t idx_slot_elems = (size_t)mtp->max_ctx * mtp->idx_head_dim;
        cudaMemsetAsync(mtp->idx_k_cache + (size_t)sess * idx_slot_elems, 0,
                        idx_slot_elems * sizeof(__nv_bfloat16), mtp->stream);
    }
    if (mtp->slot_hidden) {
        cudaMemsetAsync(mtp->slot_hidden + (size_t)sess * mtp->hidden_size, 0,
                        (size_t)mtp->hidden_size * sizeof(__nv_bfloat16), mtp->stream);
    }
}

uint32_t m5_mtp_slot_pos(const M5MtpModule* mtp, uint32_t sess) {
    if (!mtp || sess >= mtp->max_batch) return 0u;
    /* Scheduler contract: mtp_slot_pos(sess) == sess_pos(sess) - 1 when synchronized. */
    return (mtp->slot_pos[sess] > 0u) ? (mtp->slot_pos[sess] - 1u) : 0u;
}

size_t m5_mtp_snapshot_bytes(const M5MtpModule* mtp) {
    if (!mtp || !mtp->ready) return 0u;
    return (size_t)mtp->hidden_size * sizeof(__nv_bfloat16) + sizeof(uint32_t);
}

bool m5_mtp_save_slot_state(const M5MtpModule* mtp, uint32_t sess, void* dst_host_buf) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch || !dst_host_buf) return false;
    uint8_t* p = static_cast<uint8_t*>(dst_host_buf);
    const size_t hb = (size_t)mtp->hidden_size * sizeof(__nv_bfloat16);
    cudaMemcpyAsync(p, mtp->slot_hidden + (size_t)sess * mtp->hidden_size, hb,
                    cudaMemcpyDeviceToHost, mtp->stream);
    cudaStreamSynchronize(mtp->stream);
    std::memcpy(p + hb, &mtp->slot_pos[sess], sizeof(uint32_t));
    return true;
}

bool m5_mtp_restore_slot_state(M5MtpModule* mtp, uint32_t sess,
                               const void* src_host_buf, uint32_t restored_pos) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch || !src_host_buf) return false;
    const uint8_t* p = static_cast<const uint8_t*>(src_host_buf);
    const size_t hb = (size_t)mtp->hidden_size * sizeof(__nv_bfloat16);
    cudaMemcpyAsync(mtp->slot_hidden + (size_t)sess * mtp->hidden_size, p, hb,
                    cudaMemcpyHostToDevice, mtp->stream);
    cudaStreamSynchronize(mtp->stream);
    mtp->slot_pos[sess]      = restored_pos;
    mtp->slot_kv_start[sess] = UINT32_MAX;
    return true;
}

void m5_mtp_update_slot_hidden(M5MtpModule* mtp, uint32_t sess, const void* d_hidden_bf16, uint32_t pos) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch || !d_hidden_bf16) return;
    cudaMemcpyAsync(mtp->slot_hidden + (size_t)sess * mtp->hidden_size, d_hidden_bf16,
                    (size_t)mtp->hidden_size * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, mtp->stream);
    mtp->slot_pos[sess]      = pos;
    mtp->slot_kv_start[sess] = UINT32_MAX;
}

bool m5_mtp_run_spec_step_slot0(M5Engine* eng, M5MtpModule* mtp,
                                int32_t cur_tok, uint32_t max_emit, bool allow_mtp,
                                int32_t* out_tokens, uint32_t* out_count,
                                uint64_t* out_drafted, uint64_t* out_accepted,
                                const M5SamplingParams* sampling) {
    if (!eng || !mtp || !mtp->ready || !out_tokens || !out_count) return false;
    uint32_t cnt = 0u;
    uint64_t d = 0ull, a = 0ull;
    const bool ok = run_slot_spec_transactional(
        eng, mtp, 0u, cur_tok, max_emit, 0u, allow_mtp,
        out_tokens, cnt, d, a, sampling);
    if (!ok) return false;
    *out_count = cnt;
    if (out_drafted)  *out_drafted  = d;
    if (out_accepted) *out_accepted = a;
    return true;
}

bool m5_mtp_run_spec_step_batch(M5Engine* eng, M5MtpModule* mtp,
                                uint32_t B, const uint32_t* slot_ids,
                                const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                                uint32_t req_kd, int32_t* out_tokens_stride8, uint32_t* out_counts,
                                uint64_t* out_drafted, uint64_t* out_accepted, uint32_t* out_used_kd,
                                const M5SamplingParams* sampling_params) {
    if (!eng || !mtp || !mtp->ready || B == 0u || !slot_ids || !input_tokens ||
        !out_tokens_stride8 || !out_counts) {
        return false;
    }

    /* Dynamic Runtime Serving Policy:
     *   - B == 1: Fork-Join MTP-3 CUDA Graph (maximum single-user tok/s)
     *   - B >= M5_MTP_BATCH_AR_THRESHOLD: true batched B-slot Fork-Join AR decode CUDA Graph
     *     (reads 50.6 GiB model weights ONCE across all B users while keeping mtp->slot_hidden
     *      and mtp->slot_pos synchronized in-graph so draining back to B == 1 seamlessly
     *      re-engages MTP-3 with 100% bit-exact accuracy and lazy_graph_captures == 0). */
    if (B >= M5_MTP_BATCH_AR_THRESHOLD) {
        std::vector<int32_t> ar_toks(B, 0);
        if (!m5_engine_decode_slots(eng, B, slot_ids, input_tokens, sampling_params, ar_toks.data())) {
            return false;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            out_tokens_stride8[(size_t)b * 8u] = ar_toks[b];
            out_counts[b] = 1u;
        }
        if (out_drafted)  *out_drafted  = 0ull;
        if (out_accepted) *out_accepted = 0ull;
        if (out_used_kd)  *out_used_kd  = 1u;
        return true;
    }

    uint64_t total_d = 0ull, total_a = 0ull;
    const uint32_t default_max_emit = 1u + mtp->max_depth;
    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t cnt = 0u;
        const M5SamplingParams* sp = sampling_params ? &sampling_params[b] : nullptr;
        const uint32_t max_emit = max_emit_per_slot ? max_emit_per_slot[b] : default_max_emit;
        if (!run_slot_spec_transactional(
                eng, mtp, slot_ids[b], input_tokens[b], max_emit, req_kd, true,
                out_tokens_stride8 + (size_t)b * 8u, cnt, total_d, total_a, sp)) {
            return false;
        }
        out_counts[b] = cnt;
    }
    if (out_drafted)  *out_drafted  = total_d;
    if (out_accepted) *out_accepted = total_a;
    if (out_used_kd)  *out_used_kd  = (req_kd > 0u) ? std::min(req_kd, mtp->max_depth) : mtp->max_depth;
    return true;
}
