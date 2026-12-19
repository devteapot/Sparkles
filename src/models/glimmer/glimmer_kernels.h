#pragma once
/*
 * Pure Host Kernel Launcher Declarations for Muse-Glimmer-1.5-30B.
 *
 * ZERO __device__ / __global__ definitions in this header so host-only TUs
 * (glimmer_engine.cu, glimmer_loader.cu) can invoke specialized SM121 kernels
 * across modular translation units without -rdc=true.
 */

#include "glimmer_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sparkles {
namespace glimmer {

/* Extensible linear weight descriptor (native BF16 and ModelOpt NVFP4 block-16). */
struct GlimmerLinearWeight {
    GlimmerWeightFormat format      = GLIMMER_WEIGHT_BF16;
    uint32_t            rows        = 0u;
    uint32_t            cols        = 0u;
    void*               data        = nullptr; /* BF16 [rows, cols] or NVFP4 U8 [rows, cols / 2] */
    uint8_t*            scale       = nullptr; /* NVFP4 F8_E4M3 [rows, cols / 16] block scales */
    float*              scale_f32   = nullptr; /* Optional per-row weight_scale_2 [rows] if fused segments differ */
    float               scale2      = 1.0f;    /* Shared per-tensor weight_scale_2 (amax / 2688.0) */
    float               input_scale = 0.0f;    /* Optional ModelOpt input_scale (ready for Phase 3 W4A4 prefill) */
};

/* ============================================================================
 * 1. Core Kernels (kernels_core.cu)
 * ============================================================================ */

/* MuseGlimmerTextNormedEmbedding: lookup embed_table[tok] + weightless RMSNorm (eps=1e-5). */
void launch_embed_normed(
    const __nv_bfloat16* embed_table,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps,
    cudaStream_t stream);

/* Native ModelOpt NVFP4 Normed Embedding: dequantize U8 [V, H/2] + F8_E4M3 [V, H/16] * scale2
 * to FP32, apply weightless RMSNorm (eps=1e-5), and write BF16 [T, H]. */
void launch_embed_normed_nvfp4(
    const uint8_t* embed_w,
    const uint8_t* embed_s,
    float scale2,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps,
    cudaStream_t stream);

/* Centered RMSNorm (1 + w) or Standard RMSNorm (w): BF16 -> BF16. */
void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    uint32_t T, uint32_t D,
    float eps,
    bool centered_weight,
    cudaStream_t stream);

/* Fused Centered RMSNorm (1 + w, post_norm_eps) + Residual Add:
 *   residual[t, d] = bf16(residual[t, d] + CenteredRMSNorm(sub[t], w, eps)[d]). */
void launch_centered_rmsnorm_residual_add_bf16(
    __nv_bfloat16* residual,
    const __nv_bfloat16* sub,
    const __nv_bfloat16* w,
    uint32_t T, uint32_t D,
    float eps,
    cudaStream_t stream);

/* Fused Split-GateUp SwiGLU activation:
 *   gate_up[T, 2*I] -> act[T, I] = bf16(bf16(silu(gate)) * up). */
void launch_swiglu_split_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* act,
    uint32_t T, uint32_t I,
    cudaStream_t stream);

/* Coalesced SM121 BF16 GEMV / small-M matmul (M = 1..4):
 *   Y[M, N] = X[M, K] @ W[N, K]^T (BF16 or FP32 output). */
void launch_bf16_gemv_bf16(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream);

void launch_bf16_gemv_f32(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream);

/* Coalesced SM121 ModelOpt NVFP4 GEMV / small-M matmul (M = 1..4, block-16 E2M1 x E4M3 x scale2):
 *   Y[M, N] = X[M, K] @ W_nvfp4[N, K]^T (BF16 or FP32 output).
 *   If row_scale2 != nullptr, multiplies row r by row_scale2[r]; otherwise uses scalar scale2. */
void launch_nvfp4_gemv_bf16(
    const __nv_bfloat16* X,
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    __nv_bfloat16* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream);

void launch_nvfp4_gemv_f32(
    const __nv_bfloat16* X,
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    float* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream);

/* Streaming SM121 ModelOpt NVFP4 -> BF16 dequantization for M > 4 cuBLAS BF16 Tensor Core prefill:
 *   dst[r, c] = bf16(e2m1(W_packed[r, c/2]) * e4m3(W_scale[r, c/16]) * row_s2). */
void launch_dequant_nvfp4_to_bf16(
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    __nv_bfloat16* dst,
    uint32_t N, uint32_t K,
    cudaStream_t stream);

/* Post-LM-head scaling + softcap in-place on FP32 logits[B, V]:
 *   v = logits[i] * output_multiplier;
 *   if (softcap > 0.0f) v = softcap * tanh(v / softcap). */
void launch_logit_scale_softcap(
    float* logits_fp32,
    uint32_t B, uint32_t V,
    float output_multiplier,
    float softcap,
    cudaStream_t stream);

/* Exact batched token sampler: greedy, temperature, top-k, top-p, min-p, presence penalty. */
void launch_sample_tokens(
    const float* logits_fp32,
    uint32_t B, uint32_t V,
    const GlimmerSamplingParams* d_params,
    int32_t* d_out_tokens,
    uint32_t* d_seen_masks,
    const uint32_t* d_slot_ids,
    uint32_t mask_words,
    cudaStream_t stream);

/* Compute exact natural log P(target_tokens[b] | logits[b]) for each row b in [0..B-1]. */
void launch_compute_target_logprobs(
    const float* logits_fp32,
    const int32_t* d_targets,
    float* d_out_logprobs,
    uint32_t B, uint32_t V,
    cudaStream_t stream);

/* ============================================================================
 * 2. Attention & KV Cache Kernels (kernels_attn.cu)
 * ============================================================================ */

static constexpr uint32_t GLIMMER_ATTN_MAX_SPLITS = 16u;

/* Fused split(Q,K,V,Gate) + weightless per-head QK-Norm (q *= qk_scale_factor) + optional RoPE.
 * If inv_freq_f64 == nullptr => NoPE (skips RoPE completely).
 * If d_positions == nullptr  => uses pos = start_pos + t. */
void launch_split_qkvg_qknorm_rope(
    const __nv_bfloat16* qkvg,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    __nv_bfloat16* g_out,
    const uint32_t* d_positions,
    uint32_t start_pos,
    const double* inv_freq_f64,
    uint32_t T, uint32_t Hq, uint32_t Hkv, uint32_t D,
    float rms_eps, float qk_scale_factor,
    cudaStream_t stream);

/* Full-attention paged KV cache writes.
 * Pool layout: [page_id, full_layer_idx, tok_in_page, hkv, head_dim] (BF16). */
void launch_full_kv_write_prefill(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_pool,
    __nv_bfloat16* v_pool,
    const int32_t* page_table,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t Hkv, uint32_t D,
    cudaStream_t stream);

void launch_full_kv_write_decode(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_pool,
    __nv_bfloat16* v_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t Hkv, uint32_t D,
    cudaStream_t stream);

/* SWA ring-buffer KV cache writes.
 * Ring layout: [sess, swa_layer_idx, ring_slot (pos % W), hkv, head_dim] (BF16). */
void launch_swa_kv_write_prefill(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* swa_k_pool,
    __nv_bfloat16* swa_v_pool,
    uint32_t sess, uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t window, uint32_t Hkv, uint32_t D,
    cudaStream_t stream);

void launch_swa_kv_write_decode(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* swa_k_pool,
    __nv_bfloat16* swa_v_pool,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t B, uint32_t window, uint32_t Hkv, uint32_t D,
    cudaStream_t stream);

/* Prefill Full-Attention (paged KV, causal [0..start_pos+t], fused * sigmoid(g) output gate). */
void launch_attn_prefill_full(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const __nv_bfloat16* k_pool,
    const __nv_bfloat16* v_pool,
    const int32_t* page_table,
    __nv_bfloat16* out,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream);

/* Prefill SWA Attention (ring KV for k < start_pos + current-chunk k_cur/v_cur for k >= start_pos,
 * causal window [max(0, q_pos - W + 1)..q_pos], fused * sigmoid(g) output gate). */
void launch_attn_prefill_swa(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const __nv_bfloat16* k_cur,
    const __nv_bfloat16* v_cur,
    const __nv_bfloat16* swa_k_pool,
    const __nv_bfloat16* swa_v_pool,
    __nv_bfloat16* out,
    uint32_t sess, uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t window, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream);

/* Batched Decode Full-Attention (paged KV, optional Split-KV, fused * sigmoid(g) output gate). */
void launch_attn_decode_full(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const __nv_bfloat16* k_pool,
    const __nv_bfloat16* v_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    __nv_bfloat16* out,
    float* split_o,      /* [B, Hq, max_splits, D] or nullptr if n_splits==1 */
    float* split_m,      /* [B, Hq, max_splits] */
    float* split_l,      /* [B, Hq, max_splits] */
    uint32_t n_splits,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream);

/* Batched Decode SWA Attention (ring KV, causal window [max(0, pos-W+1)..pos], optional Split-KV,
 * fused * sigmoid(g) output gate). */
void launch_attn_decode_swa(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const __nv_bfloat16* swa_k_pool,
    const __nv_bfloat16* swa_v_pool,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    __nv_bfloat16* out,
    float* split_o,
    float* split_m,
    float* split_l,
    uint32_t n_splits,
    uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t B, uint32_t window, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream);

} /* namespace glimmer */
} /* namespace sparkles */
