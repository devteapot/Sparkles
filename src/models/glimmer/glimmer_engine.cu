/*
 * Forward Execution Runtime for Muse-Glimmer-1.5-30B (`--arch glimmer`).
 *
 * Implements the exact MuseGlimmerForConditionalGeneration text-trunk forward pass:
 *   1. MuseGlimmerTextNormedEmbedding (weightless RMSNorm, eps=1e-5)
 *   2. 52 layers (3:1 SWA RoPE theta=500k W=2048 : Full NoPE):
 *      - CenteredRMSNorm (1 + w, eps=1e-5)
 *      - Q, K, V, Gate projections + Weightless QK-Norm (Q *= 3.87) + RoPE/NoPE
 *      - Demand-paged Full KV & per-session SWA Ring KV + Online-Softmax GQA + * sigmoid(Gate)
 *      - O projection + CenteredRMSNorm (1 + w, post_norm_eps=1e-8) + residual add
 *      - CenteredRMSNorm (1 + w, eps=1e-5) + SwiGLU MLP + CenteredRMSNorm (1 + w, 1e-8) + residual add
 *   3. StandardRMSNorm (w, NOT 1 + w, eps=1e-5) + LM Head (FP32)
 *   4. logits = logits * output_multiplier; softcap * tanh(logits / softcap)
 */

#include "glimmer_engine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace sparkles::glimmer;

namespace {

std::atomic<bool> g_glimmer_debug_layers{false};

inline float bf16_bits_to_f32(uint16_t u) {
    const uint32_t bits = ((uint32_t)u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

void debug_print_bf16_stats(cudaStream_t st, int layer_idx, const char* tag,
                            const __nv_bfloat16* d_buf, uint32_t T, uint32_t H) {
    if (!d_buf || T == 0u || H == 0u) return;
    std::vector<uint16_t> row(H, 0u);
    if (cudaStreamSynchronize(st) != cudaSuccess) return;
    if (cudaMemcpy(row.data(), d_buf + (size_t)(T - 1u) * H,
                   (size_t)H * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    double sq = 0.0;
    double max_abs = 0.0;
    for (uint32_t i = 0u; i < H; ++i) {
        const double v = (double)bf16_bits_to_f32(row[i]);
        sq += v * v;
        const double av = std::fabs(v);
        if (av > max_abs) max_abs = av;
    }
    const float h0 = (H > 0u) ? bf16_bits_to_f32(row[0]) : 0.0f;
    const float h1 = (H > 1u) ? bf16_bits_to_f32(row[1]) : 0.0f;
    const float h2 = (H > 2u) ? bf16_bits_to_f32(row[2]) : 0.0f;
    const float h3 = (H > 3u) ? bf16_bits_to_f32(row[3]) : 0.0f;
    std::fprintf(stderr,
                 "[GLIMMER DBG L=%2d %-20s] l2=%.4f rms=%.5f max_abs=%.4f head4=[%.4f, %.4f, %.4f, %.4f]\n",
                 layer_idx, tag, std::sqrt(sq), std::sqrt(sq / (double)H), max_abs,
                 h0, h1, h2, h3);
}

/* Tiled NVFP4 -> BF16 dequant + cuBLAS BF16 Tensor Core prefill GEMM (M > 4).
 * Bounds scratch strictly to eng->dequant_scratch_elems (<= 256 MiB) while matching
 * exact W4A16 NVFP4 dequant math. */
bool linear_nvfp4_cublas_tiled(GlimmerEngine* eng,
                               const __nv_bfloat16* X,
                               const GlimmerLinearWeight& W,
                               void* Y_raw,
                               cudaDataType_t out_dtype,
                               size_t out_elem_bytes,
                               uint32_t M) {
    if (!eng->d_dequant_scratch || eng->dequant_scratch_elems < (size_t)W.cols) {
        return false;
    }
    const uint8_t* w_pk = static_cast<const uint8_t*>(W.data);
    const uint8_t* w_sc = W.scale;
    const size_t half_k = (size_t)(W.cols >> 1);
    const size_t blk_k  = (size_t)(W.cols >> 4);

    uint32_t max_rows = (uint32_t)std::min<size_t>(W.rows, eng->dequant_scratch_elems / (size_t)W.cols);
    if (max_rows == 0u) return false;
    if (max_rows < W.rows && max_rows >= 16u) {
        max_rows &= ~15u; /* Keep Y + row0 32B/64B aligned for Tensor Core epilogue */
    }

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    uint8_t* y_bytes  = static_cast<uint8_t*>(Y_raw);

    for (uint32_t row0 = 0u; row0 < W.rows; row0 += max_rows) {
        const uint32_t n_tile = std::min(max_rows, W.rows - row0);
        const uint8_t* pk_tile = w_pk + (size_t)row0 * half_k;
        const uint8_t* sc_tile = w_sc + (size_t)row0 * blk_k;
        const float*   s2_tile = W.scale_f32 ? (W.scale_f32 + row0) : nullptr;

        launch_dequant_nvfp4_to_bf16(
            pk_tile, sc_tile, W.scale2, s2_tile,
            eng->d_dequant_scratch, n_tile, W.cols, eng->stream);

        const cublasStatus_t st = cublasGemmEx(
            eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)n_tile, (int)M, (int)W.cols,
            &alpha,
            eng->d_dequant_scratch, CUDA_R_16BF, (int)W.cols,
            X,                      CUDA_R_16BF, (int)W.cols,
            &beta,
            y_bytes + (size_t)row0 * out_elem_bytes, out_dtype, (int)W.rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

/* Linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (BF16 -> BF16, dispatches BF16 vs NVFP4). */
bool linear_forward_bf16(GlimmerEngine* eng,
                         const __nv_bfloat16* X,
                         const GlimmerLinearWeight& W,
                         __nv_bfloat16* Y,
                         uint32_t M) {
    if (M == 0u || W.rows == 0u || W.cols == 0u) return true;
    if (W.format == GLIMMER_WEIGHT_NVFP4) {
        if (M <= 4u) {
            launch_nvfp4_gemv_bf16(
                X, static_cast<const uint8_t*>(W.data), W.scale,
                W.scale2, W.scale_f32, Y, M, W.rows, W.cols, eng->stream);
            return true;
        }
        return linear_nvfp4_cublas_tiled(eng, X, W, Y, CUDA_R_16BF, sizeof(__nv_bfloat16), M);
    }
    if (W.format != GLIMMER_WEIGHT_BF16) return false;
    const __nv_bfloat16* w_ptr = static_cast<const __nv_bfloat16*>(W.data);
    if (M <= 4u) {
        launch_bf16_gemv_bf16(X, w_ptr, Y, M, W.rows, W.cols, eng->stream);
        return true;
    }
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        (int)W.rows, (int)M, (int)W.cols,
        &alpha,
        w_ptr, CUDA_R_16BF, (int)W.cols,
        X,     CUDA_R_16BF, (int)W.cols,
        &beta,
        Y,     CUDA_R_16BF, (int)W.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return st == CUBLAS_STATUS_SUCCESS;
}

/* Linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (BF16 -> FP32, used for LM head). */
bool linear_forward_f32(GlimmerEngine* eng,
                        const __nv_bfloat16* X,
                        const GlimmerLinearWeight& W,
                        float* Y,
                        uint32_t M) {
    if (M == 0u || W.rows == 0u || W.cols == 0u) return true;
    if (W.format == GLIMMER_WEIGHT_NVFP4) {
        if (M <= 4u) {
            launch_nvfp4_gemv_f32(
                X, static_cast<const uint8_t*>(W.data), W.scale,
                W.scale2, W.scale_f32, Y, M, W.rows, W.cols, eng->stream);
            return true;
        }
        return linear_nvfp4_cublas_tiled(eng, X, W, Y, CUDA_R_32F, sizeof(float), M);
    }
    if (W.format != GLIMMER_WEIGHT_BF16) return false;
    const __nv_bfloat16* w_ptr = static_cast<const __nv_bfloat16*>(W.data);
    if (M <= 4u) {
        launch_bf16_gemv_f32(X, w_ptr, Y, M, W.rows, W.cols, eng->stream);
        return true;
    }
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        (int)W.rows, (int)M, (int)W.cols,
        &alpha,
        w_ptr, CUDA_R_16BF, (int)W.cols,
        X,     CUDA_R_16BF, (int)W.cols,
        &beta,
        Y,     CUDA_R_32F,  (int)W.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return st == CUBLAS_STATUS_SUCCESS;
}

uint32_t choose_decode_splits(uint32_t max_len, uint32_t B) {
    if (max_len < 256u || B >= 8u) return 1u;
    if (max_len >= 4096u && B == 1u) return 16u;
    if (max_len >= 1024u && B <= 2u) return 8u;
    return 4u;
}

/* Execute the 52-layer text trunk on d_tok_in[0..M-1], leaving post-final-layer hidden
 * states in eng->d_x[0..M-1, H]. */
bool forward_trunk(GlimmerEngine* eng,
                   uint32_t M,
                   bool is_prefill,
                   uint32_t sess_prefill,
                   uint32_t start_pos,
                   uint32_t decode_max_pos,
                   bool debug_layers) {
    const GlimmerModelConfig& cfg = eng->cfg;
    const uint32_t H   = cfg.hidden_size;
    const uint32_t I   = cfg.intermediate_size;
    const uint32_t Hq  = cfg.num_attention_heads;
    const uint32_t Hkv = cfg.num_key_value_heads;
    const uint32_t D   = cfg.head_dim;
    const uint32_t V   = cfg.vocab_size;

    cudaStream_t st = eng->stream;

    /* 1. Normed embedding (weightless RMSNorm, eps = rms_norm_eps) */
    if (eng->embed_format == GLIMMER_WEIGHT_NVFP4) {
        launch_embed_normed_nvfp4(eng->d_embed_nvfp4_w, eng->d_embed_nvfp4_s, eng->embed_nvfp4_s2,
                                  eng->d_tok_in, eng->d_x, M, H, V, cfg.rms_norm_eps, st);
    } else {
        launch_embed_normed(eng->d_embed_tokens, eng->d_tok_in, eng->d_x,
                            M, H, V, cfg.rms_norm_eps, st);
    }
    if (debug_layers) {
        debug_print_bf16_stats(st, -1, "embed_normed", eng->d_x, M, H);
    }

    __nv_bfloat16* full_k = static_cast<__nv_bfloat16*>(eng->full_k_slab.data());
    __nv_bfloat16* full_v = static_cast<__nv_bfloat16*>(eng->full_v_slab.data());
    __nv_bfloat16* swa_k  = static_cast<__nv_bfloat16*>(eng->swa_k_slab.data());
    __nv_bfloat16* swa_v  = static_cast<__nv_bfloat16*>(eng->swa_v_slab.data());

    const int32_t* pt_prefill = eng->d_page_tables + (size_t)sess_prefill * eng->max_pages_per_seq;
    const uint32_t full_splits = (!is_prefill && D == 128u)
        ? choose_decode_splits(decode_max_pos + 1u, M) : 1u;
    const uint32_t swa_splits  = (!is_prefill && D == 128u)
        ? choose_decode_splits(std::min(decode_max_pos + 1u, cfg.sliding_window), M) : 1u;

    /* 2. Transformer layers */
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const GlimmerLayerWeights& lw = eng->layers[l];

        /* 2a. Pre-attention CenteredRMSNorm (1 + w, rms_norm_eps) */
        launch_rmsnorm_bf16(eng->d_x, lw.input_layernorm, eng->d_x_norm,
                            M, H, cfg.rms_norm_eps, /*centered_weight=*/true, st);

        /* 2b. Stacked Q, K, V, Gate projection */
        if (!linear_forward_bf16(eng, eng->d_x_norm, lw.qkvg_proj, eng->d_qkvg, M)) {
            return false;
        }

        /* 2c. Fused split + weightless QK-Norm (Q *= qk_scale_factor) + RoPE/NoPE */
        launch_split_qkvg_qknorm_rope(
            eng->d_qkvg, eng->d_q, eng->d_k, eng->d_v, eng->d_g,
            is_prefill ? nullptr : eng->d_pos_in,
            start_pos,
            lw.d_inv_freq_f64,
            M, Hq, Hkv, D,
            cfg.rms_norm_eps, cfg.qk_scale_factor, st);

        /* 2d. KV Cache Write + Attention + Fused * sigmoid(Gate) */
        if (lw.layer_type == GLIMMER_LAYER_FULL_ATTN) {
            if (is_prefill) {
                launch_full_kv_write_prefill(
                    eng->d_k, eng->d_v, full_k, full_v, pt_prefill,
                    lw.kind_layer_idx, eng->num_full_layers,
                    start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                launch_attn_prefill_full(
                    eng->d_q, eng->d_g, full_k, full_v, pt_prefill, eng->d_attn_out,
                    lw.kind_layer_idx, eng->num_full_layers,
                    start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
            } else {
                launch_full_kv_write_decode(
                    eng->d_k, eng->d_v, full_k, full_v,
                    eng->d_page_tables, eng->d_slot_in, eng->d_pos_in,
                    lw.kind_layer_idx, eng->num_full_layers,
                    M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                launch_attn_decode_full(
                    eng->d_q, eng->d_g, full_k, full_v,
                    eng->d_page_tables, eng->d_slot_in, eng->d_pos_in, eng->d_attn_out,
                    eng->d_split_o, eng->d_split_m, eng->d_split_l, full_splits,
                    lw.kind_layer_idx, eng->num_full_layers,
                    M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
            }
        } else {
            if (is_prefill) {
                /* Run SWA prefill BEFORE overwriting ring so any chunk T > W is 100% exact! */
                launch_attn_prefill_swa(
                    eng->d_q, eng->d_g, eng->d_k, eng->d_v, swa_k, swa_v, eng->d_attn_out,
                    sess_prefill, lw.kind_layer_idx, eng->num_swa_layers,
                    start_pos, M, cfg.sliding_window, Hq, Hkv, D, st);
                launch_swa_kv_write_prefill(
                    eng->d_k, eng->d_v, swa_k, swa_v,
                    sess_prefill, lw.kind_layer_idx, eng->num_swa_layers,
                    start_pos, M, cfg.sliding_window, Hkv, D, st);
            } else {
                launch_swa_kv_write_decode(
                    eng->d_k, eng->d_v, swa_k, swa_v,
                    eng->d_slot_in, eng->d_pos_in,
                    lw.kind_layer_idx, eng->num_swa_layers,
                    M, cfg.sliding_window, Hkv, D, st);
                launch_attn_decode_swa(
                    eng->d_q, eng->d_g, swa_k, swa_v,
                    eng->d_slot_in, eng->d_pos_in, eng->d_attn_out,
                    eng->d_split_o, eng->d_split_m, eng->d_split_l, swa_splits,
                    lw.kind_layer_idx, eng->num_swa_layers,
                    M, cfg.sliding_window, Hq, Hkv, D, st);
            }
        }

        /* 2e. Output projection + Post-Attention CenteredRMSNorm (1+w, 1e-8) + Residual Add */
        if (!linear_forward_bf16(eng, eng->d_attn_out, lw.o_proj, eng->d_sub_out, M)) {
            return false;
        }
        launch_centered_rmsnorm_residual_add_bf16(
            eng->d_x, eng->d_sub_out, lw.post_attention_layernorm,
            M, H, cfg.post_norm_eps, st);

        if (debug_layers) {
            debug_print_bf16_stats(st, (int)l,
                (lw.layer_type == GLIMMER_LAYER_FULL_ATTN) ? "after_full_attn" : "after_swa_attn",
                eng->d_x, M, H);
        }

        /* 2f. Pre-FFN CenteredRMSNorm (1 + w, rms_norm_eps) */
        launch_rmsnorm_bf16(eng->d_x, lw.pre_feedforward_layernorm, eng->d_x_norm,
                            M, H, cfg.rms_norm_eps, /*centered_weight=*/true, st);

        /* 2g. Stacked Gate+Up projection + SwiGLU + Down projection */
        if (!linear_forward_bf16(eng, eng->d_x_norm, lw.gate_up_proj, eng->d_mlp_gate_up, M)) {
            return false;
        }
        launch_swiglu_split_bf16(eng->d_mlp_gate_up, eng->d_mlp_act, M, I, st);
        if (!linear_forward_bf16(eng, eng->d_mlp_act, lw.down_proj, eng->d_sub_out, M)) {
            return false;
        }

        /* 2h. Post-FFN CenteredRMSNorm (1 + w, post_norm_eps) + Residual Add */
        launch_centered_rmsnorm_residual_add_bf16(
            eng->d_x, eng->d_sub_out, lw.post_feedforward_layernorm,
            M, H, cfg.post_norm_eps, st);

        if (debug_layers) {
            debug_print_bf16_stats(st, (int)l, "after_mlp", eng->d_x, M, H);
        }
    }

    return true;
}

/* Compute final StandardRMSNorm (w, NOT 1+w) + LM head + output_multiplier + softcap
 * for M contiguous hidden vectors src_x[M, H] -> dst_logits[M, V]. */
bool compute_logits_from_hidden(GlimmerEngine* eng,
                                const __nv_bfloat16* src_x,
                                float* dst_logits,
                                uint32_t M,
                                bool debug_final) {
    const GlimmerModelConfig& cfg = eng->cfg;
    cudaStream_t st = eng->stream;

    launch_rmsnorm_bf16(src_x, eng->d_final_norm, eng->d_x_norm,
                        M, cfg.hidden_size, cfg.rms_norm_eps, /*centered_weight=*/false, st);
    if (debug_final) {
        debug_print_bf16_stats(st, (int)cfg.num_hidden_layers, "final_norm",
                               eng->d_x_norm, M, cfg.hidden_size);
    }
    if (!linear_forward_f32(eng, eng->d_x_norm, eng->lm_head, dst_logits, M)) {
        return false;
    }
    launch_logit_scale_softcap(dst_logits, M, cfg.vocab_size,
                               cfg.output_multiplier, cfg.final_logit_softcapping, st);
    return true;
}

} /* anonymous namespace */

void glimmer_engine_set_debug_layers(GlimmerEngine* eng, bool enabled) {
    (void)eng;
    g_glimmer_debug_layers.store(enabled, std::memory_order_release);
}

bool glimmer_engine_get_logits_fp32(GlimmerEngine* eng, uint32_t sess, float* host_out_vocab) {
    if (!eng || !host_out_vocab || sess >= eng->opts.max_batch) return false;
    const size_t V = eng->cfg.vocab_size;
    if (cudaStreamSynchronize(eng->stream) != cudaSuccess) return false;
    return cudaMemcpy(host_out_vocab, eng->d_logits + (size_t)sess * V,
                      V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool glimmer_engine_prefill_chunk(GlimmerEngine* eng,
                                  uint32_t sess,
                                  const int32_t* tokens,
                                  uint32_t T,
                                  bool compute_next_token,
                                  const GlimmerSamplingParams* sampling,
                                  int32_t* next_token_out) {
    if (!eng || sess >= eng->opts.max_batch || !tokens || T == 0u || T > eng->max_M) {
        return false;
    }
    const uint32_t start_pos = eng->h_session_pos[sess];
    if (start_pos + T > eng->opts.max_ctx) return false;
    if (!eng->ensure_session_kv_mapped(sess, start_pos + T, eng->stream)) return false;

    if (cudaMemcpyAsync(eng->d_tok_in, tokens, (size_t)T * sizeof(int32_t),
                        cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        return false;
    }

    const bool dbg = g_glimmer_debug_layers.load(std::memory_order_acquire);
    if (!forward_trunk(eng, T, /*is_prefill=*/true, sess, start_pos, 0u, dbg)) {
        return false;
    }
    eng->h_session_pos[sess] = start_pos + T;

    if (compute_next_token) {
        const size_t V = eng->cfg.vocab_size;
        const size_t H = eng->cfg.hidden_size;
        float* slot_logits = eng->d_logits + (size_t)sess * V;
        if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)(T - 1u) * H, slot_logits, 1u, dbg)) {
            return false;
        }
        const GlimmerSamplingParams sp = sampling ? *sampling : GlimmerSamplingParams{};
        if (cudaMemcpyAsync(eng->d_sample_params, &sp, sizeof(GlimmerSamplingParams),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
            cudaMemcpyAsync(eng->d_slot_in, &sess, sizeof(uint32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        launch_sample_tokens(slot_logits, 1u, (uint32_t)V,
                             eng->d_sample_params, eng->d_sample_out,
                             eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
        int32_t chosen = 0;
        if (cudaMemcpyAsync(&chosen, eng->d_sample_out, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            return false;
        }
        if (next_token_out) *next_token_out = chosen;
    }
    return true;
}

bool glimmer_engine_prefill_chunk_logprobs(GlimmerEngine* eng,
                                           uint32_t sess,
                                           const int32_t* tokens,
                                           uint32_t T,
                                           const int32_t* target_next_tokens,
                                           float* out_logprobs,
                                           bool compute_next_token,
                                           const GlimmerSamplingParams* sampling,
                                           int32_t* next_token_out,
                                           float* out_next_token_logprob) {
    if (!eng || sess >= eng->opts.max_batch || !tokens || T == 0u || T > eng->max_M) {
        return false;
    }
    const uint32_t start_pos = eng->h_session_pos[sess];
    if (start_pos + T > eng->opts.max_ctx) return false;
    if (!eng->ensure_session_kv_mapped(sess, start_pos + T, eng->stream)) return false;

    if (cudaMemcpyAsync(eng->d_tok_in, tokens, (size_t)T * sizeof(int32_t),
                        cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        return false;
    }

    const bool dbg = g_glimmer_debug_layers.load(std::memory_order_acquire);
    if (!forward_trunk(eng, T, /*is_prefill=*/true, sess, start_pos, 0u, dbg)) {
        return false;
    }
    eng->h_session_pos[sess] = start_pos + T;

    const size_t H = eng->cfg.hidden_size;
    const size_t V = eng->cfg.vocab_size;

    if (target_next_tokens && out_logprobs) {
        for (uint32_t i = 0u; i < T; ++i) {
            out_logprobs[i] = 0.0f;
            const int32_t tgt = target_next_tokens[i];
            if (tgt < 0 || (uint32_t)tgt >= V) continue;
            float* row_logits = eng->d_logits_tmp;
            if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)i * H, row_logits, 1u, false)) {
                return false;
            }
            if (cudaMemcpyAsync(eng->d_lp_targets, &tgt, sizeof(int32_t),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                return false;
            }
            launch_compute_target_logprobs(row_logits, eng->d_lp_targets, eng->d_lp_out,
                                           1u, (uint32_t)V, eng->stream);
            if (cudaMemcpyAsync(&out_logprobs[i], eng->d_lp_out, sizeof(float),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
                return false;
            }
        }
    }

    if (compute_next_token) {
        float* slot_logits = eng->d_logits + (size_t)sess * V;
        if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)(T - 1u) * H, slot_logits, 1u, dbg)) {
            return false;
        }
        const GlimmerSamplingParams sp = sampling ? *sampling : GlimmerSamplingParams{};
        if (cudaMemcpyAsync(eng->d_sample_params, &sp, sizeof(GlimmerSamplingParams),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
            cudaMemcpyAsync(eng->d_slot_in, &sess, sizeof(uint32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        launch_sample_tokens(slot_logits, 1u, (uint32_t)V,
                             eng->d_sample_params, eng->d_sample_out,
                             eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
        int32_t chosen = 0;
        if (cudaMemcpyAsync(&chosen, eng->d_sample_out, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            return false;
        }
        if (next_token_out) *next_token_out = chosen;

        if (out_next_token_logprob) {
            launch_compute_target_logprobs(slot_logits, eng->d_sample_out, eng->d_lp_out,
                                           1u, (uint32_t)V, eng->stream);
            if (cudaMemcpyAsync(out_next_token_logprob, eng->d_lp_out, sizeof(float),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaStreamSynchronize(eng->stream) != cudaSuccess) {
                return false;
            }
        }
    } else {
        if (cudaStreamSynchronize(eng->stream) != cudaSuccess) return false;
    }
    return true;
}

bool glimmer_engine_decode_slots(GlimmerEngine* eng,
                                 uint32_t B,
                                 const uint32_t* slot_ids,
                                 const int32_t* input_tokens,
                                 const GlimmerSamplingParams* sampling_params,
                                 int32_t* next_tokens_out) {
    if (!eng || B == 0u || B > eng->opts.max_batch || !slot_ids || !input_tokens || !next_tokens_out) {
        return false;
    }

    std::vector<uint32_t> h_pos(B);
    uint32_t max_pos = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        const uint32_t pos = eng->h_session_pos[s];
        if (pos >= eng->opts.max_ctx) return false;
        if (!eng->ensure_session_kv_mapped(s, pos + 1u, eng->stream)) return false;
        h_pos[b] = pos;
        if (pos > max_pos) max_pos = pos;
    }

    if (cudaMemcpyAsync(eng->d_tok_in,  input_tokens, (size_t)B * sizeof(int32_t),  cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_slot_in, slot_ids,     (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_pos_in,  h_pos.data(), (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        return false;
    }

    const bool dbg = g_glimmer_debug_layers.load(std::memory_order_acquire);
    if (!forward_trunk(eng, B, /*is_prefill=*/false, 0u, 0u, max_pos, dbg)) {
        return false;
    }

    for (uint32_t b = 0u; b < B; ++b) {
        eng->h_session_pos[slot_ids[b]] = h_pos[b] + 1u;
    }

    const size_t V = eng->cfg.vocab_size;
    float* batch_logits = (B == 1u) ? (eng->d_logits + (size_t)slot_ids[0] * V) : eng->d_logits_tmp;
    if (!compute_logits_from_hidden(eng, eng->d_x, batch_logits, B, dbg)) {
        return false;
    }

    if (B > 1u) {
        for (uint32_t b = 0u; b < B; ++b) {
            if (cudaMemcpyAsync(eng->d_logits + (size_t)slot_ids[b] * V,
                                batch_logits + (size_t)b * V,
                                V * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream) != cudaSuccess) {
                return false;
            }
        }
    }

    std::vector<GlimmerSamplingParams> h_sp(B);
    for (uint32_t b = 0u; b < B; ++b) {
        h_sp[b] = sampling_params ? sampling_params[b] : GlimmerSamplingParams{};
    }
    if (cudaMemcpyAsync(eng->d_sample_params, h_sp.data(),
                        (size_t)B * sizeof(GlimmerSamplingParams),
                        cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        return false;
    }

    launch_sample_tokens(batch_logits, B, (uint32_t)V,
                         eng->d_sample_params, eng->d_sample_out,
                         eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);

    if (cudaMemcpyAsync(next_tokens_out, eng->d_sample_out, (size_t)B * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
        cudaStreamSynchronize(eng->stream) != cudaSuccess) {
        return false;
    }
    return true;
}

bool glimmer_engine_eval_logits(GlimmerEngine* eng,
                                const int32_t* tokens,
                                uint32_t T,
                                const uint32_t* eval_positions,
                                uint32_t num_eval,
                                float* out_logits_host,
                                int32_t* out_next_token,
                                bool dump_layer_debug) {
    if (!eng || !tokens || T == 0u || T > eng->opts.max_ctx) return false;
    if (num_eval > 0u && (!eval_positions || !out_logits_host)) return false;
    for (uint32_t e = 0u; e < num_eval; ++e) {
        if (eval_positions[e] >= T) return false;
    }

    glimmer_engine_reset_session(eng, 0u);
    const uint32_t chunk_cap = std::max(1u, std::min(eng->opts.prefill_chunk, eng->max_M));
    const size_t H = eng->cfg.hidden_size;
    const size_t V = eng->cfg.vocab_size;

    uint32_t offset = 0u;
    while (offset < T) {
        const uint32_t chunk   = std::min(T - offset, chunk_cap);
        const bool     is_last = (offset + chunk == T);
        if (!eng->ensure_session_kv_mapped(0u, offset + chunk, eng->stream)) return false;
        if (cudaMemcpyAsync(eng->d_tok_in, tokens + offset, (size_t)chunk * sizeof(int32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        if (!forward_trunk(eng, chunk, /*is_prefill=*/true, 0u, offset, 0u,
                           dump_layer_debug && is_last)) {
            return false;
        }
        eng->h_session_pos[0] = offset + chunk;

        for (uint32_t e = 0u; e < num_eval; ++e) {
            const uint32_t p = eval_positions[e];
            if (p >= offset && p < offset + chunk) {
                const uint32_t local_idx = p - offset;
                float* row_logits = eng->d_logits_tmp;
                if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)local_idx * H,
                                                row_logits, 1u, false)) {
                    return false;
                }
                if (cudaMemcpyAsync(out_logits_host + (size_t)e * V, row_logits,
                                    V * sizeof(float), cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                    cudaStreamSynchronize(eng->stream) != cudaSuccess) {
                    return false;
                }
            }
        }

        if (is_last && out_next_token) {
            float* slot0_logits = eng->d_logits;
            if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)(chunk - 1u) * H,
                                            slot0_logits, 1u, dump_layer_debug)) {
                return false;
            }
            const GlimmerSamplingParams greedy{};
            const uint32_t slot0 = 0u;
            if (cudaMemcpyAsync(eng->d_sample_params, &greedy, sizeof(GlimmerSamplingParams),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(eng->d_slot_in, &slot0, sizeof(uint32_t),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                return false;
            }
            launch_sample_tokens(slot0_logits, 1u, (uint32_t)V,
                                 eng->d_sample_params, eng->d_sample_out,
                                 eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
            if (cudaMemcpyAsync(out_next_token, eng->d_sample_out, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaStreamSynchronize(eng->stream) != cudaSuccess) {
                return false;
            }
        }
        offset += chunk;
    }

    return cudaStreamSynchronize(eng->stream) == cudaSuccess;
}
