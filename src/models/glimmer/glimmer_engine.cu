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
#include <chrono>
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

/* Linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (BF16 -> BF16).
 * Dispatch order for NVFP4:
 *   - M <= 8: High-SOL LDG.256 NVFP4 GEMV (1x weight read, 0 cuBLAS, CUDA-graph safe)
 *   - M >  8 && K % 128 == 0 && N % 128 == 0 && use_tma_prefill:
 *       Native SM121 2-Term NVFP4 Early-TMA OMMA.SF.16864 Dense Prefill (zero BF16 weight dequant!)
 *   - Fallback: tiled NVFP4 -> BF16 dequant + cuBLAS BF16 Tensor Core GEMM. */
bool linear_forward_bf16(GlimmerEngine* eng,
                         const __nv_bfloat16* X,
                         const GlimmerLinearWeight& W,
                         __nv_bfloat16* Y,
                         uint32_t M,
                         cudaStream_t st,
                         uint32_t pdl_flags = 0u) {
    if (M == 0u || W.rows == 0u || W.cols == 0u) return true;
    if (W.format == GLIMMER_WEIGHT_NVFP4) {
        if (M <= 8u) {
            launch_nvfp4_gemv_bf16(
                X, static_cast<const uint8_t*>(W.data), W.scale,
                W.scale2, W.scale_f32, Y, M, W.rows, W.cols, st, pdl_flags);
            return true;
        }
        if (eng->tma_prefill_ready && eng->opts.use_tma_prefill &&
            (W.cols & 127u) == 0u && (W.rows & 127u) == 0u) {
            if (launch_nvfp4_dense_prefill_2term_bf16(
                    X, static_cast<const uint8_t*>(W.data), W.scale,
                    W.scale2, W.scale_f32, Y,
                    eng->d_nvfp4_act_scratch, eng->d_wsf_T_scratch, eng->d_tma_bm_done,
                    M, W.rows, W.cols, /*discard_x_l2=*/true, /*enable_pdl=*/true, st)) {
                return true;
            }
        }
        return linear_nvfp4_cublas_tiled(eng, X, W, Y, CUDA_R_16BF, sizeof(__nv_bfloat16), M);
    }
    if (W.format != GLIMMER_WEIGHT_BF16) return false;
    const __nv_bfloat16* w_ptr = static_cast<const __nv_bfloat16*>(W.data);
    if (M <= 8u) {
        launch_bf16_gemv_bf16(X, w_ptr, Y, M, W.rows, W.cols, st, pdl_flags);
        return true;
    }
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t cst = cublasGemmEx(
        eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        (int)W.rows, (int)M, (int)W.cols,
        &alpha,
        w_ptr, CUDA_R_16BF, (int)W.cols,
        X,     CUDA_R_16BF, (int)W.cols,
        &beta,
        Y,     CUDA_R_16BF, (int)W.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return cst == CUBLAS_STATUS_SUCCESS;
}

/* Linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (BF16 -> FP32, used for exact LM head). */
bool linear_forward_f32(GlimmerEngine* eng,
                        const __nv_bfloat16* X,
                        const GlimmerLinearWeight& W,
                        float* Y,
                        uint32_t M,
                        cudaStream_t st,
                        uint32_t pdl_flags = 0u) {
    if (M == 0u || W.rows == 0u || W.cols == 0u) return true;
    if (W.format == GLIMMER_WEIGHT_NVFP4) {
        if (M <= 8u) {
            launch_nvfp4_gemv_f32(
                X, static_cast<const uint8_t*>(W.data), W.scale,
                W.scale2, W.scale_f32, Y, M, W.rows, W.cols, st, pdl_flags);
            return true;
        }
        return linear_nvfp4_cublas_tiled(eng, X, W, Y, CUDA_R_32F, sizeof(float), M);
    }
    if (W.format != GLIMMER_WEIGHT_BF16) return false;
    const __nv_bfloat16* w_ptr = static_cast<const __nv_bfloat16*>(W.data);
    if (M <= 8u) {
        launch_bf16_gemv_f32(X, w_ptr, Y, M, W.rows, W.cols, st, pdl_flags);
        return true;
    }
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t cst = cublasGemmEx(
        eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        (int)W.rows, (int)M, (int)W.cols,
        &alpha,
        w_ptr, CUDA_R_16BF, (int)W.cols,
        X,     CUDA_R_16BF, (int)W.cols,
        &beta,
        Y,     CUDA_R_32F,  (int)W.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return cst == CUBLAS_STATUS_SUCCESS;
}

uint32_t choose_decode_splits(uint32_t max_len, uint32_t B) {
    if (max_len < 256u || B >= 8u) return 1u;
    if (max_len >= 4096u && B == 1u) return 16u;
    if (max_len >= 1024u && B <= 2u) return 8u;
    return 4u;
}

/* Execute the 52-layer text trunk on d_tok_in[0..M-1], leaving post-final-layer hidden
 * states in eng->d_x[0..M-1, H]. CUDA-Graph-capture-safe when !is_prefill && !debug_layers. */
bool forward_trunk(GlimmerEngine* eng,
                   uint32_t M,
                   bool is_prefill,
                   uint32_t sess_prefill,
                   uint32_t start_pos,
                   uint32_t decode_max_pos,
                   bool debug_layers,
                   cudaStream_t st,
                   bool fixed_graph_splits = false) {
    const GlimmerModelConfig& cfg = eng->cfg;
    const uint32_t H     = cfg.hidden_size;
    const uint32_t I     = cfg.intermediate_size;
    const uint32_t Hq    = cfg.num_attention_heads;
    const uint32_t Hkv   = cfg.num_key_value_heads;
    const uint32_t D     = cfg.head_dim;
    const uint32_t V     = cfg.vocab_size;
    const uint32_t Q_dim = cfg.q_dim();

    /* Enable SM121 PDL chaining on aligned decode steps (zero overhead, overlaps norm/SwiGLU with GEMV LDGs). */
    const bool use_decode_pdl = (!is_prefill) && (!debug_layers) && (M <= 8u) &&
                                ((H & 63u) == 0u) && ((I & 63u) == 0u) && ((Q_dim & 63u) == 0u);

    /* 1. Normed embedding (weightless RMSNorm, eps = rms_norm_eps) */
    const uint32_t emb_pdl = use_decode_pdl ? 2u : 0u;
    if (eng->embed_format == GLIMMER_WEIGHT_NVFP4) {
        launch_embed_normed_nvfp4(eng->d_embed_nvfp4_w, eng->d_embed_nvfp4_s, eng->embed_nvfp4_s2,
                                  eng->d_tok_in, eng->d_x, M, H, V, cfg.rms_norm_eps, st, emb_pdl);
    } else {
        launch_embed_normed(eng->d_embed_tokens, eng->d_tok_in, eng->d_x,
                            M, H, V, cfg.rms_norm_eps, st, emb_pdl);
    }
    if (debug_layers) {
        debug_print_bf16_stats(st, -1, "embed_normed", eng->d_x, M, H);
    }

    __nv_bfloat16* full_k    = static_cast<__nv_bfloat16*>(eng->full_k_slab.data());
    __nv_bfloat16* full_v    = static_cast<__nv_bfloat16*>(eng->full_v_slab.data());
    uint8_t*       full_k_u8 = static_cast<uint8_t*>(eng->full_k_slab.data());
    uint8_t*       full_v_u8 = static_cast<uint8_t*>(eng->full_v_slab.data());
    __nv_bfloat16* swa_k     = static_cast<__nv_bfloat16*>(eng->swa_k_slab.data());
    __nv_bfloat16* swa_v     = static_cast<__nv_bfloat16*>(eng->swa_v_slab.data());

    const int32_t* pt_prefill = eng->d_page_tables + (size_t)sess_prefill * eng->max_pages_per_seq;
    uint32_t full_splits = 1u;
    uint32_t swa_splits  = 1u;
    if (!is_prefill && D == 128u) {
        if (fixed_graph_splits) {
            /* Fixed Split-KV grid dimensions so captured decode graphs work at any ctx len (0..1M)
             * with lazy_graph_captures == 0! */
            full_splits = (M == 1u) ? 8u : ((M <= 2u) ? 4u : 1u);
            swa_splits  = (M == 1u) ? 4u : ((M <= 2u) ? 2u : 1u);
        } else {
            full_splits = choose_decode_splits(decode_max_pos + 1u, M);
            swa_splits  = choose_decode_splits(std::min(decode_max_pos + 1u, cfg.sliding_window), M);
        }
    }

    const bool kv_nvfp4 = eng->opts.kv_nvfp4 && (D == 128u);

    /* 2. Transformer layers */
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const GlimmerLayerWeights& lw = eng->layers[l];

        /* 2a. Pre-attention CenteredRMSNorm (1 + w, rms_norm_eps) */
        launch_rmsnorm_bf16(eng->d_x, lw.input_layernorm, eng->d_x_norm,
                            M, H, cfg.rms_norm_eps, /*centered_weight=*/true, st,
                            use_decode_pdl ? 3u : 0u);

        /* 2b. Stacked Q, K, V, Gate projection */
        if (!linear_forward_bf16(eng, eng->d_x_norm, lw.qkvg_proj, eng->d_qkvg, M, st,
                                 use_decode_pdl ? 1u : 0u)) {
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
                if (kv_nvfp4) {
                    launch_full_kv_write_prefill_nvfp4(
                        eng->d_k, eng->d_v, full_k_u8, full_v_u8, pt_prefill,
                        lw.kind_layer_idx, eng->num_full_layers,
                        start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                    launch_attn_prefill_full_nvfp4(
                        eng->d_q, eng->d_g, full_k_u8, full_v_u8, pt_prefill, eng->d_attn_out,
                        lw.kind_layer_idx, eng->num_full_layers,
                        start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                } else {
                    launch_full_kv_write_prefill(
                        eng->d_k, eng->d_v, full_k, full_v, pt_prefill,
                        lw.kind_layer_idx, eng->num_full_layers,
                        start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                    launch_attn_prefill_full(
                        eng->d_q, eng->d_g, full_k, full_v, pt_prefill, eng->d_attn_out,
                        lw.kind_layer_idx, eng->num_full_layers,
                        start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                }
            } else {
                if (kv_nvfp4) {
                    launch_full_kv_write_decode_nvfp4(
                        eng->d_k, eng->d_v, full_k_u8, full_v_u8,
                        eng->d_page_tables, eng->d_slot_in, eng->d_pos_in,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                    launch_attn_decode_full_nvfp4(
                        eng->d_q, eng->d_g, full_k_u8, full_v_u8,
                        eng->d_page_tables, eng->d_slot_in, eng->d_pos_in, eng->d_attn_out,
                        eng->d_split_o, eng->d_split_m, eng->d_split_l, full_splits,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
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
        if (!linear_forward_bf16(eng, eng->d_attn_out, lw.o_proj, eng->d_sub_out, M, st,
                                 use_decode_pdl ? 2u : 0u)) {
            return false;
        }
        launch_centered_rmsnorm_residual_add_bf16(
            eng->d_x, eng->d_sub_out, lw.post_attention_layernorm,
            M, H, cfg.post_norm_eps, st, use_decode_pdl ? 3u : 0u);

        if (debug_layers) {
            debug_print_bf16_stats(st, (int)l,
                (lw.layer_type == GLIMMER_LAYER_FULL_ATTN) ? "after_full_attn" : "after_swa_attn",
                eng->d_x, M, H);
        }

        /* 2f. Pre-FFN CenteredRMSNorm (1 + w, rms_norm_eps) */
        launch_rmsnorm_bf16(eng->d_x, lw.pre_feedforward_layernorm, eng->d_x_norm,
                            M, H, cfg.rms_norm_eps, /*centered_weight=*/true, st,
                            use_decode_pdl ? 3u : 0u);

        /* 2g. Stacked Gate+Up projection + SwiGLU + Down projection */
        if (!linear_forward_bf16(eng, eng->d_x_norm, lw.gate_up_proj, eng->d_mlp_gate_up, M, st,
                                 use_decode_pdl ? 3u : 0u)) {
            return false;
        }
        launch_swiglu_split_bf16(eng->d_mlp_gate_up, eng->d_mlp_act, M, I, st,
                                 use_decode_pdl ? 3u : 0u);
        if (!linear_forward_bf16(eng, eng->d_mlp_act, lw.down_proj, eng->d_sub_out, M, st,
                                 use_decode_pdl ? 3u : 0u)) {
            return false;
        }

        /* 2h. Post-FFN CenteredRMSNorm (1 + w, post_norm_eps) + Residual Add */
        const uint32_t post_ffn_pdl = use_decode_pdl
            ? ((l + 1u < cfg.num_hidden_layers) ? 3u : 1u)
            : 0u;
        launch_centered_rmsnorm_residual_add_bf16(
            eng->d_x, eng->d_sub_out, lw.post_feedforward_layernorm,
            M, H, cfg.post_norm_eps, st, post_ffn_pdl);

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
                                bool debug_final,
                                cudaStream_t st) {
    const GlimmerModelConfig& cfg = eng->cfg;

    launch_rmsnorm_bf16(src_x, eng->d_final_norm, eng->d_x_norm,
                        M, cfg.hidden_size, cfg.rms_norm_eps, /*centered_weight=*/false, st);
    if (debug_final) {
        debug_print_bf16_stats(st, (int)cfg.num_hidden_layers, "final_norm",
                               eng->d_x_norm, M, cfg.hidden_size);
    }
    if (!linear_forward_f32(eng, eng->d_x_norm, eng->lm_head, dst_logits, M, st)) {
        return false;
    }
    launch_logit_scale_softcap(dst_logits, M, cfg.vocab_size,
                               cfg.output_multiplier, cfg.final_logit_softcapping, st);
    return true;
}

bool run_lm_head_q2_greedy(GlimmerEngine* eng, uint32_t B, cudaStream_t st) {
    const GlimmerModelConfig& cfg = eng->cfg;
    if (eng->lm_head.format == GLIMMER_WEIGHT_BF16) {
        return launch_lm_head_q2_greedy_bf16(
            eng->d_q2_codes, eng->d_q2_meta,
            static_cast<const __nv_bfloat16*>(eng->lm_head.data),
            eng->d_x_norm, B, cfg.vocab_size, cfg.hidden_size,
            eng->d_q2_ws, eng->q2_ws_bytes,
            eng->q2_max_T, GlimmerEngine::kQ2MaxCandidates,
            cfg.output_multiplier, cfg.final_logit_softcapping,
            eng->d_sample_out, eng->d_q2_fallback_flags, st);
    }
    return launch_lm_head_q2_greedy_nvfp4(
        eng->d_q2_codes, eng->d_q2_meta,
        static_cast<const uint8_t*>(eng->lm_head.data),
        eng->lm_head.scale, eng->lm_head.scale2, eng->lm_head.scale_f32,
        eng->d_x_norm, B, cfg.vocab_size, cfg.hidden_size,
        eng->d_q2_ws, eng->q2_ws_bytes,
        eng->q2_max_T, GlimmerEngine::kQ2MaxCandidates,
        cfg.output_multiplier, cfg.final_logit_softcapping,
        eng->d_sample_out, eng->d_q2_fallback_flags, st);
}

/* Enqueue one complete CUDA-Graph-capture-safe decode step for B active slots on stream st. */
bool enqueue_decode_step(GlimmerEngine* eng, uint32_t B, bool use_q2, cudaStream_t st) {
    const GlimmerModelConfig& cfg = eng->cfg;
    if (!forward_trunk(eng, B, /*is_prefill=*/false, 0u, 0u, 0u, /*debug_layers=*/false,
                       st, /*fixed_graph_splits=*/true)) {
        return false;
    }
    launch_rmsnorm_bf16(eng->d_x, eng->d_final_norm, eng->d_x_norm,
                        B, cfg.hidden_size, cfg.rms_norm_eps, /*centered_weight=*/false, st);
    if (use_q2) {
        return run_lm_head_q2_greedy(eng, B, st);
    }
    if (!linear_forward_f32(eng, eng->d_x_norm, eng->lm_head, eng->d_logits_tmp, B, st)) {
        return false;
    }
    launch_logit_scale_softcap(eng->d_logits_tmp, B, cfg.vocab_size,
                               cfg.output_multiplier, cfg.final_logit_softcapping, st);
    launch_scatter_slot_logits(eng->d_logits_tmp, eng->d_logits, eng->d_slot_in,
                               B, cfg.vocab_size, st);
    launch_sample_tokens(eng->d_logits_tmp, B, cfg.vocab_size,
                         eng->d_sample_params, eng->d_sample_out,
                         eng->d_seen_masks, eng->d_slot_in, eng->mask_words, st);
    return true;
}

bool ensure_decode_graph_stream(GlimmerEngine* eng) {
    if (eng->decode_graphs.capture_stream) return true;
    return cudaStreamCreateWithFlags(&eng->decode_graphs.capture_stream,
                                     cudaStreamNonBlocking) == cudaSuccess;
}

bool ensure_decode_graph(GlimmerEngine* eng, uint32_t B, bool use_q2) {
    if (!eng || !eng->opts.use_cuda_graph || B == 0u || B > GlimmerDecodeGraphCache::MAX_GRAPH_B) {
        return false;
    }
    const int mode = use_q2 ? 1 : 0;
    GlimmerDecodeGraphSlot& slot = eng->decode_graphs.decode[mode][B];
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!ensure_decode_graph_stream(eng)) {
        slot.failed = true;
        return false;
    }

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    const bool enq_ok = enqueue_decode_step(eng, B, use_q2, cap_st);
    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    if (!enq_ok || ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { (void)cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr,
                     "[glimmer_engine] Decode CUDA Graph capture failed for B=%u (%s); using eager fallback\n",
                     B, use_q2 ? "q2_greedy" : "full_lm_head");
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    if (ie != cudaSuccess || !slot.exec) {
        (void)cudaGraphDestroy(slot.graph);
        slot.graph  = nullptr;
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr,
                     "[glimmer_engine] Decode CUDA Graph instantiate failed for B=%u (%s); using eager fallback\n",
                     B, use_q2 ? "q2_greedy" : "full_lm_head");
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

} /* anonymous namespace */

bool glimmer_engine_warmup_serving_graphs(GlimmerEngine* eng, double* out_warmup_ms) {
    if (out_warmup_ms) *out_warmup_ms = 0.0;
    if (!eng) return false;

    const auto t0 = std::chrono::steady_clock::now();

    /* Warm native SM121 2-term NVFP4 Early-TMA prefill kernel SMEM opt-in & TMA runtime on
     * pure scratch tensors (never touches session KV state) so first live prefill pays 0 setup. */
    if (eng->tma_prefill_ready && eng->opts.use_tma_prefill && eng->max_M >= 16u &&
        !eng->layers.empty() && eng->d_x_norm && eng->d_qkvg) {
        const GlimmerLayerWeights& l0 = eng->layers[0];
        if (l0.qkvg_proj.format == GLIMMER_WEIGHT_NVFP4 &&
            (l0.qkvg_proj.cols & 127u) == 0u && (l0.qkvg_proj.rows & 127u) == 0u) {
            (void)cudaMemsetAsync(eng->d_x_norm, 0,
                                  (size_t)16u * eng->cfg.hidden_size * sizeof(__nv_bfloat16),
                                  eng->stream);
            (void)launch_nvfp4_dense_prefill_2term_bf16(
                eng->d_x_norm, static_cast<const uint8_t*>(l0.qkvg_proj.data), l0.qkvg_proj.scale,
                l0.qkvg_proj.scale2, l0.qkvg_proj.scale_f32, eng->d_qkvg,
                eng->d_nvfp4_act_scratch, eng->d_wsf_T_scratch, eng->d_tma_bm_done,
                16u, l0.qkvg_proj.rows, l0.qkvg_proj.cols, /*discard_x_l2=*/true, /*enable_pdl=*/true,
                eng->stream);
        }
    }

    bool ok = true;
    if (eng->opts.use_cuda_graph) {
        if (!ensure_decode_graph_stream(eng)) return false;

        /* Ensure dummy warmup KV page(s) are physically backed before graph capture/upload. */
        if (eng->num_full_layers > 0u && eng->kv_pool_pages > 0u) {
            if (!eng->ensure_full_pages_mapped(1u, eng->stream)) return false;
        }
        if (eng->num_swa_layers > 0u && eng->cfg.sliding_window > 0u) {
            if (!eng->ensure_swa_slot_mapped(0u, eng->stream)) return false;
        }

        const uint32_t max_b = eng->opts.max_batch;
        if (eng->d_tok_in)        (void)cudaMemsetAsync(eng->d_tok_in,        0, (size_t)max_b * sizeof(int32_t),               eng->stream);
        if (eng->d_slot_in)       (void)cudaMemsetAsync(eng->d_slot_in,       0, (size_t)max_b * sizeof(uint32_t),              eng->stream);
        if (eng->d_pos_in)        (void)cudaMemsetAsync(eng->d_pos_in,        0, (size_t)max_b * sizeof(uint32_t),              eng->stream);
        if (eng->d_sample_params) (void)cudaMemsetAsync(eng->d_sample_params, 0, (size_t)max_b * sizeof(GlimmerSamplingParams), eng->stream);
        if (eng->d_q2_fallback_flags && eng->q2_max_T > 0u) {
            (void)cudaMemsetAsync(eng->d_q2_fallback_flags, 0, (size_t)eng->q2_max_T * sizeof(uint32_t), eng->stream);
        }
        (void)cudaStreamSynchronize(eng->stream);

        struct WarmupGuard {
            GlimmerEngine* e;
            explicit WarmupGuard(GlimmerEngine* eng_) : e(eng_) { e->decode_graphs.in_warmup = true; }
            ~WarmupGuard() { e->decode_graphs.in_warmup = false; }
        } guard(eng);

        const uint32_t cap_b = std::min(max_b, GlimmerDecodeGraphCache::MAX_GRAPH_B);
        for (uint32_t b = 1u; b <= cap_b; ++b) {
            if (!ensure_decode_graph(eng, b, /*use_q2=*/false)) ok = false;
            if (eng->q2_ready && b <= eng->q2_max_T) {
                if (!ensure_decode_graph(eng, b, /*use_q2=*/true)) ok = false;
            }
        }
    }

    (void)cudaStreamSynchronize(eng->stream);
    eng->lazy_graph_captures.store(0ull, std::memory_order_relaxed);
    if (out_warmup_ms) {
        *out_warmup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

uint64_t glimmer_engine_lazy_graph_captures(const GlimmerEngine* eng) {
    return eng ? eng->lazy_graph_captures.load(std::memory_order_relaxed) : 0ull;
}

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
    if (!forward_trunk(eng, T, /*is_prefill=*/true, sess, start_pos, 0u, dbg, eng->stream)) {
        return false;
    }
    eng->h_session_pos[sess] = start_pos + T;

    if (compute_next_token) {
        const size_t V = eng->cfg.vocab_size;
        const size_t H = eng->cfg.hidden_size;
        float* slot_logits = eng->d_logits + (size_t)sess * V;
        if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)(T - 1u) * H, slot_logits, 1u, dbg, eng->stream)) {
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
    if (!forward_trunk(eng, T, /*is_prefill=*/true, sess, start_pos, 0u, dbg, eng->stream)) {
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
            if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)i * H, row_logits, 1u, false, eng->stream)) {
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
        if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)(T - 1u) * H, slot_logits, 1u, dbg, eng->stream)) {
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

    const bool dbg = g_glimmer_debug_layers.load(std::memory_order_acquire);
    uint32_t max_pos = 0u;
    bool use_q2 = eng->q2_ready && (B <= eng->q2_max_T) && !dbg;

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        const uint32_t pos = eng->h_session_pos[s];
        if (pos >= eng->opts.max_ctx) return false;
        if (!eng->ensure_session_kv_mapped(s, pos + 1u, eng->stream)) return false;
        eng->h_decode_pos[b] = pos;
        if (pos > max_pos) max_pos = pos;

        const GlimmerSamplingParams sp = sampling_params ? sampling_params[b] : GlimmerSamplingParams{};
        eng->h_decode_sp[b] = sp;
        if (use_q2) {
            const bool has_penalties = (sp.presence_penalty != 0.0f) || sp.presence_reset;
            if (!glimmer_can_use_q2_greedy_screen(sp.temperature,
                                                  /*need_logprobs=*/false,
                                                  /*echo=*/false,
                                                  /*has_logit_bias=*/false,
                                                  has_penalties)) {
                use_q2 = false;
            }
        }
    }

    if (cudaMemcpyAsync(eng->d_tok_in,  input_tokens,        (size_t)B * sizeof(int32_t),  cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_slot_in, slot_ids,            (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_pos_in,  eng->h_decode_pos.data(), (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        return false;
    }
    if (!use_q2) {
        if (cudaMemcpyAsync(eng->d_sample_params, eng->h_decode_sp.data(),
                            (size_t)B * sizeof(GlimmerSamplingParams),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
    }

    const size_t V = eng->cfg.vocab_size;
    const size_t H = eng->cfg.hidden_size;

    const bool use_graph = eng->opts.use_cuda_graph && !dbg &&
                           (B <= GlimmerDecodeGraphCache::MAX_GRAPH_B) &&
                           ensure_decode_graph(eng, B, use_q2);

    if (use_graph) {
        const int mode = use_q2 ? 1 : 0;
        if (cudaGraphLaunch(eng->decode_graphs.decode[mode][B].exec, eng->stream) != cudaSuccess) {
            return false;
        }
    } else {
        if (!forward_trunk(eng, B, /*is_prefill=*/false, 0u, 0u, max_pos, dbg, eng->stream, false)) {
            return false;
        }
        launch_rmsnorm_bf16(eng->d_x, eng->d_final_norm, eng->d_x_norm,
                            B, (uint32_t)H, eng->cfg.rms_norm_eps, /*centered_weight=*/false, eng->stream);
        if (dbg) {
            debug_print_bf16_stats(eng->stream, (int)eng->cfg.num_hidden_layers, "final_norm",
                                   eng->d_x_norm, B, (uint32_t)H);
        }
        if (use_q2) {
            if (!run_lm_head_q2_greedy(eng, B, eng->stream)) return false;
        } else {
            if (!linear_forward_f32(eng, eng->d_x_norm, eng->lm_head, eng->d_logits_tmp, B, eng->stream)) {
                return false;
            }
            launch_logit_scale_softcap(eng->d_logits_tmp, B, (uint32_t)V,
                                       eng->cfg.output_multiplier, eng->cfg.final_logit_softcapping,
                                       eng->stream);
            launch_scatter_slot_logits(eng->d_logits_tmp, eng->d_logits, eng->d_slot_in,
                                       B, (uint32_t)V, eng->stream);
            launch_sample_tokens(eng->d_logits_tmp, B, (uint32_t)V,
                                 eng->d_sample_params, eng->d_sample_out,
                                 eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
        }
    }

    for (uint32_t b = 0u; b < B; ++b) {
        eng->h_session_pos[slot_ids[b]] = eng->h_decode_pos[b] + 1u;
    }

    if (cudaMemcpyAsync(next_tokens_out, eng->d_sample_out, (size_t)B * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
        return false;
    }
    if (use_q2) {
        if (cudaMemcpyAsync(eng->h_q2_fallback_flags.data(), eng->d_q2_fallback_flags,
                            (size_t)B * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
            return false;
        }
    }
    if (cudaStreamSynchronize(eng->stream) != cudaSuccess) {
        return false;
    }

    /* Strict Q2 fallback check: re-run exact full lm_head for any token whose fallback_flags != 0
     * so greedy output remains 100% bit-exact (0.0000 NLL loss). */
    if (use_q2) {
        for (uint32_t b = 0u; b < B; ++b) {
            if (eng->h_q2_fallback_flags[b] == 0u) continue;
            eng->q2_fallback_count.fetch_add(1ull, std::memory_order_relaxed);
            if (!linear_forward_f32(eng, eng->d_x_norm + (size_t)b * H, eng->lm_head,
                                    eng->d_logits_tmp, 1u, eng->stream)) {
                return false;
            }
            launch_logit_scale_softcap(eng->d_logits_tmp, 1u, (uint32_t)V,
                                       eng->cfg.output_multiplier, eng->cfg.final_logit_softcapping,
                                       eng->stream);
            const GlimmerSamplingParams greedy{};
            const uint32_t slot = slot_ids[b];
            if (cudaMemcpyAsync(eng->d_sample_params, &greedy, sizeof(GlimmerSamplingParams),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(eng->d_slot_in, &slot, sizeof(uint32_t),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                return false;
            }
            launch_sample_tokens(eng->d_logits_tmp, 1u, (uint32_t)V,
                                 eng->d_sample_params, eng->d_sample_out,
                                 eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
            if (cudaMemcpyAsync(&next_tokens_out[b], eng->d_sample_out, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaStreamSynchronize(eng->stream) != cudaSuccess) {
                return false;
            }
        }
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
                           dump_layer_debug && is_last, eng->stream)) {
            return false;
        }
        eng->h_session_pos[0] = offset + chunk;

        for (uint32_t e = 0u; e < num_eval; ++e) {
            const uint32_t p = eval_positions[e];
            if (p >= offset && p < offset + chunk) {
                const uint32_t local_idx = p - offset;
                float* row_logits = eng->d_logits_tmp;
                if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)local_idx * H,
                                                row_logits, 1u, false, eng->stream)) {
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
                                            slot0_logits, 1u, dump_layer_debug, eng->stream)) {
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
