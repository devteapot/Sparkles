/*
 * Forward Execution Runtime for Mistral 5 (Nano & Flash — NemotronShortcut).
 *
 * Executes Wide Residual R=3, 3-Householder GDP, NoPE MQA + SDSA Top-K,
 * Shortcut Latent MoE, Dense MLP, Multimodal Vision Scatter (Wave 3),
 * and Transactional MTP Speculative Verification (Wave 2).
 */

#include "m5_engine_internal.h"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace sparkles::m5;

namespace {

__global__ void split_qkv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim)
{
    const uint32_t t = blockIdx.y;
    const uint32_t total = q_dim + 2u * kv_dim;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= total) return;
    const __nv_bfloat16 val = qkv[(size_t)t * total + idx];
    if (idx < q_dim)                 q_out[(size_t)t * q_dim + idx] = val;
    else if (idx < q_dim + kv_dim)   k_out[(size_t)t * kv_dim + (idx - q_dim)] = val;
    else                             v_out[(size_t)t * kv_dim + (idx - q_dim - kv_dim)] = val;
}

void launch_split_qkv(const __nv_bfloat16* qkv,
                      __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                      uint32_t T, uint32_t q_dim, uint32_t kv_dim, cudaStream_t stream) {
    const uint32_t total = q_dim + 2u * kv_dim;
    const dim3 grid((total + 255u) / 256u, T);
    split_qkv_kernel<<<grid, 256, 0, stream>>>(qkv, q_out, k_out, v_out, T, q_dim, kv_dim);
}

void run_attn_indexer_proj(M5Engine* eng, const M5LayerWeights& lw,
                           const __nv_bfloat16* x_norm, uint32_t T) {
    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    if (lw.idx_multi_head) {
        /* Mistral 5 / DeepSeek-V3.2 multi-head DSA Lightning Indexer:
         *   q_in = LayerNorm(x_norm, q_input_norm) -> idx_q = wq_b(q_in) [T, H_idx * D_idx]
         *   idx_k = LayerNorm(wk(x_norm), k_norm)                        [T, D_idx]
         *   idx_w = weights_proj(x_norm)                                 [T, H_idx] */
        const __nv_bfloat16* q_in = x_norm;
        if (lw.idx_q_norm_w) {
            launch_layernorm_bf16(x_norm, lw.idx_q_norm_w, lw.idx_q_norm_b,
                                  eng->d_idx_q_in, T, c.hidden_size, c.index_norm_eps, st);
            q_in = eng->d_idx_q_in;
        }
        launch_linear_bf16(q_in,   lw.idx_q_proj, eng->d_idx_q, T, false, st);
        launch_linear_bf16(x_norm, lw.idx_k_proj, eng->d_idx_k, T, false, st);
        if (lw.idx_k_norm_w) {
            launch_layernorm_bf16(eng->d_idx_k, lw.idx_k_norm_w, lw.idx_k_norm_b,
                                  eng->d_idx_k, T, c.index_head_dim, c.index_norm_eps, st);
        }
        launch_linear_bf16(x_norm, lw.idx_w_proj, eng->d_idx_w, T, false, st);
    } else {
        launch_linear_bf16(x_norm, lw.idx_q_proj, eng->d_idx_q, T, false, st);
        launch_linear_bf16(x_norm, lw.idx_k_proj, eng->d_idx_k, T, false, st);
    }
}

void run_shortcut_moe(M5Engine* eng, const M5LayerWeights& lw, uint32_t T) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    cudaStream_t st = eng->stream;

    launch_m5_moe_router(
        eng->d_moe_routed_in, lw.gate_w_bf16, lw.gate_w_fp32, lw.e_score_bias,
        eng->d_topk_ids, eng->d_topk_w,
        T, H, c.n_routed_experts, c.num_experts_per_tok,
        c.routed_scaling_factor, c.router_bias_space, st);

    launch_linear_bf16(eng->d_moe_routed_in, lw.fc1_latent_proj, eng->d_moe_latent_in, T, false, st);

    launch_m5_routed_experts(
        eng->d_moe_latent_in, lw.experts, eng->d_topk_ids, eng->d_topk_w,
        eng->d_moe_latent_out, eng->d_moe_mid, eng->d_moe_acc,
        T, c.num_experts_per_tok, c.activation_clamp_value, st);

    if (c.moe_use_norm_before_up && lw.fc2_norm_w) {
        launch_rmsnorm_bf16(eng->d_moe_latent_out, lw.fc2_norm_w, eng->d_moe_latent_out,
                            T, c.moe_latent_size, c.rms_norm_eps, st);
    }
    launch_linear_bf16(eng->d_moe_latent_out, lw.fc2_latent_proj, eng->d_moe_out, T, false, st);

    launch_wide_read_rmsnorm(eng->d_streams, lw.moe_read_logit, lw.pre_moe_ln_w,
                             eng->d_moe_shared_in, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

    launch_linear_bf16(eng->d_moe_shared_in, lw.shared_up_proj, eng->d_moe_mid, T, false, st);
    launch_clamped_relu2_inplace(eng->d_moe_mid, T * c.shared_intermediate_size, c.activation_clamp_value, st);
    launch_linear_bf16(eng->d_moe_mid, lw.shared_down_proj, eng->d_moe_out, T, /*accumulate=*/true, st);

    if (c.moe_shortcut_post_norm && lw.shortcut_post_norm_w) {
        launch_rmsnorm_bf16(eng->d_moe_out, lw.shortcut_post_norm_w, eng->d_moe_out,
                            T, H, c.rms_norm_eps, st);
    }
    launch_wide_write(eng->d_streams, eng->d_moe_out,
                      lw.moe_write_logit, lw.moe_retention_logit, c.wide_max_forget,
                      T, R, H, c.residual_in_fp32, st);
}

void run_single_slot_layers(M5Engine* eng, uint32_t sess, uint32_t start_pos, uint32_t T) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const size_t conv_stride = (size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel - 1u);
    const size_t ssm_stride  = (size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim;
    const int32_t* page_table = eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq;
    cudaStream_t st = eng->stream;

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);

        if (is_moe) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                     eng->d_moe_routed_in, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }

        launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                 eng->d_x_norm, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, T, false, st);
            launch_gdp_prefill(
                eng->d_mixer_proj, lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                eng->gdp_conv_states[g] + (size_t)sess * conv_stride,
                eng->gdp_ssm_states[g]  + (size_t)sess * ssm_stride,
                eng->d_mixer_tmp, T,
                c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                c.gdp_conv_kernel, c.gdp_num_householder,
                c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, T, false, st);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, T, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf,
                                 T, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, T, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, T, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, T, false, st);
            }

            const bool use_sdsa = (c.index_topk > 0u && lw.has_indexer);
            if (use_sdsa) {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, T);
            }

            launch_kv_write_prefill(
                eng->d_k_buf, eng->d_v_buf, use_sdsa ? eng->d_idx_k : nullptr,
                eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                use_sdsa ? eng->idx_k_pools[a] : nullptr,
                page_table, start_pos, T,
                M5_KV_PAGE_TOKENS, c.head_dim, c.index_head_dim, eng->kv_fp8, st);

            if (use_sdsa) {
                launch_sdsa_select_topk(
                    eng->d_idx_q, eng->idx_k_pools[a], page_table, start_pos, T,
                    M5_KV_PAGE_TOKENS, c.index_head_dim, c.index_topk,
                    eng->d_sdsa_scores, eng->d_sdsa_topk, eng->d_sdsa_counts, st,
                    lw.idx_multi_head ? eng->d_idx_w : nullptr, lw.idx_n_heads);
            }

            launch_nope_mqa_prefill(
                eng->d_q_buf, eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                page_table,
                use_sdsa ? eng->d_sdsa_topk : nullptr,
                use_sdsa ? eng->d_sdsa_counts : nullptr,
                eng->d_mixer_tmp, start_pos, T,
                c.num_attention_heads, c.head_dim,
                M5_KV_PAGE_TOKENS, c.index_topk,
                1.0f / std::sqrt((float)c.head_dim), eng->kv_fp8, st);

            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, T, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            launch_linear_bf16(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid, T, false, st);
            launch_clamped_relu2_inplace(eng->d_moe_mid, T * c.intermediate_size, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, T, false, st);
        }

        launch_wide_write(eng->d_streams, eng->d_mixer_out,
                          lw.write_logit, lw.retention_logit, c.wide_max_forget,
                          T, R, H, c.residual_in_fp32, st);

        if (is_moe) run_shortcut_moe(eng, lw, T);
    }

    launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                             eng->d_final_hidden, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
}

size_t kv_pg_data_b(const M5ModelConfig& c, bool fp8) {
    return (size_t)M5_KV_PAGE_TOKENS * c.head_dim * (fp8 ? 1u : 2u);
}

} /* anonymous namespace */

/* ============================================================================
 * Queries, Stream & Slot / Page Management
 * ============================================================================ */

const M5ModelConfig* m5_engine_config(const M5Engine* eng) { return eng ? &eng->cfg : nullptr; }
double m5_engine_gpu_allocated_gb(const M5Engine* eng) {
    if (!eng) return 0.0;
    double gb = (double)eng->gpu_bytes / (1024.0 * 1024.0 * 1024.0);
    if (eng->mtp)    gb += m5_mtp_gpu_allocated_gb(eng->mtp);
    if (eng->vision) gb += m5_vision_gpu_allocated_gb(eng->vision);
    return gb;
}
uint32_t m5_engine_max_batch(const M5Engine* eng)         { return eng ? eng->opts.max_batch : 0u; }
uint32_t m5_engine_max_ctx(const M5Engine* eng)           { return eng ? eng->opts.max_ctx : 0u; }
uint32_t m5_engine_prefill_chunk_cap(const M5Engine* eng) { return eng ? eng->opts.prefill_chunk : 0u; }
bool     m5_engine_is_paged_kv(const M5Engine* eng)       { return eng && eng->opts.paged_kv; }
uint32_t m5_engine_kv_pool_pages(const M5Engine* eng)     { return eng ? eng->kv_pool_pages : 0u; }
uint32_t m5_engine_max_pages_per_seq(const M5Engine* eng) { return eng ? eng->max_pages_per_seq : 0u; }
bool     m5_engine_is_kv_fp8(const M5Engine* eng)         { return eng && eng->kv_fp8; }
bool     m5_engine_has_sdsa(const M5Engine* eng)          { return eng && eng->cfg.index_topk > 0u; }
M5WeightFormat m5_engine_expert_format(const M5Engine* eng) { return eng ? eng->expert_format : M5_WEIGHT_BF16; }
bool     m5_engine_has_mtp(const M5Engine* eng)           { return eng && eng->mtp && m5_mtp_is_ready(eng->mtp); }
uint32_t m5_engine_mtp_depth(const M5Engine* eng)         { return m5_engine_has_mtp(eng) ? m5_mtp_depth(eng->mtp) : 0u; }
bool     m5_engine_mtp_adaptive(const M5Engine* eng)      { return m5_engine_has_mtp(eng) && m5_mtp_is_adaptive(eng->mtp); }
uint32_t m5_engine_mtp_slot_pos(const M5Engine* eng, uint32_t sess) {
    return m5_engine_has_mtp(eng) ? m5_mtp_slot_pos(eng->mtp, sess) : 0u;
}
bool     m5_engine_use_suffix(const M5Engine* eng)        { return eng && eng->opts.use_suffix; }
bool     m5_engine_has_vision(const M5Engine* eng)        { return eng && eng->vision && m5_vision_is_ready(eng->vision); }
bool     m5_engine_vision_is_fp8(const M5Engine* eng)     { return m5_engine_has_vision(eng) && m5_vision_is_fp8(eng->vision); }
bool     m5_engine_warmup_serving_graphs(M5Engine* eng, double* out_warmup_ms) {
    if (out_warmup_ms) *out_warmup_ms = 0.0;
    return eng != nullptr;
}
uint64_t m5_engine_lazy_graph_captures(const M5Engine* eng) { return eng ? eng->lazy_graph_captures : 0ull; }

void m5_engine_sync_stream(M5Engine* eng) {
    if (eng && eng->stream) cudaStreamSynchronize(eng->stream);
}

void m5_engine_reset_session(M5Engine* eng, uint32_t sess) {
    if (!eng || sess >= eng->opts.max_batch) return;
    eng->sess_pos[sess] = 0u;
    eng->suffix_indices[sess].reset();
    const size_t conv_b = (size_t)eng->cfg.gdp_conv_dim() * (eng->cfg.gdp_conv_kernel - 1u) * sizeof(__nv_bfloat16);
    const size_t ssm_b  = (size_t)eng->cfg.gdp_num_heads * eng->cfg.gdp_key_head_dim * eng->cfg.gdp_head_dim * sizeof(float);
    for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
        cudaMemsetAsync(reinterpret_cast<uint8_t*>(eng->gdp_conv_states[g]) + (size_t)sess * conv_b, 0, conv_b, eng->stream);
        cudaMemsetAsync(reinterpret_cast<uint8_t*>(eng->gdp_ssm_states[g])  + (size_t)sess * ssm_b,  0, ssm_b,  eng->stream);
    }
    if (eng->d_seen_mask && eng->seen_mask_words > 0u) {
        cudaMemsetAsync(eng->d_seen_mask + (size_t)sess * eng->seen_mask_words, 0,
                        eng->seen_mask_words * sizeof(uint32_t), eng->stream);
    }
    if (eng->mtp) m5_mtp_reset_slot(eng->mtp, sess);
}

uint32_t m5_engine_session_pos(const M5Engine* eng, uint32_t sess) {
    return (eng && sess < eng->opts.max_batch) ? eng->sess_pos[sess] : 0u;
}

bool m5_engine_set_session_pages(M5Engine* eng, uint32_t sess, const int32_t* pages, uint32_t num_pages) {
    if (!eng || sess >= eng->opts.max_batch || num_pages > eng->max_pages_per_seq) return false;
    int32_t* h_row = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
    for (uint32_t i = 0u; i < eng->max_pages_per_seq; ++i) {
        h_row[i] = (i < num_pages && pages) ? pages[i] : -1;
    }
    cudaMemcpyAsync(eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq,
                    h_row, eng->max_pages_per_seq * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream);
    return true;
}

bool m5_engine_copy_kv_page(M5Engine* eng, int32_t dst_page, int32_t src_page) {
    if (!eng || dst_page < 0 || src_page < 0 ||
        (uint32_t)dst_page >= eng->kv_pool_pages || (uint32_t)src_page >= eng->kv_pool_pages) {
        return false;
    }
    const size_t data_b  = kv_pg_data_b(eng->cfg, eng->kv_fp8);
    const size_t scale_b = eng->kv_fp8 ? (size_t)M5_KV_PAGE_TOKENS * (eng->cfg.head_dim / 32u) * sizeof(float) : 0u;
    const size_t idx_b   = (eng->cfg.index_topk > 0u) ? (size_t)M5_KV_PAGE_TOKENS * eng->cfg.index_head_dim * sizeof(__nv_bfloat16) : 0u;

    for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
        cudaMemcpyAsync(static_cast<uint8_t*>(eng->k_pools[a]) + (size_t)dst_page * data_b,
                        static_cast<const uint8_t*>(eng->k_pools[a]) + (size_t)src_page * data_b,
                        data_b, cudaMemcpyDeviceToDevice, eng->stream);
        cudaMemcpyAsync(static_cast<uint8_t*>(eng->v_pools[a]) + (size_t)dst_page * data_b,
                        static_cast<const uint8_t*>(eng->v_pools[a]) + (size_t)src_page * data_b,
                        data_b, cudaMemcpyDeviceToDevice, eng->stream);
        if (scale_b > 0u) {
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->k_scale_pools[a]) + (size_t)dst_page * scale_b,
                            reinterpret_cast<const uint8_t*>(eng->k_scale_pools[a]) + (size_t)src_page * scale_b,
                            scale_b, cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->v_scale_pools[a]) + (size_t)dst_page * scale_b,
                            reinterpret_cast<const uint8_t*>(eng->v_scale_pools[a]) + (size_t)src_page * scale_b,
                            scale_b, cudaMemcpyDeviceToDevice, eng->stream);
        }
        if (idx_b > 0u) {
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->idx_k_pools[a]) + (size_t)dst_page * idx_b,
                            reinterpret_cast<const uint8_t*>(eng->idx_k_pools[a]) + (size_t)src_page * idx_b,
                            idx_b, cudaMemcpyDeviceToDevice, eng->stream);
        }
    }
    return true;
}

void m5_engine_suffix_reset_slot(M5Engine* eng, uint32_t sess) {
    if (eng && sess < eng->opts.max_batch) eng->suffix_indices[sess].reset();
}
void m5_engine_suffix_observe_slot(M5Engine* eng, uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n) {
    if (eng && sess < eng->opts.max_batch) eng->suffix_indices[sess].append(start_pos, tokens, n);
}
bool m5_engine_suffix_batch_has_match(const M5Engine* eng, uint32_t B, const uint32_t* slot_ids) {
    if (!eng || !eng->opts.use_suffix || !slot_ids) return false;
    for (uint32_t i = 0u; i < B; ++i) {
        if (slot_ids[i] < eng->opts.max_batch && eng->suffix_indices[slot_ids[i]].lookup(1).count > 0) return true;
    }
    return false;
}

/* ============================================================================
 * Prefill, Verify & Batched Decode Execution
 * ============================================================================ */

bool m5_engine_prefill_chunk_multimodal(M5Engine* eng,
                                        uint32_t sess,
                                        const int32_t* tokens,
                                        uint32_t T,
                                        const sparkles::ImageSpanPayload* images,
                                        uint32_t num_images,
                                        uint32_t prompt_tok_offset,
                                        bool compute_next_token,
                                        const M5SamplingParams* sampling,
                                        int32_t* next_token_out,
                                        bool init_spec_slot0) {
    (void)init_spec_slot0;
    if (!eng || sess >= eng->opts.max_batch || !tokens || T == 0u || T > eng->max_work_tokens) return false;
    const uint32_t start_pos = eng->sess_pos[sess];
    if (start_pos + T > eng->opts.max_ctx) return false;

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;

    cudaMemcpyAsync(eng->d_token_ids, tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 T, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);

    if (num_images > 0u && images && eng->vision && m5_vision_is_ready(eng->vision)) {
        for (uint32_t im = 0u; im < num_images; ++im) {
            const uint32_t img_start = images[im].meta.tok_offset;
            const uint32_t img_len   = images[im].meta.tok_len;
            if (img_len == 0u) continue;
            const uint32_t gh = images[im].meta.grid_h;
            const uint32_t gw = images[im].meta.grid_w;
            /* Account for [IMG_BREAK] / [IMG_END] delimiters emitted after each row. */
            const uint32_t span_len = (gh > 0u && gw > 0u)
                ? std::max(img_len, gh * (gw + 1u))
                : img_len;
            const uint32_t img_end = img_start + span_len;
            const uint32_t chunk_end = prompt_tok_offset + T;
            if (img_end <= prompt_tok_offset || img_start >= chunk_end) continue;

            __nv_bfloat16* d_vis_buf = eng->d_x_norm;
            __nv_bfloat16* d_vis_tmp = nullptr;
            if (img_len > eng->max_work_tokens) {
                if (cudaMalloc(&d_vis_tmp, (size_t)img_len * c.hidden_size * sizeof(__nv_bfloat16)) != cudaSuccess) {
                    return false;
                }
                d_vis_buf = d_vis_tmp;
            }

            uint32_t encoded_toks = 0u;
            if (m5_vision_encode_to_gpu(eng->vision, images[im], d_vis_buf,
                                        &encoded_toks, st) && encoded_toks > 0u) {
                const uint32_t max_vis = std::min(encoded_toks, img_len);
                /* Compute starting vision-token index if this chunk starts mid-image. */
                uint32_t vis_idx = 0u;
                if (prompt_tok_offset > img_start && gw > 0u) {
                    const uint32_t rel = prompt_tok_offset - img_start;
                    const uint32_t row_stride = gw + 1u;
                    vis_idx = (rel / row_stride) * gw + std::min(rel % row_stride, gw);
                }
                const uint32_t t_begin = (img_start > prompt_tok_offset) ? (img_start - prompt_tok_offset) : 0u;
                const uint32_t t_end   = std::min(T, img_end - prompt_tok_offset);

                /* Scatter only into [IMG] token runs so [IMG_BREAK] / [IMG_END] stay intact. */
                uint32_t t = t_begin;
                while (t < t_end && vis_idx < max_vis) {
                    if (tokens[t] != c.image_token_id) {
                        ++t;
                        continue;
                    }
                    const uint32_t run_start = t;
                    uint32_t run_len = 0u;
                    while (t < t_end && vis_idx + run_len < max_vis && tokens[t] == c.image_token_id) {
                        ++t;
                        ++run_len;
                    }
                    launch_scatter_vision_to_streams(
                        d_vis_buf + (size_t)vis_idx * c.hidden_size,
                        eng->d_streams, run_start, run_len,
                        c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
                    vis_idx += run_len;
                }
            }
            if (d_vis_tmp) {
                cudaStreamSynchronize(st);
                cudaFree(d_vis_tmp);
            }
        }
    }

    run_single_slot_layers(eng, sess, start_pos, T);
    eng->sess_pos[sess] = start_pos + T;

    const __nv_bfloat16* d_last_h = eng->d_final_hidden + (size_t)(T - 1u) * c.hidden_size;
    cudaMemcpyAsync(eng->d_slot_hidden + (size_t)sess * c.hidden_size, d_last_h,
                    c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        m5_mtp_update_slot_hidden(eng->mtp, sess, d_last_h, eng->sess_pos[sess]);
    }

    if (compute_next_token) {
        launch_lm_head_fp32(d_last_h, eng->lm_head, eng->d_logits, 1u, st);
        cudaMemcpyAsync(eng->d_last_logits + (size_t)sess * c.vocab_size, eng->d_logits,
                        c.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
        M5SamplingParams sp = sampling ? *sampling : M5SamplingParams{};
        cudaMemcpyAsync(eng->d_sampling, &sp, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(eng->d_slot_ids, &sess, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
        launch_sample_tokens(eng->d_logits, 1u, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                             eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
        int32_t tok = 0;
        cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        if (next_token_out) *next_token_out = tok;
    }
    return true;
}

bool m5_engine_prefill_chunk(M5Engine* eng, uint32_t sess, const int32_t* tokens, uint32_t T,
                             bool compute_next_token, const M5SamplingParams* sampling,
                             int32_t* next_token_out, bool init_spec_slot0) {
    return m5_engine_prefill_chunk_multimodal(eng, sess, tokens, T, nullptr, 0u, 0u,
                                              compute_next_token, sampling, next_token_out, init_spec_slot0);
}

bool m5_engine_prefill_ragged(M5Engine* eng, uint32_t n_items, const M5RaggedChunkItem* items,
                              int32_t* next_tokens_out) {
    if (!eng || !items) return false;
    for (uint32_t i = 0u; i < n_items; ++i) {
        int32_t tok = 0;
        if (!m5_engine_prefill_chunk_multimodal(
                eng, items[i].sess, items[i].tokens, items[i].tok_len,
                items[i].images, items[i].num_images, items[i].prompt_tok_offset,
                items[i].compute_next_token, &items[i].sampling,
                items[i].compute_next_token ? &tok : nullptr, items[i].init_spec)) {
            return false;
        }
        if (next_tokens_out) next_tokens_out[i] = tok;
    }
    return true;
}

bool m5_engine_forward_verify_slot(M5Engine* eng, uint32_t sess, const int32_t* tokens, uint32_t K,
                                   float* d_logits_out, __nv_bfloat16* d_hidden_out) {
    if (!eng || sess >= eng->opts.max_batch || !tokens || K == 0u || K > eng->max_work_tokens) return false;
    const uint32_t start_pos = eng->sess_pos[sess];
    if (start_pos + K > eng->opts.max_ctx) return false;

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    cudaMemcpyAsync(eng->d_token_ids, tokens, K * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 K, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
    run_single_slot_layers(eng, sess, start_pos, K);
    eng->sess_pos[sess] = start_pos + K;

    if (d_hidden_out) {
        cudaMemcpyAsync(d_hidden_out, eng->d_final_hidden,
                        (size_t)K * c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    }
    if (d_logits_out) {
        launch_lm_head_fp32(eng->d_final_hidden, eng->lm_head, d_logits_out, K, st);
    }
    return true;
}

bool m5_engine_decode_slots(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                            const int32_t* input_tokens, const M5SamplingParams* sampling_params,
                            int32_t* next_tokens_out) {
    if (!eng || B == 0u || B > eng->opts.max_batch || !slot_ids || !input_tokens || !next_tokens_out) return false;
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    cudaStream_t st = eng->stream;

    std::vector<uint32_t> h_pos(B), h_seqlen(B);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch || eng->sess_pos[s] >= eng->opts.max_ctx) return false;
        h_pos[b]    = eng->sess_pos[s];
        h_seqlen[b] = h_pos[b] + 1u;
    }

    cudaMemcpyAsync(eng->d_token_ids, input_tokens, B * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_slot_ids,  slot_ids,     B * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_positions, h_pos.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_seq_lens,  h_seqlen.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 B, R, H, c.residual_in_fp32, st);

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);

        if (is_moe) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                     eng->d_moe_routed_in, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }
        launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                 eng->d_x_norm, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, B, false, st);
            launch_gdp_decode_batch(
                eng->d_mixer_proj, lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                eng->gdp_conv_states[g], eng->gdp_ssm_states[g], eng->d_slot_ids,
                eng->d_mixer_tmp, B, 1u,
                c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                c.gdp_conv_kernel, c.gdp_num_householder,
                c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, B, false, st);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, B, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf, B, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, B, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, B, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, B, false, st);
            }
            const bool use_sdsa = (c.index_topk > 0u && lw.has_indexer);
            if (use_sdsa) {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, B);
            }
            launch_kv_write_decode_batch(
                eng->d_k_buf, eng->d_v_buf, use_sdsa ? eng->d_idx_k : nullptr,
                eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                use_sdsa ? eng->idx_k_pools[a] : nullptr,
                eng->d_page_tables, eng->d_slot_ids, eng->d_positions,
                B, eng->max_pages_per_seq, M5_KV_PAGE_TOKENS,
                c.head_dim, c.index_head_dim, eng->kv_fp8, st);
            if (use_sdsa) {
                for (uint32_t b = 0u; b < B; ++b) {
                    launch_sdsa_select_topk(
                        eng->d_idx_q + (size_t)b * lw.idx_n_heads * c.index_head_dim,
                        eng->idx_k_pools[a],
                        eng->d_page_tables + (size_t)slot_ids[b] * eng->max_pages_per_seq,
                        h_pos[b], 1u, M5_KV_PAGE_TOKENS, c.index_head_dim, c.index_topk,
                        eng->d_sdsa_scores + (size_t)b * eng->opts.max_ctx,
                        eng->d_sdsa_topk   + (size_t)b * c.index_topk,
                        eng->d_sdsa_counts + b, st,
                        lw.idx_multi_head ? (eng->d_idx_w + (size_t)b * lw.idx_n_heads) : nullptr,
                        lw.idx_n_heads);
                }
            }
            launch_nope_mqa_decode_batch(
                eng->d_q_buf, eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                eng->d_page_tables, eng->d_slot_ids, eng->d_seq_lens,
                use_sdsa ? eng->d_sdsa_topk : nullptr,
                use_sdsa ? eng->d_sdsa_counts : nullptr,
                eng->d_mixer_tmp, B, eng->max_pages_per_seq,
                c.num_attention_heads, c.head_dim, M5_KV_PAGE_TOKENS, c.index_topk,
                1.0f / std::sqrt((float)c.head_dim), eng->kv_fp8, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, B, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            launch_linear_bf16(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid, B, false, st);
            launch_clamped_relu2_inplace(eng->d_moe_mid, B * c.intermediate_size, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, B, false, st);
        }

        launch_wide_write(eng->d_streams, eng->d_mixer_out,
                          lw.write_logit, lw.retention_logit, c.wide_max_forget,
                          B, R, H, c.residual_in_fp32, st);
        if (is_moe) run_shortcut_moe(eng, lw, B);
    }

    launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                             eng->d_final_hidden, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        eng->sess_pos[s] = h_seqlen[b];
        const __nv_bfloat16* d_h = eng->d_final_hidden + (size_t)b * H;
        cudaMemcpyAsync(eng->d_slot_hidden + (size_t)s * H, d_h, H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
        if (eng->mtp && m5_mtp_is_ready(eng->mtp)) m5_mtp_update_slot_hidden(eng->mtp, s, d_h, eng->sess_pos[s]);
    }

    launch_lm_head_fp32(eng->d_final_hidden, eng->lm_head, eng->d_logits, B, st);
    for (uint32_t b = 0u; b < B; ++b) {
        cudaMemcpyAsync(eng->d_last_logits + (size_t)slot_ids[b] * c.vocab_size,
                        eng->d_logits + (size_t)b * c.vocab_size,
                        c.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    std::vector<M5SamplingParams> h_sp(B);
    for (uint32_t b = 0u; b < B; ++b) h_sp[b] = sampling_params ? sampling_params[b] : M5SamplingParams{};
    cudaMemcpyAsync(eng->d_sampling, h_sp.data(), B * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
    launch_sample_tokens(eng->d_logits, B, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                         eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);

    cudaMemcpyAsync(next_tokens_out, eng->d_out_tokens, B * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return true;
}

bool m5_engine_spec_step_slot0(M5Engine* eng, int32_t cur_tok, uint32_t max_emit, bool allow_mtp,
                               int32_t* out_tokens, uint32_t* out_count,
                               uint64_t* out_drafted, uint64_t* out_accepted,
                               const M5SamplingParams* sampling) {
    if (!eng || !eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;
    return m5_mtp_run_spec_step_slot0(eng, eng->mtp, cur_tok, max_emit, allow_mtp,
                                      out_tokens, out_count, out_drafted, out_accepted, sampling);
}

bool m5_engine_spec_step_batch(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                               const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                               uint32_t req_kd, int32_t* out_tokens_stride8, uint32_t* out_counts,
                               uint64_t* out_drafted, uint64_t* out_accepted, uint32_t* out_used_kd,
                               const M5SamplingParams* sampling_params) {
    if (!eng || !eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;
    return m5_mtp_run_spec_step_batch(eng, eng->mtp, B, slot_ids, input_tokens, max_emit_per_slot,
                                      req_kd, out_tokens_stride8, out_counts,
                                      out_drafted, out_accepted, out_used_kd, sampling_params);
}

bool m5_engine_get_last_logits(M5Engine* eng, uint32_t sess, float* host_out_vocab) {
    if (!eng || sess >= eng->opts.max_batch || !host_out_vocab) return false;
    cudaStreamSynchronize(eng->stream);
    return cudaMemcpy(host_out_vocab, eng->d_last_logits + (size_t)sess * eng->cfg.vocab_size,
                      eng->cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}
