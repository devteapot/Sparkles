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

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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

    std::vector<void*> gpu_allocs;
    size_t             gpu_bytes = 0u;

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

    /* Own contiguous BF16 KV cache for the single MTP attention layer:
     * [max_batch, max_ctx, head_dim] (HKV == 1 -> tiny VRAM: ~8 MiB at 16K ctx!) */
    __nv_bfloat16*        k_cache       = nullptr;
    __nv_bfloat16*        v_cache       = nullptr;
    __nv_bfloat16*        slot_hidden   = nullptr; /* [max_batch, H] latest accepted hidden */
    std::vector<uint32_t> slot_pos;                /* [max_batch] */
    std::vector<float>    accept_ema;              /* [max_batch] for adaptive kd */

    /* Scratch buffers for 1-token MTP draft steps + up to 8-token verification */
    __nv_bfloat16* d_tok_emb   = nullptr; /* [H] */
    __nv_bfloat16* d_eh_2h     = nullptr; /* [2*H] */
    __nv_bfloat16* d_h         = nullptr; /* [H] */
    __nv_bfloat16* d_h_out     = nullptr; /* [H] */
    __nv_bfloat16* d_x_norm    = nullptr; /* [H] */
    __nv_bfloat16* d_qkv_buf   = nullptr; /* [(HQ+2)*D] */
    __nv_bfloat16* d_q         = nullptr; /* [HQ*D] */
    __nv_bfloat16* d_k         = nullptr; /* [D] */
    __nv_bfloat16* d_v         = nullptr; /* [D] */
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
    int32_t*       d_tok_scalar    = nullptr; /* [1] */
    M5SamplingParams* d_greedy_sp  = nullptr; /* [1] */
    M5SamplingParams* d_stoch_sp   = nullptr; /* [1] */
    int32_t*       d_verify_toks   = nullptr; /* [8] */
    float*         d_draft_probs   = nullptr; /* [4, V] for lossless stochastic rejection sampling */
    float*         d_target_probs  = nullptr; /* [V] */
    float*         d_res_probs     = nullptr; /* [V] */
    float*         d_res_sum       = nullptr; /* [1] */
    uint32_t*      d_draft_seen    = nullptr; /* [seen_mask_words] */

    M5StateSnapshot* rollback_snap = nullptr;

    template <typename T>
    T* alloc_gpu(size_t count) {
        if (count == 0u) return nullptr;
        void* p = nullptr;
        const size_t bytes = count * sizeof(T);
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        gpu_allocs.push_back(p);
        gpu_bytes += bytes;
        return static_cast<T*>(p);
    }
};

namespace {

__device__ __forceinline__ float mtp_fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r);
    return r;
}

/* Single-token NoPE MQA attention on MTP's own contiguous BF16 KV cache.
 * Grid: (num_heads), Block: (128). Writes k_in/v_in at pos, then attends 0..pos. */
__global__ void mtp_kv_write_and_attn_kernel(
    const __nv_bfloat16* __restrict__ q_in,  /* [HQ, D] */
    const __nv_bfloat16* __restrict__ k_in,  /* [D] */
    const __nv_bfloat16* __restrict__ v_in,  /* [D] */
    __nv_bfloat16* __restrict__ k_cache_slot,/* [max_ctx, D] */
    __nv_bfloat16* __restrict__ v_cache_slot,/* [max_ctx, D] */
    __nv_bfloat16* __restrict__ out,         /* [HQ, D] */
    uint32_t pos, uint32_t D, float scale)
{
    const uint32_t h   = blockIdx.x;
    const uint32_t tid = threadIdx.x;

    /* Head 0 writes K/V into slot cache; sync via grid? No: write in every block (idempotent) or
     * better: separate tiny write before kernel, or read k_in/v_in directly when s == pos! */
    const __nv_bfloat16* q_row = q_in + (size_t)h * D;

    /* Each thread handles 2 elements of D=256 (or strided for arbitrary D) */
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t elems_per_t = (D + blockDim.x - 1u) / blockDim.x;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    __shared__ float smem[4]; /* 4 warps */

    for (uint32_t s = 0u; s <= pos; ++s) {
        const __nv_bfloat16* k_row = (s == pos) ? k_in : (k_cache_slot + (size_t)s * D);
        const __nv_bfloat16* v_row = (s == pos) ? v_in : (v_cache_slot + (size_t)s * D);

        float dot = 0.0f;
        for (uint32_t d = tid; d < D; d += blockDim.x) {
            dot += __bfloat162float(q_row[d]) * __bfloat162float(k_row[d]);
        }
        /* Warp reduce */
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if ((tid & 31u) == 0u) smem[tid >> 5] = dot;
        __syncthreads();
        float total = 0.0f;
        if (tid < 4u) total = smem[tid];
        if (tid < 32u) {
            for (int off = 2; off > 0; off >>= 1) total += __shfl_down_sync(0xFFFFFFFFu, total, off);
            if (tid == 0u) smem[0] = total * scale;
        }
        __syncthreads();
        const float score = smem[0];
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        for (uint32_t e = 0u; e < elems_per_t && e < 4u; ++e) {
            const uint32_t d = tid + e * blockDim.x;
            if (d < D) acc[e] = acc[e] * alpha + p * __bfloat162float(v_row[d]);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? mtp_fast_rcp_f32(l_sum) : 0.0f;
    __nv_bfloat16* o_row = out + (size_t)h * D;
    for (uint32_t e = 0u; e < elems_per_t && e < 4u; ++e) {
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

__global__ void gather_embed_one_kernel(
    const __nv_bfloat16* __restrict__ table,
    int32_t tok_id,
    __nv_bfloat16* __restrict__ out,
    uint32_t H)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) out[i] = table[(size_t)tok_id * H + i];
}

__global__ void split_qkv_one_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    uint32_t q_dim, uint32_t kv_dim)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = q_dim + 2u * kv_dim;
    if (i >= total) return;
    if (i < q_dim)                 q[i] = qkv[i];
    else if (i < q_dim + kv_dim)   k[i - q_dim] = qkv[i];
    else                           v[i - q_dim - kv_dim] = qkv[i];
}

static inline float host_philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint64_t x = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)salt * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

/* Execute 1 MTP draft step for slot `sess`, reading hidden `d_h_in` and token `tok_in`,
 * writing next hidden state to `d_h_out` and draft logits to `mtp->d_draft_logits`. */
bool mtp_step_one_logits(M5MtpModule* mtp, M5Engine* eng, uint32_t sess,
                         int32_t tok_in, const __nv_bfloat16* d_h_in, uint32_t pos,
                         __nv_bfloat16* d_h_out) {
    if (pos >= mtp->max_ctx) return false;
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = mtp->hidden_size;
    const uint32_t D = mtp->head_dim;
    const uint32_t q_dim = mtp->num_heads * D;
    cudaStream_t st = eng->stream;

    /* 1. Embed tok_in -> enorm(e) || hnorm(h_prev) -> eh_proj */
    gather_embed_one_kernel<<<(H + 255u) / 256u, 256, 0, st>>>(eng->embed_tokens, tok_in, mtp->d_tok_emb, H);
    launch_mtp_enorm_hnorm_concat(mtp->d_tok_emb, d_h_in, mtp->enorm_w, mtp->hnorm_w, mtp->d_eh_2h, 1u, H, mtp->rms_eps, st);
    launch_linear_bf16(mtp->d_eh_2h, mtp->eh_proj, mtp->d_h, 1u, false, st);

    /* 2. Shortcut MoE pre-attention norm (if enabled) */
    if (!mtp->disable_shortcut) {
        launch_rmsnorm_bf16(mtp->d_h, mtp->shortcut_input_ln_w, mtp->d_routed_in, 1u, H, mtp->rms_eps, st);
    }

    /* 3. Single-layer NoPE MQA Attention with plain residual */
    launch_rmsnorm_bf16(mtp->d_h, mtp->input_ln_w, mtp->d_x_norm, 1u, H, mtp->rms_eps, st);
    if (mtp->fused_qkv) {
        launch_linear_bf16(mtp->d_x_norm, mtp->qkv_proj, mtp->d_qkv_buf, 1u, false, st);
        split_qkv_one_kernel<<<(q_dim + 2u * D + 255u) / 256u, 256, 0, st>>>(
            mtp->d_qkv_buf, mtp->d_q, mtp->d_k, mtp->d_v, q_dim, D);
    } else {
        launch_linear_bf16(mtp->d_x_norm, mtp->q_proj, mtp->d_q, 1u, false, st);
        launch_linear_bf16(mtp->d_x_norm, mtp->k_proj, mtp->d_k, 1u, false, st);
        launch_linear_bf16(mtp->d_x_norm, mtp->v_proj, mtp->d_v, 1u, false, st);
    }

    __nv_bfloat16* k_slot = mtp->k_cache + (size_t)sess * mtp->max_ctx * D;
    __nv_bfloat16* v_slot = mtp->v_cache + (size_t)sess * mtp->max_ctx * D;
    mtp_kv_write_and_attn_kernel<<<mtp->num_heads, 128, 0, st>>>(
        mtp->d_q, mtp->d_k, mtp->d_v, k_slot, v_slot, mtp->d_attn_tmp,
        pos, D, 1.0f / std::sqrt((float)D));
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

    /* 5. Final layernorm + shared LM head -> mtp->d_draft_logits */
    launch_rmsnorm_bf16(mtp->d_h, mtp->final_ln_w, d_h_out, 1u, H, mtp->rms_eps, st);
    launch_lm_head_fp32(d_h_out, eng->lm_head, mtp->d_draft_logits, 1u, st);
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
        if (ema < 0.35f)      kd = 1u;
        else if (ema < 0.65f) kd = std::min(2u, mtp->max_depth);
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

    /* 1. Snapshot pre-verify GDP state for exact rollback if any draft is rejected */
    if (!m5_engine_save_snapshot(eng, sess, mtp->rollback_snap)) return false;

    /* 2. Generate kd draft tokens (SuffixIndex fast-path or repeated single-block MTP) */
    int32_t verify_seq[8]{};
    verify_seq[0] = cur_tok;
    uint32_t actual_kd = 0u;
    const uint32_t V = mtp->vocab_size;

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

    if (!used_suffix && allow_mtp) {
        const uint32_t H = mtp->hidden_size;
        __nv_bfloat16* h_cur = mtp->slot_hidden + (size_t)sess * H;
        uint32_t m_pos = mtp->slot_pos[sess];
        int32_t  t_in  = cur_tok;

        /* Copy slot seen-mask into draft scratch so tentative draft tokens never pollute slot_mask. */
        uint32_t* draft_mask = nullptr;
        if (slot_mask && mtp->d_draft_seen && sp_in.presence_penalty != 0.0f) {
            draft_mask = mtp->d_draft_seen;
            cudaMemcpyAsync(draft_mask, slot_mask, eng->seen_mask_words * sizeof(uint32_t),
                            cudaMemcpyDeviceToDevice, st);
        }

        M5SamplingParams sp_step = sp_in;
        sp_step.presence_reset = false;

        for (uint32_t d = 0u; d < kd; ++d) {
            if (!mtp_step_one_logits(mtp, eng, sess, t_in, h_cur, m_pos, mtp->d_h_out)) break;

            int32_t draft_tok = 0;
            if (is_greedy) {
                sp_step.counter = sp_in.counter + d;
                cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                launch_sample_tokens(mtp->d_draft_logits, 1u, V, mtp->d_stoch_sp, mtp->d_tok_scalar, st,
                                     draft_mask, nullptr, draft_mask ? eng->seen_mask_words : 0u);
            } else {
                float* q_row = mtp->d_draft_probs + (size_t)d * V;
                sp_step.counter = sp_in.counter + d;
                cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                launch_compute_filtered_probs(mtp->d_draft_logits, V, mtp->d_stoch_sp, draft_mask, q_row, st);
                launch_sample_from_probs(q_row, V, sp_in.seed, sp_in.counter + d, 0x51A7u + d,
                                         draft_mask, mtp->d_tok_scalar, st);
            }
            cudaMemcpyAsync(&draft_tok, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);

            verify_seq[1u + d] = draft_tok;
            actual_kd = d + 1u;
            /* Feed output hidden & draft token into next repeated depth step */
            cudaMemcpyAsync(mtp->d_x_norm, mtp->d_h_out, H * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, st);
            h_cur = mtp->d_x_norm;
            t_in  = draft_tok;
            ++m_pos;
        }
    }

    if (actual_kd == 0u) {
        int32_t tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &sess, &cur_tok, sampling, &tok)) return false;
        out_tokens[0] = tok;
        out_count = 1u;
        return true;
    }

    /* 3. Verify all K = 1 + actual_kd tokens in ONE main-model pass */
    const uint32_t K = 1u + actual_kd;
    if (!m5_engine_forward_verify_slot(eng, sess, verify_seq, K, mtp->d_verify_logits, mtp->d_verify_hidden)) {
        m5_engine_restore_snapshot(eng, sess, mtp->rollback_snap, pre_pos);
        return false;
    }

    /* 4. Exact acceptance: greedy match OR lossless Leviathan stochastic rejection sampling */
    uint32_t n_acc = 0u;
    if (is_greedy && sp_in.presence_penalty == 0.0f) {
        std::vector<M5SamplingParams> sp_arr(K, M5SamplingParams{});
        cudaMemcpyAsync(eng->d_sampling, sp_arr.data(), K * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        launch_sample_tokens(mtp->d_verify_logits, K, V, eng->d_sampling, mtp->d_verify_toks, st);
        int32_t target_toks[8]{};
        cudaMemcpyAsync(target_toks, mtp->d_verify_toks, K * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        for (uint32_t d = 0u; d < actual_kd; ++d) {
            if (target_toks[d] == verify_seq[1u + d]) {
                out_tokens[out_count++] = verify_seq[1u + d];
                ++n_acc;
            } else {
                out_tokens[out_count++] = target_toks[d]; /* Bonus corrected token */
                break;
            }
        }
        if (n_acc == actual_kd) {
            out_tokens[out_count++] = target_toks[actual_kd];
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
            launch_sample_tokens(mtp->d_verify_logits + (size_t)d * V, 1u, V, mtp->d_stoch_sp,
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
            launch_sample_tokens(mtp->d_verify_logits + (size_t)actual_kd * V, 1u, V, mtp->d_stoch_sp,
                                 mtp->d_tok_scalar, st, slot_mask, nullptr,
                                 slot_mask ? eng->seen_mask_words : 0u);
            int32_t bonus = 0;
            cudaMemcpyAsync(&bonus, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            out_tokens[out_count++] = bonus;
        }
    } else {
        /* Lossless Leviathan et al. stochastic rejection sampling:
         * Accept x_d ~ q_d with prob min(1, p_d(x_d) / q_d(x_d)); on rejection sample from
         * residual norm(max(0, p_d - q_d)). Exact marginal == target distribution p_d! */
        M5SamplingParams sp_step = sp_in;
        sp_step.presence_reset = false;
        bool rejected = false;
        for (uint32_t d = 0u; d < actual_kd; ++d) {
            sp_step.counter = sp_in.counter + d;
            cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
            launch_compute_filtered_probs(mtp->d_verify_logits + (size_t)d * V, V,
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
            launch_compute_filtered_probs(mtp->d_verify_logits + (size_t)actual_kd * V, V,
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

    /* 5. Exact transactional rollback if any draft token was rejected */
    const uint32_t accepted_in_len = 1u + n_acc; /* [cur_tok, draft_1, ..., draft_{n_acc}] */
    if (n_acc < actual_kd) {
        m5_engine_restore_snapshot(eng, sess, mtp->rollback_snap, pre_pos);
        if (!m5_engine_forward_verify_slot(eng, sess, verify_seq, accepted_in_len, nullptr, mtp->d_verify_hidden)) {
            return false;
        }
    }

    /* Update last accepted hidden state + last logits + MTP pos */
    const uint32_t H = mtp->hidden_size;
    const __nv_bfloat16* d_last_h = mtp->d_verify_hidden + (size_t)(accepted_in_len - 1u) * H;
    cudaMemcpyAsync(eng->d_slot_hidden + (size_t)sess * H, d_last_h, H * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, eng->stream);
    cudaMemcpyAsync(mtp->slot_hidden + (size_t)sess * H, d_last_h, H * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, eng->stream);
    cudaMemcpyAsync(eng->d_last_logits + (size_t)sess * mtp->vocab_size,
                    mtp->d_verify_logits + (size_t)n_acc * mtp->vocab_size,
                    mtp->vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
    mtp->slot_pos[sess] = pre_pos + accepted_in_len;
    cudaStreamSynchronize(eng->stream);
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
             eng->load_linear(reader, "mtp_linear", H, 2u * H, false, mtp->eh_proj) &&
             eng->upload_bf16(reader, reader.find_lm("mtp_norm.weight"), mtp->final_ln_w) &&
             eng->upload_bf16(reader, reader.find_lm(bp + ".attention_norm.weight"), mtp->input_ln_w);
        if (ok) {
            mtp->fused_qkv = false;
            ok = eng->load_linear(reader, attn_p + ".wq", q_dim, H, false, mtp->q_proj) &&
                 eng->load_linear(reader, attn_p + ".wk", kv_dim, H, false, mtp->k_proj) &&
                 eng->load_linear(reader, attn_p + ".wv", kv_dim, H, false, mtp->v_proj) &&
                 eng->load_linear(reader, attn_p + ".wo", H, q_dim, false, mtp->o_proj);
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
                 eng->load_experts(reader, bp, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, mtp->experts) &&
                 eng->load_linear(reader, bp + ".routed_expert_up_proj", H, c.moe_latent_size, false, mtp->fc2_latent_proj) &&
                 eng->load_linear(reader, bp + ".shared_experts.w1", c.shared_intermediate_size, H, false, mtp->shared_up_proj) &&
                 eng->load_linear(reader, bp + ".shared_experts.w2", H, c.shared_intermediate_size, false, mtp->shared_down_proj);
            if (const StTensorInfo* f2n = reader.find_lm(bp + ".routed_expert_norm.weight")) {
                eng->upload_bf16(reader, f2n, mtp->fc2_norm_w);
            }
        }
    } else {
        /* Load HF MTP weights using engine helpers (allocations tracked in eng->gpu_allocs) */
        const std::string bp = mp + ".block";
        const std::string attn_p = reader.find_lm(bp + ".mixer.o_proj.weight") ? (bp + ".mixer") : (bp + ".self_attn");
        const std::string moe_p  = bp + ".moe";

        ok = eng->upload_bf16(reader, reader.find_lm(mp + ".enorm.weight"), mtp->enorm_w) &&
             eng->upload_bf16(reader, reader.find_lm(mp + ".hnorm.weight"), mtp->hnorm_w) &&
             eng->load_linear(reader, mp + ".eh_proj", H, 2u * H, false, mtp->eh_proj) &&
             eng->upload_bf16(reader, reader.find_lm(mp + ".final_layernorm.weight"), mtp->final_ln_w) &&
             eng->upload_bf16(reader, reader.find_lm(bp + ".input_layernorm.weight"), mtp->input_ln_w);

        if (ok) {
            if (reader.find_lm(attn_p + ".qkv_proj.weight")) {
                mtp->fused_qkv = true;
                ok = eng->load_linear(reader, attn_p + ".qkv_proj", q_dim + 2u * kv_dim, H, false, mtp->qkv_proj);
            } else {
                mtp->fused_qkv = false;
                ok = eng->load_linear(reader, attn_p + ".q_proj", q_dim, H, false, mtp->q_proj) &&
                     eng->load_linear(reader, attn_p + ".k_proj", kv_dim, H, false, mtp->k_proj) &&
                     eng->load_linear(reader, attn_p + ".v_proj", kv_dim, H, false, mtp->v_proj);
            }
            ok = ok && eng->load_linear(reader, attn_p + ".o_proj", H, q_dim, false, mtp->o_proj);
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
                 eng->load_experts(reader, moe_p, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, mtp->experts) &&
                 eng->load_linear(reader, moe_p + ".fc2_latent_proj", H, c.moe_latent_size, false, mtp->fc2_latent_proj) &&
                 eng->load_linear(reader, moe_p + ".shared_experts.up_proj", c.shared_intermediate_size, H, false, mtp->shared_up_proj) &&
                 eng->load_linear(reader, moe_p + ".shared_experts.down_proj", H, c.shared_intermediate_size, false, mtp->shared_down_proj);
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
    mtp->k_cache         = mtp->alloc_gpu<__nv_bfloat16>((size_t)mtp->max_batch * mtp->max_ctx * c.head_dim);
    mtp->v_cache         = mtp->alloc_gpu<__nv_bfloat16>((size_t)mtp->max_batch * mtp->max_ctx * c.head_dim);
    mtp->slot_hidden     = mtp->alloc_gpu<__nv_bfloat16>((size_t)mtp->max_batch * H);
    mtp->d_tok_emb       = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_eh_2h         = mtp->alloc_gpu<__nv_bfloat16>(2u * H);
    mtp->d_h             = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_h_out         = mtp->alloc_gpu<__nv_bfloat16>(H);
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
    mtp->d_greedy_sp     = mtp->alloc_gpu<M5SamplingParams>(1u);
    mtp->d_stoch_sp      = mtp->alloc_gpu<M5SamplingParams>(1u);
    mtp->d_verify_toks   = mtp->alloc_gpu<int32_t>(8u);
    mtp->d_draft_probs   = mtp->alloc_gpu<float>((size_t)4u * c.vocab_size);
    mtp->d_target_probs  = mtp->alloc_gpu<float>(c.vocab_size);
    mtp->d_res_probs     = mtp->alloc_gpu<float>(c.vocab_size);
    mtp->d_res_sum       = mtp->alloc_gpu<float>(1u);
    mtp->d_draft_seen    = mtp->alloc_gpu<uint32_t>((c.vocab_size + 31u) / 32u);

    if (mtp->k_cache) {
        cudaMemset(mtp->k_cache, 0, (size_t)mtp->max_batch * mtp->max_ctx * c.head_dim * sizeof(__nv_bfloat16));
    }
    if (mtp->v_cache) {
        cudaMemset(mtp->v_cache, 0, (size_t)mtp->max_batch * mtp->max_ctx * c.head_dim * sizeof(__nv_bfloat16));
    }
    if (mtp->slot_hidden) {
        cudaMemset(mtp->slot_hidden, 0, (size_t)mtp->max_batch * H * sizeof(__nv_bfloat16));
    }
    if (mtp->d_draft_seen) {
        cudaMemset(mtp->d_draft_seen, 0, ((c.vocab_size + 31u) / 32u) * sizeof(uint32_t));
    }

    M5SamplingParams greedy{};
    cudaMemcpy(mtp->d_greedy_sp, &greedy, sizeof(M5SamplingParams), cudaMemcpyHostToDevice);
    mtp->slot_pos.assign(mtp->max_batch, 0u);
    mtp->accept_ema.assign(mtp->max_batch, 0.75f);
    mtp->rollback_snap = m5_engine_alloc_snapshot(eng);
    mtp->ready = (mtp->k_cache && mtp->v_cache && mtp->rollback_snap);
    return mtp;
}

void m5_mtp_destroy(M5MtpModule* mtp) {
    if (!mtp) return;
    if (mtp->rollback_snap) { m5_engine_free_snapshot(mtp->rollback_snap); mtp->rollback_snap = nullptr; }
    for (void* p : mtp->gpu_allocs) { if (p) cudaFree(p); }
    mtp->gpu_allocs.clear();
    delete mtp;
}

bool     m5_mtp_is_ready(const M5MtpModule* mtp)     { return mtp && mtp->ready; }
uint32_t m5_mtp_depth(const M5MtpModule* mtp)        { return (mtp && mtp->ready) ? mtp->max_depth : 0u; }
bool     m5_mtp_is_adaptive(const M5MtpModule* mtp)  { return mtp && mtp->ready && mtp->adaptive; }
double   m5_mtp_gpu_allocated_gb(const M5MtpModule* mtp) {
    return mtp ? (double)mtp->gpu_bytes / (1024.0 * 1024.0 * 1024.0) : 0.0;
}

void m5_mtp_reset_slot(M5MtpModule* mtp, uint32_t sess) {
    if (!mtp || sess >= mtp->max_batch) return;
    mtp->slot_pos[sess]   = 0u;
    mtp->accept_ema[sess] = 0.75f;
    const size_t kv_slot_elems = (size_t)mtp->max_ctx * mtp->head_dim;
    if (mtp->k_cache) {
        cudaMemset(mtp->k_cache + (size_t)sess * kv_slot_elems, 0, kv_slot_elems * sizeof(__nv_bfloat16));
    }
    if (mtp->v_cache) {
        cudaMemset(mtp->v_cache + (size_t)sess * kv_slot_elems, 0, kv_slot_elems * sizeof(__nv_bfloat16));
    }
    if (mtp->slot_hidden) {
        cudaMemset(mtp->slot_hidden + (size_t)sess * mtp->hidden_size, 0,
                   (size_t)mtp->hidden_size * sizeof(__nv_bfloat16));
    }
}

uint32_t m5_mtp_slot_pos(const M5MtpModule* mtp, uint32_t sess) {
    return (mtp && sess < mtp->max_batch) ? mtp->slot_pos[sess] : 0u;
}

size_t m5_mtp_snapshot_bytes(const M5MtpModule* mtp) {
    if (!mtp || !mtp->ready) return 0u;
    return (size_t)mtp->hidden_size * sizeof(__nv_bfloat16) + sizeof(uint32_t);
}

bool m5_mtp_save_slot_state(const M5MtpModule* mtp, uint32_t sess, void* dst_host_buf) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch || !dst_host_buf) return false;
    uint8_t* p = static_cast<uint8_t*>(dst_host_buf);
    const size_t hb = (size_t)mtp->hidden_size * sizeof(__nv_bfloat16);
    cudaMemcpy(p, mtp->slot_hidden + (size_t)sess * mtp->hidden_size, hb, cudaMemcpyDeviceToHost);
    std::memcpy(p + hb, &mtp->slot_pos[sess], sizeof(uint32_t));
    return true;
}

bool m5_mtp_restore_slot_state(M5MtpModule* mtp, uint32_t sess,
                               const void* src_host_buf, uint32_t restored_pos) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch || !src_host_buf) return false;
    const uint8_t* p = static_cast<const uint8_t*>(src_host_buf);
    const size_t hb = (size_t)mtp->hidden_size * sizeof(__nv_bfloat16);
    cudaMemcpy(mtp->slot_hidden + (size_t)sess * mtp->hidden_size, p, hb, cudaMemcpyHostToDevice);
    mtp->slot_pos[sess] = restored_pos;
    return true;
}

void m5_mtp_update_slot_hidden(M5MtpModule* mtp, uint32_t sess, const void* d_hidden_bf16, uint32_t pos) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch || !d_hidden_bf16) return;
    cudaMemcpy(mtp->slot_hidden + (size_t)sess * mtp->hidden_size, d_hidden_bf16,
               (size_t)mtp->hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice);
    mtp->slot_pos[sess] = pos;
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
        !max_emit_per_slot || !out_tokens_stride8 || !out_counts) {
        return false;
    }
    uint64_t total_d = 0ull, total_a = 0ull;
    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t cnt = 0u;
        const M5SamplingParams* sp = sampling_params ? &sampling_params[b] : nullptr;
        if (!run_slot_spec_transactional(
                eng, mtp, slot_ids[b], input_tokens[b], max_emit_per_slot[b], req_kd, true,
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
