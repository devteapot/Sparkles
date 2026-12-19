#pragma once
/*
 * Internal SM121 Engine Structures shared between glimmer_loader.cu and glimmer_engine.cu.
 */

#include "core/vmm_slab.h"
#include "glimmer_config.h"
#include "glimmer_kernels.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct GlimmerLayerWeights {
    GlimmerLayerType                     layer_type               = GLIMMER_LAYER_SLIDING_ATTN;
    uint32_t                             kind_layer_idx           = 0u; /* Index in full-attn or SWA pool */
    float                                rope_theta               = 0.0f;
    const double*                        d_inv_freq_f64           = nullptr; /* nullptr => NoPE */

    __nv_bfloat16*                       input_layernorm          = nullptr; /* [H] centered (1+w) */
    __nv_bfloat16*                       post_attention_layernorm = nullptr; /* [H] centered (1+w) */
    __nv_bfloat16*                       pre_feedforward_layernorm = nullptr; /* [H] centered (1+w) */
    __nv_bfloat16*                       post_feedforward_layernorm = nullptr; /* [H] centered (1+w) */

    sparkles::glimmer::GlimmerLinearWeight qkvg_proj{};                      /* [2*Q_dim + 2*KV_dim, H] */
    sparkles::glimmer::GlimmerLinearWeight o_proj{};                         /* [H, Q_dim] */
    sparkles::glimmer::GlimmerLinearWeight gate_up_proj{};                   /* [2*I, H] */
    sparkles::glimmer::GlimmerLinearWeight down_proj{};                      /* [H, I] */
};

struct GlimmerStateSnapshot {
    uint32_t       saved_pos      = 0u;
    uint32_t       num_swa_layers = 0u;
    uint32_t       sliding_window = 0u;
    uint32_t       kv_dim         = 0u;
    __nv_bfloat16* d_swa_k        = nullptr; /* [num_swa_layers, sliding_window, kv_dim] */
    __nv_bfloat16* d_swa_v        = nullptr;
};

struct GlimmerEngine {
    GlimmerModelConfig    cfg{};
    GlimmerRuntimeOptions opts{};

    cudaStream_t          stream      = nullptr;
    cublasHandle_t        cublas      = nullptr;
    void*                 d_cublas_ws = nullptr;
    size_t                cublas_ws_bytes = 0u;

    /* Owned GPU allocations freed in glimmer_engine_free() */
    std::vector<void*>    owned_gpu_allocs;
    size_t                gpu_weight_bytes  = 0u;
    size_t                gpu_scratch_bytes = 0u;

    /* Weights */
    GlimmerWeightFormat                embed_format    = GLIMMER_WEIGHT_BF16;
    __nv_bfloat16*                     d_embed_tokens  = nullptr; /* BF16 [V, H] */
    uint8_t*                           d_embed_nvfp4_w = nullptr; /* NVFP4 U8 [V, H/2] */
    uint8_t*                           d_embed_nvfp4_s = nullptr; /* NVFP4 F8_E4M3 [V, H/16] */
    float                              embed_nvfp4_s2  = 1.0f;    /* NVFP4 F32 weight_scale_2 */
    __nv_bfloat16*                     d_final_norm    = nullptr; /* [H] standard (w) */
    sparkles::glimmer::GlimmerLinearWeight lm_head{};             /* [V, H] */
    std::vector<GlimmerLayerWeights>   layers;
    std::unordered_map<uint32_t, double*> rope_inv_freq_tables;  /* key: float bits of theta */

    /* Demand-paged KV cache backed by sparkles::VmmSlab (zero libcuda.so DT_NEEDED) */
    uint32_t              num_full_layers   = 0u;
    uint32_t              num_swa_layers    = 0u;
    uint32_t              max_pages_per_seq = 0u;
    uint32_t              kv_pool_pages     = 0u;
    uint32_t              max_M             = 0u;
    sparkles::VmmSlab     full_k_slab;
    sparkles::VmmSlab     full_v_slab;
    sparkles::VmmSlab     swa_k_slab;
    sparkles::VmmSlab     swa_v_slab;

    /* Session state & page tables */
    std::vector<uint32_t> h_session_pos;
    std::vector<int32_t>  h_page_tables; /* [max_batch * max_pages_per_seq] */
    int32_t*              d_page_tables = nullptr;

    /* Activation & decode scratch buffers */
    int32_t*              d_tok_in        = nullptr; /* [max_M] */
    uint32_t*             d_slot_in       = nullptr; /* [max_batch] */
    uint32_t*             d_pos_in        = nullptr; /* [max_M] */
    __nv_bfloat16*        d_x             = nullptr; /* [max_M, H] */
    __nv_bfloat16*        d_x_norm        = nullptr; /* [max_M, H] */
    __nv_bfloat16*        d_sub_out       = nullptr; /* [max_M, H] */
    __nv_bfloat16*        d_qkvg          = nullptr; /* [max_M, 2*Q_dim + 2*KV_dim] */
    __nv_bfloat16*        d_q             = nullptr; /* [max_M, Q_dim] */
    __nv_bfloat16*        d_k             = nullptr; /* [max_M, KV_dim] */
    __nv_bfloat16*        d_v             = nullptr; /* [max_M, KV_dim] */
    __nv_bfloat16*        d_g             = nullptr; /* [max_M, Q_dim] */
    __nv_bfloat16*        d_attn_out      = nullptr; /* [max_M, Q_dim] */
    __nv_bfloat16*        d_mlp_gate_up   = nullptr; /* [max_M, 2*I] */
    __nv_bfloat16*        d_mlp_act       = nullptr; /* [max_M, I] */

    /* Reusable NVFP4 -> BF16 dequant tile scratch (strictly <= 256 MiB, allocated only for NVFP4 models) */
    __nv_bfloat16*        d_dequant_scratch     = nullptr;
    size_t                dequant_scratch_elems = 0u;

    /* Split-KV decode scratch */
    float*                d_split_o       = nullptr; /* [max_batch, Hq, MAX_SPLITS, D] */
    float*                d_split_m       = nullptr; /* [max_batch, Hq, MAX_SPLITS] */
    float*                d_split_l       = nullptr; /* [max_batch, Hq, MAX_SPLITS] */

    /* Logits, sampling & logprob scratch */
    float*                d_logits        = nullptr; /* [max_batch, V] per-slot last logits */
    float*                d_logits_tmp    = nullptr; /* [max_batch, V] batch decode scratch */
    GlimmerSamplingParams* d_sample_params = nullptr; /* [max_batch] */
    int32_t*              d_sample_out    = nullptr; /* [max_batch] */
    uint32_t*             d_seen_masks    = nullptr; /* [max_batch, mask_words] */
    uint32_t              mask_words      = 0u;
    int32_t*              d_lp_targets    = nullptr; /* [max_batch] */
    float*                d_lp_out        = nullptr; /* [max_batch] */

    /* Helpers */
    size_t full_kv_bytes_per_page() const {
        return (size_t)num_full_layers * GLIMMER_KV_PAGE_TOKENS * cfg.kv_dim() * sizeof(__nv_bfloat16);
    }

    size_t swa_kv_bytes_per_slot() const {
        return (size_t)num_swa_layers * cfg.sliding_window * cfg.kv_dim() * sizeof(__nv_bfloat16);
    }

    bool ensure_full_pages_mapped(uint32_t num_pages, cudaStream_t st) {
        if (num_full_layers == 0u || num_pages == 0u) return true;
        const size_t need = (size_t)num_pages * full_kv_bytes_per_page();
        return full_k_slab.ensure_mapped(need, st) && full_v_slab.ensure_mapped(need, st);
    }

    bool ensure_swa_slot_mapped(uint32_t sess, cudaStream_t st) {
        if (num_swa_layers == 0u || cfg.sliding_window == 0u) return true;
        const size_t need = (size_t)(sess + 1u) * swa_kv_bytes_per_slot();
        return swa_k_slab.ensure_mapped(need, st) && swa_v_slab.ensure_mapped(need, st);
    }

    bool ensure_session_kv_mapped(uint32_t sess, uint32_t target_pos, cudaStream_t st) {
        if (!ensure_swa_slot_mapped(sess, st)) return false;
        if (num_full_layers == 0u || target_pos == 0u) return true;
        const uint32_t need_logical = (target_pos + GLIMMER_KV_PAGE_TOKENS - 1u) / GLIMMER_KV_PAGE_TOKENS;
        if (need_logical > max_pages_per_seq) return false;
        const int32_t* pt = h_page_tables.data() + (size_t)sess * max_pages_per_seq;
        uint32_t max_pp = 0u;
        for (uint32_t p = 0u; p < need_logical; ++p) {
            if (pt[p] < 0 || (uint32_t)pt[p] >= kv_pool_pages) return false;
            if ((uint32_t)pt[p] > max_pp) max_pp = (uint32_t)pt[p];
        }
        return ensure_full_pages_mapped(max_pp + 1u, st);
    }

    size_t vmm_reserved_bytes() const {
        return full_k_slab.reserved() + full_v_slab.reserved() +
               swa_k_slab.reserved()  + swa_v_slab.reserved();
    }

    size_t vmm_mapped_bytes() const {
        return full_k_slab.mapped() + full_v_slab.mapped() +
               swa_k_slab.mapped()  + swa_v_slab.mapped();
    }

    bool vmm_active() const {
        return full_k_slab.using_vmm() || swa_k_slab.using_vmm();
    }

    double total_gpu_gb() const {
        const size_t total = gpu_weight_bytes + gpu_scratch_bytes + cublas_ws_bytes + vmm_mapped_bytes();
        return (double)total / (1024.0 * 1024.0 * 1024.0);
    }
};
