#pragma once
/*
 * Internal CUDA Engine Structures & Weight-Loading Helpers shared between
 * m5_engine.cu (Wave 1) and m5_mtp.cu (Wave 2).
 */

#include "m5_config.h"
#include "m5_kernels.h"
#include "m5_mtp.h"
#include "m5_safetensors.h"
#include "m5_vision.h"
#include "core/suffix_draft.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

struct M5LayerWeights {
    M5LayerType type     = M5_LAYER_GDP;
    uint32_t    attn_idx = UINT32_MAX;
    uint32_t    gdp_idx  = UINT32_MAX;
    uint32_t    moe_idx  = UINT32_MAX;

    /* Wide Residual R=3 connection around the primary mixer/MLP */
    const float*         read_logit       = nullptr; /* [R] FP32 */
    const float*         write_logit      = nullptr; /* [R] FP32 */
    const float*         retention_logit  = nullptr; /* [R] FP32 or nullptr */
    const __nv_bfloat16* input_ln_w       = nullptr; /* [H] BF16 */

    /* GDP (linear_attention / shortcut_moe_gdp) */
    sparkles::m5::M5LinearWeight gdp_in_proj{};
    const __nv_bfloat16*         gdp_conv_w  = nullptr; /* [conv_dim, conv_k] */
    const float*                 gdp_A_log   = nullptr; /* [n_heads] */
    const float*                 gdp_dt_bias = nullptr; /* [n_heads] */
    const __nv_bfloat16*         gdp_norm_w  = nullptr; /* [value_dim] */
    sparkles::m5::M5LinearWeight gdp_out_proj{};

    /* Attention (full_attention / shortcut_moe_attn) */
    bool                         fused_qkv = false;
    sparkles::m5::M5LinearWeight qkv_proj{};
    sparkles::m5::M5LinearWeight q_proj{};
    sparkles::m5::M5LinearWeight k_proj{};
    sparkles::m5::M5LinearWeight v_proj{};
    sparkles::m5::M5LinearWeight o_proj{};
    bool                         has_indexer = false;
    bool                         idx_multi_head = false;
    uint32_t                     idx_n_heads    = 1u;
    const __nv_bfloat16*         idx_q_norm_w   = nullptr; /* [H] LayerNorm weight (DSA) */
    const __nv_bfloat16*         idx_q_norm_b   = nullptr; /* [H] LayerNorm bias   (DSA) */
    sparkles::m5::M5LinearWeight idx_q_proj{};             /* [idx_n_heads * idx_dim, H] */
    sparkles::m5::M5LinearWeight idx_k_proj{};             /* [idx_dim, H] */
    const __nv_bfloat16*         idx_k_norm_w   = nullptr; /* [idx_dim] LayerNorm weight (DSA) */
    const __nv_bfloat16*         idx_k_norm_b   = nullptr; /* [idx_dim] LayerNorm bias   (DSA) */
    sparkles::m5::M5LinearWeight idx_w_proj{};             /* [idx_n_heads, H] (DSA) */

    /* Dense MLP (mlp) */
    sparkles::m5::M5LinearWeight mlp_up_proj{};
    sparkles::m5::M5LinearWeight mlp_down_proj{};

    /* Shortcut Latent MoE (shortcut_moe_attn / shortcut_moe_gdp) */
    const float*                  shortcut_read_logit  = nullptr; /* [R] FP32 */
    const __nv_bfloat16*          shortcut_input_ln_w  = nullptr; /* [H] BF16 */
    const __nv_bfloat16*          pre_moe_ln_w         = nullptr; /* [H] BF16 */
    const float*                  moe_read_logit       = nullptr; /* [R] FP32 */
    const float*                  moe_write_logit      = nullptr; /* [R] FP32 */
    const float*                  moe_retention_logit  = nullptr; /* [R] FP32 or nullptr */
    const __nv_bfloat16*          gate_w_bf16          = nullptr; /* [E, H] */
    const float*                  gate_w_fp32          = nullptr; /* [E, H] or nullptr */
    const float*                  e_score_bias         = nullptr; /* [E] FP32 or nullptr */
    sparkles::m5::M5LinearWeight  fc1_latent_proj{};
    sparkles::m5::M5ExpertWeights experts{};
    const __nv_bfloat16*          fc2_norm_w           = nullptr; /* [latent_dim] or nullptr */
    sparkles::m5::M5LinearWeight  fc2_latent_proj{};
    sparkles::m5::M5LinearWeight  shared_up_proj{};
    sparkles::m5::M5LinearWeight  shared_down_proj{};
    const __nv_bfloat16*          shortcut_post_norm_w = nullptr; /* [H] or nullptr */
};

struct M5StateSnapshot {
    uint32_t              num_gdp_layers = 0u;
    size_t                conv_bytes_per_layer = 0u;
    size_t                ssm_bytes_per_layer  = 0u;
    std::vector<uint8_t>  gdp_bytes;
    bool                  has_mtp = false;
    std::vector<uint8_t>  mtp_bytes;
    /* Track 7A: contiguous MTP KV + DSA indexer history for lossless prefix-cache hits */
    uint32_t              mtp_kv_start = UINT32_MAX;
    uint32_t              mtp_kv_end   = 0u;
    std::vector<uint8_t>  mtp_kv_bytes;
};

struct M5DecodeGraphSlot {
    cudaGraph_t     graph  = nullptr;
    cudaGraphExec_t exec   = nullptr;
    bool            failed = false;
};

struct M5DecodeGraphCache {
    static constexpr uint32_t MAX_GRAPH_B        = 64u;
    static constexpr uint32_t MAX_VERIFY_B       = 8u;
    static constexpr uint32_t MAX_VERIFY_K       = 8u; /* B==1: K in [2..8] (kd=1..7) */
    static constexpr uint32_t MAX_VERIFY_BATCH_K = 4u; /* B>=2: K in [2..4] (kd=1..3) */
    static constexpr uint32_t MAX_VERIFY_T       = 32u; /* max(1 * 8, 8 * 4) = 32 */
    static constexpr uint32_t VERIFY_META_WORDS  = 3u * MAX_VERIFY_T + MAX_VERIFY_B; /* 104 */
    /* [0] = dense (ctx <= index_topk or !sdsa), [1] = sparse (sdsa & ctx > index_topk) */
    M5DecodeGraphSlot decode[2][MAX_GRAPH_B + 1u]{};
    /* Dynamic-slot Fork-Join MTP verify graphs: B==1 K in [2..8], B in [2..8] K in [2..4] */
    M5DecodeGraphSlot verify[2][MAX_VERIFY_B + 1u][MAX_VERIFY_K + 1u]{};
    cudaStream_t      capture_stream = nullptr;
    cudaStream_t      moe_stream     = nullptr;
    cudaEvent_t       ev_fork        = nullptr;
    cudaEvent_t       ev_join        = nullptr;
    bool              in_warmup      = false;

    /* Persistent pinned host staging buffers for zero-alloc H2D / D2H step metadata */
    uint32_t          pinned_cap     = 0u;
    int32_t*          h_token_ids    = nullptr;
    uint32_t*         h_slot_ids     = nullptr;
    uint32_t*         h_positions    = nullptr;
    uint32_t*         h_seq_lens     = nullptr;
    M5SamplingParams* h_sampling     = nullptr;
    int32_t*          h_out_tokens   = nullptr;

    /* Persistent device + pinned host metadata for B==1 K=2..8 and B=2..8 K=2..4 verify graphs:
     * layout [0..31]=slot_ids (per token), [32..63]=positions, [64..95]=seq_lens,
     * [96..103]=uniq_slot_ids (1 per batch slot for batched GDP recurrence). */
    uint32_t*         d_verify_meta  = nullptr;
    uint32_t*         h_verify_meta  = nullptr;
    int32_t*          h_verify_toks  = nullptr;

    M5DecodeGraphCache() = default;
    M5DecodeGraphCache(const M5DecodeGraphCache&) = delete;
    M5DecodeGraphCache& operator=(const M5DecodeGraphCache&) = delete;

    void invalidate_graphs() {
        for (int m = 0; m < 2; ++m) {
            for (uint32_t b = 0u; b <= MAX_GRAPH_B; ++b) {
                if (decode[m][b].exec)  { cudaGraphExecDestroy(decode[m][b].exec); decode[m][b].exec  = nullptr; }
                if (decode[m][b].graph) { cudaGraphDestroy(decode[m][b].graph);    decode[m][b].graph = nullptr; }
                decode[m][b].failed = false;
            }
            for (uint32_t b = 0u; b <= MAX_VERIFY_B; ++b) {
                for (uint32_t k = 0u; k <= MAX_VERIFY_K; ++k) {
                    if (verify[m][b][k].exec)  { cudaGraphExecDestroy(verify[m][b][k].exec); verify[m][b][k].exec  = nullptr; }
                    if (verify[m][b][k].graph) { cudaGraphDestroy(verify[m][b][k].graph);    verify[m][b][k].graph = nullptr; }
                    verify[m][b][k].failed = false;
                }
            }
        }
    }

    void destroy() {
        invalidate_graphs();
        if (ev_join)        { cudaEventDestroy(ev_join);         ev_join        = nullptr; }
        if (ev_fork)        { cudaEventDestroy(ev_fork);         ev_fork        = nullptr; }
        if (moe_stream)     { cudaStreamDestroy(moe_stream);     moe_stream     = nullptr; }
        if (capture_stream) { cudaStreamDestroy(capture_stream); capture_stream = nullptr; }
        if (d_verify_meta)  { cudaFree(d_verify_meta);           d_verify_meta  = nullptr; }
        if (h_verify_meta)  { cudaFreeHost(h_verify_meta);       h_verify_meta  = nullptr; }
        if (h_verify_toks)  { cudaFreeHost(h_verify_toks);       h_verify_toks  = nullptr; }
        if (h_token_ids)    { cudaFreeHost(h_token_ids);         h_token_ids    = nullptr; }
        if (h_slot_ids)     { cudaFreeHost(h_slot_ids);          h_slot_ids     = nullptr; }
        if (h_positions)    { cudaFreeHost(h_positions);         h_positions    = nullptr; }
        if (h_seq_lens)     { cudaFreeHost(h_seq_lens);          h_seq_lens     = nullptr; }
        if (h_sampling)     { cudaFreeHost(h_sampling);          h_sampling     = nullptr; }
        if (h_out_tokens)   { cudaFreeHost(h_out_tokens);        h_out_tokens   = nullptr; }
        pinned_cap = 0u;
    }

    ~M5DecodeGraphCache() { destroy(); }
};

/* Runtime .svec activation steering device descriptors (CUDA-Graph safe) */
static constexpr uint32_t M5_STEER_MAX_VECS = sparkles::SVEC_MAX_VECTORS;
static constexpr uint32_t M5_STEER_PIN_RING = 8u;

struct alignas(16) M5SlotSteeringDev {
    int32_t vector_id;   /* -1 = inactive, 0..M5_STEER_MAX_VECS-1 */
    float   proj_scale;  /* directional projection scale (0.0f disables) */
    float   add_scale;   /* additive steering scale (0.0f disables) */
    uint8_t active;      /* 1 = active, 0 = paused/inactive */
    uint8_t pad[3];
};

struct M5SteerVecDesc {
    const __nv_bfloat16* ffn_data;        /* [popcount(ffn_layer_mask),  rank, H] BF16 */
    const __nv_bfloat16* attn_data;       /* [popcount(attn_layer_mask), rank, H] BF16 */
    uint64_t             ffn_layer_mask;  /* bit l => merged layer l in [0..num_hidden_layers-1] */
    uint64_t             attn_layer_mask; /* bit l => merged layer l in [0..num_hidden_layers-1] */
    uint32_t             rank;            /* 1..SVEC_MAX_RANK */
    uint32_t             pad;
};

struct M5SteerBank {
    uint32_t       num_vecs;
    uint32_t       pad;
    uint64_t       union_ffn_mask;
    uint64_t       union_attn_mask;
    M5SteerVecDesc vecs[M5_STEER_MAX_VECS];
};

struct M5Engine {
    M5ModelConfig    cfg{};
    M5RuntimeOptions opts{};
    cudaStream_t     stream = nullptr;
    std::string      model_dir;

    /* GPU memory accounting (supports NVLink P2P multi-GPU expert sharding for 422B Flash) */
    struct GpuAlloc {
        int   dev = 0;
        void* ptr = nullptr;
    };
    std::vector<int>      peer_gpus;
    std::vector<GpuAlloc> gpu_allocs;
    size_t                gpu_bytes = 0u;

    /* Embeddings, final norm & LM head */
    const __nv_bfloat16*         embed_tokens           = nullptr; /* [V, H] */
    const float*                 residual_readout_logit = nullptr; /* [R] */
    const __nv_bfloat16*         final_norm_w           = nullptr; /* [H] */
    sparkles::m5::M5LinearWeight lm_head{};
    M5WeightFormat               expert_format          = M5_WEIGHT_BF16;

    /* Layers */
    std::vector<M5LayerWeights>  layers;
    uint32_t                     num_attn_layers = 0u;
    uint32_t                     num_gdp_layers  = 0u;
    uint32_t                     num_moe_layers  = 0u;

    /* Paged KV cache pools (one per attention layer) */
    uint32_t                     kv_pool_pages     = 0u;
    uint32_t                     max_pages_per_seq = 0u;
    bool                         kv_fp8            = false;
    bool                         idx_fp8           = false;
    std::vector<void*>           k_pools;           /* [num_attn_layers] */
    std::vector<void*>           v_pools;           /* [num_attn_layers] */
    std::vector<float*>          k_scale_pools;     /* [num_attn_layers] if kv_fp8 */
    std::vector<float*>          v_scale_pools;     /* [num_attn_layers] if kv_fp8 */
    std::vector<void*>           idx_k_pools;       /* [num_attn_layers] BF16 or FP8-E4M3 if index_topk > 0 */
    std::vector<float*>          idx_k_scale_pools; /* [num_attn_layers] G32 FP32 scales if idx_fp8 */

    int32_t*                     d_page_tables = nullptr; /* [max_batch, max_pages_per_seq] */
    std::vector<int32_t>         h_page_tables;

    /* Recurrent GDP state pools (one per GDP layer) */
    std::vector<__nv_bfloat16*>  gdp_conv_states; /* [num_gdp][max_batch, conv_dim, conv_k-1] */
    std::vector<float*>          gdp_ssm_states;  /* [num_gdp][max_batch, n_heads, D_k, D_v] */

    /* Per-slot session state */
    std::vector<uint32_t>               sess_pos;
    std::vector<sparkles::SuffixIndex>  suffix_indices;

    /* Scratch buffers sized for max(prefill_chunk, max_batch * 8) tokens */
    uint32_t       max_work_tokens  = 0u;
    size_t         d_streams_bytes  = 0u;
    void*          d_streams        = nullptr; /* [max_T, R, H] FP32 or BF16 */
    __nv_bfloat16* d_x_norm         = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_mixer_proj     = nullptr; /* [max_T, max(gdp_in_proj, qkv_dim)] */
    __nv_bfloat16* d_mixer_tmp      = nullptr; /* [max_T, max(gdp_val, HQ*D)] */
    __nv_bfloat16* d_mixer_out      = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_q_buf          = nullptr; /* [max_T, HQ * D] */
    __nv_bfloat16* d_k_buf          = nullptr; /* [max_T, D] */
    __nv_bfloat16* d_v_buf          = nullptr; /* [max_T, D] */
    __nv_bfloat16* d_idx_q_in       = nullptr; /* [max_T, H] LayerNorm scratch for DSA indexer */
    __nv_bfloat16* d_idx_q          = nullptr; /* [max_T, idx_n_heads * idx_dim] */
    __nv_bfloat16* d_idx_k          = nullptr; /* [max_T, idx_dim] */
    __nv_bfloat16* d_idx_w          = nullptr; /* [max_T, idx_n_heads] */
    float*         d_sdsa_scores    = nullptr; /* [max_T, max_ctx] if SDSA */
    int32_t*       d_sdsa_topk      = nullptr; /* [max_T, top_k] if SDSA */
    int32_t*       d_sdsa_counts    = nullptr; /* [max_T] if SDSA */
    __nv_bfloat16* d_moe_routed_in  = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_moe_shared_in  = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_shared_mid     = nullptr; /* [max_T, shared_inter] Track A (strictly disjoint from Track B) */
    __nv_bfloat16* d_shared_out     = nullptr; /* [max_T, H] BF16 view of d_shared_out_f32 (Track A) */
    float*         d_shared_out_f32 = nullptr; /* [max_T, H] FP32 Track A (0-ULP shared_down output) */
    __nv_bfloat16* d_moe_latent_in  = nullptr; /* [max_T, latent_dim] */
    __nv_bfloat16* d_moe_latent_out = nullptr; /* [max_T, latent_dim] */
    __nv_bfloat16* d_moe_mid        = nullptr; /* [max_T * top_k, max(moe_I, shared_I, dense_I)] */
    float*         d_moe_acc        = nullptr; /* [max_T, latent_dim] */
    __nv_bfloat16* d_moe_out        = nullptr; /* [max_T, H] */
    int32_t*       d_topk_ids       = nullptr; /* [max_T, top_k] */
    float*         d_topk_w         = nullptr; /* [max_T, top_k] */
    __nv_bfloat16* d_final_hidden   = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_slot_hidden    = nullptr; /* [max_batch, H] last accepted hidden per slot */
    float*         d_logits         = nullptr; /* [max_batch * 8, V] */
    float*         d_last_logits    = nullptr; /* [max_batch, V] */
    int32_t*       d_token_ids      = nullptr; /* [max_T] */
    uint32_t*      d_slot_ids       = nullptr; /* [max_batch] */
    uint32_t*      d_positions      = nullptr; /* [max_batch] */
    uint32_t*      d_seq_lens       = nullptr; /* [max_batch] */
    M5SamplingParams* d_sampling    = nullptr; /* [max_batch] */
    int32_t*       d_out_tokens     = nullptr; /* [max_batch * 8] */
    uint32_t*      d_seen_mask      = nullptr; /* [max_batch, seen_mask_words] for presence_penalty */
    uint32_t       seen_mask_words  = 0u;      /* (vocab_size + 31) / 32 */

    /* Wave 2 & Wave 3 optional modules + Sprint 3 Full-Step Decode CUDA Graphs */
    M5MtpModule*          mtp    = nullptr;
    M5VisionModule*       vision = nullptr;
    M5DecodeGraphCache    decode_graphs{};
    std::atomic<uint64_t> lazy_graph_captures{0ull};

    /* Runtime .svec activation steering (zero overhead when unloaded) */
    M5SteerBank                               h_steer_bank{};
    M5SteerBank*                              d_steer_bank          = nullptr;
    M5SlotSteeringDev*                        d_slot_steering       = nullptr; /* [steer_slot_cap] */
    M5SlotSteeringDev*                        h_slot_steer_ring     = nullptr; /* pinned [M5_STEER_PIN_RING * steer_slot_cap] */
    uint32_t*                                 d_ragged_tok_slots    = nullptr; /* [max_work_tokens] */
    uint32_t                                  steer_slot_cap        = 0u;
    uint32_t                                  steer_pin_ring_idx    = 0u;
    std::vector<M5SlotSteeringDev>            h_slot_steer_decode;
    std::vector<M5SlotSteeringDev>            h_slot_steer_prefill;
    std::vector<sparkles::SteeringVectorInfo> steer_vec_infos;
    bool                                      steer_bank_ready      = false;
    bool                                      slot_steer_dirty      = false;
    bool                                      slot_steer_is_prefill = false;

    bool is_slot_steered(uint32_t sess, bool for_prefill) const {
        if (!steer_bank_ready || sess >= steer_slot_cap) return false;
        const M5SlotSteeringDev& c = for_prefill ? h_slot_steer_prefill[sess] : h_slot_steer_decode[sess];
        return c.active != 0u && c.vector_id >= 0 && (c.proj_scale != 0.0f || c.add_scale != 0.0f);
    }

    bool sync_slot_steering_async(uint32_t n_slots, const uint32_t* slots, bool for_prefill) {
        if (!steer_bank_ready || !d_slot_steering || !h_slot_steer_ring ||
            steer_slot_cap == 0u || n_slots == 0u) {
            return false;
        }
        bool any_active = false;
        for (uint32_t i = 0u; i < n_slots; ++i) {
            const uint32_t s = slots ? slots[i] : 0u;
            if (is_slot_steered(s, for_prefill)) {
                any_active = true;
                break;
            }
        }
        if (for_prefill) {
            if (!any_active) return false;
            if (slot_steer_dirty || !slot_steer_is_prefill) {
                steer_pin_ring_idx = (steer_pin_ring_idx + 1u) % M5_STEER_PIN_RING;
                M5SlotSteeringDev* dst_pin = h_slot_steer_ring + (size_t)steer_pin_ring_idx * steer_slot_cap;
                std::memcpy(dst_pin, h_slot_steer_prefill.data(),
                            (size_t)steer_slot_cap * sizeof(M5SlotSteeringDev));
                cudaMemcpyAsync(d_slot_steering, dst_pin,
                                (size_t)steer_slot_cap * sizeof(M5SlotSteeringDev),
                                cudaMemcpyHostToDevice, stream);
                slot_steer_dirty      = false;
                slot_steer_is_prefill = true;
            }
            return true;
        }
        /* Decode / verify: ALWAYS sync when dirty or switching from prefill mode so baked-in
         * CUDA Graph steering nodes see updated active=0 when a slot disables steering. */
        if (slot_steer_dirty || slot_steer_is_prefill) {
            steer_pin_ring_idx = (steer_pin_ring_idx + 1u) % M5_STEER_PIN_RING;
            M5SlotSteeringDev* dst_pin = h_slot_steer_ring + (size_t)steer_pin_ring_idx * steer_slot_cap;
            std::memcpy(dst_pin, h_slot_steer_decode.data(),
                        (size_t)steer_slot_cap * sizeof(M5SlotSteeringDev));
            cudaMemcpyAsync(d_slot_steering, dst_pin,
                            (size_t)steer_slot_cap * sizeof(M5SlotSteeringDev),
                            cudaMemcpyHostToDevice, stream);
            slot_steer_dirty      = false;
            slot_steer_is_prefill = false;
        }
        return any_active;
    }

    /* Helper allocators tracked in gpu_allocs (device 0 default, or peer GPU via NVLink P2P) */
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

    /* Pick GPU with enough free VRAM for a large expert layer (prefers GPU 0 while headroom allows,
     * spills cleanly to NVLink P2P peer GPUs when running 422B M5 Flash across 2x B200). */
    int pick_expert_device(size_t need_bytes, size_t gpu0_reserve_bytes = (size_t)24ull << 30) {
        if (peer_gpus.size() <= 1u) return 0;
        size_t free0 = 0u, total0 = 0u;
        cudaSetDevice(0);
        if (cudaMemGetInfo(&free0, &total0) == cudaSuccess && free0 >= need_bytes + gpu0_reserve_bytes) {
            return 0;
        }
        int best_dev = 0;
        size_t best_free = 0u;
        for (int dev : peer_gpus) {
            cudaSetDevice(dev);
            size_t f = 0u, tot = 0u;
            if (cudaMemGetInfo(&f, &tot) == cudaSuccess) {
                const size_t usable = (dev == 0 && f > gpu0_reserve_bytes) ? (f - gpu0_reserve_bytes) : f;
                if (usable > best_free) {
                    best_free = usable;
                    best_dev  = dev;
                }
            }
        }
        cudaSetDevice(0);
        return best_dev;
    }

    bool upload_f32(const sparkles::m5::M5SafetensorsReader& r,
                    const sparkles::m5::StTensorInfo* info,
                    const float*& dst_ptr);
    bool upload_bf16(const sparkles::m5::M5SafetensorsReader& r,
                     const sparkles::m5::StTensorInfo* info,
                     const __nv_bfloat16*& dst_ptr);
    bool load_linear(const sparkles::m5::M5SafetensorsReader& r,
                     const std::string& prefix,
                     uint32_t expected_rows, uint32_t expected_cols,
                     bool allow_nvfp4_quant,
                     sparkles::m5::M5LinearWeight& out);
    bool load_experts(const sparkles::m5::M5SafetensorsReader& r,
                      const std::string& moe_prefix,
                      uint32_t n_exp, uint32_t latent_dim, uint32_t inter_dim,
                      sparkles::m5::M5ExpertWeights& out);
};

/* Internal forward pass helpers exposed for Wave 2 MTP verification (1..8 slots x K tokens).
 * When d_tokens_in != nullptr, reads the B*K token IDs (slot-major [b*K + k]) directly from GPU
 * memory via async D2D copy (enabling zero-sync Draft Graph -> Verify Graph pipelining). */
bool m5_engine_forward_verify_slot(M5Engine* eng,
                                   uint32_t sess,
                                   const int32_t* tokens,
                                   uint32_t K,
                                   float* d_logits_out,        /* [K, V] FP32 */
                                   __nv_bfloat16* d_hidden_out,/* [K, H] BF16 */
                                   const int32_t* d_tokens_in = nullptr);

bool m5_engine_forward_verify_batch(M5Engine* eng,
                                    uint32_t B,
                                    const uint32_t* slot_ids,   /* [B] distinct slots */
                                    const int32_t* tokens,      /* [B * K] host or nullptr if d_tokens_in */
                                    uint32_t K,                 /* tokens per slot: [2..8] for B==1, [2..4] for B>=2 */
                                    float* d_logits_out,        /* [B * K, V] FP32 */
                                    __nv_bfloat16* d_hidden_out,/* [B * K, H] BF16 */
                                    const int32_t* d_tokens_in = nullptr);

/* Ensure decode/verify/MTP CUDA Graph streams, events, and pinned staging buffers are initialized. */
bool m5_engine_ensure_graph_resources(M5Engine* eng);

/* Zero-lcuda VmmSlab demand-paged KV helpers (implemented in m5_loader.cu). */
bool     m5_vmm_ensure_kv_pages_mapped(M5Engine* eng, uint32_t min_pages, cudaStream_t zero_stream);
bool     m5_vmm_ensure_session_kv_mapped(M5Engine* eng, uint32_t sess, uint32_t end_pos, cudaStream_t zero_stream);
bool     m5_vmm_is_active(const M5Engine* eng);
uint64_t m5_vmm_reserved_bytes(const M5Engine* eng);
uint64_t m5_vmm_mapped_bytes(const M5Engine* eng);

/* Extended Group-32 FP8 DSA Lightning Indexer & Multi-CTA Top-K launchers (implemented in kernels_attn.cu). */
namespace sparkles {
namespace m5 {

void launch_kv_write_prefill_ex(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    void* idx_k_pool,
    float* idx_k_scale_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8,
    cudaStream_t stream);

void launch_kv_write_decode_batch_ex(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    void* idx_k_pool,
    float* idx_k_scale_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8,
    cudaStream_t stream);

void launch_sdsa_select_topk_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream,
    const __nv_bfloat16* idx_w = nullptr,
    uint32_t index_n_heads = 1u);

void launch_sdsa_select_topk_decode_batch_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const __nv_bfloat16* idx_w,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_seq_lens,
    uint32_t B, uint32_t max_pages_per_seq, uint32_t max_ctx,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream);

/* Fused dual-input Wide-Residual Write: streams[r] = g_r * streams[r] + w_r * (update_a + update_b).
 * Eliminates accumulate=true RMW on d_moe_out and enables Track A Shared-Expert Fork-Join overlap. */
void launch_wide_write_add(
    void* streams,
    const __nv_bfloat16* update_a,
    const __nv_bfloat16* update_b,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream);

/* Exact FP32-output dense linear projection (0-ULP match to launch_linear_bf16 pre-BF16-round
 * for BF16/MXFP8/FP8 weights when T < 8 or capturing CUDA Graph). Returns false if caller
 * should fall back to BF16 launch_linear_bf16 (e.g. NVFP4/MXFP4 dense or prefill TC). */
bool try_launch_linear_fp32_out(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    float* Y_f32,
    uint32_t T,
    cudaStream_t stream);

/* Fused 0-ULP dual-input Wide-Residual Write combining BF16 routed output + FP32 shared output:
 *   u = bf16(update_f32 + bf16_to_f32(update_bf16))
 *   streams[r] = g_r * streams[r] + w_r * u
 * 0-ULP bit-exact to shared_down_proj(..., accumulate=true, out=d_moe_out) + launch_wide_write! */
void launch_wide_write_add_f32(
    void* streams,
    const __nv_bfloat16* update_bf16,
    const float* update_f32,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream);

} /* namespace m5 */
} /* namespace sparkles */
