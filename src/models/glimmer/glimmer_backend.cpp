/*
 * SparklesBackend & BackendFactory Adapter for Muse-Glimmer-1.5-30B (`--arch glimmer`).
 *
 * Pure C++17 host TU (no CUDA headers) — invokes the SM121 CUDA engine through
 * the coarse-grained C API in glimmer_config.h at most once per scheduler tick.
 */

#include "glimmer_backend.h"
#include "glimmer_config.h"
#include "glimmer_tokenizer.h"

#include <cstdio>
#include <string>
#include <vector>

namespace sparkles {
namespace {

bool parse_glimmer_backend_args(const std::vector<std::string>& args,
                                GlimmerRuntimeOptions& opts,
                                std::string& err) {
    for (size_t i = 0u; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--no-vision") {
            opts.enable_vision = false;
        } else if (a == "--no-tma-prefill") {
            opts.use_tma_prefill = false;
        } else if (a == "--no-lm-head-q2") {
            opts.use_lm_head_q2 = false;
        } else if (a == "--kv-nvfp4") {
            opts.kv_nvfp4 = true;
        } else {
            err = "unknown glimmer backend option: " + a;
            return false;
        }
    }
    return true;
}

class GlimmerBackend final : public SparklesBackend {
public:
    explicit GlimmerBackend(GlimmerEngine* eng) : eng_(eng) {
        const GlimmerModelConfig* cfg = glimmer_engine_config(eng_);
        caps_.model_arch           = "glimmer";
        caps_.default_model_name   = (glimmer_engine_weight_format(eng_) == GLIMMER_WEIGHT_NVFP4)
                                         ? "Muse-Glimmer-1.5-30B-NVFP4"
                                         : "Muse-Glimmer-1.5-30B";
        caps_.max_batch            = glimmer_engine_max_batch(eng_);
        caps_.max_ctx              = glimmer_engine_max_ctx(eng_);
        caps_.vocab_size           = cfg ? cfg->vocab_size : GLIMMER_DEFAULT_VOCAB_SIZE;
        caps_.prefill_chunk_cap    = glimmer_engine_prefill_chunk_cap(eng_);
        caps_.paged_kv             = glimmer_engine_is_paged_kv(eng_);
        caps_.kv_page_tokens       = GLIMMER_KV_PAGE_TOKENS;
        caps_.kv_pool_pages        = glimmer_engine_kv_pool_pages(eng_);
        caps_.max_pages_per_seq    = glimmer_engine_max_pages_per_seq(eng_);
        caps_.uses_state_snapshots = (cfg && cfg->num_swa_layers() > 0u);
        if (cfg && !cfg->eos_token_ids.empty()) {
            caps_.eos_token_ids = cfg->eos_token_ids;
        } else {
            caps_.eos_token_ids = {GLIMMER_DEFAULT_EOS_ID, GLIMMER_DEFAULT_EOT_ID};
        }
        caps_.has_vision           = false; /* Phase 1: text trunk */
        caps_.image_token_id       = cfg ? cfg->image_token_id : GLIMMER_DEFAULT_IMAGE_TOKEN_ID;
        caps_.vision_spatial_merge = cfg ? cfg->vision_spatial_merge : 2u;
        caps_.has_prompt_logprobs  = true;
    }

    ~GlimmerBackend() override {
        if (eng_) {
            glimmer_engine_free(eng_);
            eng_ = nullptr;
        }
    }

    const BackendCapabilities& caps() const override { return caps_; }
    double gpu_allocated_gb() const override { return glimmer_engine_gpu_allocated_gb(eng_); }

    std::vector<HealthField> extra_health_fields() const override {
        const GlimmerModelConfig* c = glimmer_engine_config(eng_);
        std::vector<HealthField> fields;
        fields.push_back(HealthField::make_string("weight_format",
            glimmer_weight_format_name(glimmer_engine_weight_format(eng_))));
        fields.push_back(HealthField::make_string("kv_format",
            glimmer_engine_is_kv_nvfp4(eng_) ? "nvfp4_hybrid" : "bf16"));
        fields.push_back(HealthField::make_bool("tma_prefill",
            glimmer_engine_use_tma_prefill(eng_)));
        fields.push_back(HealthField::make_bool("lm_head_q2",
            glimmer_engine_use_lm_head_q2(eng_)));
        fields.push_back(HealthField::make_u64("q2_fallbacks",
            glimmer_engine_q2_fallback_count(eng_)));
        fields.push_back(HealthField::make_u64("full_attn_layers", c ? c->num_full_attn_layers() : 0u));
        fields.push_back(HealthField::make_u64("swa_layers",       c ? c->num_swa_layers() : 0u));
        fields.push_back(HealthField::make_u64("sliding_window",   c ? c->sliding_window : 0u));
        fields.push_back(HealthField::make_bool("vision_enabled",  false));
        fields.push_back(HealthField::make_bool("vmm_active",      glimmer_engine_vmm_active(eng_)));
        fields.push_back(HealthField::make_double("vmm_reserved_mb",
            (double)glimmer_engine_vmm_reserved_bytes(eng_) / (1024.0 * 1024.0)));
        fields.push_back(HealthField::make_double("vmm_mapped_mb",
            (double)glimmer_engine_vmm_mapped_bytes(eng_) / (1024.0 * 1024.0)));
        fields.push_back(HealthField::make_u64("lazy_graph_captures",
            glimmer_engine_lazy_graph_captures(eng_)));
        return fields;
    }

    bool warmup_serving_graphs(double* out_warmup_ms) override {
        return glimmer_engine_warmup_serving_graphs(eng_, out_warmup_ms);
    }
    uint64_t lazy_graph_captures() const override { return glimmer_engine_lazy_graph_captures(eng_); }
    void sync_stream() override { glimmer_engine_sync_stream(eng_); }

    void reset_session(uint32_t sess) override { glimmer_engine_reset_session(eng_, sess); }
    uint32_t session_pos(uint32_t sess) const override { return glimmer_engine_session_pos(eng_, sess); }
    bool set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) override {
        return glimmer_engine_set_session_pages(eng_, sess, pages, num_pages);
    }
    bool copy_kv_page(int32_t dst_page, int32_t src_page) override {
        return glimmer_engine_copy_kv_page(eng_, dst_page, src_page);
    }

    BackendSnapshot alloc_snapshot() override {
        return static_cast<BackendSnapshot>(glimmer_engine_alloc_snapshot(eng_));
    }
    void free_snapshot(BackendSnapshot snap) override {
        glimmer_engine_free_snapshot(static_cast<GlimmerStateSnapshot*>(snap));
    }
    size_t snapshot_bytes() const override { return glimmer_engine_snapshot_bytes(eng_); }
    bool save_snapshot(uint32_t sess, BackendSnapshot snap) override {
        return glimmer_engine_save_snapshot(eng_, sess, static_cast<GlimmerStateSnapshot*>(snap));
    }
    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        return glimmer_engine_restore_snapshot(
            eng_, sess, static_cast<const GlimmerStateSnapshot*>(snap), restored_pos);
    }

    bool prefill_chunk(uint32_t sess, const int32_t* tokens, uint32_t T,
                       bool compute_next_token, const SamplingParams* sampling,
                       int32_t* next_token_out, bool init_spec_slot0) override {
        (void)init_spec_slot0;
        return glimmer_engine_prefill_chunk(eng_, sess, tokens, T, compute_next_token,
                                            sampling, next_token_out);
    }

    bool prefill_chunk_logprobs(uint32_t sess,
                                const int32_t* tokens,
                                uint32_t T,
                                const int32_t* target_next_tokens,
                                float* out_logprobs,
                                bool compute_next_token,
                                const SamplingParams* sampling,
                                int32_t* next_token_out,
                                float* out_next_token_logprob = nullptr) override {
        return glimmer_engine_prefill_chunk_logprobs(
            eng_, sess, tokens, T, target_next_tokens, out_logprobs,
            compute_next_token, sampling, next_token_out, out_next_token_logprob);
    }

    bool decode_batch(uint32_t B, const uint32_t* slot_ids, const int32_t* input_tokens,
                      const SamplingParams* sampling_params, int32_t* next_tokens_out) override {
        return glimmer_engine_decode_slots(eng_, B, slot_ids, input_tokens,
                                           sampling_params, next_tokens_out);
    }

private:
    GlimmerEngine*      eng_ = nullptr;
    BackendCapabilities caps_{};
};

class GlimmerBackendFactory final : public BackendFactory {
public:
    const char* arch_name() const override { return "glimmer"; }
    const char* default_model_name() const override { return "Muse-Glimmer-1.5-30B"; }

    bool can_load_model(const std::string& model_path) const override {
        return glimmer_is_model_dir(model_path);
    }

    void print_options_help(FILE* out) const override {
        std::fprintf(out,
            "Muse-Glimmer-1.5-30B backend options (--arch glimmer):\n"
            "  --no-vision            Disable multimodal vision encoder (Phase 1 default)\n"
            "  --no-tma-prefill       Disable SM121 2-term NVFP4 Early-TMA prefill (use cuBLAS fallback)\n"
            "  --no-lm-head-q2        Disable exact 2-stage Q2 greedy lm_head screening\n"
            "  --kv-nvfp4             Enable QAD unit-scale NVFP4 KV cache on 13 full NoPE layers\n");
    }

    bool validate_options(const std::vector<std::string>& backend_args, std::string& err) const override {
        GlimmerRuntimeOptions tmp{};
        return parse_glimmer_backend_args(backend_args, tmp, err);
    }

    std::string default_tokenizer_dir(const CommonLoadOptions& common,
                                      const std::vector<std::string>& backend_args) const override {
        (void)backend_args;
        return common.model_path;
    }

    std::unique_ptr<SparklesTokenizer> create_tokenizer(const std::string& tokenizer_dir,
                                                        std::string& err) const override {
        auto tok = std::make_unique<GlimmerTokenizer>();
        if (!tok->load(tokenizer_dir)) {
            err = "failed to load Muse-Glimmer tokenizer from '" + tokenizer_dir + "'";
            return nullptr;
        }
        return tok;
    }

    std::unique_ptr<SparklesBackend> create_backend(const CommonLoadOptions& common,
                                                    const std::vector<std::string>& backend_args,
                                                    double* out_load_s,
                                                    std::string& err) const override {
        GlimmerRuntimeOptions opts{};
        opts.max_batch      = common.max_batch;
        opts.max_ctx        = common.max_ctx;
        opts.prefill_chunk  = common.prefill_chunk;
        opts.paged_kv       = common.paged_kv;
        opts.kv_pool_pages  = common.kv_pool_pages;
        opts.use_cuda_graph = common.use_cuda_graph;

        if (!parse_glimmer_backend_args(backend_args, opts, err)) {
            return nullptr;
        }

        GlimmerEngine* eng = glimmer_engine_create(common.model_path.c_str(), &opts, out_load_s);
        if (!eng) {
            err = "glimmer_engine_create failed for '" + common.model_path + "'";
            return nullptr;
        }
        return std::make_unique<GlimmerBackend>(eng);
    }
};

} /* anonymous namespace */

std::unique_ptr<BackendFactory> make_glimmer_backend_factory() {
    return std::make_unique<GlimmerBackendFactory>();
}

} /* namespace sparkles */
