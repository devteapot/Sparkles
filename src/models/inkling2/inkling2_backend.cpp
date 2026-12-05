/*
 * Thin coarse-grained SparklesBackend & BackendFactory adapter for Inkling-2-Mini.
 */

#include "models/inkling2/inkling2_backend.h"
#include "models/inkling2/inkling2_config.h"
#include "models/inkling2/inkling2_tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace sparkles {
namespace {

class Inkling2Backend final : public SparklesBackend {
public:
    Inkling2Backend(Inkling2Engine* eng, bool owns_engine)
        : eng_(eng), owns_engine_(owns_engine) {
        caps_.model_arch           = "inkling2";
        caps_.default_model_name   = "Inkling-2-Mini";
        caps_.max_batch            = inkling2_engine_max_batch(eng_);
        caps_.max_ctx              = inkling2_engine_max_ctx(eng_);
        caps_.vocab_size           = INK2_VOCAB_UNPADDED;
        caps_.prefill_chunk_cap    = inkling2_engine_prefill_chunk_cap(eng_);
        caps_.paged_kv             = inkling2_engine_is_paged_kv(eng_);
        caps_.kv_page_tokens       = INK2_KV_PAGE_TOKENS;
        caps_.kv_pool_pages        = inkling2_engine_kv_pool_pages(eng_);
        caps_.max_pages_per_seq    = inkling2_engine_max_pages_per_seq(eng_);
        caps_.uses_state_snapshots = true; /* sconv (3.83 MB) + 40-layer sliding KV ring */
        caps_.eos_token_ids        = {INK2_EOS_ID};
        caps_.has_speculation      = false;
    }

    ~Inkling2Backend() override {
        if (owns_engine_ && eng_) {
            inkling2_engine_free(eng_);
            eng_ = nullptr;
        }
    }

    const BackendCapabilities& caps() const override { return caps_; }

    double gpu_allocated_gb() const override {
        return inkling2_engine_gpu_allocated_gb(eng_);
    }

    std::vector<HealthField> extra_health_fields() const override {
        std::vector<HealthField> f;
        f.push_back(HealthField::make_bool("kv_fp8", inkling2_engine_is_kv_fp8(eng_)));
        f.push_back(HealthField::make_string("dense_mode",
            inkling2_dense_mode_name(inkling2_engine_dense_mode(eng_))));
        f.push_back(HealthField::make_u64("logical_layers", INK2_N_LOGICAL));
        f.push_back(HealthField::make_u64("loop_passes", INK2_LOOP_PASSES));
        return f;
    }

    void sync_stream() override { inkling2_engine_sync_stream(eng_); }
    void reset_session(uint32_t sess) override { inkling2_engine_reset_session(eng_, sess); }
    uint32_t session_pos(uint32_t sess) const override { return inkling2_engine_session_pos(eng_, sess); }

    bool set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) override {
        return inkling2_engine_set_session_pages(eng_, sess, pages, num_pages);
    }

    bool copy_kv_page(int32_t dst_page, int32_t src_page) override {
        return inkling2_engine_copy_kv_page(eng_, dst_page, src_page);
    }

    BackendSnapshot alloc_snapshot() override {
        return static_cast<BackendSnapshot>(inkling2_engine_alloc_snapshot(eng_));
    }

    void free_snapshot(BackendSnapshot snap) override {
        inkling2_engine_free_snapshot(static_cast<Inkling2StateSnapshot*>(snap));
    }

    size_t snapshot_bytes() const override {
        return inkling2_engine_snapshot_bytes(eng_);
    }

    bool save_snapshot(uint32_t sess, BackendSnapshot snap) override {
        return inkling2_engine_save_snapshot(eng_, sess, static_cast<Inkling2StateSnapshot*>(snap));
    }

    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        return inkling2_engine_restore_snapshot(
            eng_, sess, static_cast<const Inkling2StateSnapshot*>(snap), restored_pos);
    }

    bool prefill_chunk(uint32_t sess,
                       const int32_t* tokens,
                       uint32_t T,
                       bool compute_next_token,
                       const SamplingParams* sampling,
                       int32_t* next_token_out,
                       bool /*init_spec_slot0*/) override {
        return inkling2_engine_prefill_chunk(
            eng_, sess, tokens, T, compute_next_token, sampling, next_token_out);
    }

    bool decode_batch(uint32_t B,
                      const uint32_t* slot_ids,
                      const int32_t* input_tokens,
                      const SamplingParams* sampling_params,
                      int32_t* next_tokens_out) override {
        return inkling2_engine_decode_slots(
            eng_, B, slot_ids, input_tokens, sampling_params, next_tokens_out);
    }

private:
    Inkling2Engine*     eng_         = nullptr;
    bool                owns_engine_ = true;
    BackendCapabilities caps_{};
};

static bool parse_inkling2_args(const CommonLoadOptions& common,
                                const std::vector<std::string>& args,
                                Inkling2RuntimeOptions& opts,
                                std::string& err) {
    opts = Inkling2RuntimeOptions{};
    opts.max_batch      = std::max(1u, std::min(32u, common.max_batch));
    opts.max_ctx        = common.max_ctx;
    opts.prefill_chunk  = std::min(2048u, std::max(64u, common.prefill_chunk));
    opts.paged_kv       = common.paged_kv;
    opts.kv_pool_pages  = common.kv_pool_pages;
    opts.use_cuda_graph = common.use_cuda_graph;

    for (size_t i = 0u; i < args.size(); ++i) {
        if (args[i] == "--kv-fp8") {
            opts.kv_fp8 = true;
        } else if (args[i] == "--kv-bf16") {
            opts.kv_fp8 = false;
        } else if (args[i] == "--dense-bf16") {
            opts.dense_mode = INK2_DENSE_BF16;
        } else if (args[i] == "--dense-fp8") {
            opts.dense_mode = INK2_DENSE_FP8;
        } else if (args[i] == "--dense-nvfp4-attn") {
            opts.dense_mode = INK2_DENSE_NVFP4_ATTN;
        } else {
            err = "Unknown inkling2 option: " + args[i];
            return false;
        }
    }
    return true;
}

class Inkling2BackendFactory final : public BackendFactory {
public:
    const char* arch_name() const override { return "inkling2"; }
    const char* default_model_name() const override { return "Inkling-2-Mini"; }

    bool can_load_model(const std::string& model_path) const override {
        std::ifstream ifs(model_path + "/config.json");
        if (!ifs) return false;
        std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return body.find("\"inkling2_loop\"") != std::string::npos;
    }

    void print_options_help(FILE* out) const override {
        std::fprintf(out,
                     "  [inkling2 backend options]\n"
                     "    --kv-bf16            Use BF16 KV cache (default)\n"
                     "    --kv-fp8             Use FP8 KV cache (experimental)\n"
                     "    --dense-bf16         Native BF16 dense attention & LM head (default)\n"
                     "    --dense-fp8          On-load FP8 E4M3 dense attention & LM head\n"
                     "    --dense-nvfp4-attn   On-load NVFP4 blk-16 attention + FP8 E4M3 LM head\n");
    }

    bool validate_options(const std::vector<std::string>& backend_args, std::string& err) const override {
        CommonLoadOptions dummy{};
        Inkling2RuntimeOptions opts{};
        return parse_inkling2_args(dummy, backend_args, opts, err);
    }

    std::string default_tokenizer_dir(const CommonLoadOptions& common,
                                      const std::vector<std::string>& /*backend_args*/) const override {
        return common.model_path.empty() ? std::string("models/Inkling-2-Mini") : common.model_path;
    }

    std::unique_ptr<SparklesTokenizer> create_tokenizer(const std::string& tokenizer_dir,
                                                        std::string& err) const override {
        auto tok = std::make_unique<Inkling2Tokenizer>();
        if (!tok->load(tokenizer_dir)) {
            err = "Failed to load Inkling2Tokenizer from " + tokenizer_dir;
            return nullptr;
        }
        return tok;
    }

    std::unique_ptr<SparklesBackend> create_backend(const CommonLoadOptions& common,
                                                    const std::vector<std::string>& backend_args,
                                                    double* out_load_s,
                                                    std::string& err) const override {
        Inkling2RuntimeOptions opts{};
        if (!parse_inkling2_args(common, backend_args, opts, err)) return nullptr;
        Inkling2Engine* eng = inkling2_engine_create(common.model_path.c_str(), &opts, out_load_s);
        if (!eng) {
            err = "inkling2_engine_create failed for " + common.model_path;
            return nullptr;
        }
        return make_inkling2_backend(eng, true);
    }
};

} /* anonymous namespace */

std::unique_ptr<SparklesBackend> make_inkling2_backend(Inkling2Engine* eng, bool owns_engine) {
    return std::make_unique<Inkling2Backend>(eng, owns_engine);
}

std::unique_ptr<BackendFactory> make_inkling2_backend_factory() {
    return std::make_unique<Inkling2BackendFactory>();
}

} /* namespace sparkles */
