/*
 * Thin Qwen4-35B-A3B SparklesBackend & BackendFactory implementation.
 */

#include "models/qwen4/qwen4_backend.h"
#include "models/qwen4/qwen4_config.h"
#include "models/qwen4/qwen4_bpe.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace sparkles {
namespace {

class Qwen4Backend final : public SparklesBackend {
public:
    Qwen4Backend(Qwen4Engine* eng, bool owns_engine)
        : eng_(eng), owns_engine_(owns_engine)
    {
        populate_caps();
    }

    ~Qwen4Backend() override {
        if (owns_engine_ && eng_) {
            qwen4_engine_free(eng_);
            eng_ = nullptr;
        }
    }

    const BackendCapabilities& caps() const override { return caps_; }

    double gpu_allocated_gb() const override {
        return qwen4_engine_gpu_allocated_gb(eng_);
    }

    std::vector<HealthField> extra_health_fields() const override {
        std::vector<HealthField> fields;
        fields.reserve(11u);
        fields.push_back(HealthField::make_bool("kv_fp8", qwen4_engine_is_kv_fp8(eng_)));
        fields.push_back(HealthField::make_bool("kv_nvfp4", qwen4_engine_is_kv_nvfp4(eng_)));
        fields.push_back(HealthField::make_bool("dflash2", qwen4_engine_has_dflash2(eng_)));
        fields.push_back(HealthField::make_bool("dflash2_nvfp4", qwen4_engine_has_dflash2_nvfp4(eng_)));
        fields.push_back(HealthField::make_bool("dflash2_tree", qwen4_engine_has_dflash2_tree(eng_)));
        fields.push_back(HealthField::make_bool("batch_dflash2", qwen4_engine_has_batch_dflash2(eng_)));
        fields.push_back(HealthField::make_u64("batch_dflash2_cap", qwen4_engine_batch_dflash2_cap(eng_)));
        fields.push_back(HealthField::make_bool("gdn_state_bf16", qwen4_engine_is_gdn_state_bf16(eng_)));
        fields.push_back(HealthField::make_bool("batch_mtp", qwen4_engine_has_batch_mtp(eng_)));
        fields.push_back(HealthField::make_u64("batch_mtp_cap", qwen4_engine_batch_mtp_cap(eng_)));
        fields.push_back(HealthField::make_u64("lazy_graph_captures", qwen4_engine_lazy_graph_captures(eng_)));
        return fields;
    }

    bool warmup_serving_graphs(double* out_warmup_ms) override {
        return qwen4_engine_warmup_serving_graphs(eng_, out_warmup_ms);
    }

    uint64_t lazy_graph_captures() const override {
        return qwen4_engine_lazy_graph_captures(eng_);
    }

    void sync_stream() override {
        qwen4_engine_sync_stream(eng_);
    }

    void reset_session(uint32_t sess) override {
        qwen4_engine_reset_session(eng_, sess);
    }

    uint32_t session_pos(uint32_t sess) const override {
        return qwen4_engine_session_pos(eng_, sess);
    }

    bool set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) override {
        return qwen4_engine_set_session_pages(eng_, sess, pages, num_pages);
    }

    bool copy_kv_page(int32_t dst_page, int32_t src_page) override {
        return qwen4_engine_copy_kv_page(eng_, dst_page, src_page);
    }

    BackendSnapshot alloc_snapshot() override {
        return static_cast<BackendSnapshot>(qwen4_engine_alloc_snapshot(eng_));
    }

    void free_snapshot(BackendSnapshot snap) override {
        qwen4_engine_free_snapshot(static_cast<Qwen4HybridSnapshot*>(snap));
    }

    size_t snapshot_bytes() const override {
        return qwen4_engine_snapshot_bytes(eng_);
    }

    bool save_snapshot(uint32_t sess, BackendSnapshot snap) override {
        return qwen4_engine_save_snapshot(eng_, sess, static_cast<Qwen4HybridSnapshot*>(snap));
    }

    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        return qwen4_engine_restore_snapshot(
            eng_, sess, static_cast<const Qwen4HybridSnapshot*>(snap), restored_pos);
    }

    bool snapshot_has_mtp(BackendSnapshot snap) const override {
        return qwen4_engine_snapshot_has_mtp(static_cast<const Qwen4HybridSnapshot*>(snap));
    }

    bool snapshot_has_block_spec(BackendSnapshot snap) const override {
        return qwen4_engine_snapshot_has_dflash2(static_cast<const Qwen4HybridSnapshot*>(snap));
    }

    bool prefill_chunk(uint32_t sess,
                       const int32_t* tokens,
                       uint32_t T,
                       bool compute_next_token,
                       const SamplingParams* sampling,
                       int32_t* next_token_out,
                       bool init_spec_slot0) override {
        return qwen4_engine_prefill_chunk(
            eng_, sess, tokens, T, compute_next_token, sampling, next_token_out, init_spec_slot0);
    }

    bool prefill_ragged_chunks(uint32_t n_items,
                               const RaggedChunkItem* items,
                               int32_t* next_tokens_out) override {
        return qwen4_engine_prefill_ragged_chunks(eng_, n_items, items, next_tokens_out);
    }

    bool decode_batch(uint32_t B,
                      const uint32_t* slot_ids,
                      const int32_t* input_tokens,
                      const SamplingParams* sampling_params,
                      int32_t* next_tokens_out) override {
        return qwen4_engine_decode_slots(eng_, B, slot_ids, input_tokens, sampling_params, next_tokens_out);
    }

    uint32_t mtp_slot_pos(uint32_t sess) const override {
        return qwen4_engine_mtp_slot_pos(eng_, sess);
    }

    bool block_spec_slot_valid(uint32_t sess) const override {
        return qwen4_engine_df_slot_valid(eng_, sess);
    }

    bool spec_step_slot0(int32_t cur_tok,
                         uint32_t max_emit,
                         bool allow_mtp,
                         bool allow_block_spec,
                         std::vector<int32_t>& emitted_out,
                         uint64_t* out_drafted,
                         uint64_t* out_accepted,
                         const SamplingParams* sampling) override {
        return qwen4_engine_spec_step_slot0(
            eng_, cur_tok, max_emit, allow_mtp, allow_block_spec,
            emitted_out, out_drafted, out_accepted, sampling);
    }

    bool spec_step_batch(BatchSpecMode mode,
                         uint32_t B,
                         const uint32_t* slot_ids,
                         const int32_t* input_tokens,
                         const uint32_t* max_emit_per_slot,
                         bool allow_block_spec,
                         BatchSpecResult& result,
                         const SamplingParams* sampling_params) override {
        if (!result.out_tokens_stride8 || !result.out_counts) return false;
        if (mode == BatchSpecMode::BLOCK_SPEC) {
            return qwen4_engine_decode_slots_dflash2(
                eng_, B, slot_ids, input_tokens, max_emit_per_slot, allow_block_spec,
                result.out_tokens_stride8, result.out_counts,
                &result.drafted, &result.accepted, &result.ran_block_verify, sampling_params);
        }
        if (mode == BatchSpecMode::MTP1) {
            if (B == 0u || B > 32u) return false;
            int32_t tok0[32];
            int32_t tok1[32];
            if (!qwen4_engine_decode_slots_mtp1(
                    eng_, B, slot_ids, input_tokens, tok0, tok1, result.out_counts,
                    &result.drafted, &result.accepted, sampling_params)) {
                return false;
            }
            for (uint32_t i = 0u; i < B; ++i) {
                result.out_tokens_stride8[(size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT + 0u] = tok0[i];
                result.out_tokens_stride8[(size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT + 1u] = tok1[i];
            }
            result.ran_block_verify = false;
            return true;
        }
        return false;
    }

    void suffix_reset_slot(uint32_t sess) override {
        qwen4_engine_suffix_reset_slot(eng_, sess);
    }

    void suffix_observe_slot(uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n) override {
        qwen4_engine_suffix_observe_slot(eng_, sess, start_pos, tokens, n);
    }

    bool suffix_batch_has_match(uint32_t B, const uint32_t* slot_ids) const override {
        return qwen4_engine_suffix_batch_has_match(eng_, B, slot_ids);
    }

private:
    void populate_caps() {
        const Qwen4Config& c = qwen4_engine_config(eng_);
        caps_.model_arch           = "qwen4";
        caps_.default_model_name   = "Qwen4-35B-A3B";
        caps_.max_batch            = qwen4_engine_max_batch(eng_);
        caps_.max_ctx              = qwen4_engine_max_ctx(eng_);
        caps_.vocab_size           = c.vocab_size;
        caps_.prefill_chunk_cap    = qwen4_engine_prefill_chunk_cap(eng_);
        caps_.paged_kv             = qwen4_engine_is_paged_kv(eng_);
        caps_.kv_page_tokens       = 16u;
        caps_.kv_pool_pages        = qwen4_engine_kv_pool_pages(eng_);
        caps_.max_pages_per_seq    = qwen4_engine_max_pages_per_seq(eng_);
        caps_.uses_state_snapshots = true;
        caps_.eos_token_ids.clear();
        caps_.eos_token_ids.push_back(c.eos_token_id_0);
        if (c.eos_token_id_1 != c.eos_token_id_0) {
            caps_.eos_token_ids.push_back(c.eos_token_id_1);
        }
        caps_.has_speculation      = qwen4_engine_has_speculation(eng_);
        caps_.has_block_spec       = qwen4_engine_has_dflash2(eng_);
        caps_.has_batch_block_spec = qwen4_engine_has_batch_dflash2(eng_);
        caps_.batch_block_spec_cap = qwen4_engine_batch_dflash2_cap(eng_);
        caps_.max_block_spec_emit  = BatchSpecResult::MAX_EMIT_PER_SLOT;
        caps_.has_mtp              = qwen4_engine_has_mtp(eng_);
        caps_.has_batch_mtp        = qwen4_engine_has_batch_mtp(eng_);
        caps_.batch_mtp_cap        = qwen4_engine_batch_mtp_cap(eng_);
        caps_.has_suffix_spec      = qwen4_engine_has_suffix_spec(eng_);
    }

    Qwen4Engine*        eng_         = nullptr;
    bool                owns_engine_ = true;
    BackendCapabilities caps_{};
};

struct Qwen4ParsedArgs {
    Qwen4RuntimeOptions opts{};
    std::string         ple_dir;
    int                 dflash_shortlist = -1;
};

static bool parse_qwen4_backend_args(const CommonLoadOptions& common,
                                     const std::vector<std::string>& args,
                                     Qwen4ParsedArgs& out,
                                     std::string& err) {
    out = Qwen4ParsedArgs{};
    out.opts.max_batch      = std::max(1u, std::min(32u, common.max_batch));
    out.opts.max_ctx        = common.max_ctx;
    out.opts.prefill_chunk  = common.prefill_chunk;
    out.opts.paged_kv       = common.paged_kv;
    out.opts.kv_pool_pages  = common.kv_pool_pages;
    out.opts.use_cuda_graph = common.use_cuda_graph;
    out.opts.kv_fp8         = true;
    out.opts.indexer_fp8    = true;

    bool df_quant_explicit = false;
    bool mtp_explicit      = false;
    bool no_mtp_tier       = false;
    for (size_t i = 0u; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need = [&](const std::string& flag, std::string& val) -> bool {
            if (i + 1u >= args.size()) {
                err = "Missing argument for " + flag;
                return false;
            }
            val = args[++i];
            return true;
        };

        std::string v;
        if (a == "--ple-dir") {
            if (!need(a, out.ple_dir)) return false;
        } else if (a == "--ple-fp8-file") {
            if (!need(a, out.opts.ple_fp8_file)) return false;
            out.opts.ple_fp8 = true;
        } else if (a == "--ple-fp8") {
            out.opts.ple_fp8 = true;
        } else if (a == "--kv-fp8") {
            out.opts.kv_fp8 = true;
            out.opts.kv_nvfp4 = false;
        } else if (a == "--no-kv-fp8") {
            out.opts.kv_fp8 = false;
        } else if (a == "--kv-nvfp4") {
            out.opts.kv_nvfp4 = true;
            out.opts.kv_fp8 = false;
        } else if (a == "--no-kv-nvfp4") {
            out.opts.kv_nvfp4 = false;
        } else if (a == "--indexer-fp8") {
            out.opts.indexer_fp8 = true;
        } else if (a == "--no-indexer-fp8") {
            out.opts.indexer_fp8 = false;
        } else if (a == "--gdn-state-bf16") {
            out.opts.gdn_state_bf16 = true;
        } else if (a == "--prefill-mode") {
            if (!need(a, v)) return false;
            out.opts.prefill_mode = (uint32_t)strtoul(v.c_str(), nullptr, 10);
        } else if (a == "--mtp") {
            if (!need(a, v)) return false;
            out.opts.mtp_depth = std::min(3u, (uint32_t)strtoul(v.c_str(), nullptr, 10));
            mtp_explicit = true;
        } else if (a == "--batch-mtp-cap") {
            if (!need(a, v)) return false;
            const uint32_t cap = (uint32_t)strtoul(v.c_str(), nullptr, 10);
            out.opts.batch_mtp_cap = (cap == 0u) ? 0u : std::max(2u, std::min(16u, cap));
        } else if (a == "--no-mtp-tier") {
            no_mtp_tier = true;
        } else if (a == "--dflash2") {
            if (!need(a, out.opts.dflash2_dir)) return false;
        } else if (a == "--dflash2-nvfp4") {
            out.opts.dflash2_nvfp4 = true;
            out.opts.dflash2_fp8   = false;
            df_quant_explicit      = true;
        } else if (a == "--dflash2-fp8") {
            out.opts.dflash2_fp8   = true;
            out.opts.dflash2_nvfp4 = false;
            df_quant_explicit      = true;
        } else if (a == "--dflash2-bf16") {
            out.opts.dflash2_fp8   = false;
            out.opts.dflash2_nvfp4 = false;
            df_quant_explicit      = true;
        } else if (a == "--dflash2-max-draft") {
            if (!need(a, v)) return false;
            out.opts.dflash2_max_draft = (uint32_t)strtoul(v.c_str(), nullptr, 10);
        } else if (a == "--dflash2-adaptive") {
            out.opts.dflash2_adaptive = true;
        } else if (a == "--dflash2-tree-cap") {
            if (!need(a, v)) return false;
            out.opts.dflash2_tree_cap = (int)strtol(v.c_str(), nullptr, 10);
        } else if (a == "--no-dflash2-tree") {
            out.opts.dflash2_tree_cap = 0;
        } else if (a == "--dflash-full-head") {
            out.dflash_shortlist = 0;
        } else if (a == "--dflash-shortlist") {
            if (!need(a, v)) return false;
            out.dflash_shortlist = (int)strtol(v.c_str(), nullptr, 10);
        } else if (a == "--suffix-spec") {
            out.opts.suffix_spec = true;
        } else {
            err = "Unknown option: " + a;
            return false;
        }
    }

    if (!out.opts.dflash2_dir.empty() && !df_quant_explicit) {
        out.opts.dflash2_nvfp4 = true;
    }
    /* Automatic DFlash2 (B=1..4) -> Batched MTP-1 (B=5..8) speculative tiering:
     * When --dflash2 is active with max_batch >= 5 (and neither --mtp nor --no-mtp-tier was passed),
     * enable built-in MTP-1 automatically so B=5..8 waves accelerate seamlessly instead of dropping to plain decode! */
    if (!out.opts.dflash2_dir.empty() && !mtp_explicit && !no_mtp_tier && out.opts.max_batch >= 5u) {
        out.opts.mtp_depth = 1u;
    }
    return true;
}

static bool has_suffix(const std::string& s, const char* suf) {
    const size_t slen = strlen(suf);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suf) == 0;
}

class Qwen4BackendFactory final : public BackendFactory {
public:
    const char* arch_name() const override { return "qwen4"; }
    const char* default_model_name() const override { return "Qwen4-35B-A3B"; }

    bool can_load_model(const std::string& model_path) const override {
        if (has_suffix(model_path, ".q4gb10")) return true;
        std::ifstream f(model_path, std::ios::binary);
        if (!f.is_open()) return false;
        char magic[8] = {};
        f.read(magic, sizeof(magic));
        return f.gcount() == 8 && memcmp(magic, Q4GB10_MAGIC, 8) == 0;
    }

    void print_options_help(FILE* out) const override {
        fprintf(out,
            "Qwen4 Backend Options (--arch qwen4):\n"
            "  --ple-dir <dir>              HF safetensors dir for external PLE shards\n"
            "  --ple-fp8-file <path>        Pre-baked PLEFP8 binary file (~2.7s warm load)\n"
            "  --ple-fp8                    Quantize PLE table on-GPU to FP8 E4M3\n"
            "  --kv-fp8                     FP8 E4M3 QSA KV cache (default)\n"
            "  --kv-nvfp4                   QAT-native NVFP4 QSA KV cache (~1.76x smaller KV pool, -21%% KL, 1M paged)\n"
            "  --indexer-fp8                FP8 E4M3 QSA indexer pool (recommended)\n"
            "  --gdn-state-bf16             Store GDN recurrent state S in BF16 (saves ~1 GB @ c32, +13-21%% c16-c32)\n"
            "  --prefill-mode <0|1|2>       Prefill GEMM mode (default: 1)\n"
            "  --mtp <0..3>                 MTP draft depth (c1 single-user + lossless batched MTP-1 up to c16, default: 0, auto=1 with --dflash2 when max-batch>=5)\n"
            "  --batch-mtp-cap <N>          Max concurrent batch size for Batched MTP-1 (2..16, 0=auto)\n"
            "  --no-mtp-tier                Disable automatic Batched MTP-1 tiering when --dflash2 is enabled\n"
            "  --dflash2 <dir>              DFlash2 drafter dir for c1 + batched c2..c4 fast path (NVFP4 + SWITCH default on)\n"
            "  --dflash2-nvfp4              Quantize DFlash2 5-layer qkv/o/mlp to NVFP4 (default when --dflash2 set)\n"
            "  --dflash2-fp8                Use FP8 DFlash2 weights instead of NVFP4\n"
            "  --dflash2-bf16               Use BF16 DFlash2 weights instead of NVFP4\n"
            "  --dflash2-max-draft <N>      Cap DFlash2 verify width (1..7)\n"
            "  --dflash2-adaptive           Confidence-adaptive DFlash2 verify width (CUDA SWITCH graph)\n"
            "  --dflash2-tree-cap <N>       Max total tokens in forked c1 tree verify (0=off, 2..16, auto=16 w/ adaptive)\n"
            "  --no-dflash2-tree            Disable c1 forked DFS tree verification (linear chain only)\n"
            "  --dflash-full-head           Force full 248K DFlash2 draft lm_head (disables L2 shortlist+supp)\n"
            "  --dflash-shortlist <N>       Set DFlash2 static shortlist vocab size (default: 65536, 0=full 248K)\n"
            "  --suffix-spec                Zero-VRAM SuffixIndex drafter / hybrid\n");
    }

    bool validate_options(const std::vector<std::string>& backend_args,
                          std::string& err) const override {
        CommonLoadOptions dummy{};
        Qwen4ParsedArgs parsed{};
        return parse_qwen4_backend_args(dummy, backend_args, parsed, err);
    }

    std::string default_tokenizer_dir(const CommonLoadOptions& common,
                                      const std::vector<std::string>& backend_args) const override {
        Qwen4ParsedArgs parsed{};
        std::string ignore_err;
        if (parse_qwen4_backend_args(common, backend_args, parsed, ignore_err) && !parsed.ple_dir.empty()) {
            return parsed.ple_dir;
        }
        return "models/Qwen4-35B-A3B";
    }

    std::unique_ptr<SparklesTokenizer> create_tokenizer(
        const std::string& tokenizer_dir,
        std::string& err) const override {
        auto tok = std::make_unique<Qwen4Tokenizer>();
        if (!tok->load(tokenizer_dir)) {
            err = "Failed to load Qwen4 tokenizer from " + tokenizer_dir;
            return nullptr;
        }
        return tok;
    }

    std::unique_ptr<SparklesBackend> create_backend(
        const CommonLoadOptions& common,
        const std::vector<std::string>& backend_args,
        double* out_load_s,
        std::string& err) const override {
        Qwen4ParsedArgs parsed{};
        if (!parse_qwen4_backend_args(common, backend_args, parsed, err)) {
            return nullptr;
        }
        if (parsed.dflash_shortlist >= 0) {
            qwen4::dflash2_set_default_shortlist_vocab((uint32_t)parsed.dflash_shortlist);
        }
        const char* kv_mode = parsed.opts.kv_nvfp4 ? "nvfp4" : (parsed.opts.kv_fp8 ? "fp8" : "fp16");
        fprintf(stderr, "[sparkles_server] Loading model %s (arch=qwen4, max_batch=%u, max_ctx=%u, paged_kv=%d, kv=%s)...\n",
                common.model_path.c_str(), parsed.opts.max_batch, parsed.opts.max_ctx,
                parsed.opts.paged_kv ? 1 : 0, kv_mode);
        Qwen4Engine* eng = qwen4_engine_load(
            common.model_path.c_str(),
            parsed.ple_dir.empty() ? nullptr : parsed.ple_dir.c_str(),
            parsed.opts,
            out_load_s);
        if (!eng) {
            err = "Failed to load Qwen4 model from " + common.model_path;
            return nullptr;
        }
        return make_qwen4_backend(eng, true);
    }
};

} /* anonymous namespace */

std::unique_ptr<SparklesBackend> make_qwen4_backend(Qwen4Engine* eng, bool owns_engine) {
    if (!eng) return nullptr;
    return std::make_unique<Qwen4Backend>(eng, owns_engine);
}

std::unique_ptr<BackendFactory> make_qwen4_backend_factory() {
    return std::make_unique<Qwen4BackendFactory>();
}

} /* namespace sparkles */
