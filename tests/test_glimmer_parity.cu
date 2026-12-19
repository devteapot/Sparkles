/*
 * End-to-End SM121 CUDA Numerical Parity Test for Muse-Glimmer-1.5-30B (`--arch glimmer`).
 *
 * Verifies BOTH native BF16 (`<dir>/bf16_ckpt`) and ModelOpt NVFP4 (`<dir>/nvfp4_ckpt`):
 *   1. Exact per-position numerical parity on all `seq_len` prompt positions (including
 *      sliding-window wraparound `pos >= W`) vs CPU FP32 reference logits:
 *        - max_kl < 5e-4, mean_kl < 1e-4, top-1 agreement == 100%, max_abs_logit_diff < 0.08
 *   2. Chunked prefill (chunk=4, GEMV path) == single-shot prefill (chunk=16, cuBLAS path)
 *   3. Multi-step greedy decode (4 steps, crossing KV page boundary) == reference tokens 100%
 *   4. B=2 batched decode (heterogeneous prompt lengths) == independent B=1 decode bit-for-bit
 *   5. SWA snapshot save/restore (`glimmer_engine_save_snapshot` / `restore_snapshot` + paged KV
 *      copy & remap) matches un-restored continuation bit-for-bit
 *   6. Teacher-forced prompt logprobs (`glimmer_engine_prefill_chunk_logprobs`) vs reference FP32
 *
 * Usage:
 *   python3 tests/test_glimmer_reference.py --out-dir /tmp/glimmer_synth
 *   make build/test_glimmer_parity ENABLE_GLIMMER=1
 *   ./build/test_glimmer_parity /tmp/glimmer_synth
 */

#include "glimmer_config.h"
#include "glimmer_engine.h"
#include "glimmer_tokenizer.h"
#include "sparkles_json.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

namespace {

struct RefBundle {
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> prompt_top1;
    std::vector<int32_t> greedy_tokens; /* [first_tok_from_prefill, decode_0, ..., decode_3] */
    std::vector<float>   logits;        /* [seq_len * vocab_size] */
    uint32_t             vocab_size     = 0u;
    uint32_t             sliding_window = 0u;
};

struct ParityStats {
    double   mean_kl      = 0.0;
    double   max_kl       = 0.0;
    double   max_abs_diff = 0.0;
    uint32_t top1_matches = 0u;
    uint32_t num_rows     = 0u;
    bool     all_finite   = true;
};

bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::in | std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool parse_int_array(const sparkles::JsonValue* obj, const char* key, std::vector<int32_t>& out) {
    out.clear();
    if (!obj) return false;
    const sparkles::JsonValue* arr = obj->get(key);
    if (!arr || !arr->is_array()) return false;
    out.reserve(arr->arr.size());
    for (const auto& item : arr->arr) {
        int64_t iv = 0;
        if (!item.is_number() || !item.try_int64(iv)) return false;
        out.push_back(static_cast<int32_t>(iv));
    }
    return !out.empty();
}

bool load_ref_bundle(const std::string& dir, const std::string& prefix, RefBundle& out) {
    const std::string json_path = dir + "/" + prefix + "_ref_greedy.json";
    const std::string bin_path  = dir + "/" + prefix + "_ref_logits.bin";

    std::string raw_json;
    if (!read_text_file(json_path, raw_json)) {
        std::fprintf(stderr, "[ERROR] missing %s\n", json_path.c_str());
        return false;
    }
    sparkles::JsonValue root;
    std::string jerr;
    if (!sparkles::JsonParser::parse(raw_json, root, &jerr) || !root.is_object()) {
        std::fprintf(stderr, "[ERROR] invalid JSON in %s: %s\n", json_path.c_str(), jerr.c_str());
        return false;
    }

    int64_t vocab_i = 0;
    int64_t swa_i   = 0;
    const sparkles::JsonValue* vv = root.get("vocab_size");
    const sparkles::JsonValue* wv = root.get("sliding_window");
    if (!vv || !vv->try_int64(vocab_i) || vocab_i <= 0 ||
        !wv || !wv->try_int64(swa_i)   || swa_i   <= 0) {
        std::fprintf(stderr, "[ERROR] missing vocab_size/sliding_window in %s\n", json_path.c_str());
        return false;
    }
    out.vocab_size     = static_cast<uint32_t>(vocab_i);
    out.sliding_window = static_cast<uint32_t>(swa_i);

    if (!parse_int_array(&root, "prompt_ids", out.prompt_ids) ||
        !parse_int_array(&root, "prompt_top1", out.prompt_top1) ||
        !parse_int_array(&root, "greedy_tokens", out.greedy_tokens)) {
        std::fprintf(stderr, "[ERROR] missing token arrays in %s\n", json_path.c_str());
        return false;
    }

    const size_t expected_elems = out.prompt_ids.size() * static_cast<size_t>(out.vocab_size);
    out.logits.assign(expected_elems, 0.0f);
    std::ifstream bf(bin_path, std::ios::in | std::ios::binary);
    if (!bf) {
        std::fprintf(stderr, "[ERROR] missing %s\n", bin_path.c_str());
        return false;
    }
    bf.read(reinterpret_cast<char*>(out.logits.data()),
            static_cast<std::streamsize>(expected_elems * sizeof(float)));
    if (static_cast<size_t>(bf.gcount()) != expected_elems * sizeof(float)) {
        std::fprintf(stderr, "[ERROR] truncated %s\n", bin_path.c_str());
        return false;
    }
    return true;
}

double compute_row_kl_f64(const float* ref, const float* cand, uint32_t V) {
    double max_r = -std::numeric_limits<double>::infinity();
    double max_c = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < V; ++i) {
        const double vr = static_cast<double>(ref[i]);
        const double vc = static_cast<double>(cand[i]);
        if (vr > max_r) max_r = vr;
        if (vc > max_c) max_c = vc;
    }
    double sum_r = 0.0;
    double sum_c = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        sum_r += std::exp(static_cast<double>(ref[i])  - max_r);
        sum_c += std::exp(static_cast<double>(cand[i]) - max_c);
    }
    const double lse_r = max_r + std::log(sum_r);
    const double lse_c = max_c + std::log(sum_c);

    double kl = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        const double lpr = static_cast<double>(ref[i])  - lse_r;
        const double lpc = static_cast<double>(cand[i]) - lse_c;
        const double pr  = std::exp(lpr);
        kl += pr * (lpr - lpc);
    }
    return (kl < 0.0) ? 0.0 : kl;
}

double compute_row_target_logprob_f64(const float* row, uint32_t V, int32_t target) {
    double max_v = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < V; ++i) {
        const double v = static_cast<double>(row[i]);
        if (v > max_v) max_v = v;
    }
    double sum_e = 0.0;
    for (uint32_t i = 0u; i < V; ++i) {
        sum_e += std::exp(static_cast<double>(row[i]) - max_v);
    }
    return static_cast<double>(row[static_cast<uint32_t>(target)]) - (max_v + std::log(sum_e));
}

int32_t argmax_row(const float* row, uint32_t V) {
    float   best_v = -std::numeric_limits<float>::infinity();
    int32_t best_i = 0;
    for (uint32_t i = 0u; i < V; ++i) {
        if (row[i] > best_v) {
            best_v = row[i];
            best_i = static_cast<int32_t>(i);
        }
    }
    return best_i;
}

ParityStats compare_logits_matrix(const float* ref, const float* cand, uint32_t rows, uint32_t V) {
    ParityStats st{};
    st.num_rows = rows;
    double kl_sum = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* rr = ref  + static_cast<size_t>(r) * V;
        const float* cr = cand + static_cast<size_t>(r) * V;
        for (uint32_t i = 0u; i < V; ++i) {
            if (!std::isfinite(cr[i]) || !std::isfinite(rr[i])) {
                st.all_finite = false;
            }
            const double d = std::fabs(static_cast<double>(cr[i]) - static_cast<double>(rr[i]));
            if (d > st.max_abs_diff) st.max_abs_diff = d;
        }
        const double kl = compute_row_kl_f64(rr, cr, V);
        kl_sum += kl;
        if (kl > st.max_kl) st.max_kl = kl;
        if (argmax_row(rr, V) == argmax_row(cr, V)) {
            st.top1_matches += 1u;
        }
    }
    st.mean_kl = (rows > 0u) ? (kl_sum / static_cast<double>(rows)) : 0.0;
    return st;
}

int verify_variant(const std::string& base_dir,
                   const std::string& ckpt_subdir,
                   const std::string& ref_prefix,
                   GlimmerWeightFormat expected_fmt) {
    const std::string ckpt_dir = base_dir + "/" + ckpt_subdir;
    RefBundle ref{};
    CHECK(load_ref_bundle(base_dir, ref_prefix, ref), "failed loading CPU reference bundle");

    const uint32_t T = static_cast<uint32_t>(ref.prompt_ids.size());
    const uint32_t V = ref.vocab_size;
    CHECK(T > ref.sliding_window, "reference prompt length must exceed sliding_window to test wraparound");
    CHECK(ref.greedy_tokens.size() >= 5u, "expected prefill next token + at least 4 decode steps");

    GlimmerRuntimeOptions opts{};
    opts.max_batch      = 2u;
    opts.max_ctx        = 128u;
    opts.prefill_chunk  = 16u;
    opts.paged_kv       = true;
    opts.kv_pool_pages  = 32u;
    opts.use_cuda_graph = false;
    opts.use_lm_head_q2 = false; /* Full logits required for get_logits_fp32 bit-exact checks */

    double load_s = 0.0;
    GlimmerEngine* eng = glimmer_engine_create(ckpt_dir.c_str(), &opts, &load_s);
    CHECK(eng != nullptr, "glimmer_engine_create failed");

    struct EngineGuard {
        GlimmerEngine*        e = nullptr;
        GlimmerStateSnapshot* s = nullptr;
        ~EngineGuard() {
            if (s) glimmer_engine_free_snapshot(s);
            if (e) glimmer_engine_free(e);
        }
    } guard{eng, nullptr};

    const GlimmerModelConfig* cfg = glimmer_engine_config(eng);
    CHECK(cfg != nullptr, "glimmer_engine_config returned null");
    CHECK(cfg->vocab_size == V, "config vocab_size mismatch vs reference");
    CHECK(cfg->sliding_window == ref.sliding_window, "config sliding_window mismatch vs reference");
    CHECK(glimmer_engine_weight_format(eng) == expected_fmt, "unexpected detected weight format");

    /* ------------------------------------------------------------------------
     * 1. Exact per-position numerical parity across all T positions (incl. pos >= W)
     * ------------------------------------------------------------------------ */
    std::vector<uint32_t> eval_pos(T);
    for (uint32_t i = 0u; i < T; ++i) eval_pos[i] = i;
    std::vector<float> gpu_all_logits(static_cast<size_t>(T) * V, 0.0f);
    int32_t eval_next_tok = -1;
    CHECK(glimmer_engine_eval_logits(eng, ref.prompt_ids.data(), T,
                                     eval_pos.data(), T,
                                     gpu_all_logits.data(), &eval_next_tok, false),
          "glimmer_engine_eval_logits failed");

    const ParityStats ps = compare_logits_matrix(ref.logits.data(), gpu_all_logits.data(), T, V);
    std::printf("[%s] All-%u-pos parity (W=%u): max_kl=%.3e mean_kl=%.3e max_abs=%.5f top1=%u/%u\n",
                ref_prefix.c_str(), T, ref.sliding_window,
                ps.max_kl, ps.mean_kl, ps.max_abs_diff, ps.top1_matches, ps.num_rows);
    CHECK(ps.all_finite, "non-finite GPU logits detected");
    CHECK(ps.max_kl < 5.0e-4, "max_kl >= 5e-4 vs CPU FP32 reference");
    CHECK(ps.mean_kl < 1.0e-4, "mean_kl >= 1e-4 vs CPU FP32 reference");
    CHECK(ps.top1_matches == T, "top-1 agreement < 100% across prompt positions");
    CHECK(ps.max_abs_diff < 0.08, "max_abs_logit_diff >= 0.08 vs CPU FP32 reference");
    CHECK(eval_next_tok == ref.greedy_tokens[0], "eval_logits next token mismatch vs reference");

    /* ------------------------------------------------------------------------
     * 2. Chunked prefill (chunk=4) == Single-shot prefill (chunk=16)
     * ------------------------------------------------------------------------ */
    GlimmerSamplingParams greedy{};
    greedy.temperature = 0.0f;
    greedy.top_p       = 1.0f;
    greedy.top_k       = 0u;
    greedy.min_p       = 0.0f;

    glimmer_engine_reset_session(eng, 0u);
    int32_t tok_single = -1;
    CHECK(glimmer_engine_prefill_chunk(eng, 0u, ref.prompt_ids.data(), T, true, &greedy, &tok_single),
          "single-shot prefill (chunk=16) failed");
    std::vector<float> single_logits(V, 0.0f);
    CHECK(glimmer_engine_get_logits_fp32(eng, 0u, single_logits.data()), "get_logits_fp32 single failed");
    CHECK(tok_single == ref.greedy_tokens[0], "single-shot prefill next token mismatch");

    glimmer_engine_reset_session(eng, 0u);
    int32_t tok_chunk = -1;
    const uint32_t chunk_sz = 4u;
    for (uint32_t off = 0u; off < T; off += chunk_sz) {
        const uint32_t cur_c = std::min(chunk_sz, T - off);
        const bool is_last   = (off + cur_c == T);
        CHECK(glimmer_engine_prefill_chunk(eng, 0u, ref.prompt_ids.data() + off, cur_c,
                                           is_last, &greedy, is_last ? &tok_chunk : nullptr),
              "chunked prefill (chunk=4) failed");
    }
    CHECK(glimmer_engine_session_pos(eng, 0u) == T, "chunked prefill final session_pos mismatch");
    std::vector<float> chunk_logits(V, 0.0f);
    CHECK(glimmer_engine_get_logits_fp32(eng, 0u, chunk_logits.data()), "get_logits_fp32 chunk failed");

    const ParityStats cs = compare_logits_matrix(single_logits.data(), chunk_logits.data(), 1u, V);
    std::printf("[%s] Chunked (4) vs Single-shot (16): tok=%d/%d kl=%.3e max_abs=%.5f\n",
                ref_prefix.c_str(), tok_chunk, tok_single, cs.max_kl, cs.max_abs_diff);
    CHECK(tok_chunk == tok_single, "chunked prefill (4) argmax != single-shot prefill (16)");
    CHECK(cs.max_kl < 1.0e-4, "chunked vs single-shot prefill KL >= 1e-4");
    CHECK(cs.max_abs_diff < 0.04, "chunked vs single-shot prefill max_abs >= 0.04");

    /* ------------------------------------------------------------------------
     * 3. Multi-step greedy decode (4 steps) matches reference tokens 100%
     * ------------------------------------------------------------------------ */
    const uint32_t decode_steps = 4u;
    const uint32_t slot0 = 0u;
    const uint32_t slot1 = 1u;
    std::vector<int32_t> gpu_decode_seq(decode_steps, -1);
    {
        int32_t cur_tok = tok_chunk;
        for (uint32_t step = 0u; step < decode_steps; ++step) {
            int32_t out_tok = -1;
            CHECK(glimmer_engine_decode_slots(eng, 1u, &slot0, &cur_tok, &greedy, &out_tok),
                  "greedy decode step failed");
            gpu_decode_seq[step] = out_tok;
            CHECK(out_tok == ref.greedy_tokens[1u + step], "greedy decode token mismatch vs CPU FP32 reference");
            cur_tok = out_tok;
        }
        CHECK(glimmer_engine_session_pos(eng, 0u) == T + decode_steps, "post-decode session_pos mismatch");
    }
    std::printf("[%s] 4-step greedy decode 100%% exact match: [%d, %d, %d, %d]\n",
                ref_prefix.c_str(),
                gpu_decode_seq[0], gpu_decode_seq[1], gpu_decode_seq[2], gpu_decode_seq[3]);

    /* ------------------------------------------------------------------------
     * 4. B=2 batched decode matches independent B=1 decode bit-for-bit
     * ------------------------------------------------------------------------ */
    std::vector<int32_t> prompt_b(ref.prompt_ids.rbegin(), ref.prompt_ids.rbegin() + 12);
    std::vector<int32_t> b1_seq_a(decode_steps, -1), b1_seq_b(decode_steps, -1);
    std::vector<float>   b1_log_a(V, 0.0f), b1_log_b(V, 0.0f);
    int32_t tok_a0 = -1, tok_b0 = -1;

    /* 4a. Independent B=1 on slot 0 (prompt A, len 14) */
    glimmer_engine_reset_session(eng, slot0);
    CHECK(glimmer_engine_prefill_chunk(eng, slot0, ref.prompt_ids.data(), T, true, &greedy, &tok_a0),
          "B=1 slot0 prefill failed");
    {
        int32_t cur = tok_a0;
        for (uint32_t step = 0u; step < decode_steps; ++step) {
            CHECK(glimmer_engine_decode_slots(eng, 1u, &slot0, &cur, &greedy, &b1_seq_a[step]),
                  "B=1 slot0 decode failed");
            cur = b1_seq_a[step];
        }
        CHECK(glimmer_engine_get_logits_fp32(eng, slot0, b1_log_a.data()), "B=1 slot0 logits failed");
    }

    /* 4b. Independent B=1 on slot 1 (prompt B, len 12 != 14) */
    glimmer_engine_reset_session(eng, slot1);
    CHECK(glimmer_engine_prefill_chunk(eng, slot1, prompt_b.data(),
                                       static_cast<uint32_t>(prompt_b.size()), true, &greedy, &tok_b0),
          "B=1 slot1 prefill failed");
    {
        int32_t cur = tok_b0;
        for (uint32_t step = 0u; step < decode_steps; ++step) {
            CHECK(glimmer_engine_decode_slots(eng, 1u, &slot1, &cur, &greedy, &b1_seq_b[step]),
                  "B=1 slot1 decode failed");
            cur = b1_seq_b[step];
        }
        CHECK(glimmer_engine_get_logits_fp32(eng, slot1, b1_log_b.data()), "B=1 slot1 logits failed");
    }

    /* 4c. Batched B=2 on slots {0, 1} simultaneously */
    glimmer_engine_reset_session(eng, slot0);
    glimmer_engine_reset_session(eng, slot1);
    int32_t b2_a0 = -1, b2_b0 = -1;
    CHECK(glimmer_engine_prefill_chunk(eng, slot0, ref.prompt_ids.data(), T, true, &greedy, &b2_a0),
          "B=2 slot0 prefill failed");
    CHECK(glimmer_engine_prefill_chunk(eng, slot1, prompt_b.data(),
                                       static_cast<uint32_t>(prompt_b.size()), true, &greedy, &b2_b0),
          "B=2 slot1 prefill failed");
    CHECK(b2_a0 == tok_a0 && b2_b0 == tok_b0, "B=2 prefill token mismatch vs B=1");

    const uint32_t both_slots[2] = {slot0, slot1};
    const GlimmerSamplingParams both_sp[2] = {greedy, greedy};
    int32_t cur_pair[2] = {b2_a0, b2_b0};
    for (uint32_t step = 0u; step < decode_steps; ++step) {
        int32_t out_pair[2] = {-1, -1};
        CHECK(glimmer_engine_decode_slots(eng, 2u, both_slots, cur_pair, both_sp, out_pair),
              "B=2 batched decode failed");
        CHECK(out_pair[0] == b1_seq_a[step], "B=2 slot0 token diverged from B=1!");
        CHECK(out_pair[1] == b1_seq_b[step], "B=2 slot1 token diverged from B=1!");
        cur_pair[0] = out_pair[0];
        cur_pair[1] = out_pair[1];
    }
    std::vector<float> b2_log_a(V, 0.0f), b2_log_b(V, 0.0f);
    CHECK(glimmer_engine_get_logits_fp32(eng, slot0, b2_log_a.data()), "B=2 slot0 logits failed");
    CHECK(glimmer_engine_get_logits_fp32(eng, slot1, b2_log_b.data()), "B=2 slot1 logits failed");
    CHECK(std::memcmp(b1_log_a.data(), b2_log_a.data(), V * sizeof(float)) == 0,
          "B=2 slot0 final logits not bit-for-bit equal to B=1!");
    CHECK(std::memcmp(b1_log_b.data(), b2_log_b.data(), V * sizeof(float)) == 0,
          "B=2 slot1 final logits not bit-for-bit equal to B=1!");
    std::printf("[%s] B=2 batched decode == B=1 decode bit-for-bit (tokens + FP32 logits)\n",
                ref_prefix.c_str());

    /* ------------------------------------------------------------------------
     * 5. SWA snapshot save/restore + paged KV copy/remap == un-restored continuation
     * ------------------------------------------------------------------------ */
    guard.s = glimmer_engine_alloc_snapshot(eng);
    CHECK(guard.s != nullptr, "glimmer_engine_alloc_snapshot failed");
    CHECK(glimmer_engine_snapshot_bytes(eng) > 0u, "glimmer_engine_snapshot_bytes must be > 0");

    glimmer_engine_reset_session(eng, slot0);
    const int32_t slot0_pages[2] = {0, 1};
    CHECK(glimmer_engine_set_session_pages(eng, slot0, slot0_pages, 2u),
          "set_session_pages(slot0) failed");
    int32_t snap_tok0 = -1;
    CHECK(glimmer_engine_prefill_chunk(eng, slot0, ref.prompt_ids.data(), T, true, &greedy, &snap_tok0),
          "snapshot baseline prefill failed");
    CHECK(glimmer_engine_save_snapshot(eng, slot0, guard.s), "glimmer_engine_save_snapshot failed");

    /* Copy Full-KV physical page 0 -> page 10 BEFORE advancing slot 0 past page 0 (pos=14 -> 18) */
    CHECK(glimmer_engine_copy_kv_page(eng, 10, 0), "glimmer_engine_copy_kv_page(10, 0) failed");

    /* Un-restored baseline continuation (4 steps on slot 0, mutating SWA ring + writing page 1) */
    std::vector<int32_t> base_cont(decode_steps, -1);
    {
        int32_t cur = snap_tok0;
        for (uint32_t step = 0u; step < decode_steps; ++step) {
            CHECK(glimmer_engine_decode_slots(eng, 1u, &slot0, &cur, &greedy, &base_cont[step]),
                  "snapshot baseline continuation failed");
            cur = base_cont[step];
        }
    }
    std::vector<float> base_cont_logits(V, 0.0f);
    CHECK(glimmer_engine_get_logits_fp32(eng, slot0, base_cont_logits.data()),
          "snapshot baseline continuation logits failed");

    /* 5a. Same-slot SWA snapshot restore after ring overwrite */
    CHECK(glimmer_engine_restore_snapshot(eng, slot0, guard.s, T),
          "same-slot restore_snapshot failed");
    CHECK(glimmer_engine_session_pos(eng, slot0) == T, "restored slot0 session_pos mismatch");
    {
        int32_t cur = snap_tok0;
        for (uint32_t step = 0u; step < decode_steps; ++step) {
            int32_t out_tok = -1;
            CHECK(glimmer_engine_decode_slots(eng, 1u, &slot0, &cur, &greedy, &out_tok),
                  "post-restore slot0 decode failed");
            CHECK(out_tok == base_cont[step], "same-slot restored decode diverged from un-restored!");
            cur = out_tok;
        }
    }
    std::vector<float> same_restored_logits(V, 0.0f);
    CHECK(glimmer_engine_get_logits_fp32(eng, slot0, same_restored_logits.data()),
          "same-slot restored logits failed");
    CHECK(std::memcmp(base_cont_logits.data(), same_restored_logits.data(), V * sizeof(float)) == 0,
          "same-slot restored final logits not bit-for-bit equal to un-restored!");

    /* 5b. Cross-slot paged KV remap + SWA snapshot restore onto slot 1 (prefix-cache restore path) */
    glimmer_engine_reset_session(eng, slot1);
    const int32_t slot1_pages[2] = {10, 11};
    CHECK(glimmer_engine_set_session_pages(eng, slot1, slot1_pages, 2u),
          "set_session_pages(slot1) failed");
    CHECK(glimmer_engine_restore_snapshot(eng, slot1, guard.s, T),
          "cross-slot restore_snapshot(slot1) failed");
    CHECK(glimmer_engine_session_pos(eng, slot1) == T, "restored slot1 session_pos mismatch");
    {
        int32_t cur = snap_tok0;
        for (uint32_t step = 0u; step < decode_steps; ++step) {
            int32_t out_tok = -1;
            CHECK(glimmer_engine_decode_slots(eng, 1u, &slot1, &cur, &greedy, &out_tok),
                  "cross-slot restored decode failed");
            CHECK(out_tok == base_cont[step], "cross-slot restored decode diverged from un-restored!");
            cur = out_tok;
        }
    }
    std::vector<float> cross_restored_logits(V, 0.0f);
    CHECK(glimmer_engine_get_logits_fp32(eng, slot1, cross_restored_logits.data()),
          "cross-slot restored logits failed");
    CHECK(std::memcmp(base_cont_logits.data(), cross_restored_logits.data(), V * sizeof(float)) == 0,
          "cross-slot restored final logits not bit-for-bit equal to un-restored!");
    std::printf("[%s] SWA snapshot + paged KV save/restore bit-exact (same-slot & cross-slot)\n",
                ref_prefix.c_str());

    /* ------------------------------------------------------------------------
     * 6. Teacher-forced prompt logprobs (`glimmer_engine_prefill_chunk_logprobs`)
     * ------------------------------------------------------------------------ */
    glimmer_engine_reset_session(eng, slot0);
    std::vector<int32_t> targets(T, -1);
    for (uint32_t i = 0u; i + 1u < T; ++i) {
        targets[i] = ref.prompt_ids[i + 1u];
    }
    std::vector<float> gpu_lps(T, 0.0f);
    int32_t lp_next_tok = -1;
    float   lp_next_val = 0.0f;
    CHECK(glimmer_engine_prefill_chunk_logprobs(eng, slot0, ref.prompt_ids.data(), T,
                                                targets.data(), gpu_lps.data(),
                                                true, &greedy, &lp_next_tok, &lp_next_val),
          "glimmer_engine_prefill_chunk_logprobs failed");
    CHECK(lp_next_tok == ref.greedy_tokens[0], "prefill_chunk_logprobs next token mismatch");
    double max_lp_err = 0.0;
    for (uint32_t i = 0u; i + 1u < T; ++i) {
        const double ref_lp = compute_row_target_logprob_f64(
            ref.logits.data() + static_cast<size_t>(i) * V, V, targets[i]);
        const double err = std::fabs(static_cast<double>(gpu_lps[i]) - ref_lp);
        if (err > max_lp_err) max_lp_err = err;
    }
    const double ref_next_lp = compute_row_target_logprob_f64(
        ref.logits.data() + static_cast<size_t>(T - 1u) * V, V, lp_next_tok);
    max_lp_err = std::max(max_lp_err, std::fabs(static_cast<double>(lp_next_val) - ref_next_lp));
    std::printf("[%s] Teacher-forced prompt logprobs max_abs_err=%.5f\n", ref_prefix.c_str(), max_lp_err);
    CHECK(max_lp_err < 0.05, "prompt logprob max_abs_err >= 0.05 vs reference");

    /* ------------------------------------------------------------------------
     * 7. Exact Q2 greedy lm_head + full-step CUDA Graph + Hybrid NVFP4 KV check
     * ------------------------------------------------------------------------ */
    {
        GlimmerRuntimeOptions q2_opts = opts;
        q2_opts.use_lm_head_q2 = true;
        q2_opts.use_cuda_graph = true;
        q2_opts.kv_nvfp4       = (expected_fmt == GLIMMER_WEIGHT_NVFP4);
        double q2_load_s = 0.0;
        GlimmerEngine* eng_q2 = glimmer_engine_create(ckpt_dir.c_str(), &q2_opts, &q2_load_s);
        CHECK(eng_q2 != nullptr, "Q2+Graph engine create failed");
        struct Q2Guard { GlimmerEngine* e; ~Q2Guard() { if (e) glimmer_engine_free(e); } } q2g{eng_q2};
        double warmup_ms = 0.0;
        CHECK(glimmer_engine_warmup_serving_graphs(eng_q2, &warmup_ms), "Q2+Graph warmup failed");
        int32_t cur = -1;
        CHECK(glimmer_engine_prefill_chunk(eng_q2, 0u, ref.prompt_ids.data(), T, true, &greedy, &cur),
              "Q2+Graph prefill failed");
        CHECK(cur == ref.greedy_tokens[0], "Q2+Graph prefill next token mismatch");
        for (uint32_t step = 0u; step < decode_steps; ++step) {
            int32_t nxt = -1;
            const uint32_t s0 = 0u;
            CHECK(glimmer_engine_decode_slots(eng_q2, 1u, &s0, &cur, &greedy, &nxt),
                  "Q2+Graph decode step failed");
            CHECK(nxt == ref.greedy_tokens[1u + step], "Q2+Graph greedy decode token mismatch");
            cur = nxt;
        }
        CHECK(glimmer_engine_lazy_graph_captures(eng_q2) == 0ull, "unexpected lazy graph capture after warmup");
        std::printf("[%s] Q2 greedy lm_head + CUDA Graph%s 4-step match PASS (lazy_captures=0)\n",
                    ref_prefix.c_str(), q2_opts.kv_nvfp4 ? " + Hybrid NVFP4 KV" : "");
    }

    return 0;
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <synthetic_glimmer_dir>\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];

    if (verify_variant(dir, "bf16_ckpt", "bf16", GLIMMER_WEIGHT_BF16) != 0) {
        return 1;
    }
    if (verify_variant(dir, "nvfp4_ckpt", "nvfp4", GLIMMER_WEIGHT_NVFP4) != 0) {
        return 1;
    }

    std::printf("ALL GLIMMER SM121 CUDA PARITY TESTS PASSED (BF16 + MODELOPT NVFP4).\n");
    return 0;
}
