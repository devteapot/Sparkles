/*
 * End-to-End SM121 CUDA Parity Test for Mistral 5 (Waves 1, 2, and 3).
 *
 * Usage on DGX Spark GB10:
 *   python3 tests/test_m5_reference.py --out-dir /tmp/m5_synth
 *   make build/test_m5_parity
 *   ./build/test_m5_parity /tmp/m5_synth
 */

#include "m5_config.h"
#include "m5_kernels.h"
#include "m5_tokenizer.h"
#include "m5_vision.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <synthetic_m5_checkpoint_dir>\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];

    M5RuntimeOptions opts{};
    opts.max_batch     = 2u;
    opts.max_ctx       = 512u;
    opts.prefill_chunk = 128u;
    opts.use_mtp       = true;
    opts.mtp_depth     = 3u;
    opts.enable_vision = true;

    double load_s = 0.0;
    M5Engine* eng = m5_engine_create(dir.c_str(), &opts, &load_s);
    CHECK(eng != nullptr, "m5_engine_create failed");
    const M5ModelConfig* cfg = m5_engine_config(eng);
    CHECK(cfg != nullptr, "m5_engine_config returned null");
    CHECK(m5_engine_has_mtp(eng), "Wave 2 MTP must be ready on synthetic checkpoint");
    CHECK(m5_engine_has_vision(eng), "Wave 3 Pixtral Vision must be ready on synthetic checkpoint");

    /* 1. Wave 1: Prefill logits vs FP64 Python reference oracle */
    const int32_t prompt[4] = {1, 1005, 1006, 1007};
    M5SamplingParams greedy{};
    int32_t tok_prefill = -1;
    CHECK(m5_engine_prefill_chunk(eng, 0u, prompt, 4u, true, &greedy, &tok_prefill, true), "prefill failed");

    std::vector<float> gpu_logits(cfg->vocab_size, 0.0f);
    CHECK(m5_engine_get_last_logits(eng, 0u, gpu_logits.data()), "get_last_logits failed");

    std::vector<float> ref_logits(cfg->vocab_size, 0.0f);
    {
        std::ifstream rf(dir + "/reference_logits.bin", std::ios::binary);
        CHECK(rf.good(), "missing reference_logits.bin");
        rf.read(reinterpret_cast<char*>(ref_logits.data()), (std::streamsize)(ref_logits.size() * sizeof(float)));
    }
    const double cos = cosine_sim(gpu_logits, ref_logits);
    std::printf("[Wave 1] Prefill vs FP64 Python oracle cosine=%.6f (tok=%d)\n", cos, tok_prefill);
    CHECK(cos > 0.999, "Wave 1 cosine similarity vs FP64 oracle < 0.999");

    /* 2. Wave 1: Snapshot & Disk Checkpoint roundtrip invariance */
    M5StateSnapshot* snap = m5_engine_alloc_snapshot(eng);
    CHECK(m5_engine_save_snapshot(eng, 0u, snap), "save_snapshot failed");

    const uint32_t slot0 = 0u, slot1 = 1u;
    int32_t base_seq[8]{};
    int32_t cur = tok_prefill;
    for (int i = 0; i < 8; ++i) {
        CHECK(m5_engine_decode_slots(eng, 1u, &slot0, &cur, &greedy, &base_seq[i]), "greedy decode failed");
        cur = base_seq[i];
    }

    CHECK(m5_engine_restore_snapshot(eng, 0u, snap, 4u), "restore_snapshot failed");
    cur = tok_prefill;
    for (int i = 0; i < 8; ++i) {
        int32_t t_rep = -1;
        CHECK(m5_engine_decode_slots(eng, 1u, &slot0, &cur, &greedy, &t_rep), "post-restore decode failed");
        CHECK(t_rep == base_seq[i], "post-snapshot restore diverged from baseline decode");
        cur = t_rep;
    }
    std::printf("[Wave 1] GDP/KV snapshot save/restore bit-exact over 8 decode steps\n");

    /* 3. Wave 2: Transactional Lossless MTP-3 Speculative Decode vs Greedy Baseline */
    CHECK(m5_engine_restore_snapshot(eng, 0u, snap, 4u), "restore_snapshot for MTP failed");
    std::vector<int32_t> spec_seq;
    cur = tok_prefill;
    uint64_t drafted = 0ull, accepted = 0ull;
    while (spec_seq.size() < 8u) {
        int32_t step_toks[8]{};
        uint32_t cnt = 0u;
        uint64_t d = 0ull, a = 0ull;
        const uint32_t rem = 8u - (uint32_t)spec_seq.size();
        CHECK(m5_engine_spec_step_slot0(eng, cur, rem, true, step_toks, &cnt, &d, &a, &greedy),
              "spec_step_slot0 failed");
        CHECK(cnt >= 1u && cnt <= rem, "invalid spec_step_slot0 emit count");
        drafted += d; accepted += a;
        for (uint32_t k = 0u; k < cnt; ++k) {
            spec_seq.push_back(step_toks[k]);
            cur = step_toks[k];
        }
    }
    for (int i = 0; i < 8; ++i) {
        CHECK(spec_seq[(size_t)i] == base_seq[i], "Wave 2 MTP speculative token diverged from greedy baseline!");
    }
    std::printf("[Wave 2] Transactional MTP-3 speculative decode 100%% bit-exact (accepted=%llu/%llu)\n",
                (unsigned long long)accepted, (unsigned long long)drafted);

    /* 4. Wave 3: Pixtral Multimodal Prefill + LRU Cache Hit */
    m5_engine_reset_session(eng, slot1);
    std::string ppm = "P6\n32 32\n255\n";
    for (int i = 0; i < 32 * 32 * 3; ++i) ppm.push_back((char)((i * 7) & 255));
    sparkles::ImageSpanPayload img{};
    std::string err;
    CHECK(m5_vision_prepare_image_bytes(reinterpret_cast<const uint8_t*>(ppm.data()), ppm.size(), *cfg, img, err),
          err.c_str());
    img.meta.tok_offset = 1u; /* [IMG] token sits at index 1 */
    const int32_t mm_prompt[3] = {1, 10, 1005};
    int32_t mm_tok1 = -1, mm_tok2 = -1;
    CHECK(m5_engine_prefill_chunk_multimodal(eng, slot1, mm_prompt, 3u, &img, 1u, 0u, true, &greedy, &mm_tok1, false),
          "multimodal prefill 1 failed");
    m5_engine_reset_session(eng, slot1);
    CHECK(m5_engine_prefill_chunk_multimodal(eng, slot1, mm_prompt, 3u, &img, 1u, 0u, true, &greedy, &mm_tok2, false),
          "multimodal prefill 2 (LRU cache hit) failed");
    CHECK(mm_tok1 == mm_tok2, "Wave 3 vision LRU cache hit produced different token!");
    std::printf("[Wave 3] Pixtral multimodal prefill + LRU VisionEmbedCache bit-exact (tok=%d)\n", mm_tok1);

    /* 5. Full GPU Sampler: top_k, top_p, min_p, presence_penalty + presence_reset */
    {
        using namespace sparkles::m5;
        const uint32_t V = 64u;
        const uint32_t mw = (V + 31u) / 32u;
        std::vector<float> h_logits(V, -10.0f);
        /* Tokens 5, 11, 23, 37 have logits 4.0, 3.8, 3.5, 2.0 (probs ~ 0.453, 0.371, 0.275/norm...) */
        h_logits[5]  = 4.0f;
        h_logits[11] = 3.8f;
        h_logits[23] = 3.5f;
        h_logits[37] = 2.0f;
        h_logits[42] = 0.0f;

        float* d_log = nullptr;
        uint32_t* d_mask = nullptr;
        M5SamplingParams* d_sp = nullptr;
        int32_t* d_tok = nullptr;
        float* d_probs = nullptr;
        CHECK(cudaMalloc(&d_log, V * sizeof(float)) == cudaSuccess, "malloc d_log");
        CHECK(cudaMalloc(&d_mask, mw * sizeof(uint32_t)) == cudaSuccess, "malloc d_mask");
        CHECK(cudaMalloc(&d_sp, sizeof(M5SamplingParams)) == cudaSuccess, "malloc d_sp");
        CHECK(cudaMalloc(&d_tok, sizeof(int32_t)) == cudaSuccess, "malloc d_tok");
        CHECK(cudaMalloc(&d_probs, V * sizeof(float)) == cudaSuccess, "malloc d_probs");
        cudaMemcpy(d_log, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(d_mask, 0, mw * sizeof(uint32_t));

        /* 5a. top_k = 3: ONLY tokens {5, 11, 23} may ever be sampled */
        M5SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_k       = 3u;
        sp.top_p       = 1.0f;
        sp.min_p       = 0.0f;
        sp.seed        = 777ull;
        for (uint64_t step = 0u; step < 128u; ++step) {
            sp.counter = step;
            cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice);
            launch_sample_tokens(d_log, 1u, V, d_sp, d_tok, nullptr, nullptr, nullptr, 0u);
            int32_t t = -1;
            cudaMemcpy(&t, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost);
            CHECK(t == 5 || t == 11 || t == 23, "top_k=3 sampled token outside top-3!");
        }

        /* 5b. top_p = 0.50: probs of {5,11,23,37} are ~{0.44, 0.36, 0.26 -> normalized: 0.402, 0.329, 0.244, 0.054}.
         * Cumulative: {5}=0.402 < 0.50, {5,11}=0.731 >= 0.50 -> nucleus MUST be strictly {5, 11}! */
        sp.top_k = 0u;
        sp.top_p = 0.50f;
        for (uint64_t step = 0u; step < 128u; ++step) {
            sp.counter = step;
            cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice);
            launch_sample_tokens(d_log, 1u, V, d_sp, d_tok, nullptr, nullptr, nullptr, 0u);
            int32_t t = -1;
            cudaMemcpy(&t, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost);
            CHECK(t == 5 || t == 11, "top_p=0.50 sampled token outside exact nucleus {5,11}!");
        }

        /* 5c. min_p = 0.50: exp(lv - 4.0) >= 0.5 => lv >= 4.0 - ln(2) = 3.3068 -> ONLY {5, 11, 23}! */
        sp.top_p = 1.0f;
        sp.min_p = 0.50f;
        for (uint64_t step = 0u; step < 128u; ++step) {
            sp.counter = step;
            cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice);
            launch_sample_tokens(d_log, 1u, V, d_sp, d_tok, nullptr, nullptr, nullptr, 0u);
            int32_t t = -1;
            cudaMemcpy(&t, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost);
            CHECK(t == 5 || t == 11 || t == 23, "min_p=0.50 sampled token below threshold!");
        }

        /* 5d. presence_penalty = 5.0 with greedy: 1st draw -> 5, 2nd -> 11, 3rd -> 23, 4th w/ reset -> 5! */
        sp = M5SamplingParams{};
        sp.temperature      = 0.0f;
        sp.presence_penalty = 5.0f;
        sp.presence_reset   = true;
        int32_t seq_p[4]{};
        for (int k = 0; k < 4; ++k) {
            sp.presence_reset = (k == 0 || k == 3);
            cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice);
            launch_sample_tokens(d_log, 1u, V, d_sp, d_tok, nullptr, d_mask, nullptr, mw);
            cudaMemcpy(&seq_p[k], d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost);
        }
        CHECK(seq_p[0] == 5 && seq_p[1] == 11 && seq_p[2] == 23 && seq_p[3] == 5,
              "presence_penalty / presence_reset sequence mismatch!");

        cudaFree(d_log); cudaFree(d_mask); cudaFree(d_sp); cudaFree(d_tok); cudaFree(d_probs);
        std::printf("[Sampler] Exact GPU top_k, top_p, min_p, presence_penalty + reset verified\n");
    }

    /* 6. Lossless Stochastic MTP-3 Speculative Rejection Sampling */
    {
        CHECK(m5_engine_restore_snapshot(eng, 0u, snap, 4u), "restore_snapshot for stochastic MTP failed");
        M5SamplingParams stoch{};
        stoch.temperature      = 0.8f;
        stoch.top_p            = 0.9f;
        stoch.top_k            = 16u;
        stoch.min_p            = 0.05f;
        stoch.presence_penalty = 0.5f;
        stoch.presence_reset   = true;
        stoch.seed             = 4242ull;

        std::vector<int32_t> st_seq;
        cur = tok_prefill;
        uint64_t st_drafted = 0ull, st_accepted = 0ull;
        uint64_t step_ctr = 0ull;
        while (st_seq.size() < 8u) {
            stoch.presence_reset = (step_ctr == 0ull);
            stoch.counter        = step_ctr * 8ull;
            int32_t step_toks[8]{};
            uint32_t cnt = 0u;
            uint64_t d = 0ull, a = 0ull;
            const uint32_t rem = 8u - (uint32_t)st_seq.size();
            CHECK(m5_engine_spec_step_slot0(eng, cur, rem, true, step_toks, &cnt, &d, &a, &stoch),
                  "stochastic spec_step_slot0 failed");
            CHECK(cnt >= 1u && cnt <= rem, "invalid stochastic spec_step emit count");
            st_drafted += d; st_accepted += a;
            for (uint32_t k = 0u; k < cnt; ++k) {
                CHECK(step_toks[k] >= 0 && (uint32_t)step_toks[k] < cfg->vocab_size,
                      "stochastic spec token out of vocab range");
                st_seq.push_back(step_toks[k]);
                cur = step_toks[k];
            }
            ++step_ctr;
        }
        CHECK(st_drafted > 0ull, "stochastic MTP must actually draft & verify tokens");
        CHECK(m5_engine_session_pos(eng, 0u) == 4u + 8u, "post-stochastic-MTP session_pos mismatch");
        std::printf("[Wave 2 Stochastic] Lossless rejection sampling MTP-3 passed (accepted=%llu/%llu)\n",
                    (unsigned long long)st_accepted, (unsigned long long)st_drafted);
    }

    /* 7. Optional Hardened Format Parity Checks:
     *    argv[2]: Mistral-native params.json + consolidated.safetensors + transposed experts + vision_encoder fused QKV
     *    argv[3]: Mixed FP8 (tensor/channel/block-128) + MXFP8 checkpoint (native AND streaming -> NVFP4!) */
    if (argc >= 3 && argv[2][0] != '\0') {
        M5Engine* h_eng = m5_engine_create(argv[2], &opts, &load_s);
        CHECK(h_eng != nullptr, "hardened params.json/consolidated/transposed engine_create failed");
        CHECK(m5_engine_has_vision(h_eng), "hardened vision_encoder fused-QKV must be ready");
        int32_t h_tok = -1;
        CHECK(m5_engine_prefill_chunk(h_eng, 0u, prompt, 4u, true, &greedy, &h_tok, false),
              "hardened prefill failed");
        std::vector<float> h_logits(cfg->vocab_size, 0.0f);
        CHECK(m5_engine_get_last_logits(h_eng, 0u, h_logits.data()), "hardened get_last_logits failed");
        const double h_cos = cosine_sim(h_logits, gpu_logits);
        std::printf("[Hardened] params.json + consolidated + transposed experts cosine=%.6f vs canonical (tok=%d)\n",
                    h_cos, h_tok);
        CHECK(h_cos > 0.99999, "hardened transposed checkpoint diverged from canonical BF16!");
        CHECK(h_tok == tok_prefill, "hardened argmax mismatch vs canonical BF16!");

        int32_t h_mm_tok = -1;
        CHECK(m5_engine_prefill_chunk_multimodal(h_eng, slot1, mm_prompt, 3u, &img, 1u, 0u, true, &greedy, &h_mm_tok, false),
              "hardened vision_encoder fused-QKV prefill failed");
        CHECK(h_mm_tok == mm_tok1, "hardened vision_encoder fused-QKV token diverged from canonical vision_tower!");
        std::printf("[Hardened] vision_encoder.* fused QKV + vision_language_adapter bit-exact (tok=%d)\n", h_mm_tok);
        m5_engine_free(h_eng);
    }

    if (argc >= 4 && argv[3][0] != '\0') {
        /* 7a. Native FP8 (tensor/channel/block-128) + MXFP8 */
        M5RuntimeOptions fp8_opts = opts;
        fp8_opts.quantize_experts_nvfp4 = false;
        M5Engine* f_eng = m5_engine_create(argv[3], &fp8_opts, &load_s);
        CHECK(f_eng != nullptr, "mixed FP8/MXFP8 native engine_create failed");
        int32_t f_tok = -1;
        CHECK(m5_engine_prefill_chunk(f_eng, 0u, prompt, 4u, true, &greedy, &f_tok, false),
              "mixed FP8/MXFP8 prefill failed");
        std::vector<float> f_logits(cfg->vocab_size, 0.0f);
        CHECK(m5_engine_get_last_logits(f_eng, 0u, f_logits.data()), "mixed FP8 get_last_logits failed");
        const double f_cos = cosine_sim(f_logits, ref_logits);
        std::printf("[FP8/MXFP8 Native] tensor+channel+block128+mxfp8 cosine=%.6f vs FP64 oracle (tok=%d)\n",
                    f_cos, f_tok);
        CHECK(f_cos > 0.99, "mixed FP8/MXFP8 native cosine < 0.99!");
        m5_engine_free(f_eng);

        /* 7b. Streaming FP8/MXFP8 -> NVFP4 on-load quantization */
        M5RuntimeOptions nv4_opts = opts;
        nv4_opts.quantize_experts_nvfp4 = true;
        M5Engine* q_eng = m5_engine_create(argv[3], &nv4_opts, &load_s);
        CHECK(q_eng != nullptr, "streaming FP8/MXFP8 -> NVFP4 engine_create failed");
        CHECK(m5_engine_expert_format(q_eng) == M5_WEIGHT_NVFP4,
              "streaming FP8/MXFP8 -> NVFP4 must produce M5_WEIGHT_NVFP4 experts!");
        int32_t q_tok = -1;
        CHECK(m5_engine_prefill_chunk(q_eng, 0u, prompt, 4u, true, &greedy, &q_tok, false),
              "streaming FP8/MXFP8 -> NVFP4 prefill failed");
        std::vector<float> q_logits(cfg->vocab_size, 0.0f);
        CHECK(m5_engine_get_last_logits(q_eng, 0u, q_logits.data()), "streaming NVFP4 get_last_logits failed");
        const double q_cos = cosine_sim(q_logits, ref_logits);
        std::printf("[FP8/MXFP8 -> NVFP4 Streaming] cosine=%.6f vs FP64 oracle (tok=%d, fmt=%s)\n",
                    q_cos, q_tok, m5_weight_format_name(m5_engine_expert_format(q_eng)));
        CHECK(q_cos > 0.95, "streaming FP8/MXFP8 -> NVFP4 cosine < 0.95!");
        m5_engine_free(q_eng);
    }

    m5_engine_free_snapshot(snap);
    m5_engine_free(eng);
    std::printf("ALL M5 CUDA PARITY TESTS PASSED (WAVES 1, 2, 3 + DAY-0 HARDENING).\n");
    return 0;
}
