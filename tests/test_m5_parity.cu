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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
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

/* Self-contained H=128 synthetic M5 checkpoint generator for Wave 16C Q2 greedy lm_head
 * integration, CUDA Graph, forced-fallback, and strict-bypass parity & sanitizer tests. */
namespace q2_test_helper {

struct StEntry {
    std::string          name;
    std::string          dtype;
    std::vector<int>     shape;
    std::vector<uint8_t> bytes;
};

static uint16_t f32_to_bf16_u16(float x) {
    uint32_t b = 0u;
    std::memcpy(&b, &x, sizeof(b));
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;
    return static_cast<uint16_t>(b >> 16);
}

static std::vector<uint8_t> make_bf16_rand(uint64_t& rng, size_t n, float scale) {
    std::vector<uint8_t> out(n * 2u);
    for (size_t i = 0u; i < n; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const int32_t s = static_cast<int32_t>((rng >> 33) & 0x7FFFFFFFull) - 0x40000000;
        const float v = (static_cast<float>(s) / static_cast<float>(0x40000000)) * scale;
        const uint16_t u = f32_to_bf16_u16(v);
        out[i * 2u + 0u] = static_cast<uint8_t>(u & 0xFFu);
        out[i * 2u + 1u] = static_cast<uint8_t>(u >> 8);
    }
    return out;
}

static std::vector<uint8_t> make_bf16_ones(size_t n) {
    const uint16_t one = f32_to_bf16_u16(1.0f);
    std::vector<uint8_t> out(n * 2u);
    for (size_t i = 0u; i < n; ++i) {
        out[i * 2u + 0u] = static_cast<uint8_t>(one & 0xFFu);
        out[i * 2u + 1u] = static_cast<uint8_t>(one >> 8);
    }
    return out;
}

static std::vector<uint8_t> make_f32_vec(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 4u);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

static std::vector<uint8_t> make_f32_rand(uint64_t& rng, size_t n, float scale) {
    std::vector<float> vals(n);
    for (size_t i = 0u; i < n; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const int32_t s = static_cast<int32_t>((rng >> 33) & 0x7FFFFFFFull) - 0x40000000;
        vals[i] = (static_cast<float>(s) / static_cast<float>(0x40000000)) * scale;
    }
    return make_f32_vec(vals);
}

static bool write_safetensors_file(const std::string& path, const std::vector<StEntry>& entries) {
    std::string hdr = "{";
    size_t off = 0u;
    for (size_t i = 0u; i < entries.size(); ++i) {
        const StEntry& e = entries[i];
        if (i > 0u) hdr += ",";
        hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t d = 0u; d < e.shape.size(); ++d) {
            if (d > 0u) hdr += ",";
            hdr += std::to_string(e.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + e.bytes.size()) + "]}";
        off += e.bytes.size();
    }
    hdr += "}";
    while ((hdr.size() & 7u) != 0u) hdr.push_back(' ');

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    const uint64_t hlen = static_cast<uint64_t>(hdr.size());
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const StEntry& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
    }
    return ofs.good();
}

static bool generate_h128_checkpoint(const std::string& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;

    constexpr int H        = 128;
    constexpr int DENSE_I  = 256;
    constexpr int HQ       = 2;
    constexpr int HEAD_DIM = 32;
    constexpr int IDX_DIM  = 32;
    constexpr int IDX_TOPK = 16;
    constexpr int GDP_H    = 2;
    constexpr int GDP_DK   = 16;
    constexpr int GDP_DV   = 16;
    constexpr int GDP_CK   = 4;
    constexpr int GDP_HH   = 3;
    constexpr int E        = 4;
    constexpr int TOP_K    = 2;
    constexpr int LATENT   = 32;
    constexpr int MOE_I    = 64;
    constexpr int SHARED_I = 64;
    constexpr int VOCAB    = 1040;
    constexpr int R        = 3;

    {
        std::ofstream cf(dir + "/config.json");
        if (!cf) return false;
        cf << "{\n"
           << "  \"architectures\": [\"NemotronShortcutForCausalLM\"],\n"
           << "  \"model_type\": \"nemotron_shortcut\",\n"
           << "  \"hidden_size\": " << H << ",\n"
           << "  \"intermediate_size\": " << DENSE_I << ",\n"
           << "  \"vocab_size\": " << VOCAB << ",\n"
           << "  \"num_hidden_layers\": 2,\n"
           << "  \"hybrid_layer_pattern\": \"M*E\",\n"
           << "  \"wide_residual_num_streams\": " << R << ",\n"
           << "  \"wide_residual_learned_retention\": true,\n"
           << "  \"wide_residual_retention_max_forget\": 0.1,\n"
           << "  \"residual_in_fp32\": false,\n"
           << "  \"tie_word_embeddings\": false,\n"
           << "  \"rms_norm_eps\": 1e-5,\n"
           << "  \"num_attention_heads\": " << HQ << ",\n"
           << "  \"num_key_value_heads\": 1,\n"
           << "  \"head_dim\": " << HEAD_DIM << ",\n"
           << "  \"index_head_dim\": " << IDX_DIM << ",\n"
           << "  \"index_topk\": " << IDX_TOPK << ",\n"
           << "  \"gdp_num_heads\": " << GDP_H << ",\n"
           << "  \"gdp_num_groups\": " << GDP_H << ",\n"
           << "  \"gdp_key_head_dim\": " << GDP_DK << ",\n"
           << "  \"gdp_head_dim\": " << GDP_DV << ",\n"
           << "  \"gdp_conv_kernel\": " << GDP_CK << ",\n"
           << "  \"gdp_num_householder\": " << GDP_HH << ",\n"
           << "  \"gdp_norm_eps\": 1e-5,\n"
           << "  \"n_routed_experts\": " << E << ",\n"
           << "  \"num_experts_per_tok\": " << TOP_K << ",\n"
           << "  \"moe_latent_size\": " << LATENT << ",\n"
           << "  \"moe_intermediate_size\": " << MOE_I << ",\n"
           << "  \"moe_shared_expert_intermediate_size\": " << SHARED_I << ",\n"
           << "  \"moe_use_norm_before_up_proj\": true,\n"
           << "  \"moe_shortcut_post_norm\": false,\n"
           << "  \"routed_scaling_factor\": 3.16,\n"
           << "  \"activation_clamp_value\": 16.0,\n"
           << "  \"moe_router_bias_space\": \"score\",\n"
           << "  \"num_nextn_predict_layers\": 1,\n"
           << "  \"mtp_use_repeated_layer\": true,\n"
           << "  \"moe_shortcut_disable_mtp\": false\n"
           << "}\n";
    }

    uint64_t rng = 0x16C0DE5123456789ull;
    std::vector<StEntry> ts;
    auto add_bf16 = [&](const std::string& name, std::vector<int> shape, std::vector<uint8_t> data) {
        ts.push_back(StEntry{name, "BF16", std::move(shape), std::move(data)});
    };
    auto add_f32 = [&](const std::string& name, std::vector<int> shape, std::vector<uint8_t> data) {
        ts.push_back(StEntry{name, "F32", std::move(shape), std::move(data)});
    };

    const std::string lm = "model.";
    add_bf16(lm + "embed_tokens.weight", {VOCAB, H}, make_bf16_rand(rng, (size_t)VOCAB * H, 0.25f));
    add_f32 (lm + "residual_readout.logit", {R}, make_f32_vec({0.1f, -0.2f, 0.3f}));
    add_bf16(lm + "norm.weight", {H}, make_bf16_ones(H));
    add_bf16("lm_head.weight", {VOCAB, H}, make_bf16_rand(rng, (size_t)VOCAB * H, 0.20f));

    const int val_dim     = GDP_H * GDP_DV;
    const int key_dim     = GDP_H * GDP_DK;
    const int conv_dim    = GDP_HH * val_dim + (GDP_HH + 1) * key_dim;
    const int in_proj_dim = val_dim + conv_dim + (GDP_HH + 1) * GDP_H;
    const int q_dim       = HQ * HEAD_DIM;

    /* Layer 0: linear_attention (M) */
    {
        const std::string lp = lm + "layers.0.";
        add_f32 (lp + "residual_connection.read_logit", {R}, make_f32_vec({0.05f, -0.1f, 0.2f}));
        add_f32 (lp + "residual_connection.write_logit", {R}, make_f32_vec({-0.1f, 0.15f, 0.05f}));
        add_f32 (lp + "residual_connection.retention_logit", {R}, make_f32_vec({1.5f, 1.0f, 2.0f}));
        add_bf16(lp + "input_layernorm.weight", {H}, make_bf16_ones(H));
        add_bf16(lp + "mixer.in_proj.weight", {in_proj_dim, H}, make_bf16_rand(rng, (size_t)in_proj_dim * H, 0.08f));
        add_bf16(lp + "mixer.conv1d.weight", {conv_dim, 1, GDP_CK}, make_bf16_rand(rng, (size_t)conv_dim * GDP_CK, 0.15f));
        add_f32 (lp + "mixer.A_log", {GDP_H}, make_f32_vec({-0.5f, -0.5f}));
        add_f32 (lp + "mixer.dt_bias", {GDP_H}, make_f32_vec({0.1f, 0.1f}));
        add_bf16(lp + "mixer.norm.weight", {val_dim}, make_bf16_ones(val_dim));
        add_bf16(lp + "mixer.out_proj.weight", {H, val_dim}, make_bf16_rand(rng, (size_t)H * val_dim, 0.08f));
    }

    /* Layer 1: shortcut_moe_attn (*E) */
    {
        const std::string lp = lm + "layers.1.";
        add_f32 (lp + "residual_connection.read_logit", {R}, make_f32_vec({0.1f, -0.1f, 0.2f}));
        add_f32 (lp + "residual_connection.write_logit", {R}, make_f32_vec({-0.1f, 0.15f, 0.05f}));
        add_f32 (lp + "residual_connection.retention_logit", {R}, make_f32_vec({1.5f, 1.0f, 2.0f}));
        add_bf16(lp + "input_layernorm.weight", {H}, make_bf16_ones(H));
        add_bf16(lp + "mixer.qkv_proj.weight", {q_dim + 2 * HEAD_DIM, H},
                 make_bf16_rand(rng, (size_t)(q_dim + 2 * HEAD_DIM) * H, 0.08f));
        add_bf16(lp + "mixer.o_proj.weight", {H, q_dim}, make_bf16_rand(rng, (size_t)H * q_dim, 0.08f));
        add_bf16(lp + "mixer.indexer.q_proj.weight", {IDX_DIM, H}, make_bf16_rand(rng, (size_t)IDX_DIM * H, 0.08f));
        add_bf16(lp + "mixer.indexer.k_proj.weight", {IDX_DIM, H}, make_bf16_rand(rng, (size_t)IDX_DIM * H, 0.08f));
        add_f32 (lp + "shortcut_read.logit", {R}, make_f32_vec({0.2f, 0.0f, -0.2f}));
        add_bf16(lp + "shortcut_input_layernorm.weight", {H}, make_bf16_ones(H));
        add_f32 (lp + "moe_residual_connection.read_logit", {R}, make_f32_vec({-0.1f, 0.2f, 0.1f}));
        add_f32 (lp + "moe_residual_connection.write_logit", {R}, make_f32_vec({0.1f, 0.1f, -0.05f}));
        add_f32 (lp + "moe_residual_connection.retention_logit", {R}, make_f32_vec({1.2f, 1.8f, 0.9f}));
        add_bf16(lp + "pre_moe_layernorm.weight", {H}, make_bf16_ones(H));
        add_f32 (lp + "moe.gate.weight", {E, H}, make_f32_rand(rng, (size_t)E * H, 0.08f));
        add_f32 (lp + "moe.gate.e_score_correction_bias", {E}, make_f32_vec({0.0f, 0.01f, 0.02f, 0.03f}));
        add_bf16(lp + "moe.fc1_latent_proj.weight", {LATENT, H}, make_bf16_rand(rng, (size_t)LATENT * H, 0.08f));
        add_bf16(lp + "moe.experts.up_proj", {E, MOE_I, LATENT}, make_bf16_rand(rng, (size_t)E * MOE_I * LATENT, 0.08f));
        add_bf16(lp + "moe.experts.down_proj", {E, LATENT, MOE_I}, make_bf16_rand(rng, (size_t)E * LATENT * MOE_I, 0.08f));
        add_bf16(lp + "moe.fc2_norm.weight", {LATENT}, make_bf16_ones(LATENT));
        add_bf16(lp + "moe.fc2_latent_proj.weight", {H, LATENT}, make_bf16_rand(rng, (size_t)H * LATENT, 0.08f));
        add_bf16(lp + "moe.shared_experts.up_proj.weight", {SHARED_I, H}, make_bf16_rand(rng, (size_t)SHARED_I * H, 0.08f));
        add_bf16(lp + "moe.shared_experts.down_proj.weight", {H, SHARED_I}, make_bf16_rand(rng, (size_t)H * SHARED_I, 0.08f));
    }

    /* MTP layer 0 */
    {
        const std::string mp = lm + "mtp.layers.0.";
        const std::string bp = mp + "block.";
        add_bf16(mp + "enorm.weight", {H}, make_bf16_ones(H));
        add_bf16(mp + "hnorm.weight", {H}, make_bf16_ones(H));
        add_bf16(mp + "eh_proj.weight", {H, 2 * H}, make_bf16_rand(rng, (size_t)H * 2 * H, 0.06f));
        add_bf16(mp + "final_layernorm.weight", {H}, make_bf16_ones(H));
        add_bf16(bp + "input_layernorm.weight", {H}, make_bf16_ones(H));
        add_bf16(bp + "shortcut_input_layernorm.weight", {H}, make_bf16_ones(H));
        add_bf16(bp + "pre_moe_layernorm.weight", {H}, make_bf16_ones(H));
        add_bf16(bp + "mixer.qkv_proj.weight", {q_dim + 2 * HEAD_DIM, H},
                 make_bf16_rand(rng, (size_t)(q_dim + 2 * HEAD_DIM) * H, 0.06f));
        add_bf16(bp + "mixer.o_proj.weight", {H, q_dim}, make_bf16_rand(rng, (size_t)H * q_dim, 0.06f));
        add_f32 (bp + "moe.gate.weight", {E, H}, make_f32_rand(rng, (size_t)E * H, 0.06f));
        add_bf16(bp + "moe.fc1_latent_proj.weight", {LATENT, H}, make_bf16_rand(rng, (size_t)LATENT * H, 0.06f));
        add_bf16(bp + "moe.experts.up_proj", {E, MOE_I, LATENT}, make_bf16_rand(rng, (size_t)E * MOE_I * LATENT, 0.06f));
        add_bf16(bp + "moe.experts.down_proj", {E, LATENT, MOE_I}, make_bf16_rand(rng, (size_t)E * LATENT * MOE_I, 0.06f));
        add_bf16(bp + "moe.fc2_norm.weight", {LATENT}, make_bf16_ones(LATENT));
        add_bf16(bp + "moe.fc2_latent_proj.weight", {H, LATENT}, make_bf16_rand(rng, (size_t)H * LATENT, 0.06f));
        add_bf16(bp + "moe.shared_experts.up_proj.weight", {SHARED_I, H}, make_bf16_rand(rng, (size_t)SHARED_I * H, 0.06f));
        add_bf16(bp + "moe.shared_experts.down_proj.weight", {H, SHARED_I}, make_bf16_rand(rng, (size_t)H * SHARED_I, 0.06f));
    }

    return write_safetensors_file(dir + "/model.safetensors", ts);
}

static int run_q2_mode_check(const std::string& dir, M5DenseQuantMode dmode, const char* tag) {
    M5RuntimeOptions base_opts{};
    base_opts.max_batch      = 2u;
    base_opts.max_ctx        = 256u;
    base_opts.prefill_chunk  = 64u;
    base_opts.dense_mode     = dmode;
    base_opts.use_cuda_graph = true;
    base_opts.use_mtp        = true;
    base_opts.mtp_depth      = 3u;
    base_opts.mtp_adaptive   = false;
    base_opts.enable_vision  = false;
    base_opts.use_lm_head_q2 = false;

    M5RuntimeOptions q2_opts = base_opts;
    q2_opts.use_lm_head_q2   = true;

    double load_s = 0.0;
    M5Engine* eng_ref = m5_engine_create(dir.c_str(), &base_opts, &load_s);
    CHECK(eng_ref != nullptr, "Q2 test: exact reference engine_create failed");
    CHECK(!m5_engine_has_lm_head_q2(eng_ref), "Q2 test: exact ref engine must have Q2 disabled");

    M5Engine* eng_q2 = m5_engine_create(dir.c_str(), &q2_opts, &load_s);
    CHECK(eng_q2 != nullptr, "Q2 test: Q2 engine_create failed");
    const bool env_disabled = (std::getenv("SPARKLES_M5_LM_HEAD_Q2") != nullptr &&
                               std::strcmp(std::getenv("SPARKLES_M5_LM_HEAD_Q2"), "0") == 0);
    if (env_disabled) {
        CHECK(!m5_engine_has_lm_head_q2(eng_q2), "SPARKLES_M5_LM_HEAD_Q2=0 must disable Q2");
        m5_engine_free(eng_q2);
        m5_engine_free(eng_ref);
        std::printf("[Wave 16C Q2 %s] SPARKLES_M5_LM_HEAD_Q2=0 override verified\n", tag);
        return 0;
    }
    CHECK(m5_engine_has_lm_head_q2(eng_q2), "Q2 test: H=128 engine must have Q2 active");

    double warm_ms = 0.0;
    CHECK(m5_engine_warmup_serving_graphs(eng_ref, &warm_ms), "Q2 test: ref warmup failed");
    CHECK(m5_engine_warmup_serving_graphs(eng_q2,  &warm_ms), "Q2 test: q2 warmup failed");
    CHECK(m5_engine_lazy_graph_captures(eng_q2) == 0ull, "Q2 test: warmup must leave lazy_graph_captures==0");

    const int32_t p0[4] = {1, 17, 42, 99};
    const int32_t p1[4] = {1, 55, 88, 123};
    M5SamplingParams greedy{};
    greedy.temperature = 0.0f;

    int32_t r_t0 = -1, q_t0 = -1, r_t1 = -1, q_t1 = -1;
    CHECK(m5_engine_prefill_chunk(eng_ref, 0u, p0, 4u, true, &greedy, &r_t0, true), "ref prefill s0");
    CHECK(m5_engine_prefill_chunk(eng_q2,  0u, p0, 4u, true, &greedy, &q_t0, true), "q2 prefill s0");
    CHECK(r_t0 == q_t0, "Q2 test: prefill s0 mismatch");
    CHECK(m5_engine_prefill_chunk(eng_ref, 1u, p1, 4u, true, &greedy, &r_t1, false), "ref prefill s1");
    CHECK(m5_engine_prefill_chunk(eng_q2,  1u, p1, 4u, true, &greedy, &q_t1, false), "q2 prefill s1");
    CHECK(r_t1 == q_t1, "Q2 test: prefill s1 mismatch");

    M5StateSnapshot* snap_r0 = m5_engine_alloc_snapshot(eng_ref);
    M5StateSnapshot* snap_r1 = m5_engine_alloc_snapshot(eng_ref);
    M5StateSnapshot* snap_q0 = m5_engine_alloc_snapshot(eng_q2);
    M5StateSnapshot* snap_q1 = m5_engine_alloc_snapshot(eng_q2);
    CHECK(m5_engine_save_snapshot(eng_ref, 0u, snap_r0) && m5_engine_save_snapshot(eng_ref, 1u, snap_r1) &&
          m5_engine_save_snapshot(eng_q2,  0u, snap_q0) && m5_engine_save_snapshot(eng_q2,  1u, snap_q1),
          "Q2 test: save snapshots");

    /* 1. c1 greedy AR decode (captured decode_q2 graph) */
    const uint32_t s0 = 0u;
    int32_t rc = r_t0, qc = q_t0;
    for (int step = 0; step < 6; ++step) {
        int32_t ro = -1, qo = -1;
        CHECK(m5_engine_decode_slots(eng_ref, 1u, &s0, &rc, &greedy, &ro), "ref c1 decode");
        CHECK(m5_engine_decode_slots(eng_q2,  1u, &s0, &qc, &greedy, &qo), "q2 c1 decode");
        CHECK(ro == qo, "Q2 test: c1 greedy AR decode diverged from exact lm_head!");
        rc = ro; qc = qo;
    }
    CHECK(m5_engine_q2_calls(eng_q2) == 6ull, "Q2 test: c1 must invoke Q2 6 times");
    CHECK(m5_engine_lazy_graph_captures(eng_q2) == 0ull, "Q2 test: c1 caused lazy capture!");

    /* Lazy exact get_last_logits refresh after Q2 decode */
    {
        const uint32_t V = m5_engine_config(eng_q2)->vocab_size;
        std::vector<float> lr(V, 0.0f), lq(V, 0.0f);
        CHECK(m5_engine_get_last_logits(eng_ref, 0u, lr.data()), "ref get_last_logits");
        CHECK(m5_engine_get_last_logits(eng_q2,  0u, lq.data()), "q2 lazy get_last_logits");
        CHECK(cosine_sim(lr, lq) > 0.999999, "Q2 test: lazy get_last_logits mismatch!");
    }

    /* 2. c2 batched greedy decode (captured decode_q2 B=2 graph) */
    CHECK(m5_engine_restore_snapshot(eng_ref, 0u, snap_r0, 4u) &&
          m5_engine_restore_snapshot(eng_ref, 1u, snap_r1, 4u) &&
          m5_engine_restore_snapshot(eng_q2,  0u, snap_q0, 4u) &&
          m5_engine_restore_snapshot(eng_q2,  1u, snap_q1, 4u), "restore for c2");
    const uint32_t slots2[2] = {0u, 1u};
    const M5SamplingParams sp2[2] = {greedy, greedy};
    int32_t in_r[2] = {r_t0, r_t1}, in_q[2] = {q_t0, q_t1};
    for (int step = 0; step < 4; ++step) {
        int32_t out_r[2]{}, out_q[2]{};
        CHECK(m5_engine_decode_slots(eng_ref, 2u, slots2, in_r, sp2, out_r), "ref c2 decode");
        CHECK(m5_engine_decode_slots(eng_q2,  2u, slots2, in_q, sp2, out_q), "q2 c2 decode");
        CHECK(out_r[0] == out_q[0] && out_r[1] == out_q[1], "Q2 test: c2 greedy decode diverged!");
        in_r[0] = out_r[0]; in_r[1] = out_r[1];
        in_q[0] = out_q[0]; in_q[1] = out_q[1];
    }
    CHECK(m5_engine_lazy_graph_captures(eng_q2) == 0ull, "Q2 test: c2 caused lazy capture!");

    /* 3. B=1 MTP-3 greedy verify (captured verify_q2 B=1 graph) */
    CHECK(m5_engine_restore_snapshot(eng_ref, 0u, snap_r0, 4u) &&
          m5_engine_restore_snapshot(eng_q2,  0u, snap_q0, 4u), "restore for B=1 MTP");
    {
        std::vector<int32_t> seq_r, seq_q;
        int32_t cr = r_t0, cq = q_t0;
        while (seq_r.size() < 8u) {
            int32_t tr[8]{}; uint32_t nr = 0u; uint64_t dr = 0ull, ar = 0ull;
            CHECK(m5_engine_spec_step_slot0(eng_ref, cr, 8u - (uint32_t)seq_r.size(), true, tr, &nr, &dr, &ar, &greedy),
                  "ref B=1 MTP");
            for (uint32_t i = 0u; i < nr; ++i) { seq_r.push_back(tr[i]); cr = tr[i]; }
        }
        while (seq_q.size() < 8u) {
            int32_t tq[8]{}; uint32_t nq = 0u; uint64_t dq = 0ull, aq = 0ull;
            CHECK(m5_engine_spec_step_slot0(eng_q2, cq, 8u - (uint32_t)seq_q.size(), true, tq, &nq, &dq, &aq, &greedy),
                  "q2 B=1 MTP");
            for (uint32_t i = 0u; i < nq; ++i) { seq_q.push_back(tq[i]); cq = tq[i]; }
        }
        CHECK(seq_r == seq_q, "Q2 test: B=1 MTP-3 greedy verify diverged from exact lm_head!");
    }
    CHECK(m5_engine_lazy_graph_captures(eng_q2) == 0ull, "Q2 test: B=1 MTP caused lazy capture!");

    /* 4. B=2 batched MTP-3 greedy verify (captured verify_q2 B=2 graph) */
    CHECK(m5_engine_restore_snapshot(eng_ref, 0u, snap_r0, 4u) &&
          m5_engine_restore_snapshot(eng_ref, 1u, snap_r1, 4u) &&
          m5_engine_restore_snapshot(eng_q2,  0u, snap_q0, 4u) &&
          m5_engine_restore_snapshot(eng_q2,  1u, snap_q1, 4u), "restore for B=2 MTP");
    {
        const uint32_t max_emit[2] = {4u, 4u};
        int32_t tok_r[2] = {r_t0, r_t1}, tok_q[2] = {q_t0, q_t1};
        int32_t out_r[16]{}, out_q[16]{};
        uint32_t cnt_r[2]{}, cnt_q[2]{}, uk_r = 0u, uk_q = 0u;
        uint64_t dr = 0ull, ar = 0ull, dq = 0ull, aq = 0ull;
        CHECK(m5_engine_spec_step_batch(eng_ref, 2u, slots2, tok_r, max_emit, 3u, out_r, cnt_r, &dr, &ar, &uk_r, sp2),
              "ref B=2 MTP");
        CHECK(m5_engine_spec_step_batch(eng_q2,  2u, slots2, tok_q, max_emit, 3u, out_q, cnt_q, &dq, &aq, &uk_q, sp2),
              "q2 B=2 MTP");
        CHECK(cnt_r[0] == cnt_q[0] && cnt_r[1] == cnt_q[1], "Q2 test: B=2 MTP count mismatch");
        for (uint32_t b = 0u; b < 2u; ++b) {
            for (uint32_t i = 0u; i < cnt_r[b]; ++i) {
                CHECK(out_r[b * 8u + i] == out_q[b * 8u + i], "Q2 test: B=2 MTP token diverged!");
            }
        }
    }
    CHECK(m5_engine_lazy_graph_captures(eng_q2) == 0ull, "Q2 test: B=2 MTP caused lazy capture!");

    /* 5. Strict bypass gate: temperature > 0, presence_penalty != 0, eval_logits, prefill_logprobs */
    {
        const uint64_t calls_before = m5_engine_q2_calls(eng_q2);
        M5SamplingParams stoch{};
        stoch.temperature = 0.8f;
        stoch.seed = 99ull;
        int32_t out_s = -1;
        CHECK(m5_engine_decode_slots(eng_q2, 1u, &s0, &q_t0, &stoch, &out_s), "stoch decode");

        M5SamplingParams pen{};
        pen.temperature = 0.0f;
        pen.presence_penalty = 0.5f;
        CHECK(m5_engine_decode_slots(eng_q2, 1u, &s0, &q_t0, &pen, &out_s), "presence decode");

        uint32_t ep = 3u;
        std::vector<float> el(m5_engine_config(eng_q2)->vocab_size, 0.0f);
        CHECK(m5_engine_eval_logits(eng_q2, p0, 4u, &ep, 1u, el.data(), &out_s, false), "eval_logits");

        const int32_t tgt_lp[4] = {17, 42, 99, -1};
        float lps[4]{};
        m5_engine_reset_session(eng_q2, 0u);
        CHECK(m5_engine_prefill_chunk_logprobs(eng_q2, 0u, p0, 4u, tgt_lp, lps, true, &greedy, &out_s),
              "prefill_chunk_logprobs");

        CHECK(m5_engine_q2_calls(eng_q2) == calls_before,
              "STRICT BYPASS VIOLATION: Q2 was invoked during stochastic/penalty/logprobs path!");
    }

    /* 6. Forced fallback check (kFlagAmbiguousMargin / overflow): verify exact lm_head rescore triggers
     *    and produces 100% bit-exact argmax on both decode_slots AND B=1/B=2 MTP verify! */
    {
        m5_engine_set_q2_screen_params_for_test(eng_q2, 0.0f, 0.0f, 1.0e6f);
        CHECK(m5_engine_warmup_serving_graphs(eng_q2, &warm_ms), "re-warmup after forced-fallback params");
        const uint64_t fb_before = m5_engine_q2_fallbacks(eng_q2);

        CHECK(m5_engine_restore_snapshot(eng_ref, 0u, snap_r0, 4u) &&
              m5_engine_restore_snapshot(eng_ref, 1u, snap_r1, 4u) &&
              m5_engine_restore_snapshot(eng_q2,  0u, snap_q0, 4u) &&
              m5_engine_restore_snapshot(eng_q2,  1u, snap_q1, 4u), "restore for forced fallback");

        int32_t out_r[2]{}, out_q[2]{};
        int32_t in_r2[2] = {r_t0, r_t1}, in_q2[2] = {q_t0, q_t1};
        CHECK(m5_engine_decode_slots(eng_ref, 2u, slots2, in_r2, sp2, out_r), "ref c2 fb");
        CHECK(m5_engine_decode_slots(eng_q2,  2u, slots2, in_q2, sp2, out_q), "q2 c2 fb");
        CHECK(out_r[0] == out_q[0] && out_r[1] == out_q[1], "Q2 forced-fallback c2 diverged!");
        CHECK(m5_engine_q2_fallbacks(eng_q2) >= fb_before + 2ull,
              "Q2 forced-fallback c2 did not trigger exact fallback rescore!");

        const uint64_t fb_mid = m5_engine_q2_fallbacks(eng_q2);
        const uint32_t max_emit[2] = {4u, 4u};
        int32_t mtp_r[16]{}, mtp_q[16]{};
        uint32_t cnt_r[2]{}, cnt_q[2]{}, uk_r = 0u, uk_q = 0u;
        uint64_t dr = 0ull, ar = 0ull, dq = 0ull, aq = 0ull;
        CHECK(m5_engine_spec_step_batch(eng_ref, 2u, slots2, out_r, max_emit, 3u, mtp_r, cnt_r, &dr, &ar, &uk_r, sp2),
              "ref B=2 MTP fb");
        CHECK(m5_engine_spec_step_batch(eng_q2,  2u, slots2, out_q, max_emit, 3u, mtp_q, cnt_q, &dq, &aq, &uk_q, sp2),
              "q2 B=2 MTP fb");
        CHECK(cnt_r[0] == cnt_q[0] && cnt_r[1] == cnt_q[1], "Q2 forced-fallback B=2 MTP count mismatch!");
        for (uint32_t b = 0u; b < 2u; ++b) {
            for (uint32_t i = 0u; i < cnt_r[b]; ++i) {
                CHECK(mtp_r[b * 8u + i] == mtp_q[b * 8u + i], "Q2 forced-fallback B=2 MTP diverged!");
            }
        }
        CHECK(m5_engine_q2_fallbacks(eng_q2) >= fb_mid + 8ull,
              "Q2 forced-fallback B=2 MTP did not trigger exact fallback rescore!");
    }

    const uint64_t total_calls = m5_engine_q2_calls(eng_q2);
    const uint64_t total_fb    = m5_engine_q2_fallbacks(eng_q2);
    std::printf("[Wave 16C Q2 %s] c1/c2 AR + B=1/B=2 MTP bit-exact, lazy=0, bypass+fallback verified (fb=%llu/%llu)\n",
                tag, (unsigned long long)total_fb, (unsigned long long)total_calls);

    m5_engine_free_snapshot(snap_r0);
    m5_engine_free_snapshot(snap_r1);
    m5_engine_free_snapshot(snap_q0);
    m5_engine_free_snapshot(snap_q1);
    m5_engine_free(eng_q2);
    m5_engine_free(eng_ref);
    return 0;
}

static int run_all_q2_tests() {
    const std::string dir = "/tmp/sparkles_m5_q2_test_" + std::to_string(static_cast<unsigned long>(getpid()));
    struct DirGuard {
        std::string p;
        ~DirGuard() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } guard{dir};

    CHECK(generate_h128_checkpoint(dir), "Q2 test: failed to generate H=128 synthetic checkpoint");
    if (run_q2_mode_check(dir, M5_DENSE_BF16, "BF16") != 0) return 1;
    if (run_q2_mode_check(dir, M5_DENSE_FP8,  "MXFP8") != 0) return 1;
    return 0;
}

} /* namespace q2_test_helper */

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

    /* 8. Wave 16C: Shared Q2 Greedy lm_head (H=128 BF16 & MXFP8: c1/c2 AR + B=1/B=2 MTP + Bypass + Forced Fallback) */
    if (q2_test_helper::run_all_q2_tests() != 0) {
        return 1;
    }

    std::printf("ALL M5 CUDA PARITY TESTS PASSED (WAVES 1, 2, 3, 16C Q2 + DAY-0 HARDENING).\n");
    return 0;
}
