/*
 * Standalone CLI binary (build/inkling2_engine) for thinkingmachines/Inkling-2-Mini
 * supporting quality oracle logit dumps, layer checkpoints, solo benchmarks, and needles.
 */

#include "inkling2_config.h"
#include "inkling2_tokenizer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> read_ids_file(const std::string& path) {
    std::vector<int32_t> ids;
    std::ifstream ifs(path);
    int32_t v = 0;
    while (ifs >> v) ids.push_back(v);
    return ids;
}

static std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back((uint32_t)std::strtoul(tok.c_str(), nullptr, 10));
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model_dir = "models/Inkling-2-Mini";
    std::string ids_file;
    std::string eval_pos_csv;
    std::string dump_logits_path;
    std::string bench_json_path;
    uint32_t max_tokens = 32u;
    uint32_t max_ctx = 16384u;
    uint32_t prefill_chunk = 1024u;
    bool greedy = true;
    bool dump_layer_debug = false;
    Inkling2DenseMode dense_mode = INK2_DENSE_BF16;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_arg = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        std::string val;
        if (a == "--model" && need_arg(model_dir)) {}
        else if (a == "--token-ids-file" && need_arg(ids_file)) {}
        else if (a == "--eval-positions" && need_arg(eval_pos_csv)) {}
        else if (a == "--dump-logits" && need_arg(dump_logits_path)) {}
        else if (a == "--bench-json" && need_arg(bench_json_path)) {}
        else if (a == "--max-tokens" && need_arg(val)) max_tokens = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--max-ctx" && need_arg(val)) max_ctx = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--prefill-chunk" && need_arg(val)) prefill_chunk = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--greedy") greedy = true;
        else if (a == "--debug-layers") dump_layer_debug = true;
        else if (a == "--dense-bf16") dense_mode = INK2_DENSE_BF16;
        else if (a == "--dense-fp8") dense_mode = INK2_DENSE_FP8;
        else if (a == "--dense-nvfp4-attn") dense_mode = INK2_DENSE_NVFP4_ATTN;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (ids_file.empty()) {
        std::fprintf(stderr, "Usage: inkling2_engine --model <dir> --token-ids-file <file> [--max-tokens N]\n");
        return 2;
    }

    std::vector<int32_t> prompt = read_ids_file(ids_file);
    if (prompt.empty()) {
        std::fprintf(stderr, "Empty token-ids-file: %s\n", ids_file.c_str());
        return 2;
    }

    if (prompt.size() + max_tokens + 64u > max_ctx) {
        max_ctx = (uint32_t)(prompt.size() + max_tokens + 64u);
    }

    Inkling2RuntimeOptions opts{};
    opts.max_batch = 1u;
    opts.max_ctx = max_ctx;
    opts.prefill_chunk = prefill_chunk;
    opts.paged_kv = false;
    opts.dense_mode = dense_mode;

    double load_s = 0.0;
    Inkling2Engine* eng = inkling2_engine_create(model_dir.c_str(), &opts, &load_s);
    if (!eng) return 1;

    std::vector<uint32_t> eval_pos = parse_csv_u32(eval_pos_csv);
    int32_t next_tok = 0;

    auto t_pref0 = std::chrono::steady_clock::now();
    if (!eval_pos.empty() && !dump_logits_path.empty()) {
        std::vector<float> logits((size_t)eval_pos.size() * INK2_VOCAB_UNPADDED);
        if (!inkling2_engine_eval_logits(eng, prompt.data(), (uint32_t)prompt.size(),
                                         eval_pos.data(), (uint32_t)eval_pos.size(),
                                         logits.data(), &next_tok, dump_layer_debug)) {
            inkling2_engine_free(eng);
            return 1;
        }
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        ofs.write((const char*)logits.data(), (std::streamsize)(logits.size() * sizeof(float)));
        ofs.close();
    } else {
        Inkling2SamplingParams sp{};
        sp.temperature = greedy ? 0.0f : 1.0f;
        if (!inkling2_engine_prefill_chunk(eng, 0u, prompt.data(), (uint32_t)prompt.size(),
                                           true, &sp, &next_tok)) {
            inkling2_engine_free(eng);
            return 1;
        }
    }
    auto t_pref1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count();

    std::vector<int32_t> generated;
    if (max_tokens > 0u) generated.push_back(next_tok);

    Inkling2SamplingParams sp{};
    sp.temperature = greedy ? 0.0f : 1.0f;
    uint32_t slot0 = 0u;
    auto t_dec0 = std::chrono::steady_clock::now();
    uint32_t decode_steps = 0u;
    for (uint32_t step = 1u; step < max_tokens; ++step) {
        if (next_tok == INK2_EOS_ID) break;
        int32_t cur = next_tok;
        if (!inkling2_engine_decode_slots(eng, 1u, &slot0, &cur, &sp, &next_tok)) {
            inkling2_engine_free(eng);
            return 1;
        }
        generated.push_back(next_tok);
        ++decode_steps;
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    double gpu_gb = inkling2_engine_gpu_allocated_gb(eng);

    std::printf("load_s: %.4f\n", load_s);
    std::printf("gpu_gb: %.4f\n", gpu_gb);
    std::printf("prefill_tokens: %zu\n", prompt.size());
    std::printf("prefill_ms: %.3f\n", prefill_ms);
    std::printf("decode_tokens: %u\n", decode_steps);
    std::printf("decode_ms: %.3f\n", decode_ms);
    std::printf("generated_token_ids:");
    for (int32_t id : generated) std::printf(" %d", id);
    std::printf("\n");

    if (!bench_json_path.empty()) {
        std::ofstream jf(bench_json_path);
        jf << "{\n"
           << "  \"load_s\": " << load_s << ",\n"
           << "  \"gpu_gb\": " << gpu_gb << ",\n"
           << "  \"prefill_tokens\": " << prompt.size() << ",\n"
           << "  \"prefill_ms\": " << prefill_ms << ",\n"
           << "  \"decode_tokens\": " << decode_steps << ",\n"
           << "  \"decode_ms\": " << decode_ms << ",\n"
           << "  \"generated_token_ids\": [";
        for (size_t i = 0u; i < generated.size(); ++i) {
            if (i) jf << ", ";
            jf << generated[i];
        }
        jf << "]\n}\n";
    }

    inkling2_engine_free(eng);
    return 0;
}
