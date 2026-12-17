/*
 * Standalone SM121 CLI Runner for Mistral 5 Nano & Mistral 5 Flash (`build/m5_engine`).
 */

#include "m5_config.h"
#include "m5_tokenizer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <hf_or_mistral_dir> [options]\n"
        "  --tokenizer <path>    Tekken/HF tokenizer file or directory (default: --model)\n"
        "  --prompt <text>       Prompt text (default: \"Hello, Mistral 5!\")\n"
        "  --raw-prompt          Encode prompt directly without chat template\n"
        "  --dump-logits <path>  Save first-token FP32 logits [vocab] to binary file\n"
        "  --max-tokens <N>      Max tokens to generate (default: 64)\n"
        "  --max-ctx <N>         Context window (default: 8192)\n"
        "  --kv-fp8              Use Group-32 FP8 KV cache\n"
        "  --experts-nvfp4       On-load GPU NVFP4 quantization of MoE experts\n"
        "  --no-sdsa             Disable SDSA Top-K sparse attention\n"
        "  --no-mtp              Disable MTP speculative decoding\n"
        "  --no-vision           Disable Pixtral vision tower loading\n"
        "  --mtp-depth <0..3>    MTP draft depth (default: 3)\n"
        "  --temperature <f>     Sampling temperature (0 = greedy)\n"
        "  --min-p <f>           Min-p probability cutoff (default: 0.005; 0 disables)\n"
        "  --top-p <f>           Nucleus top-p cutoff (default: 1.0)\n"
        "  --top-k <N>           Top-k cutoff (default: 0 = disabled)\n", prog);
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string tok_path;
    std::string dump_logits_path;
    std::string prompt = "Hello, Mistral 5!";
    bool raw_prompt = false;
    uint32_t max_tokens = 64u;
    M5RuntimeOptions opts{};
    opts.max_batch = 1u;
    opts.max_ctx   = 8192u;
    M5SamplingParams sp{};
    sp.min_p = M5_DEFAULT_MIN_P;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--model" || a == "-m") && i + 1 < argc)        model_dir = argv[++i];
        else if ((a == "--tokenizer" || a == "-t") && i + 1 < argc) tok_path = argv[++i];
        else if ((a == "--prompt" || a == "-p") && i + 1 < argc)  prompt = argv[++i];
        else if (a == "--raw-prompt")                             raw_prompt = true;
        else if (a == "--dump-logits" && i + 1 < argc)            dump_logits_path = argv[++i];
        else if ((a == "--max-tokens" || a == "-n") && i + 1 < argc) max_tokens = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc)                opts.max_ctx = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--kv-fp8")                                 opts.kv_fp8 = true;
        else if (a == "--experts-nvfp4")                          opts.quantize_experts_nvfp4 = true;
        else if (a == "--no-sdsa")                                opts.disable_sdsa = true;
        else if (a == "--no-mtp")                                 opts.use_mtp = false;
        else if (a == "--no-vision")                              opts.enable_vision = false;
        else if (a == "--mtp-depth" && i + 1 < argc)              opts.mtp_depth = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--temperature" && i + 1 < argc)            sp.temperature = (float)std::atof(argv[++i]);
        else if (a == "--min-p" && i + 1 < argc)                  sp.min_p = (float)std::atof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc)                  sp.top_p = (float)std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc)                  sp.top_k = (uint32_t)std::atoi(argv[++i]);
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
    }

    if (model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    sparkles::M5Tokenizer tok;
    const std::string tok_src = tok_path.empty() ? model_dir : tok_path;
    if (!tok.load(tok_src)) {
        std::fprintf(stderr, "Failed to load Tekken/HF tokenizer from %s\n", tok_src.c_str());
        return 1;
    }

    double load_s = 0.0;
    M5Engine* eng = m5_engine_create(model_dir.c_str(), &opts, &load_s);
    if (!eng) {
        std::fprintf(stderr, "Failed to create M5Engine from %s\n", model_dir.c_str());
        return 1;
    }
    const M5ModelConfig* cfg = m5_engine_config(eng);
    std::fprintf(stderr, "[m5_engine] loaded %s (H=%u, L=%u, E=%u, top_k=%u, sdsa=%u, mtp=%s, vision=%s) in %.2fs (%.2f GiB GPU)\n",
                 m5_variant_name(cfg->variant), cfg->hidden_size, cfg->num_hidden_layers,
                 cfg->n_routed_experts, cfg->num_experts_per_tok, cfg->index_topk,
                 m5_engine_has_mtp(eng) ? "on" : "off",
                 m5_engine_has_vision(eng) ? "on" : "off",
                 load_s, m5_engine_gpu_allocated_gb(eng));

    std::vector<int32_t> prompt_ids;
    if (raw_prompt) {
        prompt_ids.push_back(tok.id_bos);
        auto enc = tok.encode(prompt);
        prompt_ids.insert(prompt_ids.end(), enc.begin(), enc.end());
    } else {
        sparkles::ChatMessage user_msg{};
        user_msg.role = "user";
        user_msg.content = prompt;
        prompt_ids = tok.apply_chat_template({user_msg}).token_ids;
    }

    const auto tp0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    if (!m5_engine_prefill_chunk(eng, 0u, prompt_ids.data(), (uint32_t)prompt_ids.size(),
                                 true, &sp, &next_tok, true)) {
        std::fprintf(stderr, "Prefill failed\n");
        m5_engine_free(eng);
        return 1;
    }
    const double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

    if (!dump_logits_path.empty()) {
        std::vector<float> logits(cfg->vocab_size, 0.0f);
        if (m5_engine_get_last_logits(eng, 0u, logits.data())) {
            FILE* fp = std::fopen(dump_logits_path.c_str(), "wb");
            if (fp) {
                std::fwrite(logits.data(), sizeof(float), logits.size(), fp);
                std::fclose(fp);
            }
        }
    }

    std::vector<int32_t> generated;
    generated.push_back(next_tok);
    const auto td0 = std::chrono::steady_clock::now();
    uint64_t drafted = 0ull, accepted = 0ull;

    while (generated.size() < max_tokens && next_tok != tok.eos_id()) {
        if (m5_engine_has_mtp(eng)) {
            int32_t step_toks[8]{};
            uint32_t cnt = 0u;
            uint64_t d = 0ull, a = 0ull;
            const uint32_t rem = max_tokens - (uint32_t)generated.size();
            if (m5_engine_spec_step_slot0(eng, next_tok, rem, true, step_toks, &cnt, &d, &a, &sp) && cnt > 0u) {
                drafted += d; accepted += a;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    generated.push_back(step_toks[k]);
                    next_tok = step_toks[k];
                    if (next_tok == tok.eos_id()) break;
                }
                continue;
            }
        }
        const uint32_t slot0 = 0u;
        int32_t out_tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &slot0, &next_tok, &sp, &out_tok)) break;
        generated.push_back(out_tok);
        next_tok = out_tok;
    }
    const double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();

    std::printf("%s\n", tok.decode(generated, true).c_str());
    std::fprintf(stderr, "[m5_engine] prefill %zu tok in %.3fs (%.1f tok/s) | decode %zu tok in %.3fs (%.1f tok/s)",
                 prompt_ids.size(), prefill_s,
                 prefill_s > 0.0 ? (double)prompt_ids.size() / prefill_s : 0.0,
                 generated.size(), decode_s,
                 decode_s > 0.0 ? (double)generated.size() / decode_s : 0.0);
    if (drafted > 0ull) {
        std::fprintf(stderr, " | MTP accept=%llu/%llu (%.1f%%)",
                     (unsigned long long)accepted, (unsigned long long)drafted,
                     100.0 * (double)accepted / (double)drafted);
    }
    std::fprintf(stderr, "\n");

    m5_engine_free(eng);
    return 0;
}
