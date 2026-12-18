/*
 * Standalone SM121 CLI Runner for Mistral 5 Nano & Mistral 5 Flash (`build/m5_engine`).
 *
 * Supports interactive prompt generation, deterministic token-ID parity runs,
 * offline schema v1 FP64 logprob vector dumps, multi-position FP32 logit dumps,
 * per-layer hidden-state debug probes, and structured benchmark JSON telemetry.
 */

#include "m5_config.h"
#include "m5_tokenizer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string m5_json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned int)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

M5LogprobStep m5_compute_step_logprobs(
    uint32_t step,
    const float* logits,
    uint32_t vocab_size,
    int32_t chosen_id,
    uint32_t top_k)
{
    M5LogprobStep rec;
    rec.step = step;
    rec.chosen_id = chosen_id;
    const uint32_t k = std::min(std::max(1u, top_k), vocab_size);

    double max_v = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const double v = (double)logits[i];
        if (std::isfinite(v) && v > max_v) max_v = v;
    }
    double sum_exp = 0.0;
    if (std::isfinite(max_v)) {
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            const double v = (double)logits[i];
            if (std::isfinite(v)) sum_exp += std::exp(v - max_v);
        }
    }
    const double lse = (sum_exp > 0.0 && std::isfinite(max_v))
        ? (max_v + std::log(sum_exp))
        : 0.0;

    auto safe_lp = [](double v) -> double {
        return std::isfinite(v) ? v : -1e9;
    };

    if (chosen_id >= 0 && (uint32_t)chosen_id < vocab_size && std::isfinite(logits[chosen_id])) {
        rec.chosen_logprob = safe_lp((double)logits[chosen_id] - lse);
    } else {
        rec.chosen_logprob = -1e9;
    }

    std::vector<std::pair<float, int32_t>> best;
    best.reserve(k);
    size_t worst_idx = 0u;
    auto is_better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) -> bool {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const float x = logits[i];
        if (!std::isfinite(x)) continue;
        const std::pair<float, int32_t> cand{x, (int32_t)i};
        if (best.size() < k) {
            best.push_back(cand);
            if (best.size() == k) {
                worst_idx = 0u;
                for (size_t j = 1u; j < best.size(); ++j) {
                    if (is_better(best[worst_idx], best[j])) worst_idx = j;
                }
            }
        } else if (is_better(cand, best[worst_idx])) {
            best[worst_idx] = cand;
            worst_idx = 0u;
            for (size_t j = 1u; j < best.size(); ++j) {
                if (is_better(best[worst_idx], best[j])) worst_idx = j;
            }
        }
    }
    std::sort(best.begin(), best.end(), is_better);
    rec.top_k.reserve(best.size());
    for (const auto& kv : best) {
        rec.top_k.emplace_back(kv.second, safe_lp((double)kv.first - lse));
    }
    return rec;
}

bool m5_write_logprobs_json(
    const char* path,
    const char* arch,
    uint32_t top_k,
    const std::vector<int32_t>& prompt_tokens,
    const std::vector<int32_t>& generated_tokens,
    const std::string& generated_text,
    const std::vector<M5LogprobStep>& steps)
{
    FILE* fp = std::fopen(path, "w");
    if (!fp) return false;
    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"schema_version\": 1,\n");
    std::fprintf(fp, "  \"arch\": \"%s\",\n", arch);
    std::fprintf(fp, "  \"top_k\": %u,\n", top_k);
    std::fprintf(fp, "  \"prompt_token_ids\": [");
    for (size_t i = 0u; i < prompt_tokens.size(); ++i) {
        std::fprintf(fp, "%s%d", i ? ", " : "", prompt_tokens[i]);
    }
    std::fprintf(fp, "],\n");
    std::fprintf(fp, "  \"generated_token_ids\": [");
    for (size_t i = 0u; i < generated_tokens.size(); ++i) {
        std::fprintf(fp, "%s%d", i ? ", " : "", generated_tokens[i]);
    }
    std::fprintf(fp, "],\n");
    std::fprintf(fp, "  \"generated_text\": \"%s\",\n", m5_json_escape_str(generated_text).c_str());
    std::fprintf(fp, "  \"steps\": [\n");
    for (size_t s = 0u; s < steps.size(); ++s) {
        const auto& st = steps[s];
        std::fprintf(fp, "    {\"step\": %u, \"chosen_id\": %d, \"chosen_logprob\": %.6f, \"top_k\": [",
                     st.step, st.chosen_id, st.chosen_logprob);
        for (size_t j = 0u; j < st.top_k.size(); ++j) {
            std::fprintf(fp, "%s[%d, %.6f]", j ? ", " : "", st.top_k[j].first, st.top_k[j].second);
        }
        std::fprintf(fp, "]}%s\n", (s + 1u < steps.size()) ? "," : "");
    }
    std::fprintf(fp, "  ]\n");
    std::fprintf(fp, "}\n");
    const bool ok = (std::ferror(fp) == 0);
    std::fclose(fp);
    return ok;
}

bool parse_ids_str(const std::string& s, std::vector<int32_t>& out) {
    out.clear();
    const char* p = s.c_str();
    while (*p) {
        while (*p && (std::isspace((unsigned char)*p) || *p == ',' || *p == '[' || *p == ']' || *p == ';')) {
            ++p;
        }
        if (!*p) break;
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) return false;
        out.push_back((int32_t)v);
        p = end;
    }
    return !out.empty();
}

std::vector<int32_t> read_ids_file(const std::string& path) {
    std::vector<int32_t> ids;
    std::ifstream ifs(path);
    if (!ifs) return ids;
    std::stringstream ss;
    ss << ifs.rdbuf();
    parse_ids_str(ss.str(), ids);
    return ids;
}

std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back((uint32_t)std::strtoul(tok.c_str(), nullptr, 10));
    }
    return out;
}

void read_uma_meminfo_gb(double& total_gb, double& avail_gb) {
    total_gb = -1.0;
    avail_gb = -1.0;
    std::ifstream ifs("/proc/meminfo");
    if (!ifs) return;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            unsigned long long kb = 0ull;
            if (std::sscanf(line.c_str() + 9, "%llu", &kb) == 1) {
                total_gb = (double)kb / (1024.0 * 1024.0);
            }
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kb = 0ull;
            if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) {
                avail_gb = (double)kb / (1024.0 * 1024.0);
            }
        }
    }
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <hf_or_mistral_dir> [options]\n"
        "  --tokenizer <path>        Tekken/HF tokenizer file or directory (default: --model)\n"
        "  --prompt <text>           Prompt text (default: \"Hello, Mistral 5!\")\n"
        "  --raw-prompt              Encode prompt directly without chat template\n"
        "  --token-ids <csv>         Deterministic comma/space-separated prompt token IDs\n"
        "  --token-ids-file <path>   Read deterministic prompt token IDs from file\n"
        "  --max-tokens <N>          Max tokens to generate (default: 64)\n"
        "  --max-ctx <N>             Context window (default: 8192; auto-grows if needed)\n"
        "  --prefill-chunk <N>       Prefill chunk size (default: 1024)\n"
        "  --greedy                  Greedy argmax decoding (temperature=0, min_p=0, top_p=1, top_k=0)\n"
        "  --temperature <f>         Sampling temperature (0 = greedy)\n"
        "  --min-p <f>               Min-p probability cutoff (default: 0.005; 0 disables)\n"
        "  --top-p <f>               Nucleus top-p cutoff (default: 1.0)\n"
        "  --top-k <N>               Top-k cutoff (default: 0 = disabled)\n"
        "  --presence-penalty <f>    Presence penalty (default: 0.0)\n"
        "  --seed <u64>              RNG seed for stochastic sampling (default: 42)\n"
        "  --kv-fp8                  Force Group-32 FP8 KV cache (default: auto from params.json)\n"
        "  --kv-bf16                 Force BF16 KV cache (overrides params.json dsa.fp8_kv_cache)\n"
        "  --dense-mode <mode>       Dense projection precision: auto|bf16|fp8|nvfp4 (auto: fp8 on Nano)\n"
        "  --experts-nvfp4           On-load GPU NVFP4 quantization of MoE experts\n"
        "  --no-sdsa                 Disable SDSA Top-K sparse attention\n"
        "  --no-mtp                  Disable MTP speculative decoding\n"
        "  --no-mtp-adaptive         Use fixed MTP depth instead of adaptive p_hat controller\n"
        "  --no-vision               Disable Pixtral vision tower loading\n"
        "  --no-cuda-graph           Disable full-step decode CUDA Graphs (eager fallback)\n"
        "  --mtp-depth <0..7>        MTP draft depth ceiling (default: 7 adaptive for B==1; 0 disables)\n"
        "  --steering-vec <path>     Preload .svec activation steering vector (repeatable, up to 8)\n"
        "  --steering-proj <float>   Directional projection steering scale (default: 0.0)\n"
        "  --steering-add <float>    Additive steering scale (default: 0.0)\n"
        "  --steering-prefill        Also apply steering during prompt prefill (default: decode/verify only)\n"
        "  --dump-tokens <path>      Write generated token IDs to file\n"
        "  --dump-logprobs <json>    Write per-step exact FP64 top-K logprobs JSON (schema v1)\n"
        "  --logprobs-top-k <K>      Top-K entries per step for --dump-logprobs (1..64, default: 20)\n"
        "  --eval-positions <csv>    Prompt token positions for --dump-logits\n"
        "  --dump-logits <bin>       Save FP32 logits [num_eval, vocab] (or [vocab]) to binary file\n"
        "  --debug-layers            Emit per-layer hidden-state L2/max-abs & router debug probes\n"
        "  --bench-json <path>       Write structured benchmark & memory telemetry JSON\n",
        prog);
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    std::string model_dir;
    std::string tok_path;
    std::string prompt = "Hello, Mistral 5!";
    std::string ids_str;
    std::string ids_file;
    std::string eval_pos_csv;
    std::string dump_logits_path;
    std::string dump_logprobs_path;
    std::string dump_tokens_path;
    std::string bench_json_path;
    bool raw_prompt = false;
    bool dump_layer_debug = false;
    uint32_t max_tokens = 64u;
    uint32_t logprobs_top_k = 20u;
    float steer_proj = 0.0f;
    float steer_add = 0.0f;
    bool steer_prefill = false;

    M5RuntimeOptions opts{};
    opts.max_batch     = 1u;
    opts.max_ctx       = 8192u;
    opts.prefill_chunk = 1024u;
    opts.mtp_depth     = M5_MTP_MAX_DEPTH;

    M5SamplingParams sp{};
    sp.temperature      = 0.0f;
    sp.min_p            = M5_DEFAULT_MIN_P;
    sp.top_p            = 1.0f;
    sp.top_k            = 0u;
    sp.presence_penalty = 0.0f;
    sp.seed             = 42ull;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_arg = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value after %s\n", a.c_str());
                return false;
            }
            dst = argv[++i];
            return true;
        };
        std::string val;
        if (a == "--model" || a == "-m") {
            if (!need_arg(model_dir)) return 2;
        } else if (a == "--tokenizer" || a == "-t") {
            if (!need_arg(tok_path)) return 2;
        } else if (a == "--prompt" || a == "-p") {
            if (!need_arg(prompt)) return 2;
        } else if (a == "--raw-prompt") {
            raw_prompt = true;
        } else if (a == "--token-ids") {
            if (!need_arg(ids_str)) return 2;
        } else if (a == "--token-ids-file") {
            if (!need_arg(ids_file)) return 2;
        } else if (a == "--max-tokens" || a == "-n") {
            if (!need_arg(val)) return 2;
            max_tokens = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        } else if (a == "--max-ctx") {
            if (!need_arg(val)) return 2;
            opts.max_ctx = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        } else if (a == "--prefill-chunk") {
            if (!need_arg(val)) return 2;
            opts.prefill_chunk = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
            if (opts.prefill_chunk == 0u) opts.prefill_chunk = 1u;
        } else if (a == "--greedy") {
            sp.temperature = 0.0f;
            sp.min_p       = 0.0f;
            sp.top_p       = 1.0f;
            sp.top_k       = 0u;
        } else if (a == "--temperature" || a == "--temp") {
            if (!need_arg(val)) return 2;
            sp.temperature = std::strtof(val.c_str(), nullptr);
        } else if (a == "--min-p") {
            if (!need_arg(val)) return 2;
            sp.min_p = std::strtof(val.c_str(), nullptr);
        } else if (a == "--top-p") {
            if (!need_arg(val)) return 2;
            sp.top_p = std::strtof(val.c_str(), nullptr);
        } else if (a == "--top-k") {
            if (!need_arg(val)) return 2;
            sp.top_k = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        } else if (a == "--presence-penalty") {
            if (!need_arg(val)) return 2;
            sp.presence_penalty = std::strtof(val.c_str(), nullptr);
        } else if (a == "--seed") {
            if (!need_arg(val)) return 2;
            sp.seed = std::strtoull(val.c_str(), nullptr, 10);
        } else if (a == "--kv-fp8") {
            opts.kv_fp8 = 1;
        } else if (a == "--kv-bf16" || a == "--no-kv-fp8") {
            opts.kv_fp8 = 0;
        } else if (a == "--dense-mode") {
            if (!need_arg(val)) return 2;
            if (val == "auto")       opts.dense_mode = M5_DENSE_AUTO;
            else if (val == "bf16")  opts.dense_mode = M5_DENSE_BF16;
            else if (val == "fp8")   opts.dense_mode = M5_DENSE_FP8;
            else if (val == "nvfp4") opts.dense_mode = M5_DENSE_NVFP4;
            else {
                std::fprintf(stderr, "Invalid --dense-mode: %s (expected auto|bf16|fp8|nvfp4)\n", val.c_str());
                return 2;
            }
        } else if (a == "--experts-nvfp4") {
            opts.quantize_experts_nvfp4 = true;
        } else if (a == "--no-sdsa") {
            opts.disable_sdsa = true;
        } else if (a == "--no-mtp") {
            opts.use_mtp = false;
        } else if (a == "--no-mtp-adaptive") {
            opts.mtp_adaptive = false;
        } else if (a == "--no-vision") {
            opts.enable_vision = false;
        } else if (a == "--no-cuda-graph") {
            opts.use_cuda_graph = false;
        } else if (a == "--mtp-depth") {
            if (!need_arg(val)) return 2;
            const int d = std::atoi(val.c_str());
            if (d < 0 || d > (int)M5_MTP_MAX_DEPTH) {
                std::fprintf(stderr, "Invalid --mtp-depth: %d (expected 0..7)\n", d);
                return 2;
            }
            opts.use_mtp   = (d > 0);
            opts.mtp_depth = (uint32_t)d;
        } else if (a == "--steering-vec") {
            if (!need_arg(val)) return 2;
            if (opts.steering_vec_paths.size() >= sparkles::SVEC_MAX_VECTORS) {
                std::fprintf(stderr, "Error: at most %u --steering-vec files may be preloaded\n",
                             sparkles::SVEC_MAX_VECTORS);
                return 2;
            }
            opts.steering_vec_paths.push_back(val);
        } else if (a == "--steering-proj") {
            if (!need_arg(val)) return 2;
            steer_proj = std::strtof(val.c_str(), nullptr);
        } else if (a == "--steering-add") {
            if (!need_arg(val)) return 2;
            steer_add = std::strtof(val.c_str(), nullptr);
        } else if (a == "--steering-prefill") {
            steer_prefill = true;
        } else if (a == "--dump-tokens") {
            if (!need_arg(dump_tokens_path)) return 2;
        } else if (a == "--dump-logprobs") {
            if (!need_arg(dump_logprobs_path)) return 2;
        } else if (a == "--logprobs-top-k") {
            if (!need_arg(val)) return 2;
            unsigned long v = std::strtoul(val.c_str(), nullptr, 10);
            if (v < 1ul) v = 1ul;
            if (v > 64ul) v = 64ul;
            logprobs_top_k = (uint32_t)v;
        } else if (a == "--eval-positions") {
            if (!need_arg(eval_pos_csv)) return 2;
        } else if (a == "--dump-logits") {
            if (!need_arg(dump_logits_path)) return 2;
        } else if (a == "--debug-layers") {
            dump_layer_debug = true;
        } else if (a == "--bench-json") {
            if (!need_arg(bench_json_path)) return 2;
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    const bool token_id_mode = (!ids_file.empty() || !ids_str.empty());
    sparkles::M5Tokenizer tok;
    const std::string tok_src = tok_path.empty() ? model_dir : tok_path;
    const bool tok_loaded = tok.load(tok_src);

    std::vector<int32_t> prompt_ids;
    if (!ids_file.empty()) {
        prompt_ids = read_ids_file(ids_file);
        if (prompt_ids.empty()) {
            std::fprintf(stderr, "Empty or invalid --token-ids-file: %s\n", ids_file.c_str());
            return 2;
        }
    } else if (!ids_str.empty()) {
        if (!parse_ids_str(ids_str, prompt_ids) || prompt_ids.empty()) {
            std::fprintf(stderr, "Failed to parse --token-ids: %s\n", ids_str.c_str());
            return 2;
        }
    } else {
        if (!tok_loaded) {
            std::fprintf(stderr, "Failed to load Tekken/HF tokenizer from %s\n", tok_src.c_str());
            return 1;
        }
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
    }

    if (prompt_ids.empty()) {
        std::fprintf(stderr, "Prompt produced zero tokens\n");
        return 2;
    }

    /* Auto-grow max_ctx so prompt + max_tokens + headroom always fit. */
    const size_t min_ctx = prompt_ids.size() + (size_t)max_tokens + 64u;
    if (min_ctx > (size_t)opts.max_ctx) {
        opts.max_ctx = (uint32_t)min_ctx;
    }

    double load_s = 0.0;
    M5Engine* eng = m5_engine_create(model_dir.c_str(), &opts, &load_s);
    if (!eng) {
        std::fprintf(stderr, "Failed to create M5Engine from %s\n", model_dir.c_str());
        return 1;
    }
    const M5ModelConfig* cfg = m5_engine_config(eng);
    const int32_t eos_id = tok_loaded ? tok.eos_id() : 2;

    double warmup_ms = 0.0;
    if (opts.use_cuda_graph) {
        if (!m5_engine_warmup_serving_graphs(eng, &warmup_ms)) {
            std::fprintf(stderr, "[m5_engine] Warning: decode CUDA Graph warmup failed; continuing with fallback\n");
        }
    }
    if (!opts.steering_vec_paths.empty() && (steer_proj != 0.0f || steer_add != 0.0f)) {
        m5_engine_set_slot_steering(eng, 0u, 0, steer_proj, steer_add, true, steer_prefill);
    }

    std::fprintf(stderr,
                 "[m5_engine] loaded %s (H=%u, L=%u, E=%u, top_k=%u, sdsa=%u, mtp=%s, vision=%s, kv=%s, dense=%s, graph=%s %.1fms) in %.2fs (%.2f GiB GPU)\n",
                 m5_variant_name(cfg->variant), cfg->hidden_size, cfg->num_hidden_layers,
                 cfg->n_routed_experts, cfg->num_experts_per_tok, cfg->index_topk,
                 m5_engine_has_mtp(eng) ? "on" : "off",
                 m5_engine_has_vision(eng) ? "on" : "off",
                 m5_engine_is_kv_fp8(eng) ? "fp8" : "bf16",
                 m5_dense_mode_name(m5_engine_dense_mode(eng)),
                 opts.use_cuda_graph ? "on" : "off", warmup_ms,
                 load_s, m5_engine_gpu_allocated_gb(eng));

    const std::vector<uint32_t> eval_pos = parse_csv_u32(eval_pos_csv);
    int32_t next_tok = 0;

    const auto tp0 = std::chrono::steady_clock::now();
    if (!eval_pos.empty() && !dump_logits_path.empty()) {
        std::vector<float> logits((size_t)eval_pos.size() * cfg->vocab_size, 0.0f);
        if (!m5_engine_eval_logits(eng,
                                   prompt_ids.data(),
                                   (uint32_t)prompt_ids.size(),
                                   eval_pos.data(),
                                   (uint32_t)eval_pos.size(),
                                   logits.data(),
                                   &next_tok,
                                   dump_layer_debug)) {
            std::fprintf(stderr, "m5_engine_eval_logits failed\n");
            m5_engine_free(eng);
            return 1;
        }
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "Failed to open --dump-logits file %s\n", dump_logits_path.c_str());
            m5_engine_free(eng);
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(logits.data()),
                  (std::streamsize)(logits.size() * sizeof(float)));
        ofs.close();
    } else {
        m5_engine_set_debug_layers(eng, dump_layer_debug);
        M5SamplingParams prefill_sp = sp;
        prefill_sp.presence_reset = true;
        prefill_sp.counter        = 0ull;

        const uint32_t chunk_cap = std::max(1u, m5_engine_prefill_chunk_cap(eng));
        size_t offset = 0u;
        while (offset < prompt_ids.size()) {
            const uint32_t chunk = (uint32_t)std::min((size_t)chunk_cap, prompt_ids.size() - offset);
            const bool is_last = (offset + (size_t)chunk == prompt_ids.size());
            if (!m5_engine_prefill_chunk(eng, 0u, prompt_ids.data() + offset, chunk,
                                         is_last, &prefill_sp, is_last ? &next_tok : nullptr, is_last)) {
                std::fprintf(stderr, "Prefill failed at offset %zu\n", offset);
                m5_engine_set_debug_layers(eng, false);
                m5_engine_free(eng);
                return 1;
            }
            offset += (size_t)chunk;
        }
        m5_engine_set_debug_layers(eng, false);

        if (!dump_logits_path.empty()) {
            std::vector<float> logits(cfg->vocab_size, 0.0f);
            if (!m5_engine_get_logits_fp32(eng, 0u, logits.data())) {
                std::fprintf(stderr, "Failed to read first-token logits for --dump-logits\n");
                m5_engine_free(eng);
                return 1;
            }
            FILE* fp = std::fopen(dump_logits_path.c_str(), "wb");
            if (!fp) {
                std::fprintf(stderr, "Failed to open --dump-logits file %s\n", dump_logits_path.c_str());
                m5_engine_free(eng);
                return 1;
            }
            std::fwrite(logits.data(), sizeof(float), logits.size(), fp);
            std::fclose(fp);
        }
    }
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    const double prefill_s  = prefill_ms * 1e-3;

    std::vector<int32_t> generated;
    if (max_tokens > 0u) generated.push_back(next_tok);

    M5SamplingParams dec_sp = sp;
    dec_sp.presence_reset = false;
    dec_sp.counter        = 1ull;

    const auto td0 = std::chrono::steady_clock::now();
    uint32_t decode_steps = 0u;
    uint64_t spec_cycles = 0ull, drafted = 0ull, accepted = 0ull, spec_emitted = 0ull;

    while (generated.size() < max_tokens && next_tok != eos_id) {
        if (m5_engine_has_mtp(eng)) {
            int32_t step_toks[8]{};
            uint32_t cnt = 0u;
            uint64_t d = 0ull, a = 0ull;
            const uint32_t rem = max_tokens - (uint32_t)generated.size();
            if (m5_engine_spec_step_slot0(eng, next_tok, rem, true, step_toks, &cnt, &d, &a, &dec_sp) && cnt > 0u) {
                if (d > 0ull) {
                    ++spec_cycles;
                    drafted += d;
                    accepted += a;
                    spec_emitted += cnt;
                }
                for (uint32_t k = 0u; k < cnt && generated.size() < max_tokens; ++k) {
                    generated.push_back(step_toks[k]);
                    ++decode_steps;
                    dec_sp.counter += 1ull;
                    next_tok = step_toks[k];
                    if (next_tok == eos_id) break;
                }
                continue;
            }
        }
        const uint32_t slot0 = 0u;
        int32_t out_tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &slot0, &next_tok, &dec_sp, &out_tok)) {
            std::fprintf(stderr, "Decode failed at step %u\n", decode_steps);
            m5_engine_free(eng);
            return 1;
        }
        generated.push_back(out_tok);
        ++decode_steps;
        dec_sp.counter += 1ull;
        next_tok = out_tok;
    }
    m5_engine_sync_stream(eng);
    const double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const double decode_s  = decode_ms * 1e-3;

    const double gpu_gb = m5_engine_gpu_allocated_gb(eng);
    const double prefill_tok_s = (prefill_s > 0.0) ? ((double)prompt_ids.size() / prefill_s) : 0.0;
    const double decode_tok_s  = (decode_s > 0.0) ? ((double)decode_steps / decode_s) : 0.0;
    const double mtp_accept_rate = (drafted > 0ull) ? ((double)accepted / (double)drafted) : 0.0;
    const double avg_acc_cycle   = (spec_cycles > 0ull) ? ((double)spec_emitted / (double)spec_cycles) : 0.0;
    uint64_t depth_hist[8]{};
    m5_engine_mtp_depth_hist(eng, depth_hist);

    size_t cuda_free_b = 0u, cuda_total_b = 0u;
    double cuda_free_gb = 0.0, cuda_total_gb = 0.0;
    if (cudaMemGetInfo(&cuda_free_b, &cuda_total_b) == cudaSuccess) {
        cuda_free_gb  = (double)cuda_free_b  / (1024.0 * 1024.0 * 1024.0);
        cuda_total_gb = (double)cuda_total_b / (1024.0 * 1024.0 * 1024.0);
    }
    double uma_total_gb = -1.0, uma_avail_gb = -1.0;
    read_uma_meminfo_gb(uma_total_gb, uma_avail_gb);

    if (token_id_mode) {
        std::printf("load_s: %.4f\n", load_s);
        std::printf("gpu_gb: %.4f\n", gpu_gb);
        std::printf("prefill_tokens: %zu\n", prompt_ids.size());
        std::printf("prefill_ms: %.3f\n", prefill_ms);
        std::printf("decode_tokens: %u\n", decode_steps);
        std::printf("decode_ms: %.3f\n", decode_ms);
        if (m5_engine_has_mtp(eng) || drafted > 0ull) {
            std::printf("mtp_cycles: %llu\n", (unsigned long long)spec_cycles);
            std::printf("mtp_drafted: %llu\n", (unsigned long long)drafted);
            std::printf("mtp_accepted: %llu\n", (unsigned long long)accepted);
            std::printf("mtp_accept_rate: %.4f\n", mtp_accept_rate);
            std::printf("avg_accepted_per_cycle: %.3f\n", avg_acc_cycle);
            std::printf("mtp_depth_hist: k1=%llu k2=%llu k3=%llu k4=%llu k5=%llu k6=%llu k7=%llu\n",
                        (unsigned long long)depth_hist[1], (unsigned long long)depth_hist[2],
                        (unsigned long long)depth_hist[3], (unsigned long long)depth_hist[4],
                        (unsigned long long)depth_hist[5], (unsigned long long)depth_hist[6],
                        (unsigned long long)depth_hist[7]);
        }
        std::printf("generated_token_ids:");
        for (int32_t id : generated) std::printf(" %d", id);
        std::printf("\n");
    } else {
        std::printf("%s\n", tok.decode(generated, true).c_str());
    }

    std::fprintf(stderr,
                 "[m5_engine] prefill %zu tok in %.3fs (%.1f tok/s) | decode %u tok in %.3fs (%.1f tok/s)",
                 prompt_ids.size(), prefill_s, prefill_tok_s,
                 decode_steps, decode_s, decode_tok_s);
    if (drafted > 0ull) {
        std::fprintf(stderr, " | MTP accept=%llu/%llu (%.1f%%, %.2f tok/cyc, k1..7=[%llu,%llu,%llu,%llu,%llu,%llu,%llu])",
                     (unsigned long long)accepted, (unsigned long long)drafted,
                     100.0 * mtp_accept_rate, avg_acc_cycle,
                     (unsigned long long)depth_hist[1], (unsigned long long)depth_hist[2],
                     (unsigned long long)depth_hist[3], (unsigned long long)depth_hist[4],
                     (unsigned long long)depth_hist[5], (unsigned long long)depth_hist[6],
                     (unsigned long long)depth_hist[7]);
    }
    std::fprintf(stderr, "\n");

    if (!dump_tokens_path.empty()) {
        FILE* tf = std::fopen(dump_tokens_path.c_str(), "w");
        if (!tf) {
            std::fprintf(stderr, "Failed to open --dump-tokens file %s\n", dump_tokens_path.c_str());
            m5_engine_free(eng);
            return 1;
        }
        for (size_t i = 0u; i < generated.size(); ++i) {
            std::fprintf(tf, "%s%d", i ? " " : "", generated[i]);
        }
        if (!generated.empty()) std::fprintf(tf, "\n");
        std::fclose(tf);
    }

    if (!dump_logprobs_path.empty()) {
        std::vector<M5LogprobStep> lp_steps;
        if (!generated.empty()) {
            std::vector<int32_t> full_seq;
            full_seq.reserve(prompt_ids.size() + generated.size() - 1u);
            full_seq.insert(full_seq.end(), prompt_ids.begin(), prompt_ids.end());
            for (size_t i = 0u; i + 1u < generated.size(); ++i) {
                full_seq.push_back(generated[i]);
            }
            std::vector<uint32_t> lp_eval_pos(generated.size());
            const uint32_t base_pos = (uint32_t)(prompt_ids.size() - 1u);
            for (size_t i = 0u; i < generated.size(); ++i) {
                lp_eval_pos[i] = base_pos + (uint32_t)i;
            }
            std::vector<float> lp_logits((size_t)generated.size() * cfg->vocab_size, 0.0f);
            m5_engine_set_debug_layers(eng, false);
            if (!m5_engine_eval_logits(eng,
                                       full_seq.data(),
                                       (uint32_t)full_seq.size(),
                                       lp_eval_pos.data(),
                                       (uint32_t)lp_eval_pos.size(),
                                       lp_logits.data(),
                                       nullptr,
                                       false)) {
                std::fprintf(stderr, "Failed to evaluate per-step logits for --dump-logprobs\n");
                m5_engine_free(eng);
                return 1;
            }
            lp_steps.reserve(generated.size());
            for (size_t s = 0u; s < generated.size(); ++s) {
                const float* row = lp_logits.data() + s * (size_t)cfg->vocab_size;
                lp_steps.push_back(m5_compute_step_logprobs(
                    (uint32_t)s, row, cfg->vocab_size, generated[s], logprobs_top_k));
            }
        }
        std::string gen_text;
        if (tok_loaded) {
            gen_text = tok.decode(generated, /*skip_special=*/false);
        }
        if (!m5_write_logprobs_json(dump_logprobs_path.c_str(),
                                    "m5",
                                    logprobs_top_k,
                                    prompt_ids,
                                    generated,
                                    gen_text,
                                    lp_steps)) {
            std::fprintf(stderr, "Failed to write --dump-logprobs JSON to %s\n", dump_logprobs_path.c_str());
            m5_engine_free(eng);
            return 1;
        }
    }

    if (!bench_json_path.empty()) {
        std::ofstream jf(bench_json_path);
        if (!jf) {
            std::fprintf(stderr, "Failed to open --bench-json file %s\n", bench_json_path.c_str());
            m5_engine_free(eng);
            return 1;
        }
        jf << "{\n"
           << "  \"arch\": \"m5\",\n"
           << "  \"variant\": \"" << m5_variant_name(cfg->variant) << "\",\n"
           << "  \"load_s\": " << load_s << ",\n"
           << "  \"gpu_gb\": " << gpu_gb << ",\n"
           << "  \"cuda_mem_free_gb\": " << cuda_free_gb << ",\n"
           << "  \"cuda_mem_total_gb\": " << cuda_total_gb << ",\n"
           << "  \"uma_mem_available_gb\": " << uma_avail_gb << ",\n"
           << "  \"uma_mem_total_gb\": " << uma_total_gb << ",\n"
           << "  \"kv_fp8\": " << (m5_engine_is_kv_fp8(eng) ? "true" : "false") << ",\n"
           << "  \"dense_mode\": \"" << m5_dense_mode_name(m5_engine_dense_mode(eng)) << "\",\n"
           << "  \"sdsa_enabled\": " << (m5_engine_has_sdsa(eng) ? "true" : "false") << ",\n"
           << "  \"cuda_graph\": " << (opts.use_cuda_graph ? "true" : "false") << ",\n"
           << "  \"graph_warmup_ms\": " << warmup_ms << ",\n"
           << "  \"lazy_graph_captures\": " << m5_engine_lazy_graph_captures(eng) << ",\n"
           << "  \"prefill_tokens\": " << prompt_ids.size() << ",\n"
           << "  \"prefill_ms\": " << prefill_ms << ",\n"
           << "  \"prefill_tok_s\": " << prefill_tok_s << ",\n"
           << "  \"decode_tokens\": " << decode_steps << ",\n"
           << "  \"decode_ms\": " << decode_ms << ",\n"
           << "  \"decode_tok_s\": " << decode_tok_s << ",\n"
           << "  \"total_generated_tokens\": " << generated.size() << ",\n"
           << "  \"mtp_enabled\": " << (m5_engine_has_mtp(eng) ? "true" : "false") << ",\n"
           << "  \"mtp_depth\": " << m5_engine_mtp_depth(eng) << ",\n"
           << "  \"mtp_cycles\": " << spec_cycles << ",\n"
           << "  \"mtp_drafted\": " << drafted << ",\n"
           << "  \"mtp_accepted\": " << accepted << ",\n"
           << "  \"mtp_emitted\": " << spec_emitted << ",\n"
           << "  \"mtp_accept_rate\": " << mtp_accept_rate << ",\n"
           << "  \"avg_accepted_per_cycle\": " << avg_acc_cycle << ",\n"
           << "  \"mtp_depth_hist\": ["
           << depth_hist[0] << ", " << depth_hist[1] << ", " << depth_hist[2] << ", " << depth_hist[3] << ", "
           << depth_hist[4] << ", " << depth_hist[5] << ", " << depth_hist[6] << ", " << depth_hist[7] << "],\n"
           << "  \"generated_token_ids\": [";
        for (size_t i = 0u; i < generated.size(); ++i) {
            if (i) jf << ", ";
            jf << generated[i];
        }
        jf << "]\n}\n";
    }

    m5_engine_free(eng);
    return 0;
}
