/*
 * CLI frontend for the standalone Qwen/Qwen4-35B-A3B GB10 inference engine.
 */

#include "qwen4_config.h"
#include "qwen4_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s --model <path.q4gb10> [options]\n"
        "Options:\n"
        "  --model <path>           Path to Q4GB10 v1 model file (required)\n"
        "  --ple-dir <dir>          HF safetensors directory for external PLE shards\n"
        "  --ple-host-mapped        Map PLE table via cudaHostAllocMapped instead of cudaMalloc\n"
        "  --ple-fp8                Quantize resident PLE table on-GPU to FP8 E4M3 + FP16 row scales (-20 GiB RAM)\n"
        "  --kv-fp8                 Store QSA K/V cache in FP8 E4M3 + per-head scales (2x smaller KV cache & faster QSA)\n"
        "  --indexer-fp8            Store QSA indexer block-key pool in FP8 E4M3 + per-block scales (2x smaller/faster)\n"
        "  --token-ids <csv>        Comma/space-separated input token IDs\n"
        "  --token-ids-file <path>  File containing input token IDs\n"
        "  --max-tokens <N>         Maximum new tokens to generate (default: 64)\n"
        "  --greedy                 Greedy argmax decoding (default)\n"
        "  --temp <float>           Sampling temperature (0 = greedy)\n"
        "  --top-p <float>          Top-p nucleus sampling threshold (default: 1.0)\n"
        "  --seed <uint64>          RNG seed (default: 42)\n"
        "  --mtp <0..3>             MTP speculative draft depth (default: 0)\n"
        "  --draft-vocab <N>        Limit MTP draft lm_head to first N vocab rows (0=full)\n"
        "  --no-graph               Disable CUDA Graph capture (run eager)\n"
        "  --max-ctx <N>            Maximum context length (default: 4096)\n"
        "  --prefill-chunk <N>      Prefill chunk size (default: 1024)\n"
        "  --prefill-mode <0|1|2>   Prefill GEMM mode: 0=native FP8+NVFP4, 1=FP8+W4A8, 2=BF16 (default: 1)\n"
        "  --eval-positions <csv>   Zero-based prompt positions for teacher-forced --dump-logits\n"
        "  --dump-logits <path>     Dump FP32 logits (eval-positions, or last prefill token)\n"
        "  --dump-all-logits        Also append FP32 logits for every committed decode step\n"
        "  --dump-tokens <path>     Write generated token IDs to file\n"
        "  --bench-json <path>      Write benchmark metrics and generated_token_ids JSON\n"
        "  --debug-probes <csv>     Print intermediate 7-point layer probe stats to stderr\n"
        "  --bench                  Print machine-parseable key: value summary\n",
        prog);
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string ple_dir;
    std::string token_ids_str;
    std::string token_ids_file;
    std::string eval_positions_str;
    std::string dump_logits_path;
    std::string dump_tokens_path;
    std::string bench_json_path;
    uint32_t max_tokens = 64;
    bool dump_all_logits = false;
    bool bench = false;
    bool prefill_chunk_explicit = false;

    Qwen4RuntimeOptions opts;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing argument for %s\n", flag);
                exit(1);
            }
            return argv[++i];
        };
        if (strcmp(a, "--model") == 0) {
            model_path = need(a);
        } else if (strcmp(a, "--ple-dir") == 0) {
            ple_dir = need(a);
        } else if (strcmp(a, "--ple-host-mapped") == 0) {
            opts.ple_host_mapped = true;
        } else if (strcmp(a, "--ple-fp8") == 0) {
            opts.ple_fp8 = true;
        } else if (strcmp(a, "--kv-fp8") == 0) {
            opts.kv_fp8 = true;
        } else if (strcmp(a, "--indexer-fp8") == 0) {
            opts.indexer_fp8 = true;
        } else if (strcmp(a, "--token-ids") == 0) {
            token_ids_str = need(a);
        } else if (strcmp(a, "--token-ids-file") == 0) {
            token_ids_file = need(a);
        } else if (strcmp(a, "--max-tokens") == 0) {
            max_tokens = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--greedy") == 0) {
            opts.greedy = true;
            opts.temperature = 0.0f;
        } else if (strcmp(a, "--temp") == 0) {
            opts.temperature = strtof(need(a), nullptr);
            opts.greedy = (opts.temperature <= 0.0f);
        } else if (strcmp(a, "--top-p") == 0) {
            opts.top_p = strtof(need(a), nullptr);
        } else if (strcmp(a, "--seed") == 0) {
            opts.seed = strtoull(need(a), nullptr, 10);
        } else if (strcmp(a, "--mtp") == 0) {
            opts.mtp_depth = (uint32_t)strtoul(need(a), nullptr, 10);
            if (opts.mtp_depth > 3u) {
                fprintf(stderr, "--mtp must be in 0..3\n");
                return 1;
            }
        } else if (strcmp(a, "--draft-vocab") == 0) {
            opts.draft_vocab = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--no-graph") == 0) {
            opts.use_cuda_graph = false;
        } else if (strcmp(a, "--max-ctx") == 0) {
            opts.max_ctx = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--prefill-chunk") == 0) {
            opts.prefill_chunk = (uint32_t)strtoul(need(a), nullptr, 10);
            prefill_chunk_explicit = true;
        } else if (strcmp(a, "--prefill-mode") == 0) {
            opts.prefill_mode = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--eval-positions") == 0) {
            eval_positions_str = need(a);
        } else if (strcmp(a, "--dump-logits") == 0) {
            dump_logits_path = need(a);
        } else if (strcmp(a, "--dump-all-logits") == 0) {
            dump_all_logits = true;
        } else if (strcmp(a, "--dump-tokens") == 0) {
            dump_tokens_path = need(a);
        } else if (strcmp(a, "--bench-json") == 0) {
            bench_json_path = need(a);
        } else if (strcmp(a, "--bench") == 0) {
            bench = true;
        } else if (strcmp(a, "--debug-probes") == 0) {
            std::vector<int32_t> tmp_p;
            if (!qwen4_parse_token_ids_str(need(a), tmp_p)) {
                fprintf(stderr, "Failed to parse --debug-probes\n");
                return 1;
            }
            for (int32_t p : tmp_p) {
                if (p >= 0) opts.debug_probe_positions.push_back((uint32_t)p);
            }
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", a);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        fprintf(stderr, "Error: --model is required\n");
        print_usage(argv[0]);
        return 1;
    }

    std::vector<int32_t> prompt_tokens;
    if (!token_ids_file.empty()) {
        if (!qwen4_load_token_ids_file(token_ids_file.c_str(), prompt_tokens)) {
            fprintf(stderr, "Failed to read token IDs from %s\n", token_ids_file.c_str());
            return 1;
        }
    } else if (!token_ids_str.empty()) {
        if (!qwen4_parse_token_ids_str(token_ids_str, prompt_tokens)) {
            fprintf(stderr, "Failed to parse --token-ids '%s'\n", token_ids_str.c_str());
            return 1;
        }
    } else {
        fprintf(stderr, "Error: specify --token-ids or --token-ids-file\n");
        return 1;
    }

    std::vector<uint32_t> eval_positions;
    if (!eval_positions_str.empty()) {
        std::vector<int32_t> parsed;
        if (!qwen4_parse_token_ids_str(eval_positions_str, parsed)) {
            fprintf(stderr, "Failed to parse --eval-positions '%s'\n", eval_positions_str.c_str());
            return 1;
        }
        eval_positions.reserve(parsed.size());
        for (int32_t p : parsed) {
            if (p < 0 || (size_t)p >= prompt_tokens.size()) {
                fprintf(stderr, "Error: --eval-positions value %d out of range [0, %zu)\n",
                        p, prompt_tokens.size());
                return 1;
            }
            eval_positions.push_back((uint32_t)p);
        }
    }

    if (prompt_tokens.size() + max_tokens > opts.max_ctx) {
        opts.max_ctx = (uint32_t)(prompt_tokens.size() + max_tokens + 64u);
    }
    if (!prefill_chunk_explicit) {
        if (prompt_tokens.size() >= 3072u) {
            opts.prefill_chunk = (opts.max_ctx > 131072u) ? 2048u : 4096u;
        } else if (prompt_tokens.size() > 1024u) {
            opts.prefill_chunk = 2048u;
        }
    }

    double load_s = 0.0;
    Qwen4Engine* eng = qwen4_engine_load(
        model_path.c_str(),
        ple_dir.empty() ? nullptr : ple_dir.c_str(),
        opts,
        &load_s);
    if (!eng) {
        fprintf(stderr, "Failed to load model %s\n", model_path.c_str());
        return 1;
    }

    std::vector<int32_t> output_tokens;
    Qwen4BenchStats stats{};
    stats.load_s = load_s;

    bool ok = qwen4_engine_generate(
        eng,
        prompt_tokens,
        max_tokens,
        output_tokens,
        &stats,
        dump_logits_path.empty() ? nullptr : dump_logits_path.c_str(),
        dump_all_logits,
        eval_positions.empty() ? nullptr : &eval_positions);

    if (!ok) {
        fprintf(stderr, "Generation failed\n");
        qwen4_engine_free(eng);
        return 1;
    }

    const double prefill_tok_s = stats.prefill_ms > 0.0 ? (1000.0 * stats.prefill_tokens / stats.prefill_ms) : 0.0;
    const double decode_tok_s  = stats.decode_ms > 0.0 ? (1000.0 * stats.decode_tokens / stats.decode_ms) : 0.0;
    const double mtp_accept    = stats.mtp_drafted > 0 ? ((double)stats.mtp_accepted / (double)stats.mtp_drafted) : 0.0;
    const double mtp_per_cycle = stats.mtp_cycles > 0 ? ((double)stats.mtp_accepted / (double)stats.mtp_cycles) : 0.0;

    if (!dump_tokens_path.empty()) {
        FILE* tf = fopen(dump_tokens_path.c_str(), "w");
        if (!tf) {
            fprintf(stderr, "Failed to open --dump-tokens file %s\n", dump_tokens_path.c_str());
            qwen4_engine_free(eng);
            return 1;
        }
        for (size_t i = 0; i < output_tokens.size(); ++i) {
            fprintf(tf, "%s%d", i ? " " : "", output_tokens[i]);
        }
        if (!output_tokens.empty()) fprintf(tf, "\n");
        fclose(tf);
    }

    if (!bench_json_path.empty()) {
        FILE* jf = fopen(bench_json_path.c_str(), "w");
        if (!jf) {
            fprintf(stderr, "Failed to open --bench-json file %s\n", bench_json_path.c_str());
            qwen4_engine_free(eng);
            return 1;
        }
        fprintf(jf, "{\n");
        fprintf(jf, "  \"load_s\": %.6f,\n", stats.load_s);
        fprintf(jf, "  \"graph_capture_ms\": %.3f,\n", stats.graph_capture_ms);
        fprintf(jf, "  \"prefill_tokens\": %u,\n", stats.prefill_tokens);
        fprintf(jf, "  \"prefill_ms\": %.3f,\n", stats.prefill_ms);
        fprintf(jf, "  \"prefill_tok_s\": %.3f,\n", prefill_tok_s);
        fprintf(jf, "  \"decode_tokens\": %u,\n", stats.decode_tokens);
        fprintf(jf, "  \"decode_ms\": %.3f,\n", stats.decode_ms);
        fprintf(jf, "  \"decode_tok_s\": %.3f,\n", decode_tok_s);
        fprintf(jf, "  \"c1_tok_s\": %.3f,\n", decode_tok_s);
        fprintf(jf, "  \"mtp_drafted\": %llu,\n", (unsigned long long)stats.mtp_drafted);
        fprintf(jf, "  \"mtp_accepted\": %llu,\n", (unsigned long long)stats.mtp_accepted);
        fprintf(jf, "  \"mtp_cycles\": %llu,\n", (unsigned long long)stats.mtp_cycles);
        fprintf(jf, "  \"mtp_accept_rate\": %.4f,\n", mtp_accept);
        if (stats.mtp_cycles > 0) {
            fprintf(jf, "  \"mtp_accepted_per_cycle\": %.4f,\n", mtp_per_cycle);
        }
        fprintf(jf, "  \"peak_gpu_gb\": %.3f,\n", stats.peak_gpu_gb);
        fprintf(jf, "  \"generated_token_ids\": [");
        for (size_t i = 0; i < output_tokens.size(); ++i) {
            fprintf(jf, "%s%d", i ? ", " : "", output_tokens[i]);
        }
        fprintf(jf, "]\n}\n");
        fclose(jf);
    }

    if (bench) {
        printf("load_s: %.4f\n", stats.load_s);
        printf("graph_capture_ms: %.3f\n", stats.graph_capture_ms);
        printf("prefill_tokens: %u\n", stats.prefill_tokens);
        printf("prefill_ms: %.3f\n", stats.prefill_ms);
        printf("prefill_tok_s: %.2f\n", prefill_tok_s);
        printf("decode_tokens: %u\n", stats.decode_tokens);
        printf("decode_ms: %.3f\n", stats.decode_ms);
        printf("decode_tok_s: %.2f\n", decode_tok_s);
        printf("mtp_accept_rate: %.4f\n", mtp_accept);
        if (stats.mtp_cycles > 0) {
            printf("mtp_accepted_per_cycle: %.4f\n", mtp_per_cycle);
        }
        printf("peak_gpu_gb: %.3f\n", stats.peak_gpu_gb);
        printf("generated_token_ids:");
        for (int32_t id : output_tokens) printf(" %d", id);
        printf("\n");
    } else if (bench_json_path.empty()) {
        printf("%s\n", qwen4_format_token_ids(output_tokens).c_str());
    }

    qwen4_engine_free(eng);
    return 0;
}
