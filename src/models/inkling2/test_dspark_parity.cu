/*
 * Standalone Parity + Latency Benchmark Harness for Inkling-2-Mini DSpark Drafter.
 *
 * Build directly (without touching Makefile or model.mk):
 *   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 \
 *     --ptxas-options=--warn-on-local-memory-usage \
 *     -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread" \
 *     -Isrc -I/usr/local/cuda-13.5/include \
 *     src/models/inkling2/dspark.cu src/models/inkling2/test_dspark_parity.cu \
 *     -L/usr/local/cuda-13.5/lib64 -lcublas -lpthread -o build/test_dspark_parity
 */

#include "dspark.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

using namespace inkling2;

namespace {

static bool check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "[test_dspark] CUDA error at %s: %s\n", what, cudaGetErrorString(err));
        return false;
    }
    return true;
}

/* Load a single tensor by exact key from model-00001-of-00001.safetensors into GPU memory. */
static bool load_target_tensor_bf16(
    const std::string& st_path,
    const std::string& key,
    uint64_t read_bytes_limit,
    __nv_bfloat16** d_out,
    cudaStream_t stream)
{
    int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[test_dspark] cannot open %s\n", st_path.c_str());
        return false;
    }
    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8) { ::close(fd); return false; }
    std::string hdr(hdr_len, '\0');
    if (::pread(fd, &hdr[0], hdr_len, 8) != (ssize_t)hdr_len) { ::close(fd); return false; }

    const std::string needle = "\"" + key + "\"";
    const size_t pos = hdr.find(needle);
    if (pos == std::string::npos) {
        fprintf(stderr, "[test_dspark] tensor %s not found in %s\n", key.c_str(), st_path.c_str());
        ::close(fd);
        return false;
    }
    const size_t off_key = hdr.find("\"data_offsets\"", pos);
    if (off_key == std::string::npos) { ::close(fd); return false; }
    const size_t lb = hdr.find('[', off_key);
    if (lb == std::string::npos) { ::close(fd); return false; }
    char* ep1 = nullptr;
    unsigned long long o0 = strtoull(hdr.c_str() + lb + 1, &ep1, 10);
    const char* comma = strchr(ep1, ',');
    if (!comma) { ::close(fd); return false; }
    unsigned long long o1 = strtoull(comma + 1, nullptr, 10);

    const uint64_t total_nb = (uint64_t)(o1 - o0);
    const uint64_t nb = (read_bytes_limit > 0 && read_bytes_limit < total_nb) ? read_bytes_limit : total_nb;
    const uint64_t file_off = 8ull + hdr_len + (uint64_t)o0;

    void* d_ptr = nullptr;
    if (!check_cuda(cudaMalloc(&d_ptr, nb), key.c_str())) { ::close(fd); return false; }

    /* Stream in 64 MiB chunks to keep host peak RAM tiny */
    const size_t chunk_sz = 64ull << 20;
    std::vector<uint8_t> buf(std::min<uint64_t>(nb, chunk_sz));
    uint64_t done = 0;
    while (done < nb) {
        const size_t want = (size_t)std::min<uint64_t>(buf.size(), nb - done);
        size_t got = 0;
        while (got < want) {
            ssize_t r = ::pread(fd, buf.data() + got, want - got, (off_t)(file_off + done + got));
            if (r <= 0) {
                fprintf(stderr, "[test_dspark] pread failed on %s\n", key.c_str());
                cudaFree(d_ptr);
                ::close(fd);
                return false;
            }
            got += (size_t)r;
        }
        if (!check_cuda(cudaMemcpyAsync((uint8_t*)d_ptr + done, buf.data(), want,
                                        cudaMemcpyHostToDevice, stream), "h2d target tensor") ||
            !check_cuda(cudaStreamSynchronize(stream), "sync target tensor")) {
            cudaFree(d_ptr);
            ::close(fd);
            return false;
        }
        done += want;
    }
    ::close(fd);
    *d_out = (__nv_bfloat16*)d_ptr;
    return true;
}

static bool write_bin_file(const std::string& path, const void* data, size_t bytes) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "[test_dspark] failed to open %s for write\n", path.c_str()); return false; }
    const size_t w = fwrite(data, 1, bytes, f);
    fclose(f);
    return w == bytes;
}

static bool read_bin_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[test_dspark] failed to open %s for read\n", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return false; }
    out.resize((size_t)sz);
    const size_t r = fread(out.data(), 1, (size_t)sz, f);
    fclose(f);
    return r == (size_t)sz;
}

static void fill_deterministic_taps(std::vector<uint16_t>& buf, uint32_t C, uint32_t H, uint64_t seed) {
    buf.resize((size_t)4u * C * H);
    uint64_t x = seed;
    for (size_t i = 0; i < buf.size(); ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        uint64_t r = x * 0x2545F4914F6CDD1Dull;
        /* Uniform in [-1.0, 1.0] */
        float f = ((float)((r >> 40) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
        uint32_t bits = 0;
        memcpy(&bits, &f, sizeof(float));
        buf[i] = (uint16_t)(bits >> 16);
    }
}

static const char* quant_name(DSparkQuantMode m) {
    if (m == DSPARK_QUANT_BF16)  return "bf16";
    if (m == DSPARK_QUANT_FP8)   return "fp8";
    return "nvfp4";
}

static bool parse_quant(const char* s, DSparkQuantMode& out) {
    if (strcmp(s, "bf16") == 0)  { out = DSPARK_QUANT_BF16;  return true; }
    if (strcmp(s, "fp8") == 0)   { out = DSPARK_QUANT_FP8;   return true; }
    if (strcmp(s, "nvfp4") == 0) { out = DSPARK_QUANT_NVFP4; return true; }
    return false;
}

static double bench_draft_ms(DSparkState* st, int32_t anchor, int32_t pos,
                             int warmup, int iters, cudaStream_t stream)
{
    for (int i = 0; i < warmup; ++i) {
        dspark_draft_block(st, anchor, pos, stream);
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<float> times;
    times.reserve((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        dspark_draft_block_device(st, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return (double)times[times.size() / 2];
}

static double bench_commit_ms(DSparkState* st, const __nv_bfloat16* const d_taps[4],
                              uint32_t count, int32_t start_pos,
                              int warmup, int iters, cudaStream_t stream)
{
    for (int i = 0; i < warmup; ++i) {
        dspark_commit_context_tokens(st, d_taps, count, start_pos, stream);
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<float> times;
    times.reserve((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0, stream);
        dspark_commit_context_tokens(st, d_taps, count, start_pos, stream);
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(ms);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return (double)times[times.size() / 2];
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    std::string model_dir = "models/Inkling-2-Mini";
    std::string mode      = "bench";
    std::string quant_str = "all";
    std::string input_taps_path;
    std::string output_dir;
    uint32_t ctx_len = 64u;
    int32_t  anchor  = 42;
    uint32_t max_ctx = 4096u;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--quant") == 0 && i + 1 < argc) quant_str = argv[++i];
        else if (strcmp(argv[i], "--input-taps") == 0 && i + 1 < argc) input_taps_path = argv[++i];
        else if (strcmp(argv[i], "--output-dir") == 0 && i + 1 < argc) output_dir = argv[++i];
        else if (strcmp(argv[i], "--ctx-len") == 0 && i + 1 < argc) ctx_len = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--anchor") == 0 && i + 1 < argc) anchor = (int32_t)strtol(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)strtoul(argv[++i], nullptr, 10);
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    if (!check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate")) return 1;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[test_dspark] cublasCreate failed\n");
        return 1;
    }

    const uint32_t H = 2304u;
    const uint32_t V_full = 201024u;
    const uint32_t V = 200058u;
    const std::string target_st = model_dir + "/model-00001-of-00001.safetensors";

    __nv_bfloat16* d_embed = nullptr;
    __nv_bfloat16* d_embed_norm = nullptr;
    __nv_bfloat16* d_unembed = nullptr;

    printf("[test_dspark] Loading target embed / embed_norm / unembed[:200058] from %s...\n", target_st.c_str());
    if (!load_target_tensor_bf16(target_st, "model.llm.embed.weight", (uint64_t)V_full * H * 2ull, &d_embed, stream) ||
        !load_target_tensor_bf16(target_st, "model.llm.embed_norm.weight", (uint64_t)H * 2ull, &d_embed_norm, stream) ||
        !load_target_tensor_bf16(target_st, "model.llm.unembed.weight", (uint64_t)V * H * 2ull, &d_unembed, stream)) {
        return 1;
    }

    if (mode == "dump") {
        DSparkQuantMode qm = DSPARK_QUANT_BF16;
        if (quant_str != "all" && !parse_quant(quant_str.c_str(), qm)) {
            fprintf(stderr, "[test_dspark] invalid --quant %s\n", quant_str.c_str());
            return 1;
        }
        if (output_dir.empty()) {
            fprintf(stderr, "[test_dspark] --output-dir required for --mode dump\n");
            return 1;
        }
        ::mkdir(output_dir.c_str(), 0755);

        uint64_t vram = 0;
        const uint32_t eff_max_ctx = std::max<uint32_t>(max_ctx, ctx_len + 64u);
        DSparkState* st = dspark_load(model_dir.c_str(), qm, true, eff_max_ctx,
                                      d_embed, d_embed_norm, d_unembed, cublas, stream, &vram);
        if (!st) return 1;
        printf("[test_dspark] Loaded DSpark (%s), VRAM = %.2f MiB, ctx_len = %u, anchor = %d\n",
               quant_name(qm), (double)vram / (1024.0 * 1024.0), ctx_len, anchor);

        /* Load or generate taps [4, ctx_len, H] BF16 */
        std::vector<uint8_t> taps_bytes;
        const size_t expected_taps_bytes = (size_t)4u * ctx_len * H * 2u;
        if (!input_taps_path.empty()) {
            if (!read_bin_file(input_taps_path, taps_bytes) || taps_bytes.size() != expected_taps_bytes) {
                fprintf(stderr, "[test_dspark] taps file size mismatch (got %zu, expected %zu)\n",
                        taps_bytes.size(), expected_taps_bytes);
                dspark_free(st);
                return 1;
            }
        } else {
            std::vector<uint16_t> tmp;
            fill_deterministic_taps(tmp, ctx_len, H, 0x123456789abcdef0ull);
            taps_bytes.resize(expected_taps_bytes);
            memcpy(taps_bytes.data(), tmp.data(), expected_taps_bytes);
        }

        __nv_bfloat16* d_taps_buf = nullptr;
        __nv_bfloat16* d_dbg_c = nullptr;
        if (!check_cuda(cudaMalloc(&d_taps_buf, expected_taps_bytes), "d_taps_buf") ||
            !check_cuda(cudaMalloc(&d_dbg_c, expected_taps_bytes), "d_dbg_c")) return 1;
        cudaMemcpyAsync(d_taps_buf, taps_bytes.data(), expected_taps_bytes, cudaMemcpyHostToDevice, stream);

        const __nv_bfloat16* d_taps[4] = {
            d_taps_buf + (size_t)0u * ctx_len * H,
            d_taps_buf + (size_t)1u * ctx_len * H,
            d_taps_buf + (size_t)2u * ctx_len * H,
            d_taps_buf + (size_t)3u * ctx_len * H
        };

        if (!dspark_commit_context_tokens(st, d_taps, ctx_len, 0, stream, d_dbg_c)) {
            fprintf(stderr, "[test_dspark] commit_context_tokens failed\n");
            return 1;
        }

        DSparkDebugOutputs dbg{};
        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) {
            cudaMalloc(&dbg.d_layer_out[l], (size_t)DSPARK_BLOCK_SIZE * H * 2u);
        }
        cudaMalloc(&dbg.d_final_h, (size_t)DSPARK_BLOCK_SIZE * H * 2u);
        cudaMalloc(&dbg.d_rnn_s,   (size_t)DSPARK_NUM_DRAFT * 256u * sizeof(float));
        cudaMalloc(&dbg.d_rnn_l,   (size_t)DSPARK_NUM_DRAFT * 256u * sizeof(float));
        cudaMalloc(&dbg.d_base_b,  (size_t)DSPARK_NUM_DRAFT * V * sizeof(float));
        cudaMalloc(&dbg.d_logits,  (size_t)DSPARK_NUM_DRAFT * V * sizeof(float));

        if (!dspark_draft_block_debug(st, anchor, (int32_t)ctx_len, dbg, stream)) {
            fprintf(stderr, "[test_dspark] draft_block_debug failed\n");
            return 1;
        }
        int32_t eager_draft[DSPARK_NUM_DRAFT] = {};
        dspark_copy_drafts_to_host(st, eager_draft, stream);
        cudaStreamSynchronize(stream);

        /* Verify CUDA-Graphed path produces IDENTICAL tokens */
        if (!dspark_draft_block(st, anchor, (int32_t)ctx_len, stream)) {
            fprintf(stderr, "[test_dspark] graphed draft_block failed\n");
            return 1;
        }
        int32_t graph_draft[DSPARK_NUM_DRAFT] = {};
        dspark_copy_drafts_to_host(st, graph_draft, stream);
        cudaStreamSynchronize(stream);

        int graph_match = 0;
        for (uint32_t i = 0; i < DSPARK_NUM_DRAFT; ++i) {
            if (eager_draft[i] == graph_draft[i]) ++graph_match;
        }
        printf("[test_dspark] Eager draft tokens: [%d, %d, %d, %d, %d, %d, %d]\n",
               eager_draft[0], eager_draft[1], eager_draft[2], eager_draft[3],
               eager_draft[4], eager_draft[5], eager_draft[6]);
        printf("[test_dspark] Graph vs Eager match: %d/7\n", graph_match);
        if (graph_match != 7) {
            fprintf(stderr, "[test_dspark] ERROR: CUDA Graph mismatch!\n");
            return 2;
        }

        /* Dump all tensors to output_dir */
        auto dump_dev = [&](const std::string& fname, const void* d_ptr, size_t nb) {
            std::vector<uint8_t> h(nb);
            cudaMemcpy(h.data(), d_ptr, nb, cudaMemcpyDeviceToHost);
            write_bin_file(output_dir + "/" + fname, h.data(), nb);
        };
        dump_dev("dflare_c.bf16.bin", d_dbg_c, expected_taps_bytes);
        dump_dev("f_rnn.bf16.bin", dspark_f_rnn_dev(st), (size_t)H * 2u);
        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) {
            dump_dev("layer_" + std::to_string(l) + "_out.bf16.bin", dbg.d_layer_out[l], (size_t)DSPARK_BLOCK_SIZE * H * 2u);
        }
        dump_dev("final_h.bf16.bin", dbg.d_final_h, (size_t)DSPARK_BLOCK_SIZE * H * 2u);
        dump_dev("rnn_s.f32.bin",    dbg.d_rnn_s,   (size_t)DSPARK_NUM_DRAFT * 256u * sizeof(float));
        dump_dev("rnn_l.f32.bin",    dbg.d_rnn_l,   (size_t)DSPARK_NUM_DRAFT * 256u * sizeof(float));
        dump_dev("logits.f32.bin",   dbg.d_logits,  (size_t)DSPARK_NUM_DRAFT * V * sizeof(float));
        write_bin_file(output_dir + "/draft_tokens.i32.bin", eager_draft, sizeof(eager_draft));

        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; ++l) cudaFree(dbg.d_layer_out[l]);
        cudaFree(dbg.d_final_h);
        cudaFree(dbg.d_rnn_s);
        cudaFree(dbg.d_rnn_l);
        cudaFree(dbg.d_base_b);
        cudaFree(dbg.d_logits);
        cudaFree(d_taps_buf);
        cudaFree(d_dbg_c);
        dspark_free(st);
    } else {
        /* Benchmark mode: test BF16, FP8, NVFP4 (or single requested mode) */
        std::vector<DSparkQuantMode> modes;
        if (quant_str == "all") {
            modes = {DSPARK_QUANT_BF16, DSPARK_QUANT_FP8, DSPARK_QUANT_NVFP4};
        } else {
            DSparkQuantMode qm = DSPARK_QUANT_BF16;
            if (!parse_quant(quant_str.c_str(), qm)) {
                fprintf(stderr, "[test_dspark] invalid --quant %s\n", quant_str.c_str());
                return 1;
            }
            modes.push_back(qm);
        }

        const uint32_t C_long = 2048u;
        std::vector<uint16_t> h_taps;
        fill_deterministic_taps(h_taps, C_long, H, 0xfeedfacecafebeefull);
        __nv_bfloat16* d_taps_buf = nullptr;
        if (!check_cuda(cudaMalloc(&d_taps_buf, h_taps.size() * 2u), "bench d_taps_buf")) return 1;
        cudaMemcpy(d_taps_buf, h_taps.data(), h_taps.size() * 2u, cudaMemcpyHostToDevice);

        const __nv_bfloat16* d_taps_long[4] = {
            d_taps_buf + (size_t)0u * C_long * H,
            d_taps_buf + (size_t)1u * C_long * H,
            d_taps_buf + (size_t)2u * C_long * H,
            d_taps_buf + (size_t)3u * C_long * H
        };

        printf("\n=== Inkling-2-Mini DSpark GB10 Standalone Benchmark ===\n");
        printf("%-6s | %8s | %8s | %11s | %11s | %10s | %10s | %s\n",
               "Mode", "Load(s)", "VRAM(MB)", "Draft@C=64", "Draft@C=2K", "Commit(1)", "Commit(8)", "Draft@C=64 Tokens");
        printf("-------+----------+----------+-------------+-------------+------------+------------+----------------------------------\n");

        int32_t bf16_ref_64[DSPARK_NUM_DRAFT] = {};
        int32_t bf16_ref_2k[DSPARK_NUM_DRAFT] = {};
        bool have_bf16 = false;

        for (DSparkQuantMode qm : modes) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t vram = 0;
            DSparkState* st = dspark_load(model_dir.c_str(), qm, true, std::max<uint32_t>(max_ctx, 4096u),
                                          d_embed, d_embed_norm, d_unembed, cublas, stream, &vram);
            if (!st) return 1;
            const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            /* Commit C = 64 */
            dspark_commit_context_tokens(st, d_taps_long, 64u, 0, stream);
            cudaStreamSynchronize(stream);
            const double ms_64 = bench_draft_ms(st, anchor, 64, 15, 60, stream);
            int32_t out_64[DSPARK_NUM_DRAFT] = {};
            dspark_copy_drafts_to_host(st, out_64, stream);
            cudaStreamSynchronize(stream);

            /* Benchmark commit_context_tokens(count=1) and (count=8) */
            const double ms_c1 = bench_commit_ms(st, d_taps_long, 1u, 64, 10, 50, stream);
            const double ms_c8 = bench_commit_ms(st, d_taps_long, 8u, 64, 10, 50, stream);

            /* Commit C = 2048 (ring wrap on layers 0 & 2, full cache on layer 1) */
            dspark_reset(st, stream);
            dspark_commit_context_tokens(st, d_taps_long, C_long, 0, stream);
            cudaStreamSynchronize(stream);
            const double ms_2k = bench_draft_ms(st, anchor, (int32_t)C_long, 15, 60, stream);
            int32_t out_2k[DSPARK_NUM_DRAFT] = {};
            dspark_copy_drafts_to_host(st, out_2k, stream);
            cudaStreamSynchronize(stream);

            /* Quick stochastic sanity test */
            float* d_probs = nullptr;
            cudaMalloc(&d_probs, DSPARK_NUM_DRAFT * sizeof(float));
            if (!dspark_draft_block_stochastic(st, anchor, (int32_t)C_long, 0.7f, 1.0f, 0, 12345ull, d_probs, stream)) {
                fprintf(stderr, "[test_dspark] stochastic test failed\n");
                return 1;
            }
            float h_probs[DSPARK_NUM_DRAFT] = {};
            int32_t stoch_toks[DSPARK_NUM_DRAFT] = {};
            cudaMemcpyAsync(h_probs, d_probs, sizeof(h_probs), cudaMemcpyDeviceToHost, stream);
            dspark_copy_drafts_to_host(st, stoch_toks, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_probs);
            for (uint32_t k = 0; k < DSPARK_NUM_DRAFT; ++k) {
                if (stoch_toks[k] < 0 || stoch_toks[k] >= (int32_t)V || !(h_probs[k] > 0.0f && h_probs[k] <= 1.0001f)) {
                    fprintf(stderr, "[test_dspark] invalid stochastic output slot %u: tok=%d prob=%f\n",
                            k, stoch_toks[k], h_probs[k]);
                    return 1;
                }
            }

            printf("%-6s | %7.2fs | %7.1fM | %8.3f ms | %8.3f ms | %7.3f ms | %7.3f ms | [%d,%d,%d,%d,%d,%d,%d]\n",
                   quant_name(qm), load_s, (double)vram / (1024.0 * 1024.0),
                   ms_64, ms_2k, ms_c1, ms_c8,
                   out_64[0], out_64[1], out_64[2], out_64[3], out_64[4], out_64[5], out_64[6]);

            if (qm == DSPARK_QUANT_BF16) {
                memcpy(bf16_ref_64, out_64, sizeof(out_64));
                memcpy(bf16_ref_2k, out_2k, sizeof(out_2k));
                have_bf16 = true;
            } else if (have_bf16) {
                int m64 = 0, m2k = 0;
                for (uint32_t k = 0; k < DSPARK_NUM_DRAFT; ++k) {
                    if (out_64[k] == bf16_ref_64[k]) ++m64;
                    if (out_2k[k] == bf16_ref_2k[k]) ++m2k;
                }
                printf("       -> Agreement vs BF16: C=64 %d/7, C=2048 %d/7\n", m64, m2k);
            }
            dspark_free(st);
        }
        cudaFree(d_taps_buf);
    }

    cudaFree(d_embed);
    cudaFree(d_embed_norm);
    cudaFree(d_unembed);
    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    return 0;
}
