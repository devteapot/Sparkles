#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

enum class DType { BF16, FP8, NVFP4, MXFP4 };

const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::BF16:  return "BF16";
        case DType::FP8:   return "FP8_E4M3";
        case DType::NVFP4: return "NVFP4";
        case DType::MXFP4: return "MXFP4";
    }
    return "?";
}

static size_t round_up(size_t x, size_t a) { return ((x + a - 1) / a) * a; }

// Row-major logical GEMM: Y[M, N] = X[M, K] * W[N, K]^T
// In column-major cuBLASLt (TN): D_col[N, M] = A_col[K, N]^T * B_col[K, M]
// So lt_m = N, lt_n = M, lt_k = K; opA = T, opB = N.
struct GemmResult {
    bool ok;
    double best_ms;
    double tflops;
    double eff_bw_gbs;
    int num_algos;
    cublasStatus_t status;
};

GemmResult run_cublaslt_gemm(cublasLtHandle_t handle, DType dt,
                             int M, int N, int K,
                             void* d_workspace, size_t ws_size,
                             bool rotate_weights) {
    int lt_m = N;
    int lt_n = M;
    int lt_k = K;

    cudaDataType_t a_type, b_type, c_type, d_type;
    cublasComputeType_t comp_type = CUBLAS_COMPUTE_32F;
    double elem_bytes = 2.0;
    double scale_overhead_bytes_per_elem = 0.0;

    switch (dt) {
        case DType::BF16:
            a_type = b_type = c_type = d_type = CUDA_R_16BF;
            elem_bytes = 2.0;
            break;
        case DType::FP8:
            a_type = b_type = CUDA_R_8F_E4M3;
            c_type = d_type = CUDA_R_16BF;
            elem_bytes = 1.0;
            break;
        case DType::NVFP4:
            a_type = b_type = CUDA_R_4F_E2M1;
            c_type = d_type = CUDA_R_16BF;
            elem_bytes = 0.5;
            scale_overhead_bytes_per_elem = 1.0 / 16.0; // 1B UE4M3 per 16 elems
            break;
        case DType::MXFP4:
            a_type = b_type = CUDA_R_4F_E2M1;
            c_type = d_type = CUDA_R_16BF;
            elem_bytes = 0.5;
            scale_overhead_bytes_per_elem = 1.0 / 32.0; // 1B UE8M0 per 32 elems
            break;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasStatus_t st = cublasLtMatmulDescCreate(&desc, comp_type, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return {false, 0, 0, 0, 0, st};

    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    // Sizes for A (weight: K x N col-major, opA=T), B (act: K x M col-major, opB=N), D (N x M col-major)
    size_t a_bytes = (size_t)((double)lt_k * lt_m * elem_bytes);
    size_t b_bytes = (size_t)((double)lt_k * lt_n * elem_bytes);
    size_t d_bytes = (size_t)lt_m * lt_n * 2; // BF16 output

    // Weight ring buffer for decode so weights always come from LPDDR5X DRAM (> 128 MiB > 24 MiB L2)
    int num_slots = 1;
    if (rotate_weights) {
        size_t target_ring = 160ULL << 20; // 160 MiB >> 24 MiB L2
        num_slots = (int)std::max((size_t)1, (target_ring + a_bytes - 1) / a_bytes);
        if (num_slots > 32) num_slots = 32;
    }

    // Scale tensor sizes (padded conservatively per cuBLASLt 128x4 block-scale layout rules)
    size_t sfa_bytes = 16;
    size_t sfb_bytes = 16;
    if (dt == DType::NVFP4 || dt == DType::MXFP4) {
        size_t blk = (dt == DType::NVFP4) ? 16 : 32;
        size_t k_blocks = round_up(lt_k / blk, 4);
        size_t m_pad = round_up(lt_m, 128);
        size_t n_pad = round_up(lt_n, 128);
        sfa_bytes = m_pad * k_blocks;
        sfb_bytes = n_pad * k_blocks;
    }

    // Allocate device memory
    void *d_A = nullptr, *d_B = nullptr, *d_D = nullptr;
    void *d_sfA = nullptr, *d_sfB = nullptr;
    size_t a_slot_stride = round_up(a_bytes, 256);
    size_t sfa_slot_stride = round_up(sfa_bytes, 256);

    CHECK_CUDA(cudaMalloc(&d_A, a_slot_stride * num_slots));
    CHECK_CUDA(cudaMalloc(&d_B, round_up(b_bytes, 256)));
    CHECK_CUDA(cudaMalloc(&d_D, round_up(d_bytes, 256)));
    CHECK_CUDA(cudaMemset(d_A, 0x22, a_slot_stride * num_slots));
    CHECK_CUDA(cudaMemset(d_B, 0x22, round_up(b_bytes, 256)));
    CHECK_CUDA(cudaMemset(d_D, 0, round_up(d_bytes, 256)));

    if (dt == DType::FP8) {
        CHECK_CUDA(cudaMalloc(&d_sfA, 16));
        CHECK_CUDA(cudaMalloc(&d_sfB, 16));
        float one = 1.0f;
        CHECK_CUDA(cudaMemcpy(d_sfA, &one, sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sfB, &one, sizeof(float), cudaMemcpyHostToDevice));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sfA, sizeof(d_sfA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sfB, sizeof(d_sfB));
    } else if (dt == DType::NVFP4 || dt == DType::MXFP4) {
        CHECK_CUDA(cudaMalloc(&d_sfA, sfa_slot_stride * num_slots));
        CHECK_CUDA(cudaMalloc(&d_sfB, round_up(sfb_bytes, 256)));
        int fill_val = (dt == DType::NVFP4) ? 0x38 : 0x7f; // 1.0 in UE4M3 / UE8M0
        CHECK_CUDA(cudaMemset(d_sfA, fill_val, sfa_slot_stride * num_slots));
        CHECK_CUDA(cudaMemset(d_sfB, fill_val, round_up(sfb_bytes, 256)));
        cublasLtMatmulMatrixScale_t smode = (dt == DType::NVFP4)
            ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
            : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sfA, sizeof(d_sfA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sfB, sizeof(d_sfB));
    }

    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    // opA = T -> A is (K, N) col-major, ldA = K
    // opB = N -> B is (K, M) col-major, ldB = K
    // D is (N, M) col-major, ldD = N
    cublasLtMatrixLayoutCreate(&layA, a_type, lt_k, lt_m, lt_k);
    cublasLtMatrixLayoutCreate(&layB, b_type, lt_k, lt_n, lt_k);
    cublasLtMatrixLayoutCreate(&layC, c_type, lt_m, lt_n, lt_m);
    cublasLtMatrixLayoutCreate(&layD, d_type, lt_m, lt_n, lt_m);

    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));

    const int max_algos = 16;
    cublasLtMatmulHeuristicResult_t heur[max_algos];
    int ret_algos = 0;
    st = cublasLtMatmulAlgoGetHeuristic(handle, desc, layA, layB, layC, layD, pref, max_algos, heur, &ret_algos);

    float alpha = 1.0f, beta = 0.0f;
    double best_ms = 1e18;
    int valid_algos = 0;

    if (st == CUBLAS_STATUS_SUCCESS && ret_algos > 0) {
        cudaEvent_t ev_s, ev_e;
        CHECK_CUDA(cudaEventCreate(&ev_s));
        CHECK_CUDA(cudaEventCreate(&ev_e));

        // Choose number of iterations per timing window
        int iters = (M <= 16) ? std::max(num_slots * 2, 32) : (M <= 256 ? 20 : 10);

        for (int a = 0; a < ret_algos; ++a) {
            if (heur[a].state != CUBLAS_STATUS_SUCCESS) continue;
            // Warmup & verify execution
            cublasStatus_t run_st = cublasLtMatmul(
                handle, desc, &alpha, d_A, layA, d_B, layB, &beta, d_D, layC, d_D, layD,
                &heur[a].algo, d_workspace, ws_size, 0);
            if (run_st != CUBLAS_STATUS_SUCCESS) continue;
            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) { cudaGetLastError(); continue; }
            valid_algos++;

            // 2 more warmup calls
            for (int w = 0; w < 2; ++w) {
                cublasLtMatmul(handle, desc, &alpha, d_A, layA, d_B, layB, &beta, d_D, layC, d_D, layD,
                               &heur[a].algo, d_workspace, ws_size, 0);
            }
            CHECK_CUDA(cudaDeviceSynchronize());

            CHECK_CUDA(cudaEventRecord(ev_s));
            for (int it = 0; it < iters; ++it) {
                int slot = it % num_slots;
                const void* cur_A = (const char*)d_A + slot * a_slot_stride;
                if (dt == DType::NVFP4 || dt == DType::MXFP4) {
                    const void* cur_sfA = (const char*)d_sfA + slot * sfa_slot_stride;
                    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &cur_sfA, sizeof(cur_sfA));
                }
                cublasLtMatmul(handle, desc, &alpha, cur_A, layA, d_B, layB, &beta, d_D, layC, d_D, layD,
                               &heur[a].algo, d_workspace, ws_size, 0);
            }
            CHECK_CUDA(cudaEventRecord(ev_e));
            CHECK_CUDA(cudaEventSynchronize(ev_e));
            float ms = 0;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev_s, ev_e));
            double avg_ms = ms / (double)iters;
            if (avg_ms < best_ms) best_ms = avg_ms;
        }
        cudaEventDestroy(ev_s);
        cudaEventDestroy(ev_e);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatrixLayoutDestroy(layD);
    cublasLtMatmulDescDestroy(desc);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_D);
    if (d_sfA) cudaFree(d_sfA);
    if (d_sfB) cudaFree(d_sfB);

    if (valid_algos == 0) return {false, 0, 0, 0, ret_algos, st};

    double flops = 2.0 * (double)M * (double)N * (double)K;
    double tflops = (flops / (best_ms * 1e-3)) / 1e12;
    // Total logical bytes read/written (W + W_scales + X + X_scales + Y)
    double total_bytes = (double)N * K * (elem_bytes + scale_overhead_bytes_per_elem)
                       + (double)M * K * (elem_bytes + scale_overhead_bytes_per_elem)
                       + (double)M * N * 2.0;
    double eff_bw = (total_bytes / (best_ms * 1e-3)) / 1e9;
    return {true, best_ms, tflops, eff_bw, valid_algos, CUBLAS_STATUS_SUCCESS};
}

int main() {
    cublasLtHandle_t handle;
    cublasLtCreate(&handle);

    size_t ws_size = 64ULL << 20; // 64 MiB workspace
    void* d_ws = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ws, ws_size));

    printf("=== cuBLASLt 13.1 GEMM Benchmark on NVIDIA GB10 (SM 121) ===\n");
    printf("Note: Decode shapes (M<=16) rotate weights over >=160 MiB ring buffer to ensure cold-L2 DRAM reads.\n\n");

    struct Shape { int M, N, K; bool rotate; const char* tag; };
    std::vector<Shape> shapes = {
        // Decode-like (cold-L2 DRAM-bound, N=4096, K=4096)
        {1,    4096, 4096, true,  "decode-4k"},
        {4,    4096, 4096, true,  "decode-4k"},
        {8,    4096, 4096, true,  "decode-4k"},
        {16,   4096, 4096, true,  "decode-4k"},
        {32,   4096, 4096, true,  "decode-4k"},
        {64,   4096, 4096, true,  "decode-4k"},
        // Decode-like FFN shape (N=14336, K=4096)
        {1,   14336, 4096, true,  "decode-ffn"},
        {16,  14336, 4096, true,  "decode-ffn"},
        // Prefill-like (cold-L2 for M=256/1024 realistic multi-layer prefill, N=4096, K=4096)
        {256,  4096, 4096, true,  "prefill-cold"},
        {256,  4096, 4096, false, "prefill-warm"},
        {1024, 4096, 4096, true,  "prefill-cold"},
        {4096, 4096, 4096, false, "prefill-4k"},
        // Large peak-saturation prefill
        {4096, 8192, 8192, false, "prefill-peak"},
    };

    std::vector<DType> dtypes = {DType::BF16, DType::FP8, DType::NVFP4, DType::MXFP4};

    printf("%-12s | %-9s | %5s x %5s x %5s | %8s | %9s | %9s | %5s\n",
           "Tag", "DType", "M", "N", "K", "Time(ms)", "TFLOPS", "Eff GB/s", "Algos");
    printf("------------------------------------------------------------------------------------\n");

    for (const auto& s : shapes) {
        for (DType dt : dtypes) {
            auto r = run_cublaslt_gemm(handle, dt, s.M, s.N, s.K, d_ws, ws_size, s.rotate);
            if (r.ok) {
                printf("%-12s | %-9s | %5d x %5d x %5d | %8.4f | %9.2f | %9.2f | %5d\n",
                       s.tag, dtype_name(dt), s.M, s.N, s.K, r.best_ms, r.tflops, r.eff_bw_gbs, r.num_algos);
            } else {
                printf("%-12s | %-9s | %5d x %5d x %5d | UNSUPPORTED (status=%d, ret=%d)\n",
                       s.tag, dtype_name(dt), s.M, s.N, s.K, (int)r.status, r.num_algos);
            }
        }
        printf("------------------------------------------------------------------------------------\n");
    }

    cudaFree(d_ws);
    cublasLtDestroy(handle);
    return 0;
}
