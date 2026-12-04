#include <cuda_runtime.h>
#include <cublasLt.h>
#include <nvml.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

__global__ void stream_read_cs(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                               size_t n_vec, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        size_t i = tid;
        for (; i + 3 * stride < n_vec; i += 4 * stride) {
            uint32_t x0,y0,z0,w0, x1,y1,z1,w1, x2,y2,z2,w2, x3,y3,z3,w3;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0),"=r"(y0),"=r"(z0),"=r"(w0) : "l"(src + i));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x1),"=r"(y1),"=r"(z1),"=r"(w1) : "l"(src + i + stride));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x2),"=r"(y2),"=r"(z2),"=r"(w2) : "l"(src + i + 2*stride));
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x3),"=r"(y3),"=r"(z3),"=r"(w3) : "l"(src + i + 3*stride));
            acc ^= (x0^y0^z0^w0) ^ (x1^y1^z1^w1) ^ (x2^y2^z2^w2) ^ (x3^y3^z3^w3);
        }
        for (; i < n_vec; i += stride) {
            uint32_t x0,y0,z0,w0;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0),"=r"(y0),"=r"(z0),"=r"(w0) : "l"(src + i));
            acc ^= (x0^y0^z0^w0);
        }
    }
    if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

using Clock = std::chrono::steady_clock;

struct Telemetry {
    unsigned int sm_mhz = 0;
    unsigned int gr_mhz = 0;
    unsigned int temp_c = 0;
    double power_w = 0.0;
    unsigned long long throttle_mask = 0;
};

static Telemetry sample_nvml(nvmlDevice_t dev) {
    Telemetry t;
    nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &t.sm_mhz);
    nvmlDeviceGetClockInfo(dev, NVML_CLOCK_GRAPHICS, &t.gr_mhz);
    nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &t.temp_c);
    unsigned int mw = 0;
    if (nvmlDeviceGetPowerUsage(dev, &mw) == NVML_SUCCESS) t.power_w = mw / 1000.0;
    nvmlDeviceGetCurrentClocksEventReasons(dev, &t.throttle_mask);
    return t;
}

static void print_throttle_reasons(unsigned long long m) {
    if (m == 0) { printf("None"); return; }
    bool first = true;
    auto add = [&](unsigned long long bit, const char* name) {
        if (m & bit) { if (!first) printf("|"); printf("%s", name); first = false; }
    };
    add(nvmlClocksEventReasonGpuIdle, "Idle");
    add(nvmlClocksEventReasonApplicationsClocksSetting, "AppClk");
    add(nvmlClocksEventReasonSwPowerCap, "SwPwrCap");
    add(nvmlClocksEventReasonSyncBoost, "SyncBoost");
    add(nvmlClocksEventReasonSwThermalSlowdown, "SwTherm");
    add(0x0000000000000008ULL, "HwSlowdown");
    add(0x0000000000000040ULL, "HwTherm");
    add(0x0000000000000080ULL, "HwPwrBrake");
    if (first) printf("0x%llx", m);
}

int main() {
    nvmlInit_v2();
    nvmlDevice_t nvdev;
    nvmlDeviceGetHandleByIndex_v2(0, &nvdev);

    Telemetry idle = sample_nvml(nvdev);
    printf("Idle Baseline: SM=%u MHz | Temp=%u C | Power=%.2f W | Throttle=",
           idle.sm_mhz, idle.temp_c, idle.power_w);
    print_throttle_reasons(idle.throttle_mask);
    printf("\n\n");

    cudaDeviceProp p;
    CHECK_CUDA(cudaGetDeviceProperties(&p, 0));
    int blocks = p.multiProcessorCount * 4;
    int threads = 256;

    // -------------------------------------------------------------------------
    // Phase 1: 16 seconds sustained streaming memory read (decode-like)
    // -------------------------------------------------------------------------
    printf("=== PHASE 1: Sustained Streaming Read (512 MiB cudaMalloc, 16s) ===\n");
    {
        size_t sz = 512ULL << 20;
        uint4* d_buf = nullptr; uint32_t* d_sink = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, sz));
        CHECK_CUDA(cudaMalloc(&d_sink, blocks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_buf, 0x55, sz));
        CHECK_CUDA(cudaDeviceSynchronize());

        auto t_start = Clock::now();
        for (int win = 0; win < 8; ++win) {
            auto w0 = Clock::now();
            int launches = 0;
            Telemetry mid{};
            bool sampled = false;
            while (std::chrono::duration<double>(Clock::now() - w0).count() < 2.0) {
                stream_read_cs<<<blocks, threads>>>(d_buf, d_sink, sz / 16, 4);
                launches++;
                if (!sampled && std::chrono::duration<double>(Clock::now() - w0).count() >= 1.0) {
                    mid = sample_nvml(nvdev); // sample WHILE GPU is actively executing!
                    sampled = true;
                }
                if (launches % 8 == 0) CHECK_CUDA(cudaDeviceSynchronize());
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            double dt = std::chrono::duration<double>(Clock::now() - w0).count();
            double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
            double gbs = ((double)launches * 4.0 * sz / dt) / 1e9;
            printf("  t=%4.1fs | BW=%6.2f GB/s | SM=%4u MHz | Temp=%2u C | Pwr=%5.2f W | Throttle=",
                   elapsed, gbs, mid.sm_mhz, mid.temp_c, mid.power_w);
            print_throttle_reasons(mid.throttle_mask);
            printf("\n");
            fflush(stdout);
        }
        cudaFree(d_buf); cudaFree(d_sink);
    }

    // -------------------------------------------------------------------------
    // Phase 2: 20 seconds sustained NVFP4 4096^3 GEMM (prefill-like heavy compute)
    // -------------------------------------------------------------------------
    printf("\n=== PHASE 2: Sustained NVFP4 4096^3 GEMM (cuBLASLt, 20s) ===\n");
    {
        cublasLtHandle_t handle;
        cublasLtCreate(&handle);
        int M = 4096, N = 4096, K = 4096;
        size_t ws_size = 64ULL << 20;
        void *d_A, *d_B, *d_D, *d_sfA, *d_sfB, *d_ws;
        CHECK_CUDA(cudaMalloc(&d_A, (size_t)K * N / 2));
        CHECK_CUDA(cudaMalloc(&d_B, (size_t)K * M / 2));
        CHECK_CUDA(cudaMalloc(&d_D, (size_t)N * M * 2));
        CHECK_CUDA(cudaMalloc(&d_sfA, (size_t)N * (K / 16)));
        CHECK_CUDA(cudaMalloc(&d_sfB, (size_t)M * (K / 16)));
        CHECK_CUDA(cudaMalloc(&d_ws, ws_size));
        CHECK_CUDA(cudaMemset(d_A, 0x22, (size_t)K * N / 2));
        CHECK_CUDA(cudaMemset(d_B, 0x22, (size_t)K * M / 2));
        CHECK_CUDA(cudaMemset(d_sfA, 0x38, (size_t)N * (K / 16)));
        CHECK_CUDA(cudaMemset(d_sfB, 0x38, (size_t)M * (K / 16)));

        cublasLtMatmulDesc_t desc;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sfA, sizeof(d_sfA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sfB, sizeof(d_sfB));

        cublasLtMatrixLayout_t lA, lB, lC, lD;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, K, N, K);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, K, M, K);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF, N, M, N);
        cublasLtMatrixLayoutCreate(&lD, CUDA_R_16BF, N, M, N);
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size));

        cublasLtMatmulHeuristicResult_t heur[8];
        int ret = 0;
        cublasLtMatmulAlgoGetHeuristic(handle, desc, lA, lB, lC, lD, pref, 8, heur, &ret);
        float alpha = 1.0f, beta = 0.0f;
        int best_idx = 0; double best_ms = 1e9;
        cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
        for (int i = 0; i < ret; ++i) {
            cublasLtMatmul(handle, desc, &alpha, d_A, lA, d_B, lB, &beta, d_D, lC, d_D, lD, &heur[i].algo, d_ws, ws_size, 0);
            cudaDeviceSynchronize();
            cudaEventRecord(s);
            for (int k = 0; k < 5; ++k)
                cublasLtMatmul(handle, desc, &alpha, d_A, lA, d_B, lB, &beta, d_D, lC, d_D, lD, &heur[i].algo, d_ws, ws_size, 0);
            cudaEventRecord(e); cudaEventSynchronize(e);
            float ms = 0; cudaEventElapsedTime(&ms, s, e);
            if (ms < best_ms) { best_ms = ms; best_idx = i; }
        }
        cudaEventDestroy(s); cudaEventDestroy(e);

        double flops_per_gemm = 2.0 * (double)M * N * K;
        auto t_start = Clock::now();
        for (int win = 0; win < 10; ++win) {
            auto w0 = Clock::now();
            int launches = 0;
            Telemetry mid{};
            bool sampled = false;
            while (std::chrono::duration<double>(Clock::now() - w0).count() < 2.0) {
                for (int b = 0; b < 100; ++b) {
                    cublasLtMatmul(handle, desc, &alpha, d_A, lA, d_B, lB, &beta, d_D, lC, d_D, lD,
                                   &heur[best_idx].algo, d_ws, ws_size, 0);
                }
                launches += 100;
                if (!sampled && std::chrono::duration<double>(Clock::now() - w0).count() >= 1.0) {
                    mid = sample_nvml(nvdev); // sample WHILE GPU is actively executing!
                    sampled = true;
                }
                CHECK_CUDA(cudaDeviceSynchronize());
            }
            double dt = std::chrono::duration<double>(Clock::now() - w0).count();
            double elapsed = std::chrono::duration<double>(Clock::now() - t_start).count();
            double tflops = ((double)launches * flops_per_gemm / dt) / 1e12;
            printf("  t=%4.1fs | NVFP4=%6.2f TFLOPS | SM=%4u MHz | Temp=%2u C | Pwr=%5.2f W | Throttle=",
                   elapsed, tflops, mid.sm_mhz, mid.temp_c, mid.power_w);
            print_throttle_reasons(mid.throttle_mask);
            printf("\n");
            fflush(stdout);
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatrixLayoutDestroy(lC); cublasLtMatrixLayoutDestroy(lD);
        cublasLtMatmulDescDestroy(desc);
        cublasLtDestroy(handle);
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_D);
        cudaFree(d_sfA); cudaFree(d_sfB); cudaFree(d_ws);
    }

    nvmlShutdown();
    return 0;
}
