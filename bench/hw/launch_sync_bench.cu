#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <atomic>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

__global__ void empty_kernel() {}

__global__ void tiny_work_kernel(uint32_t* dst, uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

__global__ void signal_host_kernel(volatile uint32_t* host_flag, uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *host_flag = val;
        __threadfence_system();
    }
}

using Clock = std::chrono::high_resolution_clock;

static double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    uint32_t* d_val = nullptr;
    CHECK_CUDA(cudaMalloc(&d_val, sizeof(uint32_t)));

    // Warmup GPU
    for (int i = 0; i < 50; ++i) empty_kernel<<<1, 1, 0, stream>>>();
    CHECK_CUDA(cudaStreamSynchronize(stream));

    printf("=== Kernel Launch, CUDA Graph Replay & Sync Latency on NVIDIA GB10 ===\n\n");

    // -------------------------------------------------------------------------
    // 1. Standard Stream Launch Overhead (N = 1000 sequential empty & tiny kernels)
    // -------------------------------------------------------------------------
    {
        const int N = 1000;
        cudaEvent_t ev_s, ev_e;
        CHECK_CUDA(cudaEventCreate(&ev_s));
        CHECK_CUDA(cudaEventCreate(&ev_e));

        std::vector<double> cpu_enq_us, gpu_per_us, wall_per_us;
        for (int r = 0; r < 11; ++r) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaEventRecord(ev_s, stream));
            auto t0 = Clock::now();
            for (int i = 0; i < N; ++i) {
                empty_kernel<<<1, 1, 0, stream>>>();
            }
            double enq = us_since(t0);
            CHECK_CUDA(cudaEventRecord(ev_e, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            double wall = us_since(t0);
            float gpu_ms = 0;
            CHECK_CUDA(cudaEventElapsedTime(&gpu_ms, ev_s, ev_e));
            cpu_enq_us.push_back(enq / N);
            gpu_per_us.push_back((gpu_ms * 1000.0) / N);
            wall_per_us.push_back(wall / N);
        }
        printf("Standard Stream (N=1000 empty kernels):\n");
        printf("  CPU async enqueue time : %6.2f us / kernel\n", median(cpu_enq_us));
        printf("  GPU back-to-back gap   : %6.2f us / kernel\n", median(gpu_per_us));
        printf("  End-to-end wall time   : %6.2f us / kernel (%.3f ms for 1000)\n", median(wall_per_us), median(wall_per_us));

        // Tiny work kernel (48 blocks, 256 threads)
        std::vector<double> gpu_tiny_us, wall_tiny_us;
        for (int r = 0; r < 11; ++r) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaEventRecord(ev_s, stream));
            auto t0 = Clock::now();
            for (int i = 0; i < N; ++i) {
                tiny_work_kernel<<<48, 256, 0, stream>>>(d_val, (uint32_t)i);
            }
            CHECK_CUDA(cudaEventRecord(ev_e, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            double wall = us_since(t0);
            float gpu_ms = 0;
            CHECK_CUDA(cudaEventElapsedTime(&gpu_ms, ev_s, ev_e));
            gpu_tiny_us.push_back((gpu_ms * 1000.0) / N);
            wall_tiny_us.push_back(wall / N);
        }
        printf("Standard Stream (N=1000 tiny work kernels, grid=48, block=256):\n");
        printf("  GPU back-to-back gap   : %6.2f us / kernel\n", median(gpu_tiny_us));
        printf("  End-to-end wall time   : %6.2f us / kernel\n\n", median(wall_tiny_us));

        cudaEventDestroy(ev_s);
        cudaEventDestroy(ev_e);
    }

    // -------------------------------------------------------------------------
    // 2. CUDA Graph Replay Overhead (N = 100 and N = 400 sequential kernels)
    // -------------------------------------------------------------------------
    for (int N : {100, 400}) {
        cudaGraph_t graph;
        cudaGraphExec_t graphExec;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < N; ++i) {
            empty_kernel<<<1, 1, 0, stream>>>();
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&graphExec, graph, 0));

        // Warmup graph
        for (int w = 0; w < 10; ++w) {
            CHECK_CUDA(cudaGraphLaunch(graphExec, stream));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaEvent_t ev_s, ev_e;
        CHECK_CUDA(cudaEventCreate(&ev_s));
        CHECK_CUDA(cudaEventCreate(&ev_e));

        std::vector<double> launch_enq_us, gpu_total_us, wall_total_us;
        for (int r = 0; r < 21; ++r) {
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaEventRecord(ev_s, stream));
            auto t0 = Clock::now();
            CHECK_CUDA(cudaGraphLaunch(graphExec, stream));
            double enq = us_since(t0);
            CHECK_CUDA(cudaEventRecord(ev_e, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            double wall = us_since(t0);
            float gpu_ms = 0;
            CHECK_CUDA(cudaEventElapsedTime(&gpu_ms, ev_s, ev_e));
            launch_enq_us.push_back(enq);
            gpu_total_us.push_back(gpu_ms * 1000.0);
            wall_total_us.push_back(wall);
        }
        double med_enq = median(launch_enq_us);
        double med_gpu = median(gpu_total_us);
        double med_wall = median(wall_total_us);
        printf("CUDA Graph Replay (N=%d empty kernels):\n", N);
        printf("  CPU cudaGraphLaunch enqueue : %6.2f us / graph\n", med_enq);
        printf("  GPU total replay time       : %6.2f us (%.2f us / node)\n", med_gpu, med_gpu / N);
        printf("  End-to-end wall (+sync)     : %6.2f us (%.2f us / node)\n", med_wall, med_wall / N);

        // Also test N=400 tiny_work_kernel (grid=48, block=256)
        cudaGraph_t g2; cudaGraphExec_t ge2;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < N; ++i) {
            tiny_work_kernel<<<48, 256, 0, stream>>>(d_val, (uint32_t)i);
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, &g2));
        CHECK_CUDA(cudaGraphInstantiate(&ge2, g2, 0));
        for (int w = 0; w < 5; ++w) CHECK_CUDA(cudaGraphLaunch(ge2, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<double> gpu2_us, wall2_us;
        for (int r = 0; r < 21; ++r) {
            CHECK_CUDA(cudaEventRecord(ev_s, stream));
            auto t0 = Clock::now();
            CHECK_CUDA(cudaGraphLaunch(ge2, stream));
            CHECK_CUDA(cudaEventRecord(ev_e, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            double wall = us_since(t0);
            float gpu_ms = 0;
            CHECK_CUDA(cudaEventElapsedTime(&gpu_ms, ev_s, ev_e));
            gpu2_us.push_back(gpu_ms * 1000.0);
            wall2_us.push_back(wall);
        }
        double med_gpu2 = median(gpu2_us);
        double med_wall2 = median(wall2_us);
        printf("CUDA Graph Replay (N=%d tiny work kernels, grid=48, block=256):\n", N);
        printf("  GPU total replay time       : %6.2f us (%.2f us / node)\n", med_gpu2, med_gpu2 / N);
        printf("  End-to-end wall (+sync)     : %6.2f us (%.2f us / node)\n\n", med_wall2, med_wall2 / N);

        cudaGraphExecDestroy(graphExec); cudaGraphDestroy(graph);
        cudaGraphExecDestroy(ge2); cudaGraphDestroy(g2);
        cudaEventDestroy(ev_s); cudaEventDestroy(ev_e);
    }

    // -------------------------------------------------------------------------
    // 3. Host-Device Synchronization & Token Readback Latency
    // -------------------------------------------------------------------------
    printf("Host-Device Round-Trip Sync Latency (single empty kernel + sync):\n");
    {
        const int R = 200;
        std::vector<double> v_ss, v_ds, v_es, v_d2h_pin, v_d2h_page, v_spin;

        // cudaStreamSynchronize
        for (int r = 0; r < R; ++r) {
            auto t0 = Clock::now();
            empty_kernel<<<1, 1, 0, stream>>>();
            CHECK_CUDA(cudaStreamSynchronize(stream));
            v_ss.push_back(us_since(t0));
        }

        // cudaDeviceSynchronize
        for (int r = 0; r < R; ++r) {
            auto t0 = Clock::now();
            empty_kernel<<<1, 1, 0, stream>>>();
            CHECK_CUDA(cudaDeviceSynchronize());
            v_ds.push_back(us_since(t0));
        }

        // cudaEventSynchronize
        cudaEvent_t ev;
        CHECK_CUDA(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        for (int r = 0; r < R; ++r) {
            auto t0 = Clock::now();
            empty_kernel<<<1, 1, 0, stream>>>();
            CHECK_CUDA(cudaEventRecord(ev, stream));
            CHECK_CUDA(cudaEventSynchronize(ev));
            v_es.push_back(us_since(t0));
        }
        cudaEventDestroy(ev);

        // 4-byte token readback D2H (pinned host)
        uint32_t* h_pin = nullptr;
        CHECK_CUDA(cudaMallocHost(&h_pin, sizeof(uint32_t)));
        for (int r = 0; r < R; ++r) {
            auto t0 = Clock::now();
            tiny_work_kernel<<<1, 1, 0, stream>>>(d_val, (uint32_t)r);
            CHECK_CUDA(cudaMemcpyAsync(h_pin, d_val, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            v_d2h_pin.push_back(us_since(t0));
        }
        cudaFreeHost(h_pin);

        // 4-byte token readback D2H (pageable stack var)
        uint32_t h_page = 0;
        for (int r = 0; r < R; ++r) {
            auto t0 = Clock::now();
            tiny_work_kernel<<<1, 1, 0, stream>>>(d_val, (uint32_t)r);
            CHECK_CUDA(cudaMemcpy(&h_page, d_val, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            v_d2h_page.push_back(us_since(t0));
        }

        // Coherent zero-copy spin-wait (GPU writes mapped host flag, CPU polls)
        uint32_t* h_flag = nullptr;
        CHECK_CUDA(cudaHostAlloc(&h_flag, sizeof(uint32_t), cudaHostAllocMapped));
        volatile uint32_t* vflag = h_flag;
        *vflag = 0;
        for (int r = 1; r <= R; ++r) {
            auto t0 = Clock::now();
            signal_host_kernel<<<1, 1, 0, stream>>>(vflag, (uint32_t)r);
            while (*vflag != (uint32_t)r) { /* spin */ }
            v_spin.push_back(us_since(t0));
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        cudaFreeHost(h_flag);

        printf("  cudaStreamSynchronize        : median = %6.2f us | p95 = %6.2f us\n", median(v_ss), v_ss[(int)(R*0.95)]);
        printf("  cudaDeviceSynchronize        : median = %6.2f us | p95 = %6.2f us\n", median(v_ds), v_ds[(int)(R*0.95)]);
        printf("  cudaEventSynchronize         : median = %6.2f us | p95 = %6.2f us\n", median(v_es), v_es[(int)(R*0.95)]);
        printf("  4B D2H readback (pinned)     : median = %6.2f us | p95 = %6.2f us\n", median(v_d2h_pin), v_d2h_pin[(int)(R*0.95)]);
        printf("  4B D2H readback (pageable)   : median = %6.2f us | p95 = %6.2f us\n", median(v_d2h_page), v_d2h_page[(int)(R*0.95)]);
        printf("  Coherent host-flag spin-wait : median = %6.2f us | p95 = %6.2f us\n", median(v_spin), v_spin[(int)(R*0.95)]);
    }

    cudaFree(d_val);
    cudaStreamDestroy(stream);
    return 0;
}
