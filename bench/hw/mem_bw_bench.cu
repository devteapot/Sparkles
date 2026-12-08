#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <algorithm>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// Pure streaming read kernel (uint4 = 16B loads, 4x unrolled per thread)
// Matches batch=1 decode GEMV memory access pattern (read-heavy, negligible write).
__global__ void stream_read_u4(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                               size_t n_vec, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        size_t i = tid;
        for (; i + 3 * stride < n_vec; i += 4 * stride) {
            uint4 v0 = src[i];
            uint4 v1 = src[i + stride];
            uint4 v2 = src[i + 2 * stride];
            uint4 v3 = src[i + 3 * stride];
            acc ^= (v0.x ^ v0.y ^ v0.z ^ v0.w);
            acc ^= (v1.x ^ v1.y ^ v1.z ^ v1.w);
            acc ^= (v2.x ^ v2.y ^ v2.z ^ v2.w);
            acc ^= (v3.x ^ v3.y ^ v3.z ^ v3.w);
        }
        for (; i < n_vec; i += stride) {
            uint4 v = src[i];
            acc ^= (v.x ^ v.y ^ v.z ^ v.w);
        }
    }
    if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc; // prevent DCE without global writes
}

// Streaming read with PTX ld.global.cs (cache-streaming / evict-first)
__global__ void stream_read_cs(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                               size_t n_vec, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec; i += stride) {
            uint32_t x, y, z, w;
            const uint4* ptr = src + i;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(ptr));
            acc ^= (x ^ y ^ z ^ w);
        }
    }
    if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

// Streaming read with PTX ld.global.nc.L1::no_allocate (bypass L1)
__global__ void stream_read_nc_nol1(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                                    size_t n_vec, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n_vec; i += stride) {
            uint32_t x, y, z, w;
            const uint4* ptr = src + i;
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(ptr));
            acc ^= (x ^ y ^ z ^ w);
        }
    }
    if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

// Write-only streaming kernel
__global__ void stream_write_u4(uint4* __restrict__ dst, size_t n_vec) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 val = make_uint4(1u, 2u, 3u, 4u);
    for (size_t i = tid; i < n_vec; i += stride) {
        dst[i] = val;
    }
}

// Copy (Read + Write) kernel
__global__ void stream_copy_u4(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_vec) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

// Measure streaming read bandwidth: returns (first_cold_gbs, median_warm_gbs, peak_warm_gbs)
struct BwResult {
    double first_gbs;
    double median_gbs;
    double max_gbs;
};

template <typename KernelFn>
BwResult measure_read(KernelFn kern, const uint4* ptr, uint32_t* sink, size_t bytes,
                      int blocks, int threads, int passes, int warmup_runs, int timed_runs) {
    size_t n_vec = bytes / sizeof(uint4);
    double total_bytes = (double)bytes * passes;

    cudaEvent_t s, e;
    CHECK_CUDA(cudaEventCreate(&s));
    CHECK_CUDA(cudaEventCreate(&e));

    // Measure very first run (cold)
    CHECK_CUDA(cudaEventRecord(s));
    kern<<<blocks, threads>>>(ptr, sink, n_vec, passes);
    CHECK_CUDA(cudaEventRecord(e));
    CHECK_CUDA(cudaEventSynchronize(e));
    float first_ms = 0;
    CHECK_CUDA(cudaEventElapsedTime(&first_ms, s, e));
    double first_gbs = (total_bytes / (first_ms * 1e-3)) / 1e9;

    for (int w = 0; w < warmup_runs; ++w) {
        kern<<<blocks, threads>>>(ptr, sink, n_vec, passes);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> gbs_list;
    for (int r = 0; r < timed_runs; ++r) {
        CHECK_CUDA(cudaEventRecord(s));
        kern<<<blocks, threads>>>(ptr, sink, n_vec, passes);
        CHECK_CUDA(cudaEventRecord(e));
        CHECK_CUDA(cudaEventSynchronize(e));
        float ms = 0;
        CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
        gbs_list.push_back((total_bytes / (ms * 1e-3)) / 1e9);
    }
    std::sort(gbs_list.begin(), gbs_list.end());
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return {first_gbs, gbs_list[gbs_list.size() / 2], gbs_list.back()};
}

int main() {
    cudaDeviceProp p;
    CHECK_CUDA(cudaGetDeviceProperties(&p, 0));
    int sm = p.multiProcessorCount;
    int threads = 256;
    int blocks = sm * 16; // 768 blocks = high occupancy to hide LPDDR5X latency

    uint32_t* d_sink;
    CHECK_CUDA(cudaMalloc(&d_sink, blocks * sizeof(uint32_t)));

    // =========================================================================
    // PART 1: L2 Cache Size & Bandwidth Sweep (64 KiB -> 512 MiB)
    // =========================================================================
    printf("=== PART 1: L2 Cache & Global Read Bandwidth Sweep (cudaMalloc, uint4 streaming read) ===\n");
    printf("%12s | %8s | %10s | %10s\n", "Size", "Passes", "Median GB/s", "Peak GB/s");
    printf("--------------------------------------------------------\n");

    size_t max_sweep = 512ULL * 1024 * 1024;
    uint4* d_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_buf, max_sweep));
    CHECK_CUDA(cudaMemset(d_buf, 0x55, max_sweep));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<size_t> sizes = {
        64ULL<<10, 128ULL<<10, 256ULL<<10, 512ULL<<10,
        1ULL<<20, 2ULL<<20, 4ULL<<20, 8ULL<<20, 12ULL<<20, 16ULL<<20,
        18ULL<<20, 20ULL<<20, 22ULL<<20, 24ULL<<20, 26ULL<<20, 28ULL<<20,
        32ULL<<20, 40ULL<<20, 48ULL<<20, 64ULL<<20, 128ULL<<20, 256ULL<<20, 512ULL<<20
    };

    for (size_t sz : sizes) {
        // Ensure enough work (>= 2 GiB total read) so small sizes run long enough & stay in L2
        int passes = (int)std::max(1ULL, (2ULL * 1024 * 1024 * 1024) / sz);
        if (sz <= (1ULL << 20)) passes = (int)std::min((size_t)passes, (size_t)4096);
        auto res = measure_read(stream_read_u4, d_buf, d_sink, sz, blocks, threads, passes, 2, 7);
        if (sz < (1ULL << 20)) {
            printf("%8zu KiB | %8d | %10.2f | %10.2f\n", sz >> 10, passes, res.median_gbs, res.max_gbs);
        } else {
            printf("%8zu MiB | %8d | %10.2f | %10.2f\n", sz >> 20, passes, res.median_gbs, res.max_gbs);
        }
    }

    // =========================================================================
    // PART 2: Load Modifiers & Read/Write/Copy at 512 MiB (DRAM) and 8 MiB (L2)
    // =========================================================================
    printf("\n=== PART 2: Access Patterns & Cache Modifiers (cudaMalloc, 512 MiB DRAM) ===\n");
    size_t sz512 = 512ULL << 20;
    {
        auto r_def = measure_read(stream_read_u4, d_buf, d_sink, sz512, blocks, threads, 2, 2, 9);
        auto r_cs  = measure_read(stream_read_cs, d_buf, d_sink, sz512, blocks, threads, 2, 2, 9);
        auto r_nc  = measure_read(stream_read_nc_nol1, d_buf, d_sink, sz512, blocks, threads, 2, 2, 9);
        printf("Read  (uint4 default, 4x unroll) : median = %7.2f GB/s | peak = %7.2f GB/s\n", r_def.median_gbs, r_def.max_gbs);
        printf("Read  (ld.global.cs)             : median = %7.2f GB/s | peak = %7.2f GB/s\n", r_cs.median_gbs, r_cs.max_gbs);
        printf("Read  (ld.global.nc.L1::no_alloc): median = %7.2f GB/s | peak = %7.2f GB/s\n", r_nc.median_gbs, r_nc.max_gbs);

        // Write-only 512 MiB
        cudaEvent_t s, e;
        CHECK_CUDA(cudaEventCreate(&s)); CHECK_CUDA(cudaEventCreate(&e));
        stream_write_u4<<<blocks, threads>>>(d_buf, sz512 / 16);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> w_gbs;
        for (int r = 0; r < 9; ++r) {
            CHECK_CUDA(cudaEventRecord(s));
            stream_write_u4<<<blocks, threads>>>(d_buf, sz512 / 16);
            CHECK_CUDA(cudaEventRecord(e));
            CHECK_CUDA(cudaEventSynchronize(e));
            float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
            w_gbs.push_back((sz512 / (ms * 1e-3)) / 1e9);
        }
        std::sort(w_gbs.begin(), w_gbs.end());
        printf("Write (uint4 512 MiB)            : median = %7.2f GB/s | peak = %7.2f GB/s\n", w_gbs[4], w_gbs.back());

        // Copy 256 MiB -> 256 MiB (total 512 MiB traffic)
        size_t sz256 = 256ULL << 20;
        uint4* d_dst = d_buf + (sz256 / 16);
        stream_copy_u4<<<blocks, threads>>>(d_buf, d_dst, sz256 / 16);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> c_gbs;
        for (int r = 0; r < 9; ++r) {
            CHECK_CUDA(cudaEventRecord(s));
            stream_copy_u4<<<blocks, threads>>>(d_buf, d_dst, sz256 / 16);
            CHECK_CUDA(cudaEventRecord(e));
            CHECK_CUDA(cudaEventSynchronize(e));
            float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
            c_gbs.push_back(((2.0 * sz256) / (ms * 1e-3)) / 1e9);
        }
        std::sort(c_gbs.begin(), c_gbs.end());
        printf("Copy  (256->256 MiB, R+W traffic): median = %7.2f GB/s | peak = %7.2f GB/s\n", c_gbs[4], c_gbs.back());

        // Grid size sweep for read at 512 MiB to check optimal launch config
        printf("\nGrid-size sensitivity for streaming read (512 MiB, cudaMalloc):\n");
        for (int mult : {1, 2, 4, 8, 16, 32}) {
            auto rg = measure_read(stream_read_u4, d_buf, d_sink, sz512, sm * mult, threads, 2, 1, 5);
            printf("  blocks = %4d (%2d/SM): median = %7.2f GB/s | peak = %7.2f GB/s\n",
                   sm * mult, mult, rg.median_gbs, rg.max_gbs);
        }

        cudaEventDestroy(s); cudaEventDestroy(e);
    }

    // =========================================================================
    // PART 3: Unified Memory Allocator Comparison (512 MiB Streaming Read)
    // =========================================================================
    printf("\n=== PART 3: GB10 Unified Memory Allocator Comparison (512 MiB Streaming Read) ===\n");
    printf("%-46s | %10s | %11s | %10s\n", "Memory Type", "1st (Cold)", "Median Warm", "Peak Warm");
    printf("----------------------------------------------------------------------------------------\n");

    // 1. cudaMalloc (baseline)
    {
        auto r = measure_read(stream_read_u4, d_buf, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "1. cudaMalloc (GPU-init)", r.first_gbs, r.median_gbs, r.max_gbs);
    }
    CHECK_CUDA(cudaFree(d_buf));

    // 2. cudaMallocManaged (GPU-initialized)
    {
        uint4* ptr = nullptr;
        CHECK_CUDA(cudaMallocManaged(&ptr, sz512));
        CHECK_CUDA(cudaMemset(ptr, 0x55, sz512));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto r = measure_read(stream_read_u4, ptr, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "2. cudaMallocManaged (GPU-init)", r.first_gbs, r.median_gbs, r.max_gbs);
        CHECK_CUDA(cudaFree(ptr));
    }

    // 3. cudaMallocManaged (CPU-initialized, NO prefetch)
    {
        uint4* ptr = nullptr;
        CHECK_CUDA(cudaMallocManaged(&ptr, sz512));
        memset(ptr, 0x55, sz512);
        auto r = measure_read(stream_read_u4, ptr, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "3. cudaMallocManaged (CPU-init, no prefetch)", r.first_gbs, r.median_gbs, r.max_gbs);
        CHECK_CUDA(cudaFree(ptr));
    }

    // 4. cudaMallocManaged (CPU-initialized + Prefetch + ReadMostly)
    {
        uint4* ptr = nullptr;
        CHECK_CUDA(cudaMallocManaged(&ptr, sz512));
        memset(ptr, 0x55, sz512);
        cudaMemLocation loc;
        loc.type = cudaMemLocationTypeDevice;
        loc.id = 0;
        CHECK_CUDA(cudaMemAdvise(ptr, sz512, cudaMemAdviseSetReadMostly, loc));
        CHECK_CUDA(cudaMemPrefetchAsync(ptr, sz512, loc, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto r = measure_read(stream_read_u4, ptr, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "4. cudaMallocManaged (CPU-init + Prefetch)", r.first_gbs, r.median_gbs, r.max_gbs);
        CHECK_CUDA(cudaFree(ptr));
    }

    // 5. cudaMallocHost (pinned host memory)
    {
        uint4* ptr = nullptr;
        CHECK_CUDA(cudaMallocHost(&ptr, sz512));
        memset(ptr, 0x55, sz512);
        auto r = measure_read(stream_read_u4, ptr, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "5. cudaMallocHost (pinned host, CPU-init)", r.first_gbs, r.median_gbs, r.max_gbs);
        CHECK_CUDA(cudaFreeHost(ptr));
    }

    // 6. malloc (raw pageable ATS, NO cudaHostRegister)
    {
        void* ptr = nullptr;
        if (posix_memalign(&ptr, 4096, sz512) != 0) { perror("posix_memalign"); exit(1); }
        memset(ptr, 0x55, sz512);
        auto r = measure_read(stream_read_u4, (const uint4*)ptr, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "6. malloc (raw pageable ATS, no register)", r.first_gbs, r.median_gbs, r.max_gbs);
        free(ptr);
    }

    // 7. malloc + cudaHostRegister
    {
        void* ptr = nullptr;
        if (posix_memalign(&ptr, 4096, sz512) != 0) { perror("posix_memalign"); exit(1); }
        memset(ptr, 0x55, sz512);
        CHECK_CUDA(cudaHostRegister(ptr, sz512, cudaHostRegisterDefault));
        auto r = measure_read(stream_read_u4, (const uint4*)ptr, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "7. malloc + cudaHostRegister(Default)", r.first_gbs, r.median_gbs, r.max_gbs);
        CHECK_CUDA(cudaHostUnregister(ptr));
        free(ptr);
    }

    // 8. mmap anonymous (raw ATS, NO register)
    {
        void* ptr = mmap(nullptr, sz512, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) { perror("mmap anon"); exit(1); }
        memset(ptr, 0x55, sz512);
        auto r = measure_read(stream_read_u4, (const uint4*)ptr, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "8. mmap(ANON) raw ATS (no register)", r.first_gbs, r.median_gbs, r.max_gbs);
        munmap(ptr, sz512);
    }

    // 9. mmap anonymous + cudaHostRegister
    {
        void* ptr = mmap(nullptr, sz512, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) { perror("mmap anon"); exit(1); }
        memset(ptr, 0x55, sz512);
        CHECK_CUDA(cudaHostRegister(ptr, sz512, cudaHostRegisterDefault));
        auto r = measure_read(stream_read_u4, (const uint4*)ptr, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "9. mmap(ANON) + cudaHostRegister(Default)", r.first_gbs, r.median_gbs, r.max_gbs);
        CHECK_CUDA(cudaHostUnregister(ptr));
        munmap(ptr, sz512);
    }

    // 10. mmap real file (PROT_READ MAP_PRIVATE, simulating mmap'd weights!)
    {
        const char* tmpPath = "/tmp/sparkles_tmp_mmap_weights.bin";
        int fd = open(tmpPath, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { perror("open"); exit(1); }
        std::vector<char> chunk(4 << 20, 0x55);
        for (size_t off = 0; off < sz512; off += chunk.size()) {
            ssize_t w = write(fd, chunk.data(), chunk.size());
            if (w != (ssize_t)chunk.size()) { perror("write"); exit(1); }
        }
        // 10a: mmap(PROT_READ, MAP_PRIVATE) raw ATS
        void* ptr_ro = mmap(nullptr, sz512, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr_ro == MAP_FAILED) { perror("mmap file ro"); exit(1); }
        // Touch pages on CPU (MAP_POPULATE equivalent) so pages are resident in Linux page cache
        volatile uint64_t csum = 0;
        const uint64_t* u64p = (const uint64_t*)ptr_ro;
        for (size_t i = 0; i < sz512 / 8; i += 512) csum += u64p[i];
        (void)csum;

        auto r_ro = measure_read(stream_read_u4, (const uint4*)ptr_ro, d_sink, sz512, blocks, threads, 1, 2, 9);
        printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
               "10a. mmap(FILE, PROT_READ) raw ATS", r_ro.first_gbs, r_ro.median_gbs, r_ro.max_gbs);

        // Check if cudaHostRegister works on PROT_READ file
        cudaError_t reg_ro_err = cudaHostRegister(ptr_ro, sz512, cudaHostRegisterDefault);
        if (reg_ro_err == cudaSuccess) {
            auto r_ro_reg = measure_read(stream_read_u4, (const uint4*)ptr_ro, d_sink, sz512, blocks, threads, 1, 2, 9);
            printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
                   "10b. mmap(FILE, PROT_READ) + HostRegister", r_ro_reg.first_gbs, r_ro_reg.median_gbs, r_ro_reg.max_gbs);
            CHECK_CUDA(cudaHostUnregister(ptr_ro));
        } else {
            printf("%-46s | FAILED: %s\n", "10b. mmap(FILE, PROT_READ) + HostRegister", cudaGetErrorString(reg_ro_err));
            cudaGetLastError();
        }
        munmap(ptr_ro, sz512);

        // 10c: mmap(PROT_READ|PROT_WRITE, MAP_PRIVATE) + cudaHostRegister
        void* ptr_rw = mmap(nullptr, sz512, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        if (ptr_rw == MAP_FAILED) { perror("mmap file rw"); exit(1); }
        u64p = (const uint64_t*)ptr_rw;
        for (size_t i = 0; i < sz512 / 8; i += 512) csum += u64p[i];
        cudaError_t reg_rw_err = cudaHostRegister(ptr_rw, sz512, cudaHostRegisterDefault);
        if (reg_rw_err == cudaSuccess) {
            auto r_rw_reg = measure_read(stream_read_u4, (const uint4*)ptr_rw, d_sink, sz512, blocks, threads, 1, 2, 9);
            printf("%-46s | %7.2f GB/s | %8.2f GB/s | %7.2f GB/s\n",
                   "10c. mmap(FILE, PROT_RW, PRIV) + HostRegister", r_rw_reg.first_gbs, r_rw_reg.median_gbs, r_rw_reg.max_gbs);
            CHECK_CUDA(cudaHostUnregister(ptr_rw));
        } else {
            printf("%-46s | FAILED: %s\n", "10c. mmap(FILE, PROT_RW, PRIV) + HostRegister", cudaGetErrorString(reg_rw_err));
            cudaGetLastError();
        }
        munmap(ptr_rw, sz512);
        close(fd);
        unlink(tmpPath);
    }

    CHECK_CUDA(cudaFree(d_sink));
    return 0;
}
