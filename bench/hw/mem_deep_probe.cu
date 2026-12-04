#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <algorithm>
#include <thread>
#include <chrono>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

// Pure L2-targeted streaming read (ld.global.cg bypasses L1, caches in L2).
// Launched with 1 resident wave so 100% of the working set is touched concurrently.
__global__ void l2_read_cg(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                           size_t n_vec, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        size_t i = tid;
        for (; i + 3 * stride < n_vec; i += 4 * stride) {
            uint32_t x0,y0,z0,w0, x1,y1,z1,w1, x2,y2,z2,w2, x3,y3,z3,w3;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0),"=r"(y0),"=r"(z0),"=r"(w0) : "l"(src + i));
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x1),"=r"(y1),"=r"(z1),"=r"(w1) : "l"(src + i + stride));
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x2),"=r"(y2),"=r"(z2),"=r"(w2) : "l"(src + i + 2*stride));
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x3),"=r"(y3),"=r"(z3),"=r"(w3) : "l"(src + i + 3*stride));
            acc ^= (x0^y0^z0^w0) ^ (x1^y1^z1^w1) ^ (x2^y2^z2^w2) ^ (x3^y3^z3^w3);
        }
        for (; i < n_vec; i += stride) {
            uint32_t x0,y0,z0,w0;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0),"=r"(y0),"=r"(z0),"=r"(w0) : "l"(src + i));
            acc ^= (x0^y0^z0^w0);
        }
    }
    if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

// Default cached read (hits L1 when small)
__global__ void l1_read_ca(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
                           size_t n_vec, int passes) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int p = 0; p < passes; ++p) {
        size_t i = tid;
        for (; i + 3 * stride < n_vec; i += 4 * stride) {
            uint32_t x0,y0,z0,w0, x1,y1,z1,w1, x2,y2,z2,w2, x3,y3,z3,w3;
            asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0),"=r"(y0),"=r"(z0),"=r"(w0) : "l"(src + i));
            asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x1),"=r"(y1),"=r"(z1),"=r"(w1) : "l"(src + i + stride));
            asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x2),"=r"(y2),"=r"(z2),"=r"(w2) : "l"(src + i + 2*stride));
            asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x3),"=r"(y3),"=r"(z3),"=r"(w3) : "l"(src + i + 3*stride));
            acc ^= (x0^y0^z0^w0) ^ (x1^y1^z1^w1) ^ (x2^y2^z2^w2) ^ (x3^y3^z3^w3);
        }
        for (; i < n_vec; i += stride) {
            uint32_t x0,y0,z0,w0;
            asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0),"=r"(y0),"=r"(z0),"=r"(w0) : "l"(src + i));
            acc ^= (x0^y0^z0^w0);
        }
    }
    if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

// Streaming read for allocator comparison (cs = evict-first, pure DRAM)
__global__ void dram_read_cs(const uint4* __restrict__ src, uint32_t* __restrict__ sink,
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

template <typename Fn>
double run_bw(Fn kern, const uint4* ptr, uint32_t* sink, size_t bytes,
              int blocks, int threads, int passes, int reps = 7) {
    size_t n_vec = bytes / 16;
    kern<<<blocks, threads>>>(ptr, sink, n_vec, passes);
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t s, e;
    CHECK_CUDA(cudaEventCreate(&s)); CHECK_CUDA(cudaEventCreate(&e));
    std::vector<double> vals;
    for (int r = 0; r < reps; ++r) {
        CHECK_CUDA(cudaEventRecord(s));
        kern<<<blocks, threads>>>(ptr, sink, n_vec, passes);
        CHECK_CUDA(cudaEventRecord(e));
        CHECK_CUDA(cudaEventSynchronize(e));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
        vals.push_back(((double)bytes * passes / (ms * 1e-3)) / 1e9);
    }
    std::sort(vals.begin(), vals.end());
    cudaEventDestroy(s); cudaEventDestroy(e);
    return vals[vals.size() / 2];
}

int main() {
    cudaDeviceProp p;
    CHECK_CUDA(cudaGetDeviceProperties(&p, 0));
    int sm = p.multiProcessorCount; // 48
    int threads = 256;
    int blocks_1wave = sm * 4; // 192 blocks = 4 blocks/SM = 1024 threads/SM (100% resident in 1 wave!)

    uint32_t* d_sink;
    CHECK_CUDA(cudaMalloc(&d_sink, blocks_1wave * sizeof(uint32_t)));

    size_t sz512 = 512ULL << 20;
    uint4* d_buf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_buf, sz512));
    CHECK_CUDA(cudaMemset(d_buf, 0x55, sz512));
    CHECK_CUDA(cudaDeviceSynchronize());

    printf("=== CLEAN SINGLE-WAVE L2 CACHE SWEEP (ld.global.cg bypasses L1, %d blocks = 1 wave) ===\n", blocks_1wave);
    printf("%10s | %12s | %12s\n", "Size", "L2 (cg) GB/s", "L1+L2 (ca) GB/s");
    printf("---------------------------------------------\n");
    std::vector<size_t> sizes = {
        512ULL<<10, 1ULL<<20, 2ULL<<20, 4ULL<<20, 8ULL<<20, 12ULL<<20,
        16ULL<<20, 18ULL<<20, 20ULL<<20, 22ULL<<20, 24ULL<<20, 26ULL<<20,
        28ULL<<20, 32ULL<<20, 40ULL<<20, 48ULL<<20, 64ULL<<20, 128ULL<<20, 256ULL<<20, 512ULL<<20
    };
    for (size_t sz : sizes) {
        int passes = (int)std::max(2ULL, (2ULL << 30) / sz);
        if (sz <= (2ULL << 20)) passes = (int)std::min((size_t)passes, (size_t)2048);
        double cg = run_bw(l2_read_cg, d_buf, d_sink, sz, blocks_1wave, threads, passes);
        double ca = run_bw(l1_read_ca, d_buf, d_sink, sz, blocks_1wave, threads, passes);
        if (sz < (1ULL << 20))
            printf("%6zu KiB | %12.2f | %12.2f\n", sz >> 10, cg, ca);
        else
            printf("%6zu MiB | %12.2f | %12.2f\n", sz >> 20, cg, ca);
    }
    CHECK_CUDA(cudaFree(d_buf));

    printf("\n=== ROOT-CAUSE PROBE: UNIFIED MEMORY 255 GB/s vs 165 GB/s (512 MiB, ld.global.cs) ===\n");
    // 1. cudaMalloc
    {
        uint4* ptr; CHECK_CUDA(cudaMalloc(&ptr, sz512));
        CHECK_CUDA(cudaMemset(ptr, 0x55, sz512)); CHECK_CUDA(cudaDeviceSynchronize());
        printf("%-52s : %7.2f GB/s\n", "cudaMalloc (baseline)", run_bw(dram_read_cs, ptr, d_sink, sz512, blocks_1wave, threads, 2));
        CHECK_CUDA(cudaFree(ptr));
    }
    // 2. cudaMallocAsync
    {
        uint4* ptr; CHECK_CUDA(cudaMallocAsync(&ptr, sz512, 0));
        CHECK_CUDA(cudaMemsetAsync(ptr, 0x55, sz512, 0)); CHECK_CUDA(cudaDeviceSynchronize());
        printf("%-52s : %7.2f GB/s\n", "cudaMallocAsync (memory pool)", run_bw(dram_read_cs, ptr, d_sink, sz512, blocks_1wave, threads, 2));
        CHECK_CUDA(cudaFreeAsync(ptr, 0)); CHECK_CUDA(cudaDeviceSynchronize());
    }
    // 3. cudaMallocHost (pinned)
    {
        uint4* ptr; CHECK_CUDA(cudaMallocHost(&ptr, sz512));
        memset(ptr, 0x55, sz512);
        printf("%-52s : %7.2f GB/s\n", "cudaMallocHost (pinned)", run_bw(dram_read_cs, ptr, d_sink, sz512, blocks_1wave, threads, 2));
        CHECK_CUDA(cudaFreeHost(ptr));
    }
    // 4. cudaHostAllocMapped
    {
        uint4* ptr; CHECK_CUDA(cudaHostAlloc(&ptr, sz512, cudaHostAllocMapped));
        memset(ptr, 0x55, sz512);
        printf("%-52s : %7.2f GB/s\n", "cudaHostAlloc(Mapped)", run_bw(dram_read_cs, ptr, d_sink, sz512, blocks_1wave, threads, 2));
        CHECK_CUDA(cudaFreeHost(ptr));
    }
    // 5. cudaMallocManaged + PreferredLocation(GPU) + AccessedBy(GPU) + Prefetch
    {
        uint4* ptr; CHECK_CUDA(cudaMallocManaged(&ptr, sz512));
        memset(ptr, 0x55, sz512);
        cudaMemLocation loc; loc.type = cudaMemLocationTypeDevice; loc.id = 0;
        CHECK_CUDA(cudaMemAdvise(ptr, sz512, cudaMemAdviseSetPreferredLocation, loc));
        CHECK_CUDA(cudaMemAdvise(ptr, sz512, cudaMemAdviseSetAccessedBy, loc));
        CHECK_CUDA(cudaMemPrefetchAsync(ptr, sz512, loc, 0));
        CHECK_CUDA(cudaDeviceSynchronize());
        printf("%-52s : %7.2f GB/s\n", "cudaMallocManaged (PreferredLoc+AccessedBy+Prefetch)", run_bw(dram_read_cs, ptr, d_sink, sz512, blocks_1wave, threads, 2));
        CHECK_CUDA(cudaFree(ptr));
    }
    // 6. mmap(ANON) 4KiB (MADV_NOHUGEPAGE) raw ATS
    {
        void* ptr = mmap(nullptr, sz512, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        madvise(ptr, sz512, MADV_NOHUGEPAGE);
        memset(ptr, 0x55, sz512);
        printf("%-52s : %7.2f GB/s\n", "mmap(ANON, MADV_NOHUGEPAGE) raw ATS", run_bw(dram_read_cs, (const uint4*)ptr, d_sink, sz512, blocks_1wave, threads, 2));
        munmap(ptr, sz512);
    }
    // 7. mmap(ANON) + MADV_HUGEPAGE (2 MiB THP!) raw ATS
    {
        void* ptr = mmap(nullptr, sz512, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        madvise(ptr, sz512, MADV_HUGEPAGE);
        memset(ptr, 0x55, sz512);
        printf("%-52s : %7.2f GB/s\n", "mmap(ANON, MADV_HUGEPAGE 2MiB THP) raw ATS", run_bw(dram_read_cs, (const uint4*)ptr, d_sink, sz512, blocks_1wave, threads, 2));
        CHECK_CUDA(cudaHostRegister(ptr, sz512, cudaHostRegisterDefault));
        printf("%-52s : %7.2f GB/s\n", "mmap(ANON, MADV_HUGEPAGE) + cudaHostRegister", run_bw(dram_read_cs, (const uint4*)ptr, d_sink, sz512, blocks_1wave, threads, 2));
        CHECK_CUDA(cudaHostUnregister(ptr));
        munmap(ptr, sz512);
    }
    // 8. Also test GPU->GPU cudaMemcpy D2D bandwidth on cudaMalloc vs cudaMallocManaged!
    {
        void *a, *b;
        size_t sz256 = 256ULL << 20;
        CHECK_CUDA(cudaMalloc(&a, sz256));
        CHECK_CUDA(cudaMalloc(&b, sz256));
        CHECK_CUDA(cudaMemset(a, 1, sz256));
        CHECK_CUDA(cudaMemcpy(b, a, sz256, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        cudaEvent_t s, e; CHECK_CUDA(cudaEventCreate(&s)); CHECK_CUDA(cudaEventCreate(&e));
        CHECK_CUDA(cudaEventRecord(s));
        for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaMemcpy(b, a, sz256, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaEventRecord(e)); CHECK_CUDA(cudaEventSynchronize(e));
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
        printf("%-52s : %7.2f GB/s (R+W traffic)\n", "cudaMemcpy D2D (cudaMalloc -> cudaMalloc)", (5.0 * 2.0 * sz256 / (ms * 1e-3)) / 1e9);
        cudaEventDestroy(s); cudaEventDestroy(e);
        CHECK_CUDA(cudaFree(a)); CHECK_CUDA(cudaFree(b));
    }

    // 9. Quick CPU multi-threaded streaming read (20 Grace ARM cores)
    {
        void* ptr = mmap(nullptr, sz512, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        madvise(ptr, sz512, MADV_HUGEPAGE);
        memset(ptr, 0x55, sz512);
        const int nthreads = 20;
        const size_t n_u64 = sz512 / sizeof(uint64_t);
        const uint64_t* arr = (const uint64_t*)ptr;
        auto run_cpu = [&]() {
            auto t0 = std::chrono::high_resolution_clock::now();
            std::vector<std::thread> ts;
            std::vector<uint64_t> sums(nthreads, 0);
            for (int t = 0; t < nthreads; ++t) {
                ts.emplace_back([&, t]() {
                    size_t start = (n_u64 * t) / nthreads;
                    size_t end = (n_u64 * (t + 1)) / nthreads;
                    uint64_t s0=0, s1=0, s2=0, s3=0;
                    size_t i = start;
                    for (; i + 3 < end; i += 4) {
                        s0 += arr[i]; s1 += arr[i+1]; s2 += arr[i+2]; s3 += arr[i+3];
                    }
                    sums[t] = s0 + s1 + s2 + s3;
                });
            }
            for (auto& th : ts) th.join();
            auto t1 = std::chrono::high_resolution_clock::now();
            volatile uint64_t tot = 0;
            for (auto v : sums) tot += v;
            double sec = std::chrono::duration<double>(t1 - t0).count();
            return (sz512 / sec) / 1e9;
        };
        run_cpu(); // warm
        std::vector<double> cvals;
        for (int r = 0; r < 5; ++r) cvals.push_back(run_cpu());
        std::sort(cvals.begin(), cvals.end());
        printf("%-52s : %7.2f GB/s\n", "CPU 20-thread streaming read (Grace ARM)", cvals[2]);
        munmap(ptr, sz512);
    }

    CHECK_CUDA(cudaFree(d_sink));
    return 0;
}
