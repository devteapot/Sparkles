#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

constexpr int ITERS = 4096;

// 4 independent accumulators per warp to hide MMA latency
__global__ void peak_bf16_f32(float* out, int iters) {
    uint32_t a0 = 0x3f803f80u, a1 = 0x3f803f80u, a2 = 0x3f803f80u, a3 = 0x3f803f80u;
    uint32_t b0 = 0x3f803f80u, b1 = 0x3f803f80u;
    float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0, f0=0,f1=0,f2=0,f3=0, g0=0,g1=0,g2=0,g3=0;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(f0),"+f"(f1),"+f"(f2),"+f"(f3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(g0),"+f"(g1),"+f"(g2),"+f"(g3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = d0+e0+f0+g0;
}

__global__ void peak_fp16_f16(float* out, int iters) {
    uint32_t a0 = 0x3c003c00u, a1 = 0x3c003c00u, a2 = 0x3c003c00u, a3 = 0x3c003c00u;
    uint32_t b0 = 0x3c003c00u, b1 = 0x3c003c00u;
    uint32_t d0=0,d1=0, e0=0,e1=0, f0=0,f1=0, g0=0,g1=0;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                : "+r"(d0),"+r"(d1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                : "+r"(e0),"+r"(e1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                : "+r"(f0),"+r"(f1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                : "+r"(g0),"+r"(g1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = (float)(d0+e0+f0+g0);
}

__global__ void peak_fp8_f32(float* out, int iters) {
    uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0, f0=0,f1=0,f2=0,f3=0, g0=0,g1=0,g2=0,g3=0;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(f0),"+f"(f1),"+f"(f2),"+f"(f3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(g0),"+f"(g1),"+f"(g2),"+f"(g3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = d0+e0+f0+g0;
}

__global__ void peak_fp8_f16(float* out, int iters) {
    uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    uint32_t d0=0,d1=0, e0=0,e1=0, f0=0,f1=0, g0=0,g1=0;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                : "+r"(d0),"+r"(d1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                : "+r"(e0),"+r"(e1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                : "+r"(f0),"+r"(f1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                : "+r"(g0),"+r"(g1) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = (float)(d0+e0+f0+g0);
}

__global__ void peak_nvfp4_f32(float* out, int iters) {
    uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
    uint32_t sfa = 0x38383838u, sfb = 0x38383838u;
    uint16_t bid = 0, tid = 0;
    float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0, f0=0,f1=0,f2=0,f3=0, g0=0,g1=0,g2=0,g3=0;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid),"r"(sfb),"h"(bid),"h"(tid));
            asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid),"r"(sfb),"h"(bid),"h"(tid));
            asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(f0),"+f"(f1),"+f"(f2),"+f"(f3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid),"r"(sfb),"h"(bid),"h"(tid));
            asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(g0),"+f"(g1),"+f"(g2),"+f"(g3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid),"r"(sfb),"h"(bid),"h"(tid));
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = d0+e0+f0+g0;
}

__global__ void peak_mxfp4_f32(float* out, int iters) {
    uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
    uint32_t sfa = 0x7f7f7f7fu, sfb = 0x7f7f7f7fu;
    uint16_t bid = 0, tid = 0;
    float d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0, f0=0,f1=0,f2=0,f3=0, g0=0,g1=0,g2=0,g3=0;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid),"r"(sfb),"h"(bid),"h"(tid));
            asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(e0),"+f"(e1),"+f"(e2),"+f"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid),"r"(sfb),"h"(bid),"h"(tid));
            asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(f0),"+f"(f1),"+f"(f2),"+f"(f3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid),"r"(sfb),"h"(bid),"h"(tid));
            asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
                : "+f"(g0),"+f"(g1),"+f"(g2),"+f"(g3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"h"(bid),"h"(tid),"r"(sfb),"h"(bid),"h"(tid));
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = d0+e0+f0+g0;
}

__global__ void peak_int8_s32(float* out, int iters) {
    uint32_t a0 = 0x01010101u, a1 = 0x01010101u, a2 = 0x01010101u, a3 = 0x01010101u;
    uint32_t b0 = 0x01010101u, b1 = 0x01010101u;
    int32_t d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0, f0=0,f1=0,f2=0,f3=0, g0=0,g1=0,g2=0,g3=0;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(e0),"+r"(e1),"+r"(e2),"+r"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(f0),"+r"(f1),"+r"(f2),"+r"(f3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(g0),"+r"(g1),"+r"(g2),"+r"(g3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = (float)(d0+e0+f0+g0);
}

__global__ void peak_int4_s32(float* out, int iters) {
    uint32_t a0 = 0x11111111u, a1 = 0x11111111u, a2 = 0x11111111u, a3 = 0x11111111u;
    uint32_t b0 = 0x11111111u, b1 = 0x11111111u;
    int32_t d0=0,d1=0,d2=0,d3=0, e0=0,e1=0,e2=0,e3=0, f0=0,f1=0,f2=0,f3=0, g0=0,g1=0,g2=0,g3=0;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(e0),"+r"(e1),"+r"(e2),"+r"(e3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(f0),"+r"(f1),"+r"(f2),"+r"(f3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(g0),"+r"(g1),"+r"(g2),"+r"(g3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = (float)(d0+e0+f0+g0);
}

template <typename Fn>
void bench(const char* name, Fn fn, double flops_per_mma, int blocks, int threads, int iters, float* d_out) {
    // Warmup
    fn<<<blocks, threads>>>(d_out, 128);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t s, e;
    CHECK_CUDA(cudaEventCreate(&s));
    CHECK_CUDA(cudaEventCreate(&e));
    int reps = 5;
    float best_ms = 1e9f;
    for (int r = 0; r < reps; ++r) {
        CHECK_CUDA(cudaEventRecord(s));
        fn<<<blocks, threads>>>(d_out, iters);
        CHECK_CUDA(cudaEventRecord(e));
        CHECK_CUDA(cudaEventSynchronize(e));
        float ms = 0;
        CHECK_CUDA(cudaEventElapsedTime(&ms, s, e));
        if (ms < best_ms) best_ms = ms;
    }
    double warps = (double)blocks * (threads / 32);
    double total_mmas = warps * (double)iters * 16.0; // 4 accum * 4 unroll = 16 mmas per iter
    double tflops = (total_mmas * flops_per_mma) / (best_ms * 1e-3) / 1e12;
    printf("%-28s : %7.2f ms | %8.2f TFLOPS (or TOPS)\n", name, best_ms, tflops);
    cudaEventDestroy(s);
    cudaEventDestroy(e);
}

int main() {
    cudaDeviceProp p;
    CHECK_CUDA(cudaGetDeviceProperties(&p, 0));
    int blocks = p.multiProcessorCount * 4; // 4 blocks per SM * 256 threads = 32 warps/SM
    int threads = 256;
    float* d_out;
    CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));

    printf("Raw PTX mma.sync Peak Tensor Core Throughput (%d SMs, grid=%d, block=%d)\n",
           p.multiProcessorCount, blocks, threads);
    bench("BF16  m16n8k16 (F32 accum)", peak_bf16_f32,  2.0*16*8*16, blocks, threads, ITERS, d_out);
    bench("FP16  m16n8k16 (F16 accum)", peak_fp16_f16,  2.0*16*8*16, blocks, threads, ITERS, d_out);
    bench("FP8   m16n8k32 (F32 accum)", peak_fp8_f32,   2.0*16*8*32, blocks, threads, ITERS, d_out);
    bench("FP8   m16n8k32 (F16 accum)", peak_fp8_f16,   2.0*16*8*32, blocks, threads, ITERS, d_out);
    bench("NVFP4 m16n8k64 (UE4M3 F32)", peak_nvfp4_f32, 2.0*16*8*64, blocks, threads, ITERS, d_out);
    bench("MXFP4 m16n8k64 (UE8M0 F32)", peak_mxfp4_f32, 2.0*16*8*64, blocks, threads, ITERS, d_out);
    bench("INT8  m16n8k32 (S32 accum)", peak_int8_s32,  2.0*16*8*32, blocks, threads, ITERS, d_out);
    bench("INT4  m16n8k64 (S32 emul) ", peak_int4_s32,  2.0*16*8*64, blocks, threads, ITERS/4, d_out);

    cudaFree(d_out);
    return 0;
}
