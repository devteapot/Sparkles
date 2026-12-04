#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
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

// 1. BF16 mma.sync m16n8k16
__global__ void test_bf16_mma(float* out) {
    uint32_t a0 = 0x3f803f80u, a1 = 0x3f803f80u, a2 = 0x3f803f80u, a3 = 0x3f803f80u; // 1.0 bf16 x 2
    uint32_t b0 = 0x3f803f80u, b1 = 0x3f803f80u; // 1.0 bf16 x 2
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    if (threadIdx.x == 0) {
        out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
    }
}

// 2. FP8 E4M3 mma.sync m16n8k32
__global__ void test_fp8_mma(float* out) {
    // E4M3 1.0 = 0x38
    uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    if (threadIdx.x == 0) {
        out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
    }
}

// 3. NVFP4 block-scaled mma.sync m16n8k64 (E2M1 x E2M1, UE4M3 block-16 scales, scale_vec::4X)
__global__ void test_nvfp4_mma(float* out) {
    // E2M1 1.0 = 0x2 -> packed 8 nibbles = 0x22222222
    uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
    // UE4M3 1.0 = 0x38 -> 4 bytes = 0x38383838
    uint32_t sfa = 0x38383838u;
    uint32_t sfb = 0x38383838u;
    uint16_t bid = 0, tid = 0;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bid), "h"(tid),
          "r"(sfb), "h"(bid), "h"(tid));
    if (threadIdx.x == 0) {
        out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
    }
}

// 4. MXFP4 block-scaled mma.sync m16n8k64 (E2M1 x E2M1, UE8M0 block-32 scales, scale_vec::2X)
__global__ void test_mxfp4_mma(float* out) {
    uint32_t a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    uint32_t b0 = 0x22222222u, b1 = 0x22222222u;
    // UE8M0 1.0 = 0x7f (2^(127-127))
    uint32_t sfa = 0x7f7f7f7fu;
    uint32_t sfb = 0x7f7f7f7fu;
    uint16_t bid = 0, tid = 0;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bid), "h"(tid),
          "r"(sfb), "h"(bid), "h"(tid));
    if (threadIdx.x == 0) {
        out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
    }
}

// 5. MXFP8 block-scaled mma.sync m16n8k32 (E4M3 x E4M3, UE8M0 block-32 scales, scale_vec::1X)
__global__ void test_mxfp8_mma(float* out) {
    uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    uint32_t sfa = 0x7f7f7f7fu;
    uint32_t sfb = 0x7f7f7f7fu;
    uint16_t bid = 0, tid = 0;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bid), "h"(tid),
          "r"(sfb), "h"(bid), "h"(tid));
    if (threadIdx.x == 0) {
        out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
    }
}

// 6. INT8 mma.sync m16n8k32
__global__ void test_int8_mma(int32_t* out) {
    uint32_t a0 = 0x01010101u, a1 = 0x01010101u, a2 = 0x01010101u, a3 = 0x01010101u;
    uint32_t b0 = 0x01010101u, b1 = 0x01010101u;
    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int32_t d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
    if (threadIdx.x == 0) {
        out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
    }
}

// 7. INT4 mma.sync m16n8k64
__global__ void test_int4_mma(int32_t* out) {
    uint32_t a0 = 0x11111111u, a1 = 0x11111111u, a2 = 0x11111111u, a3 = 0x11111111u;
    uint32_t b0 = 0x11111111u, b1 = 0x11111111u;
    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int32_t d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
    if (threadIdx.x == 0) {
        out[0] = d0; out[1] = d1; out[2] = d2; out[3] = d3;
    }
}

// 8. Hardware cvt FP4 E2M1x2 <-> FP16x2 (Blackwell native FP4 conversion PTX)
__global__ void test_fp4_cvt(float* out) {
    uint16_t packed = 0x0022u; // 1.0, 1.0 in E2M1x2
    uint32_t h2 = 0;
    asm volatile(
        "{ .reg .b8 t0, tz; "
        "mov.b16 {t0, tz}, %1; "
        "cvt.rn.f16x2.e2m1x2 %0, t0; }"
        : "=r"(h2) : "h"(packed));
    __half2 val = *reinterpret_cast<__half2*>(&h2);
    if (threadIdx.x == 0) {
        out[0] = __half2float(val.x);
        out[1] = __half2float(val.y);
    }
}

int main() {
    float *d_f, h_f[4];
    int32_t *d_i, h_i[4];
    CHECK_CUDA(cudaMalloc(&d_f, 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_i, 4 * sizeof(int32_t)));

    test_bf16_mma<<<1, 32>>>(d_f); CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_f, d_f, 16, cudaMemcpyDeviceToHost));
    printf("BF16  mma.sync m16n8k16 (expect 16.0): %.2f %.2f %.2f %.2f\n", h_f[0], h_f[1], h_f[2], h_f[3]);

    test_fp8_mma<<<1, 32>>>(d_f); CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_f, d_f, 16, cudaMemcpyDeviceToHost));
    printf("FP8   mma.sync m16n8k32 (expect 32.0): %.2f %.2f %.2f %.2f\n", h_f[0], h_f[1], h_f[2], h_f[3]);

    test_nvfp4_mma<<<1, 32>>>(d_f); CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_f, d_f, 16, cudaMemcpyDeviceToHost));
    printf("NVFP4 mma.sync m16n8k64 (expect 64.0): %.2f %.2f %.2f %.2f\n", h_f[0], h_f[1], h_f[2], h_f[3]);

    test_mxfp4_mma<<<1, 32>>>(d_f); CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_f, d_f, 16, cudaMemcpyDeviceToHost));
    printf("MXFP4 mma.sync m16n8k64 (expect 64.0): %.2f %.2f %.2f %.2f\n", h_f[0], h_f[1], h_f[2], h_f[3]);

    test_mxfp8_mma<<<1, 32>>>(d_f); CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_f, d_f, 16, cudaMemcpyDeviceToHost));
    printf("MXFP8 mma.sync m16n8k32 (expect 32.0): %.2f %.2f %.2f %.2f\n", h_f[0], h_f[1], h_f[2], h_f[3]);

    test_int8_mma<<<1, 32>>>(d_i); CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_i, d_i, 16, cudaMemcpyDeviceToHost));
    printf("INT8  mma.sync m16n8k32 (expect 32):   %d %d %d %d\n", h_i[0], h_i[1], h_i[2], h_i[3]);

    test_int4_mma<<<1, 32>>>(d_i); CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_i, d_i, 16, cudaMemcpyDeviceToHost));
    printf("INT4  mma.sync m16n8k64 (expect 64):   %d %d %d %d\n", h_i[0], h_i[1], h_i[2], h_i[3]);

    test_fp4_cvt<<<1, 32>>>(d_f); CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_f, d_f, 16, cudaMemcpyDeviceToHost));
    printf("FP4   cvt.rn.f16x2.e2m1x2 (expect 1.0): %.2f %.2f\n", h_f[0], h_f[1]);

    cudaFree(d_f);
    cudaFree(d_i);
    return 0;
}
