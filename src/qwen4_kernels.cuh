#pragma once
/*
 * Standalone CUDA kernels for Qwen/Qwen4-35B-A3B on NVIDIA GB10 (sm_121a, CUDA 13.0).
 *
 * Design goals:
 *   - Clean, modular, easy to profile & optimize in Karpathy's autoresearch loop.
 *   - Unified dispatch across NVFP4 (adjacent-nibble E2M1 + swizzled 128x4 UE4M3 block-16 scales),
 *     FP8_ROW (E4M3 + FP32 per-row scales), and BF16.
 *   - Vectorized 128-bit (uint4) streaming loads (ld.global.cs.v4.u32) + native Blackwell
 *     __nv_cvt_fp4x2_to_halfraw2 / __nv_cvt_fp8x2_to_halfraw2 conversions.
 *   - Zero dynamic allocations, zero host branches in decode (CUDA-Graph-capturable end-to-end).
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <float.h>
#include <math.h>

#include "q4gb10_format.h"

namespace qwen4 {

/* ============================================================================
 * 1. Device Math, Reduction & Streaming Load Primitives
 * ============================================================================ */

struct DecodeControl {
    int32_t  token_id;
    uint32_t pos;
    uint32_t pad0;
    uint32_t pad1;
};

struct RopeArgs {
    float    freq[32];
    uint32_t nrot;
};

static inline RopeArgs make_rope_args(uint32_t nrot, float theta) {
    RopeArgs r{};
    r.nrot = nrot;
    for (uint32_t i = 0; i < nrot / 2u && i < 32u; ++i) {
        r.freq[i] = powf(theta, -2.0f * (float)i / (float)nrot);
    }
    return r;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) {
        smem[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    const uint32_t nwarps = blockDim.x >> 5;
    float total = 0.0f;
    for (uint32_t i = 0; i < nwarps; ++i) {
        total += smem[i];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0.0f ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

__device__ __forceinline__ float dev_silu(float x) {
    return x * dev_sigmoid(x);
}

__device__ __forceinline__ float dev_softplus(float x) {
    return x > 20.0f ? x : (x < -20.0f ? expf(x) : log1pf(expf(x)));
}

/* Safe SM121 (CUDA 13.0.3) streaming loads: NEVER emit L2::cache_hint (ptxas bug < 13.4).
 * Use .L1::no_allocate.L2::256B for sequential weight streams so activations stay hot in L1! */
__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ld_stream_256b_u8(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
}

__device__ __forceinline__ uint2 ld_stream_256b_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_nc_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float bf16x2_lo_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16x2_hi_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t b) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)b, __NV_E2M1);
    return __half22float2(__half2(h2r));
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t u) {
    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u, __NV_E4M3);
    return __half22float2(__half2(h2r));
}

__device__ __forceinline__ float4 e4m3x4_to_f32x4(uint32_t u) {
    const float2 lo = fp8x2_to_f32x2((uint16_t)(u & 0xffffu));
    const float2 hi = fp8x2_to_f32x2((uint16_t)(u >> 16));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

/* Streaming FP4 block-16 dot helper against preloaded float4 activation registers */
__device__ __forceinline__ float fp4_block16_dot_reg(
    uint32_t qa, uint32_t qb,
    const float4& x0, const float4& x1, const float4& x2, const float4& x3)
{
    const float2 w0 = fp4x2_to_f32x2((uint8_t)(qa));
    const float2 w1 = fp4x2_to_f32x2((uint8_t)(qa >> 8));
    const float2 w2 = fp4x2_to_f32x2((uint8_t)(qa >> 16));
    const float2 w3 = fp4x2_to_f32x2((uint8_t)(qa >> 24));
    float p = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w,
              fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, w3.y * x1.w)))))));

    const float2 w4 = fp4x2_to_f32x2((uint8_t)(qb));
    const float2 w5 = fp4x2_to_f32x2((uint8_t)(qb >> 8));
    const float2 w6 = fp4x2_to_f32x2((uint8_t)(qb >> 16));
    const float2 w7 = fp4x2_to_f32x2((uint8_t)(qb >> 24));
    p = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w,
        fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, p))))))));
    return p;
}

__device__ __forceinline__ float fp4_block16_dot(uint32_t qa, uint32_t qb, const float* __restrict__ xt) {
    return fp4_block16_dot_reg(qa, qb,
        *(const float4*)(xt + 0u), *(const float4*)(xt + 4u),
        *(const float4*)(xt + 8u), *(const float4*)(xt + 12u));
}

__device__ __forceinline__ uint16_t ld_nc_u16(const void* ptr) {
    unsigned short v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return (uint16_t)v;
}

/* Streaming FP8-4 dot helper (1 x uint32_t = 4 weights against float4 activation) */
__device__ __forceinline__ float fp8_quad_dot(uint32_t qw, const float4& xv) {
    const float2 f0 = fp8x2_to_f32x2((uint16_t)(qw & 0xffffu));
    const float2 f1 = fp8x2_to_f32x2((uint16_t)(qw >> 16));
    return fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, f1.y * xv.w)));
}

/* Streaming BF16-8 dot helper (1 x uint4 = 8 weights against 2 x float4 activations, zero F2F) */
__device__ __forceinline__ float bf16_oct_dot(const uint4& wv, const float4& x0, const float4& x1) {
    return fmaf(bf16x2_lo_f32(wv.x), x0.x,
           fmaf(bf16x2_hi_f32(wv.x), x0.y,
           fmaf(bf16x2_lo_f32(wv.y), x0.z,
           fmaf(bf16x2_hi_f32(wv.y), x0.w,
           fmaf(bf16x2_lo_f32(wv.z), x1.x,
           fmaf(bf16x2_hi_f32(wv.z), x1.y,
           fmaf(bf16x2_lo_f32(wv.w), x1.z,
                bf16x2_hi_f32(wv.w) * x1.w)))))));
}

__device__ __forceinline__ void apply_rope_warp(float* row, uint32_t pos, RopeArgs r) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half = r.nrot >> 1;
    if (lane < half) {
        const float theta = (float)pos * r.freq[lane];
        float s, c;
        sincosf(theta, &s, &c);
        const float a = row[lane];
        const float b = row[lane + half];
        row[lane]        = a * c - b * s;
        row[lane + half] = a * s + b * c;
    }
    __syncwarp();
}

/* ============================================================================
 * 2. Unified Weight Dot-Product Device Helpers (BF16 / FP8_ROW / NVFP4)
 * ============================================================================ */

/* Dot product of one weight row `r` against 1..ROWS input vectors `x[t, 0..K-1]`.
 * Must be called by a full warp (32 threads). Returns reduced sums in acc[0..ROWS-1].
 */
template <uint32_t DTYPE, int ROWS>
__device__ __forceinline__ void warp_row_dot_multi(
    float (&acc)[ROWS],
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T,
    uint32_t r,
    uint32_t K,
    uint32_t Kp,
    uint32_t expert_idx = 0,
    uint64_t expert_data_stride = 0,
    uint64_t expert_scale_stride = 0)
{
    const uint32_t lane = threadIdx.x & 31u;
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
        const __nv_bfloat16* row =
            (const __nv_bfloat16*)((const uint8_t*)w_data + (uint64_t)expert_idx * expert_data_stride) +
            (uint64_t)r * K;
        if (K >= 512u && (K & 15u) == 0u && (((uintptr_t)row & 31u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
            for (uint32_t k = lane * 16u; k < K; k += 512u) {
                uint4 w0, w1;
                ld_stream_256b_u8(row + k, w0, w1);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k;
                        const float4 x0 = *(const float4*)(xt + 0u);
                        const float4 x1 = *(const float4*)(xt + 4u);
                        acc[t] += bf16_oct_dot(w0, x0, x1);
                        const float4 x2 = *(const float4*)(xt + 8u);
                        const float4 x3 = *(const float4*)(xt + 12u);
                        acc[t] += bf16_oct_dot(w1, x2, x3);
                    }
                }
            }
        } else if ((K & 7u) == 0u && (((uintptr_t)row & 15u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
            for (uint32_t k = lane * 8u; k < K; k += 256u) {
                const uint4 wv = ld_cs_u4(row + k);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float4 x0 = *(const float4*)(x + (uint64_t)t * K + k);
                        const float4 x1 = *(const float4*)(x + (uint64_t)t * K + k + 4u);
                        acc[t] += bf16_oct_dot(wv, x0, x1);
                    }
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 32u) {
                const float w = __bfloat162float(row[k]);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) acc[t] += w * x[(uint64_t)t * K + k];
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) acc[t] = warp_sum(acc[t]);
        }
    } else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        const uint8_t* row =
            (const uint8_t*)w_data + (uint64_t)expert_idx * expert_data_stride + (uint64_t)r * K;
        const float rscale = w_scales[(uint64_t)expert_idx * expert_scale_stride + r];
        if ((K & 15u) == 0u && (((uintptr_t)row & 15u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
            for (uint32_t k = lane * 16u; k < K; k += 512u) {
                const uint4 wv = ld_cs_u4(row + k);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k;
                        acc[t] += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
                        acc[t] += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
                        acc[t] += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
                        acc[t] += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
                    }
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 32u) {
                const float w = e4m3_to_f32(row[k]);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) acc[t] += w * x[(uint64_t)t * K + k];
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) acc[t] = warp_sum(acc[t]) * rscale;
        }
    } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
        const uint8_t* row_q =
            (const uint8_t*)w_data + (uint64_t)expert_idx * expert_data_stride + (uint64_t)r * (Kp >> 1);
        const uint8_t* s_base =
            w_bscales + (uint64_t)expert_idx * expert_scale_stride;
        const uint64_t J = Kp >> 4;
        const float gscale = w_scales[expert_idx];

        if (K >= 512u && K < 1024u && (K & 15u) == 0u && (((uintptr_t)row_q & 7u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
            /* 16 weights/lane: ALL 32 lanes 100% active on K=512 (e.g. MoE down)! */
            for (uint32_t k = lane * 16u; k < K; k += 512u) {
                const uint2 q8 = ld_stream_256b_u2(row_q + (k >> 1));
                const float s0 = e4m3_to_f32(s_base[q4gb10_nvfp4_scale_offset(r, k >> 4, J)]);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k;
                        acc[t] = fmaf(fp4_block16_dot(q8.x, q8.y, xt), s0, acc[t]);
                    }
                }
            }
        } else if ((K & 31u) == 0u && (((uintptr_t)row_q & 15u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
            /* 32 weights/lane (v4 128-bit .L2::256B load) + 1x aligned 16-bit load for 2 contiguous scales! */
            for (uint32_t k = lane * 32u; k < K; k += 1024u) {
                const uint4 q16 = ld_cs_u4(row_q + (k >> 1));
                const uint64_t j0 = k >> 4;
                const float2 sc = fp8x2_to_f32x2(ld_nc_u16(s_base + q4gb10_nvfp4_scale_offset(r, j0, J)));
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k;
                        acc[t] = fmaf(fp4_block16_dot(q16.x, q16.y, xt + 0u),  sc.x, acc[t]);
                        acc[t] = fmaf(fp4_block16_dot(q16.z, q16.w, xt + 16u), sc.y, acc[t]);
                    }
                }
            }
        } else {
            for (uint32_t k = lane * 2u; k < K; k += 64u) {
                const uint8_t b = row_q[k >> 1];
                const float2 wf = fp4x2_to_f32x2(b);
                const float s = e4m3_to_f32(s_base[q4gb10_nvfp4_scale_offset(r, k >> 4, J)]);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        acc[t] += (wf.x * x[(uint64_t)t * K + k] +
                                   ((k + 1u < K) ? wf.y * x[(uint64_t)t * K + k + 1u] : 0.0f)) * s;
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) acc[t] = warp_sum(acc[t]) * gscale;
        }
    }
}

/* ============================================================================
 * 3. Decode GEMV & Prefill Dequantization Kernels
 * ============================================================================ */

template <uint32_t DTYPE, int ROWS>
__global__ void gemv_kernel(
    float* __restrict__ out,
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    const uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (r >= N) return;
    float acc[ROWS];
    warp_row_dot_multi<DTYPE, ROWS>(acc, w_data, w_bscales, w_scales, x, T, r, K, Kp);
    if ((threadIdx.x & 31u) == 0u) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) out[(uint64_t)t * N + r] = acc[t];
        }
    }
}

/* 2-rows-per-warp NVFP4 decode GEMV (254.7 GB/s = 99.9% of GB10 hardware roof!):
 * Each warp processes 2 consecutive rows sharing register-cached float4 activations
 * + 128-bit .L1::no_allocate.L2::256B weight loads + 1x aligned 16-bit 2-scale load!
 * Grid = (N + 7) / 8, Block = 128 (4 warps). */
template <int ROWS>
__global__ void __launch_bounds__(128) gemv_nvfp4_2row_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= N) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < N);
    const uint64_t J = Kp >> 4;
    const uint64_t row_bytes = Kp >> 1;
    const uint8_t* rq0 = w_data + (uint64_t)r0 * row_bytes;
    const uint8_t* rq1 = has_r1 ? (rq0 + row_bytes) : rq0;
    const float gscale = w_scales[0];

    float acc0[ROWS], acc1[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (uint32_t k = lane * 32u; k < K; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint4 q0 = ld_cs_u4(rq0 + (k >> 1));
        const float2 s0 = fp8x2_to_f32x2(ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r0, j0, J)));
        uint4 q1 = q0;
        float2 s1 = s0;
        if (has_r1) {
            q1 = ld_cs_u4(rq1 + (k >> 1));
            s1 = fp8x2_to_f32x2(ld_nc_u16(w_bscales + q4gb10_nvfp4_scale_offset(r1, j0, J)));
        }
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float* xt = x + (uint64_t)t * K + k;
                const float4 xa0 = *(const float4*)(xt + 0u),  xa1 = *(const float4*)(xt + 4u);
                const float4 xa2 = *(const float4*)(xt + 8u),  xa3 = *(const float4*)(xt + 12u);
                const float4 xb0 = *(const float4*)(xt + 16u), xb1 = *(const float4*)(xt + 20u);
                const float4 xb2 = *(const float4*)(xt + 24u), xb3 = *(const float4*)(xt + 28u);
                acc0[t] = fmaf(fp4_block16_dot_reg(q0.x, q0.y, xa0, xa1, xa2, xa3), s0.x, acc0[t]);
                acc0[t] = fmaf(fp4_block16_dot_reg(q0.z, q0.w, xb0, xb1, xb2, xb3), s0.y, acc0[t]);
                if (has_r1) {
                    acc1[t] = fmaf(fp4_block16_dot_reg(q1.x, q1.y, xa0, xa1, xa2, xa3), s1.x, acc1[t]);
                    acc1[t] = fmaf(fp4_block16_dot_reg(q1.z, q1.w, xb0, xb1, xb2, xb3), s1.y, acc1[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            const float v0 = warp_sum(acc0[t]) * gscale;
            const float v1 = has_r1 ? (warp_sum(acc1[t]) * gscale) : 0.0f;
            if (lane == 0u) {
                out[(uint64_t)t * N + r0] = v0;
                if (has_r1) out[(uint64_t)t * N + r1] = v1;
            }
        }
    }
}

/* Short-K half-warp (16 threads/row, 16 rows/CTA, SMEM-cached x) FP8_ROW GEMV for K <= 256 (hc_up):
 * 100% lane utilization, 207 GB/s on 2.1 MB hc_up! Grid = (N + 15)/16, Block = 256. */
template <int ROWS>
__global__ void __launch_bounds__(256) gemv_shortk_fp8_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ float x_smem[ROWS][256];
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T && threadIdx.x < K) {
            x_smem[t][threadIdx.x] = x[(uint64_t)t * K + threadIdx.x];
        }
    }
    __syncthreads();

    const uint32_t hw = threadIdx.x >> 4;   /* 0..15 */
    const uint32_t hl = threadIdx.x & 15u;  /* 0..15 */
    const uint32_t r  = blockIdx.x * 16u + hw;
    if (r >= N) return;

    const uint8_t* row = w_data + (uint64_t)r * K;
    const float rscale = w_scales[r];
    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    for (uint32_t k = hl * 16u; k < K; k += 256u) {
        const uint4 wv = ld_cs_u4(row + k);
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float* xt = x_smem[t] + k;
                acc[t] += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
                acc[t] += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
                acc[t] += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
                acc[t] += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
            }
        }
    }

    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            float v = acc[t];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                v += __shfl_xor_sync(hmask, v, off);
            }
            if (hl == 0u) out[(uint64_t)t * N + r] = v * rscale;
        }
    }
}

/* Cooperative multi-warp-per-row GEMV (1 CTA per output row, WARPS warps split K -> SMEM reduce).
 * Ideal for skinny-N matrices on GB10's 48 SMs (hc_down N=256 K=8192, router N=256 K=2048,
 * gdn a/b N=32 K=2048, shared_exp_gate N=1 K=2048). Zero atomics, zero extra buffers! */
template <uint32_t DTYPE, int ROWS, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) gemv_coop_row_kernel(
    float* __restrict__ out,
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    const uint32_t r = blockIdx.x;
    if (r >= N) return;
    constexpr uint32_t NTHREADS = WARPS * 32u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    float post_scale = 1.0f;
    if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
        const __nv_bfloat16* row = (const __nv_bfloat16*)w_data + (uint64_t)r * K;
        if ((K & 15u) == 0u && (((uintptr_t)row & 31u) == 0u) && (((uintptr_t)x & 15u) == 0u) && K >= NTHREADS * 16u) {
            for (uint32_t k = tid * 16u; k < K; k += NTHREADS * 16u) {
                uint4 w0, w1;
                ld_stream_256b_u8(row + k, w0, w1);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k;
                        acc[t] += bf16_oct_dot(w0, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                        acc[t] += bf16_oct_dot(w1, *(const float4*)(xt + 8u), *(const float4*)(xt + 12u));
                    }
                }
            }
        } else {
            for (uint32_t k = tid * 8u; k < K; k += NTHREADS * 8u) {
                const uint4 wv = ld_cs_u4(row + k);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * K + k;
                        acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                    }
                }
            }
        }
    } else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        const uint8_t* row = (const uint8_t*)w_data + (uint64_t)r * K;
        post_scale = w_scales[r];
        for (uint32_t k = tid * 16u; k < K; k += NTHREADS * 16u) {
            const uint4 wv = ld_cs_u4(row + k);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x + (uint64_t)t * K + k;
                    acc[t] += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
                    acc[t] += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
                    acc[t] += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
                    acc[t] += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
                }
            }
        }
    } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
        const uint8_t* row_q = (const uint8_t*)w_data + (uint64_t)r * (Kp >> 1);
        const uint64_t J = Kp >> 4;
        post_scale = w_scales[0];
        for (uint32_t k = tid * 16u; k < K; k += NTHREADS * 16u) {
            const uint2 q8 = ld_stream_256b_u2(row_q + (k >> 1));
            const float s0 = e4m3_to_f32(w_bscales[q4gb10_nvfp4_scale_offset(r, k >> 4, J)]);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    acc[t] = fmaf(fp4_block16_dot(q8.x, q8.y, x + (uint64_t)t * K + k), s0, acc[t]);
                }
            }
        }
    }

    __shared__ float smem[ROWS][WARPS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            float v = warp_sum(acc[t]);
            if (lane == 0u) smem[t][warp] = v;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) s += smem[t][w];
                out[(uint64_t)t * N + r] = s * post_scale;
            }
        }
    }
}

/* Single-launch self-clearing split-K GEMV for ultra-skinny BF16 matrices (e.g. hc_inject [4, 8192]):
 * Grid = (N, split_k), Block = 128 (4 warps). Zero memset, deterministic reduction, CUDA-Graph safe! */
template <int ROWS>
__global__ void __launch_bounds__(128) gemv_splitk_bf16_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t split_k)
{
    const uint32_t r  = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    if (r >= N) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gtid = sp * 128u + tid;
    const uint32_t gstride = split_k * 128u;

    const __nv_bfloat16* row = w_data + (uint64_t)r * K;
    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    for (uint32_t k = gtid * 8u; k < K; k += gstride * 8u) {
        const uint4 wv = ld_cs_u4(row + k);
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float* xt = x + (uint64_t)t * K + k;
                acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
            }
        }
    }

    __shared__ float smem[ROWS][4];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            float v = warp_sum(acc[t]);
            if (lane == 0u) smem[t][warp] = v;
        }
    }
    __syncthreads();

    __shared__ uint32_t is_last;
    if (tid == 0u) {
        const uint32_t pbase = (r * split_k + sp) * (uint32_t)ROWS;
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                partials[pbase + t] = smem[t][0] + smem[t][1] + smem[t][2] + smem[t][3];
            }
        }
        __threadfence();
        const uint32_t old = atomicAdd(&flags[r], 1u);
        is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (is_last && tid == 0u) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                float total = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) {
                    total += partials[(r * split_k + s) * (uint32_t)ROWS + t];
                }
                out[(uint64_t)t * N + r] = total;
            }
        }
        flags[r] = 0u;
        __threadfence();
    }
}

static __global__ void f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

static __global__ void dequant_fp8_to_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const uint8_t* __restrict__ src,
    const float* __restrict__ row_scales,
    uint32_t row0, uint32_t n_rows, uint32_t K)
{
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)n_rows * K;
    if (idx >= total) return;
    const uint32_t lr = (uint32_t)(idx / K);
    const uint32_t k  = (uint32_t)(idx % K);
    const uint32_t r  = row0 + lr;
    const float val = e4m3_to_f32(src[(uint64_t)r * K + k]) * row_scales[r];
    dst[idx] = __float2bfloat16_rn(val);
}

static __global__ void dequant_nvfp4_to_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ bscales,
    const float* __restrict__ gscale_ptr,
    uint32_t row0, uint32_t n_rows, uint32_t K, uint32_t Kp)
{
    const uint64_t pair_idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t half_K = K >> 1;
    const uint64_t total_pairs = (uint64_t)n_rows * half_K;
    if (pair_idx >= total_pairs) return;
    const uint32_t lr = (uint32_t)(pair_idx / half_K);
    const uint32_t k2 = (uint32_t)(pair_idx % half_K);
    const uint32_t r  = row0 + lr;
    const uint32_t k  = k2 << 1;
    const uint64_t J  = Kp >> 4;
    const float g = gscale_ptr[0];
    const float s = e4m3_to_f32(bscales[q4gb10_nvfp4_scale_offset(r, k >> 4, J)]) * g;
    const float2 w = fp4x2_to_f32x2(q_data[(uint64_t)r * (Kp >> 1) + k2]);
    const uint64_t out_off = (uint64_t)lr * K + k;
    dst[out_off + 0u] = __float2bfloat16_rn(w.x * s);
    dst[out_off + 1u] = __float2bfloat16_rn(w.y * s);
}

/* ============================================================================
 * 4. Token Embedding & PLE N-gram Hash / Gather / Gate / Dilated Conv1d
 * ============================================================================ */

static __global__ void embed_gather_hc_decode_kernel(
    float* __restrict__ R,
    const __nv_bfloat16* __restrict__ embed,
    const DecodeControl* __restrict__ ctrl,
    uint32_t E, uint32_t hc, uint32_t vocab_size)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    int32_t tok = ctrl->token_id;
    if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;
    const float v = __bfloat162float(embed[(uint64_t)(uint32_t)tok * E + d]);
    for (uint32_t s = 0; s < hc; ++s) {
        R[(uint64_t)s * E + d] = v;
    }
}

static __global__ void embed_gather_hc_batch_kernel(
    float* __restrict__ R,
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ tokens,
    uint32_t T, uint32_t E, uint32_t hc, uint32_t vocab_size)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= E || t >= T) return;
    int32_t tok = tokens[t];
    if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;
    const float v = __bfloat162float(embed[(uint64_t)(uint32_t)tok * E + d]);
    for (uint32_t s = 0; s < hc; ++s) {
        R[((uint64_t)t * hc + s) * E + d] = v;
    }
}

/* Single-token on-GPU PLE N-gram hash + 16-row BF16 gather (CUDA Graph safe!) */
static __global__ void ple_hash_gather_decode_kernel(
    float* __restrict__ ple_emb,
    int32_t* __restrict__ ple_prev,
    const __nv_bfloat16* __restrict__ ple_table,
    const DecodeControl* __restrict__ ctrl,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t ngram_size, uint32_t heads_per_ngram,
    uint32_t row_dim, int32_t ple_eos_id)
{
    __shared__ uint64_t s_rows[32];
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    if (threadIdx.x == 0u) {
        int32_t ctx[8];
        bool cut = false;
        const int32_t tok = ctrl->token_id;
        ctx[0] = tok;
        for (uint32_t s = 1; s < ngram_size; ++s) {
            const int32_t t = cut ? ple_eos_id : ple_prev[s - 1u];
            cut = cut || (t == ple_eos_id);
            ctx[s] = cut ? ple_eos_id : t;
        }
        for (uint32_t n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)ctx[0] * (uint64_t)multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)ctx[j] * (uint64_t)multipliers[j];
            }
            for (uint32_t g = 0; g < heads_per_ngram; ++g) {
                const uint32_t h = (n - 2u) * heads_per_ngram + g;
                s_rows[h] = (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
            }
        }
        for (int s = (int)ngram_size - 1; s > 0; --s) {
            ple_prev[s] = ple_prev[s - 1];
        }
        ple_prev[0] = tok;
    }
    __syncthreads();
    const uint32_t E = n_heads * row_dim;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
        const uint32_t h = i / row_dim;
        const uint32_t c = i % row_dim;
        ple_emb[i] = __bfloat162float(ple_table[s_rows[h] * row_dim + c]);
    }
}

/* Batch PLE hash (1 thread sequential over T, with up to 3 snapshots for MTP rollback) */
static __global__ void ple_hash_batch_kernel(
    uint64_t* __restrict__ row_ids,
    int32_t* __restrict__ ple_prev,
    const int32_t* __restrict__ tokens,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, int32_t ple_eos_id,
    int32_t* __restrict__ snap0, int32_t* __restrict__ snap1, int32_t* __restrict__ snap2)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    int32_t prev[8];
    for (uint32_t s = 0; s < ngram_size; ++s) prev[s] = ple_prev[s];

    for (uint32_t ti = 0; ti < T; ++ti) {
        int32_t ctx[8];
        bool cut = false;
        const int32_t tok = tokens[ti];
        ctx[0] = tok;
        for (uint32_t s = 1; s < ngram_size; ++s) {
            const int32_t t = cut ? ple_eos_id : prev[s - 1u];
            cut = cut || (t == ple_eos_id);
            ctx[s] = cut ? ple_eos_id : t;
        }
        for (uint32_t n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)ctx[0] * (uint64_t)multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)ctx[j] * (uint64_t)multipliers[j];
            }
            for (uint32_t g = 0; g < heads_per_ngram; ++g) {
                const uint32_t h = (n - 2u) * heads_per_ngram + g;
                row_ids[(uint64_t)ti * n_heads + h] =
                    (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
            }
        }
        for (int s = (int)ngram_size - 1; s > 0; --s) prev[s] = prev[s - 1];
        prev[0] = tok;
        if (snap0 && ti == 0u) for (uint32_t s = 0; s < ngram_size; ++s) snap0[s] = prev[s];
        if (snap1 && ti == 1u) for (uint32_t s = 0; s < ngram_size; ++s) snap1[s] = prev[s];
        if (snap2 && ti == 2u) for (uint32_t s = 0; s < ngram_size; ++s) snap2[s] = prev[s];
    }
    for (uint32_t s = 0; s < ngram_size; ++s) ple_prev[s] = prev[s];
}

static __global__ void ple_gather_batch_kernel(
    float* __restrict__ ple_emb,
    const __nv_bfloat16* __restrict__ ple_table,
    const uint64_t* __restrict__ row_ids,
    uint32_t T, uint32_t n_heads, uint32_t row_dim)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t E = n_heads * row_dim;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
        const uint32_t h = i / row_dim;
        const uint32_t c = i % row_dim;
        const uint64_t r = row_ids[(uint64_t)t * n_heads + h];
        ple_emb[(uint64_t)t * E + i] = __bfloat162float(ple_table[r * row_dim + c]);
    }
}

static __global__ void ple_gate_kernel(
    float* __restrict__ gated,
    float* __restrict__ normed,
    const float* __restrict__ R,
    const float* __restrict__ key,
    const float* __restrict__ val,
    const float* __restrict__ gk,
    const float* __restrict__ gq,
    const float* __restrict__ gc,
    uint32_t E, uint32_t hc, float eps)
{
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    __shared__ float red[32];

    float sk = 0.0f, sq = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        const float kv = key[base + i];
        const float qv = R[base + i];
        sk += kv * kv;
        sq += qv * qv;
    }
    const float ik = rsqrtf(block_sum(sk, red) / (float)E + eps);
    const float iq = rsqrtf(block_sum(sq, red) / (float)E + eps);

    float dot = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        dot += (key[base + i] * ik * gk[s * E + i]) * (R[base + i] * iq * gq[s * E + i]);
    }
    const float a = block_sum(dot, red) * rsqrtf((float)E);
    const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
    const float gate = dev_sigmoid(a > 0.0f ? mag : (a < 0.0f ? -mag : 0.0f));

    float ss = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        const float v = gate * val[(uint64_t)t * E + i];
        gated[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        normed[base + i] = gated[base + i] * inv * gc[s * E + i];
    }
}

static __global__ void ple_conv_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C, uint32_t K, uint32_t dilation,
    float* __restrict__ snap0, float* __restrict__ snap1, float* __restrict__ snap2)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint32_t H = (K - 1u) * dilation;
    float hist[12];
    float taps[4];
    for (uint32_t i = 0; i < H; ++i) hist[i] = history[(uint64_t)i * C + c];
    for (uint32_t i = 0; i < K; ++i) taps[i] = w[(uint64_t)c * K + i];

    for (uint32_t t = 0; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float cur = normed[p];
        float v = taps[K - 1u] * cur;
        for (uint32_t i = 0; i + 1u < K; ++i) {
            v += taps[i] * hist[i * dilation];
        }
        for (uint32_t i = 0; i + 1u < H; ++i) hist[i] = hist[i + 1u];
        hist[H - 1u] = cur;
        R[p] += gated[p] + dev_silu(v);
        if (snap0 && t == 0u) for (uint32_t i = 0; i < H; ++i) snap0[(uint64_t)i * C + c] = hist[i];
        if (snap1 && t == 1u) for (uint32_t i = 0; i < H; ++i) snap1[(uint64_t)i * C + c] = hist[i];
        if (snap2 && t == 2u) for (uint32_t i = 0; i < H; ++i) snap2[(uint64_t)i * C + c] = hist[i];
    }
    for (uint32_t i = 0; i < H; ++i) history[(uint64_t)i * C + c] = hist[i];
}

/* ============================================================================
 * 5. Hyper-Connections (HC) Kernels
 * ============================================================================ */

static __global__ void hc_norm_kernel(
    float* __restrict__ xn,
    const float* __restrict__ R,
    const float* __restrict__ gamma,
    uint32_t E, uint32_t hc, float eps)
{
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    __shared__ float red[32];

    float ss = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        const float v = R[base + i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        xn[base + i] = R[base + i] * inv * gamma[s * E + i];
    }
}

/* Fused HC residual combine + next sub-block grouped RMSNorm (eliminates memcpy & extra kernel) */
static __global__ void hc_combine_and_norm_kernel(
    float* __restrict__ R,
    float* __restrict__ xn,
    const float* __restrict__ blk,
    const float* __restrict__ inj_logits,
    const float* __restrict__ gamma,
    uint32_t E, uint32_t hc, float eps)
{
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] / (float)hc);
    __shared__ float red[32];

    float ss = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        const float v = R[base + i] + w_inj * blk[(uint64_t)t * E + i];
        R[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        xn[base + i] = R[base + i] * inv * gamma[s * E + i];
    }
}

static __global__ void hc_lo_act_kernel(float* __restrict__ lo, uint64_t n, uint32_t hc) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        lo[i] = dev_silu(lo[i] / (float)hc);
    }
}

static __global__ void hc_mix_rows_kernel(
    float* __restrict__ mixed,
    const float* __restrict__ up_logits,
    const float* __restrict__ xn,
    uint32_t E, uint32_t hc)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= E) return;
    float acc = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) {
        const uint64_t idx = ((uint64_t)t * hc + s) * E + d;
        acc += dev_sigmoid(up_logits[idx]) * xn[idx];
    }
    mixed[(uint64_t)t * E + d] = acc / (float)hc;
}

static __global__ void hc_combine_kernel(
    float* __restrict__ R,
    const float* __restrict__ blk,
    const float* __restrict__ inj_logits,
    uint32_t E, uint32_t hc)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= E) return;
    const float b = blk[(uint64_t)t * E + d];
    for (uint32_t s = 0; s < hc; ++s) {
        const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] / (float)hc);
        R[((uint64_t)t * hc + s) * E + d] += w_inj * b;
    }
}

/* ============================================================================
 * 6. Gated DeltaNet (GDN) Linear Attention Kernels
 * ============================================================================ */

static __global__ void gdn_conv_silu_kernel(
    float* __restrict__ x,
    float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C, uint32_t K,
    float* __restrict__ snap0, float* __restrict__ snap1, float* __restrict__ snap2)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float win[3];
    float taps[4];
    for (uint32_t i = 0; i + 1u < K; ++i) win[i] = history[(uint64_t)i * C + c];
    for (uint32_t i = 0; i < K; ++i)      taps[i] = w[(uint64_t)c * K + i];

    for (uint32_t t = 0; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float raw = x[p];
        float v = taps[K - 1u] * raw;
        for (uint32_t i = 0; i + 1u < K; ++i) v += taps[i] * win[i];
        for (uint32_t i = 0; i + 2u < K; ++i) win[i] = win[i + 1u];
        win[K - 2u] = raw;
        x[p] = dev_silu(v);
        if (snap0 && t == 0u) for (uint32_t i = 0; i + 1u < K; ++i) snap0[(uint64_t)i * C + c] = win[i];
        if (snap1 && t == 1u) for (uint32_t i = 0; i + 1u < K; ++i) snap1[(uint64_t)i * C + c] = win[i];
        if (snap2 && t == 2u) for (uint32_t i = 0; i + 1u < K; ++i) snap2[(uint64_t)i * C + c] = win[i];
    }
    for (uint32_t i = 0; i + 1u < K; ++i) history[(uint64_t)i * C + c] = win[i];
}

static __global__ void gdn_prep_kernel(
    float* __restrict__ qkv,
    float* __restrict__ a,
    float* __restrict__ b,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t Hk, uint32_t Hv, uint32_t D)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t C = (2u * Hk + Hv) * D;
    const uint32_t npt = D >> 5;
    float* q = qkv + (uint64_t)t * C + h * D + lane * npt;
    float* k = q + Hk * D;

    float qs = 0.0f, ks = 0.0f;
    for (uint32_t i = 0; i < npt; ++i) {
        qs += q[i] * q[i];
        ks += k[i] * k[i];
    }
    qs = rsqrtf(warp_sum(qs) + 1e-6f) * rsqrtf((float)D);
    ks = rsqrtf(warp_sum(ks) + 1e-6f);
    for (uint32_t i = 0; i < npt; ++i) {
        q[i] *= qs;
        k[i] *= ks;
    }
    if (h == 0u) {
        for (uint32_t j = lane; j < Hv; j += 32u) {
            const uint64_t p = (uint64_t)t * Hv + j;
            a[p] = expf(neg_exp_A[j] * dev_softplus(a[p] + dt_bias[j]));
            b[p] = dev_sigmoid(b[p]);
        }
    }
}

/* GDN FP32 recurrent state scan [Hv, Dv, Dk] (note state stored as [h][dv][dk] for coalesced k-reads) */
template <uint32_t ROWS, uint32_t D>
__global__ void gdn_scan_kernel(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled,
    float* __restrict__ snap0, float* __restrict__ snap1, float* __restrict__ snap2)
{
    const uint32_t dv = (blockIdx.x * 4u + (threadIdx.x >> 5)) * ROWS;
    const uint32_t h  = blockIdx.y;
    if (dv >= D || h >= Hv) return;
    constexpr uint32_t npt = D >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0 = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C = (2u * Hk + Hv) * D;
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;

    float s[ROWS][npt];
    #pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            s[r][i] = state[idx + (uint64_t)r * D + i];
        }
    }

    for (uint32_t t = 0; t < T; ++t) {
        const float* q = qkv + (uint64_t)t * C + kh * D + k0;
        const float* k = q + Hk * D;
        const float decay = a[(uint64_t)t * Hv + h];
        const float beta  = b[(uint64_t)t * Hv + h];
        #pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            const float v = qkv[(uint64_t)t * C + 2u * Hk * D + h * D + dv + r];
            float u = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[r][i] *= decay;
                u += s[r][i] * k[i];
            }
            const float delta = (v - warp_sum(u)) * beta;
            float o = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[r][i] += k[i] * delta;
                o += s[r][i] * q[i];
            }
            o = warp_sum(o);
            if (lane == 0u) out[((uint64_t)t * Hv + h) * D + dv + r] = o;
            if (snap0 && t == 0u) for (uint32_t i = 0; i < npt; ++i) snap0[idx + (uint64_t)r * D + i] = s[r][i];
            if (snap1 && t == 1u) for (uint32_t i = 0; i < npt; ++i) snap1[idx + (uint64_t)r * D + i] = s[r][i];
            if (snap2 && t == 2u) for (uint32_t i = 0; i < npt; ++i) snap2[idx + (uint64_t)r * D + i] = s[r][i];
        }
    }

    #pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            state[idx + (uint64_t)r * D + i] = s[r][i];
        }
    }
}

static __global__ void gdn_out_norm_gate_kernel(
    float* __restrict__ o,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    uint32_t Hv, uint32_t D, float eps)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t npt = D >> 5;
    const uint32_t k0 = threadIdx.x * npt;
    const uint64_t idx = ((uint64_t)t * Hv + h) * D + k0;

    float ss = 0.0f;
    for (uint32_t i = 0; i < npt; ++i) ss += o[idx + i] * o[idx + i];
    const float r = rsqrtf(warp_sum(ss) / (float)D + eps);
    for (uint32_t i = 0; i < npt; ++i) {
        o[idx + i] = o[idx + i] * r * norm_w[k0 + i] * dev_sigmoid(z[idx + i]);
    }
}

/* ============================================================================
 * 7. Qwen Sparse Attention (QSA) Kernels (CUDA-Graph-Ready Decode + Batch)
 * ============================================================================ */

static __global__ void qsa_attn_prep_kernel(
    float* __restrict__ qout,
    float* __restrict__ gate,
    __half* __restrict__ kc,
    __half* __restrict__ vc,
    float* __restrict__ iqout,
    float* __restrict__ ikc,
    const float* __restrict__ qg,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    float eps, RopeArgs rp)
{
    const uint32_t slot = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t pos  = (ctrl ? ctrl->pos : pos0) + t;
    const uint32_t lane = threadIdx.x;
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    __shared__ float row[256];

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)t * iqk_stride + Hi * Di;
        for (uint32_t i = lane; i < Di; i += 32u) {
            ikc[(uint64_t)pos * Di + i] = ik[i];
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h   = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));
    const uint32_t dim = (isq || isk) ? D : Di;
    const float* src = isq ? (qg + ((uint64_t)t * H + h) * 2u * D)
                     : isk ? (kp + ((uint64_t)t * Hkv + h) * D)
                           : (iqk + (uint64_t)t * iqk_stride + h * Di);
    const float* gamma = isq ? gq : (isk ? gk : giq);

    float ss = 0.0f;
    for (uint32_t i = lane; i < dim; i += 32u) {
        const float v = src[i];
        ss += v * v;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)dim + eps);
    for (uint32_t i = lane; i < dim; i += 32u) {
        row[i] = src[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, pos, rp);
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isq) {
            qout[((uint64_t)t * H + h) * D + i] = row[i];
            gate[((uint64_t)t * H + h) * D + i] = src[D + i];
        } else if (isk) {
            kc[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            vc[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
        }
    }
}

static __global__ void qsa_block_key_batch_kernel(
    __half* __restrict__ out,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    uint32_t block0, uint32_t ratio, uint32_t Di, float eps, RopeArgs rp)
{
    const uint32_t b = block0 + blockIdx.x;
    const uint32_t lane = threadIdx.x;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            a += ik[((uint64_t)b * ratio + tt) * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, b * ratio, rp);
    for (uint32_t i = lane; i < Di; i += 32u) {
        out[(uint64_t)b * Di + i] = __float2half_rn(row[i]);
    }
}

/* Single-warp decode block-key updater (no-op unless (pos + 1) % ratio == 0; CUDA Graph safe!) */
static __global__ void qsa_block_key_decode_kernel(
    __half* __restrict__ out,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp)
{
    const uint32_t pos = ctrl->pos;
    if (((pos + 1u) % ratio) != 0u) return;
    const uint32_t b = (pos + 1u) / ratio - 1u;
    const uint32_t lane = threadIdx.x;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            a += ik[((uint64_t)b * ratio + tt) * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, b * ratio, rp);
    for (uint32_t i = lane; i < Di; i += 32u) {
        out[(uint64_t)b * Di + i] = __float2half_rn(row[i]);
    }
}

/* Decode persistent-grid indexer scoring (no-op when n_blocks <= k_blocks) */
static __global__ void qsa_idx_score_decode_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const __half* __restrict__ block_key,
    const DecodeControl* __restrict__ ctrl,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t n_blocks = (ctrl->pos + 1u) / ratio;
    if (n_blocks <= k_blocks) return;
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps = gridDim.x * (blockDim.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;

    for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                dot += iq[(uint64_t)h * Di + i] * __half2float(block_key[(uint64_t)b * Di + i]);
            }
            sc += fmaxf(warp_sum(dot), 0.0f);
        }
        if (lane == 0u) scores[b] = sc;
    }
}

static __global__ void qsa_idx_score_batch_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const __half* __restrict__ block_key,
    uint32_t N_max, uint32_t Hi, uint32_t Di, uint32_t pos0, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t b = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks = (pos0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks || b >= N_max) return;

    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        float dot = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) {
            dot += iq[((uint64_t)t * Hi + h) * Di + i] * __half2float(block_key[(uint64_t)b * Di + i]);
        }
        sc += fmaxf(warp_sum(dot), 0.0f);
    }
    if (lane == 0u) scores[(uint64_t)t * N_max + b] = sc;
}

/* Exact 4-pass 8-bit radix top-K block selection + expansion + tail append (1 block of 256 threads per token) */
static __global__ void qsa_idx_select_expand_kernel(
    int32_t* __restrict__ sel_tokens,
    uint32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    uint32_t sel_stride)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos = (ctrl ? ctrl->pos : pos0) + t;
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks) {
        if (tid == 0u) {
            n_sel_out[t] = pos + 1u;
            is_sparse_out[t] = 0u;
        }
        return;
    }

    __shared__ uint32_t hist[256], gt[256], eq[256], threshold, need;
    __shared__ int32_t chosen_blocks[1024]; /* Supports k_blocks up to 1024 (512 in Qwen4) */
    const float* row = scores + (uint64_t)t * score_stride;

    if (tid == 0u) {
        threshold = 0u;
        need = k_blocks;
    }
    __syncthreads();

    for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        const uint32_t mask = pass ? (0xffffffffu << (shift + 8u)) : 0u;
        hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_blocks; i += 256u) {
            const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
            if ((key & mask) == threshold) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            for (int d = 255; d >= 0; --d) {
                if (hist[d] >= need) {
                    threshold |= ((uint32_t)d << shift);
                    break;
                }
                need -= hist[d];
            }
        }
        __syncthreads();
    }

    const uint32_t chunk = (n_blocks + 255u) / 256u;
    const uint32_t begin = min(n_blocks, tid * chunk);
    const uint32_t end   = min(n_blocks, begin + chunk);
    uint32_t ng = 0u, ne = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
        ng += (key > threshold);
        ne += (key == threshold);
    }
    gt[tid] = ng;
    eq[tid] = ne;
    __syncthreads();
    if (tid == 0u) {
        uint32_t pg = 0u, pe = 0u;
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint32_t g = gt[i], e = eq[i];
            gt[i] = pg;
            eq[i] = pe;
            pg += g;
            pe += e;
        }
    }
    __syncthreads();
    uint32_t g = gt[tid];
    uint32_t e = eq[tid];
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
        if (key > threshold) {
            chosen_blocks[g++] = (int32_t)i;
        } else if (key == threshold) {
            if (e < need) chosen_blocks[k_blocks - need + e] = (int32_t)i;
            ++e;
        }
    }
    __syncthreads();

    const uint32_t n_blk_toks = k_blocks * ratio;
    for (uint32_t i = tid; i < n_blk_toks; i += 256u) {
        sel_tokens[(uint64_t)t * sel_stride + i] = chosen_blocks[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    const uint32_t tail0 = n_blocks * ratio;
    const uint32_t tail_len = (pos + 1u) - tail0;
    for (uint32_t i = tid; i < tail_len; i += 256u) {
        sel_tokens[(uint64_t)t * sel_stride + n_blk_toks + i] = (int32_t)(tail0 + i);
    }
    if (tid == 0u) {
        n_sel_out[t] = n_blk_toks + tail_len;
        is_sparse_out[t] = 1u;
    }
}

template <uint32_t D>
__global__ void qsa_attention_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    uint32_t sel_stride, uint32_t splits, float scale)
{
    const uint32_t h     = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t     = blockIdx.y;
    const uint32_t split = blockIdx.z;
    if (h >= H) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kh   = h / (H / Hkv);
    const uint32_t pos  = (ctrl ? ctrl->pos : pos0) + t;
    const bool sparse   = (is_sparse[t] != 0u);
    const uint32_t n    = sparse ? n_sel[t] : (pos + 1u);
    const uint32_t per  = (n + splits - 1u) / splits;
    const uint32_t j0   = split * per;
    const uint32_t j1   = min(n, j0 + per);

    constexpr uint32_t npt = D >> 5;
    float qv[npt];
    float acc[npt];
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        qv[i] = q[((uint64_t)t * H + h) * D + lane + 32u * i] * scale;
        acc[i] = 0.0f;
    }

    float m = -3e38f;
    float denom = 0.0f;
    for (uint32_t j = j0; j < j1; ++j) {
        const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + j] : j;
        if (p > pos) continue;
        float sc = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            sc += qv[i] * __half2float(kc[((uint64_t)p * Hkv + kh) * D + lane + 32u * i]);
        }
        sc = warp_sum(sc);
        const float nm = fmaxf(m, sc);
        const float corr = expf(m - nm);
        const float w = expf(sc - nm);
        denom = denom * corr + w;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            acc[i] = acc[i] * corr + w * __half2float(vc[((uint64_t)p * Hkv + kh) * D + lane + 32u * i]);
        }
        m = nm;
    }

    if (splits == 1u) {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint64_t idx = ((uint64_t)t * H + h) * D + lane + 32u * i;
            out[idx] = (denom > 0.0f ? (acc[i] / denom) : 0.0f) * dev_sigmoid(gate[idx]);
        }
    } else {
        float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (D + 2u);
        if (lane == 0u) {
            dst[0] = m;
            dst[1] = denom;
        }
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            dst[2u + lane + 32u * i] = acc[i];
        }
    }
}

static __global__ void qsa_attn_merge_kernel(
    float* __restrict__ out,
    const float* __restrict__ partial,
    const float* __restrict__ gate,
    uint32_t H, uint32_t D, uint32_t splits)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (d >= D) return;
    const float* p = partial + ((uint64_t)t * H + h) * splits * (D + 2u);
    float m = -3e38f;
    for (uint32_t s = 0; s < splits; ++s) {
        if (p[s * (D + 2u) + 1u] > 0.0f) {
            m = fmaxf(m, p[s * (D + 2u)]);
        }
    }
    float denom = 0.0f, acc = 0.0f;
    for (uint32_t s = 0; s < splits; ++s) {
        const float* row = p + s * (D + 2u);
        const float w = row[1] > 0.0f ? expf(row[0] - m) : 0.0f;
        denom += row[1] * w;
        acc   += row[2u + d] * w;
    }
    const uint64_t idx = ((uint64_t)t * H + h) * D + d;
    out[idx] = (denom > 0.0f ? (acc / denom) : 0.0f) * dev_sigmoid(gate[idx]);
}

/* ============================================================================
 * 8. Mixture-of-Experts (MoE) Kernels
 * ============================================================================ */

static __global__ void moe_router_topk_kernel(
    int32_t* __restrict__ selected,
    float* __restrict__ weights,
    const float* __restrict__ logits,
    uint32_t NE, uint32_t NS)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ float p[512], maxima[256], red[32];
    __shared__ uint32_t ids[256];

    float mx = -FLT_MAX;
    for (uint32_t e = tid; e < NE; e += 256u) {
        mx = fmaxf(mx, logits[(uint64_t)t * NE + e]);
    }
    maxima[tid] = mx;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    mx = maxima[0];

    float ps = 0.0f;
    for (uint32_t e = tid; e < NE; e += 256u) {
        const float v = expf(logits[(uint64_t)t * NE + e] - mx);
        p[e] = v;
        ps += v;
    }
    const float total = block_sum(ps, red);
    for (uint32_t e = tid; e < NE; e += 256u) p[e] /= total;
    __syncthreads();

    for (uint32_t s = 0; s < NS; ++s) {
        float best = -1.0f;
        uint32_t id = 0xffffffffu;
        for (uint32_t e = tid; e < NE; e += 256u) {
            if (p[e] > best) {
                best = p[e];
                id = e;
            }
        }
        maxima[tid] = best;
        ids[tid] = id;
        __syncthreads();
        for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
            if (tid < stride &&
                (maxima[tid + stride] > maxima[tid] ||
                 (maxima[tid + stride] == maxima[tid] && ids[tid + stride] < ids[tid]))) {
                maxima[tid] = maxima[tid + stride];
                ids[tid] = ids[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0u) {
            selected[(uint64_t)t * NS + s] = (int32_t)ids[0];
            weights[(uint64_t)t * NS + s]  = maxima[0];
            p[ids[0]] = -1.0f;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint32_t s = 0; s < NS; ++s) wsum += weights[(uint64_t)t * NS + s];
        red[0] = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
    }
    __syncthreads();
    if (tid < NS) {
        weights[(uint64_t)t * NS + tid] *= red[0];
    }
}

/* Fused Decode MoE Gate + Up + SwiGLU (routed experts) */
template <uint32_t DTYPE>
__global__ void moe_gate_up_swiglu_kernel(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const int32_t* __restrict__ selected,
    const void* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const void* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t r    = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t slot = blockIdx.y;
    const uint32_t t    = blockIdx.z;
    if (r >= FF || slot >= NS) return;
    const uint32_t e = (uint32_t)selected[(uint64_t)t * NS + slot];
    const float* xt = x + (uint64_t)t * E;

    float g[1], u[1];
    warp_row_dot_multi<DTYPE, 1>(g, gate_data, gate_bs, gate_sc, xt, 1u, r, E, Ep, e, exp_data_stride, exp_scale_stride);
    warp_row_dot_multi<DTYPE, 1>(u, up_data,   up_bs,   up_sc,   xt, 1u, r, E, Ep, e, exp_data_stride, exp_scale_stride);
    if ((threadIdx.x & 31u) == 0u) {
        mid[((uint64_t)t * NS + slot) * FF + r] = dev_silu(g[0]) * u[0];
    }
}

/* Fused Shared Expert Gate + Up + SwiGLU */
template <uint32_t DTYPE, int ROWS>
__global__ void moe_shared_gate_up_swiglu_kernel(
    float* __restrict__ sh_mid,
    const float* __restrict__ x,
    const void* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const void* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t FF, uint32_t E, uint32_t Ep)
{
    const uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (r >= FF) return;
    float g[ROWS], u[ROWS];
    warp_row_dot_multi<DTYPE, ROWS>(g, gate_data, gate_bs, gate_sc, x, T, r, E, Ep);
    warp_row_dot_multi<DTYPE, ROWS>(u, up_data,   up_bs,   up_sc,   x, T, r, E, Ep);
    if ((threadIdx.x & 31u) == 0u) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) sh_mid[(uint64_t)t * FF + r] = dev_silu(g[t]) * u[t];
        }
    }
}

/*
 * Fused Decode MoE Down + Router-Weighted Reduce + Shared Down + HC Stream Inject!
 * Eliminates the intermediate [T, NS+1, E] part buffer completely for T <= 4.
 */
template <uint32_t EXP_DTYPE, uint32_t SH_DTYPE>
__global__ void moe_down_reduce_hc_kernel(
    float* __restrict__ R,
    const float* __restrict__ mid,
    const float* __restrict__ sh_mid,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const void* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_sc,
    const void* __restrict__ sh_data,   const uint8_t* __restrict__ sh_bs,   const float* __restrict__ sh_sc,
    uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (r >= E) return;

    float total = 0.0f;
    for (uint32_t slot = 0; slot < NS; ++slot) {
        const uint32_t e = (uint32_t)selected[(uint64_t)t * NS + slot];
        const float w = router_w[(uint64_t)t * NS + slot];
        const float* mt = mid + ((uint64_t)t * NS + slot) * FF;
        float y[1];
        warp_row_dot_multi<EXP_DTYPE, 1>(y, down_data, down_bs, down_sc, mt, 1u, r, FF, FFp, e, exp_data_stride, exp_scale_stride);
        total += w * y[0];
    }
    {
        float ysh[1];
        warp_row_dot_multi<SH_DTYPE, 1>(ysh, sh_data, sh_bs, sh_sc, sh_mid + (uint64_t)t * FF, 1u, r, FF, sh_FFp);
        total += dev_sigmoid(sh_gate_logit[t]) * ysh[0];
    }
    if ((threadIdx.x & 31u) == 0u) {
        for (uint32_t s = 0; s < hc; ++s) {
            const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] / (float)hc);
            R[((uint64_t)t * hc + s) * E + r] += w_inj * total;
        }
    }
}

/* Prefill MoE helpers: expert routing lists + grouped expert kernels + reduce+HC */
static __global__ void moe_build_lists_kernel(
    int32_t* __restrict__ lists,
    int32_t* __restrict__ counts,
    const int32_t* __restrict__ selected,
    uint32_t pairs, uint32_t NE, uint32_t cap)
{
    __shared__ uint32_t counters[512];
    for (uint32_t e = threadIdx.x; e < NE; e += blockDim.x) counters[e] = 0u;
    __syncthreads();
    for (uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
        const uint32_t e = (uint32_t)selected[p];
        if (e < NE) {
            const uint32_t i = atomicAdd(&counters[e], 1u);
            if (i < cap) lists[(uint64_t)e * cap + i] = (int32_t)p;
        }
    }
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < NE; e += blockDim.x) {
        counts[e] = (int32_t)min(counters[e], cap);
    }
}

/* Grouped Prefill MoE: processes expert `e` across all its assigned (tok, slot) pairs,
 * reusing each loaded weight row across up to 4 tokens in registers (4x DRAM read reduction!).
 */
template <uint32_t DTYPE, bool IS_DOWN>
__global__ void moe_prefill_grouped_kernel(
    float* __restrict__ out,
    const float* __restrict__ x,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const void* __restrict__ w0_data, const uint8_t* __restrict__ w0_bs, const float* __restrict__ w0_sc,
    const void* __restrict__ w1_data, const uint8_t* __restrict__ w1_bs, const float* __restrict__ w1_sc,
    uint32_t NS, uint32_t M, uint32_t K, uint32_t Kp, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t r = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t e = blockIdx.y;
    if (r >= M) return;
    const uint32_t cnt = (uint32_t)counts[e];
    if (cnt == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t idx = 0; idx < cnt; idx += 4u) {
        const uint32_t batch = min(4u, cnt - idx);
        const float* xptr[4];
        int32_t pairs[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < (int)batch) {
                const int32_t p = lists[(uint64_t)e * cap + idx + b];
                pairs[b] = p;
                const uint32_t tok = (uint32_t)p / NS;
                xptr[b] = IS_DOWN ? (x + (uint64_t)(uint32_t)p * K) : (x + (uint64_t)tok * K);
            } else {
                pairs[b] = 0;
                xptr[b] = x;
            }
        }

        float a0[4] = {0, 0, 0, 0};
        float a1[4] = {0, 0, 0, 0};

        if constexpr (DTYPE == Q4GB10_DTYPE_BF16) {
            const __nv_bfloat16* row0 =
                (const __nv_bfloat16*)((const uint8_t*)w0_data + (uint64_t)e * exp_data_stride) + (uint64_t)r * K;
            const __nv_bfloat16* row1 = IS_DOWN ? nullptr :
                (const __nv_bfloat16*)((const uint8_t*)w1_data + (uint64_t)e * exp_data_stride) + (uint64_t)r * K;
            for (uint32_t k = lane * 8u; k < K; k += 256u) {
                const uint4 wv0 = ld_cs_u4(row0 + k);
                const __nv_bfloat162* b0 = (const __nv_bfloat162*)&wv0;
                const float2 g0 = __bfloat1622float2(b0[0]), g1 = __bfloat1622float2(b0[1]);
                const float2 g2 = __bfloat1622float2(b0[2]), g3 = __bfloat1622float2(b0[3]);
                float2 u0, u1, u2, u3;
                if constexpr (!IS_DOWN) {
                    const uint4 wv1 = ld_cs_u4(row1 + k);
                    const __nv_bfloat162* b1 = (const __nv_bfloat162*)&wv1;
                    u0 = __bfloat1622float2(b1[0]); u1 = __bfloat1622float2(b1[1]);
                    u2 = __bfloat1622float2(b1[2]); u3 = __bfloat1622float2(b1[3]);
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < (int)batch) {
                        const float4 x0 = *(const float4*)(xptr[b] + k);
                        const float4 x1 = *(const float4*)(xptr[b] + k + 4u);
                        a0[b] += g0.x * x0.x + g0.y * x0.y + g1.x * x0.z + g1.y * x0.w
                               + g2.x * x1.x + g2.y * x1.y + g3.x * x1.z + g3.y * x1.w;
                        if constexpr (!IS_DOWN) {
                            a1[b] += u0.x * x0.x + u0.y * x0.y + u1.x * x0.z + u1.y * x0.w
                                   + u2.x * x1.x + u2.y * x1.y + u3.x * x1.z + u3.y * x1.w;
                        }
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < (int)batch) {
                    a0[b] = warp_sum(a0[b]);
                    if constexpr (!IS_DOWN) a1[b] = warp_sum(a1[b]);
                }
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            const uint8_t* row0 = (const uint8_t*)w0_data + (uint64_t)e * exp_data_stride + (uint64_t)r * K;
            const float rs0 = w0_sc[(uint64_t)e * exp_scale_stride + r];
            const uint8_t* row1 = IS_DOWN ? nullptr : (const uint8_t*)w1_data + (uint64_t)e * exp_data_stride + (uint64_t)r * K;
            const float rs1 = IS_DOWN ? 1.0f : w1_sc[(uint64_t)e * exp_scale_stride + r];
            for (uint32_t k = lane * 16u; k < K; k += 512u) {
                const uint4 wv0 = ld_cs_u4(row0 + k);
                const uint32_t w0w[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
                float2 f0[8], f1[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    f0[2*i+0] = fp8x2_to_f32x2((uint16_t)(w0w[i] & 0xffffu));
                    f0[2*i+1] = fp8x2_to_f32x2((uint16_t)(w0w[i] >> 16));
                }
                if constexpr (!IS_DOWN) {
                    const uint4 wv1 = ld_cs_u4(row1 + k);
                    const uint32_t w1w[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        f1[2*i+0] = fp8x2_to_f32x2((uint16_t)(w1w[i] & 0xffffu));
                        f1[2*i+1] = fp8x2_to_f32x2((uint16_t)(w1w[i] >> 16));
                    }
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < (int)batch) {
                        const float* xt = xptr[b] + k;
                        const float4 x0 = *(const float4*)(xt + 0u), x1 = *(const float4*)(xt + 4u);
                        const float4 x2 = *(const float4*)(xt + 8u), x3 = *(const float4*)(xt + 12u);
                        a0[b] += f0[0].x*x0.x + f0[0].y*x0.y + f0[1].x*x0.z + f0[1].y*x0.w
                               + f0[2].x*x1.x + f0[2].y*x1.y + f0[3].x*x1.z + f0[3].y*x1.w
                               + f0[4].x*x2.x + f0[4].y*x2.y + f0[5].x*x2.z + f0[5].y*x2.w
                               + f0[6].x*x3.x + f0[6].y*x3.y + f0[7].x*x3.z + f0[7].y*x3.w;
                        if constexpr (!IS_DOWN) {
                            a1[b] += f1[0].x*x0.x + f1[0].y*x0.y + f1[1].x*x0.z + f1[1].y*x0.w
                                   + f1[2].x*x1.x + f1[2].y*x1.y + f1[3].x*x1.z + f1[3].y*x1.w
                                   + f1[4].x*x2.x + f1[4].y*x2.y + f1[5].x*x2.z + f1[5].y*x2.w
                                   + f1[6].x*x3.x + f1[6].y*x3.y + f1[7].x*x3.z + f1[7].y*x3.w;
                        }
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < (int)batch) {
                    a0[b] = warp_sum(a0[b]) * rs0;
                    if constexpr (!IS_DOWN) a1[b] = warp_sum(a1[b]) * rs1;
                }
            }
        } else if constexpr (DTYPE == Q4GB10_DTYPE_NVFP4) {
            const uint8_t* rq0 = (const uint8_t*)w0_data + (uint64_t)e * exp_data_stride + (uint64_t)r * (Kp >> 1);
            const uint8_t* sb0 = w0_bs + (uint64_t)e * exp_scale_stride;
            const float gs0 = w0_sc[e];
            const uint8_t* rq1 = IS_DOWN ? nullptr : (const uint8_t*)w1_data + (uint64_t)e * exp_data_stride + (uint64_t)r * (Kp >> 1);
            const uint8_t* sb1 = IS_DOWN ? nullptr : w1_bs + (uint64_t)e * exp_scale_stride;
            const float gs1 = IS_DOWN ? 1.0f : w1_sc[e];
            const uint64_t J = Kp >> 4;
            for (uint32_t k = lane * 32u; k < K; k += 1024u) {
                const uint64_t j0 = k >> 4;
                const uint64_t off0 = q4gb10_nvfp4_scale_offset(r, j0, J);
                const uint64_t off1 = q4gb10_nvfp4_scale_offset(r, j0 + 1u, J);

                const uint4 q0 = ld_cs_u4(rq0 + (k >> 1));
                const float s0a = e4m3_to_f32(sb0[off0]), s0b = e4m3_to_f32(sb0[off1]);
                float2 w0a[8], w0b[8];
                w0a[0]=fp4x2_to_f32x2(q0.x);     w0a[1]=fp4x2_to_f32x2(q0.x>>8);
                w0a[2]=fp4x2_to_f32x2(q0.x>>16); w0a[3]=fp4x2_to_f32x2(q0.x>>24);
                w0a[4]=fp4x2_to_f32x2(q0.y);     w0a[5]=fp4x2_to_f32x2(q0.y>>8);
                w0a[6]=fp4x2_to_f32x2(q0.y>>16); w0a[7]=fp4x2_to_f32x2(q0.y>>24);
                w0b[0]=fp4x2_to_f32x2(q0.z);     w0b[1]=fp4x2_to_f32x2(q0.z>>8);
                w0b[2]=fp4x2_to_f32x2(q0.z>>16); w0b[3]=fp4x2_to_f32x2(q0.z>>24);
                w0b[4]=fp4x2_to_f32x2(q0.w);     w0b[5]=fp4x2_to_f32x2(q0.w>>8);
                w0b[6]=fp4x2_to_f32x2(q0.w>>16); w0b[7]=fp4x2_to_f32x2(q0.w>>24);

                float s1a = 0.0f, s1b = 0.0f;
                float2 w1a[8], w1b[8];
                if constexpr (!IS_DOWN) {
                    const uint4 q1 = ld_cs_u4(rq1 + (k >> 1));
                    s1a = e4m3_to_f32(sb1[off0]); s1b = e4m3_to_f32(sb1[off1]);
                    w1a[0]=fp4x2_to_f32x2(q1.x);     w1a[1]=fp4x2_to_f32x2(q1.x>>8);
                    w1a[2]=fp4x2_to_f32x2(q1.x>>16); w1a[3]=fp4x2_to_f32x2(q1.x>>24);
                    w1a[4]=fp4x2_to_f32x2(q1.y);     w1a[5]=fp4x2_to_f32x2(q1.y>>8);
                    w1a[6]=fp4x2_to_f32x2(q1.y>>16); w1a[7]=fp4x2_to_f32x2(q1.y>>24);
                    w1b[0]=fp4x2_to_f32x2(q1.z);     w1b[1]=fp4x2_to_f32x2(q1.z>>8);
                    w1b[2]=fp4x2_to_f32x2(q1.z>>16); w1b[3]=fp4x2_to_f32x2(q1.z>>24);
                    w1b[4]=fp4x2_to_f32x2(q1.w);     w1b[5]=fp4x2_to_f32x2(q1.w>>8);
                    w1b[6]=fp4x2_to_f32x2(q1.w>>16); w1b[7]=fp4x2_to_f32x2(q1.w>>24);
                }

                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (b < (int)batch) {
                        const float* xt = xptr[b] + k;
                        const float4 xa0=*(const float4*)(xt+0u),  xa1=*(const float4*)(xt+4u);
                        const float4 xa2=*(const float4*)(xt+8u),  xa3=*(const float4*)(xt+12u);
                        const float4 xb0=*(const float4*)(xt+16u), xb1=*(const float4*)(xt+20u);
                        const float4 xb2=*(const float4*)(xt+24u), xb3=*(const float4*)(xt+28u);
                        const float p0a = w0a[0].x*xa0.x+w0a[0].y*xa0.y+w0a[1].x*xa0.z+w0a[1].y*xa0.w
                                        + w0a[2].x*xa1.x+w0a[2].y*xa1.y+w0a[3].x*xa1.z+w0a[3].y*xa1.w
                                        + w0a[4].x*xa2.x+w0a[4].y*xa2.y+w0a[5].x*xa2.z+w0a[5].y*xa2.w
                                        + w0a[6].x*xa3.x+w0a[6].y*xa3.y+w0a[7].x*xa3.z+w0a[7].y*xa3.w;
                        const float p0b = w0b[0].x*xb0.x+w0b[0].y*xb0.y+w0b[1].x*xb0.z+w0b[1].y*xb0.w
                                        + w0b[2].x*xb1.x+w0b[2].y*xb1.y+w0b[3].x*xb1.z+w0b[3].y*xb1.w
                                        + w0b[4].x*xb2.x+w0b[4].y*xb2.y+w0b[5].x*xb2.z+w0b[5].y*xb2.w
                                        + w0b[6].x*xb3.x+w0b[6].y*xb3.y+w0b[7].x*xb3.z+w0b[7].y*xb3.w;
                        a0[b] += p0a * s0a + p0b * s0b;
                        if constexpr (!IS_DOWN) {
                            const float p1a = w1a[0].x*xa0.x+w1a[0].y*xa0.y+w1a[1].x*xa0.z+w1a[1].y*xa0.w
                                            + w1a[2].x*xa1.x+w1a[2].y*xa1.y+w1a[3].x*xa1.z+w1a[3].y*xa1.w
                                            + w1a[4].x*xa2.x+w1a[4].y*xa2.y+w1a[5].x*xa2.z+w1a[5].y*xa2.w
                                            + w1a[6].x*xa3.x+w1a[6].y*xa3.y+w1a[7].x*xa3.z+w1a[7].y*xa3.w;
                            const float p1b = w1b[0].x*xb0.x+w1b[0].y*xb0.y+w1b[1].x*xb0.z+w1b[1].y*xb0.w
                                            + w1b[2].x*xb1.x+w1b[2].y*xb1.y+w1b[3].x*xb1.z+w1b[3].y*xb1.w
                                            + w1b[4].x*xb2.x+w1b[4].y*xb2.y+w1b[5].x*xb2.z+w1b[5].y*xb2.w
                                            + w1b[6].x*xb3.x+w1b[6].y*xb3.y+w1b[7].x*xb3.z+w1b[7].y*xb3.w;
                            a1[b] += p1a * s1a + p1b * s1b;
                        }
                    }
                }
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < (int)batch) {
                    a0[b] = warp_sum(a0[b]) * gs0;
                    if constexpr (!IS_DOWN) a1[b] = warp_sum(a1[b]) * gs1;
                }
            }
        }

        if (lane == 0u) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < (int)batch) {
                    out[(uint64_t)(uint32_t)pairs[b] * M + r] = IS_DOWN ? a0[b] : (dev_silu(a0[b]) * a1[b]);
                }
            }
        }
    }
}

static __global__ void swiglu_mul_kernel(float* __restrict__ out, const float* __restrict__ gate, const float* __restrict__ up, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = dev_silu(gate[i]) * up[i];
}

static __global__ void moe_reduce_hc_kernel(
    float* __restrict__ R,
    const float* __restrict__ part,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t NS, uint32_t E, uint32_t hc)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= E) return;
    float v = 0.0f;
    for (uint32_t s = 0; s < NS; ++s) {
        v += router_w[(uint64_t)t * NS + s] * part[((uint64_t)t * NS + s) * E + d];
    }
    v += dev_sigmoid(sh_gate_logit[t]) * sh_out[(uint64_t)t * E + d];
    for (uint32_t s = 0; s < hc; ++s) {
        const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] / (float)hc);
        R[((uint64_t)t * hc + s) * E + d] += w_inj * v;
    }
}

/* ============================================================================
 * 9. MTP (Multi-Token Prediction) Kernels
 * ============================================================================ */

/*
 * Normalize embed(next_tokens[t]) with pre_fc_norm_embedding (len E),
 * and normalize R_pre[t, 0..hc*E-1] with pre_fc_norm_hidden (SINGLE RMS over ALL hc*E elements!).
 * Grid: (2, T), Block: 256. blockIdx.x == 0 => embedding, blockIdx.x == 1 => hidden.
 */
static __global__ void mtp_prep_norms_kernel(
    float* __restrict__ en_out,
    float* __restrict__ hn_out,
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ next_tokens,
    const float* __restrict__ R_pre,
    const float* __restrict__ ge,
    const float* __restrict__ gh,
    uint32_t E, uint32_t hc, uint32_t vocab_size, float eps)
{
    const uint32_t is_hid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    __shared__ float red[32];

    if (!is_hid) {
        int32_t tok = next_tokens[t];
        if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;
        const __nv_bfloat16* erow = embed + (uint64_t)(uint32_t)tok * E;
        float ss = 0.0f;
        for (uint32_t i = tid; i < E; i += blockDim.x) {
            const float v = __bfloat162float(erow[i]);
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E; i += blockDim.x) {
            en_out[(uint64_t)t * E + i] = __bfloat162float(erow[i]) * inv * ge[i];
        }
    } else {
        const uint32_t hc_dim = hc * E;
        const float* rrow = R_pre + (uint64_t)t * hc_dim;
        float ss = 0.0f;
        for (uint32_t i = tid; i < hc_dim; i += blockDim.x) {
            const float v = rrow[i];
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)hc_dim + eps);
        for (uint32_t i = tid; i < hc_dim; i += blockDim.x) {
            hn_out[(uint64_t)t * hc_dim + i] = rrow[i] * inv * gh[i];
        }
    }
}

static __global__ void mtp_combine_streams_kernel(
    float* __restrict__ mtp_R,
    const float* __restrict__ ep,
    const float* __restrict__ hp,
    uint32_t T, uint32_t E, uint32_t hc)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)T * hc * E;
    if (i >= total) return;
    const uint32_t d = (uint32_t)(i % E);
    const uint32_t t = (uint32_t)(i / ((uint64_t)hc * E));
    mtp_R[i] = ep[(uint64_t)t * E + d] + hp[i];
}

/* ============================================================================
 * 10. On-GPU Argmax (Zero Full-Logit D2H Copy in Decode!)
 * ============================================================================ */

struct MaxPair {
    float   val;
    int32_t idx;
};

static __global__ void argmax_stage1_kernel(
    MaxPair* __restrict__ partials,
    const float* __restrict__ logits,
    uint32_t vocab_size, uint32_t blocks_per_row)
{
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const float* row = logits + (uint64_t)t * vocab_size;
    const uint32_t start = blockIdx.x * 4096u;
    const uint32_t end = min(vocab_size, start + 4096u);

    MaxPair best = {-FLT_MAX, 0};
    for (uint32_t i = start + tid; i < end; i += 256u) {
        const float v = row[i];
        if (v > best.val || (v == best.val && (int32_t)i < best.idx)) {
            best.val = v;
            best.idx = (int32_t)i;
        }
    }
    __shared__ MaxPair smem[256];
    smem[tid] = best;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const MaxPair o = smem[tid + s];
            if (o.val > smem[tid].val || (o.val == smem[tid].val && o.idx < smem[tid].idx)) {
                smem[tid] = o;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) partials[(uint64_t)t * blocks_per_row + blockIdx.x] = smem[0];
}

static __global__ void argmax_stage2_kernel(
    int32_t* __restrict__ out_tokens,
    const MaxPair* __restrict__ partials,
    uint32_t blocks_per_row)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const MaxPair* row = partials + (uint64_t)t * blocks_per_row;
    MaxPair best = {-FLT_MAX, 0};
    for (uint32_t i = tid; i < blocks_per_row; i += 256u) {
        const MaxPair p = row[i];
        if (p.val > best.val || (p.val == best.val && p.idx < best.idx)) {
            best = p;
        }
    }
    __shared__ MaxPair smem[256];
    smem[tid] = best;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            const MaxPair o = smem[tid + s];
            if (o.val > smem[tid].val || (o.val == smem[tid].val && o.idx < smem[tid].idx)) {
                smem[tid] = o;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) out_tokens[t] = smem[0].idx;
}

} /* namespace qwen4 */
