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

struct MtpCycleInput {
    int32_t  cur_tok;
    uint32_t pos0;
    uint32_t pad0;
    uint32_t pad1;
};

struct MtpCycleState {
    int32_t  vtoks[4];      /* [0] = cur_tok, [1..kd] = GPU-written drafts */
    int32_t  ver_argmax[4]; /* [0..kd] = GPU-written target verify argmax */
    uint32_t pos0;          /* starting trunk pos for this cycle */
    uint32_t n_acc;         /* accepted draft count [0..kd] */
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

/* Single-token on-GPU PLE N-gram hash + 16-row BF16 gather (CUDA Graph safe, ZERO local spills!) */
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
    __shared__ int32_t  s_ctx[8];
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    if (threadIdx.x == 0u) {
        bool cut = false;
        const int32_t tok = ctrl->token_id;
        s_ctx[0] = tok;
        for (uint32_t s = 1; s < ngram_size; ++s) {
            const int32_t t = cut ? ple_eos_id : ple_prev[s - 1u];
            cut = cut || (t == ple_eos_id);
            s_ctx[s] = cut ? ple_eos_id : t;
        }
        for (uint32_t n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)s_ctx[0] * (uint64_t)multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)s_ctx[j] * (uint64_t)multipliers[j];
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

/* Batch PLE hash (1 thread sequential over T, with up to 3 snapshots for MTP rollback, ZERO local spills!) */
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
    __shared__ int32_t s_prev[8];
    __shared__ int32_t s_ctx[8];
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    for (uint32_t s = 0; s < ngram_size; ++s) s_prev[s] = ple_prev[s];

    for (uint32_t ti = 0; ti < T; ++ti) {
        bool cut = false;
        const int32_t tok = tokens[ti];
        s_ctx[0] = tok;
        for (uint32_t s = 1; s < ngram_size; ++s) {
            const int32_t t = cut ? ple_eos_id : s_prev[s - 1u];
            cut = cut || (t == ple_eos_id);
            s_ctx[s] = cut ? ple_eos_id : t;
        }
        for (uint32_t n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)s_ctx[0] * (uint64_t)multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)s_ctx[j] * (uint64_t)multipliers[j];
            }
            for (uint32_t g = 0; g < heads_per_ngram; ++g) {
                const uint32_t h = (n - 2u) * heads_per_ngram + g;
                row_ids[(uint64_t)ti * n_heads + h] =
                    (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
            }
        }
        for (int s = (int)ngram_size - 1; s > 0; --s) s_prev[s] = s_prev[s - 1];
        s_prev[0] = tok;
        if (snap0 && ti == 0u) for (uint32_t s = 0; s < ngram_size; ++s) snap0[s] = s_prev[s];
        if (snap1 && ti == 1u) for (uint32_t s = 0; s < ngram_size; ++s) snap1[s] = s_prev[s];
        if (snap2 && ti == 2u) for (uint32_t s = 0; s < ngram_size; ++s) snap2[s] = s_prev[s];
    }
    for (uint32_t s = 0; s < ngram_size; ++s) ple_prev[s] = s_prev[s];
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

/* Spill-free 9-register dilated PLE conv (K=4, dilation=3, ZERO local memory usage!) */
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

    /* Fast spill-free 9-register path for Qwen4 K=4, dilation=3 (H=9) */
    if (K == 4u && dilation == 3u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        float s0 = history[0ull * C + c], s1 = history[1ull * C + c], s2 = history[2ull * C + c];
        float s3 = history[3ull * C + c], s4 = history[4ull * C + c], s5 = history[5ull * C + c];
        float s6 = history[6ull * C + c], s7 = history[7ull * C + c], s8 = history[8ull * C + c];

        for (uint32_t t = 0; t < T; ++t) {
            const uint64_t p = (uint64_t)t * C + c;
            const float cur = normed[p];
            const float v = fmaf(tw.w, cur, fmaf(tw.z, s6, fmaf(tw.y, s3, tw.x * s0)));
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
            R[p] += gated[p] + dev_silu(v);
            if (snap0 && t == 0u) {
                snap0[0ull*C+c]=s0; snap0[1ull*C+c]=s1; snap0[2ull*C+c]=s2;
                snap0[3ull*C+c]=s3; snap0[4ull*C+c]=s4; snap0[5ull*C+c]=s5;
                snap0[6ull*C+c]=s6; snap0[7ull*C+c]=s7; snap0[8ull*C+c]=s8;
            }
            if (snap1 && t == 1u) {
                snap1[0ull*C+c]=s0; snap1[1ull*C+c]=s1; snap1[2ull*C+c]=s2;
                snap1[3ull*C+c]=s3; snap1[4ull*C+c]=s4; snap1[5ull*C+c]=s5;
                snap1[6ull*C+c]=s6; snap1[7ull*C+c]=s7; snap1[8ull*C+c]=s8;
            }
            if (snap2 && t == 2u) {
                snap2[0ull*C+c]=s0; snap2[1ull*C+c]=s1; snap2[2ull*C+c]=s2;
                snap2[3ull*C+c]=s3; snap2[4ull*C+c]=s4; snap2[5ull*C+c]=s5;
                snap2[6ull*C+c]=s6; snap2[7ull*C+c]=s7; snap2[8ull*C+c]=s8;
            }
        }
        history[0ull*C+c]=s0; history[1ull*C+c]=s1; history[2ull*C+c]=s2;
        history[3ull*C+c]=s3; history[4ull*C+c]=s4; history[5ull*C+c]=s5;
        history[6ull*C+c]=s6; history[7ull*C+c]=s7; history[8ull*C+c]=s8;
        return;
    }

    /* Fallback directly in global memory (never hit in Qwen4, zero local-memory spill) */
    const uint32_t H = (K - 1u) * dilation;
    for (uint32_t t = 0; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float cur = normed[p];
        float v = w[(uint64_t)c * K + (K - 1u)] * cur;
        for (uint32_t i = 0; i + 1u < K; ++i) {
            v += w[(uint64_t)c * K + i] * history[(uint64_t)(i * dilation) * C + c];
        }
        for (uint32_t i = 0; i + 1u < H; ++i) history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
        history[(uint64_t)(H - 1u) * C + c] = cur;
        R[p] += gated[p] + dev_silu(v);
        if (snap0 && t == 0u) for (uint32_t i = 0; i < H; ++i) snap0[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        if (snap1 && t == 1u) for (uint32_t i = 0; i < H; ++i) snap1[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        if (snap2 && t == 2u) for (uint32_t i = 0; i < H; ++i) snap2[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
    }
}

/* ============================================================================
 * 5. Hyper-Connections (HC) Kernels (128-bit float4 Vectorized + Fused Pack)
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

    if ((E & 3u) == 0u) {
        const uint32_t E4 = E >> 2;
        const float4* R4 = (const float4*)(R + base);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        float ss = 0.0f;
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 v = R4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 v = R4[i];
            const float4 g = g4[i];
            x4[i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
        }
    } else {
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
}

/* Fused HC residual combine + next sub-block grouped RMSNorm (128-bit float4 vectorized!) */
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

    if ((E & 3u) == 0u) {
        const uint32_t E4 = E >> 2;
        float4* R4 = (float4*)(R + base);
        const float4* b4 = (const float4*)(blk + (uint64_t)t * E);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        float ss = 0.0f;
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 rv = R4[i];
            const float4 bv = b4[i];
            const float4 nv = make_float4(fmaf(w_inj, bv.x, rv.x), fmaf(w_inj, bv.y, rv.y),
                                          fmaf(w_inj, bv.z, rv.z), fmaf(w_inj, bv.w, rv.w));
            R4[i] = nv;
            ss = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, ss))));
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 nv = R4[i];
            const float4 g = g4[i];
            x4[i] = make_float4(nv.x * inv * g.x, nv.y * inv * g.y, nv.z * inv * g.z, nv.w * inv * g.w);
        }
    } else {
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
}

static __global__ void hc_lo_act_kernel(float* __restrict__ lo, uint64_t n, uint32_t hc) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        lo[i] = dev_silu(lo[i] / (float)hc);
    }
}

/* Fused HC down (FP8_ROW) + inline silu(v/hc) + optional hc_inject (BF16) in ONE kernel launch!
 * Eliminates 81 hc_lo_act + 80 hc_inject launches/tok AND hides inject behind hc_down!
 * Grid = rank + (has_inject ? hc : 0), Block = 256 (8 warps/CTA). */
template <int ROWS>
__global__ void __launch_bounds__(256) hc_down_act_inject_kernel(
    float* __restrict__ lo_out,
    float* __restrict__ inj_out,
    const uint8_t* __restrict__ down_data,
    const float* __restrict__ down_scales,
    const __nv_bfloat16* __restrict__ inj_data,
    const float* __restrict__ xn,
    uint32_t T, uint32_t rank, uint32_t hc, uint32_t K)
{
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    const bool is_inj = (bid >= rank);
    if (!is_inj) {
        const uint32_t r = bid;
        const uint8_t* row = down_data + (uint64_t)r * K;
        const float rscale = down_scales[r];
        for (uint32_t k = tid * 16u; k < K; k += 256u * 16u) {
            const uint4 wv = ld_cs_u4(row + k);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = xn + (uint64_t)t * K + k;
                    acc[t] += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
                    acc[t] += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
                    acc[t] += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
                    acc[t] += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
                }
            }
        }
        __shared__ float smem[ROWS][8];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                float v = warp_sum(acc[t]);
                if (lane == 0u) smem[t][warp] = v;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            const float inv_hc = 1.0f / (float)hc;
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) s += smem[t][w];
                    lo_out[(uint64_t)t * rank + r] = dev_silu(s * rscale * inv_hc);
                }
            }
        }
    } else if (inj_data != nullptr && inj_out != nullptr) {
        const uint32_t r = bid - rank;
        if (r >= hc) return;
        const __nv_bfloat16* row = inj_data + (uint64_t)r * K;
        for (uint32_t k = tid * 8u; k < K; k += 256u * 8u) {
            const uint4 wv = ld_cs_u4(row + k);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = xn + (uint64_t)t * K + k;
                    acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                }
            }
        }
        __shared__ float smem[ROWS][8];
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
                    for (int w = 0; w < 8; ++w) s += smem[t][w];
                    inj_out[(uint64_t)t * hc + r] = s;
                }
            }
        }
    }
}

static __global__ void hc_mix_rows_kernel(
    float* __restrict__ mixed,
    const float* __restrict__ up_logits,
    const float* __restrict__ xn,
    uint32_t E, uint32_t hc)
{
    const uint32_t t = blockIdx.y;
    const float inv_hc = 1.0f / (float)hc;
    if ((E & 3u) == 0u) {
        const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t E4 = E >> 2;
        if (d4 >= E4) return;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t s = 0; s < hc; ++s) {
            const uint64_t off4 = ((uint64_t)t * hc + s) * E4 + d4;
            const float4 u = ((const float4*)up_logits)[off4];
            const float4 x = ((const float4*)xn)[off4];
            a0 = fmaf(dev_sigmoid(u.x), x.x, a0);
            a1 = fmaf(dev_sigmoid(u.y), x.y, a1);
            a2 = fmaf(dev_sigmoid(u.z), x.z, a2);
            a3 = fmaf(dev_sigmoid(u.w), x.w, a3);
        }
        ((float4*)mixed)[(uint64_t)t * E4 + d4] = make_float4(a0 * inv_hc, a1 * inv_hc, a2 * inv_hc, a3 * inv_hc);
    } else {
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d >= E) return;
        float acc = 0.0f;
        for (uint32_t s = 0; s < hc; ++s) {
            const uint64_t idx = ((uint64_t)t * hc + s) * E + d;
            acc += dev_sigmoid(up_logits[idx]) * xn[idx];
        }
        mixed[(uint64_t)t * E + d] = acc * inv_hc;
    }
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

/* Packed GDN in_proj_a + in_proj_b (BF16) in ONE launch (grid = 2*Hv = 64 CTAs on 48 SMs!) */
template <int ROWS>
__global__ void __launch_bounds__(128) gdn_ab_proj_bf16_kernel(
    float* __restrict__ ga_out,
    float* __restrict__ gb_out,
    const __nv_bfloat16* __restrict__ wa_data,
    const __nv_bfloat16* __restrict__ wb_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t Hv, uint32_t K)
{
    const uint32_t bid = blockIdx.x;
    const bool is_b = (bid >= Hv);
    const uint32_t r = is_b ? (bid - Hv) : bid;
    if (r >= Hv) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const __nv_bfloat16* row = (is_b ? wb_data : wa_data) + (uint64_t)r * K;
    float* dst = is_b ? gb_out : ga_out;

    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    for (uint32_t k = tid * 8u; k < K; k += 128u * 8u) {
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
    if (tid == 0u) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                dst[(uint64_t)t * Hv + r] = smem[t][0] + smem[t][1] + smem[t][2] + smem[t][3];
            }
        }
    }
}

/* Spill-free 3-register GDN conv1d + SiLU (K=4, ZERO local memory usage!) */
static __global__ void gdn_conv_silu_kernel(
    float* __restrict__ x,
    float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C, uint32_t K,
    float* __restrict__ snap0, float* __restrict__ snap1, float* __restrict__ snap2)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    if (K == 4u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        float h0 = history[0ull * C + c];
        float h1 = history[1ull * C + c];
        float h2 = history[2ull * C + c];
        for (uint32_t t = 0; t < T; ++t) {
            const uint64_t p = (uint64_t)t * C + c;
            const float raw = x[p];
            const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
            h0 = h1; h1 = h2; h2 = raw;
            x[p] = dev_silu(v);
            if (snap0 && t == 0u) { snap0[0ull*C+c]=h0; snap0[1ull*C+c]=h1; snap0[2ull*C+c]=h2; }
            if (snap1 && t == 1u) { snap1[0ull*C+c]=h0; snap1[1ull*C+c]=h1; snap1[2ull*C+c]=h2; }
            if (snap2 && t == 2u) { snap2[0ull*C+c]=h0; snap2[1ull*C+c]=h1; snap2[2ull*C+c]=h2; }
        }
        history[0ull * C + c] = h0;
        history[1ull * C + c] = h1;
        history[2ull * C + c] = h2;
        return;
    }
    for (uint32_t t = 0; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float raw = x[p];
        float v = w[(uint64_t)c * K + (K - 1u)] * raw;
        for (uint32_t i = 0; i + 1u < K; ++i) v += w[(uint64_t)c * K + i] * history[(uint64_t)i * C + c];
        for (uint32_t i = 0; i + 2u < K; ++i) history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
        history[(uint64_t)(K - 2u) * C + c] = raw;
        x[p] = dev_silu(v);
        if (snap0 && t == 0u) for (uint32_t i = 0; i + 1u < K; ++i) snap0[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        if (snap1 && t == 1u) for (uint32_t i = 0; i + 1u < K; ++i) snap1[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        if (snap2 && t == 2u) for (uint32_t i = 0; i + 1u < K; ++i) snap2[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
    }
}

static __global__ void gdn_prep_kernel(
    float* __restrict__ qkv,
    float* __restrict__ a,
    float* __restrict__ b,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t Hk, uint32_t Hv, uint32_t D,
    float* __restrict__ rec_k = nullptr,
    float* __restrict__ rec_decay = nullptr)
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
        const float kn = k[i] * ks;
        k[i] = kn;
        if (rec_k) {
            rec_k[((uint64_t)t * Hk + h) * D + lane * npt + i] = kn;
        }
    }
    if (h == 0u) {
        for (uint32_t j = lane; j < Hv; j += 32u) {
            const uint64_t p = (uint64_t)t * Hv + j;
            const float dec = expf(neg_exp_A[j] * dev_softplus(a[p] + dt_bias[j]));
            a[p] = dec;
            b[p] = dev_sigmoid(b[p]);
            if (rec_decay) rec_decay[p] = dec;
        }
    }
}

/* GDN FP32 recurrent state scan [Hv, Dv, Dk] (note state stored as [h][dv][dk] for coalesced k-reads).
 * When VERIFY_ONLY == true (Hyperflare compact rank-one recovery):
 *   - Reads base state ONCE without mutating DRAM!
 *   - Propagates state in registers across T=K+1 verify tokens.
 *   - Records compact FP32 delta_v = (v - S k) * beta into rec_delta (~491 KB/tok across 30 layers).
 *   - Uses exact __fmul_rn + fmaf matching gdn_commit_recovery_kernel for 0.000e+00 bit-exactness! */
template <uint32_t ROWS, uint32_t D, bool VERIFY_ONLY = false>
__global__ void gdn_scan_kernel(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled,
    float* __restrict__ rec_delta = nullptr)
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
        if constexpr (npt == 4u) {
            const float4 sv = *(const float4*)(state + idx + (uint64_t)r * D);
            s[r][0] = sv.x; s[r][1] = sv.y; s[r][2] = sv.z; s[r][3] = sv.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[r][i] = state[idx + (uint64_t)r * D + i];
            }
        }
    }

    for (uint32_t t = 0; t < T; ++t) {
        const float* q = qkv + (uint64_t)t * C + kh * D + k0;
        const float* k = q + Hk * D;
        const float decay = a[(uint64_t)t * Hv + h];
        const float beta  = b[(uint64_t)t * Hv + h];
        float qv[npt], kv[npt];
        if constexpr (npt == 4u) {
            const float4 q4 = *(const float4*)q;
            const float4 k4 = *(const float4*)k;
            qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
            kv[0] = k4.x; kv[1] = k4.y; kv[2] = k4.z; kv[3] = k4.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) { qv[i] = q[i]; kv[i] = k[i]; }
        }
        #pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            const float v = qkv[(uint64_t)t * C + 2u * Hk * D + h * D + dv + r];
            float u = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[r][i] = __fmul_rn(s[r][i], decay);
                u = fmaf(s[r][i], kv[i], u);
            }
            const float delta = (v - warp_sum(u)) * beta;
            float o = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[r][i] = fmaf(kv[i], delta, s[r][i]);
                o = fmaf(s[r][i], qv[i], o);
            }
            o = warp_sum(o);
            if (lane == 0u) {
                out[((uint64_t)t * Hv + h) * D + dv + r] = o;
                if constexpr (VERIFY_ONLY) {
                    rec_delta[((uint64_t)t * Hv + h) * D + dv + r] = delta;
                }
            }
        }
    }

    if constexpr (!VERIFY_ONLY) {
        #pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            if constexpr (npt == 4u) {
                *(float4*)(state + idx + (uint64_t)r * D) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            } else {
                #pragma unroll
                for (uint32_t i = 0; i < npt; ++i) {
                    state[idx + (uint64_t)r * D + i] = s[r][i];
                }
            }
        }
    }
}

/* Single-launch multi-layer compact rank-one GDN state commit for MTP (CUDA-Graph safe!).
 * Replays ONLY the accepted prefix t = 0 .. (*d_n_acc) in exact forward order across ALL GDN layers.
 * Grid = (D / 4, num_gdn_layers * Hv), Block = 128 (4 warps = 4 dv rows/CTA). */
template <uint32_t D>
__global__ void __launch_bounds__(128) gdn_commit_recovery_kernel(
    float* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta, /* [num_gdn_layers, 4, Hv, D] */
    const float* __restrict__ rec_k,     /* [num_gdn_layers, 4, Hk, D] */
    const float* __restrict__ rec_decay, /* [num_gdn_layers, 4, Hv] */
    const uint32_t* __restrict__ d_n_acc,
    uint32_t Hk, uint32_t Hv)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (dv >= D) return;
    const uint32_t g  = blockIdx.y / Hv;
    const uint32_t h  = blockIdx.y % Hv;
    const uint32_t lane = threadIdx.x & 31u;
    constexpr uint32_t npt = D >> 5;
    const uint32_t k0 = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint32_t n_commit = d_n_acc[0] + 1u;

    float* state = state_ptrs[g];
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;

    float s[npt];
    if constexpr (npt == 4u) {
        const float4 sv = *(const float4*)(state + idx);
        s[0] = sv.x; s[1] = sv.y; s[2] = sv.z; s[3] = sv.w;
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) s[i] = state[idx + i];
    }

    const uint64_t dec_base = (uint64_t)g * 4ull * Hv;
    const uint64_t del_base = (uint64_t)g * 4ull * Hv * D;
    const uint64_t k_base   = (uint64_t)g * 4ull * Hk * D;

    for (uint32_t t = 0; t < n_commit; ++t) {
        const float decay = rec_decay[dec_base + (uint64_t)t * Hv + h];
        const float delta = rec_delta[del_base + ((uint64_t)t * Hv + h) * D + dv];
        const float* kp   = rec_k + k_base + ((uint64_t)t * Hk + kh) * D + k0;
        if constexpr (npt == 4u) {
            const float4 kv = *(const float4*)kp;
            s[0] = fmaf(kv.x, delta, __fmul_rn(s[0], decay));
            s[1] = fmaf(kv.y, delta, __fmul_rn(s[1], decay));
            s[2] = fmaf(kv.z, delta, __fmul_rn(s[2], decay));
            s[3] = fmaf(kv.w, delta, __fmul_rn(s[3], decay));
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[i] = fmaf(kp[i], delta, __fmul_rn(s[i], decay));
            }
        }
    }

    if constexpr (npt == 4u) {
        *(float4*)(state + idx) = make_float4(s[0], s[1], s[2], s[3]);
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) state[idx + i] = s[i];
    }
}

/* Single-launch GPU restore of GDN conv1d history + PLE history/prev + MTP tail_R (CUDA-Graph safe!).
 * Runs conditionally on device using n_acc = d_n_acc[0] without any host sync or per-layer memcpy loop. */
static __global__ void mtp_commit_conv_ple_tail_kernel(
    float* const* __restrict__ lin_hist_ptrs,
    float* const* __restrict__ snap_hist_ptrs, /* [MAX_MTP_DEPTH * num_gdn_layers] */
    uint32_t num_gdn_layers,
    uint32_t lin_hist_elems,
    float* __restrict__ ple_hist,
    float* const* __restrict__ snap_ple_hist_ptrs, /* [MAX_MTP_DEPTH] */
    uint32_t ple_hist_elems,
    int32_t* __restrict__ ple_prev,
    int32_t* const* __restrict__ snap_ple_prev_ptrs, /* [MAX_MTP_DEPTH] */
    uint32_t ple_prev_elems,
    float* __restrict__ mtp_tail_R,
    const float* __restrict__ mtp_saved_R,
    uint32_t hc_dim,
    const uint32_t* __restrict__ d_n_acc,
    uint32_t kd)
{
    const uint32_t n_acc = d_n_acc[0];
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    /* Always update d_mtp_tail_R = d_mtp_saved_R[n_acc] */
    const float* src_tail = mtp_saved_R + (uint64_t)n_acc * hc_dim;
    for (uint64_t i = tid; i < (uint64_t)hc_dim; i += stride) {
        mtp_tail_R[i] = src_tail[i];
    }

    /* Only restore conv1d/PLE snapshots if at least one draft was rejected */
    if (n_acc >= kd) return;

    const uint64_t total_gdn = (uint64_t)num_gdn_layers * lin_hist_elems;
    const uint64_t snap_base = (uint64_t)n_acc * num_gdn_layers;
    for (uint64_t i = tid; i < total_gdn; i += stride) {
        const uint32_t g = (uint32_t)(i / lin_hist_elems);
        const uint32_t o = (uint32_t)(i % lin_hist_elems);
        lin_hist_ptrs[g][o] = snap_hist_ptrs[snap_base + g][o];
    }

    if (ple_hist && snap_ple_hist_ptrs) {
        const float* src_ph = snap_ple_hist_ptrs[n_acc];
        if (src_ph) {
            for (uint64_t i = tid; i < (uint64_t)ple_hist_elems; i += stride) {
                ple_hist[i] = src_ph[i];
            }
        }
    }
    if (ple_prev && snap_ple_prev_ptrs) {
        const int32_t* src_pp = snap_ple_prev_ptrs[n_acc];
        if (src_pp) {
            for (uint64_t i = tid; i < (uint64_t)ple_prev_elems; i += stride) {
                ple_prev[i] = src_pp[i];
            }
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
    float eps, RopeArgs rp,
    const uint32_t* __restrict__ d_valid_T = nullptr)
{
    const uint32_t slot = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    if (d_valid_T && t >= d_valid_T[0]) return;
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

/* Multi-token CUDA-Graph-safe block-key updater (grid = T, block = 32; supports optional d_valid_T) */
static __global__ void qsa_block_key_ctrl_batch_kernel(
    __half* __restrict__ out,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp,
    const uint32_t* __restrict__ d_valid_T = nullptr)
{
    const uint32_t t = blockIdx.x;
    if (d_valid_T && t >= d_valid_T[0]) return;
    const uint32_t pos = ctrl->pos + t;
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

/* Multi-token CUDA-Graph-safe persistent-grid indexer scoring (grid = (score_blocks, T), block = 128) */
static __global__ void qsa_idx_score_ctrl_batch_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const __half* __restrict__ block_key,
    const DecodeControl* __restrict__ ctrl,
    uint32_t score_stride, uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t t = blockIdx.y;
    const uint32_t n_blocks = (ctrl->pos + t + 1u) / ratio;
    if (n_blocks <= k_blocks) return;
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps = gridDim.x * (blockDim.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;

    for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                dot += iq[((uint64_t)t * Hi + h) * Di + i] * __half2float(block_key[(uint64_t)b * Di + i]);
            }
            sc += fmaxf(warp_sum(dot), 0.0f);
        }
        if (lane == 0u) scores[(uint64_t)t * score_stride + b] = sc;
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

/* Ultra-fast 1-warp register-only router softmax + top-K (NE <= 256, NS <= 8):
 * Zero __syncthreads(), zero SMEM, 6x faster than 256-thread block reduction! */
static __global__ void __launch_bounds__(32) moe_router_topk_warp_kernel(
    int32_t* __restrict__ selected,
    float* __restrict__ weights,
    const float* __restrict__ logits,
    uint32_t NE, uint32_t NS)
{
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const float* row = logits + (uint64_t)t * NE;

    float v[8];
    float mx = -FLT_MAX;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t e = lane + i * 32u;
        const float val = (e < NE) ? row[e] : -FLT_MAX;
        v[i] = val;
        mx = fmaxf(mx, val);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

    float ps = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t e = lane + i * 32u;
        const float ev = (e < NE) ? expf(v[i] - mx) : 0.0f;
        v[i] = ev;
        ps += ev;
    }
    const float inv_tot = 1.0f / warp_sum(ps);
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint32_t e = lane + i * 32u;
        v[i] = (e < NE) ? (v[i] * inv_tot) : -1.0f;
    }

    __shared__ float sel_w[8];
    float wsum = 0.0f;

    for (uint32_t s = 0; s < NS; ++s) {
        float best = -1.0f;
        uint32_t id = 0xffffffffu;
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            if (v[i] > best) {
                best = v[i];
                id = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
            if (ob > best || (ob == best && oi < id)) {
                best = ob;
                id = oi;
            }
        }
        if ((id & 31u) == lane) {
            const uint32_t wi = id >> 5;
            #pragma unroll
            for (uint32_t i = 0; i < 8u; ++i) {
                if (i == wi) v[i] = -1.0f;
            }
        }
        if (lane == 0u) {
            selected[(uint64_t)t * NS + s] = (int32_t)id;
            sel_w[s] = best;
            wsum += best;
        }
    }

    if (lane == 0u) {
        const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t s = 0; s < NS; ++s) {
            weights[(uint64_t)t * NS + s] = sel_w[s] * inv_w;
        }
    }
}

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

/* Zero-kernel warp-ballot __match_any_sync expert deduplication for nslots <= 32 (T <= 4, NS <= 8).
 * Called by warp 0; writes unique expert IDs to uexp[0..nuniq-1] and slot bitmasks to umask[0..nuniq-1]. */
__device__ __forceinline__ void compact_unique_experts_32(
    const int32_t* __restrict__ selected, uint32_t nslots,
    int32_t* uexp, uint32_t* umask, uint32_t* nuniq)
{
    const uint32_t lane = threadIdx.x & 31u;
    const int32_t e = (lane < nslots) ? selected[lane] : -1;
    const uint32_t match = __match_any_sync(0xffffffffu, e);
    const bool is_first = (e >= 0) && ((__ffs((int)match) - 1) == (int)lane);
    const uint32_t ballot = __ballot_sync(0xffffffffu, is_first);
    if (is_first) {
        const uint32_t u = (uint32_t)__popc(ballot & ((1u << lane) - 1u));
        uexp[u] = e;
        umask[u] = match;
    }
    if (lane == 0u) *nuniq = (uint32_t)__popc(ballot);
}

/* Dual-ILP Fused NVFP4 Gate + Up + SwiGLU for T=1:
 * Loads activation x ONCE into float4 registers and interleaves gate + up FP4 weight loads & FMAs! */
static __global__ void __launch_bounds__(128) moe_gate_up_swiglu_nvfp4_t1_kernel(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const int32_t* __restrict__ selected,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;
    const uint32_t slot = blockIdx.y;
    if (r >= FF || slot >= NS) return;

    const uint32_t e = (uint32_t)selected[slot];
    const uint64_t J = Ep >> 4;
    const uint64_t row_off = (uint64_t)e * exp_data_stride + (uint64_t)r * (Ep >> 1);
    const uint8_t* g_row = gate_data + row_off;
    const uint8_t* u_row = up_data   + row_off;
    const uint8_t* g_sb  = gate_bs + (uint64_t)e * exp_scale_stride;
    const uint8_t* u_sb  = up_bs   + (uint64_t)e * exp_scale_stride;
    const float g_gs = gate_sc[e];
    const float u_gs = up_sc[e];

    float ag = 0.0f, au = 0.0f;
    for (uint32_t k = lane * 32u; k < E; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, j0, J);
        const uint4 qg = ld_cs_u4(g_row + (k >> 1));
        const uint4 qu = ld_cs_u4(u_row + (k >> 1));
        const float2 sg = fp8x2_to_f32x2(ld_nc_u16(g_sb + sc_off));
        const float2 su = fp8x2_to_f32x2(ld_nc_u16(u_sb + sc_off));

        const float* xt = x + k;
        const float4 xa0 = *(const float4*)(xt + 0u),  xa1 = *(const float4*)(xt + 4u);
        const float4 xa2 = *(const float4*)(xt + 8u),  xa3 = *(const float4*)(xt + 12u);
        ag = fmaf(fp4_block16_dot_reg(qg.x, qg.y, xa0, xa1, xa2, xa3), sg.x, ag);
        au = fmaf(fp4_block16_dot_reg(qu.x, qu.y, xa0, xa1, xa2, xa3), su.x, au);

        const float4 xb0 = *(const float4*)(xt + 16u), xb1 = *(const float4*)(xt + 20u);
        const float4 xb2 = *(const float4*)(xt + 24u), xb3 = *(const float4*)(xt + 28u);
        ag = fmaf(fp4_block16_dot_reg(qg.z, qg.w, xb0, xb1, xb2, xb3), sg.y, ag);
        au = fmaf(fp4_block16_dot_reg(qu.z, qu.w, xb0, xb1, xb2, xb3), su.y, au);
    }

    ag = warp_sum(ag) * g_gs;
    au = warp_sum(au) * u_gs;
    if (lane == 0u) {
        mid[(uint64_t)slot * FF + r] = dev_silu(ag) * au;
    }
}

/* Zero-kernel warp-ballot __match_any_sync deduplicated NVFP4 Gate + Up + SwiGLU for T=2..4 (MTP verify!).
 * Loads each unique active expert's gate+up weights ONCE across all matching tokens in its bitmask!
 * Grid = ((FF + 3) / 4, T * NS), Block = 128. */
template <int ROWS>
__global__ void __launch_bounds__(128) moe_gate_up_swiglu_nvfp4_dedup_kernel(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const int32_t* __restrict__ selected,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    __shared__ int32_t  s_uexp[32];
    __shared__ uint32_t s_umask[32];
    __shared__ uint32_t s_nuniq;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp == 0u) {
        compact_unique_experts_32(selected, T * NS, s_uexp, s_umask, &s_nuniq);
    }
    __syncthreads();

    const uint32_t u = blockIdx.y;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (u >= s_nuniq || r >= FF) return;

    const uint32_t e = (uint32_t)s_uexp[u];
    const uint32_t mask = s_umask[u];
    const uint64_t J = Ep >> 4;
    const uint64_t row_off = (uint64_t)e * exp_data_stride + (uint64_t)r * (Ep >> 1);
    const uint8_t* g_row = gate_data + row_off;
    const uint8_t* u_row = up_data   + row_off;
    const uint8_t* g_sb  = gate_bs + (uint64_t)e * exp_scale_stride;
    const uint8_t* u_sb  = up_bs   + (uint64_t)e * exp_scale_stride;
    const float g_gs = gate_sc[e];
    const float u_gs = up_sc[e];

    /* Build token active bitmask (bit t set iff any slot of token t uses expert e) */
    uint32_t tok_mask = 0u;
    const uint32_t slot_mask_1tok = (1u << NS) - 1u;
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T && ((mask >> (t * (int)NS)) & slot_mask_1tok) != 0u) {
            tok_mask |= (1u << t);
        }
    }

    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (uint32_t k = lane * 32u; k < E; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, j0, J);
        const uint4 qg = ld_cs_u4(g_row + (k >> 1));
        const uint4 qu = ld_cs_u4(u_row + (k >> 1));
        const float2 sg = fp8x2_to_f32x2(ld_nc_u16(g_sb + sc_off));
        const float2 su = fp8x2_to_f32x2(ld_nc_u16(u_sb + sc_off));

        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (tok_mask & (1u << t)) {
                const float* xt = x + (uint64_t)t * E + k;
                const float4 xa0 = *(const float4*)(xt + 0u),  xa1 = *(const float4*)(xt + 4u);
                const float4 xa2 = *(const float4*)(xt + 8u),  xa3 = *(const float4*)(xt + 12u);
                ag[t] = fmaf(fp4_block16_dot_reg(qg.x, qg.y, xa0, xa1, xa2, xa3), sg.x, ag[t]);
                au[t] = fmaf(fp4_block16_dot_reg(qu.x, qu.y, xa0, xa1, xa2, xa3), su.x, au[t]);

                const float4 xb0 = *(const float4*)(xt + 16u), xb1 = *(const float4*)(xt + 20u);
                const float4 xb2 = *(const float4*)(xt + 24u), xb3 = *(const float4*)(xt + 28u);
                ag[t] = fmaf(fp4_block16_dot_reg(qg.z, qg.w, xb0, xb1, xb2, xb3), sg.y, ag[t]);
                au[t] = fmaf(fp4_block16_dot_reg(qu.z, qu.w, xb0, xb1, xb2, xb3), su.y, au[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (tok_mask & (1u << t)) {
            const float gv = warp_sum(ag[t]) * g_gs;
            const float uv = warp_sum(au[t]) * u_gs;
            if (lane == 0u) {
                const float val = dev_silu(gv) * uv;
                uint32_t km = (mask >> (t * (int)NS)) & slot_mask_1tok;
                while (km != 0u) {
                    const uint32_t s = (uint32_t)(__ffs((int)km) - 1);
                    km &= (km - 1u);
                    mid[((uint64_t)t * NS + s) * FF + r] = val;
                }
            }
        }
    }
}

/* Fused Decode MoE Gate + Up + SwiGLU (routed experts, generic dtype fallback) */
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

/* Dual-ILP Fused Shared Expert NVFP4 Gate + Up + SwiGLU */
template <int ROWS>
__global__ void __launch_bounds__(128) moe_shared_gate_up_swiglu_nvfp4_kernel(
    float* __restrict__ sh_mid,
    const float* __restrict__ x,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t FF, uint32_t E, uint32_t Ep)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= FF) return;

    const uint64_t J = Ep >> 4;
    const uint8_t* g_row = gate_data + (uint64_t)r * (Ep >> 1);
    const uint8_t* u_row = up_data   + (uint64_t)r * (Ep >> 1);
    const float g_gs = gate_sc[0];
    const float u_gs = up_sc[0];

    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (uint32_t k = lane * 32u; k < E; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, j0, J);
        const uint4 qg = ld_cs_u4(g_row + (k >> 1));
        const uint4 qu = ld_cs_u4(u_row + (k >> 1));
        const float2 sg = fp8x2_to_f32x2(ld_nc_u16(gate_bs + sc_off));
        const float2 su = fp8x2_to_f32x2(ld_nc_u16(up_bs + sc_off));

        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float* xt = x + (uint64_t)t * E + k;
                const float4 xa0 = *(const float4*)(xt + 0u),  xa1 = *(const float4*)(xt + 4u);
                const float4 xa2 = *(const float4*)(xt + 8u),  xa3 = *(const float4*)(xt + 12u);
                ag[t] = fmaf(fp4_block16_dot_reg(qg.x, qg.y, xa0, xa1, xa2, xa3), sg.x, ag[t]);
                au[t] = fmaf(fp4_block16_dot_reg(qu.x, qu.y, xa0, xa1, xa2, xa3), su.x, au[t]);

                const float4 xb0 = *(const float4*)(xt + 16u), xb1 = *(const float4*)(xt + 20u);
                const float4 xb2 = *(const float4*)(xt + 24u), xb3 = *(const float4*)(xt + 28u);
                ag[t] = fmaf(fp4_block16_dot_reg(qg.z, qg.w, xb0, xb1, xb2, xb3), sg.y, ag[t]);
                au[t] = fmaf(fp4_block16_dot_reg(qu.z, qu.w, xb0, xb1, xb2, xb3), su.y, au[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            const float gv = warp_sum(ag[t]) * g_gs;
            const float uv = warp_sum(au[t]) * u_gs;
            if (lane == 0u) sh_mid[(uint64_t)t * FF + r] = dev_silu(gv) * uv;
        }
    }
}

/* Fused Shared Expert Gate + Up + SwiGLU (generic dtype fallback) */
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

/* 2-rows-per-warp + software-prefetched NVFP4/{NVFP4,FP8_ROW} MoE Down + Reduce + Shared + HC Inject (T=1, FF=512):
 * Each warp computes 2 consecutive rows {r0, r0+1} sharing register-cached mid[slot] float4 activations
 * and overlapping next-expert weight prefetch with current-expert FMA!
 * Grid = (E + 7) / 8, Block = 128. */
template <uint32_t SH_DTYPE>
static __global__ void __launch_bounds__(128) moe_down_reduce_hc_nvfp4_t1_kernel(
    float* __restrict__ R,
    const float* __restrict__ mid,
    const float* __restrict__ sh_mid,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint8_t* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_sc,
    const uint8_t* __restrict__ sh_data,   const uint8_t* __restrict__ sh_bs,   const float* __restrict__ sh_sc,
    uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= E) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint32_t k = lane * 16u; /* All 32 lanes active on FF=512! */
    const uint64_t j0 = k >> 4;
    const uint64_t sc_off0 = q4gb10_nvfp4_scale_offset(r0, j0, J);
    const uint64_t sc_off1 = has_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : sc_off0;

    float tot0 = 0.0f, tot1 = 0.0f;

    /* Prefetch slot 0 */
    uint32_t cur_e = (uint32_t)selected[0];
    uint2 q0 = ld_stream_256b_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1));
    uint2 q1 = has_r1 ? ld_stream_256b_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1)) : q0;
    float s0 = e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off0]);
    float s1 = has_r1 ? e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off1]) : 0.0f;
    float gs = down_sc[cur_e];
    float rw = router_w[0];

    for (uint32_t slot = 0; slot < NS; ++slot) {
        const float* mt = mid + (uint64_t)slot * FF + k;
        const float4 x0 = *(const float4*)(mt + 0u),  x1 = *(const float4*)(mt + 4u);
        const float4 x2 = *(const float4*)(mt + 8u),  x3 = *(const float4*)(mt + 12u);

        /* Software-prefetch next slot while computing current slot */
        uint2 nq0 = q0, nq1 = q1;
        float ns0 = 0.0f, ns1 = 0.0f, ngs = 0.0f, nrw = 0.0f;
        if (slot + 1u < NS) {
            const uint32_t ne = (uint32_t)selected[slot + 1u];
            nq0 = ld_stream_256b_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1));
            nq1 = has_r1 ? ld_stream_256b_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1)) : nq0;
            ns0 = e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off0]);
            ns1 = has_r1 ? e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off1]) : 0.0f;
            ngs = down_sc[ne];
            nrw = router_w[slot + 1u];
        }

        const float w_scale = rw * gs;
        tot0 = fmaf(fp4_block16_dot_reg(q0.x, q0.y, x0, x1, x2, x3), s0 * w_scale, tot0);
        if (has_r1) {
            tot1 = fmaf(fp4_block16_dot_reg(q1.x, q1.y, x0, x1, x2, x3), s1 * w_scale, tot1);
        }
        q0 = nq0; q1 = nq1; s0 = ns0; s1 = ns1; gs = ngs; rw = nrw;
    }

    /* Shared expert down (NVFP4 or FP8_ROW, same 2-row-per-warp pattern!) */
    {
        const float sh_g = dev_sigmoid(sh_gate_logit[0]);
        const float* smt = sh_mid + k;
        const float4 x0 = *(const float4*)(smt + 0u),  x1 = *(const float4*)(smt + 4u);
        const float4 x2 = *(const float4*)(smt + 8u),  x3 = *(const float4*)(smt + 12u);
        if constexpr (SH_DTYPE == Q4GB10_DTYPE_NVFP4) {
            const uint64_t sh_J = sh_FFp >> 4;
            const uint64_t sh_rb = sh_FFp >> 1;
            const uint2 sq0 = ld_stream_256b_u2(sh_data + (uint64_t)r0 * sh_rb + (k >> 1));
            const uint2 sq1 = has_r1 ? ld_stream_256b_u2(sh_data + (uint64_t)r1 * sh_rb + (k >> 1)) : sq0;
            const float ss0 = e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r0, j0, sh_J)]);
            const float ss1 = has_r1 ? e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r1, j0, sh_J)]) : 0.0f;
            const float sh_w = sh_g * sh_sc[0];
            tot0 = fmaf(fp4_block16_dot_reg(sq0.x, sq0.y, x0, x1, x2, x3), ss0 * sh_w, tot0);
            if (has_r1) tot1 = fmaf(fp4_block16_dot_reg(sq1.x, sq1.y, x0, x1, x2, x3), ss1 * sh_w, tot1);
        } else if constexpr (SH_DTYPE == Q4GB10_DTYPE_FP8_ROW) {
            const uint4 sq0 = ld_cs_u4(sh_data + (uint64_t)r0 * FF + k);
            const uint4 sq1 = has_r1 ? ld_cs_u4(sh_data + (uint64_t)r1 * FF + k) : sq0;
            const float d0 = fp8_quad_dot(sq0.x, x0) + fp8_quad_dot(sq0.y, x1) +
                             fp8_quad_dot(sq0.z, x2) + fp8_quad_dot(sq0.w, x3);
            tot0 = fmaf(d0, sh_g * sh_sc[r0], tot0);
            if (has_r1) {
                const float d1 = fp8_quad_dot(sq1.x, x0) + fp8_quad_dot(sq1.y, x1) +
                                 fp8_quad_dot(sq1.z, x2) + fp8_quad_dot(sq1.w, x3);
                tot1 = fmaf(d1, sh_g * sh_sc[r1], tot1);
            }
        }
    }

    tot0 = warp_sum(tot0);
    tot1 = has_r1 ? warp_sum(tot1) : 0.0f;
    if (lane == 0u) {
        const float inv_hc = 1.0f / (float)hc;
        for (uint32_t s = 0; s < hc; ++s) {
            const float w_inj = 2.0f * dev_sigmoid(inj_logits[s] * inv_hc);
            R[(uint64_t)s * E + r0] += w_inj * tot0;
            if (has_r1) R[(uint64_t)s * E + r1] += w_inj * tot1;
        }
    }
}

/* Zero-kernel warp-ballot __match_any_sync deduplicated NVFP4/{NVFP4,FP8_ROW} MoE Down + Reduce + Shared + HC Inject (T=2..4)!
 * Loads each unique active expert's down weights ONCE across all tokens sharing that expert! */
template <int ROWS, uint32_t SH_DTYPE>
__global__ void __launch_bounds__(128) moe_down_reduce_hc_nvfp4_dedup_kernel(
    float* __restrict__ R,
    const float* __restrict__ mid,
    const float* __restrict__ sh_mid,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint8_t* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_sc,
    const uint8_t* __restrict__ sh_data,   const uint8_t* __restrict__ sh_bs,   const float* __restrict__ sh_sc,
    uint32_t T, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    __shared__ int32_t  s_uexp[32];
    __shared__ uint32_t s_umask[32];
    __shared__ uint32_t s_nuniq;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp == 0u) {
        compact_unique_experts_32(selected, T * NS, s_uexp, s_umask, &s_nuniq);
    }
    __syncthreads();

    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= E) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint32_t k = lane * 16u;
    const uint64_t j0 = k >> 4;
    const uint64_t sc_off0 = q4gb10_nvfp4_scale_offset(r0, j0, J);
    const uint64_t sc_off1 = has_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : sc_off0;

    float tot0[ROWS], tot1[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { tot0[t] = 0.0f; tot1[t] = 0.0f; }

    const uint32_t nu = s_nuniq;
    if (nu > 0u) {
        uint32_t cur_e = (uint32_t)s_uexp[0];
        uint2 q0 = ld_stream_256b_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1));
        uint2 q1 = has_r1 ? ld_stream_256b_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1)) : q0;
        float s0 = e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off0]) * down_sc[cur_e];
        float s1 = has_r1 ? (e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off1]) * down_sc[cur_e]) : 0.0f;

        for (uint32_t u = 0; u < nu; ++u) {
            uint32_t mask = s_umask[u];
            uint2 nq0 = q0, nq1 = q1;
            float ns0 = 0.0f, ns1 = 0.0f;
            if (u + 1u < nu) {
                const uint32_t ne = (uint32_t)s_uexp[u + 1u];
                nq0 = ld_stream_256b_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1));
                nq1 = has_r1 ? ld_stream_256b_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1)) : nq0;
                const float ngs = down_sc[ne];
                ns0 = e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off0]) * ngs;
                ns1 = has_r1 ? (e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off1]) * ngs) : 0.0f;
            }
            while (mask != 0u) {
                const uint32_t flat = (uint32_t)(__ffs((int)mask) - 1);
                mask &= (mask - 1u);
                const uint32_t t = flat / NS;
                const float rw = router_w[flat];
                const float* mt = mid + (uint64_t)flat * FF + k;
                const float4 x0 = *(const float4*)(mt + 0u),  x1 = *(const float4*)(mt + 4u);
                const float4 x2 = *(const float4*)(mt + 8u),  x3 = *(const float4*)(mt + 12u);
                const float d0 = fp4_block16_dot_reg(q0.x, q0.y, x0, x1, x2, x3) * (s0 * rw);
                const float d1 = has_r1 ? (fp4_block16_dot_reg(q1.x, q1.y, x0, x1, x2, x3) * (s1 * rw)) : 0.0f;
                #pragma unroll
                for (int ti = 0; ti < ROWS; ++ti) {
                    if ((uint32_t)ti == t) { tot0[ti] += d0; tot1[ti] += d1; }
                }
            }
            q0 = nq0; q1 = nq1; s0 = ns0; s1 = ns1;
        }
    }

    /* Shared expert down across all T tokens */
    if constexpr (SH_DTYPE == Q4GB10_DTYPE_NVFP4) {
        const uint64_t sh_J = sh_FFp >> 4;
        const uint64_t sh_rb = sh_FFp >> 1;
        const uint2 sq0 = ld_stream_256b_u2(sh_data + (uint64_t)r0 * sh_rb + (k >> 1));
        const uint2 sq1 = has_r1 ? ld_stream_256b_u2(sh_data + (uint64_t)r1 * sh_rb + (k >> 1)) : sq0;
        const float ss0 = e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r0, j0, sh_J)]) * sh_sc[0];
        const float ss1 = has_r1 ? (e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r1, j0, sh_J)]) * sh_sc[0]) : 0.0f;
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float sh_g = dev_sigmoid(sh_gate_logit[t]);
                const float* smt = sh_mid + (uint64_t)t * FF + k;
                const float4 x0 = *(const float4*)(smt + 0u),  x1 = *(const float4*)(smt + 4u);
                const float4 x2 = *(const float4*)(smt + 8u),  x3 = *(const float4*)(smt + 12u);
                tot0[t] = fmaf(fp4_block16_dot_reg(sq0.x, sq0.y, x0, x1, x2, x3), ss0 * sh_g, tot0[t]);
                if (has_r1) tot1[t] = fmaf(fp4_block16_dot_reg(sq1.x, sq1.y, x0, x1, x2, x3), ss1 * sh_g, tot1[t]);
            }
        }
    } else if constexpr (SH_DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        const uint4 sq0 = ld_cs_u4(sh_data + (uint64_t)r0 * FF + k);
        const uint4 sq1 = has_r1 ? ld_cs_u4(sh_data + (uint64_t)r1 * FF + k) : sq0;
        const float sr0 = sh_sc[r0];
        const float sr1 = has_r1 ? sh_sc[r1] : 0.0f;
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float sh_g = dev_sigmoid(sh_gate_logit[t]);
                const float* smt = sh_mid + (uint64_t)t * FF + k;
                const float4 x0 = *(const float4*)(smt + 0u),  x1 = *(const float4*)(smt + 4u);
                const float4 x2 = *(const float4*)(smt + 8u),  x3 = *(const float4*)(smt + 12u);
                const float d0 = fp8_quad_dot(sq0.x, x0) + fp8_quad_dot(sq0.y, x1) +
                                 fp8_quad_dot(sq0.z, x2) + fp8_quad_dot(sq0.w, x3);
                tot0[t] = fmaf(d0, sr0 * sh_g, tot0[t]);
                if (has_r1) {
                    const float d1 = fp8_quad_dot(sq1.x, x0) + fp8_quad_dot(sq1.y, x1) +
                                     fp8_quad_dot(sq1.z, x2) + fp8_quad_dot(sq1.w, x3);
                    tot1[t] = fmaf(d1, sr1 * sh_g, tot1[t]);
                }
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T) {
            const float v0 = warp_sum(tot0[t]);
            const float v1 = has_r1 ? warp_sum(tot1[t]) : 0.0f;
            if (lane == 0u) {
                for (uint32_t s = 0; s < hc; ++s) {
                    const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] * inv_hc);
                    R[((uint64_t)t * hc + s) * E + r0] += w_inj * v0;
                    if (has_r1) R[((uint64_t)t * hc + s) * E + r1] += w_inj * v1;
                }
            }
        }
    }
}

/*
 * Fused Decode MoE Down + Router-Weighted Reduce + Shared Down + HC Stream Inject! (generic fallback)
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

/* Full-cycle MTP CUDA Graph control helpers (1-thread device state transitions, zero host sync!) */
static __global__ void mtp_init_cycle_kernel(
    MtpCycleState* __restrict__ st,
    const MtpCycleInput* __restrict__ in)
{
    st->vtoks[0] = in->cur_tok;
    st->pos0     = in->pos0;
    st->n_acc    = 0u;
}

static __global__ void mtp_set_draft_ctrl_kernel(
    DecodeControl* __restrict__ ctrl,
    const MtpCycleState* __restrict__ st,
    uint32_t d)
{
    ctrl->token_id = st->vtoks[d];
    ctrl->pos      = st->pos0 - 1u + d;
}

static __global__ void mtp_set_verify_ctrl_kernel(
    DecodeControl* __restrict__ ctrl,
    const MtpCycleState* __restrict__ st)
{
    ctrl->token_id = st->vtoks[0];
    ctrl->pos      = st->pos0;
}

static __global__ void mtp_eval_accept_kernel(
    MtpCycleState* __restrict__ st,
    uint32_t* __restrict__ d_n_acc,
    uint32_t kd)
{
    uint32_t na = 0u;
    while (na < kd && st->ver_argmax[na] == st->vtoks[na + 1u]) {
        ++na;
    }
    st->n_acc  = na;
    d_n_acc[0] = na;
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

/* ============================================================================
 * 11. Exact Lossless Bit-Plane Cauchy-Schwarz Pruned LM Head (D=2048, FP8_ROW)
 *
 * Mathematical guarantee:
 *   For every vocab row r, w'_r = w_r - mu is decomposed into 3 bipolar bit-planes
 *   s_0, s_1, s_2 in {-1,+1}^2048 via exact FP64 OLS, storing padded L2 residual
 *   norms r2 = ||w'_r - a2_0 s_0 - a2_1 s_1||_2 and r3 = ||w'_r - sum_p a_p s_p||_2.
 *   Query h is quantized to B=12 bit-planes h_hat with exact L2 error ||h - h_hat||_2.
 *   By Cauchy-Schwarz:
 *     w'_r . h <= e_k(r) + r_k * ||h_hat||_2 + ||w'_r||_2 * ||h - h_hat||_2.
 *   Pass 1 reads ONLY 2 bit-planes (512 B/row = 127 MB vs 508 MB FP8 -> 4x less DRAM!)
 *   using native warp XOR + __popc (avoiding SM121's emulated b1 MMA).
 *   Survivors are refined with plane 2, and final survivors compute the BIT-EXACT
 *   FP8_ROW dot product identical to gemv_kernel<FP8_ROW, 1>.
 * ============================================================================ */

static constexpr uint32_t PRUNED_D         = 2048u;
static constexpr uint32_t PRUNED_B         = 12u;
static constexpr uint32_t PRUNED_MAXQ      = (1u << PRUNED_B) - 1u; /* 4095 */
static constexpr int32_t  PRUNED_HALF_DQ   = (int32_t)((PRUNED_D >> 1) * PRUNED_MAXQ); /* 4193280 */
static constexpr uint32_t PRUNED_PASS1_CTA = 192u;

struct PrunedHeadState {
    float    h_norm;
    float    h_hat_norm;
    float    h_err_eps;
    float    mu_dot_h;
    float    delta;
    float    thresh_raw;
    uint32_t surv2_count;
    uint32_t surv3_count;
    uint32_t surv4_count;
    uint32_t done_ctas;
    uint64_t best_packed;
    uint2    b_planes[PRUNED_B][32];
    float    cta_best_e[PRUNED_PASS1_CTA];
    uint32_t cta_best_r[PRUNED_PASS1_CTA];
};

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint64_t pack_argmax_u64(float val, uint32_t idx) {
    const uint32_t bits = __float_as_uint(val);
    const uint32_t ord  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return ((uint64_t)ord << 32) | (uint64_t)(~idx);
}

__device__ __forceinline__ int32_t unpack_argmax_idx(uint64_t packed) {
    return (int32_t)(~(uint32_t)(packed & 0xffffffffull));
}

__device__ __forceinline__ float pruned_exact_fp8_dot_warp(
    const uint8_t* __restrict__ row, float rscale, const float* __restrict__ h, uint32_t lane)
{
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < PRUNED_D; k += 512u) {
        const uint4 wv = ld_cs_u4(row + k);
        const float* xt = h + k;
        acc += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
        acc += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
        acc += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
        acc += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
    }
    return warp_sum(acc) * rscale;
}

/* Startup Build 1: Accumulate exact FP64 column mean over FP8_ROW lm_head [V, 2048] */
static __global__ void __launch_bounds__(256) pruned_accum_mean_kernel(
    double* __restrict__ mu_f64,
    const uint8_t* __restrict__ lm_data,
    const float* __restrict__ lm_scales,
    uint32_t V)
{
    const uint32_t tid = threadIdx.x; /* 256 threads x 8 cols = 2048 cols */
    const uint32_t col0 = tid * 8u;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;

    for (uint32_t r = blockIdx.x; r < V; r += gridDim.x) {
        const double sc = (double)lm_scales[r];
        const uint2 raw = *(const uint2*)(lm_data + (uint64_t)r * PRUNED_D + col0);
        const float2 f0 = fp8x2_to_f32x2((uint16_t)(raw.x & 0xffffu));
        const float2 f1 = fp8x2_to_f32x2((uint16_t)(raw.x >> 16));
        const float2 f2 = fp8x2_to_f32x2((uint16_t)(raw.y & 0xffffu));
        const float2 f3 = fp8x2_to_f32x2((uint16_t)(raw.y >> 16));
        s0 += (double)f0.x * sc; s1 += (double)f0.y * sc;
        s2 += (double)f1.x * sc; s3 += (double)f1.y * sc;
        s4 += (double)f2.x * sc; s5 += (double)f2.y * sc;
        s6 += (double)f3.x * sc; s7 += (double)f3.y * sc;
    }
    atomicAdd(mu_f64 + col0 + 0u, s0); atomicAdd(mu_f64 + col0 + 1u, s1);
    atomicAdd(mu_f64 + col0 + 2u, s2); atomicAdd(mu_f64 + col0 + 3u, s3);
    atomicAdd(mu_f64 + col0 + 4u, s4); atomicAdd(mu_f64 + col0 + 5u, s5);
    atomicAdd(mu_f64 + col0 + 6u, s6); atomicAdd(mu_f64 + col0 + 7u, s7);
}

static __global__ void pruned_finalize_mean_kernel(
    float* __restrict__ mu_f32, const double* __restrict__ mu_f64, uint32_t V)
{
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < PRUNED_D) mu_f32[j] = (float)(mu_f64[j] / (double)V);
}

/* Startup Build 2: Build 4-plane bipolar index (3-plane OLS + greedy 4th residual sign plane) */
static __global__ void __launch_bounds__(128) pruned_build_index_kernel(
    uint4* __restrict__ plane01,
    uint2* __restrict__ plane2,
    uint2* __restrict__ plane3,
    float4* __restrict__ meta01,
    float4* __restrict__ meta23,
    float2* __restrict__ r2_wn,
    const uint8_t* __restrict__ lm_data,
    const float* __restrict__ lm_scales,
    const float* __restrict__ mu,
    uint32_t V)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= V) return;

    const uint8_t* row = lm_data + (uint64_t)r * PRUNED_D;
    const float rscale = lm_scales[r];
    const uint32_t k_base = lane * 64u;

    /* Pass A: exact ||w'_r||^2 in FP64 */
    double sum_sq = 0.0;
    for (uint32_t j = 0; j < 64u; ++j) {
        const double w = (double)(e4m3_to_f32(row[k_base + j]) * rscale - mu[k_base + j]);
        sum_sq += w * w;
    }
    sum_sq = warp_sum_f64(sum_sq);
    const double w_norm = sqrt(sum_sq) * 1.0005;
    double step = 0.586 * sqrt(sum_sq / (double)PRUNED_D);
    if (step < 1e-12) step = 1.0;
    const double inv_step = 1.0 / step;

    /* Pass B: quantize to 3-bit signed uniform code, pack planes 0..2 & accumulate Gram/RHS in FP64 */
    uint32_t p0_lo = 0u, p0_hi = 0u, p1_lo = 0u, p1_hi = 0u, p2_lo = 0u, p2_hi = 0u;
    double c0 = 0.0, c1 = 0.0, c2 = 0.0;
    double g01 = 0.0, g02 = 0.0, g12 = 0.0;

    for (uint32_t j = 0; j < 64u; ++j) {
        const double w = (double)(e4m3_to_f32(row[k_base + j]) * rscale - mu[k_base + j]);
        int u = (int)floor(w * inv_step + 4.0);
        if (u < 0) u = 0;
        if (u > 7) u = 7;
        const uint32_t b0 = (uint32_t)((u >> 2) & 1);
        const uint32_t b1 = (uint32_t)((u >> 1) & 1);
        const uint32_t b2 = (uint32_t)(u & 1);
        if (j < 32u) {
            p0_lo |= (b0 << j);
            p1_lo |= (b1 << j);
            p2_lo |= (b2 << j);
        } else {
            const uint32_t sh = j - 32u;
            p0_hi |= (b0 << sh);
            p1_hi |= (b1 << sh);
            p2_hi |= (b2 << sh);
        }
        const double s0 = b0 ? 1.0 : -1.0;
        const double s1 = b1 ? 1.0 : -1.0;
        const double s2 = b2 ? 1.0 : -1.0;
        c0 += w * s0; c1 += w * s1; c2 += w * s2;
        g01 += s0 * s1; g02 += s0 * s2; g12 += s1 * s2;
    }

    c0 = warp_sum_f64(c0); c1 = warp_sum_f64(c1); c2 = warp_sum_f64(c2);
    g01 = warp_sum_f64(g01); g02 = warp_sum_f64(g02); g12 = warp_sum_f64(g12);

    const double D = (double)PRUNED_D;
    const double det2 = D * D - g01 * g01;
    double a2_0, a2_1;
    if (fabs(det2) > 1e-6) {
        a2_0 = (D * c0 - g01 * c1) / det2;
        a2_1 = (D * c1 - g01 * c0) / det2;
    } else {
        a2_0 = c0 / D;
        a2_1 = 0.0;
    }

    const double C00 = D * D - g12 * g12;
    const double C01 = -(g01 * D - g12 * g02);
    const double C02 = g01 * g12 - D * g02;
    const double C11 = D * D - g02 * g02;
    const double C12 = -(D * g12 - g01 * g02);
    const double C22 = D * D - g01 * g01;
    const double det3 = D * C00 + g01 * C01 + g02 * C02;
    double a0, a1, a2;
    if (fabs(det3) > 1e-6) {
        a0 = (C00 * c0 + C01 * c1 + C02 * c2) / det3;
        a1 = (C01 * c0 + C11 * c1 + C12 * c2) / det3;
        a2 = (C02 * c0 + C12 * c1 + C22 * c2) / det3;
    } else {
        a0 = a2_0; a1 = a2_1; a2 = 0.0;
    }

    /* Pass C: exact FP64 residual norms r2, r3 + greedy 4th plane p3 = sign(res3) & a3 = mean(|res3|) */
    double res2_sq = 0.0, res3_sq = 0.0, abs_res3 = 0.0;
    uint32_t p3_lo = 0u, p3_hi = 0u;
    for (uint32_t j = 0; j < 64u; ++j) {
        const double w = (double)(e4m3_to_f32(row[k_base + j]) * rscale - mu[k_base + j]);
        const uint32_t sh = (j < 32u) ? j : (j - 32u);
        const uint32_t b0 = (((j < 32u) ? p0_lo : p0_hi) >> sh) & 1u;
        const uint32_t b1 = (((j < 32u) ? p1_lo : p1_hi) >> sh) & 1u;
        const uint32_t b2 = (((j < 32u) ? p2_lo : p2_hi) >> sh) & 1u;
        const double s0 = b0 ? 1.0 : -1.0;
        const double s1 = b1 ? 1.0 : -1.0;
        const double s2 = b2 ? 1.0 : -1.0;
        const double d2 = w - a2_0 * s0 - a2_1 * s1;
        const double d3 = w - a0 * s0 - a1 * s1 - a2 * s2;
        res2_sq += d2 * d2;
        res3_sq += d3 * d3;
        abs_res3 += fabs(d3);
        const uint32_t b3 = (d3 >= 0.0) ? 1u : 0u;
        if (j < 32u) p3_lo |= (b3 << j);
        else         p3_hi |= (b3 << sh);
    }
    res2_sq  = warp_sum_f64(res2_sq);
    res3_sq  = warp_sum_f64(res3_sq);
    abs_res3 = warp_sum_f64(abs_res3);
    const double a3 = abs_res3 / D;

    /* Pass D: exact FP64 residual norm r4 = ||res3 - a3 * s3||_2 */
    double res4_sq = 0.0;
    for (uint32_t j = 0; j < 64u; ++j) {
        const double w = (double)(e4m3_to_f32(row[k_base + j]) * rscale - mu[k_base + j]);
        const uint32_t sh = (j < 32u) ? j : (j - 32u);
        const uint32_t b0 = (((j < 32u) ? p0_lo : p0_hi) >> sh) & 1u;
        const uint32_t b1 = (((j < 32u) ? p1_lo : p1_hi) >> sh) & 1u;
        const uint32_t b2 = (((j < 32u) ? p2_lo : p2_hi) >> sh) & 1u;
        const uint32_t b3 = (((j < 32u) ? p3_lo : p3_hi) >> sh) & 1u;
        const double s0 = b0 ? 1.0 : -1.0;
        const double s1 = b1 ? 1.0 : -1.0;
        const double s2 = b2 ? 1.0 : -1.0;
        const double s3 = b3 ? 1.0 : -1.0;
        const double d4 = w - a0 * s0 - a1 * s1 - a2 * s2 - a3 * s3;
        res4_sq += d4 * d4;
    }
    res4_sq = warp_sum_f64(res4_sq);

    plane01[(uint64_t)r * 32u + lane] = make_uint4(p0_lo, p0_hi, p1_lo, p1_hi);
    plane2[(uint64_t)r * 32u + lane]  = make_uint2(p2_lo, p2_hi);
    plane3[(uint64_t)r * 32u + lane]  = make_uint2(p3_lo, p3_hi);
    if (lane == 0u) {
        const float r2 = (float)(sqrt(res2_sq) * 1.0005);
        const float r3 = (float)(sqrt(res3_sq) * 1.0005);
        const float r4 = (float)(sqrt(res4_sq) * 1.0005);
        meta01[r] = make_float4((float)a2_0, (float)a2_1, (float)a0, (float)a1);
        meta23[r] = make_float4((float)a2,   (float)a3,   r3,        r4);
        r2_wn[r]  = make_float2(r2, (float)w_norm);
    }
}

/* Decode Step 1: Quantize M queries h[0..M-1] into 12 bit-planes, compute norms & reset state (Grid = M, Block = 256) */
static __global__ void __launch_bounds__(256) pruned_prep_query_kernel(
    PrunedHeadState* __restrict__ st_arr,
    const float* __restrict__ h_arr,
    const float* __restrict__ mu)
{
    __shared__ float    sh_h[PRUNED_D];
    __shared__ uint16_t sh_q[PRUNED_D];
    __shared__ float    s_red[32];

    const uint32_t m    = blockIdx.x;
    PrunedHeadState* st = st_arr + m;
    const float* h      = h_arr + (uint64_t)m * PRUNED_D;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < PRUNED_PASS1_CTA) {
        st->cta_best_e[tid] = -FLT_MAX;
        st->cta_best_r[tid] = 0u;
    }

    float l_max = 0.0f, l_hsq = 0.0f, l_muh = 0.0f;
    for (uint32_t j = tid; j < PRUNED_D; j += 256u) {
        const float hv = h[j];
        sh_h[j] = hv;
        l_max = fmaxf(l_max, fabsf(hv));
        l_hsq = fmaf(hv, hv, l_hsq);
        l_muh = fmaf(mu[j], hv, l_muh);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) l_max = fmaxf(l_max, __shfl_xor_sync(0xffffffffu, l_max, off));
    if (lane == 0u) s_red[warp] = l_max;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0u) s_red[0] = v;
    }
    __syncthreads();
    const float h_max = s_red[0];
    const float h_sq  = block_sum(l_hsq, s_red);
    const float mu_h  = block_sum(l_muh, s_red);
    const float delta = (h_max > 0.0f) ? (2.0f * h_max / (float)PRUNED_MAXQ) : 0.0f;
    const float inv_delta = (delta > 0.0f) ? (1.0f / delta) : 0.0f;

    float l_hat_sq = 0.0f, l_err_sq = 0.0f;
    for (uint32_t j = tid; j < PRUNED_D; j += 256u) {
        const float hv = sh_h[j];
        int q = (delta > 0.0f) ? (int)rintf((hv + h_max) * inv_delta) : 0;
        if (q < 0) q = 0;
        if (q > (int)PRUNED_MAXQ) q = (int)PRUNED_MAXQ;
        sh_q[j] = (uint16_t)q;
        const float hh = fmaf((float)q, delta, -h_max);
        const float er = hv - hh;
        l_hat_sq = fmaf(hh, hh, l_hat_sq);
        l_err_sq = fmaf(er, er, l_err_sq);
    }
    const float h_hat_sq = block_sum(l_hat_sq, s_red);
    const float h_err_sq = block_sum(l_err_sq, s_red);
    __syncthreads();

    for (uint32_t b = warp; b < PRUNED_B; b += 8u) {
        const uint32_t base = lane * 64u;
        uint32_t lo = 0u, hi = 0u;
        #pragma unroll
        for (uint32_t j = 0; j < 32u; ++j) {
            lo |= (((uint32_t)(sh_q[base + j] >> b) & 1u) << j);
            hi |= (((uint32_t)(sh_q[base + 32u + j] >> b) & 1u) << j);
        }
        st->b_planes[b][lane] = make_uint2(lo, hi);
    }

    if (tid == 0u) {
        const float h_norm = sqrtf(h_sq);
        st->h_norm      = h_norm;
        st->h_hat_norm  = sqrtf(h_hat_sq) * 1.0005f;
        st->h_err_eps   = sqrtf(h_err_sq) * 1.001f + 1e-6f * h_norm;
        st->mu_dot_h    = mu_h;
        st->delta       = delta;
        st->surv2_count = 0u;
        st->surv3_count = 0u;
        st->surv4_count = 0u;
        st->done_ctas   = 0u;
        st->best_packed = 0ull;
    }
}

/* Decode Step 2 (M=1): 2-plane streaming scan over V rows (registers-resident b_planes) */
static __global__ void __launch_bounds__(256) pruned_pass1_kernel(
    float* __restrict__ est2,
    float* __restrict__ est3,
    PrunedHeadState* __restrict__ st,
    const uint4* __restrict__ plane01,
    const float4* __restrict__ meta01,
    uint32_t V)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint2 bp[PRUNED_B];
    #pragma unroll
    for (uint32_t b = 0; b < PRUNED_B; ++b) {
        bp[b] = st->b_planes[b][lane];
    }
    const float delta = st->delta;

    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    float    best_e = -FLT_MAX;
    uint32_t best_r = 0u;

    for (uint32_t r = warp_global; r < V; r += total_warps) {
        const uint4 p01 = ld_cs_u4(plane01 + (uint64_t)r * 32u + lane);
        int32_t c0 = 0, c1 = 0;
        #pragma unroll
        for (uint32_t b = 0; b < PRUNED_B; ++b) {
            const uint32_t qx = bp[b].x;
            const uint32_t qy = bp[b].y;
            const int32_t w0 = __popc(p01.x ^ qx) + __popc(p01.y ^ qy);
            const int32_t w1 = __popc(p01.z ^ qx) + __popc(p01.w ^ qy);
            c0 += (w0 << b);
            c1 += (w1 << b);
        }
        const int32_t s0 = warp_sum_i32(c0);
        const int32_t s1 = warp_sum_i32(c1);
        if (lane == 0u) {
            const float d0 = delta * (float)(PRUNED_HALF_DQ - s0);
            const float d1 = delta * (float)(PRUNED_HALF_DQ - s1);
            const float4 m01 = meta01[r];
            const float e2  = fmaf(m01.x, d0, m01.y * d1);
            const float e3p = fmaf(m01.z, d0, m01.w * d1);
            est2[r] = e2;
            est3[r] = e3p;
            if (e2 > best_e) {
                best_e = e2;
                best_r = r;
            }
        }
    }

    __shared__ float    sw_e[8];
    __shared__ uint32_t sw_r[8];
    if (lane == 0u) {
        sw_e[warp] = best_e;
        sw_r[warp] = best_r;
    }
    __syncthreads();
    if (tid == 0u) {
        float be = sw_e[0];
        uint32_t br = sw_r[0];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) {
            if (sw_e[w] > be) { be = sw_e[w]; br = sw_r[w]; }
        }
        st->cta_best_e[blockIdx.x] = be;
        st->cta_best_r[blockIdx.x] = br;
    }
}

/* Decode Step 2 (M=2..4 MTP Verify): SINGLE 127 MB pass over plane01 shared across all M tokens!
 * Uses 0-conflict SMEM s_bp_x/s_bp_y (<= 12 KiB) for zero register spills! */
template <int M>
static __global__ void __launch_bounds__(256) pruned_pass1_batch_kernel(
    float* __restrict__ est2_arr,
    float* __restrict__ est3_arr,
    PrunedHeadState* __restrict__ st_arr,
    const uint4* __restrict__ plane01,
    const float4* __restrict__ meta01,
    uint32_t V, uint32_t V_stride)
{
    __shared__ uint32_t s_bp_x[M][PRUNED_B][32];
    __shared__ uint32_t s_bp_y[M][PRUNED_B][32];
    __shared__ float    s_delta[M];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t idx = tid; idx < (uint32_t)M * PRUNED_B * 32u; idx += 256u) {
        const uint32_t l = idx & 31u;
        const uint32_t t = idx >> 5;
        const uint32_t b = t % PRUNED_B;
        const uint32_t m = t / PRUNED_B;
        const uint2 bp = st_arr[m].b_planes[b][l];
        s_bp_x[m][b][l] = bp.x;
        s_bp_y[m][b][l] = bp.y;
    }
    if (tid < (uint32_t)M) s_delta[tid] = st_arr[tid].delta;
    __syncthreads();

    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    float    best_e[M];
    uint32_t best_r[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { best_e[m] = -FLT_MAX; best_r[m] = 0u; }

    for (uint32_t r = warp_global; r < V; r += total_warps) {
        const uint4 p01 = ld_cs_u4(plane01 + (uint64_t)r * 32u + lane);
        float4 m01 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0u) m01 = meta01[r];

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            int32_t c0 = 0, c1 = 0;
            #pragma unroll
            for (uint32_t b = 0; b < PRUNED_B; ++b) {
                const uint32_t qx = s_bp_x[m][b][lane];
                const uint32_t qy = s_bp_y[m][b][lane];
                const int32_t w0 = __popc(p01.x ^ qx) + __popc(p01.y ^ qy);
                const int32_t w1 = __popc(p01.z ^ qx) + __popc(p01.w ^ qy);
                c0 += (w0 << b);
                c1 += (w1 << b);
            }
            const int32_t s0 = warp_sum_i32(c0);
            const int32_t s1 = warp_sum_i32(c1);
            if (lane == 0u) {
                const float dl  = s_delta[m];
                const float d0  = dl * (float)(PRUNED_HALF_DQ - s0);
                const float d1  = dl * (float)(PRUNED_HALF_DQ - s1);
                const float e2  = fmaf(m01.x, d0, m01.y * d1);
                const float e3p = fmaf(m01.z, d0, m01.w * d1);
                const uint64_t off = (uint64_t)m * V_stride + r;
                est2_arr[off] = e2;
                est3_arr[off] = e3p;
                if (e2 > best_e[m]) {
                    best_e[m] = e2;
                    best_r[m] = r;
                }
            }
        }
    }

    __shared__ float    sw_e[M][8];
    __shared__ uint32_t sw_r[M][8];
    if (lane == 0u) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            sw_e[m][warp] = best_e[m];
            sw_r[m][warp] = best_r[m];
        }
    }
    __syncthreads();
    if (tid < (uint32_t)M) {
        const uint32_t m = tid;
        float be = sw_e[m][0];
        uint32_t br = sw_r[m][0];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) {
            if (sw_e[m][w] > be) { be = sw_e[m][w]; br = sw_r[m][w]; }
        }
        st_arr[m].cta_best_e[blockIdx.x] = be;
        st_arr[m].cta_best_r[blockIdx.x] = br;
    }
}

/* Decode Step 3: Exact FP8_ROW evaluation of top-7 CTA candidates + row 0 (Grid = M, Block = 256) */
static __global__ void __launch_bounds__(256) pruned_seed_exact_kernel(
    PrunedHeadState* __restrict__ st_arr,
    const uint8_t* __restrict__ lm_data,
    const float* __restrict__ lm_scales,
    const float* __restrict__ h_arr)
{
    __shared__ uint32_t s_cands[8];
    __shared__ float    s_vals[8];
    __shared__ float    s_ce[PRUNED_PASS1_CTA];
    __shared__ uint32_t s_cr[PRUNED_PASS1_CTA];

    const uint32_t m    = blockIdx.x;
    PrunedHeadState* st = st_arr + m;
    const float* h      = h_arr + (uint64_t)m * PRUNED_D;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < PRUNED_PASS1_CTA) {
        s_ce[tid] = st->cta_best_e[tid];
        s_cr[tid] = st->cta_best_r[tid];
    }
    __syncthreads();

    if (tid == 0u) {
        for (uint32_t k = 0; k < 7u; ++k) {
            float be = -FLT_MAX;
            uint32_t bi = 0u;
            for (uint32_t i = 0; i < PRUNED_PASS1_CTA; ++i) {
                if (s_ce[i] > be) { be = s_ce[i]; bi = i; }
            }
            s_cands[k] = s_cr[bi];
            s_ce[bi] = -FLT_MAX;
        }
        s_cands[7] = 0u;
    }
    __syncthreads();

    const uint32_t r = s_cands[warp];
    const float val = pruned_exact_fp8_dot_warp(lm_data + (uint64_t)r * PRUNED_D, lm_scales[r], h, lane);
    if (lane == 0u) s_vals[warp] = val;
    __syncthreads();

    if (tid == 0u) {
        uint64_t best_p = pack_argmax_u64(s_vals[0], s_cands[0]);
        float best_v = s_vals[0];
        for (uint32_t w = 1; w < 8u; ++w) {
            const uint64_t p = pack_argmax_u64(s_vals[w], s_cands[w]);
            if (p > best_p) { best_p = p; best_v = s_vals[w]; }
        }
        st->best_packed = best_p;
        st->thresh_raw  = best_v - st->mu_dot_h - 2e-3f * st->h_norm - 1e-4f * fabsf(st->mu_dot_h) - 1e-5f;
    }
}

/* Decode Step 4: Fast L2-hot Cauchy-Schwarz filter on 2-plane upper bounds (Grid = (PRUNED_PASS1_CTA, M)) */
static __global__ void __launch_bounds__(256) pruned_filter2_kernel(
    uint32_t* __restrict__ surv2_arr,
    PrunedHeadState* __restrict__ st_arr,
    const float* __restrict__ est2_arr,
    const float2* __restrict__ r2_wn,
    uint32_t V, uint32_t V_stride)
{
    const uint32_t m    = blockIdx.y;
    PrunedHeadState* st = st_arr + m;
    const float* est2   = est2_arr + (uint64_t)m * V_stride;
    uint32_t* surv2_rows = surv2_arr + (uint64_t)m * V_stride;

    const float h_hat_norm = st->h_hat_norm;
    const float h_err_eps  = st->h_err_eps;
    const float thresh_raw = st->thresh_raw;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t r_base = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t V_aligned = ((V + 31u) / 32u) * 32u;

    for (uint32_t r = r_base; r < V_aligned; r += stride) {
        bool keep = false;
        if (r < V) {
            const float2 rw = r2_wn[r];
            const float ub2 = fmaf(rw.y, h_err_eps, fmaf(rw.x, h_hat_norm, est2[r]));
            keep = (ub2 >= thresh_raw);
        }
        const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
        if (ballot != 0u) {
            uint32_t base_off = 0u;
            if (lane == 0u) base_off = atomicAdd(&st->surv2_count, (uint32_t)__popc(ballot));
            base_off = __shfl_sync(0xffffffffu, base_off, 0);
            if (keep) {
                const uint32_t pos = base_off + (uint32_t)__popc(ballot & ((1u << lane) - 1u));
                surv2_rows[pos] = r;
            }
        }
    }
}

/* Decode Step 5: 3-plane refinement ONLY reading plane2 (Grid = (PRUNED_PASS1_CTA, M)) */
static __global__ void __launch_bounds__(256) pruned_refine2_kernel(
    uint32_t* __restrict__ surv3_arr,
    float* __restrict__ est3_arr,
    PrunedHeadState* __restrict__ st_arr,
    const uint32_t* __restrict__ surv2_arr,
    const uint2* __restrict__ plane2,
    const float4* __restrict__ meta23,
    const float2* __restrict__ r2_wn,
    uint32_t V_stride)
{
    const uint32_t m = blockIdx.y;
    PrunedHeadState* st = st_arr + m;
    const uint32_t n_surv2 = st->surv2_count;
    if (n_surv2 == 0u) return;

    const uint32_t* surv2_rows = surv2_arr + (uint64_t)m * V_stride;
    uint32_t* surv3_rows       = surv3_arr + (uint64_t)m * V_stride;
    float* est3                = est3_arr  + (uint64_t)m * V_stride;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    uint2 bp[PRUNED_B];
    #pragma unroll
    for (uint32_t b = 0; b < PRUNED_B; ++b) bp[b] = st->b_planes[b][lane];

    const float delta      = st->delta;
    const float h_hat_norm = st->h_hat_norm;
    const float h_err_eps  = st->h_err_eps;
    const float thresh_raw = st->thresh_raw;

    for (uint32_t idx = warp_global; idx < n_surv2; idx += total_warps) {
        const uint32_t r = surv2_rows[idx];
        const uint2 p2 = ld_stream_256b_u2(plane2 + (uint64_t)r * 32u + lane);
        int32_t c2 = 0;
        #pragma unroll
        for (uint32_t b = 0; b < PRUNED_B; ++b) {
            const int32_t w2 = __popc(p2.x ^ bp[b].x) + __popc(p2.y ^ bp[b].y);
            c2 += (w2 << b);
        }
        const int32_t s2 = warp_sum_i32(c2);
        if (lane == 0u) {
            const float d2  = delta * (float)(PRUNED_HALF_DQ - s2);
            const float4 m23 = meta23[r];
            const float e3  = fmaf(m23.x, d2, est3[r]);
            est3[r] = e3;
            const float wn  = r2_wn[r].y;
            const float ub3 = fmaf(wn, h_err_eps, fmaf(m23.z, h_hat_norm, e3));
            if (ub3 >= thresh_raw) {
                const uint32_t pos = atomicAdd(&st->surv3_count, 1u);
                surv3_rows[pos] = r;
            }
        }
    }
}

/* Decode Step 6: 4-plane refinement ONLY reading plane3 (Grid = (96, M)) */
static __global__ void __launch_bounds__(256) pruned_refine3_kernel(
    uint32_t* __restrict__ surv4_arr,
    PrunedHeadState* __restrict__ st_arr,
    const uint32_t* __restrict__ surv3_arr,
    const float* __restrict__ est3_arr,
    const uint2* __restrict__ plane3,
    const float4* __restrict__ meta23,
    const float2* __restrict__ r2_wn,
    uint32_t V_stride)
{
    const uint32_t m = blockIdx.y;
    PrunedHeadState* st = st_arr + m;
    const uint32_t n_surv3 = st->surv3_count;
    if (n_surv3 == 0u) return;

    const uint32_t* surv3_rows = surv3_arr + (uint64_t)m * V_stride;
    uint32_t* surv4_rows       = surv4_arr + (uint64_t)m * V_stride;
    const float* est3          = est3_arr  + (uint64_t)m * V_stride;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    uint2 bp[PRUNED_B];
    #pragma unroll
    for (uint32_t b = 0; b < PRUNED_B; ++b) bp[b] = st->b_planes[b][lane];

    const float delta      = st->delta;
    const float h_hat_norm = st->h_hat_norm;
    const float h_err_eps  = st->h_err_eps;
    const float thresh_raw = st->thresh_raw;

    for (uint32_t idx = warp_global; idx < n_surv3; idx += total_warps) {
        const uint32_t r = surv3_rows[idx];
        const uint2 p3 = ld_stream_256b_u2(plane3 + (uint64_t)r * 32u + lane);
        int32_t c3 = 0;
        #pragma unroll
        for (uint32_t b = 0; b < PRUNED_B; ++b) {
            const int32_t w3 = __popc(p3.x ^ bp[b].x) + __popc(p3.y ^ bp[b].y);
            c3 += (w3 << b);
        }
        const int32_t s3 = warp_sum_i32(c3);
        if (lane == 0u) {
            const float d3  = delta * (float)(PRUNED_HALF_DQ - s3);
            const float4 m23 = meta23[r];
            const float wn  = r2_wn[r].y;
            const float e4  = fmaf(m23.y, d3, est3[r]);
            const float ub4 = fmaf(wn, h_err_eps, fmaf(m23.w, h_hat_norm, e4));
            if (ub4 >= thresh_raw) {
                const uint32_t pos = atomicAdd(&st->surv4_count, 1u);
                surv4_rows[pos] = r;
            }
        }
    }
}

/* Decode Step 7: Bit-exact FP8_ROW verification ONLY on Pass-3 survivors + argmax finalize (Grid = (48, M)) */
static __global__ void __launch_bounds__(256) pruned_verify_finalize_kernel(
    int32_t* __restrict__ argmax_out,
    PrunedHeadState* __restrict__ st_arr,
    const uint32_t* __restrict__ surv4_arr,
    const uint8_t* __restrict__ lm_data,
    const float* __restrict__ lm_scales,
    const float* __restrict__ h_arr,
    uint32_t V_stride)
{
    const uint32_t m = blockIdx.y;
    PrunedHeadState* st = st_arr + m;
    const uint32_t* surv4_rows = surv4_arr + (uint64_t)m * V_stride;
    const float* h = h_arr + (uint64_t)m * PRUNED_D;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_surv4 = st->surv4_count;
    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;

    uint64_t local_best = 0ull;
    for (uint32_t idx = warp_global; idx < n_surv4; idx += total_warps) {
        const uint32_t r = surv4_rows[idx];
        const float val = pruned_exact_fp8_dot_warp(lm_data + (uint64_t)r * PRUNED_D, lm_scales[r], h, lane);
        if (lane == 0u) {
            const uint64_t p = pack_argmax_u64(val, r);
            if (p > local_best) local_best = p;
        }
    }

    __shared__ uint64_t sw_best[8];
    if (lane == 0u) sw_best[warp] = local_best;
    __syncthreads();

    if (tid == 0u) {
        uint64_t cta_best = sw_best[0];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) {
            if (sw_best[w] > cta_best) cta_best = sw_best[w];
        }
        if (cta_best > 0ull) {
            atomicMax((unsigned long long*)&st->best_packed, (unsigned long long)cta_best);
        }
        __threadfence();
        if (atomicAdd(&st->done_ctas, 1u) == gridDim.x - 1u) {
            const uint64_t final_p = (uint64_t)atomicAdd((unsigned long long*)&st->best_packed, 0ull);
            argmax_out[m] = unpack_argmax_idx(final_p);
        }
    }
}

} /* namespace qwen4 */
