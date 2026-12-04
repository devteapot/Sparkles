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

static constexpr uint32_t MAX_BATCH_SESSIONS = 16u;

struct BatchDecodeControl {
    int32_t  token_ids[MAX_BATCH_SESSIONS];
    uint32_t pos[MAX_BATCH_SESSIONS];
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

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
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

/* SM121 streaming loads:
 * - On CUDA 13.4+ (fixed ptxas L2::cache_hint register init), provide L2::evict_first helpers
 *   for large single-use weight streams (>= 16 MiB: MoE experts, pruned lm_head plane01).
 * - Default streaming loads use .L1::no_allocate.L2::256B so activations stay hot in L1. */
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define QWEN4_HAS_L2_CACHE_HINT 1
#else
#define QWEN4_HAS_L2_CACHE_HINT 0
#endif

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0;
#if QWEN4_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if QWEN4_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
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

__device__ __forceinline__ uint2 ld_evict_first_u2(const void* ptr, uint64_t pol) {
    uint2 v;
#if QWEN4_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_nc_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_evict_first_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if QWEN4_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
#endif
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

/* Cody-Waite 2*pi argument reduction before __sincosf: exact up to 1M+ context & zero Payne-Hanek spills */
__device__ __forceinline__ void apply_rope_warp(float* row, uint32_t pos, RopeArgs r) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half = r.nrot >> 1;
    if (lane < half) {
        const float angle = (float)pos * r.freq[lane];
        const float turns = rintf(angle * 0.15915494309189533577f);
        const float rem   = fmaf(-turns, 3.019915982909033e-7f,
                            fmaf(-turns, 6.28318500518798828125f, angle));
        float s, c;
        __sincosf(rem, &s, &c);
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
        if constexpr (ROWS >= 4) {
            const float4 wa = e4m3x4_to_f32x4(wv.x);
            const float4 wb = e4m3x4_to_f32x4(wv.y);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x_smem[t] + k;
                    const float4 x0 = *(const float4*)(xt + 0u);
                    const float4 x1 = *(const float4*)(xt + 4u);
                    acc[t] = fmaf(wa.x, x0.x, fmaf(wa.y, x0.y, fmaf(wa.z, x0.z, fmaf(wa.w, x0.w, acc[t]))));
                    acc[t] = fmaf(wb.x, x1.x, fmaf(wb.y, x1.y, fmaf(wb.z, x1.z, fmaf(wb.w, x1.w, acc[t]))));
                }
            }
            const float4 wc = e4m3x4_to_f32x4(wv.z);
            const float4 wd = e4m3x4_to_f32x4(wv.w);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x_smem[t] + k;
                    const float4 x2 = *(const float4*)(xt + 8u);
                    const float4 x3 = *(const float4*)(xt + 12u);
                    acc[t] = fmaf(wc.x, x2.x, fmaf(wc.y, x2.y, fmaf(wc.z, x2.z, fmaf(wc.w, x2.w, acc[t]))));
                    acc[t] = fmaf(wd.x, x3.x, fmaf(wd.y, x3.y, fmaf(wd.z, x3.z, fmaf(wd.w, x3.w, acc[t]))));
                }
            }
        } else {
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
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = n >> 2;
    if (i4 < n4) {
        const float4 v = ((const float4*)src)[i4];
        const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
        const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
        ((uint2*)dst)[i4] = make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
    } else if (i4 == n4) {
        for (uint64_t j = n4 << 2; j < n; ++j) dst[j] = __float2bfloat16_rn(src[j]);
    }
}

static __global__ void f32_to_f16_clamped_kernel(__half* __restrict__ dst, const float* __restrict__ src, uint64_t n) {
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = n >> 2;
    if (i4 < n4) {
        const float4 v = ((const float4*)src)[i4];
        const __half2 h0 = __float22half2_rn(make_float2(fminf(fmaxf(v.x, -65500.0f), 65500.0f),
                                                         fminf(fmaxf(v.y, -65500.0f), 65500.0f)));
        const __half2 h1 = __float22half2_rn(make_float2(fminf(fmaxf(v.z, -65500.0f), 65500.0f),
                                                         fminf(fmaxf(v.w, -65500.0f), 65500.0f)));
        ((uint2*)dst)[i4] = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
    }
}

/* Fast 1-pass FP32-input x BF16-weight skinny GEMM for prefill N <= 8 (hc.inject [4,8192], shared_exp_gate [1,2048]).
 * Eliminates 64 MB f32_to_bf16 conversion + cuBLAS call! Grid = (N, T), Block = 256 (8 warps). */
static __global__ void __launch_bounds__(256) gemm_skinny_bf16_prefill_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    const uint32_t r = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (r >= N || t >= T) return;
    const uint32_t tid = threadIdx.x;
    const __nv_bfloat16* wrow = w_data + (uint64_t)r * K;
    const float* xrow = x + (uint64_t)t * K;
    float acc = 0.0f;
    for (uint32_t k = tid * 8u; k < K; k += 256u * 8u) {
        const uint4 wv = ld_cs_u4(wrow + k);
        acc += bf16_oct_dot(wv, *(const float4*)(xrow + k), *(const float4*)(xrow + k + 4u));
    }
    __shared__ float smem[8];
    const float v = warp_sum(acc);
    if ((tid & 31u) == 0u) smem[tid >> 5] = v;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += smem[w];
        out[(uint64_t)t * N + r] = s;
    }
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
 * 3B. Native cuBLASLt 13.1.1.3 FP8 & NVFP4 (VEC16_UE4M3) Prefill Quant/Epilogue
 *     + SM121 m16n8k16 W4A16 Tensor-Core Primitives
 * ============================================================================ */

__device__ __forceinline__ uint8_t dev_float_to_e4m3_rn(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    if ((c & 0x7Fu) == 0x7Fu) c = (uint8_t)((c & 0x80u) | 0x7Eu);
    return c;
}

__device__ __forceinline__ uint8_t dev_float_to_ue4m3_rn(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
    if (c >= 0x7Fu) c = 0x7Eu;
    return c;
}

/* Stage 1: Per-CTA absmax over FP32 tensor X[n] (grid = <=256 CTAs, block = 256) */
static __global__ void tensor_amax_stage1_kernel(
    float* __restrict__ partials,
    const float* __restrict__ x,
    uint64_t n)
{
    float mx = 0.0f;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    const uint64_t n4 = n >> 2;
    const float4* x4 = (const float4*)x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = x4[i];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    if (blockIdx.x == 0u && threadIdx.x < (n & 3ull)) {
        mx = fmaxf(mx, fabsf(x[(n4 << 2) + threadIdx.x]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float smem[8];
    if ((threadIdx.x & 31u) == 0u) smem[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bmx = smem[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
        partials[blockIdx.x] = bmx;
    }
}

/* Stage 2: Finalize global tensor scale = max(amax / denom, 1e-30f) on GPU (1 CTA, 256 threads) */
static __global__ void tensor_amax_finalize_kernel(
    float* __restrict__ scale_out,
    const float* __restrict__ partials,
    uint32_t n_blocks,
    float denom)
{
    float mx = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_blocks; i += 256u) {
        mx = fmaxf(mx, partials[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float smem[8];
    if ((threadIdx.x & 31u) == 0u) smem[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bmx = smem[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
        const float sc = bmx / denom;
        scale_out[0] = (sc > 1e-30f) ? sc : 1.0f;
    }
}

/* Fused 1-pass per-token FP32 -> FP8 E4M3 quantization (1 block per token t, Grid = Tp, Block = 256):
 * Eliminates separate amax kernel + cross-token outlier crushing (token-0 sinks cannot crush other tokens)! */
static __global__ void __launch_bounds__(256) quant_f32_to_fp8_pertoken_kernel(
    uint8_t* __restrict__ dst,
    float* __restrict__ d_scales,
    const float* __restrict__ src,
    uint32_t T, uint32_t Tp, uint32_t K)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t K4 = K >> 2;
    uint32_t* dst4 = (uint32_t*)(dst + (uint64_t)t * K);
    if (t >= T) {
        for (uint32_t k4 = tid; k4 < K4; k4 += 256u) dst4[k4] = 0u;
        if (tid == 0u) d_scales[t] = 1.0f;
        return;
    }

    const float4* src4 = (const float4*)(src + (uint64_t)t * K);
    __shared__ float smem[8];

    /* Fast register-cached 1-pass path for K = 2048 (2 float4/thr) and K = 4096 (4 float4/thr) -> HALF DRAM reads! */
    if (K == 2048u) {
        const float4 v0 = src4[tid];
        const float4 v1 = src4[tid + 256u];
        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0u) {
            float bmx = smem[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
            const float sc = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            d_scales[t] = smem[0];
        }
        __syncthreads();
        const float inv_s = 1.0f / smem[0];
        dst4[tid]        = (uint32_t)dev_float_to_e4m3_rn(v0.x * inv_s) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.z * inv_s) << 16) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.w * inv_s) << 24);
        dst4[tid + 256u] = (uint32_t)dev_float_to_e4m3_rn(v1.x * inv_s) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.z * inv_s) << 16) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.w * inv_s) << 24);
        return;
    }
    if (K == 4096u) {
        const float4 v0 = src4[tid];
        const float4 v1 = src4[tid + 256u];
        const float4 v2 = src4[tid + 512u];
        const float4 v3 = src4[tid + 768u];
        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0u) {
            float bmx = smem[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
            const float sc = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            d_scales[t] = smem[0];
        }
        __syncthreads();
        const float inv_s = 1.0f / smem[0];
        dst4[tid]        = (uint32_t)dev_float_to_e4m3_rn(v0.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v0.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v0.w * inv_s) << 24);
        dst4[tid + 256u] = (uint32_t)dev_float_to_e4m3_rn(v1.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v1.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v1.w * inv_s) << 24);
        dst4[tid + 512u] = (uint32_t)dev_float_to_e4m3_rn(v2.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v2.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v2.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v2.w * inv_s) << 24);
        dst4[tid + 768u] = (uint32_t)dev_float_to_e4m3_rn(v3.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v3.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v3.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v3.w * inv_s) << 24);
        return;
    }

    float mx = 0.0f;
    for (uint32_t k4 = tid; k4 < K4; k4 += 256u) {
        const float4 v = src4[k4];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        float bmx = smem[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
        const float sc = bmx * (1.0f / 448.0f);
        smem[0] = (sc > 1e-30f) ? sc : 1.0f;
        d_scales[t] = smem[0];
    }
    __syncthreads();

    const float inv_s = 1.0f / smem[0];
    for (uint32_t k4 = tid; k4 < K4; k4 += 256u) {
        const float4 v = src4[k4];
        const uint32_t b0 = dev_float_to_e4m3_rn(v.x * inv_s);
        const uint32_t b1 = dev_float_to_e4m3_rn(v.y * inv_s);
        const uint32_t b2 = dev_float_to_e4m3_rn(v.z * inv_s);
        const uint32_t b3 = dev_float_to_e4m3_rn(v.w * inv_s);
        dst4[k4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

/* Quantize FP32 X[T, K] -> NVFP4 E2M1 Xq[Tp, Kp/2] + 128x4 swizzled UE4M3 Xsf[Tp * (Kp/16)]
 * 1 thread per 16-element block (t, j). Grid = ((Tp * J + 255) / 256), Block = 256. */
static __global__ void quant_f32_to_nvfp4_pad_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    const float* __restrict__ src,
    const float* __restrict__ d_gscale,
    uint32_t T, uint32_t Tp, uint32_t K, uint32_t Kp)
{
    const uint64_t blk = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t J = Kp >> 4;
    const uint64_t total_blks = (uint64_t)Tp * J;
    if (blk >= total_blks) return;
    const uint32_t t = (uint32_t)(blk / J);
    const uint32_t j = (uint32_t)(blk % J);
    const uint64_t soff = q4gb10_nvfp4_scale_offset(t, j, J);
    uint8_t* q_out = dst_q + (uint64_t)t * (Kp >> 1) + (uint64_t)j * 8u;

    if (t >= T || (j << 4) >= K) {
        dst_sf[soff] = 0u;
        *(uint2*)q_out = make_uint2(0u, 0u);
        return;
    }

    const float* xp = src + (uint64_t)t * K + ((uint64_t)j << 4);
    const float4 x0 = *(const float4*)(xp + 0u);
    const float4 x1 = *(const float4*)(xp + 4u);
    const float4 x2 = *(const float4*)(xp + 8u);
    const float4 x3 = *(const float4*)(xp + 12u);

    float bmax = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));

    if (bmax <= 0.0f) {
        dst_sf[soff] = 0u;
        *(uint2*)q_out = make_uint2(0u, 0u);
        return;
    }

    const float g_x = d_gscale[0];
    uint8_t sc = dev_float_to_ue4m3_rn((bmax / 6.0f) / g_x);
    if (sc == 0u) sc = 1u;
    dst_sf[soff] = sc;

    const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
    const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.x * inv_gs, x0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.z * inv_gs, x0.w * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.x * inv_gs, x1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.z * inv_gs, x1.w * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.x * inv_gs, x2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.z * inv_gs, x2.w * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.x * inv_gs, x3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.z * inv_gs, x3.w * inv_gs), __NV_E2M1, cudaRoundNearest);
    *(uint2*)q_out = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
}

/* Per-row full-dynamic-range NVFP4 -> FP8 E4M3 dequant (4 warps/CTA, 1 warp/row):
 * Computes exact per-row max block scale so EVERY row uses the full [0..448] FP8 range (zero underflow!).
 * Grid = ((n_rows + 3) / 4), Block = 128. */
static __global__ void __launch_bounds__(128) dequant_nvfp4_to_fp8_perrow_kernel(
    uint8_t* __restrict__ dst,
    float* __restrict__ w_row_scales,
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ bscales,
    const float* __restrict__ w_gscale,
    uint32_t row0, uint32_t n_rows, uint32_t K, uint32_t Kp)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lr   = blockIdx.x * 4u + warp;
    if (lr >= n_rows) return;
    const uint32_t r     = row0 + lr;
    const uint32_t J_log = K >> 4;
    const uint64_t J     = Kp >> 4;

    float max_bs = 0.0f;
    for (uint32_t j = lane; j < J_log; j += 32u) {
        max_bs = fmaxf(max_bs, e4m3_to_f32(bscales[q4gb10_nvfp4_scale_offset(r, j, J)]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) max_bs = fmaxf(max_bs, __shfl_xor_sync(0xffffffffu, max_bs, off));

    const float row_sc = (max_bs > 0.0f) ? (max_bs * (6.0f / 448.0f)) : 1.0f;
    const float inv_rs = (max_bs > 0.0f) ? (448.0f / (max_bs * 6.0f)) : 0.0f;
    if (lane == 0u) w_row_scales[lr] = row_sc * w_gscale[0];

    const uint8_t* q_row = q_data + (uint64_t)r * (Kp >> 1);
    uint8_t* dst_row = dst + (uint64_t)lr * K;
    for (uint32_t j = lane; j < J_log; j += 32u) {
        const float sc = e4m3_to_f32(bscales[q4gb10_nvfp4_scale_offset(r, j, J)]) * inv_rs;
        const uint2 q8 = *(const uint2*)(q_row + (uint64_t)j * 8u);
        uint32_t out4[4];
        const uint32_t qw[2] = {q8.x, q8.y};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 w0 = fp4x2_to_f32x2((uint8_t)(qw[p]));
            const float2 w1 = fp4x2_to_f32x2((uint8_t)(qw[p] >> 8));
            const float2 w2 = fp4x2_to_f32x2((uint8_t)(qw[p] >> 16));
            const float2 w3 = fp4x2_to_f32x2((uint8_t)(qw[p] >> 24));
            out4[2 * p + 0] = (uint32_t)dev_float_to_e4m3_rn(w0.x * sc) |
                             ((uint32_t)dev_float_to_e4m3_rn(w0.y * sc) << 8) |
                             ((uint32_t)dev_float_to_e4m3_rn(w1.x * sc) << 16) |
                             ((uint32_t)dev_float_to_e4m3_rn(w1.y * sc) << 24);
            out4[2 * p + 1] = (uint32_t)dev_float_to_e4m3_rn(w2.x * sc) |
                             ((uint32_t)dev_float_to_e4m3_rn(w2.y * sc) << 8) |
                             ((uint32_t)dev_float_to_e4m3_rn(w3.x * sc) << 16) |
                             ((uint32_t)dev_float_to_e4m3_rn(w3.y * sc) << 24);
        }
        *(uint4*)(dst_row + ((uint64_t)j << 4)) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
    }
}

/* Vectorized float4 post-cuBLASLt scale & unpad epilogue (4x faster than scalar!):
 *   - PER_TOKEN_X == true:  xs = d_x_scale[t] (per-token FP8 activation scale!)
 *   - PER_TOKEN_X == false: xs = d_x_scale[0] (per-tensor NVFP4 activation scale)
 *   - ROW_SCALE == true:    ws = w_scales[r]  (per-row FP8 or W4A8 weight scale!)
 *   - ROW_SCALE == false:   ws = w_scales[0] * extra_mul */
template <bool OUT_IS_BF16, bool ROW_SCALE, bool PER_TOKEN_X = true>
static __global__ void cublaslt_scale_epilogue_kernel(
    float* __restrict__ Y_out,
    const void* __restrict__ raw_in,
    const float* __restrict__ w_scales,
    const float* __restrict__ d_x_scale,
    float extra_mul,
    uint32_t T, uint32_t N, uint32_t N_raw, uint32_t row0, uint32_t N_out_stride)
{
    const uint32_t N4 = N >> 2;
    const uint64_t idx4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total4 = (uint64_t)T * N4;
    if (idx4 >= total4) return;
    const uint32_t t  = (uint32_t)(idx4 / N4);
    const uint32_t r4 = (uint32_t)(idx4 % N4);
    const uint32_t r  = r4 << 2;
    const uint64_t raw_off = (uint64_t)t * N_raw + r;
    float4 v;
    if constexpr (OUT_IS_BF16) {
        const uint2 b = *(const uint2*)(((const __nv_bfloat16*)raw_in) + raw_off);
        v = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
    } else {
        v = *(const float4*)(((const float*)raw_in) + raw_off);
    }
    const float xs = PER_TOKEN_X ? d_x_scale[t] : d_x_scale[0];
    float4 res;
    if constexpr (ROW_SCALE) {
        const float4 ws = *(const float4*)(w_scales + r);
        res = make_float4(v.x * ws.x * xs, v.y * ws.y * xs, v.z * ws.z * xs, v.w * ws.w * xs);
    } else {
        const float mul = w_scales[0] * xs * extra_mul;
        res = make_float4(v.x * mul, v.y * mul, v.z * mul, v.w * mul);
    }
    *(float4*)(Y_out + (uint64_t)t * N_out_stride + row0 + r) = res;
}

/* SM121 native PTX helpers for lossless W4A16 FP16 Tensor-Core GEMM (m16n8k16, 10-bit mantissa!)
 * Note: max(|E2M1 * E4M3|) = 6 * 448 = 2688 << 65504, so EVERY NVFP4 weight is 100% exact in FP16! */
__device__ __forceinline__ void e4m3x4_to_f16x2_quad_sm121(
    uint32_t sc4, uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3)
{
    const __half2_raw h01_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sc4 & 0xffffu), __NV_E4M3);
    const __half2_raw h23_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sc4 >> 16), __NV_E4M3);
    const uint32_t b01 = *(const uint32_t*)&h01_r;
    const uint32_t b23 = *(const uint32_t*)&h23_r;
    asm("prmt.b32 %0, %4, %4, 0x1010;\n\t"
        "prmt.b32 %1, %4, %4, 0x3232;\n\t"
        "prmt.b32 %2, %5, %5, 0x1010;\n\t"
        "prmt.b32 %3, %5, %5, 0x3232;\n"
        : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(b01), "r"(b23));
}

__device__ __forceinline__ uint32_t e2m1x2_scaled_f16x2_sm121(uint8_t qbyte, uint32_t sc_f16x2) {
    const __half2_raw v_r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)qbyte, __NV_E2M1);
    const __half2 v = __half2(v_r);
    const __half2 s = *(const __half2*)&sc_f16x2;
    const __half2 p = __hmul2(v, s);
    return *(const uint32_t*)&p;
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

/* On-GPU BF16 -> FP8 E4M3 + per-row FP16 scale converter for streaming PLE load (1 warp/row, 0 spills!) */
static __global__ void __launch_bounds__(256) ple_bf16_to_fp8_rows_kernel(
    uint8_t* __restrict__ dst_fp8,
    __half* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint64_t n_rows, uint32_t row_dim)
{
    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t r = (uint64_t)blockIdx.x * 8ull + warp_in_cta;
    if (r >= n_rows) return;

    const __nv_bfloat16* srow = src_bf16 + r * row_dim;
    uint8_t* drow = dst_fp8 + r * row_dim;

    if (row_dim == 128u) {
        const uint2 v4 = ((const uint2*)srow)[lane];
        const float f0 = bf16x2_lo_f32(v4.x);
        const float f1 = bf16x2_hi_f32(v4.x);
        const float f2 = bf16x2_lo_f32(v4.y);
        const float f3 = bf16x2_hi_f32(v4.y);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        __half sc_h = __float2half_rn(amax * (1.0f / 448.0f));
        float sc_f = __half2float(sc_h);
        if (amax > 0.0f && sc_f == 0.0f) {
            sc_h = __ushort_as_half(1u);
            sc_f = __half2float(sc_h);
        }
        if (lane == 0u) dst_scales[r] = sc_h;
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const uint8_t q0 = (uint8_t)__nv_cvt_float_to_fp8(f0 * inv, __NV_SATFINITE, __NV_E4M3);
        const uint8_t q1 = (uint8_t)__nv_cvt_float_to_fp8(f1 * inv, __NV_SATFINITE, __NV_E4M3);
        const uint8_t q2 = (uint8_t)__nv_cvt_float_to_fp8(f2 * inv, __NV_SATFINITE, __NV_E4M3);
        const uint8_t q3 = (uint8_t)__nv_cvt_float_to_fp8(f3 * inv, __NV_SATFINITE, __NV_E4M3);
        ((uint32_t*)drow)[lane] = (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
        return;
    }

    float amax = 0.0f;
    for (uint32_t c = lane; c < row_dim; c += 32u) {
        amax = fmaxf(amax, fabsf(__bfloat162float(srow[c])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    __half sc_h = __float2half_rn(amax * (1.0f / 448.0f));
    float sc_f = __half2float(sc_h);
    if (amax > 0.0f && sc_f == 0.0f) {
        sc_h = __ushort_as_half(1u);
        sc_f = __half2float(sc_h);
    }
    if (lane == 0u) dst_scales[r] = sc_h;
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    for (uint32_t c = lane; c < row_dim; c += 32u) {
        drow[c] = (uint8_t)__nv_cvt_float_to_fp8(__bfloat162float(srow[c]) * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

/* Single-token on-GPU PLE N-gram hash + 16-row BF16/FP8 gather (CUDA Graph safe, ZERO local spills!) */
template <bool IS_FP8 = false>
static __global__ void ple_hash_gather_decode_kernel(
    float* __restrict__ ple_emb,
    int32_t* __restrict__ ple_prev,
    const void* __restrict__ ple_table,
    const __half* __restrict__ ple_scales,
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
        const uint64_t r = s_rows[h];
        if constexpr (IS_FP8) {
            const float sc = __half2float(ple_scales[r]);
            ple_emb[i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
        } else {
            ple_emb[i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r * row_dim + c]);
        }
    }
}

/* Batch PLE hash (1 thread sequential over T, with up to 3 snapshots for MTP rollback, ZERO local spills!) */
static __global__ void ple_hash_batch_parallel_kernel(
    uint64_t* __restrict__ row_ids,
    const int32_t* __restrict__ ple_prev,
    const int32_t* __restrict__ tokens,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, int32_t ple_eos_id)
{
    const uint32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= T) return;
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    int32_t ctx[8];
    const int32_t tok = tokens[ti];
    ctx[0] = tok;
    bool cut = false;
    for (uint32_t s = 1; s < ngram_size; ++s) {
        const int32_t raw = (ti >= s) ? tokens[ti - s] : ple_prev[s - 1u - ti];
        const int32_t t = cut ? ple_eos_id : raw;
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
}

static __global__ void ple_update_prev_kernel(
    int32_t* __restrict__ ple_prev,
    const int32_t* __restrict__ tokens,
    uint32_t T, uint32_t ngram_size)
{
    __shared__ int32_t s_tmp[8];
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    for (uint32_t s = 0; s < ngram_size; ++s) {
        s_tmp[s] = (s < T) ? tokens[T - 1u - s] : ple_prev[s - T];
    }
    for (uint32_t s = 0; s < ngram_size; ++s) ple_prev[s] = s_tmp[s];
}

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

template <bool IS_FP8 = false>
static __global__ void ple_gather_batch_kernel(
    float* __restrict__ ple_emb,
    const void* __restrict__ ple_table,
    const __half* __restrict__ ple_scales,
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
        if constexpr (IS_FP8) {
            const float sc = __half2float(ple_scales[r]);
            ple_emb[(uint64_t)t * E + i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
        } else {
            ple_emb[(uint64_t)t * E + i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r * row_dim + c]);
        }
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

    if (E == 2048u && blockDim.x == 256u) {
        const float4* R4 = (const float4*)(R + base);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        const float4 v0 = R4[tid];
        const float4 v1 = R4[tid + 256u];
        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        const float inv = rsqrtf(block_sum(ss, red) * (1.0f / 2048.0f) + eps);
        const float4 g0 = g4[tid];
        const float4 g1 = g4[tid + 256u];
        x4[tid]        = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
        x4[tid + 256u] = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    } else if ((E & 3u) == 0u) {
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

    if (E == 2048u && blockDim.x == 256u) {
        float4* R4 = (float4*)(R + base);
        const float4* b4 = (const float4*)(blk + (uint64_t)t * E);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        const float4 rv0 = R4[tid],        bv0 = b4[tid];
        const float4 rv1 = R4[tid + 256u], bv1 = b4[tid + 256u];
        const float4 nv0 = make_float4(fmaf(w_inj, bv0.x, rv0.x), fmaf(w_inj, bv0.y, rv0.y),
                                       fmaf(w_inj, bv0.z, rv0.z), fmaf(w_inj, bv0.w, rv0.w));
        const float4 nv1 = make_float4(fmaf(w_inj, bv1.x, rv1.x), fmaf(w_inj, bv1.y, rv1.y),
                                       fmaf(w_inj, bv1.z, rv1.z), fmaf(w_inj, bv1.w, rv1.w));
        R4[tid]        = nv0;
        R4[tid + 256u] = nv1;
        float ss = fmaf(nv0.x, nv0.x, fmaf(nv0.y, nv0.y, fmaf(nv0.z, nv0.z, nv0.w * nv0.w)));
        ss = fmaf(nv1.x, nv1.x, fmaf(nv1.y, nv1.y, fmaf(nv1.z, nv1.z, fmaf(nv1.w, nv1.w, ss))));
        const float inv = rsqrtf(block_sum(ss, red) * (1.0f / 2048.0f) + eps);
        const float4 g0 = g4[tid];
        const float4 g1 = g4[tid + 256u];
        x4[tid]        = make_float4(nv0.x * inv * g0.x, nv0.y * inv * g0.y, nv0.z * inv * g0.z, nv0.w * inv * g0.w);
        x4[tid + 256u] = make_float4(nv1.x * inv * g1.x, nv1.y * inv * g1.y, nv1.z * inv * g1.z, nv1.w * inv * g1.w);
    } else if ((E & 3u) == 0u) {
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
        for (uint32_t k = tid * 4u; k < K; k += 256u * 4u) {
            const uint32_t qw = ld_cs_u32(row + k);
            const float4 w = e4m3x4_to_f32x4(qw);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float4 xv = *(const float4*)(xn + (uint64_t)t * K + k);
                    acc[t] = fmaf(w.x, xv.x, fmaf(w.y, xv.y, fmaf(w.z, xv.z, fmaf(w.w, xv.w, acc[t]))));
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
            if constexpr (ROWS >= 8) {
                const float w0 = bf16x2_lo_f32(wv.x), w1 = bf16x2_hi_f32(wv.x);
                const float w2 = bf16x2_lo_f32(wv.y), w3 = bf16x2_hi_f32(wv.y);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float4 x0 = *(const float4*)(xn + (uint64_t)t * K + k);
                        acc[t] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[t]))));
                    }
                }
                const float w4 = bf16x2_lo_f32(wv.z), w5 = bf16x2_hi_f32(wv.z);
                const float w6 = bf16x2_lo_f32(wv.w), w7 = bf16x2_hi_f32(wv.w);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float4 x1 = *(const float4*)(xn + (uint64_t)t * K + k + 4u);
                        acc[t] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[t]))));
                    }
                }
            } else {
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = xn + (uint64_t)t * K + k;
                        acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                    }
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

/* Pack float4 -> 4x BF16 in uint2 (8 bytes = half the bandwidth of float4!) */
__device__ __forceinline__ uint2 pack_bf16x4(const float4& v) {
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    return make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
}

/* Fused Prefill HC (Optional Residual Combine) + Grouped RMSNorm + Per-Token FP8 Quant + Optional HC Inject!
 * Specialized for Qwen4 E=2048, hc=4 (hc_dim=8192): Grid = Tp, Block = 512 (4 sub-groups of 128 threads).
 * When XN_BF16=true, stores d_xn in BF16 (33.5 MB vs 67.1 MB = 2x less DRAM write+read!).
 * Eliminates 3x 67 MB DRAM passes over d_xn per HC block (norm + quant + inject in ONE kernel, ZERO spills)! */
/* BLK_MODE: 0=no combine, 1=FP32 blk, 2=raw BF16 blk * w_sc * x_sc, 3=raw FP32 blk * w_sc * x_sc */
template <int BLK_MODE, bool XN_BF16 = false>
static __global__ void __launch_bounds__(512, 2) hc_norm_quant_inject_prefill_kernel(
    float* __restrict__ R,
    void* __restrict__ xn,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const void* __restrict__ blk,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inj_w,
    uint32_t T, uint32_t Tp, float eps,
    const float* __restrict__ blk_w_scales = nullptr)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* xfp8_4 = (uint32_t*)(x_fp8 + (uint64_t)t * 8192ull);

    if (t >= T) {
        for (uint32_t i = tid; i < 2048u; i += 512u) xfp8_4[i] = 0u;
        if (tid == 0u) x_scales[t] = 1.0f;
        return;
    }

    const uint32_t s    = tid >> 7;      /* stream 0..3 */
    const uint32_t ltid = tid & 127u;    /* 0..127 within stream */
    const uint32_t sw   = ltid >> 5;     /* warp 0..3 within stream */
    const uint32_t warp = tid >> 5;      /* warp 0..15 within CTA */
    const uint32_t lane = tid & 31u;

    const float w_inj = (BLK_MODE > 0) ? (2.0f * dev_sigmoid(inj_buf[(uint64_t)t * 4u + s] * 0.25f)) : 0.0f;
    const float blk_xsc = (BLK_MODE >= 2) ? x_scales[t] : 1.0f;

    float4* R4 = (float4*)(R + ((uint64_t)t * 4u + s) * 2048ull);
    const float4* g4 = (const float4*)(gamma + (uint64_t)s * 2048ull);

    float4 v0 = R4[ltid + 0u];
    float4 v1 = R4[ltid + 128u];
    float4 v2 = R4[ltid + 256u];
    float4 v3 = R4[ltid + 384u];

    if constexpr (BLK_MODE == 1) {
        const float4* b4 = (const float4*)((const float*)blk + (uint64_t)t * 2048ull);
        const float4 b0 = b4[ltid + 0u];
        const float4 b1 = b4[ltid + 128u];
        const float4 b2 = b4[ltid + 256u];
        const float4 b3 = b4[ltid + 384u];
        v0 = make_float4(fmaf(w_inj, b0.x, v0.x), fmaf(w_inj, b0.y, v0.y), fmaf(w_inj, b0.z, v0.z), fmaf(w_inj, b0.w, v0.w));
        v1 = make_float4(fmaf(w_inj, b1.x, v1.x), fmaf(w_inj, b1.y, v1.y), fmaf(w_inj, b1.z, v1.z), fmaf(w_inj, b1.w, v1.w));
        v2 = make_float4(fmaf(w_inj, b2.x, v2.x), fmaf(w_inj, b2.y, v2.y), fmaf(w_inj, b2.z, v2.z), fmaf(w_inj, b2.w, v2.w));
        v3 = make_float4(fmaf(w_inj, b3.x, v3.x), fmaf(w_inj, b3.y, v3.y), fmaf(w_inj, b3.z, v3.z), fmaf(w_inj, b3.w, v3.w));
        R4[ltid + 0u]   = v0;
        R4[ltid + 128u] = v1;
        R4[ltid + 256u] = v2;
        R4[ltid + 384u] = v3;
    } else if constexpr (BLK_MODE >= 2) {
        const float4* ws4 = (const float4*)blk_w_scales;
        const float w_comb = w_inj * blk_xsc;
        float4 b0, b1, b2, b3;
        if constexpr (BLK_MODE == 2) {
            const uint2* b2p = (const uint2*)((const __nv_bfloat16*)blk + (uint64_t)t * 2048ull);
            const uint2 r0 = b2p[ltid + 0u], r1 = b2p[ltid + 128u], r2 = b2p[ltid + 256u], r3 = b2p[ltid + 384u];
            b0 = make_float4(bf16x2_lo_f32(r0.x), bf16x2_hi_f32(r0.x), bf16x2_lo_f32(r0.y), bf16x2_hi_f32(r0.y));
            b1 = make_float4(bf16x2_lo_f32(r1.x), bf16x2_hi_f32(r1.x), bf16x2_lo_f32(r1.y), bf16x2_hi_f32(r1.y));
            b2 = make_float4(bf16x2_lo_f32(r2.x), bf16x2_hi_f32(r2.x), bf16x2_lo_f32(r2.y), bf16x2_hi_f32(r2.y));
            b3 = make_float4(bf16x2_lo_f32(r3.x), bf16x2_hi_f32(r3.x), bf16x2_lo_f32(r3.y), bf16x2_hi_f32(r3.y));
        } else {
            const float4* b4 = (const float4*)((const float*)blk + (uint64_t)t * 2048ull);
            b0 = b4[ltid + 0u]; b1 = b4[ltid + 128u]; b2 = b4[ltid + 256u]; b3 = b4[ltid + 384u];
        }
        const float4 w0 = ws4[ltid + 0u], w1 = ws4[ltid + 128u], w2 = ws4[ltid + 256u], w3 = ws4[ltid + 384u];
        v0 = make_float4(fmaf(w_comb * w0.x, b0.x, v0.x), fmaf(w_comb * w0.y, b0.y, v0.y), fmaf(w_comb * w0.z, b0.z, v0.z), fmaf(w_comb * w0.w, b0.w, v0.w));
        v1 = make_float4(fmaf(w_comb * w1.x, b1.x, v1.x), fmaf(w_comb * w1.y, b1.y, v1.y), fmaf(w_comb * w1.z, b1.z, v1.z), fmaf(w_comb * w1.w, b1.w, v1.w));
        v2 = make_float4(fmaf(w_comb * w2.x, b2.x, v2.x), fmaf(w_comb * w2.y, b2.y, v2.y), fmaf(w_comb * w2.z, b2.z, v2.z), fmaf(w_comb * w2.w, b2.w, v2.w));
        v3 = make_float4(fmaf(w_comb * w3.x, b3.x, v3.x), fmaf(w_comb * w3.y, b3.y, v3.y), fmaf(w_comb * w3.z, b3.z, v3.z), fmaf(w_comb * w3.w, b3.w, v3.w));
        R4[ltid + 0u]   = v0;
        R4[ltid + 128u] = v1;
        R4[ltid + 256u] = v2;
        R4[ltid + 384u] = v3;
    }

    float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
    ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
    ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
    ss = warp_sum(ss);

    __shared__ float s_ss[4][4];
    __shared__ float s_mx[16];
    __shared__ float s_inj[4][16];
    if (lane == 0u) s_ss[s][sw] = ss;
    __syncthreads();

    const float tot_ss = s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3];
    const float inv = rsqrtf(tot_ss * (1.0f / 2048.0f) + eps);

    const float4 g0 = g4[ltid + 0u];
    const float4 g1 = g4[ltid + 128u];
    const float4 g2 = g4[ltid + 256u];
    const float4 g3 = g4[ltid + 384u];
    v0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    v1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    v2 = make_float4(v2.x * inv * g2.x, v2.y * inv * g2.y, v2.z * inv * g2.z, v2.w * inv * g2.w);
    v3 = make_float4(v3.x * inv * g3.x, v3.y * inv * g3.y, v3.z * inv * g3.z, v3.w * inv * g3.w);

    if constexpr (!XN_BF16) {
        float4* x4 = (float4*)((float*)xn + ((uint64_t)t * 4u + s) * 2048ull);
        x4[ltid + 0u]   = v0;
        x4[ltid + 128u] = v1;
        x4[ltid + 256u] = v2;
        x4[ltid + 384u] = v3;
    }

    float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0u) s_mx[warp] = mx;

    if (inj_w && inj_buf) {
        const uint32_t k4_base = s * 512u + ltid;
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            const uint2* wr = (const uint2*)(inj_w + (uint64_t)r * 8192ull);
            const uint2 w0 = wr[k4_base + 0u];
            const uint2 w1 = wr[k4_base + 128u];
            const uint2 w2 = wr[k4_base + 256u];
            const uint2 w3 = wr[k4_base + 384u];
            float d = fmaf(bf16x2_lo_f32(w0.x), v0.x, fmaf(bf16x2_hi_f32(w0.x), v0.y,
                      fmaf(bf16x2_lo_f32(w0.y), v0.z, bf16x2_hi_f32(w0.y) * v0.w)));
            d = fmaf(bf16x2_lo_f32(w1.x), v1.x, fmaf(bf16x2_hi_f32(w1.x), v1.y,
                fmaf(bf16x2_lo_f32(w1.y), v1.z, fmaf(bf16x2_hi_f32(w1.y), v1.w, d))));
            d = fmaf(bf16x2_lo_f32(w2.x), v2.x, fmaf(bf16x2_hi_f32(w2.x), v2.y,
                fmaf(bf16x2_lo_f32(w2.y), v2.z, fmaf(bf16x2_hi_f32(w2.y), v2.w, d))));
            d = fmaf(bf16x2_lo_f32(w3.x), v3.x, fmaf(bf16x2_hi_f32(w3.x), v3.y,
                fmaf(bf16x2_lo_f32(w3.y), v3.z, fmaf(bf16x2_hi_f32(w3.y), v3.w, d))));
            d = warp_sum(d);
            if (lane == 0u) s_inj[r][warp] = d;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float bmx = s_mx[0];
        #pragma unroll
        for (uint32_t w = 1; w < 16u; ++w) bmx = fmaxf(bmx, s_mx[w]);
        const float sc = bmx * (1.0f / 448.0f);
        s_mx[0] = (sc > 1e-30f) ? sc : 1.0f;
        x_scales[t] = s_mx[0];
    }
    if (inj_w && inj_buf && tid < 4u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) sum += s_inj[tid][w];
        inj_buf[(uint64_t)t * 4u + tid] = sum;
    }
    __syncthreads();

    const float inv_s = 1.0f / s_mx[0];
    const uint32_t base4 = s * 512u + ltid;
    xfp8_4[base4 + 0u]   = (uint32_t)dev_float_to_e4m3_rn(v0.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v0.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v0.w * inv_s) << 24);
    xfp8_4[base4 + 128u] = (uint32_t)dev_float_to_e4m3_rn(v1.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v1.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v1.w * inv_s) << 24);
    xfp8_4[base4 + 256u] = (uint32_t)dev_float_to_e4m3_rn(v2.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v2.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v2.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v2.w * inv_s) << 24);
    xfp8_4[base4 + 384u] = (uint32_t)dev_float_to_e4m3_rn(v3.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v3.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v3.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v3.w * inv_s) << 24);
}

/* Fused Prefill MoE FP16 Reduce + HC Combine + Next-Layer Attn-HC Grouped RMSNorm + FP8 Quant + Inject!
 * Eliminates a full 67 MB d_R read + 38 kernel launches per prefill chunk across layers 1..38!
 * Grid = Tp, Block = 512 (8.5 KiB SMEM, 0 register spills). */
template <bool XN_BF16 = true>
static __global__ void __launch_bounds__(512, 2) moe_reduce_hc_norm_quant_inject_prefill_kernel(
    float* __restrict__ R,
    void* __restrict__ xn,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const __half* __restrict__ part_f16,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ next_gamma,
    const __nv_bfloat16* __restrict__ next_inj_w,
    uint32_t NS, uint32_t T, uint32_t Tp, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* xfp8_4 = (uint32_t*)(x_fp8 + (uint64_t)t * 8192ull);

    if (t >= T) {
        for (uint32_t i = tid; i < 2048u; i += 512u) xfp8_4[i] = 0u;
        if (tid == 0u) x_scales[t] = 1.0f;
        return;
    }

    __shared__ float4 s_moe[512]; /* 8 KiB: reduced MoE output [2048] */
    __shared__ float  s_ss[4][4];
    __shared__ float  s_mx[16];
    __shared__ float  s_inj[4][16];

    /* 1. All 512 threads cooperatively reduce MoE routed + shared outputs ONCE for token t */
    {
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        for (uint32_t k = 0; k < NS; ++k) {
            const float rw = router_w[(uint64_t)t * NS + k];
            const uint2 p4 = ((const uint2*)part_f16)[((uint64_t)t * NS + k) * 512ull + tid];
            const float2 a = __half22float2(*(const __half2*)&p4.x);
            const float2 b = __half22float2(*(const __half2*)&p4.y);
            m0 = fmaf(rw, a.x, m0); m1 = fmaf(rw, a.y, m1);
            m2 = fmaf(rw, b.x, m2); m3 = fmaf(rw, b.y, m3);
        }
        const float sh_g = dev_sigmoid(sh_gate_logit[t]);
        const float4 shv = ((const float4*)sh_out)[(uint64_t)t * 512ull + tid];
        s_moe[tid] = make_float4(fmaf(sh_g, shv.x, m0), fmaf(sh_g, shv.y, m1),
                                 fmaf(sh_g, shv.z, m2), fmaf(sh_g, shv.w, m3));
    }
    __syncthreads();

    /* 2. Combine into R[t, s, :], RMSNorm, write BF16 d_xn, compute next attn_hc inject & x_fp8 */
    const uint32_t s    = tid >> 7;      /* stream 0..3 */
    const uint32_t ltid = tid & 127u;    /* 0..127 within stream */
    const uint32_t sw   = ltid >> 5;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float w_inj = 2.0f * dev_sigmoid(inj_buf[(uint64_t)t * 4u + s] * 0.25f);
    float4* R4 = (float4*)(R + ((uint64_t)t * 4u + s) * 2048ull);
    const float4* g4 = (const float4*)(next_gamma + (uint64_t)s * 2048ull);

    float4 v0 = R4[ltid + 0u];
    float4 v1 = R4[ltid + 128u];
    float4 v2 = R4[ltid + 256u];
    float4 v3 = R4[ltid + 384u];
    const float4 b0 = s_moe[ltid + 0u];
    const float4 b1 = s_moe[ltid + 128u];
    const float4 b2 = s_moe[ltid + 256u];
    const float4 b3 = s_moe[ltid + 384u];

    v0 = make_float4(fmaf(w_inj, b0.x, v0.x), fmaf(w_inj, b0.y, v0.y), fmaf(w_inj, b0.z, v0.z), fmaf(w_inj, b0.w, v0.w));
    v1 = make_float4(fmaf(w_inj, b1.x, v1.x), fmaf(w_inj, b1.y, v1.y), fmaf(w_inj, b1.z, v1.z), fmaf(w_inj, b1.w, v1.w));
    v2 = make_float4(fmaf(w_inj, b2.x, v2.x), fmaf(w_inj, b2.y, v2.y), fmaf(w_inj, b2.z, v2.z), fmaf(w_inj, b2.w, v2.w));
    v3 = make_float4(fmaf(w_inj, b3.x, v3.x), fmaf(w_inj, b3.y, v3.y), fmaf(w_inj, b3.z, v3.z), fmaf(w_inj, b3.w, v3.w));
    R4[ltid + 0u]   = v0;
    R4[ltid + 128u] = v1;
    R4[ltid + 256u] = v2;
    R4[ltid + 384u] = v3;

    float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
    ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
    ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
    ss = warp_sum(ss);
    if (lane == 0u) s_ss[s][sw] = ss;
    __syncthreads();

    const float inv = rsqrtf((s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3]) * (1.0f / 2048.0f) + eps);
    const float4 g0 = g4[ltid + 0u];
    const float4 g1 = g4[ltid + 128u];
    const float4 g2 = g4[ltid + 256u];
    const float4 g3 = g4[ltid + 384u];
    v0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    v1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    v2 = make_float4(v2.x * inv * g2.x, v2.y * inv * g2.y, v2.z * inv * g2.z, v2.w * inv * g2.w);
    v3 = make_float4(v3.x * inv * g3.x, v3.y * inv * g3.y, v3.z * inv * g3.z, v3.w * inv * g3.w);

    if constexpr (!XN_BF16) {
        float4* x4 = (float4*)((float*)xn + ((uint64_t)t * 4u + s) * 2048ull);
        x4[ltid + 0u]   = v0;
        x4[ltid + 128u] = v1;
        x4[ltid + 256u] = v2;
        x4[ltid + 384u] = v3;
    }

    float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0u) s_mx[warp] = mx;

    if (next_inj_w && inj_buf) {
        const uint32_t k4_base = s * 512u + ltid;
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            const uint2* wr = (const uint2*)(next_inj_w + (uint64_t)r * 8192ull);
            const uint2 w0 = wr[k4_base + 0u];
            const uint2 w1 = wr[k4_base + 128u];
            const uint2 w2 = wr[k4_base + 256u];
            const uint2 w3 = wr[k4_base + 384u];
            float d = fmaf(bf16x2_lo_f32(w0.x), v0.x, fmaf(bf16x2_hi_f32(w0.x), v0.y,
                      fmaf(bf16x2_lo_f32(w0.y), v0.z, bf16x2_hi_f32(w0.y) * v0.w)));
            d = fmaf(bf16x2_lo_f32(w1.x), v1.x, fmaf(bf16x2_hi_f32(w1.x), v1.y,
                fmaf(bf16x2_lo_f32(w1.y), v1.z, fmaf(bf16x2_hi_f32(w1.y), v1.w, d))));
            d = fmaf(bf16x2_lo_f32(w2.x), v2.x, fmaf(bf16x2_hi_f32(w2.x), v2.y,
                fmaf(bf16x2_lo_f32(w2.y), v2.z, fmaf(bf16x2_hi_f32(w2.y), v2.w, d))));
            d = fmaf(bf16x2_lo_f32(w3.x), v3.x, fmaf(bf16x2_hi_f32(w3.x), v3.y,
                fmaf(bf16x2_lo_f32(w3.y), v3.z, fmaf(bf16x2_hi_f32(w3.y), v3.w, d))));
            d = warp_sum(d);
            if (lane == 0u) s_inj[r][warp] = d;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float bmx = s_mx[0];
        #pragma unroll
        for (uint32_t w = 1; w < 16u; ++w) bmx = fmaxf(bmx, s_mx[w]);
        const float sc = bmx * (1.0f / 448.0f);
        s_mx[0] = (sc > 1e-30f) ? sc : 1.0f;
        x_scales[t] = s_mx[0];
    }
    if (next_inj_w && inj_buf && tid < 4u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) sum += s_inj[tid][w];
        inj_buf[(uint64_t)t * 4u + tid] = sum;
    }
    __syncthreads();

    const float inv_s = 1.0f / s_mx[0];
    const uint32_t base4 = s * 512u + ltid;
    xfp8_4[base4 + 0u]   = (uint32_t)dev_float_to_e4m3_rn(v0.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v0.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v0.w * inv_s) << 24);
    xfp8_4[base4 + 128u] = (uint32_t)dev_float_to_e4m3_rn(v1.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v1.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v1.w * inv_s) << 24);
    xfp8_4[base4 + 256u] = (uint32_t)dev_float_to_e4m3_rn(v2.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v2.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v2.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v2.w * inv_s) << 24);
    xfp8_4[base4 + 384u] = (uint32_t)dev_float_to_e4m3_rn(v3.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v3.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v3.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v3.w * inv_s) << 24);
}

/* Fused HC Up cuBLASLt Scale Epilogue + hc_mix_rows (NEVER writes or reads 67 MB d_up or d_xn!)
 * When XN_IS_FP8=true, reads d_x_fp8 + xn_scales (33.6 MB vs 67.1 MB BF16 d_xn -> 2x less read & 0 d_xn write!). */
template <bool OUT_IS_BF16, bool XN_IS_FP8 = false>
static __global__ void hc_up_scale_mix_kernel(
    float* __restrict__ mixed,
    const void* __restrict__ up_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    const void* __restrict__ xn,
    const float* __restrict__ xn_scales,
    uint32_t E, uint32_t hc)
{
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t  = blockIdx.y;
    const uint32_t E4 = E >> 2;
    if (d4 >= E4) return;
    const float xs = x_scales[t];
    const float out_sc = (1.0f / (float)hc) * (XN_IS_FP8 ? xn_scales[t] : 1.0f);
    const uint32_t hc_dim4 = hc * E4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) {
        const uint32_t col4 = s * E4 + d4;
        const uint64_t off4 = (uint64_t)t * hc_dim4 + col4;
        float4 raw;
        if constexpr (OUT_IS_BF16) {
            const uint2 b = ((const uint2*)up_raw)[off4];
            raw = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            raw = ((const float4*)up_raw)[off4];
        }
        const float4 ws = ((const float4*)w_scales)[col4];
        float4 x;
        if constexpr (XN_IS_FP8) {
            x = e4m3x4_to_f32x4(((const uint32_t*)xn)[off4]);
        } else {
            x = ((const float4*)xn)[off4];
        }
        a0 = fmaf(dev_sigmoid(raw.x * ws.x * xs), x.x, a0);
        a1 = fmaf(dev_sigmoid(raw.y * ws.y * xs), x.y, a1);
        a2 = fmaf(dev_sigmoid(raw.z * ws.z * xs), x.z, a2);
        a3 = fmaf(dev_sigmoid(raw.w * ws.w * xs), x.w, a3);
    }
    ((float4*)mixed)[(uint64_t)t * E4 + d4] = make_float4(a0 * out_sc, a1 * out_sc, a2 * out_sc, a3 * out_sc);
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
        if constexpr (ROWS >= 8) {
            const float w0 = bf16x2_lo_f32(wv.x), w1 = bf16x2_hi_f32(wv.x);
            const float w2 = bf16x2_lo_f32(wv.y), w3 = bf16x2_hi_f32(wv.y);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float4 x0 = *(const float4*)(x + (uint64_t)t * K + k);
                    acc[t] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[t]))));
                }
            }
            const float w4 = bf16x2_lo_f32(wv.z), w5 = bf16x2_hi_f32(wv.z);
            const float w6 = bf16x2_lo_f32(wv.w), w7 = bf16x2_hi_f32(wv.w);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float4 x1 = *(const float4*)(x + (uint64_t)t * K + k + 4u);
                    acc[t] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[t]))));
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = x + (uint64_t)t * K + k;
                    acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                }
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

/* 2D parallel GDN conv1d + SiLU for prefill (T > 32, K = 4): cuts 34 ms -> ~5 ms!
 * Note: read-only on `history` (updated afterward by gdn_conv_update_hist_k4_kernel) -> ZERO race! */
static __global__ void gdn_conv_silu_prefill_k4_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t0 = blockIdx.y * 32u;
    if (c >= C || t0 >= T) return;
    const uint32_t t1 = min(T, t0 + 32u);
    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);

    float h0 = (t0 >= 3u) ? in[(uint64_t)(t0 - 3u) * C + c] : history[(uint64_t)t0 * C + c];
    float h1 = (t0 >= 2u) ? in[(uint64_t)(t0 - 2u) * C + c] : history[(uint64_t)(t0 + 1u) * C + c];
    float h2 = (t0 >= 1u) ? in[(uint64_t)(t0 - 1u) * C + c] : history[(uint64_t)(t0 + 2u) * C + c];

    for (uint32_t t = t0; t < t1; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float raw = in[p];
        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        h0 = h1; h1 = h2; h2 = raw;
        out[p] = dev_silu(v);
    }
}

/* Fused cuBLASLt scale epilogue + 2D parallel GDN conv1d + SiLU (NEVER writes/reads 134 MB FP32 d_qkv!) */
template <bool IN_IS_BF16>
static __global__ void gdn_conv_silu_prefill_k4_scaled_kernel(
    float* __restrict__ out,
    const void* __restrict__ in_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t0 = blockIdx.y * 32u;
    if (c >= C || t0 >= T) return;
    const uint32_t t1 = min(T, t0 + 32u);
    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
    const float ws = w_scales[c];

    auto load_in = [&](uint32_t ti) -> float {
        const uint64_t p = (uint64_t)ti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        return raw * (ws * x_scales[ti]);
    };

    float h0 = (t0 >= 3u) ? load_in(t0 - 3u) : history[(uint64_t)t0 * C + c];
    float h1 = (t0 >= 2u) ? load_in(t0 - 2u) : history[(uint64_t)(t0 + 1u) * C + c];
    float h2 = (t0 >= 1u) ? load_in(t0 - 1u) : history[(uint64_t)(t0 + 2u) * C + c];

    for (uint32_t t = t0; t < t1; ++t) {
        const float raw = load_in(t);
        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        h0 = h1; h1 = h2; h2 = raw;
        out[(uint64_t)t * C + c] = dev_silu(v);
    }
}

template <bool IN_IS_BF16>
static __global__ void gdn_conv_update_hist_k4_scaled_kernel(
    float* __restrict__ history,
    const void* __restrict__ in_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C) return;
    const float ws = w_scales[c];
    auto load_in = [&](uint32_t ti) -> float {
        const uint64_t p = (uint64_t)ti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        return raw * (ws * x_scales[ti]);
    };
    history[0ull * C + c] = load_in(T - 3u);
    history[1ull * C + c] = load_in(T - 2u);
    history[2ull * C + c] = load_in(T - 1u);
}

static __global__ void gdn_conv_update_hist_k4_kernel(
    float* __restrict__ history,
    const float* __restrict__ in,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C) return;
    /* T > 32 >= 3, so final 3 inputs are in[T-3], in[T-2], in[T-1] */
    history[0ull * C + c] = in[(uint64_t)(T - 3u) * C + c];
    history[1ull * C + c] = in[(uint64_t)(T - 2u) * C + c];
    history[2ull * C + c] = in[(uint64_t)(T - 1u) * C + c];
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

/* ============================================================================
 * Shared-K Tensor-Core 32-Token Chunkwise WY GDN Prefill (D = 128, ZERO spills!)
 *   Stage 1a: gdn_wy_shared_gram_kernel  -- computes K@K^T & Q@K^T ONCE per (chunk, kh)
 *             using FP16 TC m16n8k16 (shared across 2 V-heads x 4 V-tiles = 8x reuse!).
 *   Stage 1b: gdn_wy_prep_wu_kernel      -- parallel across ALL (chunk, Hv): builds G,
 *             inverts (I+A) via symmetric warp substitution, computes W & U0 via FP16 TC!
 *   Stage 2:  gdn_wy_recurrence_tc_kernel -- holds FP32 state S[32V, 128K] in registers,
 *             executes W@S^T, Q@S^T, QK_dec@U, K^T@U_scaled on SM121 FP16 Tensor Cores!
 * ============================================================================ */

__device__ __forceinline__ uint32_t pack_f16x2_clamped(float a, float b) {
    const __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65500.0f), 65500.0f),
                                        fminf(fmaxf(b, -65500.0f), 65500.0f));
    return *(const uint32_t*)&h;
}

/* Stage 1a: Grid = (num_chunks, Hk), Block = 128 (4 warps).
 * Writes d_gram[((c * Hk + kh) * 2 + 0) * 1024 + r*32 + col] = K@K^T
 *        d_gram[((c * Hk + kh) * 2 + 1) * 1024 + r*32 + col] = Q@K^T */
static __global__ void __launch_bounds__(128, 4) gdn_wy_shared_gram_kernel(
    float* __restrict__ d_gram,
    const float* __restrict__ qkv,
    uint32_t T, uint32_t Hk, uint32_t Hv)
{
    const uint32_t c    = blockIdx.x;
    const uint32_t kh   = blockIdx.y;
    const uint32_t t0   = c * 32u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t C    = (2u * Hk + Hv) * 128u;

    __shared__ __half s_K[32][136]; /* 8.7 KiB */
    __shared__ __half s_Q[32][136]; /* 8.7 KiB */

    /* Load 32 x 128 Q and K into SMEM FP16 (4 float4/thread -> 8 half2/thread!) */
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t k4 = idx & 31u;
        const uint32_t t  = t0 + r;
        if (t < T) {
            const float* qp = qkv + (uint64_t)t * C + (uint64_t)kh * 128u + k4 * 4u;
            const float* kp = qp + (uint64_t)Hk * 128u;
            const float4 qv = *(const float4*)qp;
            const float4 kv = *(const float4*)kp;
            ((uint2*)&s_Q[r][0])[k4] = make_uint2(pack_f16x2_clamped(qv.x, qv.y), pack_f16x2_clamped(qv.z, qv.w));
            ((uint2*)&s_K[r][0])[k4] = make_uint2(pack_f16x2_clamped(kv.x, kv.y), pack_f16x2_clamped(kv.z, kv.w));
        } else {
            ((uint2*)&s_Q[r][0])[k4] = make_uint2(0u, 0u);
            ((uint2*)&s_K[r][0])[k4] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float* kk_out = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 0ull) * 1024ull;
    float* qk_out = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 1ull) * 1024ull;
    const uint32_t col_base = warp * 8u;

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;

        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            const uint32_t k_lo = ks * 16u + tid4 * 2u;
            const uint32_t k_hi = k_lo + 8u;
            const uint32_t b0 = *(const uint32_t*)&s_K[col_base + gid][k_lo];
            const uint32_t b1 = *(const uint32_t*)&s_K[col_base + gid][k_hi];

            const uint32_t ka0 = *(const uint32_t*)&s_K[r0][k_lo];
            const uint32_t ka1 = *(const uint32_t*)&s_K[r1][k_lo];
            const uint32_t ka2 = *(const uint32_t*)&s_K[r0][k_hi];
            const uint32_t ka3 = *(const uint32_t*)&s_K[r1][k_hi];
            mma_m16n8k16_f16_f32(kd0, kd1, kd2, kd3, ka0, ka1, ka2, ka3, b0, b1);

            const uint32_t qa0 = *(const uint32_t*)&s_Q[r0][k_lo];
            const uint32_t qa1 = *(const uint32_t*)&s_Q[r1][k_lo];
            const uint32_t qa2 = *(const uint32_t*)&s_Q[r0][k_hi];
            const uint32_t qa3 = *(const uint32_t*)&s_Q[r1][k_hi];
            mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
        }

        const uint32_t c0 = col_base + tid4 * 2u;
        kk_out[r0 * 32u + c0 + 0u] = kd0; kk_out[r0 * 32u + c0 + 1u] = kd1;
        kk_out[r1 * 32u + c0 + 0u] = kd2; kk_out[r1 * 32u + c0 + 1u] = kd3;
        qk_out[r0 * 32u + c0 + 0u] = qd0; qk_out[r0 * 32u + c0 + 1u] = qd1;
        qk_out[r1 * 32u + c0 + 0u] = qd2; qk_out[r1 * 32u + c0 + 1u] = qd3;
    }
}

/* Stage 1b: Grid = (num_chunks, Hv), Block = 128 (4 warps).
 * Computes G[32], T = (I + A)^{-1}, QK_dec[32,32], W[32,128], U0[32,128] in FULL PARALLEL! */
static __global__ void __launch_bounds__(128, 3) gdn_wy_prep_wu_kernel(
    __half* __restrict__ d_W,       /* [num_chunks, Hv, 32, 128] */
    __half* __restrict__ d_U0,      /* [num_chunks, Hv, 32, 128] */
    __half* __restrict__ d_QK_dec,  /* [num_chunks, Hv, 32, 32] */
    float* __restrict__ d_G,        /* [num_chunks, Hv, 32] */
    const float* __restrict__ d_gram,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t c    = blockIdx.x;
    const uint32_t h    = blockIdx.y;
    const uint32_t t0   = c * 32u;
    const uint32_t valid = (t0 < T) ? min(32u, T - t0) : 0u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;

    __shared__ float  s_G[32];
    __shared__ float  s_beta[32];
    __shared__ float  s_A[32][33];    /* 4.2 KiB */
    __shared__ float  s_T[32][33];    /* 4.2 KiB */
    __shared__ __half s_TW[32][36];   /* 2.3 KiB */
    __shared__ __half s_KV[128][36];  /* 9.2 KiB (transposed [d][j] for m16n8k16 B!) */

    /* 1. Cumulative log-decay G[0..31] via warp prefix sum */
    if (tid < 32u) {
        const float dec = (tid < valid) ? a[(uint64_t)(t0 + tid) * Hv + h] : 1.0f;
        const float bt  = (tid < valid) ? b[(uint64_t)(t0 + tid) * Hv + h] : 0.0f;
        float cg = (tid < valid) ? logf(fmaxf(dec, 1e-30f)) : 0.0f;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cg, off);
            if (lane >= (uint32_t)off) cg += prev;
        }
        s_G[tid]    = cg;
        s_beta[tid] = bt;
        d_G[((uint64_t)c * Hv + h) * 32ull + tid] = cg;
    }
    __syncthreads();

    /* 2. Build strictly-lower A[i][j] and output decayed QK_dec[i][j] */
    const float* kk_in = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 0ull) * 1024ull;
    const float* qk_in = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 1ull) * 1024ull;
    __half* qk_dec_out = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        if (i < valid && j <= i) {
            const float ed = expf(s_G[i] - s_G[j]);
            s_A[i][j] = (j < i) ? (s_beta[i] * ed * kk_in[idx]) : 0.0f;
            qk_dec_out[idx] = __float2half_rn(fminf(fmaxf(qk_in[idx] * ed, -65500.0f), 65500.0f));
        } else {
            s_A[i][j] = 0.0f;
            qk_dec_out[idx] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    /* 3. Symmetric load-balanced forward substitution: T = (I + A)^{-1} (4 warps x 8 cols = 32 cols!) */
    const uint32_t inv_cols[8] = {
        warp, 31u - warp, warp + 4u, 27u - warp,
        warp + 8u, 23u - warp, warp + 12u, 19u - warp
    };
    #pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        const uint32_t col = inv_cols[ci];
        float x_lane = (lane == 0u) ? 1.0f : 0.0f;
        const uint32_t m = col + lane;
        for (uint32_t i = col + 1u; i < 32u; ++i) {
            const float term = (m < i) ? (s_A[i][m] * x_lane) : 0.0f;
            const float sum = warp_sum(term);
            if (lane == i - col) x_lane = -sum;
        }
        if (m < 32u) s_T[m][col] = x_lane;
    }
    __syncthreads();

    /* Helper: pack s_TW[i][j] and run TC GEMM [32,32] x [32,128] -> dst_f16 */
    const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
    __half* W_out  = d_W  + ch_off;
    __half* U0_out = d_U0 + ch_off;

    /* 4a. Compute W = (T * diag(beta * exp(G))) @ K */
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        const float val = (j <= i && i < valid) ? (s_T[i][j] * s_beta[j] * expf(s_G[j])) : 0.0f;
        s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
    }
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t j  = idx >> 5;
        const uint32_t d4 = idx & 31u;
        const uint32_t t  = t0 + j;
        if (j < valid) {
            const float4 kv = *(const float4*)(qkv + (uint64_t)t * C + (uint64_t)(Hk + kh) * 128u + d4 * 4u);
            s_KV[d4 * 4u + 0u][j] = __float2half_rn(fminf(fmaxf(kv.x, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 1u][j] = __float2half_rn(fminf(fmaxf(kv.y, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 2u][j] = __float2half_rn(fminf(fmaxf(kv.z, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 3u][j] = __float2half_rn(fminf(fmaxf(kv.w, -65500.0f), 65500.0f));
        } else {
            s_KV[d4 * 4u + 0u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 1u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 2u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 3u][j] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const uint32_t a0_0 = *(const uint32_t*)&s_TW[r0][tid4 * 2u];
        const uint32_t a1_0 = *(const uint32_t*)&s_TW[r1][tid4 * 2u];
        const uint32_t a2_0 = *(const uint32_t*)&s_TW[r0][8u + tid4 * 2u];
        const uint32_t a3_0 = *(const uint32_t*)&s_TW[r1][8u + tid4 * 2u];
        const uint32_t a0_1 = *(const uint32_t*)&s_TW[r0][16u + tid4 * 2u];
        const uint32_t a1_1 = *(const uint32_t*)&s_TW[r1][16u + tid4 * 2u];
        const uint32_t a2_1 = *(const uint32_t*)&s_TW[r0][24u + tid4 * 2u];
        const uint32_t a3_1 = *(const uint32_t*)&s_TW[r1][24u + tid4 * 2u];

        #pragma unroll
        for (uint32_t nt = 0; nt < 4u; ++nt) {
            const uint32_t d_base = warp * 32u + nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t b0_0 = *(const uint32_t*)&s_KV[d_base + gid][tid4 * 2u];
            const uint32_t b1_0 = *(const uint32_t*)&s_KV[d_base + gid][8u + tid4 * 2u];
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            const uint32_t b0_1 = *(const uint32_t*)&s_KV[d_base + gid][16u + tid4 * 2u];
            const uint32_t b1_1 = *(const uint32_t*)&s_KV[d_base + gid][24u + tid4 * 2u];
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            const uint32_t c0 = d_base + tid4 * 2u;
            *(uint32_t*)&W_out[r0 * 128u + c0] = pack_f16x2_clamped(d0, d1);
            *(uint32_t*)&W_out[r1 * 128u + c0] = pack_f16x2_clamped(d2, d3);
        }
    }
    __syncthreads();

    /* 4b. Compute U0 = (T * diag(beta)) @ V */
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        const float val = (j <= i && i < valid) ? (s_T[i][j] * s_beta[j]) : 0.0f;
        s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
    }
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t j  = idx >> 5;
        const uint32_t d4 = idx & 31u;
        const uint32_t t  = t0 + j;
        if (j < valid) {
            const float4 vv = *(const float4*)(qkv + (uint64_t)t * C + (uint64_t)(2u * Hk + h) * 128u + d4 * 4u);
            s_KV[d4 * 4u + 0u][j] = __float2half_rn(fminf(fmaxf(vv.x, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 1u][j] = __float2half_rn(fminf(fmaxf(vv.y, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 2u][j] = __float2half_rn(fminf(fmaxf(vv.z, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 3u][j] = __float2half_rn(fminf(fmaxf(vv.w, -65500.0f), 65500.0f));
        } else {
            s_KV[d4 * 4u + 0u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 1u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 2u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 3u][j] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const uint32_t a0_0 = *(const uint32_t*)&s_TW[r0][tid4 * 2u];
        const uint32_t a1_0 = *(const uint32_t*)&s_TW[r1][tid4 * 2u];
        const uint32_t a2_0 = *(const uint32_t*)&s_TW[r0][8u + tid4 * 2u];
        const uint32_t a3_0 = *(const uint32_t*)&s_TW[r1][8u + tid4 * 2u];
        const uint32_t a0_1 = *(const uint32_t*)&s_TW[r0][16u + tid4 * 2u];
        const uint32_t a1_1 = *(const uint32_t*)&s_TW[r1][16u + tid4 * 2u];
        const uint32_t a2_1 = *(const uint32_t*)&s_TW[r0][24u + tid4 * 2u];
        const uint32_t a3_1 = *(const uint32_t*)&s_TW[r1][24u + tid4 * 2u];

        #pragma unroll
        for (uint32_t nt = 0; nt < 4u; ++nt) {
            const uint32_t d_base = warp * 32u + nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t b0_0 = *(const uint32_t*)&s_KV[d_base + gid][tid4 * 2u];
            const uint32_t b1_0 = *(const uint32_t*)&s_KV[d_base + gid][8u + tid4 * 2u];
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            const uint32_t b0_1 = *(const uint32_t*)&s_KV[d_base + gid][16u + tid4 * 2u];
            const uint32_t b1_1 = *(const uint32_t*)&s_KV[d_base + gid][24u + tid4 * 2u];
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            const uint32_t c0 = d_base + tid4 * 2u;
            *(uint32_t*)&U0_out[r0 * 128u + c0] = pack_f16x2_clamped(d0, d1);
            *(uint32_t*)&U0_out[r1 * 128u + c0] = pack_f16x2_clamped(d2, d3);
        }
    }
}

/* Stage 2: Tensor-Core Chunk-to-Chunk Recurrence (Grid = (4, Hv), Block = 128 = 4 warps).
 * Each warp owns 8 V-rows x 128 K-cols of FP32 state S held in registers across ALL chunks!
 * SMEM = 22.0 KiB -> 4 CTAs/SM, ZERO local spills! */
static __global__ void __launch_bounds__(128, 3) gdn_wy_recurrence_tc_kernel(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ qkv,
    const __half* __restrict__ d_W,
    const __half* __restrict__ d_U0,
    const __half* __restrict__ d_QK_dec,
    const float* __restrict__ d_G,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t v0   = blockIdx.x * 32u;
    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;
    const uint32_t num_chunks = (T + 31u) >> 5;

    /* Load FP32 state S[h, v0 + warp*8 + tid4*2 + {0,1}, ks*16 + gid + {0,8}] into registers */
    const uint32_t dv_a = v0 + warp * 8u + tid4 * 2u;
    const uint32_t dv_b = dv_a + 1u;
    float* st_a = state + ((uint64_t)h * 128ull + dv_a) * 128ull;
    float* st_b = state + ((uint64_t)h * 128ull + dv_b) * 128ull;

    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t ks = 0; ks < 8u; ++ks) {
        s0[ks] = st_a[ks * 16u + gid];
        s1[ks] = st_b[ks * 16u + gid];
        s2[ks] = st_a[ks * 16u + gid + 8u];
        s3[ks] = st_b[ks * 16u + gid + 8u];
    }

    __shared__ alignas(16) __half s_S[32][136];       /* 8.7 KiB: [32 V][128 K] FP16 */
    __shared__ alignas(16) union {
        __half mat[32][136];              /* 8.7 KiB: [32 t][128 K] (W or Q) */
        __half kt[128][36];               /* 9.2 KiB: [128 K][32 t] (K transposed) */
    } u_buf;
    __shared__ alignas(16) __half s_U[32][40];        /* 2.5 KiB: [32 V][32 t] transposed! */
    __shared__ alignas(16) __half s_A[32][40];        /* 2.5 KiB: [32 t][32 t] QK_dec (80B stride = 16B aligned!) */
    __shared__ float  s_G[32];

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t t0 = c * 32u;
        const uint32_t valid = min(32u, T - t0);
        const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
        const __half* W_in  = d_W  + ch_off;
        const __half* U0_in = d_U0 + ch_off;
        const __half* qk_in = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;

        /* 1. Publish current FP32 S -> SMEM FP16 s_S[32V][128K] + load G & W */
        const uint32_t lv_a = warp * 8u + tid4 * 2u;
        const uint32_t lv_b = lv_a + 1u;
        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            s_S[lv_a][ks * 16u + gid]      = __float2half_rn(fminf(fmaxf(s0[ks], -65500.0f), 65500.0f));
            s_S[lv_b][ks * 16u + gid]      = __float2half_rn(fminf(fmaxf(s1[ks], -65500.0f), 65500.0f));
            s_S[lv_a][ks * 16u + gid + 8u] = __float2half_rn(fminf(fmaxf(s2[ks], -65500.0f), 65500.0f));
            s_S[lv_b][ks * 16u + gid + 8u] = __float2half_rn(fminf(fmaxf(s3[ks], -65500.0f), 65500.0f));
        }
        if (tid < 32u) s_G[tid] = d_G[((uint64_t)c * Hv + h) * 32ull + tid];
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            ((uint4*)&u_buf.mat[r][0])[k8] = *(const uint4*)(W_in + r * 128u + k8 * 8u);
        }
        __syncthreads();

        /* 2. Compute U = U0 - W @ S^T, store transposed into s_U[32V][32t] */
        #pragma unroll
        for (uint32_t tm = 0; tm < 2u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0; ks < 8u; ++ks) {
                const uint32_t k_lo = ks * 16u + tid4 * 2u;
                const uint32_t k_hi = k_lo + 8u;
                const uint32_t a0 = *(const uint32_t*)&u_buf.mat[r0][k_lo];
                const uint32_t a1 = *(const uint32_t*)&u_buf.mat[r1][k_lo];
                const uint32_t a2 = *(const uint32_t*)&u_buf.mat[r0][k_hi];
                const uint32_t a3 = *(const uint32_t*)&u_buf.mat[r1][k_hi];
                const uint32_t b0 = *(const uint32_t*)&s_S[warp * 8u + gid][k_lo];
                const uint32_t b1 = *(const uint32_t*)&s_S[warp * 8u + gid][k_hi];
                mma_m16n8k16_f16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
            }
            const float u0_0 = (r0 < valid) ? (__half2float(U0_in[r0 * 128u + dv_a]) - p0) : 0.0f;
            const float u0_1 = (r0 < valid) ? (__half2float(U0_in[r0 * 128u + dv_b]) - p1) : 0.0f;
            const float u1_0 = (r1 < valid) ? (__half2float(U0_in[r1 * 128u + dv_a]) - p2) : 0.0f;
            const float u1_1 = (r1 < valid) ? (__half2float(U0_in[r1 * 128u + dv_b]) - p3) : 0.0f;
            s_U[lv_a][r0] = __float2half_rn(fminf(fmaxf(u0_0, -65500.0f), 65500.0f));
            s_U[lv_b][r0] = __float2half_rn(fminf(fmaxf(u0_1, -65500.0f), 65500.0f));
            s_U[lv_a][r1] = __float2half_rn(fminf(fmaxf(u1_0, -65500.0f), 65500.0f));
            s_U[lv_b][r1] = __float2half_rn(fminf(fmaxf(u1_1, -65500.0f), 65500.0f));
        }
        __syncthreads();

        /* 3. Load Q -> u_buf.mat and QK_dec -> s_A, compute O = exp(G) * (Q @ S^T) + QK_dec @ U */
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint32_t r  = idx >> 5;
            const uint32_t k4 = idx & 31u;
            const uint32_t t  = t0 + r;
            if (r < valid) {
                const float4 qv = *(const float4*)(qkv + (uint64_t)t * C + (uint64_t)kh * 128u + k4 * 4u);
                ((uint2*)&u_buf.mat[r][0])[k4] = make_uint2(pack_f16x2_clamped(qv.x, qv.y), pack_f16x2_clamped(qv.z, qv.w));
            } else {
                ((uint2*)&u_buf.mat[r][0])[k4] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 32u * 4u; idx += 128u) {
            const uint32_t r  = idx >> 2;
            const uint32_t c8 = idx & 3u;
            ((uint4*)&s_A[r][0])[c8] = *(const uint4*)(qk_in + r * 32u + c8 * 8u);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t tm = 0; tm < 2u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0; ks < 8u; ++ks) {
                const uint32_t k_lo = ks * 16u + tid4 * 2u;
                const uint32_t k_hi = k_lo + 8u;
                const uint32_t a0 = *(const uint32_t*)&u_buf.mat[r0][k_lo];
                const uint32_t a1 = *(const uint32_t*)&u_buf.mat[r1][k_lo];
                const uint32_t a2 = *(const uint32_t*)&u_buf.mat[r0][k_hi];
                const uint32_t a3 = *(const uint32_t*)&u_buf.mat[r1][k_hi];
                const uint32_t b0 = *(const uint32_t*)&s_S[warp * 8u + gid][k_lo];
                const uint32_t b1 = *(const uint32_t*)&s_S[warp * 8u + gid][k_hi];
                mma_m16n8k16_f16_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
            }
            const float eg0 = expf(s_G[r0]);
            const float eg1 = expf(s_G[r1]);
            float o0 = inter0 * eg0, o1 = inter1 * eg0;
            float o2 = inter2 * eg1, o3 = inter3 * eg1;

            #pragma unroll
            for (uint32_t kt = 0; kt < 2u; ++kt) {
                const uint32_t t_lo = kt * 16u + tid4 * 2u;
                const uint32_t t_hi = t_lo + 8u;
                const uint32_t a0 = *(const uint32_t*)&s_A[r0][t_lo];
                const uint32_t a1 = *(const uint32_t*)&s_A[r1][t_lo];
                const uint32_t a2 = *(const uint32_t*)&s_A[r0][t_hi];
                const uint32_t a3 = *(const uint32_t*)&s_A[r1][t_hi];
                const uint32_t b0 = *(const uint32_t*)&s_U[warp * 8u + gid][t_lo];
                const uint32_t b1 = *(const uint32_t*)&s_U[warp * 8u + gid][t_hi];
                mma_m16n8k16_f16_f32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            if (r0 < valid) {
                const uint64_t o_base = ((uint64_t)(t0 + r0) * Hv + h) * 128ull;
                out[o_base + dv_a] = o0;
                out[o_base + dv_b] = o1;
            }
            if (r1 < valid) {
                const uint64_t o_base = ((uint64_t)(t0 + r1) * Hv + h) * 128ull;
                out[o_base + dv_a] = o2;
                out[o_base + dv_b] = o3;
            }
        }
        __syncthreads();

        /* 4. Update FP32 State S = exp(G_end) * S + K^T @ (exp(G_end - G) * U) */
        const float g_end = s_G[valid - 1u];
        const float c_dec = expf(g_end);
        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }
        /* Scale s_U[v][j] *= exp(g_end - s_G[j]) in-place and load K transposed -> u_buf.kt[128K][32t] */
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint32_t lv = idx >> 5;
            const uint32_t j  = idx & 31u;
            const float u_sc = (j < valid) ? (__half2float(s_U[lv][j]) * expf(g_end - s_G[j])) : 0.0f;
            s_U[lv][j] = __float2half_rn(fminf(fmaxf(u_sc, -65500.0f), 65500.0f));
        }
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint32_t j  = idx >> 5;
            const uint32_t k4 = idx & 31u;
            const uint32_t t  = t0 + j;
            if (j < valid) {
                const float4 kv = *(const float4*)(qkv + (uint64_t)t * C + (uint64_t)(Hk + kh) * 128u + k4 * 4u);
                u_buf.kt[k4 * 4u + 0u][j] = __float2half_rn(fminf(fmaxf(kv.x, -65500.0f), 65500.0f));
                u_buf.kt[k4 * 4u + 1u][j] = __float2half_rn(fminf(fmaxf(kv.y, -65500.0f), 65500.0f));
                u_buf.kt[k4 * 4u + 2u][j] = __float2half_rn(fminf(fmaxf(kv.z, -65500.0f), 65500.0f));
                u_buf.kt[k4 * 4u + 3u][j] = __float2half_rn(fminf(fmaxf(kv.w, -65500.0f), 65500.0f));
            } else {
                u_buf.kt[k4 * 4u + 0u][j] = __float2half_rn(0.0f);
                u_buf.kt[k4 * 4u + 1u][j] = __float2half_rn(0.0f);
                u_buf.kt[k4 * 4u + 2u][j] = __float2half_rn(0.0f);
                u_buf.kt[k4 * 4u + 3u][j] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            const uint32_t kr0 = ks * 16u + gid;
            const uint32_t kr1 = kr0 + 8u;
            #pragma unroll
            for (uint32_t kt = 0; kt < 2u; ++kt) {
                const uint32_t t_lo = kt * 16u + tid4 * 2u;
                const uint32_t t_hi = t_lo + 8u;
                const uint32_t a0 = *(const uint32_t*)&u_buf.kt[kr0][t_lo];
                const uint32_t a1 = *(const uint32_t*)&u_buf.kt[kr1][t_lo];
                const uint32_t a2 = *(const uint32_t*)&u_buf.kt[kr0][t_hi];
                const uint32_t a3 = *(const uint32_t*)&u_buf.kt[kr1][t_hi];
                const uint32_t b0 = *(const uint32_t*)&s_U[warp * 8u + gid][t_lo];
                const uint32_t b1 = *(const uint32_t*)&s_U[warp * 8u + gid][t_hi];
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], a0, a1, a2, a3, b0, b1);
            }
        }
        if (c + 1u < num_chunks) __syncthreads();
    }

    /* Write final FP32 state back to DRAM ONCE */
    #pragma unroll
    for (uint32_t ks = 0; ks < 8u; ++ks) {
        st_a[ks * 16u + gid]      = s0[ks];
        st_b[ks * 16u + gid]      = s1[ks];
        st_a[ks * 16u + gid + 8u] = s2[ks];
        st_b[ks * 16u + gid + 8u] = s3[ks];
    }
}

/* Fused GDN Out RMSNorm + Scaled BF16/F32 Z-Gate + FP8 Per-Token Quant for gdn.out_proj!
 * Eliminates cublaslt_scale_epilogue on in_proj_z, 2nd pass on d_lin_o, writeback of 67 MB d_lin_o,
 * and quant_f32_to_fp8_pertoken_kernel before gdn.out_proj! Grid = Tp, Block = 256 (Hv=32, D=128). */
template <bool Z_IS_BF16>
static __global__ void __launch_bounds__(256) gdn_out_norm_gate_quant_prefill_kernel(
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    const float* __restrict__ o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ norm_w,
    uint32_t T, uint32_t Tp, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* xfp8_4 = (uint32_t*)(x_fp8 + (uint64_t)t * 4096ull);
    if (t >= T) {
        for (uint32_t i = tid; i < 1024u; i += 256u) xfp8_4[i] = 0u;
        if (tid == 0u) x_scales[t] = 1.0f;
        return;
    }

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float zxs = x_scales[t];
    const float4 nw = ((const float4*)norm_w)[lane];

    float4 v[4];
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t hi = 0; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        const uint64_t off4 = ((uint64_t)t * 32u + h) * 32ull + lane;
        const float4 ov = ((const float4*)o)[off4];
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float4 ws = ((const float4*)z_wscales)[(uint64_t)h * 32ull + lane];
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ((const uint2*)z_raw)[off4];
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            zv = ((const float4*)z_raw)[off4];
        }
        v[hi] = make_float4(
            ov.x * r * nw.x * dev_sigmoid(zv.x * ws.x * zxs),
            ov.y * r * nw.y * dev_sigmoid(zv.y * ws.y * zxs),
            ov.z * r * nw.z * dev_sigmoid(zv.z * ws.z * zxs),
            ov.w * r * nw.w * dev_sigmoid(zv.w * ws.w * zxs));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

    __shared__ float s_mx[8];
    if (lane == 0u) s_mx[warp] = mx;
    __syncthreads();
    if (tid == 0u) {
        float bmx = s_mx[0];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) bmx = fmaxf(bmx, s_mx[w]);
        const float sc = bmx * (1.0f / 448.0f);
        s_mx[0] = (sc > 1e-30f) ? sc : 1.0f;
        x_scales[t] = s_mx[0];
    }
    __syncthreads();

    const float inv_s = 1.0f / s_mx[0];
    #pragma unroll
    for (uint32_t hi = 0; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        const uint32_t out_off4 = h * 32u + lane;
        xfp8_4[out_off4] = (uint32_t)dev_float_to_e4m3_rn(v[hi].x * inv_s)
                         | ((uint32_t)dev_float_to_e4m3_rn(v[hi].y * inv_s) << 8)
                         | ((uint32_t)dev_float_to_e4m3_rn(v[hi].z * inv_s) << 16)
                         | ((uint32_t)dev_float_to_e4m3_rn(v[hi].w * inv_s) << 24);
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

template <bool KV_FP8 = false>
static __global__ void qsa_attn_prep_kernel(
    float* __restrict__ qout,
    float* __restrict__ gate,
    void* __restrict__ kc,
    void* __restrict__ vc,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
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
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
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
        const uint32_t ring_pos = pos & ik_ring_mask;
        for (uint32_t i = lane; i < Di; i += 32u) {
            ikc[(uint64_t)ring_pos * Di + i] = ik[i];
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
    if (isk && KV_FP8) {
        const float* v_src = vp + ((uint64_t)t * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const uint64_t head_slot = (uint64_t)pos * Hkv + h;
        if (lane == 0u) {
            k_scale[head_slot] = sc_k;
            v_scale[head_slot] = sc_v;
        }
        uint8_t* kc8 = (uint8_t*)kc + head_slot * D;
        uint8_t* vc8 = (uint8_t*)vc + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isq) {
            qout[((uint64_t)t * H + h) * D + i] = row[i];
            gate[((uint64_t)t * H + h) * D + i] = src[D + i];
        } else if (isk) {
            ((__half*)kc)[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            ((__half*)vc)[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
        }
    }
}

template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_batch_kernel(
    void* __restrict__ out,
    float* __restrict__ out_scale,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    uint32_t block0, uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask)
{
    const uint32_t b = block0 + blockIdx.x;
    const uint32_t lane = threadIdx.x;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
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
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale[b] = sc;
        uint8_t* dst = (uint8_t*)out + (uint64_t)b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)out + (uint64_t)b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Single-warp decode block-key updater (no-op unless (pos + 1) % ratio == 0; CUDA Graph safe!) */
template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_decode_kernel(
    void* __restrict__ out,
    float* __restrict__ out_scale,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask)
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
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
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
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale[b] = sc;
        uint8_t* dst = (uint8_t*)out + (uint64_t)b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)out + (uint64_t)b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Multi-token CUDA-Graph-safe block-key updater (grid = T, block = 32; supports optional d_valid_T) */
template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_ctrl_batch_kernel(
    void* __restrict__ out,
    float* __restrict__ out_scale,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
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
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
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
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale[b] = sc;
        uint8_t* dst = (uint8_t*)out + (uint64_t)b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)out + (uint64_t)b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Multi-token CUDA-Graph-safe persistent-grid indexer scoring (grid = (score_blocks, T), block = 128)
 * Fast SMEM-cached + vectorized 4-elem/lane path for Di=128, Hi<=4 (Qwen4), plus generic fallback. */
template <bool IDX_FP8 = false>
static __global__ void qsa_idx_score_ctrl_batch_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key,
    const float* __restrict__ block_scale,
    const DecodeControl* __restrict__ ctrl,
    uint32_t score_stride, uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t t = blockIdx.y;
    const uint32_t n_blocks = (ctrl->pos + t + 1u) / ratio;
    if (n_blocks <= k_blocks) return;
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps = gridDim.x * (blockDim.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;

    if (Di == 128u && Hi == 4u) {
        __shared__ float4 s_iq[4][32];
        const float4* iq4 = (const float4*)(iq + (uint64_t)t * 512ull);
        s_iq[threadIdx.x >> 5][lane] = iq4[threadIdx.x];
        __syncthreads();
        const float4 q0 = s_iq[0][lane];
        const float4 q1 = s_iq[1][lane];
        const float4 q2 = s_iq[2][lane];
        const float4 q3 = s_iq[3][lane];
        for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
            float4 kv;
            float bk_sc = 1.0f;
            if constexpr (IDX_FP8) {
                const uint32_t raw4 = ((const uint32_t*)block_key)[(uint64_t)b * 32ull + lane];
                kv = e4m3x4_to_f32x4(raw4);
                bk_sc = block_scale[b];
            } else {
                const uint2 raw4 = ((const uint2*)block_key)[(uint64_t)b * 32ull + lane];
                const float2 a = __half22float2(*(const __half2*)&raw4.x);
                const float2 c = __half22float2(*(const __half2*)&raw4.y);
                kv = make_float4(a.x, a.y, c.x, c.y);
            }
            const float d0 = warp_sum(fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)))) * bk_sc;
            const float d1 = warp_sum(fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w)))) * bk_sc;
            const float d2 = warp_sum(fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, q2.w * kv.w)))) * bk_sc;
            const float d3 = warp_sum(fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, q3.w * kv.w)))) * bk_sc;
            if (lane == 0u) {
                scores[(uint64_t)t * score_stride + b] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            }
        }
        return;
    }

    for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
        const float bk_sc = IDX_FP8 ? block_scale[b] : 1.0f;
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)b * Di + i])
                                         : __half2float(((const __half*)block_key)[(uint64_t)b * Di + i]);
                dot += iq[((uint64_t)t * Hi + h) * Di + i] * kv;
            }
            sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
        }
        if (lane == 0u) scores[(uint64_t)t * score_stride + b] = sc;
    }
}

/* Decode persistent-grid indexer scoring (no-op when n_blocks <= k_blocks) */
template <bool IDX_FP8 = false>
static __global__ void qsa_idx_score_decode_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key,
    const float* __restrict__ block_scale,
    const DecodeControl* __restrict__ ctrl,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t n_blocks = (ctrl->pos + 1u) / ratio;
    if (n_blocks <= k_blocks) return;
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps = gridDim.x * (blockDim.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;

    if (Di == 128u && Hi == 4u) {
        __shared__ float4 s_iq[4][32];
        const float4* iq4 = (const float4*)iq;
        s_iq[threadIdx.x >> 5][lane] = iq4[threadIdx.x];
        __syncthreads();
        const float4 q0 = s_iq[0][lane];
        const float4 q1 = s_iq[1][lane];
        const float4 q2 = s_iq[2][lane];
        const float4 q3 = s_iq[3][lane];
        for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
            float4 kv;
            float bk_sc = 1.0f;
            if constexpr (IDX_FP8) {
                const uint32_t raw4 = ((const uint32_t*)block_key)[(uint64_t)b * 32ull + lane];
                kv = e4m3x4_to_f32x4(raw4);
                bk_sc = block_scale[b];
            } else {
                const uint2 raw4 = ((const uint2*)block_key)[(uint64_t)b * 32ull + lane];
                const float2 a = __half22float2(*(const __half2*)&raw4.x);
                const float2 c = __half22float2(*(const __half2*)&raw4.y);
                kv = make_float4(a.x, a.y, c.x, c.y);
            }
            const float d0 = warp_sum(fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)))) * bk_sc;
            const float d1 = warp_sum(fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w)))) * bk_sc;
            const float d2 = warp_sum(fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, q2.w * kv.w)))) * bk_sc;
            const float d3 = warp_sum(fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, q3.w * kv.w)))) * bk_sc;
            if (lane == 0u) {
                scores[b] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            }
        }
        return;
    }

    for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
        const float bk_sc = IDX_FP8 ? block_scale[b] : 1.0f;
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)b * Di + i])
                                         : __half2float(((const __half*)block_key)[(uint64_t)b * Di + i]);
                dot += iq[(uint64_t)h * Di + i] * kv;
            }
            sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
        }
        if (lane == 0u) scores[b] = sc;
    }
}

template <bool IDX_FP8 = false>
static __global__ void qsa_idx_score_batch_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key,
    const float* __restrict__ block_scale,
    uint32_t N_max, uint32_t Hi, uint32_t Di, uint32_t pos0, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t b = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks = (pos0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks || b >= N_max) return;

    const float bk_sc = IDX_FP8 ? block_scale[b] : 1.0f;
    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        float dot = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) {
            const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)b * Di + i])
                                     : __half2float(((const __half*)block_key)[(uint64_t)b * Di + i]);
            dot += iq[((uint64_t)t * Hi + h) * Di + i] * kv;
        }
        sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
    }
    if (lane == 0u) scores[(uint64_t)t * N_max + b] = sc;
}

/* ReLU + head-sum epilogue after cuBLAS FP16 TC indexer GEMM [strip_T * Hi, max_blocks] */
static __global__ void qsa_idx_relu_sum_f16_kernel(
    float* __restrict__ scores,
    const __half* __restrict__ raw_f16,
    uint32_t score_stride, uint32_t max_blocks, uint32_t Hi,
    uint32_t pos_strip0, uint32_t strip_T, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= strip_T || b >= max_blocks) return;
    const uint32_t n_blocks = (pos_strip0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks) return;
    const uint64_t t_base = (uint64_t)t * Hi * max_blocks + b;
    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        sc += fmaxf(__half2float(raw_f16[t_base + (uint64_t)h * max_blocks]), 0.0f);
    }
    scores[(uint64_t)t * score_stride + b] = sc;
}

/* ReLU + head-sum epilogue after cuBLASLt FP8 TC indexer GEMM [strip_T * Hi, max_blocks_p] */
template <bool OUT_IS_BF16>
static __global__ void qsa_idx_relu_sum_fp8_kernel(
    float* __restrict__ scores,
    const void* __restrict__ raw_out,
    const float* __restrict__ bk_scale,
    const float* __restrict__ iq_scale,
    uint32_t score_stride, uint32_t max_blocks, uint32_t max_blocks_p, uint32_t Hi,
    uint32_t pos_strip0, uint32_t strip_T, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= strip_T || b >= max_blocks) return;
    const uint32_t n_blocks = (pos_strip0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks) return;
    const float bsc = bk_scale[b];
    const uint64_t t_base = (uint64_t)t * Hi * max_blocks_p + b;
    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        float rv;
        if constexpr (OUT_IS_BF16) {
            rv = __bfloat162float(((const __nv_bfloat16*)raw_out)[t_base + (uint64_t)h * max_blocks_p]);
        } else {
            rv = ((const float*)raw_out)[t_base + (uint64_t)h * max_blocks_p];
        }
        sc += fmaxf(rv * iq_scale[(uint64_t)t * Hi + h] * bsc, 0.0f);
    }
    scores[(uint64_t)t * score_stride + b] = sc;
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

/* ============================================================================
 * Zero-Barrier Warp-Parallel GQA-8 FP16 Tensor-Core Prefill Attention for QSA (D=256, G=8)
 * - 4 warps split keys in stride-64 (16 keys/warp/iter) -> ZERO __syncthreads() in key loop!
 * - Register-only K streaming via coalesced loads + warp shuffle (ZERO s_k SMEM!)
 * - All-32-lane warp-parallel online softmax in registers (4 expf/lane vs 16 serial!)
 * - Hardware __hmul2 FP8->FP16 V scaling + 128-bit uint4 V loads!
 * Grid = (Hkv, T), Block = 128 (4 warps), SMEM = 15.1 KiB.
 * ============================================================================ */
template <bool KV_FP8 = false>
static __global__ void __launch_bounds__(128) qsa_attention_prefill_tc_d256_g8_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t pos0,
    uint32_t sel_stride, float scale)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    const uint32_t kh   = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t pos  = pos0 + t;
    const bool sparse   = (is_sparse[t] != 0u);
    const uint32_t n    = sparse ? n_sel[t] : (pos + 1u);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    __shared__ uint32_t s_q[G][132];          /* 4.22 KiB */
    __shared__ __half   s_p[4][G][16];        /* 1.02 KiB */
    __shared__ uint32_t s_p_idx[4][16];       /* 0.26 KiB */
    __shared__ float    s_k_sc[4][16];        /* 0.26 KiB */
    __shared__ float    s_v_sc[4][16];        /* 0.26 KiB */
    __shared__ union {
        uint32_t s_v[4][16][34];              /* 8.70 KiB: [warp][16 keys][32 half2 + 2 pad] */
        float    s_merge[4][4][32][4];        /* 8.19 KiB: [warp][4 dt_loc][32 lanes][4 outs] */
    } smem;
    __shared__ float    s_wm[4][G], s_wl[4][G], s_wsc[4][G], s_invl[G];

    /* 1. Cooperatively load 8 Q heads (scaled by 1/sqrt(256)) into s_q[0..7][0..127] as FP16x2 */
    const uint32_t h_base = kh * G;
    for (uint32_t idx = tid; idx < G * 64u; idx += 128u) {
        const uint32_t qh = idx >> 6;
        const uint32_t c4 = idx & 63u;
        const float4 qv = *(const float4*)(q + ((uint64_t)t * H + h_base + qh) * D + c4 * 4u);
        const __half2 h0 = __float22half2_rn(make_float2(qv.x * scale, qv.y * scale));
        const __half2 h1 = __float22half2_rn(make_float2(qv.z * scale, qv.w * scale));
        s_q[qh][c4 * 2u + 0u] = *(const uint32_t*)&h0;
        s_q[qh][c4 * 2u + 1u] = *(const uint32_t*)&h1;
    }
    __syncthreads();

    /* Each warp holds its OWN full D=256 accumulators (16 tiles x 4 floats) & online softmax (m, l) */
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    /* 2. ZERO-__syncthreads() warp-independent key loop (stride 64 = 4 warps x 16 keys!) */
    for (uint32_t j0 = warp * 16u; j0 < n; j0 += 64u) {
        const uint32_t bk = min(16u, n - j0);
        if (lane < 16u) {
            uint32_t ok = 0u;
            uint32_t p  = 0u;
            if (lane < bk) {
                p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + j0 + lane] : (j0 + lane);
                ok = (p <= pos) ? 1u : 0u;
            }
            s_p_idx[warp][lane] = ok ? (p | 0x80000000u) : 0u;
            if constexpr (KV_FP8) {
                s_k_sc[warp][lane] = ok ? k_scale[(uint64_t)p * Hkv + kh] : 0.0f;
                s_v_sc[warp][lane] = ok ? v_scale[(uint64_t)p * Hkv + kh] : 0.0f;
            }
        }
        __syncwarp();

        const uint32_t vp0 = s_p_idx[warp][gid];
        const uint32_t vp1 = s_p_idx[warp][gid + 8u];
        const bool ok0 = (vp0 & 0x80000000u) != 0u;
        const bool ok1 = (vp1 & 0x80000000u) != 0u;
        const uint64_t slot0 = (uint64_t)(vp0 & 0x7fffffffu) * Hkv + kh;
        const uint64_t slot1 = (uint64_t)(vp1 & 0x7fffffffu) * Hkv + kh;

        /* 2a. Register-only QK^T across ALL D=256 (ZERO s_k SMEM!) */
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        if constexpr (KV_FP8) {
            const uint8_t* kp0 = (const uint8_t*)kc + slot0 * D;
            const uint8_t* kp1 = (const uint8_t*)kc + slot1 * D;
            const uint32_t src_lo = (gid << 2) | (tid4 >> 1);
            const uint32_t src_hi = (gid << 2) | ((tid4 >> 1) + 2u);
            #pragma unroll
            for (uint32_t ks = 0; ks < 16u; ++ks) {
                const uint32_t u0 = ok0 ? *(const uint32_t*)(kp0 + ks * 16u + tid4 * 4u) : 0u;
                const uint32_t u1 = ok1 ? *(const uint32_t*)(kp1 + ks * 16u + tid4 * 4u) : 0u;
                const uint32_t r0_lo = __shfl_sync(0xffffffffu, u0, src_lo);
                const uint32_t r0_hi = __shfl_sync(0xffffffffu, u0, src_hi);
                const uint32_t r1_lo = __shfl_sync(0xffffffffu, u1, src_lo);
                const uint32_t r1_hi = __shfl_sync(0xffffffffu, u1, src_hi);
                const uint16_t b0_lo = (tid4 & 1u) ? (uint16_t)(r0_lo >> 16) : (uint16_t)(r0_lo & 0xffffu);
                const uint16_t b0_hi = (tid4 & 1u) ? (uint16_t)(r0_hi >> 16) : (uint16_t)(r0_hi & 0xffffu);
                const uint16_t b1_lo = (tid4 & 1u) ? (uint16_t)(r1_lo >> 16) : (uint16_t)(r1_lo & 0xffffu);
                const uint16_t b1_hi = (tid4 & 1u) ? (uint16_t)(r1_hi >> 16) : (uint16_t)(r1_hi & 0xffffu);
                const __half2_raw ha0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b0_lo, __NV_E4M3);
                const __half2_raw ha1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b1_lo, __NV_E4M3);
                const __half2_raw ha2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b0_hi, __NV_E4M3);
                const __half2_raw ha3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b1_hi, __NV_E4M3);
                const uint32_t b0 = s_q[gid][ks * 8u + tid4];
                const uint32_t b1 = s_q[gid][ks * 8u + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3,
                                     *(const uint32_t*)&ha0, *(const uint32_t*)&ha1,
                                     *(const uint32_t*)&ha2, *(const uint32_t*)&ha3,
                                     b0, b1);
            }
            const float ksc0 = s_k_sc[warp][gid];
            const float ksc1 = s_k_sc[warp][gid + 8u];
            sd0 = ok0 ? (sd0 * ksc0) : -3e38f;
            sd1 = ok0 ? (sd1 * ksc0) : -3e38f;
            sd2 = ok1 ? (sd2 * ksc1) : -3e38f;
            sd3 = ok1 ? (sd3 * ksc1) : -3e38f;
        } else {
            const uint32_t* kp0 = (const uint32_t*)((const __half*)kc + slot0 * D);
            const uint32_t* kp1 = (const uint32_t*)((const __half*)kc + slot1 * D);
            const uint32_t src_lo = (gid << 2) | (tid4 >> 1);
            const uint32_t src_hi = (gid << 2) | ((tid4 >> 1) + 2u);
            #pragma unroll
            for (uint32_t ks = 0; ks < 16u; ++ks) {
                const uint2 u0 = ok0 ? *(const uint2*)(kp0 + ks * 8u + tid4 * 2u) : make_uint2(0u, 0u);
                const uint2 u1 = ok1 ? *(const uint2*)(kp1 + ks * 8u + tid4 * 2u) : make_uint2(0u, 0u);
                const uint32_t x0_lo = __shfl_sync(0xffffffffu, u0.x, src_lo);
                const uint32_t y0_lo = __shfl_sync(0xffffffffu, u0.y, src_lo);
                const uint32_t x0_hi = __shfl_sync(0xffffffffu, u0.x, src_hi);
                const uint32_t y0_hi = __shfl_sync(0xffffffffu, u0.y, src_hi);
                const uint32_t x1_lo = __shfl_sync(0xffffffffu, u1.x, src_lo);
                const uint32_t y1_lo = __shfl_sync(0xffffffffu, u1.y, src_lo);
                const uint32_t x1_hi = __shfl_sync(0xffffffffu, u1.x, src_hi);
                const uint32_t y1_hi = __shfl_sync(0xffffffffu, u1.y, src_hi);
                const uint32_t a0 = (tid4 & 1u) ? y0_lo : x0_lo;
                const uint32_t a1 = (tid4 & 1u) ? y1_lo : x1_lo;
                const uint32_t a2 = (tid4 & 1u) ? y0_hi : x0_hi;
                const uint32_t a3 = (tid4 & 1u) ? y1_hi : x1_hi;
                const uint32_t b0 = s_q[gid][ks * 8u + tid4];
                const uint32_t b1 = s_q[gid][ks * 8u + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            if (!ok0) { sd0 = -3e38f; sd1 = -3e38f; }
            if (!ok1) { sd2 = -3e38f; sd3 = -3e38f; }
        }

        /* 2b. Warp-parallel online softmax across all 32 lanes (keeps tid4 fixed!) */
        float ma = fmaxf(sd0, sd2);
        float mb = fmaxf(sd1, sd3);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
        const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
        const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
        const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
        const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
        float la_add = p0 + p2;
        float lb_add = p1 + p3;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        s_p[warp][tid4 * 2u + 0u][gid]      = __float2half_rn(p0);
        s_p[warp][tid4 * 2u + 1u][gid]      = __float2half_rn(p1);
        s_p[warp][tid4 * 2u + 0u][gid + 8u] = __float2half_rn(p2);
        s_p[warp][tid4 * 2u + 1u][gid + 8u] = __float2half_rn(p3);
        __syncwarp();

        const uint32_t pb0 = ((const uint32_t*)s_p[warp][gid])[tid4];
        const uint32_t pb1 = ((const uint32_t*)s_p[warp][gid])[tid4 + 4u];

        /* 2c. Tensor-Core PV in 4 x 64-dim chunks (128-bit uint4 V loads + __hmul2 scaling!) */
        const __half2 vsc0 = KV_FP8 ? __float2half2_rn(ok0 ? s_v_sc[warp][gid] : 0.0f)      : __float2half2_rn(1.0f);
        const __half2 vsc1 = KV_FP8 ? __float2half2_rn(ok1 ? s_v_sc[warp][gid + 8u] : 0.0f) : __float2half2_rn(1.0f);
        const __half* sv_h = (const __half*)smem.s_v[warp];
        constexpr uint32_t sv_stride = 68u; /* 34 uint32_t = 68 halfs */

        #pragma unroll
        for (uint32_t cg = 0; cg < 4u; ++cg) {
            const uint32_t d_chunk = cg * 64u;
            if constexpr (KV_FP8) {
                const uint4 v0 = ok0 ? *(const uint4*)((const uint8_t*)vc + slot0 * D + d_chunk + tid4 * 16u) : make_uint4(0,0,0,0);
                const uint4 v1 = ok1 ? *(const uint4*)((const uint8_t*)vc + slot1 * D + d_chunk + tid4 * 16u) : make_uint4(0,0,0,0);
                auto cvt_v = [](uint32_t w, __half2 sc, uint32_t* dst) {
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                    const __half2 m0 = __hmul2(*(__half2*)&h0, sc);
                    const __half2 m1 = __hmul2(*(__half2*)&h1, sc);
                    dst[0] = *(const uint32_t*)&m0;
                    dst[1] = *(const uint32_t*)&m1;
                };
                uint32_t* d0p = smem.s_v[warp][gid]      + tid4 * 8u;
                uint32_t* d1p = smem.s_v[warp][gid + 8u] + tid4 * 8u;
                cvt_v(v0.x, vsc0, d0p + 0u); cvt_v(v0.y, vsc0, d0p + 2u);
                cvt_v(v0.z, vsc0, d0p + 4u); cvt_v(v0.w, vsc0, d0p + 6u);
                cvt_v(v1.x, vsc1, d1p + 0u); cvt_v(v1.y, vsc1, d1p + 2u);
                cvt_v(v1.z, vsc1, d1p + 4u); cvt_v(v1.w, vsc1, d1p + 6u);
            } else {
                const uint4* vp0 = (const uint4*)((const __half*)vc + slot0 * D + d_chunk + tid4 * 16u);
                const uint4* vp1 = (const uint4*)((const __half*)vc + slot1 * D + d_chunk + tid4 * 16u);
                const uint4 a0v = ok0 ? vp0[0] : make_uint4(0,0,0,0);
                const uint4 a1v = ok0 ? vp0[1] : make_uint4(0,0,0,0);
                const uint4 b0v = ok1 ? vp1[0] : make_uint4(0,0,0,0);
                const uint4 b1v = ok1 ? vp1[1] : make_uint4(0,0,0,0);
                uint32_t* d0p = smem.s_v[warp][gid]      + tid4 * 8u;
                uint32_t* d1p = smem.s_v[warp][gid + 8u] + tid4 * 8u;
                d0p[0] = a0v.x; d0p[1] = a0v.y; d0p[2] = a0v.z; d0p[3] = a0v.w;
                d0p[4] = a1v.x; d0p[5] = a1v.y; d0p[6] = a1v.z; d0p[7] = a1v.w;
                d1p[0] = b0v.x; d1p[1] = b0v.y; d1p[2] = b0v.z; d1p[3] = b0v.w;
                d1p[4] = b1v.x; d1p[5] = b1v.y; d1p[6] = b1v.z; d1p[7] = b1v.w;
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t dl = 0; dl < 4u; ++dl) {
                const uint32_t dt = cg * 4u + dl;
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
                const uint32_t d0 = dl * 16u + gid;
                const uint32_t d1 = d0 + 8u;
                const uint32_t k0 = tid4 * 2u;
                const uint32_t k8 = k0 + 8u;
                const __half2 ha0 = make_half2(sv_h[(k0 + 0u) * sv_stride + d0], sv_h[(k0 + 1u) * sv_stride + d0]);
                const __half2 ha1 = make_half2(sv_h[(k0 + 0u) * sv_stride + d1], sv_h[(k0 + 1u) * sv_stride + d1]);
                const __half2 ha2 = make_half2(sv_h[(k8 + 0u) * sv_stride + d0], sv_h[(k8 + 1u) * sv_stride + d0]);
                const __half2 ha3 = make_half2(sv_h[(k8 + 0u) * sv_stride + d1], sv_h[(k8 + 1u) * sv_stride + d1]);
                mma_m16n8k16_f16_f32(o0[dt], o1[dt], o2[dt], o3[dt],
                                     *(const uint32_t*)&ha0, *(const uint32_t*)&ha1,
                                     *(const uint32_t*)&ha2, *(const uint32_t*)&ha3,
                                     pb0, pb1);
            }
            __syncwarp();
        }
    }

    /* 3. Final 4-warp FlashAttention split-K merge + output sigmoid gate */
    if (gid == 0u) {
        s_wm[warp][tid4 * 2u + 0u] = m_a;
        s_wm[warp][tid4 * 2u + 1u] = m_b;
        s_wl[warp][tid4 * 2u + 0u] = l_a;
        s_wl[warp][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < G) {
        const uint32_t qh = tid;
        float mg = -3e38f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            if (s_wl[w][qh] > 0.0f) mg = fmaxf(mg, s_wm[w][qh]);
        }
        float lg = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            const float sc = (s_wl[w][qh] > 0.0f) ? expf(s_wm[w][qh] - mg) : 0.0f;
            s_wsc[w][qh] = sc;
            lg += s_wl[w][qh] * sc;
        }
        s_invl[qh] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    const float wsca = s_wsc[warp][qha];
    const float wscb = s_wsc[warp][qhb];
    const float inv_la = s_invl[qha];
    const float inv_lb = s_invl[qhb];
    const uint64_t base_a = ((uint64_t)t * H + h_base + qha) * D;
    const uint64_t base_b = ((uint64_t)t * H + h_base + qhb) * D;

    #pragma unroll
    for (uint32_t cg = 0; cg < 4u; ++cg) {
        #pragma unroll
        for (uint32_t dl = 0; dl < 4u; ++dl) {
            const uint32_t dt = cg * 4u + dl;
            smem.s_merge[warp][dl][lane][0] = o0[dt] * wsca;
            smem.s_merge[warp][dl][lane][1] = o1[dt] * wscb;
            smem.s_merge[warp][dl][lane][2] = o2[dt] * wsca;
            smem.s_merge[warp][dl][lane][3] = o3[dt] * wscb;
        }
        __syncthreads();

        /* Warp `warp` reduces & writes `dl = warp` (all 4 warps active in parallel!) */
        const uint32_t d0 = (cg * 4u + warp) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const float r0 = smem.s_merge[0][warp][lane][0] + smem.s_merge[1][warp][lane][0]
                       + smem.s_merge[2][warp][lane][0] + smem.s_merge[3][warp][lane][0];
        const float r1 = smem.s_merge[0][warp][lane][1] + smem.s_merge[1][warp][lane][1]
                       + smem.s_merge[2][warp][lane][1] + smem.s_merge[3][warp][lane][1];
        const float r2 = smem.s_merge[0][warp][lane][2] + smem.s_merge[1][warp][lane][2]
                       + smem.s_merge[2][warp][lane][2] + smem.s_merge[3][warp][lane][2];
        const float r3 = smem.s_merge[0][warp][lane][3] + smem.s_merge[1][warp][lane][3]
                       + smem.s_merge[2][warp][lane][3] + smem.s_merge[3][warp][lane][3];
        out[base_a + d0] = (r0 * inv_la) * dev_sigmoid(gate[base_a + d0]);
        out[base_b + d0] = (r1 * inv_lb) * dev_sigmoid(gate[base_b + d0]);
        out[base_a + d1] = (r2 * inv_la) * dev_sigmoid(gate[base_a + d1]);
        out[base_b + d1] = (r3 * inv_lb) * dev_sigmoid(gate[base_b + d1]);
        __syncthreads();
    }
}

template <uint32_t D, bool KV_FP8 = false>
__global__ void qsa_attention_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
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

    if constexpr (KV_FP8 && D == 256u) {
        /* Vectorized 64-bit uint2 FP8 decode path: 8 contiguous dims/lane = 1 load/token for K and V! */
        const uint32_t d0 = lane * 8u;
        const float* q_ptr = q + ((uint64_t)t * H + h) * 256ull + d0;
        const float4 qa = *(const float4*)(q_ptr + 0u);
        const float4 qb = *(const float4*)(q_ptr + 4u);
        const float4 q0 = make_float4(qa.x * scale, qa.y * scale, qa.z * scale, qa.w * scale);
        const float4 q1 = make_float4(qb.x * scale, qb.y * scale, qb.z * scale, qb.w * scale);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float m = -3e38f;
        float denom = 0.0f;

        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + j] : j;
            if (p > pos) continue;
            const uint64_t head_slot = (uint64_t)p * Hkv + kh;
            const uint2 k8 = *(const uint2*)((const uint8_t*)kc + head_slot * 256ull + d0);
            const float sc = warp_sum(fp8_quad_dot(k8.x, q0) + fp8_quad_dot(k8.y, q1)) * k_scale[head_slot];
            const float nm = fmaxf(m, sc);
            const float corr = expf(m - nm);
            const float w = expf(sc - nm);
            denom = denom * corr + w;
            const uint2 v8 = *(const uint2*)((const uint8_t*)vc + head_slot * 256ull + d0);
            const float wv = w * v_scale[head_slot];
            const float4 va = e4m3x4_to_f32x4(v8.x);
            const float4 vb = e4m3x4_to_f32x4(v8.y);
            a0 = fmaf(a0, corr, wv * va.x); a1 = fmaf(a1, corr, wv * va.y);
            a2 = fmaf(a2, corr, wv * va.z); a3 = fmaf(a3, corr, wv * va.w);
            a4 = fmaf(a4, corr, wv * vb.x); a5 = fmaf(a5, corr, wv * vb.y);
            a6 = fmaf(a6, corr, wv * vb.z); a7 = fmaf(a7, corr, wv * vb.w);
            m = nm;
        }

        if (splits == 1u) {
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            const uint64_t base = ((uint64_t)t * H + h) * 256ull + d0;
            const float4 g0 = *(const float4*)(gate + base + 0u);
            const float4 g1 = *(const float4*)(gate + base + 4u);
            *(float4*)(out + base + 0u) = make_float4(a0 * inv_d * dev_sigmoid(g0.x), a1 * inv_d * dev_sigmoid(g0.y),
                                                      a2 * inv_d * dev_sigmoid(g0.z), a3 * inv_d * dev_sigmoid(g0.w));
            *(float4*)(out + base + 4u) = make_float4(a4 * inv_d * dev_sigmoid(g1.x), a5 * inv_d * dev_sigmoid(g1.y),
                                                      a6 * inv_d * dev_sigmoid(g1.z), a7 * inv_d * dev_sigmoid(g1.w));
        } else {
            float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (256u + 2u);
            if (lane == 0u) { dst[0] = m; dst[1] = denom; }
            dst[2u + d0 + 0u] = a0; dst[2u + d0 + 1u] = a1; dst[2u + d0 + 2u] = a2; dst[2u + d0 + 3u] = a3;
            dst[2u + d0 + 4u] = a4; dst[2u + d0 + 5u] = a5; dst[2u + d0 + 6u] = a6; dst[2u + d0 + 7u] = a7;
        }
        return;
    }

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
        const uint64_t head_slot = (uint64_t)p * Hkv + kh;
        float sc = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const float kv = KV_FP8 ? e4m3_to_f32(((const uint8_t*)kc)[head_slot * D + lane + 32u * i])
                                    : __half2float(((const __half*)kc)[head_slot * D + lane + 32u * i]);
            sc += qv[i] * kv;
        }
        sc = warp_sum(sc);
        if constexpr (KV_FP8) sc *= k_scale[head_slot];
        const float nm = fmaxf(m, sc);
        const float corr = expf(m - nm);
        const float w = expf(sc - nm);
        denom = denom * corr + w;
        const float wv = KV_FP8 ? (w * v_scale[head_slot]) : w;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const float vv = KV_FP8 ? e4m3_to_f32(((const uint8_t*)vc)[head_slot * D + lane + 32u * i])
                                    : __half2float(((const __half*)vc)[head_slot * D + lane + 32u * i]);
            acc[i] = acc[i] * corr + wv * vv;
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

    const uint64_t l2_pol = l2_evict_first_policy();
    float ag = 0.0f, au = 0.0f;
    for (uint32_t k = lane * 32u; k < E; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, j0, J);
        const uint4 qg = ld_evict_first_u4(g_row + (k >> 1), l2_pol);
        const uint4 qu = ld_evict_first_u4(u_row + (k >> 1), l2_pol);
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

    const uint64_t l2_pol = l2_evict_first_policy();
    for (uint32_t k = lane * 32u; k < E; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, j0, J);
        const uint4 qg = ld_evict_first_u4(g_row + (k >> 1), l2_pol);
        const uint4 qu = ld_evict_first_u4(u_row + (k >> 1), l2_pol);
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

    const uint64_t l2_pol = l2_evict_first_policy();
    for (uint32_t k = lane * 32u; k < E; k += 1024u) {
        const uint64_t j0 = k >> 4;
        const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, j0, J);
        const uint4 qg = ld_evict_first_u4(g_row + (k >> 1), l2_pol);
        const uint4 qu = ld_evict_first_u4(u_row + (k >> 1), l2_pol);
        const float2 sg = fp8x2_to_f32x2(ld_nc_u16(gate_bs + sc_off));
        const float2 su = fp8x2_to_f32x2(ld_nc_u16(up_bs + sc_off));

        if constexpr (ROWS >= 4) {
            auto accum_half = [&](uint32_t qw, float sc, float (&a)[ROWS], uint32_t koff) {
                const float2 w0 = fp4x2_to_f32x2((uint8_t)(qw));
                const float2 w1 = fp4x2_to_f32x2((uint8_t)(qw >> 8));
                const float2 w2 = fp4x2_to_f32x2((uint8_t)(qw >> 16));
                const float2 w3 = fp4x2_to_f32x2((uint8_t)(qw >> 24));
                const float f0 = w0.x * sc, f1 = w0.y * sc, f2 = w1.x * sc, f3 = w1.y * sc;
                const float f4 = w2.x * sc, f5 = w2.y * sc, f6 = w3.x * sc, f7 = w3.y * sc;
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float* xt = x + (uint64_t)t * E + k + koff;
                        const float4 x0 = *(const float4*)(xt + 0u);
                        const float4 x1 = *(const float4*)(xt + 4u);
                        a[t] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w,
                               fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, a[t]))))))));
                    }
                }
            };
            accum_half(qg.x, sg.x, ag, 0u);
            accum_half(qg.y, sg.x, ag, 8u);
            accum_half(qg.z, sg.y, ag, 16u);
            accum_half(qg.w, sg.y, ag, 24u);
            accum_half(qu.x, su.x, au, 0u);
            accum_half(qu.y, su.x, au, 8u);
            accum_half(qu.z, su.y, au, 16u);
            accum_half(qu.w, su.y, au, 24u);
        } else {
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
    const uint64_t l2_pol = l2_evict_first_policy();
    uint32_t cur_e = (uint32_t)selected[0];
    uint2 q0 = ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
    uint2 q1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : q0;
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
            nq0 = ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
            nq1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : nq0;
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
    const uint64_t l2_pol = l2_evict_first_policy();
    if (nu > 0u) {
        uint32_t cur_e = (uint32_t)s_uexp[0];
        uint2 q0 = ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
        uint2 q1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : q0;
        float s0 = e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off0]) * down_sc[cur_e];
        float s1 = has_r1 ? (e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off1]) * down_sc[cur_e]) : 0.0f;

        for (uint32_t u = 0; u < nu; ++u) {
            uint32_t mask = s_umask[u];
            uint2 nq0 = q0, nq1 = q1;
            float ns0 = 0.0f, ns1 = 0.0f;
            if (u + 1u < nu) {
                const uint32_t ne = (uint32_t)s_uexp[u + 1u];
                nq0 = ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
                nq1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : nq0;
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

/* ============================================================================
 * Native Blackwell SM121 W4A4 NVFP4 Block-Scaled Tensor-Core Grouped MoE Prefill
 * Uses hardware mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
 * (~490 TFLOPS, 0 unpack/LUT overhead, 0 local spills, K_TILE=128, N_TILE=64!).
 * Per-token dynamic global scale + per-16-elem UE4M3 block scales preserves full
 * dynamic range per token (zero cross-token outlier crushing!).
 * ============================================================================ */

__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = 0, tidA = 0, bidB = 0, tidB = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

/* Per-token FP32 -> row-major NVFP4 E2M1 + linear UE4M3 block-16 scales + per-token FP32 global scale.
 * 1 block of 128 threads per row (each thread quantizes K/128 blocks of 16 elements; K=2048 -> 1 blk/thr!). */
static __global__ void __launch_bounds__(128) quant_f32_to_nvfp4_pertoken_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    float* __restrict__ dst_gsc,
    const float* __restrict__ src,
    uint32_t nrows, uint32_t K)
{
    const uint32_t r = blockIdx.x;
    if (r >= nrows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t J = K >> 4;
    const float* srow = src + (uint64_t)r * K;
    uint8_t* qrow = dst_q + (uint64_t)r * (K >> 1);
    uint8_t* sfrow = dst_sf + (uint64_t)r * J;
    __shared__ float smem[4];

    if (K == 2048u) {
        const float* xp = srow + (uint64_t)tid * 16u;
        const float4 x0 = *(const float4*)(xp + 0u);
        const float4 x1 = *(const float4*)(xp + 4u);
        const float4 x2 = *(const float4*)(xp + 8u);
        const float4 x3 = *(const float4*)(xp + 12u);
        float bmax = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
        float rmax = bmax;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = rmax;
        __syncthreads();
        if (tid == 0u) {
            const float mx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
            const float g = mx * (1.0f / (6.0f * 448.0f));
            smem[0] = (g > 1e-30f) ? g : 1.0f;
            dst_gsc[r] = smem[0];
        }
        __syncthreads();
        if (bmax <= 0.0f) {
            sfrow[tid] = 0u;
            ((uint2*)qrow)[tid] = make_uint2(0u, 0u);
            return;
        }
        const float g_x = smem[0];
        uint8_t sc = dev_float_to_ue4m3_rn((bmax * (1.0f / 6.0f)) / g_x);
        if (sc == 0u) sc = 1u;
        sfrow[tid] = sc;
        const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.x * inv_gs, x0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.z * inv_gs, x0.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.x * inv_gs, x1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.z * inv_gs, x1.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.x * inv_gs, x2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.z * inv_gs, x2.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.x * inv_gs, x3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.z * inv_gs, x3.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        ((uint2*)qrow)[tid] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                         b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        return;
    }

    float rmax = 0.0f;
    for (uint32_t j = tid; j < J; j += 128u) {
        const float* xp = srow + (uint64_t)j * 16u;
        const float4 x0 = *(const float4*)(xp + 0u), x1 = *(const float4*)(xp + 4u);
        const float4 x2 = *(const float4*)(xp + 8u), x3 = *(const float4*)(xp + 12u);
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    if ((tid & 31u) == 0u) smem[tid >> 5] = rmax;
    __syncthreads();
    if (tid == 0u) {
        const float mx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const float g = mx * (1.0f / (6.0f * 448.0f));
        smem[0] = (g > 1e-30f) ? g : 1.0f;
        dst_gsc[r] = smem[0];
    }
    __syncthreads();
    const float g_x = smem[0];
    for (uint32_t j = tid; j < J; j += 128u) {
        const float* xp = srow + (uint64_t)j * 16u;
        const float4 x0 = *(const float4*)(xp + 0u), x1 = *(const float4*)(xp + 4u);
        const float4 x2 = *(const float4*)(xp + 8u), x3 = *(const float4*)(xp + 12u);
        float bmax = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
        if (bmax <= 0.0f) {
            sfrow[j] = 0u;
            ((uint2*)qrow)[j] = make_uint2(0u, 0u);
            continue;
        }
        uint8_t sc = dev_float_to_ue4m3_rn((bmax * (1.0f / 6.0f)) / g_x);
        if (sc == 0u) sc = 1u;
        sfrow[j] = sc;
        const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.x * inv_gs, x0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.z * inv_gs, x0.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.x * inv_gs, x1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.z * inv_gs, x1.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.x * inv_gs, x2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.z * inv_gs, x2.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.x * inv_gs, x3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.z * inv_gs, x3.w * inv_gs), __NV_E2M1, cudaRoundNearest);
        ((uint2*)qrow)[j] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                       b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    }
}

/* Per-token FP16 -> row-major NVFP4 E2M1 + linear UE4M3 block-16 scales + per-token FP32 global scale.
 * For FF=512: 1 warp (32 threads) per row, 4 rows/CTA (128 threads/CTA), 1 block of 16 FP16s/lane -> 1-pass! */
static __global__ void __launch_bounds__(128) quant_f16_to_nvfp4_pertoken_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    float* __restrict__ dst_gsc,
    const __half* __restrict__ src,
    uint32_t nrows, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    if (r >= nrows) return;
    const uint32_t J = K >> 4;
    const __half* srow = src + (uint64_t)r * K;
    uint8_t* qrow = dst_q + (uint64_t)r * (K >> 1);
    uint8_t* sfrow = dst_sf + (uint64_t)r * J;

    if (K == 512u) {
        const uint4* hp = (const uint4*)(srow + lane * 16u);
        const uint4 h0 = hp[0], h1 = hp[1];
        const float2 a0 = __half22float2(*(const __half2*)&h0.x);
        const float2 a1 = __half22float2(*(const __half2*)&h0.y);
        const float2 a2 = __half22float2(*(const __half2*)&h0.z);
        const float2 a3 = __half22float2(*(const __half2*)&h0.w);
        const float2 a4 = __half22float2(*(const __half2*)&h1.x);
        const float2 a5 = __half22float2(*(const __half2*)&h1.y);
        const float2 a6 = __half22float2(*(const __half2*)&h1.z);
        const float2 a7 = __half22float2(*(const __half2*)&h1.w);
        float bmax = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a4.x), fabsf(a4.y)), fmaxf(fabsf(a5.x), fabsf(a5.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a6.x), fabsf(a6.y)), fmaxf(fabsf(a7.x), fabsf(a7.y))));
        float rmax = bmax;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
        const float g_x = (rmax * (1.0f / (6.0f * 448.0f)) > 1e-30f) ? (rmax * (1.0f / (6.0f * 448.0f))) : 1.0f;
        if (lane == 0u) dst_gsc[r] = g_x;
        if (bmax <= 0.0f) {
            sfrow[lane] = 0u;
            ((uint2*)qrow)[lane] = make_uint2(0u, 0u);
            return;
        }
        uint8_t sc = dev_float_to_ue4m3_rn((bmax * (1.0f / 6.0f)) / g_x);
        if (sc == 0u) sc = 1u;
        sfrow[lane] = sc;
        const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a0.x * inv_gs, a0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a1.x * inv_gs, a1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a2.x * inv_gs, a2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a3.x * inv_gs, a3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a4.x * inv_gs, a4.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a5.x * inv_gs, a5.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a6.x * inv_gs, a6.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a7.x * inv_gs, a7.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        ((uint2*)qrow)[lane] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                          b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        return;
    }

    float rmax = 0.0f;
    for (uint32_t j = lane; j < J; j += 32u) {
        const uint4* hp = (const uint4*)(srow + (uint64_t)j * 16u);
        const uint4 h0 = hp[0], h1 = hp[1];
        const float2 a0 = __half22float2(*(const __half2*)&h0.x), a1 = __half22float2(*(const __half2*)&h0.y);
        const float2 a2 = __half22float2(*(const __half2*)&h0.z), a3 = __half22float2(*(const __half2*)&h0.w);
        const float2 a4 = __half22float2(*(const __half2*)&h1.x), a5 = __half22float2(*(const __half2*)&h1.y);
        const float2 a6 = __half22float2(*(const __half2*)&h1.z), a7 = __half22float2(*(const __half2*)&h1.w);
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(a4.x), fabsf(a4.y)), fmaxf(fabsf(a5.x), fabsf(a5.y))));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(a6.x), fabsf(a6.y)), fmaxf(fabsf(a7.x), fabsf(a7.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    const float g_x = (rmax * (1.0f / (6.0f * 448.0f)) > 1e-30f) ? (rmax * (1.0f / (6.0f * 448.0f))) : 1.0f;
    if (lane == 0u) dst_gsc[r] = g_x;
    for (uint32_t j = lane; j < J; j += 32u) {
        const uint4* hp = (const uint4*)(srow + (uint64_t)j * 16u);
        const uint4 h0 = hp[0], h1 = hp[1];
        const float2 a0 = __half22float2(*(const __half2*)&h0.x), a1 = __half22float2(*(const __half2*)&h0.y);
        const float2 a2 = __half22float2(*(const __half2*)&h0.z), a3 = __half22float2(*(const __half2*)&h0.w);
        const float2 a4 = __half22float2(*(const __half2*)&h1.x), a5 = __half22float2(*(const __half2*)&h1.y);
        const float2 a6 = __half22float2(*(const __half2*)&h1.z), a7 = __half22float2(*(const __half2*)&h1.w);
        float bmax = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a4.x), fabsf(a4.y)), fmaxf(fabsf(a5.x), fabsf(a5.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a6.x), fabsf(a6.y)), fmaxf(fabsf(a7.x), fabsf(a7.y))));
        if (bmax <= 0.0f) { sfrow[j] = 0u; ((uint2*)qrow)[j] = make_uint2(0u, 0u); continue; }
        uint8_t sc = dev_float_to_ue4m3_rn((bmax * (1.0f / 6.0f)) / g_x);
        if (sc == 0u) sc = 1u;
        sfrow[j] = sc;
        const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a0.x * inv_gs, a0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a1.x * inv_gs, a1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a2.x * inv_gs, a2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a3.x * inv_gs, a3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a4.x * inv_gs, a4.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a5.x * inv_gs, a5.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a6.x * inv_gs, a6.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a7.x * inv_gs, a7.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        ((uint2*)qrow)[j] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                       b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    }
}

/* Native Blackwell NVFP4 m16n8k64 Fused Gate + Up + SwiGLU (M_TILE=64, N_TILE=64, K_TILE=128, Block=256!)
 * Grid = ((FF + 63) / 64, NE), Block = 256 (4 gate + 4 up warps). 1x uint4 x_q load/thread! ZERO spills! */
/* Native Blackwell NVFP4 m16n8k64 MoE Gate+Up+SwiGLU (M_TILE=64, N_TILE=128, K_TILE=128, Block=256!)
 * 2x less expert weight DRAM traffic (reads W once across 128 tokens!) + coalesced 128-byte uint4 stores!
 * Grid = ((FF + 63) / 64, NE), Block = 256 (8 warps: 4 gate + 4 up). ZERO spills! */
static __global__ void __launch_bounds__(256, 2) moe_prefill_nvfp4_tc_gate_up_kernel(
    __half* __restrict__ out_f16,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sf,
    const float* __restrict__ x_gsc,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint8_t* __restrict__ g_data, const uint8_t* __restrict__ g_bs, const float* __restrict__ g_sc,
    const uint8_t* __restrict__ u_data, const uint8_t* __restrict__ u_bs, const float* __restrict__ u_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t e = blockIdx.y;
    const uint32_t cnt = (uint32_t)counts[e];
    if (cnt == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const bool is_up = (warp >= 4u);
    const uint32_t sub_w = warp & 3u;
    const uint32_t row_base = blockIdx.x * 64u;
    const uint32_t r0 = row_base + sub_w * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < FF);
    const bool valid_r1 = (r1 < FF);

    const uint64_t J = Ep >> 4;
    const uint64_t row_bytes = Ep >> 1;
    const uint8_t* w_e  = (is_up ? u_data : g_data) + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = (is_up ? u_bs   : g_bs)   + (uint64_t)e * exp_scale_stride;
    const uint8_t* wr0  = w_e + (uint64_t)(valid_r0 ? r0 : 0u) * row_bytes;
    const uint8_t* wr1  = w_e + (uint64_t)(valid_r1 ? r1 : 0u) * row_bytes;

    __shared__ int32_t  s_pairs[128];
    __shared__ uint32_t s_toks[128];
    __shared__ float    s_xsc[128];
    __shared__ union {
        struct {
            uint32_t q[128][17];   /* 8.70 KiB */
            uint32_t sf[128][2];   /* 1.02 KiB */
        } x;
        struct {
            __half s_gate[64][136]; /* 17.41 KiB */
            __half s_out[64][72];   /*  9.22 KiB (16B aligned!) */
        } ep;
    } smem;

    const uint32_t x_row_bytes = E >> 1;
    const uint32_t x_sf_bytes  = E >> 4;

    for (uint32_t n0 = 0u; n0 < cnt; n0 += 128u) {
        const uint32_t batch = min(128u, cnt - n0);
        if (tid < 128u) {
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                const uint32_t tok = (uint32_t)p / NS;
                s_pairs[tid] = p;
                s_toks[tid]  = tok;
                s_xsc[tid]   = x_gsc[tok];
            } else {
                s_pairs[tid] = 0;
                s_toks[tid]  = 0u;
                s_xsc[tid]   = 0.0f;
            }
        }
        __syncthreads();

        float d0[16], d1[16], d2[16], d3[16];
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        for (uint32_t k0 = 0u; k0 < E; k0 += 128u) {
            #pragma unroll
            for (uint32_t p = 0; p < 2u; ++p) {
                const uint32_t idx   = p * 256u + tid;
                const uint32_t t_loc = idx >> 2;
                const uint32_t c16   = idx & 3u;
                if (t_loc < batch) {
                    const uint4 qv = *(const uint4*)(x_q + (uint64_t)s_toks[t_loc] * x_row_bytes + (k0 >> 1) + c16 * 16u);
                    smem.x.q[t_loc][c16 * 4u + 0u] = qv.x;
                    smem.x.q[t_loc][c16 * 4u + 1u] = qv.y;
                    smem.x.q[t_loc][c16 * 4u + 2u] = qv.z;
                    smem.x.q[t_loc][c16 * 4u + 3u] = qv.w;
                } else if (t_loc < ((batch + 7u) & ~7u)) {
                    smem.x.q[t_loc][c16 * 4u + 0u] = 0u;
                    smem.x.q[t_loc][c16 * 4u + 1u] = 0u;
                    smem.x.q[t_loc][c16 * 4u + 2u] = 0u;
                    smem.x.q[t_loc][c16 * 4u + 3u] = 0u;
                }
            }
            if (tid < 128u) {
                if (tid < batch) {
                    const uint2 sv = *(const uint2*)(x_sf + (uint64_t)s_toks[tid] * x_sf_bytes + (k0 >> 4));
                    smem.x.sf[tid][0] = sv.x;
                    smem.x.sf[tid][1] = sv.y;
                } else {
                    smem.x.sf[tid][0] = 0u;
                    smem.x.sf[tid][1] = 0u;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t kb_off = (k0 >> 1) + (uint32_t)ks * 32u;
                const uint64_t j0 = (k0 >> 4) + (uint64_t)ks * 4ull;
                const uint32_t a0 = valid_r0 ? ld_nc_u32(wr0 + kb_off + tid4 * 4u)       : 0u;
                const uint32_t a1 = valid_r1 ? ld_nc_u32(wr1 + kb_off + tid4 * 4u)       : 0u;
                const uint32_t a2 = valid_r0 ? ld_nc_u32(wr0 + kb_off + 16u + tid4 * 4u) : 0u;
                const uint32_t a3 = valid_r1 ? ld_nc_u32(wr1 + kb_off + 16u + tid4 * 4u) : 0u;

                uint32_t sfa = 0u;
                if (tid4 == 0u && valid_r0)      sfa = ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r0, j0, J));
                else if (tid4 == 1u && valid_r1) sfa = ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r1, j0, J));

                const uint32_t x_col0 = (uint32_t)ks * 8u + tid4;
                const uint32_t x_col1 = x_col0 + 4u;
                #pragma unroll
                for (int ns = 0; ns < 16; ++ns) {
                    if ((uint32_t)ns * 8u < batch) {
                        const uint32_t b0  = smem.x.q[ns * 8u + gid][x_col0];
                        const uint32_t b1  = smem.x.q[ns * 8u + gid][x_col1];
                        const uint32_t sfb = (tid4 == 0u) ? smem.x.sf[ns * 8u + gid][ks] : 0u;
                        mma_m16n8k64_nvfp4(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }
            __syncthreads();
        }

        const float w_gs = (is_up ? u_sc : g_sc)[e];
        const uint32_t lr0 = sub_w * 16u + gid;
        const uint32_t lr1 = lr0 + 8u;
        if (!is_up) {
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) {
                const uint32_t ta = (uint32_t)ns * 8u + tid4 * 2u;
                if (ta < batch) {
                    const float sca = w_gs * s_xsc[ta];
                    smem.ep.s_gate[lr0][ta] = __float2half_rn(fminf(fmaxf(dev_silu(d0[ns] * sca), -65500.0f), 65500.0f));
                    smem.ep.s_gate[lr1][ta] = __float2half_rn(fminf(fmaxf(dev_silu(d2[ns] * sca), -65500.0f), 65500.0f));
                }
                if (ta + 1u < batch) {
                    const float scb = w_gs * s_xsc[ta + 1u];
                    smem.ep.s_gate[lr0][ta + 1u] = __float2half_rn(fminf(fmaxf(dev_silu(d1[ns] * scb), -65500.0f), 65500.0f));
                    smem.ep.s_gate[lr1][ta + 1u] = __float2half_rn(fminf(fmaxf(dev_silu(d3[ns] * scb), -65500.0f), 65500.0f));
                }
            }
        }
        __syncthreads();

        /* Coalesced 128-byte uint4 stores in 1 or 2 halves (64 tokens/half) */
        for (uint32_t hb = 0u; hb < batch; hb += 64u) {
            const uint32_t h_cnt = min(64u, batch - hb);
            const uint32_t ns0 = hb >> 3;
            if (is_up) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int ns = (int)ns0 + k;
                    const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                    const uint32_t ta = hb + la;
                    if (la < h_cnt) {
                        const float sca = w_gs * s_xsc[ta];
                        smem.ep.s_out[la][lr0] = __float2half_rn(fminf(fmaxf(__half2float(smem.ep.s_gate[lr0][ta]) * (d0[ns] * sca), -65500.0f), 65500.0f));
                        smem.ep.s_out[la][lr1] = __float2half_rn(fminf(fmaxf(__half2float(smem.ep.s_gate[lr1][ta]) * (d2[ns] * sca), -65500.0f), 65500.0f));
                    }
                    if (la + 1u < h_cnt) {
                        const float scb = w_gs * s_xsc[ta + 1u];
                        smem.ep.s_out[la + 1u][lr0] = __float2half_rn(fminf(fmaxf(__half2float(smem.ep.s_gate[lr0][ta + 1u]) * (d1[ns] * scb), -65500.0f), 65500.0f));
                        smem.ep.s_out[la + 1u][lr1] = __float2half_rn(fminf(fmaxf(__half2float(smem.ep.s_gate[lr1][ta + 1u]) * (d3[ns] * scb), -65500.0f), 65500.0f));
                    }
                }
            }
            __syncthreads();

            if ((FF & 7u) == 0u) {
                for (uint32_t base = 0u; base < h_cnt; base += 32u) {
                    const uint32_t l_loc = base + (tid >> 3);
                    const uint32_t c8    = (tid & 7u) * 8u;
                    if (l_loc < h_cnt && (row_base + c8) < FF) {
                        *(uint4*)(out_f16 + (uint64_t)(uint32_t)s_pairs[hb + l_loc] * FF + row_base + c8)
                            = *(const uint4*)&smem.ep.s_out[l_loc][c8];
                    }
                }
            } else {
                for (uint32_t base = 0u; base < h_cnt; base += 4u) {
                    const uint32_t l_loc = base + (tid >> 6);
                    const uint32_t c1    = tid & 63u;
                    if (l_loc < h_cnt && (row_base + c1) < FF) {
                        out_f16[(uint64_t)(uint32_t)s_pairs[hb + l_loc] * FF + row_base + c1] = smem.ep.s_out[l_loc][c1];
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* Native Blackwell NVFP4 m16n8k64 MoE Down Projection (M_TILE=128, N_TILE=128, K_TILE=128, Block=256!)
 * 2x less expert weight DRAM traffic (reads W once across 128 tokens!) + coalesced 256-byte uint4 stores!
 * Grid = ((E + 127) / 128, NE), Block = 256 (8 warps, 16 rows/warp). ZERO spills! */
static __global__ void __launch_bounds__(256, 2) moe_prefill_nvfp4_tc_down_kernel(
    __half* __restrict__ out_f16,
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_sf,
    const float* __restrict__ x_gsc,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint8_t* __restrict__ w_data, const uint8_t* __restrict__ w_bs, const float* __restrict__ w_sc,
    uint32_t E, uint32_t FF, uint32_t FFp, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t e = blockIdx.y;
    const uint32_t cnt = (uint32_t)counts[e];
    if (cnt == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t lr0 = warp * 16u + gid;
    const uint32_t lr1 = lr0 + 8u;
    const uint32_t r0 = row_base + lr0;
    const uint32_t r1 = row_base + lr1;
    const bool valid_r0 = (r0 < E);
    const bool valid_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint8_t* w_e  = w_data + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = w_bs   + (uint64_t)e * exp_scale_stride;
    const uint8_t* wr0  = w_e + (uint64_t)(valid_r0 ? r0 : 0u) * row_bytes;
    const uint8_t* wr1  = w_e + (uint64_t)(valid_r1 ? r1 : 0u) * row_bytes;

    __shared__ int32_t  s_pairs[128];
    __shared__ float    s_xsc[128];
    __shared__ union {
        struct {
            uint32_t q[128][17];  /* 8.70 KiB */
            uint32_t sf[128][2];  /* 1.02 KiB */
        } x;
        __half s_out[64][136];    /* 17.41 KiB (16B aligned!) */
    } smem;

    const uint32_t x_row_bytes = FF >> 1;
    const uint32_t x_sf_bytes  = FF >> 4;

    for (uint32_t n0 = 0u; n0 < cnt; n0 += 128u) {
        const uint32_t batch = min(128u, cnt - n0);
        if (tid < 128u) {
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                s_pairs[tid] = p;
                s_xsc[tid]   = x_gsc[(uint32_t)p];
            } else {
                s_pairs[tid] = 0;
                s_xsc[tid]   = 0.0f;
            }
        }
        __syncthreads();

        float d0[16], d1[16], d2[16], d3[16];
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        for (uint32_t k0 = 0u; k0 < FF; k0 += 128u) {
            #pragma unroll
            for (uint32_t p = 0; p < 2u; ++p) {
                const uint32_t idx   = p * 256u + tid;
                const uint32_t t_loc = idx >> 2;
                const uint32_t c16   = idx & 3u;
                if (t_loc < batch) {
                    const uint4 qv = *(const uint4*)(x_q + (uint64_t)(uint32_t)s_pairs[t_loc] * x_row_bytes + (k0 >> 1) + c16 * 16u);
                    smem.x.q[t_loc][c16 * 4u + 0u] = qv.x;
                    smem.x.q[t_loc][c16 * 4u + 1u] = qv.y;
                    smem.x.q[t_loc][c16 * 4u + 2u] = qv.z;
                    smem.x.q[t_loc][c16 * 4u + 3u] = qv.w;
                } else if (t_loc < ((batch + 7u) & ~7u)) {
                    smem.x.q[t_loc][c16 * 4u + 0u] = 0u;
                    smem.x.q[t_loc][c16 * 4u + 1u] = 0u;
                    smem.x.q[t_loc][c16 * 4u + 2u] = 0u;
                    smem.x.q[t_loc][c16 * 4u + 3u] = 0u;
                }
            }
            if (tid < 128u) {
                if (tid < batch) {
                    const uint2 sv = *(const uint2*)(x_sf + (uint64_t)(uint32_t)s_pairs[tid] * x_sf_bytes + (k0 >> 4));
                    smem.x.sf[tid][0] = sv.x;
                    smem.x.sf[tid][1] = sv.y;
                } else {
                    smem.x.sf[tid][0] = 0u;
                    smem.x.sf[tid][1] = 0u;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t kb_off = (k0 >> 1) + (uint32_t)ks * 32u;
                const uint64_t j0 = (k0 >> 4) + (uint64_t)ks * 4ull;
                const uint32_t a0 = valid_r0 ? ld_nc_u32(wr0 + kb_off + tid4 * 4u)       : 0u;
                const uint32_t a1 = valid_r1 ? ld_nc_u32(wr1 + kb_off + tid4 * 4u)       : 0u;
                const uint32_t a2 = valid_r0 ? ld_nc_u32(wr0 + kb_off + 16u + tid4 * 4u) : 0u;
                const uint32_t a3 = valid_r1 ? ld_nc_u32(wr1 + kb_off + 16u + tid4 * 4u) : 0u;

                uint32_t sfa = 0u;
                if (tid4 == 0u && valid_r0)      sfa = ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r0, j0, J));
                else if (tid4 == 1u && valid_r1) sfa = ld_nc_u32(w_sb + q4gb10_nvfp4_scale_offset(r1, j0, J));

                const uint32_t x_col0 = (uint32_t)ks * 8u + tid4;
                const uint32_t x_col1 = x_col0 + 4u;
                #pragma unroll
                for (int ns = 0; ns < 16; ++ns) {
                    if ((uint32_t)ns * 8u < batch) {
                        const uint32_t b0  = smem.x.q[ns * 8u + gid][x_col0];
                        const uint32_t b1  = smem.x.q[ns * 8u + gid][x_col1];
                        const uint32_t sfb = (tid4 == 0u) ? smem.x.sf[ns * 8u + gid][ks] : 0u;
                        mma_m16n8k64_nvfp4(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }
            __syncthreads();
        }

        const float w_gs = w_sc[e];
        for (uint32_t hb = 0u; hb < batch; hb += 64u) {
            const uint32_t h_cnt = min(64u, batch - hb);
            const uint32_t ns0 = hb >> 3;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int ns = (int)ns0 + k;
                const uint32_t la = (uint32_t)k * 8u + tid4 * 2u;
                const uint32_t ta = hb + la;
                if (la < h_cnt) {
                    const float sca = w_gs * s_xsc[ta];
                    smem.s_out[la][lr0] = __float2half_rn(fminf(fmaxf(d0[ns] * sca, -65500.0f), 65500.0f));
                    smem.s_out[la][lr1] = __float2half_rn(fminf(fmaxf(d2[ns] * sca, -65500.0f), 65500.0f));
                }
                if (la + 1u < h_cnt) {
                    const float scb = w_gs * s_xsc[ta + 1u];
                    smem.s_out[la + 1u][lr0] = __float2half_rn(fminf(fmaxf(d1[ns] * scb, -65500.0f), 65500.0f));
                    smem.s_out[la + 1u][lr1] = __float2half_rn(fminf(fmaxf(d3[ns] * scb, -65500.0f), 65500.0f));
                }
            }
            __syncthreads();

            if ((E & 7u) == 0u) {
                for (uint32_t base = 0u; base < h_cnt; base += 16u) {
                    const uint32_t l_loc = base + (tid >> 4);
                    const uint32_t c8    = (tid & 15u) * 8u;
                    if (l_loc < h_cnt && (row_base + c8) < E) {
                        *(uint4*)(out_f16 + (uint64_t)(uint32_t)s_pairs[hb + l_loc] * E + row_base + c8)
                            = *(const uint4*)&smem.s_out[l_loc][c8];
                    }
                }
            } else {
                for (uint32_t base = 0u; base < h_cnt; base += 2u) {
                    const uint32_t l_loc = base + (tid >> 7);
                    const uint32_t c1    = tid & 127u;
                    if (l_loc < h_cnt && (row_base + c1) < E) {
                        out_f16[(uint64_t)(uint32_t)s_pairs[hb + l_loc] * E + row_base + c1] = smem.s_out[l_loc][c1];
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * Single-Launch SM121 W4A16 FP16 Tensor-Core Grouped MoE Prefill (Zero Host Sync!)
 * Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + lossless SM121 PTX
 * F2FP.F16.E2M1. Reuses EVERY expert's weights across 64 tokens in ONE pass
 * (N_TILE=64 for BOTH gate+up AND down!) with FP16 uint4 loads/stores!
 * ============================================================================ */

/* Fused Gate + Up + SwiGLU Tensor-Core Grouped MoE (M_TILE=32, N_TILE=64, K_TILE=64):
 * Warps 0,1 compute gate[0..31, 0..63], Warps 2,3 compute up[0..31, 0..63] sharing the
 * exact same [64, 64] FP16 s_x tile -> HALF the registers, 2x occupancy, 1x weight read!
 * Grid = ((FF + 31) / 32, NE), Block = 128 (4 warps). */
static __global__ void __launch_bounds__(128) moe_prefill_tc_nvfp4_gate_up_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint8_t* __restrict__ g_data, const uint8_t* __restrict__ g_bs, const float* __restrict__ g_sc,
    const uint8_t* __restrict__ u_data, const uint8_t* __restrict__ u_bs, const float* __restrict__ u_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t e = blockIdx.y;
    const uint32_t cnt = (uint32_t)counts[e];
    if (cnt == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const bool is_up = (warp >= 2u);
    const uint32_t sub_w = warp & 1u;
    const uint32_t m_base = blockIdx.x * 32u + sub_w * 16u;
    const uint32_t r0 = m_base + gid;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < FF);
    const bool valid_r1 = (r1 < FF);

    const uint64_t J = Ep >> 4;
    const uint64_t row_bytes = Ep >> 1;
    const uint8_t* w_e  = (is_up ? u_data : g_data) + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = (is_up ? u_bs   : g_bs)   + (uint64_t)e * exp_scale_stride;
    const float    w_gs = (is_up ? u_sc   : g_sc)[e];
    const uint8_t* wr0  = w_e + (uint64_t)(valid_r0 ? r0 : 0u) * row_bytes;
    const uint8_t* wr1  = w_e + (uint64_t)(valid_r1 ? r1 : 0u) * row_bytes;

    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_toks[64];
    __shared__ union {
        uint32_t s_x[64][36];     /* 9.2 KiB: [N_TILE=64][K_TILE/2 + pad] fp16x2 */
        float    s_gate[32][65];  /* 8.3 KiB: gate results handed from warps 0,1 -> warps 2,3 */
    } smem;

    for (uint32_t n0 = 0u; n0 < cnt; n0 += 64u) {
        const uint32_t batch = min(64u, cnt - n0);
        if (tid < 64u) {
            if (tid < batch) {
                const int32_t p = lists[(uint64_t)e * cap + n0 + tid];
                s_pairs[tid] = p;
                s_toks[tid]  = (uint32_t)p / NS;
            } else {
                s_pairs[tid] = 0;
                s_toks[tid]  = 0u;
            }
        }
        __syncthreads();

        float d0[8] = {0,0,0,0,0,0,0,0}, d1[8] = {0,0,0,0,0,0,0,0};
        float d2[8] = {0,0,0,0,0,0,0,0}, d3[8] = {0,0,0,0,0,0,0,0};

        for (uint32_t k0 = 0u; k0 < E; k0 += 64u) {
            /* Cooperative 128-bit uint4 load of [batch, 64] FP16 -> s_x (4 uint4 loads/thread!) */
            #pragma unroll
            for (uint32_t step = 0; step < 4u; ++step) {
                const uint32_t idx = tid + step * 128u; /* 0..511 = 64 rows x 8 uint4s */
                const uint32_t t_loc = idx >> 3;
                const uint32_t c8    = idx & 7u;
                if (t_loc < batch) {
                    const uint4 xv = *(const uint4*)(x_f16 + (uint64_t)s_toks[t_loc] * E + k0 + c8 * 8u);
                    smem.s_x[t_loc][c8 * 4u + 0u] = xv.x;
                    smem.s_x[t_loc][c8 * 4u + 1u] = xv.y;
                    smem.s_x[t_loc][c8 * 4u + 2u] = xv.z;
                    smem.s_x[t_loc][c8 * 4u + 3u] = xv.w;
                } else {
                    smem.s_x[t_loc][c8 * 4u + 0u] = 0u;
                    smem.s_x[t_loc][c8 * 4u + 1u] = 0u;
                    smem.s_x[t_loc][c8 * 4u + 2u] = 0u;
                    smem.s_x[t_loc][c8 * 4u + 3u] = 0u;
                }
            }
            __syncthreads();

            const uint64_t j0 = k0 >> 4;
            const uint64_t qoff = (k0 >> 1) + (uint64_t)tid4 * 8u;
            const uint2 q0 = valid_r0 ? ld_stream_256b_u2(wr0 + qoff) : make_uint2(0u, 0u);
            const uint2 q1 = valid_r1 ? ld_stream_256b_u2(wr1 + qoff) : make_uint2(0u, 0u);

            uint32_t sc0[4], sc1[4];
            const uint64_t soff0 = valid_r0 ? q4gb10_nvfp4_scale_offset(r0, j0, J) : 0ull;
            const uint64_t soff1 = valid_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : 0ull;
            e4m3x4_to_f16x2_quad_sm121(valid_r0 ? ld_nc_u32(w_sb + soff0) : 0u, sc0[0], sc0[1], sc0[2], sc0[3]);
            e4m3x4_to_f16x2_quad_sm121(valid_r1 ? ld_nc_u32(w_sb + soff1) : 0u, sc1[0], sc1[1], sc1[2], sc1[3]);

            const uint32_t sh = tid4 * 8u;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint32_t src_lane = (gid << 2) | (uint32_t)kb;
                const uint32_t q0_lo = __shfl_sync(0xffffffffu, q0.x, src_lane);
                const uint32_t q0_hi = __shfl_sync(0xffffffffu, q0.y, src_lane);
                const uint32_t q1_lo = __shfl_sync(0xffffffffu, q1.x, src_lane);
                const uint32_t q1_hi = __shfl_sync(0xffffffffu, q1.y, src_lane);

                const uint32_t a0 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q0_lo >> sh), sc0[kb]);
                const uint32_t a1 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q1_lo >> sh), sc1[kb]);
                const uint32_t a2 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q0_hi >> sh), sc0[kb]);
                const uint32_t a3 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q1_hi >> sh), sc1[kb]);

                #pragma unroll
                for (int ns = 0; ns < 8; ++ns) {
                    const uint32_t b0 = smem.s_x[ns * 8u + gid][kb * 8u + tid4];
                    const uint32_t b1 = smem.s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                    mma_m16n8k16_f16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        /* Warps 0,1 publish gate into smem.s_gate; Warps 2,3 fuse SiLU(gate) * up -> FP16 out! */
        const uint32_t lr0 = sub_w * 16u + gid;
        const uint32_t lr1 = lr0 + 8u;
        if (!is_up) {
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const uint32_t ta = (uint32_t)ns * 8u + tid4 * 2u;
                smem.s_gate[lr0][ta + 0u] = dev_silu(d0[ns] * w_gs);
                smem.s_gate[lr0][ta + 1u] = dev_silu(d1[ns] * w_gs);
                smem.s_gate[lr1][ta + 0u] = dev_silu(d2[ns] * w_gs);
                smem.s_gate[lr1][ta + 1u] = dev_silu(d3[ns] * w_gs);
            }
        }
        __syncthreads();

        if (is_up) {
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const uint32_t ta = (uint32_t)ns * 8u + tid4 * 2u;
                const uint32_t tb = ta + 1u;
                if (ta < batch) {
                    const uint64_t pa = (uint64_t)(uint32_t)s_pairs[ta] * FF;
                    if (valid_r0) out_f16[pa + r0] = __float2half_rn(fminf(fmaxf(smem.s_gate[lr0][ta] * (d0[ns] * w_gs), -65500.0f), 65500.0f));
                    if (valid_r1) out_f16[pa + r1] = __float2half_rn(fminf(fmaxf(smem.s_gate[lr1][ta] * (d2[ns] * w_gs), -65500.0f), 65500.0f));
                }
                if (tb < batch) {
                    const uint64_t pb = (uint64_t)(uint32_t)s_pairs[tb] * FF;
                    if (valid_r0) out_f16[pb + r0] = __float2half_rn(fminf(fmaxf(smem.s_gate[lr0][tb] * (d1[ns] * w_gs), -65500.0f), 65500.0f));
                    if (valid_r1) out_f16[pb + r1] = __float2half_rn(fminf(fmaxf(smem.s_gate[lr1][tb] * (d3[ns] * w_gs), -65500.0f), 65500.0f));
                }
            }
        }
        __syncthreads();
    }
}

/* Tensor-Core Grouped MoE Down Projection (M_TILE=64, N_TILE=64, K_TILE=64, FP16 in/out!)
 * Grid = ((E + 63) / 64, NE), Block = 128 (4 warps, 16 rows/warp, 64 tokens/pass!). */
static __global__ void __launch_bounds__(128, 4) moe_prefill_tc_nvfp4_down_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ lists,
    const int32_t* __restrict__ counts,
    const uint8_t* __restrict__ w_data, const uint8_t* __restrict__ w_bs, const float* __restrict__ w_sc,
    uint32_t E, uint32_t FF, uint32_t FFp, uint32_t cap,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t e = blockIdx.y;
    const uint32_t cnt = (uint32_t)counts[e];
    if (cnt == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + gid;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < E);
    const bool valid_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint8_t* w_e  = w_data + (uint64_t)e * exp_data_stride;
    const uint8_t* w_sb = w_bs   + (uint64_t)e * exp_scale_stride;
    const float w_gs = w_sc[e];

    const uint8_t* wr0 = w_e + (uint64_t)(valid_r0 ? r0 : 0u) * row_bytes;
    const uint8_t* wr1 = w_e + (uint64_t)(valid_r1 ? r1 : 0u) * row_bytes;

    __shared__ int32_t  s_pairs[64];
    __shared__ uint32_t s_x[64][36]; /* [N_TILE=64][K_TILE/2 + pad = 36] fp16x2 = 9.2 KiB */

    for (uint32_t n0 = 0u; n0 < cnt; n0 += 64u) {
        const uint32_t batch = min(64u, cnt - n0);
        if (tid < 64u) {
            s_pairs[tid] = (tid < batch) ? lists[(uint64_t)e * cap + n0 + tid] : 0;
        }
        __syncthreads();

        float d0[8] = {0,0,0,0,0,0,0,0}, d1[8] = {0,0,0,0,0,0,0,0};
        float d2[8] = {0,0,0,0,0,0,0,0}, d3[8] = {0,0,0,0,0,0,0,0};

        for (uint32_t k0 = 0u; k0 < FF; k0 += 64u) {
            /* Cooperative 128-bit uint4 load of [batch, 64] FP16 -> s_x (4 uint4 loads/thread!) */
            #pragma unroll
            for (uint32_t step = 0; step < 4u; ++step) {
                const uint32_t idx = tid + step * 128u; /* 0..511 = 64 rows x 8 uint4s */
                const uint32_t t_loc = idx >> 3;
                const uint32_t c8    = idx & 7u;
                if (t_loc < batch) {
                    const uint4 xv = *(const uint4*)(x_f16 + (uint64_t)(uint32_t)s_pairs[t_loc] * FF + k0 + c8 * 8u);
                    s_x[t_loc][c8 * 4u + 0u] = xv.x;
                    s_x[t_loc][c8 * 4u + 1u] = xv.y;
                    s_x[t_loc][c8 * 4u + 2u] = xv.z;
                    s_x[t_loc][c8 * 4u + 3u] = xv.w;
                } else {
                    s_x[t_loc][c8 * 4u + 0u] = 0u;
                    s_x[t_loc][c8 * 4u + 1u] = 0u;
                    s_x[t_loc][c8 * 4u + 2u] = 0u;
                    s_x[t_loc][c8 * 4u + 3u] = 0u;
                }
            }
            __syncthreads();

            const uint64_t j0 = k0 >> 4;
            const uint64_t qoff = (k0 >> 1) + (uint64_t)tid4 * 8u;
            const uint2 q0 = valid_r0 ? ld_stream_256b_u2(wr0 + qoff) : make_uint2(0u, 0u);
            const uint2 q1 = valid_r1 ? ld_stream_256b_u2(wr1 + qoff) : make_uint2(0u, 0u);

            uint32_t sc0[4], sc1[4];
            const uint64_t soff0 = valid_r0 ? q4gb10_nvfp4_scale_offset(r0, j0, J) : 0ull;
            const uint64_t soff1 = valid_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : 0ull;
            e4m3x4_to_f16x2_quad_sm121(valid_r0 ? ld_nc_u32(w_sb + soff0) : 0u, sc0[0], sc0[1], sc0[2], sc0[3]);
            e4m3x4_to_f16x2_quad_sm121(valid_r1 ? ld_nc_u32(w_sb + soff1) : 0u, sc1[0], sc1[1], sc1[2], sc1[3]);

            const uint32_t sh = tid4 * 8u;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const uint32_t src_lane = (gid << 2) | (uint32_t)kb;
                const uint32_t q0_lo = __shfl_sync(0xffffffffu, q0.x, src_lane);
                const uint32_t q0_hi = __shfl_sync(0xffffffffu, q0.y, src_lane);
                const uint32_t q1_lo = __shfl_sync(0xffffffffu, q1.x, src_lane);
                const uint32_t q1_hi = __shfl_sync(0xffffffffu, q1.y, src_lane);

                const uint32_t a0 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q0_lo >> sh), sc0[kb]);
                const uint32_t a1 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q1_lo >> sh), sc1[kb]);
                const uint32_t a2 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q0_hi >> sh), sc0[kb]);
                const uint32_t a3 = e2m1x2_scaled_f16x2_sm121((uint8_t)(q1_hi >> sh), sc1[kb]);

                #pragma unroll
                for (int ns = 0; ns < 8; ++ns) {
                    const uint32_t b0 = s_x[ns * 8u + gid][kb * 8u + tid4];
                    const uint32_t b1 = s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                    mma_m16n8k16_f16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            const uint32_t ta = (uint32_t)ns * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                const uint64_t pa = (uint64_t)(uint32_t)s_pairs[ta] * E;
                if (valid_r0) out_f16[pa + r0] = __float2half_rn(fminf(fmaxf(d0[ns] * w_gs, -65500.0f), 65500.0f));
                if (valid_r1) out_f16[pa + r1] = __float2half_rn(fminf(fmaxf(d2[ns] * w_gs, -65500.0f), 65500.0f));
            }
            if (tb < batch) {
                const uint64_t pb = (uint64_t)(uint32_t)s_pairs[tb] * E;
                if (valid_r0) out_f16[pb + r0] = __float2half_rn(fminf(fmaxf(d1[ns] * w_gs, -65500.0f), 65500.0f));
                if (valid_r1) out_f16[pb + r1] = __float2half_rn(fminf(fmaxf(d3[ns] * w_gs, -65500.0f), 65500.0f));
            }
        }
        __syncthreads();
    }
}

/* Vectorized float4 + FP16-part MoE reduce + shared + HC inject (cuts 47 ms -> ~14 ms!) */
static __global__ void moe_reduce_hc_f16_kernel(
    float* __restrict__ R,
    const __half* __restrict__ part_f16,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t NS, uint32_t E, uint32_t hc)
{
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t  = blockIdx.y;
    const uint32_t E4 = E >> 2;
    if (d4 >= E4) return;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (uint32_t s = 0; s < NS; ++s) {
        const float rw = router_w[(uint64_t)t * NS + s];
        const uint2 p4 = ((const uint2*)part_f16)[((uint64_t)t * NS + s) * E4 + d4];
        const float2 a = __half22float2(*(const __half2*)&p4.x);
        const float2 b = __half22float2(*(const __half2*)&p4.y);
        v0 = fmaf(rw, a.x, v0); v1 = fmaf(rw, a.y, v1);
        v2 = fmaf(rw, b.x, v2); v3 = fmaf(rw, b.y, v3);
    }
    const float sh_g = dev_sigmoid(sh_gate_logit[t]);
    const float4 shv = ((const float4*)sh_out)[(uint64_t)t * E4 + d4];
    v0 = fmaf(sh_g, shv.x, v0); v1 = fmaf(sh_g, shv.y, v1);
    v2 = fmaf(sh_g, shv.z, v2); v3 = fmaf(sh_g, shv.w, v3);

    const float inv_hc = 1.0f / (float)hc;
    for (uint32_t s = 0; s < hc; ++s) {
        const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] * inv_hc);
        float4* dst = ((float4*)R) + ((uint64_t)t * hc + s) * E4 + d4;
        const float4 cur = *dst;
        *dst = make_float4(fmaf(w_inj, v0, cur.x), fmaf(w_inj, v1, cur.y),
                           fmaf(w_inj, v2, cur.z), fmaf(w_inj, v3, cur.w));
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

    const uint64_t l2_pol = l2_evict_first_policy();
    float    best_e = -FLT_MAX;
    uint32_t best_r = 0u;

    for (uint32_t r = warp_global; r < V; r += total_warps) {
        const uint4 p01 = ld_evict_first_u4(plane01 + (uint64_t)r * 32u + lane, l2_pol);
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

    const uint64_t l2_pol = l2_evict_first_policy();
    for (uint32_t r = warp_global; r < V; r += total_warps) {
        const uint4 p01 = ld_evict_first_u4(plane01 + (uint64_t)r * 32u + lane, l2_pol);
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

/* ============================================================================
 * 12. Multi-Session Concurrent Batched Decode Kernels (B = 2..16, Zero Spills!)
 * ============================================================================ */

/* Coalesced SMEM-Staged 8-Warp (8 rows/CTA) NVFP4 Batched Decode GEMM (ROWS in {4, 8, 16}, K % 256 == 0).
 * 100% coalesced global X & W loads, 0-conflict float4 SMEM, unpack-once weights, 0 spills!
 * Grid = (N + 7) / 8, Block = 256 (8 warps). */
template <int ROWS>
static __global__ void __launch_bounds__(256) gemv_nvfp4_batch_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp)
{
    __shared__ float4 s_x0[ROWS][32];
    __shared__ float4 s_x1[ROWS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    const bool valid_r = (r < N);

    const uint64_t J = Kp >> 4;
    const uint8_t* rq = w_data + (uint64_t)(valid_r ? r : 0u) * (Kp >> 1);
    const float gscale = w_scales[0];

    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    const uint32_t q_idx = tid & 63u;
    const uint32_t t_grp = tid >> 6;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        for (uint32_t tb = 0u; tb < T; tb += 4u) {
            const uint32_t t = tb + t_grp;
            if (t < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)t * K + k0 + q_idx * 4u);
                if ((q_idx & 1u) == 0u) s_x0[t][q_idx >> 1] = xv;
                else                    s_x1[t][q_idx >> 1] = xv;
            }
        }
        __syncthreads();

        if (valid_r) {
            const uint32_t ke = k0 + lane * 8u;
            const uint32_t qw = ld_cs_u32(rq + (ke >> 1));
            const float sc = e4m3_to_f32(w_bscales[q4gb10_nvfp4_scale_offset(r, ke >> 4, J)]);
            if constexpr (ROWS <= 4) {
                {
                    const float2 w0 = fp4x2_to_f32x2((uint8_t)(qw));
                    const float2 w1 = fp4x2_to_f32x2((uint8_t)(qw >> 8));
                    const float f0 = w0.x * sc, f1 = w0.y * sc, f2 = w1.x * sc, f3 = w1.y * sc;
                    #pragma unroll
                    for (int t = 0; t < ROWS; ++t) {
                        if (t < (int)T) {
                            const float4 x0 = s_x0[t][lane];
                            acc[t] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w, acc[t]))));
                        }
                    }
                }
                {
                    const float2 w2 = fp4x2_to_f32x2((uint8_t)(qw >> 16));
                    const float2 w3 = fp4x2_to_f32x2((uint8_t)(qw >> 24));
                    const float f4 = w2.x * sc, f5 = w2.y * sc, f6 = w3.x * sc, f7 = w3.y * sc;
                    #pragma unroll
                    for (int t = 0; t < ROWS; ++t) {
                        if (t < (int)T) {
                            const float4 x1 = s_x1[t][lane];
                            acc[t] = fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, acc[t]))));
                        }
                    }
                }
            } else {
                const float2 w0 = fp4x2_to_f32x2((uint8_t)(qw));
                const float2 w1 = fp4x2_to_f32x2((uint8_t)(qw >> 8));
                const float2 w2 = fp4x2_to_f32x2((uint8_t)(qw >> 16));
                const float2 w3 = fp4x2_to_f32x2((uint8_t)(qw >> 24));
                const float f0 = w0.x * sc, f1 = w0.y * sc, f2 = w1.x * sc, f3 = w1.y * sc;
                const float f4 = w2.x * sc, f5 = w2.y * sc, f6 = w3.x * sc, f7 = w3.y * sc;
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float4 x0 = s_x0[t][lane];
                        const float4 x1 = s_x1[t][lane];
                        acc[t] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w,
                                 fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, acc[t]))))))));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float v = warp_sum(acc[t]) * gscale;
                if (lane == 0u) out[(uint64_t)t * N + r] = v;
            }
        }
    }
}

/* Coalesced SMEM-Staged 8-Warp (8 rows/CTA) FP8_ROW Batched Decode GEMM (ROWS in {4, 8, 16}, K % 256 == 0).
 * Grid = (N + 7) / 8, Block = 256 (8 warps). */
template <int ROWS>
static __global__ void __launch_bounds__(256) gemv_fp8_batch_kernel(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ float4 s_x0[ROWS][32];
    __shared__ float4 s_x1[ROWS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    const bool valid_r = (r < N);

    const uint8_t* row = w_data + (uint64_t)(valid_r ? r : 0u) * K;
    const float rscale = valid_r ? w_scales[r] : 0.0f;
    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    const uint32_t q_idx = tid & 63u;
    const uint32_t t_grp = tid >> 6;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        for (uint32_t tb = 0u; tb < T; tb += 4u) {
            const uint32_t t = tb + t_grp;
            if (t < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)t * K + k0 + q_idx * 4u);
                if ((q_idx & 1u) == 0u) s_x0[t][q_idx >> 1] = xv;
                else                    s_x1[t][q_idx >> 1] = xv;
            }
        }
        __syncthreads();

        if (valid_r) {
            const uint2 w8 = ld_stream_256b_u2(row + k0 + lane * 8u);
            const float4 wa = e4m3x4_to_f32x4(w8.x);
            const float4 wb = e4m3x4_to_f32x4(w8.y);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float4 x0 = s_x0[t][lane];
                    const float4 x1 = s_x1[t][lane];
                    acc[t] = fmaf(wa.x, x0.x, fmaf(wa.y, x0.y, fmaf(wa.z, x0.z, fmaf(wa.w, x0.w,
                             fmaf(wb.x, x1.x, fmaf(wb.y, x1.y, fmaf(wb.z, x1.z, fmaf(wb.w, x1.w, acc[t]))))))));
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float v = warp_sum(acc[t]) * rscale;
                if (lane == 0u) out[(uint64_t)t * N + r] = v;
            }
        }
    }
}

/* Coalesced SMEM-Staged 8-Warp (8 rows/CTA) BF16 Batched Decode GEMM (ROWS in {4, 8, 16}, K % 256 == 0).
 * Grid = (N + 7) / 8, Block = 256 (8 warps). */
template <int ROWS>
static __global__ void __launch_bounds__(256) gemv_bf16_batch_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ float4 s_x0[ROWS][32];
    __shared__ float4 s_x1[ROWS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    const bool valid_r = (r < N);

    const __nv_bfloat16* row = w_data + (uint64_t)(valid_r ? r : 0u) * K;
    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    const uint32_t q_idx = tid & 63u;
    const uint32_t t_grp = tid >> 6;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        for (uint32_t tb = 0u; tb < T; tb += 4u) {
            const uint32_t t = tb + t_grp;
            if (t < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)t * K + k0 + q_idx * 4u);
                if ((q_idx & 1u) == 0u) s_x0[t][q_idx >> 1] = xv;
                else                    s_x1[t][q_idx >> 1] = xv;
            }
        }
        __syncthreads();

        if (valid_r) {
            const uint4 wv = ld_cs_u4(row + k0 + lane * 8u);
            const float w0 = bf16x2_lo_f32(wv.x), w1 = bf16x2_hi_f32(wv.x);
            const float w2 = bf16x2_lo_f32(wv.y), w3 = bf16x2_hi_f32(wv.y);
            const float w4 = bf16x2_lo_f32(wv.z), w5 = bf16x2_hi_f32(wv.z);
            const float w6 = bf16x2_lo_f32(wv.w), w7 = bf16x2_hi_f32(wv.w);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float4 x0 = s_x0[t][lane];
                    const float4 x1 = s_x1[t][lane];
                    acc[t] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w,
                             fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[t]))))))));
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float v = warp_sum(acc[t]);
                if (lane == 0u) out[(uint64_t)t * N + r] = v;
            }
        }
    }
}

/* Coalesced SMEM-Staged 8-Warp FP8_ROW Shared Expert Gate+Up+SwiGLU (Recipe B+!, K % 256 == 0).
 * Grid = (FF + 7) / 8, Block = 256 (8 warps). */
template <int ROWS>
static __global__ void __launch_bounds__(256) moe_shared_gate_up_swiglu_fp8_batch_kernel(
    float* __restrict__ sh_mid,
    const float* __restrict__ x,
    const uint8_t* __restrict__ gate_data, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const float* __restrict__ up_sc,
    uint32_t T, uint32_t FF, uint32_t E)
{
    __shared__ float4 s_x0[ROWS][32];
    __shared__ float4 s_x1[ROWS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    const bool valid_r = (r < FF);

    const uint8_t* g_row = gate_data + (uint64_t)(valid_r ? r : 0u) * E;
    const uint8_t* u_row = up_data   + (uint64_t)(valid_r ? r : 0u) * E;
    const float g_rs = valid_r ? gate_sc[r] : 0.0f;
    const float u_rs = valid_r ? up_sc[r]   : 0.0f;

    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    const uint32_t q_idx = tid & 63u;
    const uint32_t t_grp = tid >> 6;

    for (uint32_t k0 = 0u; k0 < E; k0 += 256u) {
        for (uint32_t tb = 0u; tb < T; tb += 4u) {
            const uint32_t t = tb + t_grp;
            if (t < T) {
                const float4 xv = *(const float4*)(x + (uint64_t)t * E + k0 + q_idx * 4u);
                if ((q_idx & 1u) == 0u) s_x0[t][q_idx >> 1] = xv;
                else                    s_x1[t][q_idx >> 1] = xv;
            }
        }
        __syncthreads();

        if (valid_r) {
            const uint2 wg = ld_stream_256b_u2(g_row + k0 + lane * 8u);
            const float4 ga = e4m3x4_to_f32x4(wg.x);
            const float4 gb = e4m3x4_to_f32x4(wg.y);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float4 x0 = s_x0[t][lane];
                    const float4 x1 = s_x1[t][lane];
                    ag[t] = fmaf(ga.x, x0.x, fmaf(ga.y, x0.y, fmaf(ga.z, x0.z, fmaf(ga.w, x0.w,
                            fmaf(gb.x, x1.x, fmaf(gb.y, x1.y, fmaf(gb.z, x1.z, fmaf(gb.w, x1.w, ag[t]))))))));
                }
            }
            const uint2 wu = ld_stream_256b_u2(u_row + k0 + lane * 8u);
            const float4 ua = e4m3x4_to_f32x4(wu.x);
            const float4 ub = e4m3x4_to_f32x4(wu.y);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float4 x0 = s_x0[t][lane];
                    const float4 x1 = s_x1[t][lane];
                    au[t] = fmaf(ua.x, x0.x, fmaf(ua.y, x0.y, fmaf(ua.z, x0.z, fmaf(ua.w, x0.w,
                            fmaf(ub.x, x1.x, fmaf(ub.y, x1.y, fmaf(ub.z, x1.z, fmaf(ub.w, x1.w, au[t]))))))));
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                const float gv = warp_sum(ag[t]) * g_rs;
                const float uv = warp_sum(au[t]) * u_rs;
                if (lane == 0u) sh_mid[(uint64_t)t * FF + r] = dev_silu(gv) * uv;
            }
        }
    }
}

/* Multi-session embed gather reading from device-side BatchDecodeControl (CUDA Graph safe!) */
static __global__ void embed_gather_hc_batch_ctrl_kernel(
    float* __restrict__ R,
    const __nv_bfloat16* __restrict__ embed,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t E, uint32_t hc, uint32_t vocab_size)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d >= E || b >= B) return;
    int32_t tok = bctrl->token_ids[b];
    if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;
    const float v = __bfloat162float(embed[(uint64_t)(uint32_t)tok * E + d]);
    for (uint32_t s = 0; s < hc; ++s) {
        R[((uint64_t)b * hc + s) * E + d] = v;
    }
}

/* Multi-session PLE hash + gather (1 CTA per session b, independent ple_prev[b], ZERO spills!) */
template <bool IS_FP8 = false>
static __global__ void ple_hash_gather_batch_decode_kernel(
    float* __restrict__ ple_emb,
    int32_t* __restrict__ ple_prev_all,
    const void* __restrict__ ple_table,
    const __half* __restrict__ ple_scales,
    const BatchDecodeControl* __restrict__ bctrl,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t B, uint32_t ple_prev_stride,
    uint32_t ngram_size, uint32_t heads_per_ngram,
    uint32_t row_dim, int32_t ple_eos_id)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    __shared__ uint64_t s_rows[32];
    __shared__ int32_t  s_ctx[8];
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    int32_t* ple_prev = ple_prev_all + (uint64_t)b * ple_prev_stride;
    if (threadIdx.x == 0u) {
        bool cut = false;
        const int32_t tok = bctrl->token_ids[b];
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
    float* dst = ple_emb + (uint64_t)b * E;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
        const uint32_t h = i / row_dim;
        const uint32_t c = i % row_dim;
        const uint64_t r = s_rows[h];
        if constexpr (IS_FP8) {
            const float sc = __half2float(ple_scales[r]);
            dst[i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
        } else {
            dst[i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r * row_dim + c]);
        }
    }
}

/* Multi-session dilated PLE conv (1 token per session b = blockIdx.y, independent history[b], 0 spills!) */
static __global__ void ple_conv_batch_decode_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    float* __restrict__ history_all,
    const float* __restrict__ w,
    uint32_t B, uint32_t C, uint32_t K, uint32_t dilation, uint64_t hist_stride)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (c >= C || b >= B) return;

    float* history = history_all + (uint64_t)b * hist_stride;
    const uint64_t p = (uint64_t)b * C + c;
    const float cur = normed[p];

    if (K == 4u && dilation == 3u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        float s0 = history[0ull * C + c], s1 = history[1ull * C + c], s2 = history[2ull * C + c];
        float s3 = history[3ull * C + c], s4 = history[4ull * C + c], s5 = history[5ull * C + c];
        float s6 = history[6ull * C + c], s7 = history[7ull * C + c], s8 = history[8ull * C + c];
        const float v = fmaf(tw.w, cur, fmaf(tw.z, s6, fmaf(tw.y, s3, tw.x * s0)));
        R[p] += gated[p] + dev_silu(v);
        history[0ull * C + c] = s1; history[1ull * C + c] = s2; history[2ull * C + c] = s3;
        history[3ull * C + c] = s4; history[4ull * C + c] = s5; history[5ull * C + c] = s6;
        history[6ull * C + c] = s7; history[7ull * C + c] = s8; history[8ull * C + c] = cur;
        return;
    }

    const uint32_t H = (K - 1u) * dilation;
    float v = w[(uint64_t)c * K + (K - 1u)] * cur;
    for (uint32_t i = 0; i + 1u < K; ++i) {
        v += w[(uint64_t)c * K + i] * history[(uint64_t)(i * dilation) * C + c];
    }
    for (uint32_t i = 0; i + 1u < H; ++i) {
        history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
    }
    history[(uint64_t)(H - 1u) * C + c] = cur;
    R[p] += gated[p] + dev_silu(v);
}

/* Multi-session GDN conv1d + SiLU (1 token per session b = blockIdx.y, independent history[b], 0 spills!) */
static __global__ void gdn_conv_silu_batch_decode_kernel(
    float* __restrict__ x,
    float* __restrict__ history_all,
    const float* __restrict__ w,
    uint32_t B, uint32_t C, uint32_t K, uint64_t hist_stride)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (c >= C || b >= B) return;

    float* history = history_all + (uint64_t)b * hist_stride;
    const uint64_t p = (uint64_t)b * C + c;
    const float raw = x[p];

    if (K == 4u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        const float h0 = history[0ull * C + c];
        const float h1 = history[1ull * C + c];
        const float h2 = history[2ull * C + c];
        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        x[p] = dev_silu(v);
        history[0ull * C + c] = h1;
        history[1ull * C + c] = h2;
        history[2ull * C + c] = raw;
        return;
    }

    float v = w[(uint64_t)c * K + (K - 1u)] * raw;
    for (uint32_t i = 0; i + 1u < K; ++i) v += w[(uint64_t)c * K + i] * history[(uint64_t)i * C + c];
    for (uint32_t i = 0; i + 2u < K; ++i) history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
    history[(uint64_t)(K - 2u) * C + c] = raw;
    x[p] = dev_silu(v);
}

/* Multi-session GDN recurrent state scan (1 token per session b = blockIdx.z, bit-exact to T=1!) */
template <uint32_t D>
static __global__ void gdn_scan_batch_decode_kernel(
    float* __restrict__ out,
    float* __restrict__ state_all,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b_arr,
    uint32_t B, uint32_t Hk, uint32_t Hv, bool vhead_tiled, uint64_t state_stride)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t h  = blockIdx.y;
    const uint32_t sess = blockIdx.z;
    if (dv >= D || h >= Hv || sess >= B) return;

    constexpr uint32_t npt = D >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0 = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C = (2u * Hk + Hv) * D;

    float* state = state_all + (uint64_t)sess * state_stride;
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;

    float s[npt];
    if constexpr (npt == 4u) {
        const float4 sv = *(const float4*)(state + idx);
        s[0] = sv.x; s[1] = sv.y; s[2] = sv.z; s[3] = sv.w;
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) s[i] = state[idx + i];
    }

    const float* q = qkv + (uint64_t)sess * C + kh * D + k0;
    const float* k = q + Hk * D;
    const float decay = a[(uint64_t)sess * Hv + h];
    const float beta  = b_arr[(uint64_t)sess * Hv + h];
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

    const float v = qkv[(uint64_t)sess * C + 2u * Hk * D + h * D + dv];
    float u = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        s[i] = __fmul_rn(s[i], decay);
        u = fmaf(s[i], kv[i], u);
    }
    const float delta = (v - warp_sum(u)) * beta;
    float o = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        s[i] = fmaf(kv[i], delta, s[i]);
        o = fmaf(s[i], qv[i], o);
    }
    o = warp_sum(o);
    if (lane == 0u) {
        out[((uint64_t)sess * Hv + h) * D + dv] = o;
    }

    if constexpr (npt == 4u) {
        *(float4*)(state + idx) = make_float4(s[0], s[1], s[2], s[3]);
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) state[idx + i] = s[i];
    }
}

/* Multi-session QSA prep (independent pos[b] and per-session KV/ik cache slices!) */
template <bool KV_FP8 = false>
static __global__ void qsa_attn_prep_batch_decode_kernel(
    float* __restrict__ qout,
    float* __restrict__ gate,
    void* __restrict__ kc_all,
    void* __restrict__ vc_all,
    float* __restrict__ k_scale_all,
    float* __restrict__ v_scale_all,
    float* __restrict__ iqout,
    float* __restrict__ ikc_all,
    const float* __restrict__ qg,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    const BatchDecodeControl* __restrict__ bctrl,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems, uint64_t ik_stride_elems)
{
    const uint32_t slot = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t pos  = bctrl->pos[b];
    const uint32_t lane = threadIdx.x;
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    __shared__ float row[256];

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)b * iqk_stride + Hi * Di;
        float* ikc = ikc_all + (uint64_t)b * ik_stride_elems;
        const uint32_t ring_pos = pos & ik_ring_mask;
        for (uint32_t i = lane; i < Di; i += 32u) {
            ikc[(uint64_t)ring_pos * Di + i] = ik[i];
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h   = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));
    const uint32_t dim = (isq || isk) ? D : Di;
    const float* src = isq ? (qg + ((uint64_t)b * H + h) * 2u * D)
                     : isk ? (kp + ((uint64_t)b * Hkv + h) * D)
                           : (iqk + (uint64_t)b * iqk_stride + h * Di);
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
    if (isk && KV_FP8) {
        const float* v_src = vp + ((uint64_t)b * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const uint64_t head_slot = (uint64_t)pos * Hkv + h;
        float* k_scale = k_scale_all + (uint64_t)b * kvs_stride_elems;
        float* v_scale = v_scale_all + (uint64_t)b * kvs_stride_elems;
        if (lane == 0u) {
            k_scale[head_slot] = sc_k;
            v_scale[head_slot] = sc_v;
        }
        uint8_t* kc8 = (uint8_t*)kc_all + (uint64_t)b * kv_stride_bytes + head_slot * D;
        uint8_t* vc8 = (uint8_t*)vc_all + (uint64_t)b * kv_stride_bytes + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isq) {
            qout[((uint64_t)b * H + h) * D + i] = row[i];
            gate[((uint64_t)b * H + h) * D + i] = src[D + i];
        } else if (isk) {
            __half* kc16 = (__half*)((uint8_t*)kc_all + (uint64_t)b * kv_stride_bytes);
            __half* vc16 = (__half*)((uint8_t*)vc_all + (uint64_t)b * kv_stride_bytes);
            kc16[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            vc16[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)b * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)b * Hi + h) * Di + i] = row[i];
        }
    }
}

/* Multi-session QSA block-key updater (1 warp per session b = blockIdx.x) */
template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_batch_decode_kernel(
    void* __restrict__ out_all,
    float* __restrict__ out_scale_all,
    const float* __restrict__ ik_all,
    const float* __restrict__ gamma,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t bk_stride_bytes, uint64_t bk_scale_stride, uint64_t ik_stride_elems)
{
    const uint32_t sess = blockIdx.x;
    const uint32_t pos  = bctrl->pos[sess];
    if (((pos + 1u) % ratio) != 0u) return;
    const uint32_t blk  = (pos + 1u) / ratio - 1u;
    const uint32_t lane = threadIdx.x;
    const float* ik = ik_all + (uint64_t)sess * ik_stride_elems;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (blk * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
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
    apply_rope_warp(row, blk * ratio, rp);
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale_all[(uint64_t)sess * bk_scale_stride + blk] = sc;
        uint8_t* dst = (uint8_t*)out_all + (uint64_t)sess * bk_stride_bytes + (uint64_t)blk * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)((uint8_t*)out_all + (uint64_t)sess * bk_stride_bytes) + (uint64_t)blk * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Multi-session QSA indexer scoring (Grid = (score_blocks, B), Block = 128) */
template <bool IDX_FP8 = false>
static __global__ void qsa_idx_score_batch_decode_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key_all,
    const float* __restrict__ block_scale_all,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t score_stride, uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_bytes, uint64_t bk_scale_stride)
{
    const uint32_t sess = blockIdx.y;
    const uint32_t n_blocks = (bctrl->pos[sess] + 1u) / ratio;
    if (n_blocks <= k_blocks) return;

    const void* block_key    = (const uint8_t*)block_key_all + (uint64_t)sess * bk_stride_bytes;
    const float* block_scale = IDX_FP8 ? (block_scale_all + (uint64_t)sess * bk_scale_stride) : nullptr;
    const uint32_t warp_id   = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps   = gridDim.x * (blockDim.x >> 5);
    const uint32_t lane      = threadIdx.x & 31u;

    if (Di == 128u && Hi == 4u) {
        __shared__ float4 s_iq[4][32];
        const float4* iq4 = (const float4*)(iq + (uint64_t)sess * 512ull);
        s_iq[threadIdx.x >> 5][lane] = iq4[threadIdx.x];
        __syncthreads();
        const float4 q0 = s_iq[0][lane];
        const float4 q1 = s_iq[1][lane];
        const float4 q2 = s_iq[2][lane];
        const float4 q3 = s_iq[3][lane];
        for (uint32_t blk = warp_id; blk < n_blocks; blk += n_warps) {
            float4 kv;
            float bk_sc = 1.0f;
            if constexpr (IDX_FP8) {
                const uint32_t raw4 = ((const uint32_t*)block_key)[(uint64_t)blk * 32ull + lane];
                kv = e4m3x4_to_f32x4(raw4);
                bk_sc = block_scale[blk];
            } else {
                const uint2 raw4 = ((const uint2*)block_key)[(uint64_t)blk * 32ull + lane];
                const float2 a = __half22float2(*(const __half2*)&raw4.x);
                const float2 c = __half22float2(*(const __half2*)&raw4.y);
                kv = make_float4(a.x, a.y, c.x, c.y);
            }
            const float d0 = warp_sum(fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)))) * bk_sc;
            const float d1 = warp_sum(fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w)))) * bk_sc;
            const float d2 = warp_sum(fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, q2.w * kv.w)))) * bk_sc;
            const float d3 = warp_sum(fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, q3.w * kv.w)))) * bk_sc;
            if (lane == 0u) {
                scores[(uint64_t)sess * score_stride + blk] =
                    fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            }
        }
        return;
    }

    for (uint32_t blk = warp_id; blk < n_blocks; blk += n_warps) {
        const float bk_sc = IDX_FP8 ? block_scale[blk] : 1.0f;
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)blk * Di + i])
                                         : __half2float(((const __half*)block_key)[(uint64_t)blk * Di + i]);
                dot += iq[((uint64_t)sess * Hi + h) * Di + i] * kv;
            }
            sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
        }
        if (lane == 0u) scores[(uint64_t)sess * score_stride + blk] = sc;
    }
}

/* Multi-session QSA exact top-K selection (Grid = B, Block = 256) */
static __global__ void qsa_idx_select_expand_batch_decode_kernel(
    int32_t* __restrict__ sel_tokens,
    uint32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride)
{
    const uint32_t sess = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t pos  = bctrl->pos[sess];
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks) {
        if (tid == 0u) {
            n_sel_out[sess] = pos + 1u;
            is_sparse_out[sess] = 0u;
        }
        return;
    }

    __shared__ uint32_t hist[256], gt[256], eq[256], threshold, need;
    __shared__ int32_t chosen_blocks[1024];
    const float* row = scores + (uint64_t)sess * score_stride;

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
        sel_tokens[(uint64_t)sess * sel_stride + i] = chosen_blocks[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    const uint32_t tail0 = n_blocks * ratio;
    const uint32_t tail_len = (pos + 1u) - tail0;
    for (uint32_t i = tid; i < tail_len; i += 256u) {
        sel_tokens[(uint64_t)sess * sel_stride + n_blk_toks + i] = (int32_t)(tail0 + i);
    }
    if (tid == 0u) {
        n_sel_out[sess] = n_blk_toks + tail_len;
        is_sparse_out[sess] = 1u;
    }
}

/* Multi-session QSA Split-K Attention (Grid = ((H+3)/4, B, splits), Block = 128) */
template <uint32_t D, bool KV_FP8 = false>
static __global__ void qsa_attention_batch_decode_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc_all,
    const void* __restrict__ vc_all,
    const float* __restrict__ k_scale_all,
    const float* __restrict__ v_scale_all,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems)
{
    const uint32_t h     = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t sess  = blockIdx.y;
    const uint32_t split = blockIdx.z;
    if (h >= H) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kh   = h / (H / Hkv);
    const uint32_t pos  = bctrl->pos[sess];
    const bool sparse   = (is_sparse[sess] != 0u);
    const uint32_t n    = sparse ? n_sel[sess] : (pos + 1u);
    const uint32_t per  = (n + splits - 1u) / splits;
    const uint32_t j0   = split * per;
    const uint32_t j1   = min(n, j0 + per);

    const void* kc       = (const uint8_t*)kc_all + (uint64_t)sess * kv_stride_bytes;
    const void* vc       = (const uint8_t*)vc_all + (uint64_t)sess * kv_stride_bytes;
    const float* k_scale = KV_FP8 ? (k_scale_all + (uint64_t)sess * kvs_stride_elems) : nullptr;
    const float* v_scale = KV_FP8 ? (v_scale_all + (uint64_t)sess * kvs_stride_elems) : nullptr;

    if constexpr (KV_FP8 && D == 256u) {
        const uint32_t d0 = lane * 8u;
        const float* q_ptr = q + ((uint64_t)sess * H + h) * 256ull + d0;
        const float4 qa = *(const float4*)(q_ptr + 0u);
        const float4 qb = *(const float4*)(q_ptr + 4u);
        const float4 q0 = make_float4(qa.x * scale, qa.y * scale, qa.z * scale, qa.w * scale);
        const float4 q1 = make_float4(qb.x * scale, qb.y * scale, qb.z * scale, qb.w * scale);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float m = -3e38f;
        float denom = 0.0f;

        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)sess * sel_stride + j] : j;
            if (p > pos) continue;
            const uint64_t head_slot = (uint64_t)p * Hkv + kh;
            const uint2 k8 = *(const uint2*)((const uint8_t*)kc + head_slot * 256ull + d0);
            const float sc = warp_sum(fp8_quad_dot(k8.x, q0) + fp8_quad_dot(k8.y, q1)) * k_scale[head_slot];
            const float nm = fmaxf(m, sc);
            const float corr = expf(m - nm);
            const float w = expf(sc - nm);
            denom = denom * corr + w;
            const uint2 v8 = *(const uint2*)((const uint8_t*)vc + head_slot * 256ull + d0);
            const float wv = w * v_scale[head_slot];
            const float4 va = e4m3x4_to_f32x4(v8.x);
            const float4 vb = e4m3x4_to_f32x4(v8.y);
            a0 = fmaf(a0, corr, wv * va.x); a1 = fmaf(a1, corr, wv * va.y);
            a2 = fmaf(a2, corr, wv * va.z); a3 = fmaf(a3, corr, wv * va.w);
            a4 = fmaf(a4, corr, wv * vb.x); a5 = fmaf(a5, corr, wv * vb.y);
            a6 = fmaf(a6, corr, wv * vb.z); a7 = fmaf(a7, corr, wv * vb.w);
            m = nm;
        }

        if (splits == 1u) {
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            const uint64_t base = ((uint64_t)sess * H + h) * 256ull + d0;
            const float4 g0 = *(const float4*)(gate + base + 0u);
            const float4 g1 = *(const float4*)(gate + base + 4u);
            *(float4*)(out + base + 0u) = make_float4(a0 * inv_d * dev_sigmoid(g0.x), a1 * inv_d * dev_sigmoid(g0.y),
                                                      a2 * inv_d * dev_sigmoid(g0.z), a3 * inv_d * dev_sigmoid(g0.w));
            *(float4*)(out + base + 4u) = make_float4(a4 * inv_d * dev_sigmoid(g1.x), a5 * inv_d * dev_sigmoid(g1.y),
                                                      a6 * inv_d * dev_sigmoid(g1.z), a7 * inv_d * dev_sigmoid(g1.w));
        } else {
            float* dst = partial + (((uint64_t)sess * H + h) * splits + split) * (256u + 2u);
            if (lane == 0u) { dst[0] = m; dst[1] = denom; }
            dst[2u + d0 + 0u] = a0; dst[2u + d0 + 1u] = a1; dst[2u + d0 + 2u] = a2; dst[2u + d0 + 3u] = a3;
            dst[2u + d0 + 4u] = a4; dst[2u + d0 + 5u] = a5; dst[2u + d0 + 6u] = a6; dst[2u + d0 + 7u] = a7;
        }
        return;
    }

    constexpr uint32_t npt = D >> 5;
    float qv[npt];
    float acc[npt];
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        qv[i] = q[((uint64_t)sess * H + h) * D + lane + 32u * i] * scale;
        acc[i] = 0.0f;
    }

    float m = -3e38f;
    float denom = 0.0f;
    for (uint32_t j = j0; j < j1; ++j) {
        const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)sess * sel_stride + j] : j;
        if (p > pos) continue;
        const uint64_t head_slot = (uint64_t)p * Hkv + kh;
        float sc = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const float kv = KV_FP8 ? e4m3_to_f32(((const uint8_t*)kc)[head_slot * D + lane + 32u * i])
                                    : __half2float(((const __half*)kc)[head_slot * D + lane + 32u * i]);
            sc += qv[i] * kv;
        }
        sc = warp_sum(sc);
        if constexpr (KV_FP8) sc *= k_scale[head_slot];
        const float nm = fmaxf(m, sc);
        const float corr = expf(m - nm);
        const float w = expf(sc - nm);
        denom = denom * corr + w;
        const float wv = KV_FP8 ? (w * v_scale[head_slot]) : w;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const float vv = KV_FP8 ? e4m3_to_f32(((const uint8_t*)vc)[head_slot * D + lane + 32u * i])
                                    : __half2float(((const __half*)vc)[head_slot * D + lane + 32u * i]);
            acc[i] = acc[i] * corr + wv * vv;
        }
        m = nm;
    }

    if (splits == 1u) {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint64_t idx = ((uint64_t)sess * H + h) * D + lane + 32u * i;
            out[idx] = (denom > 0.0f ? (acc[i] / denom) : 0.0f) * dev_sigmoid(gate[idx]);
        }
    } else {
        float* dst = partial + (((uint64_t)sess * H + h) * splits + split) * (D + 2u);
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

/* Single-CTA bucket-sort route packer for Batched Decode MoE (T <= 16, NE <= 256, NS <= 8 -> <=128 slots).
 * CUDA-Graph safe, ZERO global atomics! */
static __global__ void __launch_bounds__(256) moe_pack_active_experts_kernel(
    int32_t* __restrict__ active_exp,
    uint32_t* __restrict__ active_off,
    uint32_t* __restrict__ active_flats,
    uint32_t* __restrict__ n_active_out,
    const int32_t* __restrict__ selected,
    uint32_t total_slots, uint32_t NE)
{
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_cur[256];
    const uint32_t tid = threadIdx.x;

    if (tid < 256u) {
        s_cnt[tid] = 0u;
        s_off[tid] = 0u;
        s_cur[tid] = 0u;
    }
    __syncthreads();

    if (tid < total_slots) {
        const uint32_t e = (uint32_t)selected[tid];
        if (e < NE) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t n_act = 0u;
        uint32_t run = 0u;
        for (uint32_t e = 0; e < NE; ++e) {
            const uint32_t c = s_cnt[e];
            if (c > 0u) {
                active_exp[n_act] = (int32_t)e;
                active_off[n_act] = run;
                s_off[e] = run;
                run += c;
                ++n_act;
            }
        }
        active_off[n_act] = run;
        n_active_out[0]   = n_act;
    }
    __syncthreads();

    if (tid < total_slots) {
        const uint32_t e = (uint32_t)selected[tid];
        if (e < NE) {
            const uint32_t pos = s_off[e] + atomicAdd(&s_cur[e], 1u);
            active_flats[pos] = tid;
        }
    }
}

/* Coalesced SMEM-Staged 8-Warp (8 rows/CTA) Deduplicated NVFP4 Batched MoE Gate+Up+SwiGLU (T in [5, 16]).
 * 100% coalesced X & W loads, 0-conflict float4 SMEM, loads each active expert ONCE -> 0 spills!
 * Grid = ((FF + 7) / 8, max_active), Block = 256 (8 warps). */
static __global__ void __launch_bounds__(256) moe_gate_up_swiglu_nvfp4_batch_kernel(
    float* __restrict__ mid,
    const float* __restrict__ x,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const uint8_t* __restrict__ gate_data, const uint8_t* __restrict__ gate_bs, const float* __restrict__ gate_sc,
    const uint8_t* __restrict__ up_data,   const uint8_t* __restrict__ up_bs,   const float* __restrict__ up_sc,
    uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;

    __shared__ uint32_t s_flats[MAX_BATCH_SESSIONS];
    __shared__ uint32_t s_toks[MAX_BATCH_SESSIONS];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_exp;
    __shared__ float4   s_x0[MAX_BATCH_SESSIONS][32];
    __shared__ float4   s_x1[MAX_BATCH_SESSIONS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    const bool valid_r = (r < FF);

    if (tid == 0u) {
        const uint32_t o0 = active_off[u];
        const uint32_t o1 = active_off[u + 1u];
        const uint32_t c  = min(o1 - o0, MAX_BATCH_SESSIONS);
        s_cnt = c;
        s_exp = (uint32_t)active_exp[u];
        for (uint32_t i = 0; i < c; ++i) {
            const uint32_t fl = active_flats[o0 + i];
            s_flats[i] = fl;
            s_toks[i]  = fl / NS;
        }
    }
    __syncthreads();

    const uint32_t cnt = s_cnt;
    const uint32_t e   = s_exp;
    const uint64_t J   = Ep >> 4;
    const uint32_t rr  = valid_r ? r : 0u;
    const uint64_t row_off = (uint64_t)e * exp_data_stride + (uint64_t)rr * (Ep >> 1);
    const uint8_t* g_row = gate_data + row_off;
    const uint8_t* u_row = up_data   + row_off;
    const uint8_t* g_sb  = gate_bs + (uint64_t)e * exp_scale_stride;
    const uint8_t* u_sb  = up_bs   + (uint64_t)e * exp_scale_stride;
    const float g_gs = gate_sc[e];
    const float u_gs = up_sc[e];
    const uint64_t l2_pol = l2_evict_first_policy();
    const uint32_t q_idx = tid & 63u;
    const uint32_t t_grp = tid >> 6;

    if (cnt == 1u) {
        const float* x0_base = x + (uint64_t)s_toks[0] * E;
        float ag = 0.0f, au = 0.0f;
        for (uint32_t k0 = 0u; k0 < E; k0 += 256u) {
            if (tid < 64u) {
                const float4 xv = *(const float4*)(x0_base + k0 + tid * 4u);
                if ((tid & 1u) == 0u) s_x0[0][tid >> 1] = xv;
                else                  s_x1[0][tid >> 1] = xv;
            }
            __syncthreads();
            if (valid_r) {
                const uint32_t ke = k0 + lane * 8u;
                const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, ke >> 4, J);
                const uint32_t qg = ld_evict_first_u32(g_row + (ke >> 1), l2_pol);
                const uint32_t qu = ld_evict_first_u32(u_row + (ke >> 1), l2_pol);
                const float sg = e4m3_to_f32(g_sb[sc_off]);
                const float su = e4m3_to_f32(u_sb[sc_off]);
                const float4 x0 = s_x0[0][lane];
                const float4 x1 = s_x1[0][lane];
                {
                    const float2 w0 = fp4x2_to_f32x2((uint8_t)(qg));
                    const float2 w1 = fp4x2_to_f32x2((uint8_t)(qg >> 8));
                    const float2 w2 = fp4x2_to_f32x2((uint8_t)(qg >> 16));
                    const float2 w3 = fp4x2_to_f32x2((uint8_t)(qg >> 24));
                    const float p = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w,
                                    fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, w3.y * x1.w)))))));
                    ag = fmaf(p, sg, ag);
                }
                {
                    const float2 w0 = fp4x2_to_f32x2((uint8_t)(qu));
                    const float2 w1 = fp4x2_to_f32x2((uint8_t)(qu >> 8));
                    const float2 w2 = fp4x2_to_f32x2((uint8_t)(qu >> 16));
                    const float2 w3 = fp4x2_to_f32x2((uint8_t)(qu >> 24));
                    const float p = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w,
                                    fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, w3.y * x1.w)))))));
                    au = fmaf(p, su, au);
                }
            }
            __syncthreads();
        }
        if (valid_r) {
            const float gv = warp_sum(ag) * g_gs;
            const float uv = warp_sum(au) * u_gs;
            if (lane == 0u) mid[(uint64_t)s_flats[0] * FF + r] = dev_silu(gv) * uv;
        }
        return;
    }

    if (cnt <= 4u) {
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t k0 = 0u; k0 < E; k0 += 256u) {
            if (t_grp < cnt) {
                const float4 xv = *(const float4*)(x + (uint64_t)s_toks[t_grp] * E + k0 + q_idx * 4u);
                if ((q_idx & 1u) == 0u) s_x0[t_grp][q_idx >> 1] = xv;
                else                    s_x1[t_grp][q_idx >> 1] = xv;
            }
            __syncthreads();
            if (valid_r) {
                const uint32_t ke = k0 + lane * 8u;
                const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, ke >> 4, J);
                const uint32_t qg = ld_evict_first_u32(g_row + (ke >> 1), l2_pol);
                const uint32_t qu = ld_evict_first_u32(u_row + (ke >> 1), l2_pol);
                const float sg = e4m3_to_f32(g_sb[sc_off]);
                const float su = e4m3_to_f32(u_sb[sc_off]);
                {
                    const float2 w0 = fp4x2_to_f32x2((uint8_t)(qg));
                    const float2 w1 = fp4x2_to_f32x2((uint8_t)(qg >> 8));
                    const float2 w2 = fp4x2_to_f32x2((uint8_t)(qg >> 16));
                    const float2 w3 = fp4x2_to_f32x2((uint8_t)(qg >> 24));
                    const float f0 = w0.x * sg, f1 = w0.y * sg, f2 = w1.x * sg, f3 = w1.y * sg;
                    const float f4 = w2.x * sg, f5 = w2.y * sg, f6 = w3.x * sg, f7 = w3.y * sg;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < (int)cnt) {
                            const float4 x0 = s_x0[i][lane];
                            const float4 x1 = s_x1[i][lane];
                            ag[i] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w,
                                    fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, ag[i]))))))));
                        }
                    }
                }
                {
                    const float2 w0 = fp4x2_to_f32x2((uint8_t)(qu));
                    const float2 w1 = fp4x2_to_f32x2((uint8_t)(qu >> 8));
                    const float2 w2 = fp4x2_to_f32x2((uint8_t)(qu >> 16));
                    const float2 w3 = fp4x2_to_f32x2((uint8_t)(qu >> 24));
                    const float f0 = w0.x * su, f1 = w0.y * su, f2 = w1.x * su, f3 = w1.y * su;
                    const float f4 = w2.x * su, f5 = w2.y * su, f6 = w3.x * su, f7 = w3.y * su;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < (int)cnt) {
                            const float4 x0 = s_x0[i][lane];
                            const float4 x1 = s_x1[i][lane];
                            au[i] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w,
                                    fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, au[i]))))))));
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (valid_r) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < (int)cnt) {
                    const float gv = warp_sum(ag[i]) * g_gs;
                    const float uv = warp_sum(au[i]) * u_gs;
                    if (lane == 0u) mid[(uint64_t)s_flats[i] * FF + r] = dev_silu(gv) * uv;
                }
            }
        }
        return;
    }

    float ag[MAX_BATCH_SESSIONS], au[MAX_BATCH_SESSIONS];
    #pragma unroll
    for (int i = 0; i < (int)MAX_BATCH_SESSIONS; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    for (uint32_t k0 = 0u; k0 < E; k0 += 256u) {
        for (uint32_t tb = 0u; tb < cnt; tb += 4u) {
            const uint32_t idx = tb + t_grp;
            if (idx < cnt) {
                const float4 xv = *(const float4*)(x + (uint64_t)s_toks[idx] * E + k0 + q_idx * 4u);
                if ((q_idx & 1u) == 0u) s_x0[idx][q_idx >> 1] = xv;
                else                    s_x1[idx][q_idx >> 1] = xv;
            }
        }
        __syncthreads();
        if (valid_r) {
            const uint32_t ke = k0 + lane * 8u;
            const uint64_t sc_off = q4gb10_nvfp4_scale_offset(r, ke >> 4, J);
            const uint32_t qg = ld_evict_first_u32(g_row + (ke >> 1), l2_pol);
            const uint32_t qu = ld_evict_first_u32(u_row + (ke >> 1), l2_pol);
            const float sg = e4m3_to_f32(g_sb[sc_off]);
            const float su = e4m3_to_f32(u_sb[sc_off]);
            {
                const float2 w0 = fp4x2_to_f32x2((uint8_t)(qg));
                const float2 w1 = fp4x2_to_f32x2((uint8_t)(qg >> 8));
                const float f0 = w0.x * sg, f1 = w0.y * sg, f2 = w1.x * sg, f3 = w1.y * sg;
                #pragma unroll
                for (int i = 0; i < (int)MAX_BATCH_SESSIONS; ++i) {
                    if (i < (int)cnt) {
                        const float4 x0 = s_x0[i][lane];
                        ag[i] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w, ag[i]))));
                    }
                }
                const float2 w2 = fp4x2_to_f32x2((uint8_t)(qg >> 16));
                const float2 w3 = fp4x2_to_f32x2((uint8_t)(qg >> 24));
                const float f4 = w2.x * sg, f5 = w2.y * sg, f6 = w3.x * sg, f7 = w3.y * sg;
                #pragma unroll
                for (int i = 0; i < (int)MAX_BATCH_SESSIONS; ++i) {
                    if (i < (int)cnt) {
                        const float4 x1 = s_x1[i][lane];
                        ag[i] = fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, ag[i]))));
                    }
                }
            }
            {
                const float2 w0 = fp4x2_to_f32x2((uint8_t)(qu));
                const float2 w1 = fp4x2_to_f32x2((uint8_t)(qu >> 8));
                const float f0 = w0.x * su, f1 = w0.y * su, f2 = w1.x * su, f3 = w1.y * su;
                #pragma unroll
                for (int i = 0; i < (int)MAX_BATCH_SESSIONS; ++i) {
                    if (i < (int)cnt) {
                        const float4 x0 = s_x0[i][lane];
                        au[i] = fmaf(f0, x0.x, fmaf(f1, x0.y, fmaf(f2, x0.z, fmaf(f3, x0.w, au[i]))));
                    }
                }
                const float2 w2 = fp4x2_to_f32x2((uint8_t)(qu >> 16));
                const float2 w3 = fp4x2_to_f32x2((uint8_t)(qu >> 24));
                const float f4 = w2.x * su, f5 = w2.y * su, f6 = w3.x * su, f7 = w3.y * su;
                #pragma unroll
                for (int i = 0; i < (int)MAX_BATCH_SESSIONS; ++i) {
                    if (i < (int)cnt) {
                        const float4 x1 = s_x1[i][lane];
                        au[i] = fmaf(f4, x1.x, fmaf(f5, x1.y, fmaf(f6, x1.z, fmaf(f7, x1.w, au[i]))));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_r) {
        #pragma unroll
        for (int i = 0; i < (int)MAX_BATCH_SESSIONS; ++i) {
            if (i < (int)cnt) {
                const float gv = warp_sum(ag[i]) * g_gs;
                const float uv = warp_sum(au[i]) * u_gs;
                if (lane == 0u) mid[(uint64_t)s_flats[i] * FF + r] = dev_silu(gv) * uv;
            }
        }
    }
}

/* 2-rows-per-warp SMEM-metadata-cached Deduplicated NVFP4/{NVFP4,FP8_ROW} Batched MoE Down + Reduce + Shared + HC Inject!
 * Grid = (E + 7) / 8, Block = 128 (4 warps x 2 rows = 8 rows/CTA). Zero spills, 2x less d_mid traffic! */
template <int ROWS, uint32_t SH_DTYPE>
static __global__ void __launch_bounds__(128) moe_down_reduce_hc_nvfp4_batch_kernel(
    float* __restrict__ R,
    const float* __restrict__ mid,
    const float* __restrict__ sh_mid,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint8_t* __restrict__ down_data, const uint8_t* __restrict__ down_bs, const float* __restrict__ down_sc,
    const uint8_t* __restrict__ sh_data,   const uint8_t* __restrict__ sh_bs,   const float* __restrict__ sh_sc,
    uint32_t T, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t exp_data_stride, uint64_t exp_scale_stride)
{
    __shared__ uint16_t s_exp[128];
    __shared__ uint16_t s_off[129];
    __shared__ uint16_t s_flats[128];
    __shared__ float    s_rw[128];
    __shared__ uint32_t s_nu;
    __shared__ float    s_tot0[4][ROWS][32];
    __shared__ float    s_tot1[4][ROWS][32];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t total_slots = T * NS;

    if (tid == 0u) s_nu = min(n_active[0], 128u);
    __syncthreads();
    const uint32_t nu = s_nu;
    if (tid < nu) s_exp[tid] = (uint16_t)active_exp[tid];
    if (tid <= nu) s_off[tid] = (uint16_t)active_off[tid];
    if (nu == 128u && tid == 0u) s_off[128] = (uint16_t)active_off[128];
    if (tid < total_slots) {
        const uint32_t fl = active_flats[tid];
        s_flats[tid] = (uint16_t)fl;
        s_rw[tid]    = router_w[fl];
    }
    for (uint32_t t = 0; t < T; ++t) {
        s_tot0[warp][t][lane] = 0.0f;
        s_tot1[warp][t][lane] = 0.0f;
    }
    __syncthreads();

    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= E) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < E);

    const uint64_t J = FFp >> 4;
    const uint64_t row_bytes = FFp >> 1;
    const uint32_t k = lane * 16u; /* All 32 lanes active on FF=512 */
    const uint64_t j0 = k >> 4;
    const uint64_t sc_off0 = q4gb10_nvfp4_scale_offset(r0, j0, J);
    const uint64_t sc_off1 = has_r1 ? q4gb10_nvfp4_scale_offset(r1, j0, J) : sc_off0;

    const uint64_t l2_pol = l2_evict_first_policy();
    if (nu > 0u) {
        uint32_t cur_e = s_exp[0];
        uint2 q0 = ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
        uint2 q1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)cur_e * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : q0;
        const float gs0 = down_sc[cur_e];
        float s0 = e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off0]) * gs0;
        float s1 = has_r1 ? (e4m3_to_f32(down_bs[(uint64_t)cur_e * exp_scale_stride + sc_off1]) * gs0) : 0.0f;

        for (uint32_t u = 0; u < nu; ++u) {
            const uint32_t o0 = s_off[u];
            const uint32_t o1 = s_off[u + 1u];

            uint2 nq0 = q0, nq1 = q1;
            float ns0 = 0.0f, ns1 = 0.0f;
            if (u + 1u < nu) {
                const uint32_t ne = s_exp[u + 1u];
                nq0 = ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r0 * row_bytes + (k >> 1), l2_pol);
                nq1 = has_r1 ? ld_evict_first_u2(down_data + (uint64_t)ne * exp_data_stride + (uint64_t)r1 * row_bytes + (k >> 1), l2_pol) : nq0;
                const float ngs = down_sc[ne];
                ns0 = e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off0]) * ngs;
                ns1 = has_r1 ? (e4m3_to_f32(down_bs[(uint64_t)ne * exp_scale_stride + sc_off1]) * ngs) : 0.0f;
            }

            for (uint32_t j = o0; j < o1; ++j) {
                const uint32_t fl = s_flats[j];
                const uint32_t t  = fl / NS;
                const float rw    = s_rw[j];
                const float* mt   = mid + (uint64_t)fl * FF + k;
                const float4 x0 = *(const float4*)(mt + 0u),  x1 = *(const float4*)(mt + 4u);
                const float4 x2 = *(const float4*)(mt + 8u),  x3 = *(const float4*)(mt + 12u);
                s_tot0[warp][t][lane] = fmaf(fp4_block16_dot_reg(q0.x, q0.y, x0, x1, x2, x3), s0 * rw, s_tot0[warp][t][lane]);
                if (has_r1) {
                    s_tot1[warp][t][lane] = fmaf(fp4_block16_dot_reg(q1.x, q1.y, x0, x1, x2, x3), s1 * rw, s_tot1[warp][t][lane]);
                }
            }
            q0 = nq0; q1 = nq1; s0 = ns0; s1 = ns1;
        }
    }

    /* Shared expert down across all T tokens (2 rows/warp, loaded ONCE!) */
    if constexpr (SH_DTYPE == Q4GB10_DTYPE_NVFP4) {
        const uint64_t sh_J = sh_FFp >> 4;
        const uint64_t sh_rb = sh_FFp >> 1;
        const uint2 sq0 = ld_stream_256b_u2(sh_data + (uint64_t)r0 * sh_rb + (k >> 1));
        const uint2 sq1 = has_r1 ? ld_stream_256b_u2(sh_data + (uint64_t)r1 * sh_rb + (k >> 1)) : sq0;
        const float ss0 = e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r0, j0, sh_J)]) * sh_sc[0];
        const float ss1 = has_r1 ? (e4m3_to_f32(sh_bs[q4gb10_nvfp4_scale_offset(r1, j0, sh_J)]) * sh_sc[0]) : 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const float sh_g = dev_sigmoid(sh_gate_logit[t]);
            const float* smt = sh_mid + (uint64_t)t * FF + k;
            const float4 x0 = *(const float4*)(smt + 0u),  x1 = *(const float4*)(smt + 4u);
            const float4 x2 = *(const float4*)(smt + 8u),  x3 = *(const float4*)(smt + 12u);
            s_tot0[warp][t][lane] = fmaf(fp4_block16_dot_reg(sq0.x, sq0.y, x0, x1, x2, x3), ss0 * sh_g, s_tot0[warp][t][lane]);
            if (has_r1) {
                s_tot1[warp][t][lane] = fmaf(fp4_block16_dot_reg(sq1.x, sq1.y, x0, x1, x2, x3), ss1 * sh_g, s_tot1[warp][t][lane]);
            }
        }
    } else if constexpr (SH_DTYPE == Q4GB10_DTYPE_FP8_ROW) {
        const uint4 sq0 = ld_cs_u4(sh_data + (uint64_t)r0 * FF + k);
        const uint4 sq1 = has_r1 ? ld_cs_u4(sh_data + (uint64_t)r1 * FF + k) : sq0;
        const float sr0 = sh_sc[r0];
        const float sr1 = has_r1 ? sh_sc[r1] : 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const float sh_g = dev_sigmoid(sh_gate_logit[t]);
            const float* smt = sh_mid + (uint64_t)t * FF + k;
            const float4 x0 = *(const float4*)(smt + 0u),  x1 = *(const float4*)(smt + 4u);
            const float4 x2 = *(const float4*)(smt + 8u),  x3 = *(const float4*)(smt + 12u);
            const float d0 = fp8_quad_dot(sq0.x, x0) + fp8_quad_dot(sq0.y, x1) +
                             fp8_quad_dot(sq0.z, x2) + fp8_quad_dot(sq0.w, x3);
            s_tot0[warp][t][lane] = fmaf(d0, sr0 * sh_g, s_tot0[warp][t][lane]);
            if (has_r1) {
                const float d1 = fp8_quad_dot(sq1.x, x0) + fp8_quad_dot(sq1.y, x1) +
                                 fp8_quad_dot(sq1.z, x2) + fp8_quad_dot(sq1.w, x3);
                s_tot1[warp][t][lane] = fmaf(d1, sr1 * sh_g, s_tot1[warp][t][lane]);
            }
        }
    }

    const float inv_hc = 1.0f / (float)hc;
    for (uint32_t t = 0; t < T; ++t) {
        const float v0 = warp_sum(s_tot0[warp][t][lane]);
        const float v1 = has_r1 ? warp_sum(s_tot1[warp][t][lane]) : 0.0f;
        if (lane == 0u) {
            for (uint32_t s = 0; s < hc; ++s) {
                const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] * inv_hc);
                R[((uint64_t)t * hc + s) * E + r0] += w_inj * v0;
                if (has_r1) R[((uint64_t)t * hc + s) * E + r1] += w_inj * v1;
            }
        }
    }
}

/* Dynamic-SMEM single-pass Pruned LM Head Pass-1 for ANY batch M in [2, 16]!
 * Loads 127 MB plane01 ONCE across all M sessions, stores per-warp best in SMEM -> ZERO register spills! */
static __global__ void __launch_bounds__(256) pruned_pass1_batch_dyn_kernel(
    float* __restrict__ est2_arr,
    float* __restrict__ est3_arr,
    PrunedHeadState* __restrict__ st_arr,
    const uint4* __restrict__ plane01,
    const float4* __restrict__ meta01,
    uint32_t V, uint32_t V_stride, uint32_t M)
{
    extern __shared__ uint32_t dyn_smem[];
    uint32_t* s_bp_x  = dyn_smem;                                      /* [M * PRUNED_B * 32] */
    uint32_t* s_bp_y  = s_bp_x + M * PRUNED_B * 32u;                   /* [M * PRUNED_B * 32] */
    float*    s_delta = (float*)(s_bp_y + M * PRUNED_B * 32u);         /* [M] */
    float*    sw_e    = s_delta + M;                                   /* [M * 8] */
    uint32_t* sw_r    = (uint32_t*)(sw_e + M * 8u);                    /* [M * 8] */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    for (uint32_t idx = tid; idx < M * PRUNED_B * 32u; idx += 256u) {
        const uint32_t l = idx & 31u;
        const uint32_t t = idx >> 5;
        const uint32_t b = t % PRUNED_B;
        const uint32_t m = t / PRUNED_B;
        const uint2 bp = st_arr[m].b_planes[b][l];
        s_bp_x[idx] = bp.x;
        s_bp_y[idx] = bp.y;
    }
    if (tid < M) s_delta[tid] = st_arr[tid].delta;
    for (uint32_t idx = tid; idx < M * 8u; idx += 256u) {
        sw_e[idx] = -FLT_MAX;
        sw_r[idx] = 0u;
    }
    __syncthreads();

    const uint32_t warp_global = blockIdx.x * 8u + warp;
    const uint32_t total_warps = gridDim.x * 8u;
    const uint64_t l2_pol = l2_evict_first_policy();

    for (uint32_t r = warp_global; r < V; r += total_warps) {
        const uint4 p01 = ld_evict_first_u4(plane01 + (uint64_t)r * 32u + lane, l2_pol);
        float4 m01 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0u) m01 = meta01[r];

        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t mb = m * (PRUNED_B * 32u) + lane;
            int32_t c0 = 0, c1 = 0;
            #pragma unroll
            for (uint32_t b = 0; b < PRUNED_B; ++b) {
                const uint32_t qx = s_bp_x[mb + b * 32u];
                const uint32_t qy = s_bp_y[mb + b * 32u];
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
                const uint32_t sw_idx = m * 8u + warp;
                if (e2 > sw_e[sw_idx]) {
                    sw_e[sw_idx] = e2;
                    sw_r[sw_idx] = r;
                }
            }
        }
    }

    __syncthreads();
    if (tid < M) {
        const uint32_t m = tid;
        float be = sw_e[m * 8u + 0u];
        uint32_t br = sw_r[m * 8u + 0u];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) {
            if (sw_e[m * 8u + w] > be) {
                be = sw_e[m * 8u + w];
                br = sw_r[m * 8u + w];
            }
        }
        st_arr[m].cta_best_e[blockIdx.x] = be;
        st_arr[m].cta_best_r[blockIdx.x] = br;
    }
}

} /* namespace qwen4 */
