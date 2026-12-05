#pragma once
/*
 * Shared __device__ __forceinline__ math, streaming-load, quantization, RoPE,
 * and SM121 Tensor-Core helpers for Qwen4-35B-A3B modular kernel TUs.
 * Included ONLY by src/kernels_*.cu (never by host-only files).
 */

#include "qwen4_kernels.h"

#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <float.h>
#include <algorithm>
#include <utility>

namespace qwen4 {

/* ============================================================================
 * 0. Seppia-Style Fenced PDL (Programmatic Dependent Launch, sm_90+ / sm_121a)
 * - NEVER use .nc on PDL-dependent activation/state loads!
 * - pdl_wait_fenced(zero_opaque) prevents ptxas from sinking weight LDGs past wait.
 * ============================================================================ */

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait_fenced(uint32_t zero_opaque) {
#if __CUDA_ARCH__ >= 900
#pragma unroll 1
    for (uint32_t i = 0u; i <= zero_opaque; ++i) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)zero_opaque;
#endif
}

__device__ __forceinline__ float4 pdl_load_dep_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float pdl_load_dep_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

template <class... Params, class... Args>
inline cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem_bytes,
                              cudaStream_t stream, bool enable_pdl, Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    if (enable_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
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

__device__ __forceinline__ void ld_evict_first_256b_u8(const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if QWEN4_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    ld_stream_256b_u8(ptr, lo, hi);
#endif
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

/* Pack float4 -> 4x BF16 in uint2 (8 bytes = half the bandwidth of float4!) */
__device__ __forceinline__ uint2 pack_bf16x4(const float4& v) {
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    return make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
}

__device__ __forceinline__ uint32_t pack_f16x2_clamped(float a, float b) {
    const __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65500.0f), 65500.0f),
                                        fminf(fmaxf(b, -65500.0f), 65500.0f));
    return *(const uint32_t*)&h;
}

/* SM121 native PTX helpers for lossless W4A16/W8A16 BF16 Tensor-Core GEMV (m16n8k16):
 * - Every finite E2M1 * E4M3 product and every finite E4M3 value is 100% exact in BF16!
 * - Pairing x = x_hi + x_lo (two BF16 components) gives 16-bit mantissa accuracy (~1.5e-5 rel)
 *   with zero overflow risk and full SM121 BF16 Tensor-Core throughput! */
__device__ __forceinline__ uint32_t e4m3_to_bf16x2_sm121(uint8_t sc) {
    const uint16_t pair = (uint16_t)sc | ((uint16_t)sc << 8);
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
}

__device__ __forceinline__ void e4m3x2_to_bf16x2_pair_sm121(
    uint16_t sc2, uint32_t& s0, uint32_t& s1)
{
    uint32_t both;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(both) : "h"(sc2));
    asm("prmt.b32 %0, %2, %2, 0x1010;\n\t"
        "prmt.b32 %1, %2, %2, 0x3232;"
        : "=r"(s0), "=r"(s1) : "r"(both));
}

__device__ __forceinline__ void e4m3x4_to_bf16x2_quad_sm121(
    uint32_t sc4, uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3)
{
    asm("{\n\t"
        ".reg .b16 h01, h23;\n\t"
        ".reg .b32 b01, b23;\n\t"
        "mov.b32 {h01, h23}, %4;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b01, h01;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b23, h23;\n\t"
        "prmt.b32 %0, b01, b01, 0x1010;\n\t"
        "prmt.b32 %1, b01, b01, 0x3232;\n\t"
        "prmt.b32 %2, b23, b23, 0x1010;\n\t"
        "prmt.b32 %3, b23, b23, 0x3232;\n\t"
        "}"
        : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(sc4));
}

__device__ __forceinline__ void e4m3x4_to_bf16x2x2_sm121(
    uint32_t qw, uint32_t& b01, uint32_t& b23)
{
    const uint16_t lo = (uint16_t)(qw & 0xffffu);
    const uint16_t hi = (uint16_t)(qw >> 16);
    asm("cvt.rn.bf16x2.e4m3x2 %0, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, %3;"
        : "=r"(b01), "=r"(b23) : "h"(lo), "h"(hi));
}

__device__ __forceinline__ void e2m1x8_scaled_to_bf16x2x4_sm121(
    uint32_t packed8, uint32_t sc_bf16x2,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3)
{
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        ".reg .b32 v0, v1, v2, v3;\n\t"
        "shr.u32 t1, %4, 8;\n\t"
        "shr.u32 t2, %4, 16;\n\t"
        "shr.u32 t3, %4, 24;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v3, b3;\n\t"
        "mul.bf16x2 %0, v0, %5;\n\t"
        "mul.bf16x2 %1, v1, %5;\n\t"
        "mul.bf16x2 %2, v2, %5;\n\t"
        "mul.bf16x2 %3, v3, %5;\n\t"
        "}"
        : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
        : "r"(packed8), "r"(sc_bf16x2));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void float4_to_bf16x4_hilo(
    const float4& v, uint2& hi, uint2& lo)
{
    const __nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    const float2 f0 = __bfloat1622float2(h0);
    const float2 f1 = __bfloat1622float2(h1);
    const __nv_bfloat162 l0 = __float22bfloat162_rn(make_float2(v.x - f0.x, v.y - f0.y));
    const __nv_bfloat162 l1 = __float22bfloat162_rn(make_float2(v.z - f1.x, v.w - f1.y));
    hi = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
    lo = make_uint2(*(const uint32_t*)&l0, *(const uint32_t*)&l1);
}

} /* namespace qwen4 */
