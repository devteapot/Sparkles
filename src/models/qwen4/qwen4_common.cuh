#pragma once
/*
 * Shared __device__ __forceinline__ helpers for Qwen4-35B-A3B modular kernel TUs.
 * Re-exports zero-overhead SM121 primitives from src/core/sm121_primitives.cuh
 * and adds Qwen4-specific RoPE and Q4GB10 weight dot-product helpers.
 * Included ONLY by src/models/qwen4/kernels_*.cu and dflash2.cu (never host-only files).
 */

#include "core/sm121_primitives.cuh"
#include "qwen4_kernels.h"

#include <algorithm>

#define QWEN4_HAS_L2_CACHE_HINT SPARKLES_HAS_L2_CACHE_HINT

namespace qwen4 {

using namespace sparkles::sm121;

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

/* 3D Interleaved M-RoPE (Qwen4 [11, 11, 10] over lane = 0..31 for n_rot = 64):
 * lane % 3 == 0 -> T (11), lane % 3 == 1 -> H (11), lane % 3 == 2 -> W (10).
 * Bit-identical to apply_rope_warp when pt == ph == pw. */
__device__ __forceinline__ void apply_mrope_warp(
    float* row, int32_t pt, int32_t ph, int32_t pw, RopeArgs r)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half = r.nrot >> 1;
    if (lane < half) {
        const uint32_t ax = lane % 3u;
        const int32_t  p  = (ax == 0u) ? pt : ((ax == 1u) ? ph : pw);
        const float angle = (float)p * r.freq[lane];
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
 * Unified Q4GB10 Weight Dot-Product Device Helpers (BF16 / FP8_ROW / NVFP4)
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

} /* namespace qwen4 */
