/*
 * Core SM121 CUDA Kernels for Mistral 5 (Nano & Flash — NemotronShortcut):
 *   - Wide Residual streams (R=3) init, fused read+RMSNorm, write with retention
 *   - Plain RMSNorm, residual add, MTP enorm/hnorm concat, clamped ReLU²
 *   - Vectorized BF16 / MXFP8 / MXFP4 / NVFP4 linear projections
 *   - On-load GPU BF16 -> NVFP4 block-16 quantizer
 *   - LM head & deterministic / stochastic token sampler
 */

#include "m5_common.cuh"
#include "m5_kernels.h"

#include <math.h>
#include <stdint.h>

namespace sparkles {
namespace m5 {
namespace {

/* ============================================================================
 * 1. Wide Residual Streams & Norms
 * ============================================================================ */

__global__ void k_embed_to_wide_streams(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    void* __restrict__ streams_out,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const int32_t tok = token_ids[t];
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H) return;

    const __nv_bfloat16 v_bf16 = (tok >= 0)
        ? embed_table[(uint64_t)tok * (uint64_t)H + col]
        : __float2bfloat16_rn(0.0f);

    if (residual_fp32) {
        const float v = __bfloat162float(v_bf16);
        float* dst = reinterpret_cast<float*>(streams_out) + (uint64_t)t * (uint64_t)R * (uint64_t)H;
        for (uint32_t r = 0u; r < R; ++r) {
            dst[(uint64_t)r * H + col] = v;
        }
    } else {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(streams_out)
                           + (uint64_t)t * (uint64_t)R * (uint64_t)H;
        for (uint32_t r = 0u; r < R; ++r) {
            dst[(uint64_t)r * H + col] = v_bf16;
        }
    }
}

__global__ void k_scatter_vision_to_streams(
    const __nv_bfloat16* __restrict__ vision_embeds,
    void* __restrict__ streams,
    uint32_t dst_tok_offset,
    uint32_t n_vis, uint32_t R, uint32_t H,
    bool residual_fp32)
{
    const uint32_t vi = blockIdx.y;
    if (vi >= n_vis) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H) return;

    const __nv_bfloat16 v_bf16 = vision_embeds[(uint64_t)vi * H + col];
    const uint64_t t = (uint64_t)(dst_tok_offset + vi);
    if (residual_fp32) {
        const float v = __bfloat162float(v_bf16);
        float* dst = reinterpret_cast<float*>(streams) + t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            dst[(uint64_t)r * H + col] = v;
        }
    } else {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(streams) + t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            dst[(uint64_t)r * H + col] = v_bf16;
        }
    }
}

__global__ void k_wide_read_rmsnorm(
    const void* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_factors[8];
    __shared__ float s_red[32];

    if (threadIdx.x < R && threadIdx.x < 8u) {
        s_factors[threadIdx.x] = wide_read_factor(read_logit[threadIdx.x]);
    }
    __syncthreads();

    float sum_sq = 0.0f;
    if (residual_fp32) {
        const float* base = reinterpret_cast<const float*>(streams)
                          + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < R; ++r) {
                acc += s_factors[r] * base[(uint64_t)r * H + i];
            }
            /* Cast to BF16 before RMSNorm to match NemotronShortcutWideResidualConnection.read */
            const float x = __bfloat162float(__float2bfloat16_rn(acc));
            sum_sq += x * x;
        }
    } else {
        const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(streams)
                                  + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < R; ++r) {
                acc += s_factors[r] * __bfloat162float(base[(uint64_t)r * H + i]);
            }
            const float x = __bfloat162float(__float2bfloat16_rn(acc));
            sum_sq += x * x;
        }
    }

    const float total_sq = block_sum(sum_sq, s_red);
    const float inv_rms = rsqrtf(total_sq * fast_rcp_f32((float)H) + eps);
    __nv_bfloat16* dst = out + (uint64_t)t * H;

    if (residual_fp32) {
        const float* base = reinterpret_cast<const float*>(streams)
                          + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < R; ++r) {
                acc += s_factors[r] * base[(uint64_t)r * H + i];
            }
            const float x = __bfloat162float(__float2bfloat16_rn(acc));
            const float w = __bfloat162float(norm_w[i]);
            dst[i] = __float2bfloat16_rn(x * inv_rms * w);
        }
    } else {
        const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(streams)
                                  + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < R; ++r) {
                acc += s_factors[r] * __bfloat162float(base[(uint64_t)r * H + i]);
            }
            const float x = __bfloat162float(__float2bfloat16_rn(acc));
            const float w = __bfloat162float(norm_w[i]);
            dst[i] = __float2bfloat16_rn(x * inv_rms * w);
        }
    }
}

__global__ void k_wide_write(
    void* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H) return;

    const float u = __bfloat162float(update[(uint64_t)t * H + col]);
    if (residual_fp32) {
        float* base = reinterpret_cast<float*>(streams) + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            const float w = wide_write_factor(write_logit[r]);
            const float g = retention_logit
                ? wide_retention_factor(retention_logit[r], max_forget)
                : 1.0f;
            const uint64_t idx = (uint64_t)r * H + col;
            base[idx] = g * base[idx] + w * u;
        }
    } else {
        __nv_bfloat16* base = reinterpret_cast<__nv_bfloat16*>(streams)
                            + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            const float w = wide_write_factor(write_logit[r]);
            const float g = retention_logit
                ? wide_retention_factor(retention_logit[r], max_forget)
                : 1.0f;
            const uint64_t idx = (uint64_t)r * H + col;
            const float x = __bfloat162float(base[idx]);
            base[idx] = __float2bfloat16_rn(g * x + w * u);
        }
    }
}

__global__ void k_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t D, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_red[32];
    const __nv_bfloat16* row_in = x + (uint64_t)t * D;
    __nv_bfloat16* row_out = out + (uint64_t)t * D;

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = __bfloat162float(row_in[i]);
        sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(sum_sq, s_red) * fast_rcp_f32((float)D) + eps);
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = __bfloat162float(row_in[i]);
        const float gw = __bfloat162float(w[i]);
        row_out[i] = __float2bfloat16_rn(v * inv_rms * gw);
    }
}

__global__ void k_layernorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t D, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_red[32];
    const __nv_bfloat16* row_in = x + (uint64_t)t * D;
    __nv_bfloat16* row_out = out + (uint64_t)t * D;

    const float inv_D = fast_rcp_f32((float)D);
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        sum += __bfloat162float(row_in[i]);
    }
    const float mean = block_sum(sum, s_red) * inv_D;

    float var_sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = __bfloat162float(row_in[i]) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrtf(block_sum(var_sum, s_red) * inv_D + eps);

    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float n = (__bfloat162float(row_in[i]) - mean) * inv_std;
        const float gw = w ? __bfloat162float(w[i]) : 1.0f;
        const float gb = b ? __bfloat162float(b[i]) : 0.0f;
        row_out[i] = __float2bfloat16_rn(n * gw + gb);
    }
}

__global__ void k_add_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    uint32_t N)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void k_mtp_enorm_hnorm_concat(
    const __nv_bfloat16* __restrict__ e_in,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ enorm_w,
    const __nv_bfloat16* __restrict__ hnorm_w,
    __nv_bfloat16* __restrict__ out_2h,
    uint32_t T, uint32_t H, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_red[32];
    const __nv_bfloat16* er = e_in + (uint64_t)t * H;
    const __nv_bfloat16* hr = h_in + (uint64_t)t * H;
    __nv_bfloat16* dst = out_2h + (uint64_t)t * (2ull * H);

    const float inv_H = fast_rcp_f32((float)H);
    float e_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(er[i]);
        e_sq += v * v;
    }
    const float e_inv = rsqrtf(block_sum(e_sq, s_red) * inv_H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(er[i]) * e_inv * __bfloat162float(enorm_w[i]));
    }

    float h_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(hr[i]);
        h_sq += v * v;
    }
    const float h_inv = rsqrtf(block_sum(h_sq, s_red) * inv_H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        dst[H + i] = __float2bfloat16_rn(__bfloat162float(hr[i]) * h_inv * __bfloat162float(hnorm_w[i]));
    }
}

__global__ void k_clamped_relu2_inplace(
    __nv_bfloat16* __restrict__ x,
    uint32_t N,
    float clamp_val)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16_rn(dev_clamped_relu2(v, clamp_val));
    }
}

/* ============================================================================
 * 2. Multi-Precision SM121 Linear Projection Kernels (BF16/MXFP8/MXFP4/NVFP4)
 *    One warp computes one output row per token (4 warps = 4 rows per CTA).
 *    Uses L2::256B streaming loads so large weight matrices never thrash L1.
 * ============================================================================ */

__global__ void k_linear_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t t       = blockIdx.y;
    if (row >= rows || t >= T) return;

    const __nv_bfloat16* x_row = X + (uint64_t)t * cols;
    const __nv_bfloat16* w_row = W + (uint64_t)row * cols;

    float acc = 0.0f;
    const bool aligned16 = ((((uintptr_t)x_row | (uintptr_t)w_row) & 15u) == 0u);
    uint32_t c_start = 0u;
    if (aligned16) {
        const uint32_t vec_cols = cols >> 3; /* 8 BF16 = 16 bytes = uint4 */
        const uint4* xv = reinterpret_cast<const uint4*>(x_row);
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);

        for (uint32_t vi = lane; vi < vec_cols; vi += 32u) {
            const uint4 x4 = xv[vi];
            const uint4 w4 = ld_cs_u4(wv + vi);
            const uint32_t xw[4] = {x4.x, x4.y, x4.z, x4.w};
            const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc += bf16x2_lo_f32(xw[k]) * bf16x2_lo_f32(ww[k]);
                acc += bf16x2_hi_f32(xw[k]) * bf16x2_hi_f32(ww[k]);
            }
        }
        c_start = vec_cols << 3;
    }
    for (uint32_t c = c_start + lane; c < cols; c += 32u) {
        acc += __bfloat162float(x_row[c]) * __bfloat162float(w_row[c]);
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        const uint64_t out_idx = (uint64_t)t * rows + row;
        if (accumulate) {
            acc += __bfloat162float(Y[out_idx]);
        }
        Y[out_idx] = __float2bfloat16_rn(acc);
    }
}

__global__ void k_linear_mxfp8(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t t       = blockIdx.y;
    if (row >= rows || t >= T) return;

    const __nv_bfloat16* x_row = X + (uint64_t)t * cols;
    const uint8_t* w_row       = W + (uint64_t)row * cols;
    const uint32_t n_blocks    = cols >> 5; /* block-32 */
    const uint8_t* s_row       = W_scale + (uint64_t)row * n_blocks;

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
        const float sc = ue8m0_to_f32(s_row[blk]);
        const uint32_t c = (blk << 5) + lane;
        const float xv = __bfloat162float(x_row[c]);
        const float wv = m5_e4m3_to_f32(w_row[c]) * sc;
        acc += xv * wv;
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        const uint64_t out_idx = (uint64_t)t * rows + row;
        if (accumulate) acc += __bfloat162float(Y[out_idx]);
        Y[out_idx] = __float2bfloat16_rn(acc);
    }
}

__global__ void k_linear_nvfp4(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    __nv_bfloat16* __restrict__ Y,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t t       = blockIdx.y;
    if (row >= rows || t >= T) return;

    const __nv_bfloat16* x_row = X + (uint64_t)t * cols;
    const uint8_t* w_row       = W_packed + (uint64_t)row * (cols >> 1);
    const uint32_t n_blocks16  = cols >> 4;
    const uint8_t* s_row       = W_scale + (uint64_t)row * n_blocks16;

    /* Each lane processes 2 elements (1 packed FP4 byte) across pairs of block-16 groups (64 cols/iter). */
    float acc = 0.0f;
    const uint32_t half_cols = cols >> 1;
    for (uint32_t hi = lane; hi < half_cols; hi += 32u) {
        const uint32_t blk = hi >> 3; /* 8 packed bytes = 16 elements */
        const float sc = m5_e4m3_to_f32(s_row[blk]) * scale2;
        const float2 w2 = m5_fp4x2_to_f32x2(w_row[hi]);
        const uint32_t c = hi << 1;
        acc += __bfloat162float(x_row[c])      * (w2.x * sc);
        acc += __bfloat162float(x_row[c + 1u]) * (w2.y * sc);
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        const uint64_t out_idx = (uint64_t)t * rows + row;
        if (accumulate) acc += __bfloat162float(Y[out_idx]);
        Y[out_idx] = __float2bfloat16_rn(acc);
    }
}

__global__ void k_linear_mxfp4(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t t       = blockIdx.y;
    if (row >= rows || t >= T) return;

    const __nv_bfloat16* x_row = X + (uint64_t)t * cols;
    const uint8_t* w_row       = W_packed + (uint64_t)row * (cols >> 1);
    const uint32_t n_blocks32  = cols >> 5;
    const uint8_t* s_row       = W_scale + (uint64_t)row * n_blocks32;

    float acc = 0.0f;
    const uint32_t half_cols = cols >> 1;
    for (uint32_t hi = lane; hi < half_cols; hi += 32u) {
        const uint32_t blk = hi >> 4; /* 16 packed bytes = 32 elements */
        const float sc = ue8m0_to_f32(s_row[blk]);
        const float2 w2 = m5_fp4x2_to_f32x2(w_row[hi]);
        const uint32_t c = hi << 1;
        acc += __bfloat162float(x_row[c])      * (w2.x * sc);
        acc += __bfloat162float(x_row[c + 1u]) * (w2.y * sc);
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        const uint64_t out_idx = (uint64_t)t * rows + row;
        if (accumulate) acc += __bfloat162float(Y[out_idx]);
        Y[out_idx] = __float2bfloat16_rn(acc);
    }
}

template <M5WeightFormat FMT>
__global__ void k_linear_fp8(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    __nv_bfloat16* __restrict__ Y,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t t       = blockIdx.y;
    if (row >= rows || t >= T) return;

    const __nv_bfloat16* x_row = X + (uint64_t)t * cols;
    const uint8_t* w_row       = W + (uint64_t)row * cols;

    float acc = 0.0f;
    if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
        for (uint32_t c = lane; c < cols; c += 32u) {
            acc += __bfloat162float(x_row[c]) * m5_e4m3_to_f32(w_row[c]);
        }
        acc *= scale_tensor;
    } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
        const float sc = scale_f32[row];
        for (uint32_t c = lane; c < cols; c += 32u) {
            acc += __bfloat162float(x_row[c]) * m5_e4m3_to_f32(w_row[c]);
        }
        acc *= sc;
    } else if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
        const uint32_t s_cols = (cols + 127u) >> 7;
        const float* s_row    = scale_f32 + (uint64_t)(row >> 7) * s_cols;
        for (uint32_t c = lane; c < cols; c += 32u) {
            const float sc = s_row[c >> 7];
            acc += __bfloat162float(x_row[c]) * (m5_e4m3_to_f32(w_row[c]) * sc);
        }
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        const uint64_t out_idx = (uint64_t)t * rows + row;
        if (accumulate) acc += __bfloat162float(Y[out_idx]);
        Y[out_idx] = __float2bfloat16_rn(acc);
    }
}

template <M5WeightFormat FMT>
__global__ void k_lm_head_fp8_fp32(
    const __nv_bfloat16* __restrict__ hidden,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    float* __restrict__ logits,
    uint32_t B, uint32_t V, uint32_t H)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t b       = blockIdx.y;
    if (row >= V || b >= B) return;

    const __nv_bfloat16* x_row = hidden + (uint64_t)b * H;
    const uint8_t* w_row       = W + (uint64_t)row * H;
    float acc = 0.0f;
    if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
        for (uint32_t c = lane; c < H; c += 32u) acc += __bfloat162float(x_row[c]) * m5_e4m3_to_f32(w_row[c]);
        acc *= scale_tensor;
    } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
        const float sc = scale_f32[row];
        for (uint32_t c = lane; c < H; c += 32u) acc += __bfloat162float(x_row[c]) * m5_e4m3_to_f32(w_row[c]);
        acc *= sc;
    } else if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
        const uint32_t s_cols = (H + 127u) >> 7;
        const float* s_row    = scale_f32 + (uint64_t)(row >> 7) * s_cols;
        for (uint32_t c = lane; c < H; c += 32u) acc += __bfloat162float(x_row[c]) * (m5_e4m3_to_f32(w_row[c]) * s_row[c >> 7]);
    }
    acc = warp_sum(acc);
    if (lane == 0u) logits[(uint64_t)b * V + row] = acc;
}

__global__ void k_dequant_fp8_to_bf16(
    const uint8_t* __restrict__ src_e4m3,
    uint32_t fmt,
    const uint8_t* __restrict__ scale_u8,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t src_rows, uint32_t src_cols,
    bool transpose)
{
    const uint32_t r = blockIdx.x;
    const uint32_t c = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= src_rows || c >= src_cols) return;
    const uint64_t idx = (uint64_t)r * src_cols + c;

    float sc = 1.0f;
    if (fmt == (uint32_t)M5_WEIGHT_MXFP8) {
        sc = ue8m0_to_f32(scale_u8[(uint64_t)r * (src_cols >> 5) + (c >> 5)]);
    } else if (fmt == (uint32_t)M5_WEIGHT_FP8_TENSOR) {
        sc = scale_tensor;
    } else if (fmt == (uint32_t)M5_WEIGHT_FP8_CHANNEL) {
        sc = scale_f32[r];
    } else if (fmt == (uint32_t)M5_WEIGHT_FP8_BLOCK128) {
        const uint32_t s_cols = (src_cols + 127u) >> 7;
        sc = scale_f32[(uint64_t)(r >> 7) * s_cols + (c >> 7)];
    }

    const __nv_bfloat16 v = __float2bfloat16_rn(m5_e4m3_to_f32(src_e4m3[idx]) * sc);
    const uint64_t dst_idx = transpose ? ((uint64_t)c * src_rows + r) : idx;
    dst_bf16[dst_idx] = v;
}

__global__ void k_transpose_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t src_rows, uint32_t src_cols)
{
    const uint32_t r = blockIdx.x;
    const uint32_t c = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= src_rows || c >= src_cols) return;
    const uint64_t idx = (uint64_t)r * src_cols + c;
    dst[(uint64_t)c * src_rows + r] = src[idx];
}

__global__ void k_compute_global_amax(
    const __nv_bfloat16* __restrict__ src,
    uint64_t N,
    float* __restrict__ out_amax)
{
    __shared__ float s_max[32];
    float local_max = 0.0f;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
    }
    local_max = warp_max(local_max);
    if ((threadIdx.x & 31u) == 0u) s_max[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = 0.0f;
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 0u; w < nw; ++w) m = fmaxf(m, s_max[w]);
        /* Atomic FP32 max for non-negative values via integer CAS */
        unsigned int* addr = reinterpret_cast<unsigned int*>(out_amax);
        unsigned int old = *addr;
        unsigned int desired = __float_as_uint(m);
        while (desired > old) {
            unsigned int prev = atomicCAS(addr, old, desired);
            if (prev == old) break;
            old = prev;
        }
    }
}

__global__ void k_finalize_nvfp4_scale2(float* __restrict__ d_scale2) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const float amax = *d_scale2;
        /* NVFP4 global scale_2 maps tensor amax into E4M3(448) * E2M1(6) = 2688 */
        *d_scale2 = (amax > 0.0f) ? (amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    }
}

__global__ void k_quantize_bf16_to_nvfp4_blocks(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_scale,
    const float* __restrict__ d_scale2,
    uint32_t rows, uint32_t cols)
{
    const uint32_t n_blocks = cols >> 4;
    const uint64_t total_blocks = (uint64_t)rows * n_blocks;
    const uint64_t bid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= total_blocks) return;

    const float scale2 = *d_scale2;
    const uint64_t base = bid << 4;
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __bfloat162float(src[base + (uint32_t)i]);
        bmax = fmaxf(bmax, fabsf(vals[i]));
    }
    const float raw_s = (scale2 > 0.0f) ? (bmax * fast_rcp_f32(6.0f * scale2)) : 0.0f;
    const uint8_t e4 = dev_float_to_e4m3_rn(raw_s);
    dst_scale[bid] = e4;
    const float eff_s = m5_e4m3_to_f32(e4) * scale2;
    const float inv_s = (eff_s > 0.0f) ? fast_rcp_f32(eff_s) : 0.0f;

    uint8_t* out_p = dst_packed + (bid << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t lo = m5_f32_to_e2m1(vals[2 * i]     * inv_s);
        const uint8_t hi = m5_f32_to_e2m1(vals[2 * i + 1] * inv_s);
        out_p[i] = (uint8_t)((hi << 4) | (lo & 0x0Fu));
    }
}

/* ============================================================================
 * 4. LM Head (FP32 Logits) & Sampler
 * ============================================================================ */

__global__ void k_lm_head_bf16_fp32(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ logits,
    uint32_t B, uint32_t V, uint32_t H)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t b       = blockIdx.y;
    if (row >= V || b >= B) return;

    const uint64_t l2_pol = l2_evict_first_policy();
    const __nv_bfloat16* x_row = hidden + (uint64_t)b * H;
    const __nv_bfloat16* w_row = W + (uint64_t)row * H;

    float acc = 0.0f;
    const uint32_t vec_cols = H >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);

    for (uint32_t vi = lane; vi < vec_cols; vi += 32u) {
        const uint4 x4 = xv[vi];
        const uint4 w4 = ld_evict_first_u4(wv + vi, l2_pol);
        const uint32_t xw[4] = {x4.x, x4.y, x4.z, x4.w};
        const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc += bf16x2_lo_f32(xw[k]) * bf16x2_lo_f32(ww[k]);
            acc += bf16x2_hi_f32(xw[k]) * bf16x2_hi_f32(ww[k]);
        }
    }
    for (uint32_t c = (vec_cols << 3) + lane; c < H; c += 32u) {
        acc += __bfloat162float(x_row[c]) * __bfloat162float(w_row[c]);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        logits[(uint64_t)b * V + row] = acc;
    }
}

__global__ void k_lm_head_mxfp8_fp32(
    const __nv_bfloat16* __restrict__ hidden,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_scale,
    float* __restrict__ logits,
    uint32_t B, uint32_t V, uint32_t H)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 4u + warp_id;
    const uint32_t b       = blockIdx.y;
    if (row >= V || b >= B) return;

    const __nv_bfloat16* x_row = hidden + (uint64_t)b * H;
    const uint8_t* w_row       = W + (uint64_t)row * H;
    const uint32_t n_blocks    = H >> 5;
    const uint8_t* s_row       = W_scale + (uint64_t)row * n_blocks;

    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
        const float sc = ue8m0_to_f32(s_row[blk]);
        const uint32_t c = (blk << 5) + lane;
        acc += __bfloat162float(x_row[c]) * (m5_e4m3_to_f32(w_row[c]) * sc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        logits[(uint64_t)b * V + row] = acc;
    }
}

__device__ __forceinline__ float philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint64_t x = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)salt * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float block_sum_f32(float v, float* s_buf) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) s_buf[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float tot = 0.0f;
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_buf[w];
        s_buf[0] = tot;
    }
    __syncthreads();
    const float res = s_buf[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint32_t block_sum_u32(uint32_t v, uint32_t* s_buf) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31u) == 0u) s_buf[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t tot = 0u;
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_buf[w];
        s_buf[0] = tot;
    }
    __syncthreads();
    const uint32_t res = s_buf[0];
    __syncthreads();
    return res;
}

struct M5FilterThresholds {
    float    max_logit;
    int32_t  argmax_idx;
    float    thr_k;
    int32_t  tie_max_idx;
    float    thr_minp;
    float    thr_p;
    float    inv_t;
    bool     use_topk;
    bool     use_presence;
    float    presence_penalty;
};

__device__ __forceinline__ float read_adj_logit(
    const float* __restrict__ row,
    const uint32_t* __restrict__ seen_mask,
    bool use_presence, float presence_penalty, uint32_t i)
{
    float v = row[i];
    if (use_presence && ((seen_mask[i >> 5] >> (i & 31u)) & 1u)) {
        v -= presence_penalty;
    }
    return v;
}

__device__ __forceinline__ bool passes_base_filter(
    const M5FilterThresholds& ft, uint32_t i, float lv)
{
    if (lv < ft.thr_minp) return false;
    if (ft.use_topk) {
        if (lv < ft.thr_k) return false;
        if (lv == ft.thr_k && (int32_t)i >= ft.tie_max_idx) return false;
    }
    return true;
}

__device__ __forceinline__ bool passes_full_filter(
    const M5FilterThresholds& ft, uint32_t i, float lv)
{
    if (!passes_base_filter(ft, i, lv)) return false;
    if (lv < ft.thr_p) return false;
    return true;
}

__device__ void compute_filter_thresholds(
    const float* __restrict__ row,
    const uint32_t* __restrict__ seen_mask,
    uint32_t V,
    const M5SamplingParams& sp,
    float* s_val,
    int32_t* s_idx,
    uint32_t* s_cnt,
    M5FilterThresholds& out)
{
    const bool use_presence = (seen_mask != nullptr && sp.presence_penalty != 0.0f);
    out.use_presence     = use_presence;
    out.presence_penalty = sp.presence_penalty;
    out.use_topk         = (sp.top_k > 1u && sp.top_k < V);
    out.thr_k            = -FLT_MAX;
    out.tie_max_idx      = (int32_t)V;
    out.thr_minp         = -FLT_MAX;
    out.thr_p            = -FLT_MAX;
    out.inv_t            = (sp.temperature > 0.0f) ? fast_rcp_f32(sp.temperature) : 0.0f;

    /* Pass 1: exact max, min, and argmax of presence-adjusted logits. */
    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    float   min_v  = FLT_MAX;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = read_adj_logit(row, seen_mask, use_presence, sp.presence_penalty, i);
        if (v > best_v || (v == best_v && (int32_t)i < best_i)) {
            best_v = v;
            best_i = (int32_t)i;
        }
        if (v < min_v) min_v = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
        const float om = __shfl_xor_sync(0xffffffffu, min_v, off);
        if (om < min_v) min_v = om;
    }
    if ((threadIdx.x & 31u) == 0u) {
        s_val[threadIdx.x >> 5]       = best_v;
        s_idx[threadIdx.x >> 5]       = best_i;
        s_val[16u + (threadIdx.x >> 5)] = min_v;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float   mv  = s_val[0];
        int32_t mi  = s_idx[0];
        float   mnv = s_val[16];
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 1u; w < nw; ++w) {
            if (s_val[w] > mv || (s_val[w] == mv && s_idx[w] < mi)) {
                mv = s_val[w];
                mi = s_idx[w];
            }
            if (s_val[16u + w] < mnv) mnv = s_val[16u + w];
        }
        s_val[0]  = mv;
        s_idx[0]  = mi;
        s_val[16] = mnv;
    }
    __syncthreads();

    out.max_logit  = s_val[0];
    out.argmax_idx = s_idx[0];
    const float min_logit = s_val[16];
    __syncthreads();

    if (sp.temperature <= 0.0f || sp.top_k == 1u) {
        return;
    }

    if (sp.min_p > 0.0f) {
        out.thr_minp = out.max_logit + sp.temperature * logf(sp.min_p);
    }

    /* Step A: Exact top-k threshold + deterministic index tie-breaking. */
    if (out.use_topk) {
        float lo = min_logit;
        float hi = out.max_logit;
        for (int it = 0; it < 28; ++it) {
            const float mid = lo + 0.5f * (hi - lo);
            uint32_t local_cnt = 0u;
            for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                if (read_adj_logit(row, seen_mask, use_presence, sp.presence_penalty, i) >= mid) {
                    ++local_cnt;
                }
            }
            const uint32_t cnt = block_sum_u32(local_cnt, s_cnt);
            if (cnt >= sp.top_k) lo = mid;
            else                 hi = mid;
        }
        out.thr_k = lo;

        uint32_t local_strict = 0u, local_ge = 0u;
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            const float lv = read_adj_logit(row, seen_mask, use_presence, sp.presence_penalty, i);
            if (lv > out.thr_k)  ++local_strict;
            if (lv >= out.thr_k) ++local_ge;
        }
        const uint32_t cnt_strict = block_sum_u32(local_strict, s_cnt);
        const uint32_t cnt_ge     = block_sum_u32(local_ge, s_cnt);
        if (cnt_strict >= sp.top_k) {
            out.thr_k = hi;
            out.tie_max_idx = (int32_t)V;
        } else if (cnt_ge > sp.top_k) {
            const uint32_t need = sp.top_k - cnt_strict;
            uint32_t ilo = 0u, ihi = V;
            for (int it = 0; it < 20 && ilo < ihi; ++it) {
                const uint32_t imid = ilo + ((ihi - ilo) >> 1);
                uint32_t leq = 0u;
                for (uint32_t i = threadIdx.x; i < imid; i += blockDim.x) {
                    if (read_adj_logit(row, seen_mask, use_presence, sp.presence_penalty, i) == out.thr_k) {
                        ++leq;
                    }
                }
                const uint32_t ceq = block_sum_u32(leq, s_cnt);
                if (ceq >= need) ihi = imid;
                else             ilo = imid + 1u;
            }
            out.tie_max_idx = (int32_t)ihi;
        }
    }

    /* Step B: Exact top-p (nucleus) threshold over base-filtered distribution. */
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float local_z = 0.0f;
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            const float lv = read_adj_logit(row, seen_mask, use_presence, sp.presence_penalty, i);
            if (passes_base_filter(out, i, lv)) {
                local_z += __expf((lv - out.max_logit) * out.inv_t);
            }
        }
        const float Z = block_sum_f32(local_z, s_val);
        const float target = sp.top_p * Z;

        float lo = fmaxf(min_logit, fmaxf(out.thr_minp, out.thr_k));
        float hi = out.max_logit;
        for (int it = 0; it < 28; ++it) {
            const float mid = lo + 0.5f * (hi - lo);
            float local_m = 0.0f;
            for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                const float lv = read_adj_logit(row, seen_mask, use_presence, sp.presence_penalty, i);
                if (lv >= mid && passes_base_filter(out, i, lv)) {
                    local_m += __expf((lv - out.max_logit) * out.inv_t);
                }
            }
            const float mass = block_sum_f32(local_m, s_val);
            if (mass >= target) lo = mid;
            else                hi = mid;
        }
        out.thr_p = fminf(lo, out.max_logit);
    }
}

__global__ void k_sample_tokens(
    const float* __restrict__ logits_fp32,
    uint32_t B, uint32_t V,
    const M5SamplingParams* __restrict__ d_params,
    int32_t* __restrict__ d_out_tokens,
    uint32_t* __restrict__ d_seen_masks,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t mask_words)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    const float* row = logits_fp32 + (uint64_t)b * V;
    const M5SamplingParams sp = d_params ? d_params[b] : M5SamplingParams{};

    uint32_t* slot_mask = nullptr;
    if (d_seen_masks != nullptr && mask_words > 0u) {
        const uint32_t slot = d_slot_ids ? d_slot_ids[b] : b;
        slot_mask = d_seen_masks + (uint64_t)slot * mask_words;
        if (sp.presence_reset) {
            for (uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x) {
                slot_mask[w] = 0u;
            }
            __syncthreads();
        }
    }

    __shared__ float    s_val[32];
    __shared__ int32_t  s_idx[32];
    __shared__ uint32_t s_cnt[32];

    M5FilterThresholds ft{};
    compute_filter_thresholds(row, slot_mask, V, sp, s_val, s_idx, s_cnt, ft);

    int32_t chosen = ft.argmax_idx;
    if (sp.temperature > 0.0f && sp.top_k != 1u) {
        float   g_best = -FLT_MAX;
        int32_t g_idx  = ft.argmax_idx;
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            const float lv = read_adj_logit(row, slot_mask, ft.use_presence, ft.presence_penalty, i);
            if (!passes_full_filter(ft, i, lv)) continue;
            const float u = fmaxf(philox_u01(sp.seed, sp.counter, i + b * 2654435761u), 1e-7f);
            const float g = (lv - ft.max_logit) * ft.inv_t - __logf(-__logf(u));
            if (g > g_best) {
                g_best = g;
                g_idx  = (int32_t)i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, g_best, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, g_idx, off);
            if (ov > g_best) { g_best = ov; g_idx = oi; }
        }
        if ((threadIdx.x & 31u) == 0u) {
            s_val[threadIdx.x >> 5] = g_best;
            s_idx[threadIdx.x >> 5] = g_idx;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float   mv = s_val[0];
            int32_t mi = s_idx[0];
            const uint32_t nw = blockDim.x >> 5;
            for (uint32_t w = 1u; w < nw; ++w) {
                if (s_val[w] > mv) { mv = s_val[w]; mi = s_idx[w]; }
            }
            chosen = mi;
        }
    }

    if (threadIdx.x == 0u) {
        d_out_tokens[b] = chosen;
        if (slot_mask != nullptr && chosen >= 0 && (uint32_t)chosen < V) {
            slot_mask[(uint32_t)chosen >> 5] |= (1u << ((uint32_t)chosen & 31u));
        }
    }
}

__global__ void k_compute_filtered_probs(
    const float* __restrict__ logits_fp32,
    uint32_t V,
    const M5SamplingParams* __restrict__ d_param,
    const uint32_t* __restrict__ d_seen_mask,
    float* __restrict__ d_probs_out)
{
    const M5SamplingParams sp = d_param ? d_param[0] : M5SamplingParams{};

    __shared__ float    s_val[32];
    __shared__ int32_t  s_idx[32];
    __shared__ uint32_t s_cnt[32];

    M5FilterThresholds ft{};
    compute_filter_thresholds(logits_fp32, d_seen_mask, V, sp, s_val, s_idx, s_cnt, ft);

    if (sp.temperature <= 0.0f || sp.top_k == 1u) {
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            d_probs_out[i] = ((int32_t)i == ft.argmax_idx) ? 1.0f : 0.0f;
        }
        return;
    }

    float local_z = 0.0f;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float lv = read_adj_logit(logits_fp32, d_seen_mask, ft.use_presence, ft.presence_penalty, i);
        float w = 0.0f;
        if (passes_full_filter(ft, i, lv)) {
            w = __expf((lv - ft.max_logit) * ft.inv_t);
            local_z += w;
        }
        d_probs_out[i] = w;
    }
    const float Z = block_sum_f32(local_z, s_val);
    const float inv_z = (Z > 0.0f) ? fast_rcp_f32(Z) : 0.0f;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        if (inv_z > 0.0f) d_probs_out[i] *= inv_z;
        else              d_probs_out[i] = ((int32_t)i == ft.argmax_idx) ? 1.0f : 0.0f;
    }
}

/* Exact inverse-CDF categorical sample from probs_fp32[V] in 1 CTA (256 threads). */
__global__ void k_sample_from_probs(
    const float* __restrict__ probs_fp32,
    uint32_t V,
    uint64_t seed, uint64_t counter, uint32_t salt,
    uint32_t* __restrict__ d_seen_mask,
    int32_t* __restrict__ d_out_tok)
{
    __shared__ float s_part[256];
    __shared__ float s_pref[256];

    const uint32_t tid   = threadIdx.x;
    const uint32_t chunk = (V + blockDim.x - 1u) / blockDim.x;
    const uint32_t beg   = tid * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;

    float local_sum = 0.0f;
    for (uint32_t i = beg; i < end; ++i) {
        local_sum += fmaxf(probs_fp32[i], 0.0f);
    }
    s_part[tid] = local_sum;
    __syncthreads();

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < blockDim.x; ++t) {
            s_pref[t] = acc;
            acc += s_part[t];
        }
        s_part[0] = acc; /* total mass */
    }
    __syncthreads();

    const float total = s_part[0];
    if (total <= 0.0f) {
        if (tid == 0u) *d_out_tok = 0;
        return;
    }

    const float target = philox_u01(seed, counter, salt) * total;
    const float my_lo  = s_pref[tid];
    const float my_hi  = my_lo + ((tid + 1u < blockDim.x) ? (s_pref[tid + 1u] - my_lo) : (total - my_lo));

    /* Find the unique thread whose interval [my_lo, my_hi) contains target (or last positive bucket). */
    __shared__ int32_t s_chosen;
    if (tid == 0u) s_chosen = -1;
    __syncthreads();

    if (target >= my_lo && (target < my_hi || tid + 1u == blockDim.x) && beg < end) {
        float c = my_lo;
        int32_t pick = (int32_t)(end - 1u);
        for (uint32_t i = beg; i < end; ++i) {
            const float p = fmaxf(probs_fp32[i], 0.0f);
            if (p <= 0.0f) continue;
            c += p;
            pick = (int32_t)i;
            if (c >= target) break;
        }
        atomicCAS(&s_chosen, -1, pick);
    }
    __syncthreads();

    if (tid == 0u) {
        int32_t tok = s_chosen;
        if (tok < 0) {
            /* Floating-point rounding fallback: pick last positive token. */
            tok = 0;
            for (int32_t i = (int32_t)V - 1; i >= 0; --i) {
                if (probs_fp32[i] > 0.0f) { tok = i; break; }
            }
        }
        *d_out_tok = tok;
        if (d_seen_mask != nullptr && tok >= 0 && (uint32_t)tok < V) {
            d_seen_mask[(uint32_t)tok >> 5] |= (1u << ((uint32_t)tok & 31u));
        }
    }
}

__global__ void k_spec_residual_probs(
    const float* __restrict__ p_probs,
    const float* __restrict__ q_probs,
    uint32_t V,
    float* __restrict__ d_res_probs,
    float* __restrict__ d_res_sum)
{
    __shared__ float s_buf[32];
    float local_sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float r = fmaxf(0.0f, p_probs[i] - q_probs[i]);
        d_res_probs[i] = r;
        local_sum += r;
    }
    const float tot = block_sum_f32(local_sum, s_buf);
    if (threadIdx.x == 0u) d_res_sum[0] = tot;
}

__global__ void k_mark_seen_token(uint32_t* __restrict__ d_seen_mask, uint32_t V, int32_t tok_id) {
    if (d_seen_mask != nullptr && tok_id >= 0 && (uint32_t)tok_id < V) {
        d_seen_mask[(uint32_t)tok_id >> 5] |= (1u << ((uint32_t)tok_id & 31u));
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_embed_to_wide_streams(
    const __nv_bfloat16* embed_table,
    const int32_t* token_ids,
    void* streams_out,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    dim3 block(256u);
    dim3 grid((H + 255u) / 256u, T);
    k_embed_to_wide_streams<<<grid, block, 0, stream>>>(
        embed_table, token_ids, streams_out, T, R, H, residual_fp32);
}

void launch_scatter_vision_to_streams(
    const __nv_bfloat16* vision_embeds,
    void* streams,
    uint32_t dst_tok_offset,
    uint32_t n_vis, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (n_vis == 0u) return;
    dim3 block(256u);
    dim3 grid((H + 255u) / 256u, n_vis);
    k_scatter_vision_to_streams<<<grid, block, 0, stream>>>(
        vision_embeds, streams, dst_tok_offset, n_vis, R, H, residual_fp32);
}

void launch_wide_read_rmsnorm(
    const void* streams,
    const float* read_logit,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    k_wide_read_rmsnorm<<<T, 256u, 0, stream>>>(
        streams, read_logit, norm_w, out, T, R, H, eps, residual_fp32);
}

void launch_wide_write(
    void* streams,
    const __nv_bfloat16* update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    dim3 block(256u);
    dim3 grid((H + 255u) / 256u, T);
    k_wide_write<<<grid, block, 0, stream>>>(
        streams, update, write_logit, retention_logit, max_forget, T, R, H, residual_fp32);
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    uint32_t T, uint32_t D, float eps,
    cudaStream_t stream)
{
    if (T == 0u) return;
    k_rmsnorm_bf16<<<T, 256u, 0, stream>>>(x, w, out, T, D, eps);
}

void launch_layernorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    uint32_t T, uint32_t D, float eps,
    cudaStream_t stream)
{
    if (T == 0u) return;
    k_layernorm_bf16<<<T, 256u, 0, stream>>>(x, w, b, out, T, D, eps);
}

void launch_add_bf16(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    uint32_t N,
    cudaStream_t stream)
{
    if (N == 0u) return;
    k_add_bf16<<<(N + 255u) / 256u, 256u, 0, stream>>>(dst, src, N);
}

void launch_mtp_enorm_hnorm_concat(
    const __nv_bfloat16* e_in,
    const __nv_bfloat16* h_in,
    const __nv_bfloat16* enorm_w,
    const __nv_bfloat16* hnorm_w,
    __nv_bfloat16* out_2h,
    uint32_t T, uint32_t H, float eps,
    cudaStream_t stream)
{
    if (T == 0u) return;
    k_mtp_enorm_hnorm_concat<<<T, 256u, 0, stream>>>(
        e_in, h_in, enorm_w, hnorm_w, out_2h, T, H, eps);
}

void launch_clamped_relu2_inplace(
    __nv_bfloat16* x,
    uint32_t N,
    float clamp_val,
    cudaStream_t stream)
{
    if (N == 0u) return;
    k_clamped_relu2_inplace<<<(N + 255u) / 256u, 256u, 0, stream>>>(x, N, clamp_val);
}

void launch_linear_bf16(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    cudaStream_t stream)
{
    if (T == 0u || W.rows == 0u || W.cols == 0u) return;
    dim3 block(128u); /* 4 warps = 4 output rows per CTA */
    dim3 grid((W.rows + 3u) / 4u, T);
    switch (W.format) {
        case M5_WEIGHT_BF16:
            k_linear_bf16<<<grid, block, 0, stream>>>(
                X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y, T, W.rows, W.cols, accumulate);
            break;
        case M5_WEIGHT_MXFP8:
            k_linear_mxfp8<<<grid, block, 0, stream>>>(
                X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y, T, W.rows, W.cols, accumulate);
            break;
        case M5_WEIGHT_NVFP4:
            k_linear_nvfp4<<<grid, block, 0, stream>>>(
                X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, Y, T, W.rows, W.cols, accumulate);
            break;
        case M5_WEIGHT_MXFP4:
            k_linear_mxfp4<<<grid, block, 0, stream>>>(
                X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y, T, W.rows, W.cols, accumulate);
            break;
        case M5_WEIGHT_FP8_TENSOR:
            k_linear_fp8<M5_WEIGHT_FP8_TENSOR><<<grid, block, 0, stream>>>(
                X, reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2, Y, T, W.rows, W.cols, accumulate);
            break;
        case M5_WEIGHT_FP8_CHANNEL:
            k_linear_fp8<M5_WEIGHT_FP8_CHANNEL><<<grid, block, 0, stream>>>(
                X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y, T, W.rows, W.cols, accumulate);
            break;
        case M5_WEIGHT_FP8_BLOCK128:
            k_linear_fp8<M5_WEIGHT_FP8_BLOCK128><<<grid, block, 0, stream>>>(
                X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y, T, W.rows, W.cols, accumulate);
            break;
    }
}

void launch_dequant_fp8_to_bf16(
    const uint8_t* src_e4m3,
    M5WeightFormat fmt,
    const uint8_t* scale_u8,
    const float* scale_f32,
    float scale_tensor,
    __nv_bfloat16* dst_bf16,
    uint32_t src_rows, uint32_t src_cols,
    bool transpose,
    cudaStream_t stream)
{
    const uint64_t total = (uint64_t)src_rows * src_cols;
    if (total == 0ull) return;
    dim3 grid(src_rows, (src_cols + 255u) / 256u);
    k_dequant_fp8_to_bf16<<<grid, 256u, 0, stream>>>(
        src_e4m3, (uint32_t)fmt, scale_u8, scale_f32, scale_tensor, dst_bf16,
        src_rows, src_cols, transpose);
}

void launch_transpose_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    uint32_t src_rows, uint32_t src_cols,
    cudaStream_t stream)
{
    const uint64_t total = (uint64_t)src_rows * src_cols;
    if (total == 0ull) return;
    dim3 grid(src_rows, (src_cols + 255u) / 256u);
    k_transpose_bf16<<<grid, 256u, 0, stream>>>(
        src, dst, src_rows, src_cols);
}

void launch_quantize_bf16_to_nvfp4(
    const __nv_bfloat16* src,
    uint8_t* dst_packed,
    uint8_t* dst_scale,
    float* dst_scale2,
    uint32_t rows, uint32_t cols,
    cudaStream_t stream)
{
    const uint64_t N = (uint64_t)rows * cols;
    if (N == 0u) return;
    cudaMemsetAsync(dst_scale2, 0, sizeof(float), stream);
    const uint32_t blocks = (uint32_t)((N + 1023ull) / 1024ull);
    k_compute_global_amax<<<blocks < 256u ? blocks : 256u, 256u, 0, stream>>>(src, N, dst_scale2);
    k_finalize_nvfp4_scale2<<<1u, 1u, 0, stream>>>(dst_scale2);
    const uint64_t total_b16 = N >> 4;
    k_quantize_bf16_to_nvfp4_blocks<<<(uint32_t)((total_b16 + 255ull) / 256ull), 256u, 0, stream>>>(
        src, dst_packed, dst_scale, dst_scale2, rows, cols);
}

void launch_lm_head_fp32(
    const __nv_bfloat16* hidden,
    const M5LinearWeight& lm_head,
    float* logits_fp32,
    uint32_t B,
    cudaStream_t stream)
{
    if (B == 0u || lm_head.rows == 0u) return;
    dim3 block(128u);
    dim3 grid((lm_head.rows + 3u) / 4u, B);
    if (lm_head.format == M5_WEIGHT_MXFP8) {
        k_lm_head_mxfp8_fp32<<<grid, block, 0, stream>>>(
            hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale,
            logits_fp32, B, lm_head.rows, lm_head.cols);
    } else if (lm_head.format == M5_WEIGHT_FP8_TENSOR) {
        k_lm_head_fp8_fp32<M5_WEIGHT_FP8_TENSOR><<<grid, block, 0, stream>>>(
            hidden, reinterpret_cast<const uint8_t*>(lm_head.data), nullptr, lm_head.scale2,
            logits_fp32, B, lm_head.rows, lm_head.cols);
    } else if (lm_head.format == M5_WEIGHT_FP8_CHANNEL) {
        k_lm_head_fp8_fp32<M5_WEIGHT_FP8_CHANNEL><<<grid, block, 0, stream>>>(
            hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale_f32, 1.0f,
            logits_fp32, B, lm_head.rows, lm_head.cols);
    } else if (lm_head.format == M5_WEIGHT_FP8_BLOCK128) {
        k_lm_head_fp8_fp32<M5_WEIGHT_FP8_BLOCK128><<<grid, block, 0, stream>>>(
            hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale_f32, 1.0f,
            logits_fp32, B, lm_head.rows, lm_head.cols);
    } else {
        k_lm_head_bf16_fp32<<<grid, block, 0, stream>>>(
            hidden, reinterpret_cast<const __nv_bfloat16*>(lm_head.data),
            logits_fp32, B, lm_head.rows, lm_head.cols);
    }
}

void launch_sample_tokens(
    const float* logits_fp32,
    uint32_t B, uint32_t V,
    const M5SamplingParams* d_params,
    int32_t* d_out_tokens,
    cudaStream_t stream,
    uint32_t* d_seen_masks,
    const uint32_t* d_slot_ids,
    uint32_t mask_words)
{
    if (B == 0u || V == 0u) return;
    k_sample_tokens<<<B, 256u, 0, stream>>>(
        logits_fp32, B, V, d_params, d_out_tokens, d_seen_masks, d_slot_ids, mask_words);
}

void launch_compute_filtered_probs(
    const float* logits_fp32,
    uint32_t V,
    const M5SamplingParams* d_param,
    const uint32_t* d_seen_mask,
    float* d_probs_out,
    cudaStream_t stream)
{
    if (V == 0u) return;
    k_compute_filtered_probs<<<1u, 256u, 0, stream>>>(logits_fp32, V, d_param, d_seen_mask, d_probs_out);
}

void launch_sample_from_probs(
    const float* probs_fp32,
    uint32_t V,
    uint64_t seed, uint64_t counter, uint32_t salt,
    uint32_t* d_seen_mask,
    int32_t* d_out_tok,
    cudaStream_t stream)
{
    if (V == 0u) return;
    k_sample_from_probs<<<1u, 256u, 0, stream>>>(
        probs_fp32, V, seed, counter, salt, d_seen_mask, d_out_tok);
}

void launch_spec_residual_probs(
    const float* p_probs,
    const float* q_probs,
    uint32_t V,
    float* d_res_probs,
    float* d_res_sum,
    cudaStream_t stream)
{
    if (V == 0u) return;
    k_spec_residual_probs<<<1u, 256u, 0, stream>>>(p_probs, q_probs, V, d_res_probs, d_res_sum);
}

void launch_mark_seen_token(
    uint32_t* d_seen_mask,
    uint32_t V,
    int32_t tok_id,
    cudaStream_t stream)
{
    if (!d_seen_mask || V == 0u) return;
    k_mark_seen_token<<<1u, 1u, 0, stream>>>(d_seen_mask, V, tok_id);
}

} /* namespace m5 */
} /* namespace sparkles */
