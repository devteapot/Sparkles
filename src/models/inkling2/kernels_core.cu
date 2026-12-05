/*
 * Bespoke SM121 Core CUDA Kernels for thinkingmachines/Inkling-2-Mini:
 *   - embed_norm, BlockAttentionResidual, MessageGate, RMSNorm
 *   - Vectorized 128-bit BF16 GEMV
 *   - Static & Dynamic ShortConvolution (k=4, exact tap orders & scales)
 *   - Q/K/V/Rel L2Clip + LogScale + UnweightedRMSNorm + KV Store
 *   - Relative Position Bias + Sliding (W=1024) & Full Paged Attention with Per-Token Sinks
 *   - Softcap & Argmax
 */

#include "inkling2_common.cuh"
#include "inkling2_kernels.h"

namespace sparkles {
namespace ink2 {

/* ============================================================================
 * 1. Embedding + Embed RMSNorm
 * ============================================================================ */
__global__ void k_embed_norm(const int32_t* __restrict__ tokens,
                             const __nv_bfloat16* __restrict__ embed,
                             const __nv_bfloat16* __restrict__ w,
                             __nv_bfloat16* __restrict__ out,
                             uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    int32_t tok = tokens[m];
    if (tok < 0 || (uint32_t)tok >= INK2_VOCAB_EMBED) tok = 0;

    const __nv_bfloat16* row = embed + (size_t)tok * INK2_H;
    __nv_bfloat16* dst = out + (size_t)m * INK2_H;

    __shared__ float smem[8];
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < INK2_H; i += blockDim.x) {
        float v = bf16_to_f32(row[i]);
        sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(sq, smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    for (uint32_t i = threadIdx.x; i < INK2_H; i += blockDim.x) {
        float v = bf16_to_f32(row[i]) * inv_rms * bf16_to_f32(w[i]);
        dst[i] = f32_to_bf16(v);
    }
}

void launch_embed_norm(const int32_t* d_tokens,
                       const __nv_bfloat16* d_embed,
                       const __nv_bfloat16* d_embed_norm_w,
                       __nv_bfloat16* d_out,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    k_embed_norm<<<M, 256, 0, stream>>>(d_tokens, d_embed, d_embed_norm_w, d_out, M);
}

/* ============================================================================
 * 2. 1-Pass Register-Cached BlockAttentionResidual & Fused RMSNorm Variants
 *    576 threads (18 warps) -> EXACTLY 4 elements/thread for H=2304!
 *    Reads each of the S<=5 states ONCE into registers -> zero global re-reads!
 * ============================================================================ */
struct BlockPtrList {
    const __nv_bfloat16* ptr[4];
};

__device__ __forceinline__ float block_sum_576(float v, float* smem18) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) smem18[threadIdx.x >> 5] = v;
    __syncthreads();
    float tot = 0.0f;
    if (threadIdx.x < 18u) tot = smem18[threadIdx.x];
    if (threadIdx.x < 32u) {
        tot = warp_sum(tot);
        if (threadIdx.x == 0u) smem18[0] = tot;
    }
    __syncthreads();
    const float res = smem18[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float4 load_bf16x4_f32(const __nv_bfloat16* p) {
    const uint2 u = *(const uint2*)p;
    return make_float4(bf16x2_lo_f32(u.x), bf16x2_hi_f32(u.x),
                       bf16x2_lo_f32(u.y), bf16x2_hi_f32(u.y));
}

__device__ __forceinline__ float dot4(const float4& a, const float4& b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__global__ void __launch_bounds__(576) k_block_attn_res(BlockPtrList bptrs,
                                                        uint32_t num_blocks,
                                                        const float* __restrict__ partial_f32,
                                                        const __nv_bfloat16* __restrict__ partial_bf16,
                                                        const float* __restrict__ queries,
                                                        uint32_t num_q,
                                                        float* __restrict__ out,
                                                        uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t off4 = tid * 4u;
    const uint32_t S = num_blocks + 1u;

    __shared__ float smem[18];
    __shared__ float inv_rms[5];
    __shared__ float weights[4][5];

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0 = (num_blocks > 0u) ? load_bf16x4_f32(bptrs.ptr[0] + (size_t)m * INK2_H + off4) : z4;
    float4 v1 = (num_blocks > 1u) ? load_bf16x4_f32(bptrs.ptr[1] + (size_t)m * INK2_H + off4) : z4;
    float4 v2 = (num_blocks > 2u) ? load_bf16x4_f32(bptrs.ptr[2] + (size_t)m * INK2_H + off4) : z4;
    float4 v3 = (num_blocks > 3u) ? load_bf16x4_f32(bptrs.ptr[3] + (size_t)m * INK2_H + off4) : z4;
    float4 vp = (partial_f32 != nullptr)
                    ? *(const float4*)(partial_f32 + (size_t)m * INK2_H + off4)
                    : load_bf16x4_f32(partial_bf16 + (size_t)m * INK2_H + off4);

    if (num_blocks > 0u) {
        float ss = block_sum_576(dot4(v0, v0), smem);
        if (tid == 0u) inv_rms[0] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    }
    if (num_blocks > 1u) {
        float ss = block_sum_576(dot4(v1, v1), smem);
        if (tid == 0u) inv_rms[1] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    }
    if (num_blocks > 2u) {
        float ss = block_sum_576(dot4(v2, v2), smem);
        if (tid == 0u) inv_rms[2] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    }
    if (num_blocks > 3u) {
        float ss = block_sum_576(dot4(v3, v3), smem);
        if (tid == 0u) inv_rms[3] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    }
    {
        float ss = block_sum_576(dot4(vp, vp), smem);
        if (tid == 0u) inv_rms[num_blocks] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    }
    __syncthreads();

    for (uint32_t q = 0u; q < num_q; ++q) {
        const float4 qv = *(const float4*)(queries + (size_t)q * INK2_H + off4);
        if (num_blocks > 0u) {
            float d = block_sum_576(dot4(qv, v0), smem);
            if (tid == 0u) weights[q][0] = d * inv_rms[0] * INK2_INV_SQRT_H;
        }
        if (num_blocks > 1u) {
            float d = block_sum_576(dot4(qv, v1), smem);
            if (tid == 0u) weights[q][1] = d * inv_rms[1] * INK2_INV_SQRT_H;
        }
        if (num_blocks > 2u) {
            float d = block_sum_576(dot4(qv, v2), smem);
            if (tid == 0u) weights[q][2] = d * inv_rms[2] * INK2_INV_SQRT_H;
        }
        if (num_blocks > 3u) {
            float d = block_sum_576(dot4(qv, v3), smem);
            if (tid == 0u) weights[q][3] = d * inv_rms[3] * INK2_INV_SQRT_H;
        }
        {
            float d = block_sum_576(dot4(qv, vp), smem);
            if (tid == 0u) weights[q][num_blocks] = d * inv_rms[num_blocks] * INK2_INV_SQRT_H;
        }
        __syncthreads();
        if (tid == 0u) {
            float mx = weights[q][0];
            for (uint32_t s = 1u; s < S; ++s) mx = fmaxf(mx, weights[q][s]);
            float denom = 0.0f;
            for (uint32_t s = 0u; s < S; ++s) {
                float e = expf(weights[q][s] - mx);
                weights[q][s] = e;
                denom += e;
            }
            const float inv_d = 1.0f / denom;
            for (uint32_t s = 0u; s < S; ++s) weights[q][s] *= inv_d * inv_rms[s];
        }
        __syncthreads();

        const float wp = weights[q][num_blocks];
        float4 acc = make_float4(wp * vp.x, wp * vp.y, wp * vp.z, wp * vp.w);
        if (num_blocks > 0u) { const float w = weights[q][0]; acc = make_float4(fmaf(w, v0.x, acc.x), fmaf(w, v0.y, acc.y), fmaf(w, v0.z, acc.z), fmaf(w, v0.w, acc.w)); }
        if (num_blocks > 1u) { const float w = weights[q][1]; acc = make_float4(fmaf(w, v1.x, acc.x), fmaf(w, v1.y, acc.y), fmaf(w, v1.z, acc.z), fmaf(w, v1.w, acc.w)); }
        if (num_blocks > 2u) { const float w = weights[q][2]; acc = make_float4(fmaf(w, v2.x, acc.x), fmaf(w, v2.y, acc.y), fmaf(w, v2.z, acc.z), fmaf(w, v2.w, acc.w)); }
        if (num_blocks > 3u) { const float w = weights[q][3]; acc = make_float4(fmaf(w, v3.x, acc.x), fmaf(w, v3.y, acc.y), fmaf(w, v3.z, acc.z), fmaf(w, v3.w, acc.w)); }
        *(float4*)(out + ((size_t)q * M + m) * INK2_H + off4) = acc;
    }
}

void launch_block_attn_res(const __nv_bfloat16* const* h_block_ptrs,
                           uint32_t num_blocks,
                           const float* d_partial_f32,
                           const __nv_bfloat16* d_partial_bf16,
                           const float* d_queries,
                           uint32_t num_q,
                           float* d_out,
                           uint32_t M,
                           cudaStream_t stream) {
    if (M == 0u || num_q == 0u) return;
    BlockPtrList list{};
    for (uint32_t i = 0u; i < num_blocks && i < 4u; ++i) list.ptr[i] = h_block_ptrs[i];
    k_block_attn_res<<<M, 576, 0, stream>>>(
        list, num_blocks, d_partial_f32, d_partial_bf16, d_queries, num_q, d_out, M);
}

/* Fused 1-query BlockAttentionResidual + RMSNorm -> BF16 */
__global__ void __launch_bounds__(576) k_block_attn_res_rmsnorm(BlockPtrList bptrs,
                                                                uint32_t num_blocks,
                                                                const float* __restrict__ partial_f32,
                                                                const __nv_bfloat16* __restrict__ partial_bf16,
                                                                const float* __restrict__ query,
                                                                const __nv_bfloat16* __restrict__ norm_w,
                                                                __nv_bfloat16* __restrict__ out,
                                                                uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t off4 = tid * 4u;
    const uint32_t S = num_blocks + 1u;

    __shared__ float smem[18];
    __shared__ float inv_rms[5];
    __shared__ float weights[5];

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0 = (num_blocks > 0u) ? load_bf16x4_f32(bptrs.ptr[0] + (size_t)m * INK2_H + off4) : z4;
    float4 v1 = (num_blocks > 1u) ? load_bf16x4_f32(bptrs.ptr[1] + (size_t)m * INK2_H + off4) : z4;
    float4 v2 = (num_blocks > 2u) ? load_bf16x4_f32(bptrs.ptr[2] + (size_t)m * INK2_H + off4) : z4;
    float4 v3 = (num_blocks > 3u) ? load_bf16x4_f32(bptrs.ptr[3] + (size_t)m * INK2_H + off4) : z4;
    float4 vp = (partial_f32 != nullptr)
                    ? *(const float4*)(partial_f32 + (size_t)m * INK2_H + off4)
                    : load_bf16x4_f32(partial_bf16 + (size_t)m * INK2_H + off4);
    const float4 qv = *(const float4*)(query + off4);

    if (num_blocks > 0u) {
        float ss = block_sum_576(dot4(v0, v0), smem);
        float dp = block_sum_576(dot4(qv, v0), smem);
        if (tid == 0u) { float ir = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); inv_rms[0] = ir; weights[0] = dp * ir * INK2_INV_SQRT_H; }
    }
    if (num_blocks > 1u) {
        float ss = block_sum_576(dot4(v1, v1), smem);
        float dp = block_sum_576(dot4(qv, v1), smem);
        if (tid == 0u) { float ir = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); inv_rms[1] = ir; weights[1] = dp * ir * INK2_INV_SQRT_H; }
    }
    if (num_blocks > 2u) {
        float ss = block_sum_576(dot4(v2, v2), smem);
        float dp = block_sum_576(dot4(qv, v2), smem);
        if (tid == 0u) { float ir = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); inv_rms[2] = ir; weights[2] = dp * ir * INK2_INV_SQRT_H; }
    }
    if (num_blocks > 3u) {
        float ss = block_sum_576(dot4(v3, v3), smem);
        float dp = block_sum_576(dot4(qv, v3), smem);
        if (tid == 0u) { float ir = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); inv_rms[3] = ir; weights[3] = dp * ir * INK2_INV_SQRT_H; }
    }
    {
        float ss = block_sum_576(dot4(vp, vp), smem);
        float dp = block_sum_576(dot4(qv, vp), smem);
        if (tid == 0u) { float ir = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); inv_rms[num_blocks] = ir; weights[num_blocks] = dp * ir * INK2_INV_SQRT_H; }
    }
    __syncthreads();
    if (tid == 0u) {
        float mx = weights[0];
        for (uint32_t s = 1u; s < S; ++s) mx = fmaxf(mx, weights[s]);
        float denom = 0.0f;
        for (uint32_t s = 0u; s < S; ++s) { float e = expf(weights[s] - mx); weights[s] = e; denom += e; }
        const float inv_d = 1.0f / denom;
        for (uint32_t s = 0u; s < S; ++s) weights[s] *= inv_d * inv_rms[s];
    }
    __syncthreads();

    const float wp = weights[num_blocks];
    float4 acc = make_float4(wp * vp.x, wp * vp.y, wp * vp.z, wp * vp.w);
    if (num_blocks > 0u) { const float w = weights[0]; acc = make_float4(fmaf(w, v0.x, acc.x), fmaf(w, v0.y, acc.y), fmaf(w, v0.z, acc.z), fmaf(w, v0.w, acc.w)); }
    if (num_blocks > 1u) { const float w = weights[1]; acc = make_float4(fmaf(w, v1.x, acc.x), fmaf(w, v1.y, acc.y), fmaf(w, v1.z, acc.z), fmaf(w, v1.w, acc.w)); }
    if (num_blocks > 2u) { const float w = weights[2]; acc = make_float4(fmaf(w, v2.x, acc.x), fmaf(w, v2.y, acc.y), fmaf(w, v2.z, acc.z), fmaf(w, v2.w, acc.w)); }
    if (num_blocks > 3u) { const float w = weights[3]; acc = make_float4(fmaf(w, v3.x, acc.x), fmaf(w, v3.y, acc.y), fmaf(w, v3.z, acc.z), fmaf(w, v3.w, acc.w)); }

    const float ir_out = rsqrtf(block_sum_576(dot4(acc, acc), smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    const float4 nw = load_bf16x4_f32(norm_w + off4);
    *(uint2*)(out + (size_t)m * INK2_H + off4) = pack_bf16x4(make_float4(
        acc.x * ir_out * nw.x, acc.y * ir_out * nw.y, acc.z * ir_out * nw.z, acc.w * ir_out * nw.w));
}

void launch_block_attn_res_rmsnorm(const __nv_bfloat16* const* h_block_ptrs,
                                   uint32_t num_blocks,
                                   const float* d_partial_f32,
                                   const __nv_bfloat16* d_partial_bf16,
                                   const float* d_query,
                                   const __nv_bfloat16* d_norm_w,
                                   __nv_bfloat16* d_out,
                                   uint32_t M,
                                   cudaStream_t stream) {
    if (M == 0u) return;
    BlockPtrList list{};
    for (uint32_t i = 0u; i < num_blocks && i < 4u; ++i) list.ptr[i] = h_block_ptrs[i];
    k_block_attn_res_rmsnorm<<<M, 576, 0, stream>>>(
        list, num_blocks, d_partial_f32, d_partial_bf16, d_query, d_norm_w, d_out, M);
}

/* Fused 3-query BlockAttentionResidual + 3x RMSNorm for full layers without messages */
__global__ void __launch_bounds__(576) k_block_attn_res_3q_rmsnorm(BlockPtrList bptrs,
                                                                   uint32_t num_blocks,
                                                                   const __nv_bfloat16* __restrict__ partial_bf16,
                                                                   const float* __restrict__ queries,
                                                                   const __nv_bfloat16* __restrict__ qw,
                                                                   const __nv_bfloat16* __restrict__ kw,
                                                                   const __nv_bfloat16* __restrict__ vw,
                                                                   __nv_bfloat16* __restrict__ q_out,
                                                                   __nv_bfloat16* __restrict__ k_out,
                                                                   __nv_bfloat16* __restrict__ v_out,
                                                                   uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t off4 = tid * 4u;
    const uint32_t S = num_blocks + 1u;

    __shared__ float smem[18];
    __shared__ float inv_rms[5];
    __shared__ float weights[5];

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0 = (num_blocks > 0u) ? load_bf16x4_f32(bptrs.ptr[0] + (size_t)m * INK2_H + off4) : z4;
    float4 v1 = (num_blocks > 1u) ? load_bf16x4_f32(bptrs.ptr[1] + (size_t)m * INK2_H + off4) : z4;
    float4 v2 = (num_blocks > 2u) ? load_bf16x4_f32(bptrs.ptr[2] + (size_t)m * INK2_H + off4) : z4;
    float4 v3 = (num_blocks > 3u) ? load_bf16x4_f32(bptrs.ptr[3] + (size_t)m * INK2_H + off4) : z4;
    float4 vp = load_bf16x4_f32(partial_bf16 + (size_t)m * INK2_H + off4);

    if (num_blocks > 0u) { float ss = block_sum_576(dot4(v0, v0), smem); if (tid == 0u) inv_rms[0] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); }
    if (num_blocks > 1u) { float ss = block_sum_576(dot4(v1, v1), smem); if (tid == 0u) inv_rms[1] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); }
    if (num_blocks > 2u) { float ss = block_sum_576(dot4(v2, v2), smem); if (tid == 0u) inv_rms[2] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); }
    if (num_blocks > 3u) { float ss = block_sum_576(dot4(v3, v3), smem); if (tid == 0u) inv_rms[3] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); }
    { float ss = block_sum_576(dot4(vp, vp), smem); if (tid == 0u) inv_rms[num_blocks] = rsqrtf(ss * (1.0f / (float)INK2_H) + INK2_RMS_EPS); }
    __syncthreads();

    for (uint32_t q = 0u; q < 3u; ++q) {
        const float4 qv = *(const float4*)(queries + (size_t)q * INK2_H + off4);
        if (num_blocks > 0u) { float d = block_sum_576(dot4(qv, v0), smem); if (tid == 0u) weights[0] = d * inv_rms[0] * INK2_INV_SQRT_H; }
        if (num_blocks > 1u) { float d = block_sum_576(dot4(qv, v1), smem); if (tid == 0u) weights[1] = d * inv_rms[1] * INK2_INV_SQRT_H; }
        if (num_blocks > 2u) { float d = block_sum_576(dot4(qv, v2), smem); if (tid == 0u) weights[2] = d * inv_rms[2] * INK2_INV_SQRT_H; }
        if (num_blocks > 3u) { float d = block_sum_576(dot4(qv, v3), smem); if (tid == 0u) weights[3] = d * inv_rms[3] * INK2_INV_SQRT_H; }
        { float d = block_sum_576(dot4(qv, vp), smem); if (tid == 0u) weights[num_blocks] = d * inv_rms[num_blocks] * INK2_INV_SQRT_H; }
        __syncthreads();
        if (tid == 0u) {
            float mx = weights[0];
            for (uint32_t s = 1u; s < S; ++s) mx = fmaxf(mx, weights[s]);
            float denom = 0.0f;
            for (uint32_t s = 0u; s < S; ++s) { float e = expf(weights[s] - mx); weights[s] = e; denom += e; }
            const float inv_d = 1.0f / denom;
            for (uint32_t s = 0u; s < S; ++s) weights[s] *= inv_d * inv_rms[s];
        }
        __syncthreads();

        const float wp = weights[num_blocks];
        float4 acc = make_float4(wp * vp.x, wp * vp.y, wp * vp.z, wp * vp.w);
        if (num_blocks > 0u) { const float w = weights[0]; acc = make_float4(fmaf(w, v0.x, acc.x), fmaf(w, v0.y, acc.y), fmaf(w, v0.z, acc.z), fmaf(w, v0.w, acc.w)); }
        if (num_blocks > 1u) { const float w = weights[1]; acc = make_float4(fmaf(w, v1.x, acc.x), fmaf(w, v1.y, acc.y), fmaf(w, v1.z, acc.z), fmaf(w, v1.w, acc.w)); }
        if (num_blocks > 2u) { const float w = weights[2]; acc = make_float4(fmaf(w, v2.x, acc.x), fmaf(w, v2.y, acc.y), fmaf(w, v2.z, acc.z), fmaf(w, v2.w, acc.w)); }
        if (num_blocks > 3u) { const float w = weights[3]; acc = make_float4(fmaf(w, v3.x, acc.x), fmaf(w, v3.y, acc.y), fmaf(w, v3.z, acc.z), fmaf(w, v3.w, acc.w)); }

        const float ir_out = rsqrtf(block_sum_576(dot4(acc, acc), smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
        const __nv_bfloat16* nw_ptr = (q == 0u) ? qw : (q == 1u) ? kw : vw;
        __nv_bfloat16* dst_ptr = (q == 0u) ? q_out : (q == 1u) ? k_out : v_out;
        const float4 nw = load_bf16x4_f32(nw_ptr + off4);
        *(uint2*)(dst_ptr + (size_t)m * INK2_H + off4) = pack_bf16x4(make_float4(
            acc.x * ir_out * nw.x, acc.y * ir_out * nw.y, acc.z * ir_out * nw.z, acc.w * ir_out * nw.w));
    }
}

void launch_block_attn_res_3q_rmsnorm(const __nv_bfloat16* const* h_block_ptrs,
                                      uint32_t num_blocks,
                                      const __nv_bfloat16* d_partial_bf16,
                                      const float* d_queries,
                                      const __nv_bfloat16* d_qw,
                                      const __nv_bfloat16* d_kw,
                                      const __nv_bfloat16* d_vw,
                                      __nv_bfloat16* d_q_out,
                                      __nv_bfloat16* d_k_out,
                                      __nv_bfloat16* d_v_out,
                                      uint32_t M,
                                      cudaStream_t stream) {
    if (M == 0u) return;
    BlockPtrList list{};
    for (uint32_t i = 0u; i < num_blocks && i < 4u; ++i) list.ptr[i] = h_block_ptrs[i];
    k_block_attn_res_3q_rmsnorm<<<M, 576, 0, stream>>>(
        list, num_blocks, d_partial_bf16, d_queries, d_qw, d_kw, d_vw, d_q_out, d_k_out, d_v_out, M);
}

/* ============================================================================
 * 3. MessageGate: cat(UnweightedRMSNorm(h), UnweightedRMSNorm(m)) & gate apply
 * ============================================================================ */
__global__ void k_message_gate_prep(const float* __restrict__ h,
                                    const float* __restrict__ m_in,
                                    __nv_bfloat16* __restrict__ cat_out,
                                    uint32_t M) {
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const float* hp = h + (size_t)tok * INK2_H;
    const float* mp = m_in + (size_t)tok * INK2_H;
    __nv_bfloat16* dst = cat_out + (size_t)tok * (2u * INK2_H);

    __shared__ float smem[8];
    float sq_h = 0.0f, sq_m = 0.0f;
    for (uint32_t i = threadIdx.x; i < INK2_H; i += blockDim.x) {
        float vh = hp[i];
        float vm = mp[i];
        sq_h += vh * vh;
        sq_m += vm * vm;
    }
    const float ir_h = rsqrtf(block_sum(sq_h, smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    const float ir_m = rsqrtf(block_sum(sq_m, smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    for (uint32_t i = threadIdx.x; i < INK2_H; i += blockDim.x) {
        dst[i] = f32_to_bf16(hp[i] * ir_h);
        dst[INK2_H + i] = f32_to_bf16(mp[i] * ir_m);
    }
}

void launch_message_gate_prep(const float* d_h,
                              const float* d_m,
                              __nv_bfloat16* d_cat_normed,
                              uint32_t M,
                              cudaStream_t stream) {
    if (M == 0u) return;
    k_message_gate_prep<<<M, 256, 0, stream>>>(d_h, d_m, d_cat_normed, M);
}

__global__ void k_message_gate_apply(const float* __restrict__ h,
                                     const float* __restrict__ m_in,
                                     const float* __restrict__ z,
                                     const __nv_bfloat16* __restrict__ w_forget,
                                     const __nv_bfloat16* __restrict__ w_gain,
                                     float* __restrict__ out,
                                     uint32_t M) {
    const uint32_t tok = blockIdx.y;
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= M || row >= INK2_H) return;

    const float* zp = z + (size_t)tok * INK2_GATE_RANK;
    const __nv_bfloat16* wf = w_forget + (size_t)row * INK2_GATE_RANK;
    const __nv_bfloat16* wg = w_gain + (size_t)row * INK2_GATE_RANK;

    float df = 0.0f, dg = 0.0f;
    #pragma unroll 4
    for (uint32_t k = 0u; k < INK2_GATE_RANK; k += 8u) {
        const uint4 vf = ld_cs_u4(wf + k);
        const uint4 vg = ld_cs_u4(wg + k);
        const float4 z0 = *(const float4*)(zp + k);
        const float4 z1 = *(const float4*)(zp + k + 4u);
        df += bf16_oct_dot(vf, z0, z1);
        dg += bf16_oct_dot(vg, z0, z1);
    }
    const float fg = tanhf(df);
    const float mg = tanhf(dg);
    const size_t idx = (size_t)tok * INK2_H + row;
    out[idx] = (1.0f - fg) * h[idx] + mg * m_in[idx];
}

void launch_message_gate_apply(const float* d_h,
                               const float* d_m,
                               const float* d_z,
                               const __nv_bfloat16* d_w_forget,
                               const __nv_bfloat16* d_w_gain,
                               float* d_out,
                               uint32_t M,
                               cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid((INK2_H + 255u) / 256u, M);
    k_message_gate_apply<<<grid, 256, 0, stream>>>(d_h, d_m, d_z, d_w_forget, d_w_gain, d_out, M);
}

/* ============================================================================
 * 4. RMSNorm (plain w * x / rms(x), NOT 1+w)
 * ============================================================================ */
template <typename InT>
__global__ void k_rmsnorm(const InT* __restrict__ in,
                          const __nv_bfloat16* __restrict__ w,
                          __nv_bfloat16* __restrict__ out,
                          uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const InT* src = in + (size_t)m * INK2_H;
    __nv_bfloat16* dst = out + (size_t)m * INK2_H;

    __shared__ float smem[8];
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < INK2_H; i += blockDim.x) {
        float v = (sizeof(InT) == 4) ? (float)src[i] : bf16_to_f32((__nv_bfloat16)src[i]);
        sq += v * v;
    }
    const float ir = rsqrtf(block_sum(sq, smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    for (uint32_t i = threadIdx.x; i < INK2_H; i += blockDim.x) {
        float v = (sizeof(InT) == 4) ? (float)src[i] : bf16_to_f32((__nv_bfloat16)src[i]);
        dst[i] = f32_to_bf16(v * ir * bf16_to_f32(w[i]));
    }
}

void launch_rmsnorm_f32_to_bf16(const float* d_in,
                                const __nv_bfloat16* d_w,
                                __nv_bfloat16* d_out,
                                uint32_t M,
                                cudaStream_t stream) {
    if (M == 0u) return;
    k_rmsnorm<float><<<M, 256, 0, stream>>>(d_in, d_w, d_out, M);
}

void launch_rmsnorm_bf16_to_bf16(const __nv_bfloat16* d_in,
                                 const __nv_bfloat16* d_w,
                                 __nv_bfloat16* d_out,
                                 uint32_t M,
                                 cudaStream_t stream) {
    if (M == 0u) return;
    k_rmsnorm<__nv_bfloat16><<<M, 256, 0, stream>>>(d_in, d_w, d_out, M);
}

/* ============================================================================
 * 5. Vectorized 2-Row-Per-Warp 256-bit L2::evict_first BF16 GEMV & Fused Projections
 *    K is always a multiple of 16 (2304, 3072, 4608), 32-byte aligned rows.
 * ============================================================================ */
template <typename OutT>
__global__ void __launch_bounds__(128) k_bf16_gemv_2row(const __nv_bfloat16* __restrict__ x,
                                                        const __nv_bfloat16* __restrict__ w,
                                                        OutT* __restrict__ y,
                                                        uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t m = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < N);

    const __nv_bfloat16* xp  = x + (size_t)m * K;
    const __nv_bfloat16* wp0 = w + (size_t)r0 * K;
    const __nv_bfloat16* wp1 = has_r1 ? (wp0 + K) : wp0;
    const uint64_t pol = l2_evict_first_policy();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t k = lane * 16u; k < K; k += 512u) {
        const uint4 xv0 = *(const uint4*)(xp + k);
        const uint4 xv1 = *(const uint4*)(xp + k + 8u);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                      bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                      bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                      bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                      bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));

        uint4 w0a, w0b;
        ld_evict_first_256b_u8(wp0 + k, pol, w0a, w0b);
        acc0 += bf16_oct_dot(w0a, x0, x1) + bf16_oct_dot(w0b, x2, x3);

        if (has_r1) {
            uint4 w1a, w1b;
            ld_evict_first_256b_u8(wp1 + k, pol, w1a, w1b);
            acc1 += bf16_oct_dot(w1a, x0, x1) + bf16_oct_dot(w1b, x2, x3);
        }
    }
    acc0 = warp_sum(acc0);
    acc1 = has_r1 ? warp_sum(acc1) : 0.0f;
    if (lane == 0u) {
        if constexpr (sizeof(OutT) == 4) {
            y[(size_t)m * N + r0] = acc0;
            if (has_r1) y[(size_t)m * N + r1] = acc1;
        } else {
            y[(size_t)m * N + r0] = f32_to_bf16(acc0);
            if (has_r1) y[(size_t)m * N + r1] = f32_to_bf16(acc1);
        }
    }
}

/* Small-N 1-warp-per-CTA GEMV for N <= 128 (e.g. ctrl.down N=64, sink N=24) so all 48 SMs work */
template <typename OutT>
__global__ void __launch_bounds__(32) k_bf16_gemv_smalln(const __nv_bfloat16* __restrict__ x,
                                                         const __nv_bfloat16* __restrict__ w,
                                                         OutT* __restrict__ y,
                                                         uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;

    const __nv_bfloat16* xp = x + (size_t)m * K;
    const __nv_bfloat16* wp = w + (size_t)row * K;
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < K; k += 512u) {
        const uint4 xv0 = *(const uint4*)(xp + k);
        const uint4 xv1 = *(const uint4*)(xp + k + 8u);
        uint4 wa, wb;
        ld_stream_256b_u8(wp + k, wa, wb);
        acc += bf16_oct_dot(wa,
                            make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                        bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)),
                            make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                        bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)));
        acc += bf16_oct_dot(wb,
                            make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                        bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)),
                            make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                        bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if constexpr (sizeof(OutT) == 4) {
            y[(size_t)m * N + row] = acc;
        } else {
            y[(size_t)m * N + row] = f32_to_bf16(acc);
        }
    }
}

void launch_bf16_gemv_bf16(const __nv_bfloat16* d_x,
                           const __nv_bfloat16* d_w,
                           __nv_bfloat16* d_y,
                           uint32_t M, uint32_t N, uint32_t K,
                           cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (N <= 128u) {
        dim3 grid(N, M);
        k_bf16_gemv_smalln<__nv_bfloat16><<<grid, 32, 0, stream>>>(d_x, d_w, d_y, M, N, K);
    } else {
        dim3 grid((N + 7u) / 8u, M);
        k_bf16_gemv_2row<__nv_bfloat16><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K);
    }
}

void launch_bf16_gemv_f32(const __nv_bfloat16* d_x,
                          const __nv_bfloat16* d_w,
                          float* d_y,
                          uint32_t M, uint32_t N, uint32_t K,
                          cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (N <= 128u) {
        dim3 grid(N, M);
        k_bf16_gemv_smalln<float><<<grid, 32, 0, stream>>>(d_x, d_w, d_y, M, N, K);
    } else {
        dim3 grid((N + 7u) / 8u, M);
        k_bf16_gemv_2row<float><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K);
    }
}

/* Fused 4-way (Q+R+Gate+Sink = 6552 rows = 3276 pairs) or 6-way (+K+V = 8600 rows = 4300 pairs)
 * attention input projection for M==1 decode. Every matrix has an even row count! */
__global__ void __launch_bounds__(128) k_bf16_gemv_attn_fused(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wq,
    const __nv_bfloat16* __restrict__ wr,
    const __nv_bfloat16* __restrict__ wgate,
    const __nv_bfloat16* __restrict__ wsink,
    const __nv_bfloat16* __restrict__ wk,
    const __nv_bfloat16* __restrict__ wv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t total_pairs) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pair = blockIdx.x * 4u + warp;
    if (pair >= total_pairs) return;

    const uint32_t row_glob = pair * 2u;
    const __nv_bfloat16* wp0 = nullptr;
    __nv_bfloat16* dst_bf16 = nullptr;
    float* dst_f32 = nullptr;
    uint32_t local_r0 = 0u;

    /* Boundaries: Q[0..3072), Gate[3072..6144), R[6144..6528), Sink[6528..6552), K[6552..7576), V[7576..8600) */
    if (row_glob < 3072u) {
        local_r0 = row_glob;
        wp0 = wq + (size_t)local_r0 * INK2_H;
        dst_bf16 = q_out;
    } else if (row_glob < 6144u) {
        local_r0 = row_glob - 3072u;
        wp0 = wgate + (size_t)local_r0 * INK2_H;
        dst_bf16 = gate_out;
    } else if (row_glob < 6528u) {
        local_r0 = row_glob - 6144u;
        wp0 = wr + (size_t)local_r0 * INK2_H;
        dst_bf16 = r_out;
    } else if (row_glob < 6552u) {
        local_r0 = row_glob - 6528u;
        wp0 = wsink + (size_t)local_r0 * INK2_H;
        dst_f32 = sink_out;
    } else if (row_glob < 7576u) {
        local_r0 = row_glob - 6552u;
        wp0 = wk + (size_t)local_r0 * INK2_H;
        dst_bf16 = k_out;
    } else {
        local_r0 = row_glob - 7576u;
        wp0 = wv + (size_t)local_r0 * INK2_H;
        dst_bf16 = v_out;
    }

    const __nv_bfloat16* wp1 = wp0 + INK2_H;
    const uint64_t pol = l2_evict_first_policy();
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint32_t k = lane * 16u; k < INK2_H; k += 512u) {
        const uint4 xv0 = *(const uint4*)(x + k);
        const uint4 xv1 = *(const uint4*)(x + k + 8u);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                      bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                      bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                      bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                      bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
        uint4 w0a, w0b, w1a, w1b;
        ld_evict_first_256b_u8(wp0 + k, pol, w0a, w0b);
        ld_evict_first_256b_u8(wp1 + k, pol, w1a, w1b);
        acc0 += bf16_oct_dot(w0a, x0, x1) + bf16_oct_dot(w0b, x2, x3);
        acc1 += bf16_oct_dot(w1a, x0, x1) + bf16_oct_dot(w1b, x2, x3);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0u) {
        if (dst_f32 != nullptr) {
            dst_f32[local_r0]      = acc0;
            dst_f32[local_r0 + 1u] = acc1;
        } else {
            dst_bf16[local_r0]      = f32_to_bf16(acc0);
            dst_bf16[local_r0 + 1u] = f32_to_bf16(acc1);
        }
    }
}

void launch_bf16_gemv_attn_fused(const __nv_bfloat16* d_x,
                                 const __nv_bfloat16* d_wq,
                                 const __nv_bfloat16* d_wr,
                                 const __nv_bfloat16* d_wgate,
                                 const __nv_bfloat16* d_wsink,
                                 const __nv_bfloat16* d_wk,
                                 const __nv_bfloat16* d_wv,
                                 __nv_bfloat16* d_q_out,
                                 __nv_bfloat16* d_r_out,
                                 __nv_bfloat16* d_gate_out,
                                 float* d_sink_out,
                                 __nv_bfloat16* d_k_out,
                                 __nv_bfloat16* d_v_out,
                                 cudaStream_t stream) {
    const uint32_t total_pairs = (d_wk != nullptr) ? 4300u : 3276u;
    k_bf16_gemv_attn_fused<<<(total_pairs + 3u) / 4u, 128, 0, stream>>>(
        d_x, d_wq, d_wr, d_wgate, d_wsink, d_wk, d_wv,
        d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, total_pairs);
}

/* Fused K/V(1024, bf16) + dyn_sconv weight_proj(32, f32) -> 528 pairs = 132 CTAs */
__global__ void __launch_bounds__(128) k_bf16_gemv_kv_dynw_fused(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wkv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pair = blockIdx.x * 4u + warp;
    if (pair >= 528u) return;

    const uint32_t row_glob = pair * 2u;
    const bool is_wp = (row_glob >= INK2_KV_DIM);
    const uint32_t local_r0 = is_wp ? (row_glob - INK2_KV_DIM) : row_glob;
    const __nv_bfloat16* wp0 = (is_wp ? wwp : wkv) + (size_t)local_r0 * INK2_H;
    const __nv_bfloat16* wp1 = wp0 + INK2_H;
    const uint64_t pol = l2_evict_first_policy();

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t k = lane * 16u; k < INK2_H; k += 512u) {
        const uint4 xv0 = *(const uint4*)(x + k);
        const uint4 xv1 = *(const uint4*)(x + k + 8u);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                      bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                      bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                      bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                      bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
        uint4 w0a, w0b, w1a, w1b;
        ld_evict_first_256b_u8(wp0 + k, pol, w0a, w0b);
        ld_evict_first_256b_u8(wp1 + k, pol, w1a, w1b);
        acc0 += bf16_oct_dot(w0a, x0, x1) + bf16_oct_dot(w0b, x2, x3);
        acc1 += bf16_oct_dot(w1a, x0, x1) + bf16_oct_dot(w1b, x2, x3);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0u) {
        if (is_wp) {
            dynw_out[local_r0]      = acc0;
            dynw_out[local_r0 + 1u] = acc1;
        } else {
            kv_out[local_r0]      = f32_to_bf16(acc0);
            kv_out[local_r0 + 1u] = f32_to_bf16(acc1);
        }
    }
}

void launch_bf16_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                    const __nv_bfloat16* d_wkv,
                                    const __nv_bfloat16* d_wwp,
                                    __nv_bfloat16* d_kv_out,
                                    float* d_dynw_out,
                                    cudaStream_t stream) {
    k_bf16_gemv_kv_dynw_fused<<<528u / 4u, 128, 0, stream>>>(d_x, d_wkv, d_wwp, d_kv_out, d_dynw_out);
}

/* ============================================================================
 * 6. Static & Dynamic ShortConvolution (k=4)
 * ============================================================================ */
__global__ void k_static_sconv_prefill(const __nv_bfloat16* __restrict__ x,
                                       const float* __restrict__ w,
                                       float* __restrict__ state,
                                       __nv_bfloat16* __restrict__ out,
                                       uint32_t T, uint32_t C) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = w[c * 4u + 0u];
    const float w1 = w[c * 4u + 1u];
    const float w2 = w[c * 4u + 2u];
    const float w3 = w[c * 4u + 3u];

    float s0 = state[0u * C + c];
    float s1 = state[1u * C + c];
    float s2 = state[2u * C + c];

    for (uint32_t t = 0u; t < T; ++t) {
        const float cur = bf16_to_f32(x[(size_t)t * C + c]);
        const float conv = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * cur)));
        out[(size_t)t * C + c] = f32_to_bf16((conv + cur) * INK2_INV_SQRT_5);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    state[0u * C + c] = s0;
    state[1u * C + c] = s1;
    state[2u * C + c] = s2;
}

void launch_static_sconv_prefill(const __nv_bfloat16* d_x,
                                 const float* d_w,
                                 float* d_state,
                                 __nv_bfloat16* d_out,
                                 uint32_t T, uint32_t C,
                                 cudaStream_t stream) {
    if (T == 0u || C == 0u) return;
    k_static_sconv_prefill<<<(C + 255u) / 256u, 256, 0, stream>>>(d_x, d_w, d_state, d_out, T, C);
}

__global__ void k_static_sconv_decode(const __nv_bfloat16* __restrict__ x,
                                      const float* __restrict__ w,
                                      float* __restrict__ state_pool,
                                      uint32_t state_stride,
                                      uint32_t state_offset,
                                      const uint32_t* __restrict__ slot_ids,
                                      __nv_bfloat16* __restrict__ out,
                                      uint32_t B, uint32_t C) {
    const uint32_t b = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= C) return;

    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    float* st = state_pool + (size_t)slot * state_stride + state_offset;

    const float w0 = w[c * 4u + 0u];
    const float w1 = w[c * 4u + 1u];
    const float w2 = w[c * 4u + 2u];
    const float w3 = w[c * 4u + 3u];

    const float s0 = st[0u * C + c];
    const float s1 = st[1u * C + c];
    const float s2 = st[2u * C + c];
    const float cur = bf16_to_f32(x[(size_t)b * C + c]);

    const float conv = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * cur)));
    out[(size_t)b * C + c] = f32_to_bf16((conv + cur) * INK2_INV_SQRT_5);

    st[0u * C + c] = s1;
    st[1u * C + c] = s2;
    st[2u * C + c] = cur;
}

void launch_static_sconv_decode(const __nv_bfloat16* d_x,
                                const float* d_w,
                                float* d_state_pool,
                                uint32_t state_stride,
                                uint32_t state_offset,
                                const uint32_t* d_slot_ids,
                                __nv_bfloat16* d_out,
                                uint32_t B, uint32_t C,
                                cudaStream_t stream) {
    if (B == 0u || C == 0u) return;
    dim3 grid((C + 255u) / 256u, B);
    k_static_sconv_decode<<<grid, 256, 0, stream>>>(
        d_x, d_w, d_state_pool, state_stride, state_offset, d_slot_ids, d_out, B, C);
}

/* Dynamic short conv (full layers 5, 11, 17, 23):
 *   tap 0 = current token, tap 1 = t-1, tap 2 = t-2, tap 3 = t-3, scale = 1/3. */
__global__ void k_dynamic_sconv_prefill(const __nv_bfloat16* __restrict__ x,
                                        const float* __restrict__ dyn_w,
                                        const __nv_bfloat16* __restrict__ stat_w,
                                        float* __restrict__ state,
                                        __nv_bfloat16* __restrict__ out,
                                        uint32_t T) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= INK2_KV_DIM) return;
    const uint32_t h = c >> 7; /* head 0..7 */

    const float sw0 = bf16_to_f32(stat_w[0u * INK2_KV_DIM + c]);
    const float sw1 = bf16_to_f32(stat_w[1u * INK2_KV_DIM + c]);
    const float sw2 = bf16_to_f32(stat_w[2u * INK2_KV_DIM + c]);
    const float sw3 = bf16_to_f32(stat_w[3u * INK2_KV_DIM + c]);

    float s0 = state[0u * INK2_KV_DIM + c]; /* t-3 */
    float s1 = state[1u * INK2_KV_DIM + c]; /* t-2 */
    float s2 = state[2u * INK2_KV_DIM + c]; /* t-1 */

    for (uint32_t t = 0u; t < T; ++t) {
        const float cur = bf16_to_f32(x[(size_t)t * INK2_KV_DIM + c]);
        const float* dw = dyn_w + ((size_t)t * INK2_HKV + h) * 4u;
        const float conv = fmaf(sw0 + dw[0], cur,
                           fmaf(sw1 + dw[1], s2,
                           fmaf(sw2 + dw[2], s1, (sw3 + dw[3]) * s0)));
        out[(size_t)t * INK2_KV_DIM + c] = f32_to_bf16((conv + cur) * INK2_INV_3);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    state[0u * INK2_KV_DIM + c] = s0;
    state[1u * INK2_KV_DIM + c] = s1;
    state[2u * INK2_KV_DIM + c] = s2;
}

void launch_dynamic_sconv_prefill(const __nv_bfloat16* d_x,
                                  const float* d_dyn_w,
                                  const __nv_bfloat16* d_stat_w,
                                  float* d_state,
                                  __nv_bfloat16* d_out,
                                  uint32_t T,
                                  cudaStream_t stream) {
    if (T == 0u) return;
    k_dynamic_sconv_prefill<<<(INK2_KV_DIM + 255u) / 256u, 256, 0, stream>>>(
        d_x, d_dyn_w, d_stat_w, d_state, d_out, T);
}

__global__ void k_dynamic_sconv_decode(const __nv_bfloat16* __restrict__ x,
                                       const float* __restrict__ dyn_w,
                                       const __nv_bfloat16* __restrict__ stat_w,
                                       float* __restrict__ state_pool,
                                       uint32_t state_stride,
                                       uint32_t state_offset,
                                       const uint32_t* __restrict__ slot_ids,
                                       __nv_bfloat16* __restrict__ out,
                                       uint32_t B) {
    const uint32_t b = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || c >= INK2_KV_DIM) return;
    const uint32_t h = c >> 7;
    const uint32_t slot = slot_ids ? slot_ids[b] : 0u;
    float* st = state_pool + (size_t)slot * state_stride + state_offset;

    const float sw0 = bf16_to_f32(stat_w[0u * INK2_KV_DIM + c]);
    const float sw1 = bf16_to_f32(stat_w[1u * INK2_KV_DIM + c]);
    const float sw2 = bf16_to_f32(stat_w[2u * INK2_KV_DIM + c]);
    const float sw3 = bf16_to_f32(stat_w[3u * INK2_KV_DIM + c]);

    const float s0 = st[0u * INK2_KV_DIM + c];
    const float s1 = st[1u * INK2_KV_DIM + c];
    const float s2 = st[2u * INK2_KV_DIM + c];
    const float cur = bf16_to_f32(x[(size_t)b * INK2_KV_DIM + c]);

    const float* dw = dyn_w + ((size_t)b * INK2_HKV + h) * 4u;
    const float conv = fmaf(sw0 + dw[0], cur,
                       fmaf(sw1 + dw[1], s2,
                       fmaf(sw2 + dw[2], s1, (sw3 + dw[3]) * s0)));
    out[(size_t)b * INK2_KV_DIM + c] = f32_to_bf16((conv + cur) * INK2_INV_3);

    st[0u * INK2_KV_DIM + c] = s1;
    st[1u * INK2_KV_DIM + c] = s2;
    st[2u * INK2_KV_DIM + c] = cur;
}

void launch_dynamic_sconv_decode(const __nv_bfloat16* d_x,
                                 const float* d_dyn_w,
                                 const __nv_bfloat16* d_stat_w,
                                 float* d_state_pool,
                                 uint32_t state_stride,
                                 uint32_t state_offset,
                                 const uint32_t* d_slot_ids,
                                 __nv_bfloat16* d_out,
                                 uint32_t B,
                                 cudaStream_t stream) {
    if (B == 0u) return;
    dim3 grid((INK2_KV_DIM + 255u) / 256u, B);
    k_dynamic_sconv_decode<<<grid, 256, 0, stream>>>(
        d_x, d_dyn_w, d_stat_w, d_state_pool, state_stride, state_offset, d_slot_ids, d_out, B);
}

/* ============================================================================
 * 7. Q / Rel L2Clip + LogScale, and K (L2Clip) / V (UnweightedRMSNorm) Store
 * ============================================================================ */
__global__ void k_q_rel_norm(const __nv_bfloat16* __restrict__ q_in,
                             const __nv_bfloat16* __restrict__ q_scale,
                             __nv_bfloat16* __restrict__ q_out,
                             const __nv_bfloat16* __restrict__ r_in,
                             const __nv_bfloat16* __restrict__ r_scale,
                             __nv_bfloat16* __restrict__ r_out,
                             const uint32_t* __restrict__ pos,
                             int is_full,
                             uint32_t M) {
    /* 1 warp per (m, head h in 0..23) */
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HQ) return;

    const float tau = is_full ? dev_log_scale(pos[m]) : 1.0f;

    /* Q head: 128 dims -> 4 dims/lane */
    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D;
    const size_t qs_off = (size_t)h * INK2_D;
    float qv0 = bf16_to_f32(q_in[q_off + lane * 4u + 0u]) * bf16_to_f32(q_scale[qs_off + lane * 4u + 0u]);
    float qv1 = bf16_to_f32(q_in[q_off + lane * 4u + 1u]) * bf16_to_f32(q_scale[qs_off + lane * 4u + 1u]);
    float qv2 = bf16_to_f32(q_in[q_off + lane * 4u + 2u]) * bf16_to_f32(q_scale[qs_off + lane * 4u + 2u]);
    float qv3 = bf16_to_f32(q_in[q_off + lane * 4u + 3u]) * bf16_to_f32(q_scale[qs_off + lane * 4u + 3u]);
    float q_norm = sqrtf(warp_sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3));
    float q_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (q_norm + 1.0e-6f));
    /* Match HF: clip -> bf16 -> log_scale -> bf16 */
    if (is_full) {
        qv0 = bf16_to_f32(f32_to_bf16(qv0 * q_clip)) * tau;
        qv1 = bf16_to_f32(f32_to_bf16(qv1 * q_clip)) * tau;
        qv2 = bf16_to_f32(f32_to_bf16(qv2 * q_clip)) * tau;
        qv3 = bf16_to_f32(f32_to_bf16(qv3 * q_clip)) * tau;
    } else {
        qv0 *= q_clip; qv1 *= q_clip; qv2 *= q_clip; qv3 *= q_clip;
    }
    q_out[q_off + lane * 4u + 0u] = f32_to_bf16(qv0);
    q_out[q_off + lane * 4u + 1u] = f32_to_bf16(qv1);
    q_out[q_off + lane * 4u + 2u] = f32_to_bf16(qv2);
    q_out[q_off + lane * 4u + 3u] = f32_to_bf16(qv3);

    /* Rel head: 16 dims -> lanes 0..15 */
    const size_t r_off = ((size_t)m * INK2_HQ + h) * INK2_D_REL;
    const size_t rs_off = (size_t)h * INK2_D_REL;
    float rv = (lane < INK2_D_REL)
                   ? (bf16_to_f32(r_in[r_off + lane]) * bf16_to_f32(r_scale[rs_off + lane]))
                   : 0.0f;
    float r_norm = sqrtf(warp_sum(rv * rv));
    float r_clip = fminf(1.0f, INK2_REL_CLIP_THRESH / (r_norm + 1.0e-6f));
    if (lane < INK2_D_REL) {
        float out_r = is_full ? (bf16_to_f32(f32_to_bf16(rv * r_clip)) * tau) : (rv * r_clip);
        r_out[r_off + lane] = f32_to_bf16(out_r);
    }
}

void launch_q_rel_norm(const __nv_bfloat16* d_q_in,
                       const __nv_bfloat16* d_q_scale,
                       __nv_bfloat16* d_q_out,
                       const __nv_bfloat16* d_r_in,
                       const __nv_bfloat16* d_r_scale,
                       __nv_bfloat16* d_r_out,
                       const uint32_t* d_pos,
                       bool is_full,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ, M);
    k_q_rel_norm<<<grid, 32, 0, stream>>>(
        d_q_in, d_q_scale, d_q_out, d_r_in, d_r_scale, d_r_out, d_pos, is_full ? 1 : 0, M);
}

__global__ void k_kv_norm_only(const __nv_bfloat16* __restrict__ k_in,
                               const __nv_bfloat16* __restrict__ v_in,
                               __nv_bfloat16* __restrict__ k_out,
                               __nv_bfloat16* __restrict__ v_out,
                               uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const size_t off = ((size_t)m * INK2_HKV + h) * INK2_D;

    float k0 = bf16_to_f32(k_in[off + lane * 4u + 0u]);
    float k1 = bf16_to_f32(k_in[off + lane * 4u + 1u]);
    float k2 = bf16_to_f32(k_in[off + lane * 4u + 2u]);
    float k3 = bf16_to_f32(k_in[off + lane * 4u + 3u]);
    float k_norm = sqrtf(warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3));
    float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (k_norm + 1.0e-6f));
    k_out[off + lane * 4u + 0u] = f32_to_bf16(k0 * k_clip);
    k_out[off + lane * 4u + 1u] = f32_to_bf16(k1 * k_clip);
    k_out[off + lane * 4u + 2u] = f32_to_bf16(k2 * k_clip);
    k_out[off + lane * 4u + 3u] = f32_to_bf16(k3 * k_clip);

    float v0 = bf16_to_f32(v_in[off + lane * 4u + 0u]);
    float v1 = bf16_to_f32(v_in[off + lane * 4u + 1u]);
    float v2 = bf16_to_f32(v_in[off + lane * 4u + 2u]);
    float v3 = bf16_to_f32(v_in[off + lane * 4u + 3u]);
    float v_ir = rsqrtf(warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    v_out[off + lane * 4u + 0u] = f32_to_bf16(v0 * v_ir);
    v_out[off + lane * 4u + 1u] = f32_to_bf16(v1 * v_ir);
    v_out[off + lane * 4u + 2u] = f32_to_bf16(v2 * v_ir);
    v_out[off + lane * 4u + 3u] = f32_to_bf16(v3 * v_ir);
}

void launch_kv_norm_only(const __nv_bfloat16* d_k_in,
                         const __nv_bfloat16* d_v_in,
                         __nv_bfloat16* d_k_out,
                         __nv_bfloat16* d_v_out,
                         uint32_t M,
                         cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_only<<<grid, 32, 0, stream>>>(d_k_in, d_v_in, d_k_out, d_v_out, M);
}

__global__ void k_kv_ring_commit_sliding(const __nv_bfloat16* __restrict__ k_norm,
                                         const __nv_bfloat16* __restrict__ v_norm,
                                         __nv_bfloat16* __restrict__ ring_k,
                                         __nv_bfloat16* __restrict__ ring_v,
                                         uint32_t swa_idx,
                                         uint32_t sess,
                                         uint32_t start_pos,
                                         uint32_t src_start,
                                         uint32_t count) {
    const uint32_t i = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || c >= (INK2_KV_DIM / 4u)) return;
    const uint32_t m = src_start + i;
    const uint32_t rt = (start_pos + m) & (INK2_SWA_WINDOW - 1u);
    const size_t src_off = (size_t)m * (INK2_KV_DIM / 4u) + c;
    const size_t ring_base = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;
    const size_t dst_off = (ring_base + rt) * (INK2_KV_DIM / 4u) + c;
    ((uint2*)ring_k)[dst_off] = ((const uint2*)k_norm)[src_off];
    ((uint2*)ring_v)[dst_off] = ((const uint2*)v_norm)[src_off];
}

void launch_kv_ring_commit_sliding(const __nv_bfloat16* d_k_norm,
                                   const __nv_bfloat16* d_v_norm,
                                   __nv_bfloat16* d_ring_k,
                                   __nv_bfloat16* d_ring_v,
                                   uint32_t swa_idx,
                                   uint32_t sess,
                                   uint32_t start_pos,
                                   uint32_t M,
                                   cudaStream_t stream) {
    if (M == 0u) return;
    const uint32_t count = (M > INK2_SWA_WINDOW) ? INK2_SWA_WINDOW : M;
    const uint32_t src_start = M - count;
    dim3 grid(1u, count);
    k_kv_ring_commit_sliding<<<grid, INK2_KV_DIM / 4u, 0, stream>>>(
        d_k_norm, d_v_norm, d_ring_k, d_ring_v, swa_idx, sess, start_pos, src_start, count);
}

__global__ void k_kv_norm_store_sliding(const __nv_bfloat16* __restrict__ k_in,
                                        const __nv_bfloat16* __restrict__ v_in,
                                        __nv_bfloat16* __restrict__ ring_k,
                                        __nv_bfloat16* __restrict__ ring_v,
                                        uint32_t swa_idx,
                                        const uint32_t* __restrict__ slot_ids,
                                        const uint32_t* __restrict__ pos,
                                        uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const uint32_t slot = slot_ids ? slot_ids[m] : 0u;
    const uint32_t ring_t = pos[m] & (INK2_SWA_WINDOW - 1u);

    const size_t src_off = ((size_t)m * INK2_HKV + h) * INK2_D;
    const size_t dst_off = (((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + ring_t)
                             * INK2_HKV) + h) * INK2_D;

    float k0 = bf16_to_f32(k_in[src_off + lane * 4u + 0u]);
    float k1 = bf16_to_f32(k_in[src_off + lane * 4u + 1u]);
    float k2 = bf16_to_f32(k_in[src_off + lane * 4u + 2u]);
    float k3 = bf16_to_f32(k_in[src_off + lane * 4u + 3u]);
    float k_norm = sqrtf(warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3));
    float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (k_norm + 1.0e-6f));
    ring_k[dst_off + lane * 4u + 0u] = f32_to_bf16(k0 * k_clip);
    ring_k[dst_off + lane * 4u + 1u] = f32_to_bf16(k1 * k_clip);
    ring_k[dst_off + lane * 4u + 2u] = f32_to_bf16(k2 * k_clip);
    ring_k[dst_off + lane * 4u + 3u] = f32_to_bf16(k3 * k_clip);

    float v0 = bf16_to_f32(v_in[src_off + lane * 4u + 0u]);
    float v1 = bf16_to_f32(v_in[src_off + lane * 4u + 1u]);
    float v2 = bf16_to_f32(v_in[src_off + lane * 4u + 2u]);
    float v3 = bf16_to_f32(v_in[src_off + lane * 4u + 3u]);
    float v_ir = rsqrtf(warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    ring_v[dst_off + lane * 4u + 0u] = f32_to_bf16(v0 * v_ir);
    ring_v[dst_off + lane * 4u + 1u] = f32_to_bf16(v1 * v_ir);
    ring_v[dst_off + lane * 4u + 2u] = f32_to_bf16(v2 * v_ir);
    ring_v[dst_off + lane * 4u + 3u] = f32_to_bf16(v3 * v_ir);
}

void launch_kv_norm_store_sliding(const __nv_bfloat16* d_k_in,
                                  const __nv_bfloat16* d_v_in,
                                  __nv_bfloat16* d_ring_k,
                                  __nv_bfloat16* d_ring_v,
                                  uint32_t swa_idx,
                                  const uint32_t* d_slot_ids,
                                  const uint32_t* d_pos,
                                  uint32_t M,
                                  cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_store_sliding<<<grid, 32, 0, stream>>>(
        d_k_in, d_v_in, d_ring_k, d_ring_v, swa_idx, d_slot_ids, d_pos, M);
}

__global__ void k_kv_norm_store_full(const __nv_bfloat16* __restrict__ k_in,
                                     const __nv_bfloat16* __restrict__ v_in,
                                     __nv_bfloat16* __restrict__ pool_k,
                                     __nv_bfloat16* __restrict__ pool_v,
                                     uint32_t full_idx,
                                     const int32_t* __restrict__ page_tables,
                                     uint32_t max_pages_per_seq,
                                     const uint32_t* __restrict__ slot_ids,
                                     const uint32_t* __restrict__ pos,
                                     uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const uint32_t slot = slot_ids ? slot_ids[m] : 0u;
    const uint32_t p = pos[m];
    const uint32_t lpage = p / INK2_KV_PAGE_TOKENS;
    const uint32_t poff  = p & (INK2_KV_PAGE_TOKENS - 1u);
    const int32_t  ppage = page_tables[(size_t)slot * max_pages_per_seq + lpage];

    const size_t src_off = ((size_t)m * INK2_HKV + h) * INK2_D;
    const size_t dst_off = (((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + poff)
                             * INK2_HKV) + h) * INK2_D;

    float k0 = bf16_to_f32(k_in[src_off + lane * 4u + 0u]);
    float k1 = bf16_to_f32(k_in[src_off + lane * 4u + 1u]);
    float k2 = bf16_to_f32(k_in[src_off + lane * 4u + 2u]);
    float k3 = bf16_to_f32(k_in[src_off + lane * 4u + 3u]);
    float k_norm = sqrtf(warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3));
    float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (k_norm + 1.0e-6f));
    pool_k[dst_off + lane * 4u + 0u] = f32_to_bf16(k0 * k_clip);
    pool_k[dst_off + lane * 4u + 1u] = f32_to_bf16(k1 * k_clip);
    pool_k[dst_off + lane * 4u + 2u] = f32_to_bf16(k2 * k_clip);
    pool_k[dst_off + lane * 4u + 3u] = f32_to_bf16(k3 * k_clip);

    float v0 = bf16_to_f32(v_in[src_off + lane * 4u + 0u]);
    float v1 = bf16_to_f32(v_in[src_off + lane * 4u + 1u]);
    float v2 = bf16_to_f32(v_in[src_off + lane * 4u + 2u]);
    float v3 = bf16_to_f32(v_in[src_off + lane * 4u + 3u]);
    float v_ir = rsqrtf(warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    pool_v[dst_off + lane * 4u + 0u] = f32_to_bf16(v0 * v_ir);
    pool_v[dst_off + lane * 4u + 1u] = f32_to_bf16(v1 * v_ir);
    pool_v[dst_off + lane * 4u + 2u] = f32_to_bf16(v2 * v_ir);
    pool_v[dst_off + lane * 4u + 3u] = f32_to_bf16(v3 * v_ir);
}

void launch_kv_norm_store_full(const __nv_bfloat16* d_k_in,
                               const __nv_bfloat16* d_v_in,
                               __nv_bfloat16* d_pool_k,
                               __nv_bfloat16* d_pool_v,
                               uint32_t full_idx,
                               const int32_t* d_page_tables,
                               uint32_t max_pages_per_seq,
                               const uint32_t* d_slot_ids,
                               const uint32_t* d_pos,
                               uint32_t M,
                               cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HKV, M);
    k_kv_norm_store_full<<<grid, 32, 0, stream>>>(
        d_k_in, d_v_in, d_pool_k, d_pool_v, full_idx, d_page_tables, max_pages_per_seq, d_slot_ids, d_pos, M);
}

/* ============================================================================
 * 8. Relative Position Bias Logits: R[M, 24, 16] @ proj[16, 1024] -> [M, 24, 1024]
 * ============================================================================ */
__global__ void k_rel_logits(const __nv_bfloat16* __restrict__ r,
                             const __nv_bfloat16* __restrict__ proj,
                             __nv_bfloat16* __restrict__ out,
                             uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    if (m >= M || h >= INK2_HQ) return;

    __shared__ float sr[INK2_D_REL];
    const __nv_bfloat16* rp = r + ((size_t)m * INK2_HQ + h) * INK2_D_REL;
    if (threadIdx.x < INK2_D_REL) {
        sr[threadIdx.x] = bf16_to_f32(rp[threadIdx.x]);
    }
    __syncthreads();

    __nv_bfloat16* dst = out + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    for (uint32_t d = threadIdx.x; d < INK2_REL_EXTENT; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < INK2_D_REL; ++k) {
            acc = fmaf(sr[k], bf16_to_f32(proj[k * INK2_REL_EXTENT + d]), acc);
        }
        dst[d] = f32_to_bf16(acc);
    }
}

void launch_rel_logits(const __nv_bfloat16* d_r,
                       const __nv_bfloat16* d_proj,
                       __nv_bfloat16* d_rel_logits,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ, M);
    k_rel_logits<<<grid, 256, 0, stream>>>(d_r, d_proj, d_rel_logits, M);
}

/* ============================================================================
 * 9. Attention (Sliding W=1024 Ring & Full Paged KV) + RelBias + Sink + Gate
 *    1 warp per (token m, head h); 4 head dims per lane -> zero spills.
 * ============================================================================ */
/* Race-free chunked prefill sliding-window attention:
 *   reads kp < start_pos from ring[kp & 1023], kp >= start_pos from contiguous chunk_k/chunk_v[kp - start_pos]. */
__global__ void k_attn_sliding_prefill(const __nv_bfloat16* __restrict__ q,
                                       const __nv_bfloat16* __restrict__ ring_k,
                                       const __nv_bfloat16* __restrict__ ring_v,
                                       const __nv_bfloat16* __restrict__ chunk_k,
                                       const __nv_bfloat16* __restrict__ chunk_v,
                                       uint32_t swa_idx,
                                       uint32_t sess,
                                       uint32_t start_pos,
                                       const __nv_bfloat16* __restrict__ rel_logits,
                                       const float* __restrict__ sinks,
                                       const __nv_bfloat16* __restrict__ gate,
                                       __nv_bfloat16* __restrict__ out,
                                       uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t kvh  = h / INK2_GQA;
    const uint32_t qpos = start_pos + m;
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D;
    const float q0 = bf16_to_f32(q[q_off + lane * 4u + 0u]);
    const float q1 = bf16_to_f32(q[q_off + lane * 4u + 1u]);
    const float q2 = bf16_to_f32(q[q_off + lane * 4u + 2u]);
    const float q3 = bf16_to_f32(q[q_off + lane * 4u + 3u]);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    float m_max = sinks[(size_t)m * INK2_HQ + h];
    float l_sum = 1.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t kp = k_start; kp <= qpos; ++kp) {
        uint2 kv_k, kv_v;
        if (kp < start_pos) {
            const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
            const size_t kv_off = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + lane * 4u;
            kv_k = *(const uint2*)(ring_k + kv_off);
            kv_v = *(const uint2*)(ring_v + kv_off);
        } else {
            const uint32_t cm = kp - start_pos;
            const size_t kv_off = ((size_t)cm * INK2_HKV + kvh) * INK2_D + lane * 4u;
            kv_k = *(const uint2*)(chunk_k + kv_off);
            kv_v = *(const uint2*)(chunk_v + kv_off);
        }

        const float dot = fmaf(q0, bf16x2_lo_f32(kv_k.x),
                          fmaf(q1, bf16x2_hi_f32(kv_k.x),
                          fmaf(q2, bf16x2_lo_f32(kv_k.y),
                               q3 * bf16x2_hi_f32(kv_k.y))));
        float score = warp_sum(dot) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) {
            score += bf16_to_f32(relp[dist]);
        }

        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
        a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
        a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
        a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
        m_max = new_max;
    }

    const float inv_l = 1.0f / l_sum;
    const float g0 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 0u]));
    const float g1 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 1u]));
    const float g2 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 2u]));
    const float g3 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 3u]));
    out[q_off + lane * 4u + 0u] = f32_to_bf16((a0 * inv_l) * g0);
    out[q_off + lane * 4u + 1u] = f32_to_bf16((a1 * inv_l) * g1);
    out[q_off + lane * 4u + 2u] = f32_to_bf16((a2 * inv_l) * g2);
    out[q_off + lane * 4u + 3u] = f32_to_bf16((a3 * inv_l) * g3);
}

void launch_attn_sliding_prefill(const __nv_bfloat16* d_q,
                                 const __nv_bfloat16* d_ring_k,
                                 const __nv_bfloat16* d_ring_v,
                                 const __nv_bfloat16* d_chunk_k,
                                 const __nv_bfloat16* d_chunk_v,
                                 uint32_t swa_idx,
                                 uint32_t sess,
                                 uint32_t start_pos,
                                 const __nv_bfloat16* d_rel_logits,
                                 const float* d_sinks,
                                 const __nv_bfloat16* d_gate,
                                 __nv_bfloat16* d_out,
                                 uint32_t M,
                                 cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ, M);
    k_attn_sliding_prefill<<<grid, 32, 0, stream>>>(
        d_q, d_ring_k, d_ring_v, d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
        d_rel_logits, d_sinks, d_gate, d_out, M);
}

__global__ void k_attn_sliding(const __nv_bfloat16* __restrict__ q,
                               const __nv_bfloat16* __restrict__ ring_k,
                               const __nv_bfloat16* __restrict__ ring_v,
                               uint32_t swa_idx,
                               const __nv_bfloat16* __restrict__ rel_logits,
                               const float* __restrict__ sinks,
                               const __nv_bfloat16* __restrict__ gate,
                               const uint32_t* __restrict__ slot_ids,
                               const uint32_t* __restrict__ pos,
                               __nv_bfloat16* __restrict__ out,
                               uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t kvh  = h / INK2_GQA;
    const uint32_t slot = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos = pos[m];
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D;
    const float q0 = bf16_to_f32(q[q_off + lane * 4u + 0u]);
    const float q1 = bf16_to_f32(q[q_off + lane * 4u + 1u]);
    const float q2 = bf16_to_f32(q[q_off + lane * 4u + 2u]);
    const float q3 = bf16_to_f32(q[q_off + lane * 4u + 3u]);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    /* Online softmax initialized with per-token attention sink (zero value!) */
    float m_max = sinks[(size_t)m * INK2_HQ + h];
    float l_sum = 1.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t kp = k_start; kp <= qpos; ++kp) {
        const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
        const size_t kv_off = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + lane * 4u;
        const uint2 kv_k = *(const uint2*)(ring_k + kv_off);
        const uint2 kv_v = *(const uint2*)(ring_v + kv_off);

        const float dot = fmaf(q0, bf16x2_lo_f32(kv_k.x),
                          fmaf(q1, bf16x2_hi_f32(kv_k.x),
                          fmaf(q2, bf16x2_lo_f32(kv_k.y),
                               q3 * bf16x2_hi_f32(kv_k.y))));
        float score = warp_sum(dot) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) {
            score += bf16_to_f32(relp[dist]);
        }

        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
        a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
        a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
        a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
        m_max = new_max;
    }

    const float inv_l = 1.0f / l_sum;
    const float g0 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 0u]));
    const float g1 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 1u]));
    const float g2 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 2u]));
    const float g3 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 3u]));
    out[q_off + lane * 4u + 0u] = f32_to_bf16((a0 * inv_l) * g0);
    out[q_off + lane * 4u + 1u] = f32_to_bf16((a1 * inv_l) * g1);
    out[q_off + lane * 4u + 2u] = f32_to_bf16((a2 * inv_l) * g2);
    out[q_off + lane * 4u + 3u] = f32_to_bf16((a3 * inv_l) * g3);
}

void launch_attn_sliding(const __nv_bfloat16* d_q,
                         const __nv_bfloat16* d_ring_k,
                         const __nv_bfloat16* d_ring_v,
                         uint32_t swa_idx,
                         const __nv_bfloat16* d_rel_logits,
                         const float* d_sinks,
                         const __nv_bfloat16* d_gate,
                         const uint32_t* d_slot_ids,
                         const uint32_t* d_pos,
                         __nv_bfloat16* d_out,
                         uint32_t M,
                         cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ, M);
    k_attn_sliding<<<grid, 32, 0, stream>>>(
        d_q, d_ring_k, d_ring_v, swa_idx, d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
}

__global__ void k_attn_full(const __nv_bfloat16* __restrict__ q,
                            const __nv_bfloat16* __restrict__ pool_k,
                            const __nv_bfloat16* __restrict__ pool_v,
                            uint32_t full_idx,
                            const int32_t* __restrict__ page_tables,
                            uint32_t max_pages_per_seq,
                            const __nv_bfloat16* __restrict__ rel_logits,
                            const float* __restrict__ sinks,
                            const __nv_bfloat16* __restrict__ gate,
                            const uint32_t* __restrict__ slot_ids,
                            const uint32_t* __restrict__ pos,
                            __nv_bfloat16* __restrict__ out,
                            uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t kvh  = h / INK2_GQA;
    const uint32_t slot = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos = pos[m];
    const int32_t* pt   = page_tables + (size_t)slot * max_pages_per_seq;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D;
    const float q0 = bf16_to_f32(q[q_off + lane * 4u + 0u]);
    const float q1 = bf16_to_f32(q[q_off + lane * 4u + 1u]);
    const float q2 = bf16_to_f32(q[q_off + lane * 4u + 2u]);
    const float q3 = bf16_to_f32(q[q_off + lane * 4u + 3u]);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max = sinks[(size_t)m * INK2_HQ + h];
    float l_sum = 1.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
    for (uint32_t lp = 0u; lp < num_pages; ++lp) {
        const int32_t ppage = pt[lp];
        const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
        const uint32_t p_start = lp * INK2_KV_PAGE_TOKENS;
        const uint32_t p_end   = (p_start + INK2_KV_PAGE_TOKENS - 1u < qpos)
                                     ? (p_start + INK2_KV_PAGE_TOKENS - 1u)
                                     : qpos;
        for (uint32_t kp = p_start; kp <= p_end; ++kp) {
            const uint32_t poff = kp - p_start;
            const size_t kv_off = (((page_base + poff) * INK2_HKV) + kvh) * INK2_D + lane * 4u;
            const uint2 kv_k = *(const uint2*)(pool_k + kv_off);
            const uint2 kv_v = *(const uint2*)(pool_v + kv_off);

            const float dot = fmaf(q0, bf16x2_lo_f32(kv_k.x),
                              fmaf(q1, bf16x2_hi_f32(kv_k.x),
                              fmaf(q2, bf16x2_lo_f32(kv_k.y),
                                   q3 * bf16x2_hi_f32(kv_k.y))));
            float score = warp_sum(dot) * INK2_INV_SQRT_D;
            const uint32_t dist = qpos - kp;
            if (dist < INK2_REL_EXTENT) {
                score += bf16_to_f32(relp[dist]);
            }

            const float new_max = fmaxf(m_max, score);
            const float alpha = expf(m_max - new_max);
            const float p = expf(score - new_max);
            l_sum = fmaf(l_sum, alpha, p);
            a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
            a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
            a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
            a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
            m_max = new_max;
        }
    }

    const float inv_l = 1.0f / l_sum;
    const float g0 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 0u]));
    const float g1 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 1u]));
    const float g2 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 2u]));
    const float g3 = dev_sigmoid(bf16_to_f32(gate[q_off + lane * 4u + 3u]));
    out[q_off + lane * 4u + 0u] = f32_to_bf16((a0 * inv_l) * g0);
    out[q_off + lane * 4u + 1u] = f32_to_bf16((a1 * inv_l) * g1);
    out[q_off + lane * 4u + 2u] = f32_to_bf16((a2 * inv_l) * g2);
    out[q_off + lane * 4u + 3u] = f32_to_bf16((a3 * inv_l) * g3);
}

void launch_attn_full(const __nv_bfloat16* d_q,
                      const __nv_bfloat16* d_pool_k,
                      const __nv_bfloat16* d_pool_v,
                      uint32_t full_idx,
                      const int32_t* d_page_tables,
                      uint32_t max_pages_per_seq,
                      const __nv_bfloat16* d_rel_logits,
                      const float* d_sinks,
                      const __nv_bfloat16* d_gate,
                      const uint32_t* d_slot_ids,
                      const uint32_t* d_pos,
                      __nv_bfloat16* d_out,
                      uint32_t M,
                      cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ, M);
    k_attn_full<<<grid, 32, 0, stream>>>(
        d_q, d_pool_k, d_pool_v, full_idx, d_page_tables, max_pages_per_seq,
        d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
}

/* ============================================================================
 * 10. Residual & Conversion Helpers, Logit Softcap, Argmax, KV Page Copy
 * ============================================================================ */
__global__ void k_add_bf16_to_f32(const __nv_bfloat16* a, const __nv_bfloat16* b, float* out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(a[i]) + bf16_to_f32(b[i]);
}

void launch_residual_add_bf16_to_f32(const __nv_bfloat16* d_a, const __nv_bfloat16* d_b,
                                     float* d_out, uint32_t n_elems, cudaStream_t stream) {
    if (n_elems == 0u) return;
    k_add_bf16_to_f32<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(d_a, d_b, d_out, n_elems);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* in, float* out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(in[i]);
}

void launch_bf16_to_f32(const __nv_bfloat16* d_in, float* d_out, uint32_t n_elems, cudaStream_t stream) {
    if (n_elems == 0u) return;
    k_bf16_to_f32<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(d_in, d_out, n_elems);
}

__global__ void k_add_f32_bf16_to_bf16(const float* res, const __nv_bfloat16* delta,
                                       __nv_bfloat16* out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(res[i] + bf16_to_f32(delta[i]));
}

void launch_residual_add_f32_bf16_to_bf16(const float* d_res, const __nv_bfloat16* d_delta,
                                          __nv_bfloat16* d_out, uint32_t n_elems, cudaStream_t stream) {
    if (n_elems == 0u) return;
    k_add_f32_bf16_to_bf16<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(d_res, d_delta, d_out, n_elems);
}

__global__ void k_logit_softcap(float* logits, uint32_t total) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        logits[i] = dev_softcap(logits[i], INK2_LOGIT_SOFTCAP);
    }
}

void launch_logit_softcap(float* d_logits, uint32_t M, uint32_t V, cudaStream_t stream) {
    const uint32_t total = M * V;
    if (total == 0u) return;
    k_logit_softcap<<<(total + 255u) / 256u, 256, 0, stream>>>(d_logits, total);
}

__global__ void __launch_bounds__(256) k_argmax_f32_stage1(const float* __restrict__ logits,
                                                           float* __restrict__ tmp_vals,
                                                           int32_t* __restrict__ tmp_idxs,
                                                           uint32_t M, uint32_t V) {
    const uint32_t m = blockIdx.y;
    const uint32_t blk = blockIdx.x; /* 0..63 */
    if (m >= M) return;
    const float* row = logits + (size_t)m * V;

    const uint32_t chunk = (V + 63u) / 64u;
    const uint32_t start = blk * chunk;
    const uint32_t end   = (start + chunk < V) ? (start + chunk) : V;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = (int32_t)i; }
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((threadIdx.x & 31u) == 0u) { sv[threadIdx.x >> 5] = best_v; si[threadIdx.x >> 5] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = sv[0];
        int32_t bi = si[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        tmp_vals[(size_t)m * 64u + blk] = bv;
        tmp_idxs[(size_t)m * 64u + blk] = bi;
    }
}

__global__ void __launch_bounds__(64) k_argmax_f32_stage2(const float* __restrict__ tmp_vals,
                                                          const int32_t* __restrict__ tmp_idxs,
                                                          int32_t* __restrict__ out_tok,
                                                          uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    float best_v = tmp_vals[(size_t)m * 64u + tid];
    int32_t best_i = tmp_idxs[(size_t)m * 64u + tid];
    __shared__ float sv[2];
    __shared__ int32_t si[2];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31u) == 0u) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        out_tok[m] = (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0])) ? si[1] : si[0];
    }
}

void launch_argmax_f32(const float* d_logits,
                       float* d_tmp_vals,
                       int32_t* d_tmp_idxs,
                       int32_t* d_out_tok,
                       uint32_t M, uint32_t V, cudaStream_t stream) {
    if (M == 0u || V == 0u) return;
    dim3 g1(64u, M);
    k_argmax_f32_stage1<<<g1, 256, 0, stream>>>(d_logits, d_tmp_vals, d_tmp_idxs, M, V);
    k_argmax_f32_stage2<<<M, 64, 0, stream>>>(d_tmp_vals, d_tmp_idxs, d_out_tok, M);
}

void launch_copy_kv_page(__nv_bfloat16* d_pool_k,
                         __nv_bfloat16* d_pool_v,
                         int32_t dst_page,
                         int32_t src_page,
                         cudaStream_t stream) {
    const size_t page_elems = (size_t)INK2_N_FULL_LOGICAL * INK2_KV_PAGE_TOKENS * INK2_HKV * INK2_D;
    const size_t page_bytes = page_elems * sizeof(__nv_bfloat16);
    cudaMemcpyAsync(d_pool_k + (size_t)dst_page * page_elems,
                    d_pool_k + (size_t)src_page * page_elems,
                    page_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_pool_v + (size_t)dst_page * page_elems,
                    d_pool_v + (size_t)src_page * page_elems,
                    page_bytes, cudaMemcpyDeviceToDevice, stream);
}

} /* namespace ink2 */
} /* namespace sparkles */
