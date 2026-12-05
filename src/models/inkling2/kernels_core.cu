/*
 * Bespoke SM121 Core CUDA Kernels for thinkingmachines/Inkling-2-Mini:
 *   - 1-pass 288-thread (9-warp) 128-bit vectorized embed_norm, BlockAttentionResidual,
 *     MessageGate prep, and RMSNorm (1-4 barriers instead of 35-75)
 *   - Coalesced 4-thread/row 256-bit MessageGate apply (M=1 decode + B_m=8 tiled prefill)
 *   - Tail-free 16-lane half-warp 256-bit L2::evict_first BF16 GEMVs + Split-K=3 ctrl.down
 *   - Vectorized Static & Dynamic ShortConvolution (k=4, exact tap orders & scales)
 *   - Vectorized Q/K/V/Rel L2Clip + LogScale + UnweightedRMSNorm + KV Store + RelLogits
 *   - SM121 BF16 Tensor-Core Tiled Shared-Memory FlashAttention (M>=16) for both
 *     Sliding (W=1024) and Full Paged KV, plus Multi-Warp / Split-K Decode Attention
 *   - Vectorized Residual helpers, Softcap, and 64-CTA Argmax
 */

#include "inkling2_common.cuh"
#include "inkling2_kernels.h"

namespace sparkles {
namespace ink2 {

/* ============================================================================
 * Local SM121 Helpers (kept local to kernels_core.cu for strict file ownership)
 * ============================================================================ */
static __device__ __forceinline__ float halfwarp_sum(float v) {
    const uint32_t mask = (threadIdx.x & 16u) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

static __device__ __forceinline__ void ld_nc_256b_u8(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
}

static __device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

static __device__ __forceinline__ float4 load_bf16x4_f32(const __nv_bfloat16* p) {
    const uint2 u = *(const uint2*)p;
    return make_float4(bf16x2_lo_f32(u.x), bf16x2_hi_f32(u.x),
                       bf16x2_lo_f32(u.y), bf16x2_hi_f32(u.y));
}

static __device__ __forceinline__ void load_bf16x8_f32(const __nv_bfloat16* p, float4& lo, float4& hi) {
    const uint4 u = *(const uint4*)p;
    lo = make_float4(bf16x2_lo_f32(u.x), bf16x2_hi_f32(u.x),
                     bf16x2_lo_f32(u.y), bf16x2_hi_f32(u.y));
    hi = make_float4(bf16x2_lo_f32(u.z), bf16x2_hi_f32(u.z),
                     bf16x2_lo_f32(u.w), bf16x2_hi_f32(u.w));
}

static __device__ __forceinline__ uint4 pack_bf16x8(const float4& lo, const float4& hi) {
    const uint2 a = pack_bf16x4(lo);
    const uint2 b = pack_bf16x4(hi);
    return make_uint4(a.x, a.y, b.x, b.y);
}

static __device__ __forceinline__ float dot4(const float4& a, const float4& b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

static __device__ __forceinline__ float dot8(const float4& a0, const float4& a1,
                                             const float4& b0, const float4& b1) {
    return fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b0.z, fmaf(a0.w, b0.w,
           fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, fmaf(a1.z, b1.z, a1.w * b1.w)))))));
}

static __device__ __forceinline__ float sum9(const float* s) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])) + s[8];
}

/* ============================================================================
 * 1. Embedding + Embed RMSNorm (288 threads = 9 warps, 8 elems/thread, 1-pass)
 * ============================================================================ */
__global__ void __launch_bounds__(288) k_embed_norm(const int32_t* __restrict__ tokens,
                                                    const __nv_bfloat16* __restrict__ embed,
                                                    const __nv_bfloat16* __restrict__ w,
                                                    __nv_bfloat16* __restrict__ out,
                                                    uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    int32_t tok = tokens[m];
    if (tok < 0 || (uint32_t)tok >= INK2_VOCAB_EMBED) tok = 0;

    const uint32_t tid = threadIdx.x;
    const uint32_t off8 = tid * 8u;
    const __nv_bfloat16* row = embed + (size_t)tok * INK2_H + off8;

    float4 v0, v1, w0, w1;
    load_bf16x8_f32(row, v0, v1);
    load_bf16x8_f32(w + off8, w0, w1);

    __shared__ float smem[9];
    float sq = warp_sum(dot8(v0, v1, v0, v1));
    if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
    __syncthreads();

    const float inv_rms = rsqrtf(sum9(smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    *(uint4*)(out + (size_t)m * INK2_H + off8) = pack_bf16x8(
        make_float4(v0.x * inv_rms * w0.x, v0.y * inv_rms * w0.y, v0.z * inv_rms * w0.z, v0.w * inv_rms * w0.w),
        make_float4(v1.x * inv_rms * w1.x, v1.y * inv_rms * w1.y, v1.z * inv_rms * w1.z, v1.w * inv_rms * w1.w));
}

void launch_embed_norm(const int32_t* d_tokens,
                       const __nv_bfloat16* d_embed,
                       const __nv_bfloat16* d_embed_norm_w,
                       __nv_bfloat16* d_out,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    k_embed_norm<<<M, 288, 0, stream>>>(d_tokens, d_embed, d_embed_norm_w, d_out, M);
}

/* ============================================================================
 * 2. 1-Pass 288-Thread (9-Warp) Register-Cached BlockAttentionResidual & Fused RMSNorm
 *    288 threads x 8 elems/thread = 2304 EXACT! 128-bit uint4/float4 loads/stores!
 *    Batches ALL warp reductions into 1 barrier (2-4 barriers total vs 35-75 before).
 * ============================================================================ */
struct BlockPtrList {
    const __nv_bfloat16* ptr[4];
};

__global__ void __launch_bounds__(288) k_block_attn_res(BlockPtrList bptrs,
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
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t off8 = tid * 8u;

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0a = z4, v0b = z4;
    float4 v1a = z4, v1b = z4;
    float4 v2a = z4, v2b = z4;
    float4 v3a = z4, v3b = z4;
    float4 vpa, vpb;

    if (num_blocks > 0u) load_bf16x8_f32(bptrs.ptr[0] + (size_t)m * INK2_H + off8, v0a, v0b);
    if (num_blocks > 1u) load_bf16x8_f32(bptrs.ptr[1] + (size_t)m * INK2_H + off8, v1a, v1b);
    if (num_blocks > 2u) load_bf16x8_f32(bptrs.ptr[2] + (size_t)m * INK2_H + off8, v2a, v2b);
    if (num_blocks > 3u) load_bf16x8_f32(bptrs.ptr[3] + (size_t)m * INK2_H + off8, v3a, v3b);
    if (partial_f32 != nullptr) {
        const float* pp = partial_f32 + (size_t)m * INK2_H + off8;
        vpa = *(const float4*)(pp);
        vpb = *(const float4*)(pp + 4u);
    } else {
        load_bf16x8_f32(partial_bf16 + (size_t)m * INK2_H + off8, vpa, vpb);
    }

    /* Fast path: num_q <= 4 (always true in Inkling-2-Mini: 1, 3, or 4) -> SINGLE barrier!
     * Always store partial (vp) at slot 4 so every index is a compile-time constant (STACK:0). */
    __shared__ float sm_ss[5][9];
    __shared__ float sm_dp[4][5][9];

    if (num_blocks > 0u) { float s = warp_sum(dot8(v0a, v0b, v0a, v0b)); if (lane == 0u) sm_ss[0][warp] = s; }
    if (num_blocks > 1u) { float s = warp_sum(dot8(v1a, v1b, v1a, v1b)); if (lane == 0u) sm_ss[1][warp] = s; }
    if (num_blocks > 2u) { float s = warp_sum(dot8(v2a, v2b, v2a, v2b)); if (lane == 0u) sm_ss[2][warp] = s; }
    if (num_blocks > 3u) { float s = warp_sum(dot8(v3a, v3b, v3a, v3b)); if (lane == 0u) sm_ss[3][warp] = s; }
    { float s = warp_sum(dot8(vpa, vpb, vpa, vpb)); if (lane == 0u) sm_ss[4][warp] = s; }

    const uint32_t nq_fast = (num_q <= 4u) ? num_q : 4u;
    for (uint32_t q = 0u; q < nq_fast; ++q) {
        const float* qp = queries + (size_t)q * INK2_H + off8;
        const float4 qa = *(const float4*)(qp);
        const float4 qb = *(const float4*)(qp + 4u);
        if (num_blocks > 0u) { float d = warp_sum(dot8(qa, qb, v0a, v0b)); if (lane == 0u) sm_dp[q][0][warp] = d; }
        if (num_blocks > 1u) { float d = warp_sum(dot8(qa, qb, v1a, v1b)); if (lane == 0u) sm_dp[q][1][warp] = d; }
        if (num_blocks > 2u) { float d = warp_sum(dot8(qa, qb, v2a, v2b)); if (lane == 0u) sm_dp[q][2][warp] = d; }
        if (num_blocks > 3u) { float d = warp_sum(dot8(qa, qb, v3a, v3b)); if (lane == 0u) sm_dp[q][3][warp] = d; }
        { float d = warp_sum(dot8(qa, qb, vpa, vpb)); if (lane == 0u) sm_dp[q][4][warp] = d; }
    }
    __syncthreads();

    const float ir0 = (num_blocks > 0u) ? rsqrtf(sum9(sm_ss[0]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir1 = (num_blocks > 1u) ? rsqrtf(sum9(sm_ss[1]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir2 = (num_blocks > 2u) ? rsqrtf(sum9(sm_ss[2]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir3 = (num_blocks > 3u) ? rsqrtf(sum9(sm_ss[3]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float irp = rsqrtf(sum9(sm_ss[4]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    for (uint32_t q = 0u; q < nq_fast; ++q) {
        const float lp = sum9(sm_dp[q][4]) * irp * INK2_INV_SQRT_H;
        const float l0 = (num_blocks > 0u) ? (sum9(sm_dp[q][0]) * ir0 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l1 = (num_blocks > 1u) ? (sum9(sm_dp[q][1]) * ir1 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l2 = (num_blocks > 2u) ? (sum9(sm_dp[q][2]) * ir2 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l3 = (num_blocks > 3u) ? (sum9(sm_dp[q][3]) * ir3 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float mx = fmaxf(lp, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
        const float ep = expf(lp - mx);
        const float e0 = (num_blocks > 0u) ? expf(l0 - mx) : 0.0f;
        const float e1 = (num_blocks > 1u) ? expf(l1 - mx) : 0.0f;
        const float e2 = (num_blocks > 2u) ? expf(l2 - mx) : 0.0f;
        const float e3 = (num_blocks > 3u) ? expf(l3 - mx) : 0.0f;
        const float inv_d = 1.0f / (ep + e0 + e1 + e2 + e3);

        const float wp = ep * inv_d * irp;
        float4 aa = make_float4(wp * vpa.x, wp * vpa.y, wp * vpa.z, wp * vpa.w);
        float4 ab = make_float4(wp * vpb.x, wp * vpb.y, wp * vpb.z, wp * vpb.w);
        if (num_blocks > 0u) {
            const float ws = e0 * inv_d * ir0;
            aa = make_float4(fmaf(ws, v0a.x, aa.x), fmaf(ws, v0a.y, aa.y), fmaf(ws, v0a.z, aa.z), fmaf(ws, v0a.w, aa.w));
            ab = make_float4(fmaf(ws, v0b.x, ab.x), fmaf(ws, v0b.y, ab.y), fmaf(ws, v0b.z, ab.z), fmaf(ws, v0b.w, ab.w));
        }
        if (num_blocks > 1u) {
            const float ws = e1 * inv_d * ir1;
            aa = make_float4(fmaf(ws, v1a.x, aa.x), fmaf(ws, v1a.y, aa.y), fmaf(ws, v1a.z, aa.z), fmaf(ws, v1a.w, aa.w));
            ab = make_float4(fmaf(ws, v1b.x, ab.x), fmaf(ws, v1b.y, ab.y), fmaf(ws, v1b.z, ab.z), fmaf(ws, v1b.w, ab.w));
        }
        if (num_blocks > 2u) {
            const float ws = e2 * inv_d * ir2;
            aa = make_float4(fmaf(ws, v2a.x, aa.x), fmaf(ws, v2a.y, aa.y), fmaf(ws, v2a.z, aa.z), fmaf(ws, v2a.w, aa.w));
            ab = make_float4(fmaf(ws, v2b.x, ab.x), fmaf(ws, v2b.y, ab.y), fmaf(ws, v2b.z, ab.z), fmaf(ws, v2b.w, ab.w));
        }
        if (num_blocks > 3u) {
            const float ws = e3 * inv_d * ir3;
            aa = make_float4(fmaf(ws, v3a.x, aa.x), fmaf(ws, v3a.y, aa.y), fmaf(ws, v3a.z, aa.z), fmaf(ws, v3a.w, aa.w));
            ab = make_float4(fmaf(ws, v3b.x, ab.x), fmaf(ws, v3b.y, ab.y), fmaf(ws, v3b.z, ab.z), fmaf(ws, v3b.w, ab.w));
        }
        float* dst = out + ((size_t)q * M + m) * INK2_H + off8;
        *(float4*)(dst)      = aa;
        *(float4*)(dst + 4u) = ab;
    }

    /* Fallback if num_q > 4 */
    for (uint32_t q = nq_fast; q < num_q; ++q) {
        __syncthreads();
        const float* qp = queries + (size_t)q * INK2_H + off8;
        const float4 qa = *(const float4*)(qp);
        const float4 qb = *(const float4*)(qp + 4u);
        if (num_blocks > 0u) { float d = warp_sum(dot8(qa, qb, v0a, v0b)); if (lane == 0u) sm_dp[0][0][warp] = d; }
        if (num_blocks > 1u) { float d = warp_sum(dot8(qa, qb, v1a, v1b)); if (lane == 0u) sm_dp[0][1][warp] = d; }
        if (num_blocks > 2u) { float d = warp_sum(dot8(qa, qb, v2a, v2b)); if (lane == 0u) sm_dp[0][2][warp] = d; }
        if (num_blocks > 3u) { float d = warp_sum(dot8(qa, qb, v3a, v3b)); if (lane == 0u) sm_dp[0][3][warp] = d; }
        { float d = warp_sum(dot8(qa, qb, vpa, vpb)); if (lane == 0u) sm_dp[0][4][warp] = d; }
        __syncthreads();

        const float lp = sum9(sm_dp[0][4]) * irp * INK2_INV_SQRT_H;
        const float l0 = (num_blocks > 0u) ? (sum9(sm_dp[0][0]) * ir0 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l1 = (num_blocks > 1u) ? (sum9(sm_dp[0][1]) * ir1 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l2 = (num_blocks > 2u) ? (sum9(sm_dp[0][2]) * ir2 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l3 = (num_blocks > 3u) ? (sum9(sm_dp[0][3]) * ir3 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float mx = fmaxf(lp, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
        const float ep = expf(lp - mx);
        const float e0 = (num_blocks > 0u) ? expf(l0 - mx) : 0.0f;
        const float e1 = (num_blocks > 1u) ? expf(l1 - mx) : 0.0f;
        const float e2 = (num_blocks > 2u) ? expf(l2 - mx) : 0.0f;
        const float e3 = (num_blocks > 3u) ? expf(l3 - mx) : 0.0f;
        const float inv_d = 1.0f / (ep + e0 + e1 + e2 + e3);

        const float wp = ep * inv_d * irp;
        float4 aa = make_float4(wp * vpa.x, wp * vpa.y, wp * vpa.z, wp * vpa.w);
        float4 ab = make_float4(wp * vpb.x, wp * vpb.y, wp * vpb.z, wp * vpb.w);
        if (num_blocks > 0u) { const float ws = e0 * inv_d * ir0; aa = make_float4(fmaf(ws, v0a.x, aa.x), fmaf(ws, v0a.y, aa.y), fmaf(ws, v0a.z, aa.z), fmaf(ws, v0a.w, aa.w)); ab = make_float4(fmaf(ws, v0b.x, ab.x), fmaf(ws, v0b.y, ab.y), fmaf(ws, v0b.z, ab.z), fmaf(ws, v0b.w, ab.w)); }
        if (num_blocks > 1u) { const float ws = e1 * inv_d * ir1; aa = make_float4(fmaf(ws, v1a.x, aa.x), fmaf(ws, v1a.y, aa.y), fmaf(ws, v1a.z, aa.z), fmaf(ws, v1a.w, aa.w)); ab = make_float4(fmaf(ws, v1b.x, ab.x), fmaf(ws, v1b.y, ab.y), fmaf(ws, v1b.z, ab.z), fmaf(ws, v1b.w, ab.w)); }
        if (num_blocks > 2u) { const float ws = e2 * inv_d * ir2; aa = make_float4(fmaf(ws, v2a.x, aa.x), fmaf(ws, v2a.y, aa.y), fmaf(ws, v2a.z, aa.z), fmaf(ws, v2a.w, aa.w)); ab = make_float4(fmaf(ws, v2b.x, ab.x), fmaf(ws, v2b.y, ab.y), fmaf(ws, v2b.z, ab.z), fmaf(ws, v2b.w, ab.w)); }
        if (num_blocks > 3u) { const float ws = e3 * inv_d * ir3; aa = make_float4(fmaf(ws, v3a.x, aa.x), fmaf(ws, v3a.y, aa.y), fmaf(ws, v3a.z, aa.z), fmaf(ws, v3a.w, aa.w)); ab = make_float4(fmaf(ws, v3b.x, ab.x), fmaf(ws, v3b.y, ab.y), fmaf(ws, v3b.z, ab.z), fmaf(ws, v3b.w, ab.w)); }
        float* dst = out + ((size_t)q * M + m) * INK2_H + off8;
        *(float4*)(dst)      = aa;
        *(float4*)(dst + 4u) = ab;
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
    k_block_attn_res<<<M, 288, 0, stream>>>(
        list, num_blocks, d_partial_f32, d_partial_bf16, d_queries, num_q, d_out, M);
}

/* Fused 1-query BlockAttentionResidual + RMSNorm -> BF16 (ONLY 2 barriers!) */
__global__ void __launch_bounds__(288) k_block_attn_res_rmsnorm(BlockPtrList bptrs,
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
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t off8 = tid * 8u;

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0a = z4, v0b = z4;
    float4 v1a = z4, v1b = z4;
    float4 v2a = z4, v2b = z4;
    float4 v3a = z4, v3b = z4;
    float4 vpa, vpb;

    if (num_blocks > 0u) load_bf16x8_f32(bptrs.ptr[0] + (size_t)m * INK2_H + off8, v0a, v0b);
    if (num_blocks > 1u) load_bf16x8_f32(bptrs.ptr[1] + (size_t)m * INK2_H + off8, v1a, v1b);
    if (num_blocks > 2u) load_bf16x8_f32(bptrs.ptr[2] + (size_t)m * INK2_H + off8, v2a, v2b);
    if (num_blocks > 3u) load_bf16x8_f32(bptrs.ptr[3] + (size_t)m * INK2_H + off8, v3a, v3b);
    if (partial_f32 != nullptr) {
        const float* pp = partial_f32 + (size_t)m * INK2_H + off8;
        vpa = *(const float4*)(pp);
        vpb = *(const float4*)(pp + 4u);
    } else {
        load_bf16x8_f32(partial_bf16 + (size_t)m * INK2_H + off8, vpa, vpb);
    }
    const float4 qa = *(const float4*)(query + off8);
    const float4 qb = *(const float4*)(query + off8 + 4u);

    __shared__ float sm_ss[5][9];
    __shared__ float sm_dp[5][9];
    __shared__ float sm_out[9];

    if (num_blocks > 0u) {
        float s = warp_sum(dot8(v0a, v0b, v0a, v0b));
        float d = warp_sum(dot8(qa, qb, v0a, v0b));
        if (lane == 0u) { sm_ss[0][warp] = s; sm_dp[0][warp] = d; }
    }
    if (num_blocks > 1u) {
        float s = warp_sum(dot8(v1a, v1b, v1a, v1b));
        float d = warp_sum(dot8(qa, qb, v1a, v1b));
        if (lane == 0u) { sm_ss[1][warp] = s; sm_dp[1][warp] = d; }
    }
    if (num_blocks > 2u) {
        float s = warp_sum(dot8(v2a, v2b, v2a, v2b));
        float d = warp_sum(dot8(qa, qb, v2a, v2b));
        if (lane == 0u) { sm_ss[2][warp] = s; sm_dp[2][warp] = d; }
    }
    if (num_blocks > 3u) {
        float s = warp_sum(dot8(v3a, v3b, v3a, v3b));
        float d = warp_sum(dot8(qa, qb, v3a, v3b));
        if (lane == 0u) { sm_ss[3][warp] = s; sm_dp[3][warp] = d; }
    }
    {
        float s = warp_sum(dot8(vpa, vpb, vpa, vpb));
        float d = warp_sum(dot8(qa, qb, vpa, vpb));
        if (lane == 0u) { sm_ss[4][warp] = s; sm_dp[4][warp] = d; }
    }
    __syncthreads();

    const float ir0 = (num_blocks > 0u) ? rsqrtf(sum9(sm_ss[0]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir1 = (num_blocks > 1u) ? rsqrtf(sum9(sm_ss[1]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir2 = (num_blocks > 2u) ? rsqrtf(sum9(sm_ss[2]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir3 = (num_blocks > 3u) ? rsqrtf(sum9(sm_ss[3]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float irp = rsqrtf(sum9(sm_ss[4]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    const float lp = sum9(sm_dp[4]) * irp * INK2_INV_SQRT_H;
    const float l0 = (num_blocks > 0u) ? (sum9(sm_dp[0]) * ir0 * INK2_INV_SQRT_H) : -FLT_MAX;
    const float l1 = (num_blocks > 1u) ? (sum9(sm_dp[1]) * ir1 * INK2_INV_SQRT_H) : -FLT_MAX;
    const float l2 = (num_blocks > 2u) ? (sum9(sm_dp[2]) * ir2 * INK2_INV_SQRT_H) : -FLT_MAX;
    const float l3 = (num_blocks > 3u) ? (sum9(sm_dp[3]) * ir3 * INK2_INV_SQRT_H) : -FLT_MAX;
    const float mx = fmaxf(lp, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
    const float ep = expf(lp - mx);
    const float e0 = (num_blocks > 0u) ? expf(l0 - mx) : 0.0f;
    const float e1 = (num_blocks > 1u) ? expf(l1 - mx) : 0.0f;
    const float e2 = (num_blocks > 2u) ? expf(l2 - mx) : 0.0f;
    const float e3 = (num_blocks > 3u) ? expf(l3 - mx) : 0.0f;
    const float inv_d = 1.0f / (ep + e0 + e1 + e2 + e3);

    const float wp = ep * inv_d * irp;
    float4 aa = make_float4(wp * vpa.x, wp * vpa.y, wp * vpa.z, wp * vpa.w);
    float4 ab = make_float4(wp * vpb.x, wp * vpb.y, wp * vpb.z, wp * vpb.w);
    if (num_blocks > 0u) {
        const float ws = e0 * inv_d * ir0;
        aa = make_float4(fmaf(ws, v0a.x, aa.x), fmaf(ws, v0a.y, aa.y), fmaf(ws, v0a.z, aa.z), fmaf(ws, v0a.w, aa.w));
        ab = make_float4(fmaf(ws, v0b.x, ab.x), fmaf(ws, v0b.y, ab.y), fmaf(ws, v0b.z, ab.z), fmaf(ws, v0b.w, ab.w));
    }
    if (num_blocks > 1u) {
        const float ws = e1 * inv_d * ir1;
        aa = make_float4(fmaf(ws, v1a.x, aa.x), fmaf(ws, v1a.y, aa.y), fmaf(ws, v1a.z, aa.z), fmaf(ws, v1a.w, aa.w));
        ab = make_float4(fmaf(ws, v1b.x, ab.x), fmaf(ws, v1b.y, ab.y), fmaf(ws, v1b.z, ab.z), fmaf(ws, v1b.w, ab.w));
    }
    if (num_blocks > 2u) {
        const float ws = e2 * inv_d * ir2;
        aa = make_float4(fmaf(ws, v2a.x, aa.x), fmaf(ws, v2a.y, aa.y), fmaf(ws, v2a.z, aa.z), fmaf(ws, v2a.w, aa.w));
        ab = make_float4(fmaf(ws, v2b.x, ab.x), fmaf(ws, v2b.y, ab.y), fmaf(ws, v2b.z, ab.z), fmaf(ws, v2b.w, ab.w));
    }
    if (num_blocks > 3u) {
        const float ws = e3 * inv_d * ir3;
        aa = make_float4(fmaf(ws, v3a.x, aa.x), fmaf(ws, v3a.y, aa.y), fmaf(ws, v3a.z, aa.z), fmaf(ws, v3a.w, aa.w));
        ab = make_float4(fmaf(ws, v3b.x, ab.x), fmaf(ws, v3b.y, ab.y), fmaf(ws, v3b.z, ab.z), fmaf(ws, v3b.w, ab.w));
    }

    float sq_o = warp_sum(dot8(aa, ab, aa, ab));
    if (lane == 0u) sm_out[warp] = sq_o;
    float4 nwa, nwb;
    load_bf16x8_f32(norm_w + off8, nwa, nwb);
    __syncthreads();

    const float ir_out = rsqrtf(sum9(sm_out) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    *(uint4*)(out + (size_t)m * INK2_H + off8) = pack_bf16x8(
        make_float4(aa.x * ir_out * nwa.x, aa.y * ir_out * nwa.y, aa.z * ir_out * nwa.z, aa.w * ir_out * nwa.w),
        make_float4(ab.x * ir_out * nwb.x, ab.y * ir_out * nwb.y, ab.z * ir_out * nwb.z, ab.w * ir_out * nwb.w));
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
    k_block_attn_res_rmsnorm<<<M, 288, 0, stream>>>(
        list, num_blocks, d_partial_f32, d_partial_bf16, d_query, d_norm_w, d_out, M);
}

/* Fused 3-query BlockAttentionResidual + 3x RMSNorm (4 barriers total vs 75 before!) */
__global__ void __launch_bounds__(288) k_block_attn_res_3q_rmsnorm(BlockPtrList bptrs,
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
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t off8 = tid * 8u;

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v0a = z4, v0b = z4;
    float4 v1a = z4, v1b = z4;
    float4 v2a = z4, v2b = z4;
    float4 v3a = z4, v3b = z4;
    float4 vpa, vpb;

    if (num_blocks > 0u) load_bf16x8_f32(bptrs.ptr[0] + (size_t)m * INK2_H + off8, v0a, v0b);
    if (num_blocks > 1u) load_bf16x8_f32(bptrs.ptr[1] + (size_t)m * INK2_H + off8, v1a, v1b);
    if (num_blocks > 2u) load_bf16x8_f32(bptrs.ptr[2] + (size_t)m * INK2_H + off8, v2a, v2b);
    if (num_blocks > 3u) load_bf16x8_f32(bptrs.ptr[3] + (size_t)m * INK2_H + off8, v3a, v3b);
    load_bf16x8_f32(partial_bf16 + (size_t)m * INK2_H + off8, vpa, vpb);

    __shared__ float sm_ss[5][9];
    __shared__ float sm_dp[3][5][9];
    __shared__ float sm_out[3][9];

    if (num_blocks > 0u) { float s = warp_sum(dot8(v0a, v0b, v0a, v0b)); if (lane == 0u) sm_ss[0][warp] = s; }
    if (num_blocks > 1u) { float s = warp_sum(dot8(v1a, v1b, v1a, v1b)); if (lane == 0u) sm_ss[1][warp] = s; }
    if (num_blocks > 2u) { float s = warp_sum(dot8(v2a, v2b, v2a, v2b)); if (lane == 0u) sm_ss[2][warp] = s; }
    if (num_blocks > 3u) { float s = warp_sum(dot8(v3a, v3b, v3a, v3b)); if (lane == 0u) sm_ss[3][warp] = s; }
    { float s = warp_sum(dot8(vpa, vpb, vpa, vpb)); if (lane == 0u) sm_ss[4][warp] = s; }

    #pragma unroll
    for (uint32_t q = 0u; q < 3u; ++q) {
        const float* qp = queries + (size_t)q * INK2_H + off8;
        const float4 qa = *(const float4*)(qp);
        const float4 qb = *(const float4*)(qp + 4u);
        if (num_blocks > 0u) { float d = warp_sum(dot8(qa, qb, v0a, v0b)); if (lane == 0u) sm_dp[q][0][warp] = d; }
        if (num_blocks > 1u) { float d = warp_sum(dot8(qa, qb, v1a, v1b)); if (lane == 0u) sm_dp[q][1][warp] = d; }
        if (num_blocks > 2u) { float d = warp_sum(dot8(qa, qb, v2a, v2b)); if (lane == 0u) sm_dp[q][2][warp] = d; }
        if (num_blocks > 3u) { float d = warp_sum(dot8(qa, qb, v3a, v3b)); if (lane == 0u) sm_dp[q][3][warp] = d; }
        { float d = warp_sum(dot8(qa, qb, vpa, vpb)); if (lane == 0u) sm_dp[q][4][warp] = d; }
    }
    __syncthreads();

    const float ir0 = (num_blocks > 0u) ? rsqrtf(sum9(sm_ss[0]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir1 = (num_blocks > 1u) ? rsqrtf(sum9(sm_ss[1]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir2 = (num_blocks > 2u) ? rsqrtf(sum9(sm_ss[2]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float ir3 = (num_blocks > 3u) ? rsqrtf(sum9(sm_ss[3]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS) : 0.0f;
    const float irp = rsqrtf(sum9(sm_ss[4]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    for (uint32_t q = 0u; q < 3u; ++q) {
        const float lp = sum9(sm_dp[q][4]) * irp * INK2_INV_SQRT_H;
        const float l0 = (num_blocks > 0u) ? (sum9(sm_dp[q][0]) * ir0 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l1 = (num_blocks > 1u) ? (sum9(sm_dp[q][1]) * ir1 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l2 = (num_blocks > 2u) ? (sum9(sm_dp[q][2]) * ir2 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float l3 = (num_blocks > 3u) ? (sum9(sm_dp[q][3]) * ir3 * INK2_INV_SQRT_H) : -FLT_MAX;
        const float mx = fmaxf(lp, fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
        const float ep = expf(lp - mx);
        const float e0 = (num_blocks > 0u) ? expf(l0 - mx) : 0.0f;
        const float e1 = (num_blocks > 1u) ? expf(l1 - mx) : 0.0f;
        const float e2 = (num_blocks > 2u) ? expf(l2 - mx) : 0.0f;
        const float e3 = (num_blocks > 3u) ? expf(l3 - mx) : 0.0f;
        const float inv_d = 1.0f / (ep + e0 + e1 + e2 + e3);

        const float wp = ep * inv_d * irp;
        float4 aa = make_float4(wp * vpa.x, wp * vpa.y, wp * vpa.z, wp * vpa.w);
        float4 ab = make_float4(wp * vpb.x, wp * vpb.y, wp * vpb.z, wp * vpb.w);
        if (num_blocks > 0u) { const float ws = e0 * inv_d * ir0; aa = make_float4(fmaf(ws, v0a.x, aa.x), fmaf(ws, v0a.y, aa.y), fmaf(ws, v0a.z, aa.z), fmaf(ws, v0a.w, aa.w)); ab = make_float4(fmaf(ws, v0b.x, ab.x), fmaf(ws, v0b.y, ab.y), fmaf(ws, v0b.z, ab.z), fmaf(ws, v0b.w, ab.w)); }
        if (num_blocks > 1u) { const float ws = e1 * inv_d * ir1; aa = make_float4(fmaf(ws, v1a.x, aa.x), fmaf(ws, v1a.y, aa.y), fmaf(ws, v1a.z, aa.z), fmaf(ws, v1a.w, aa.w)); ab = make_float4(fmaf(ws, v1b.x, ab.x), fmaf(ws, v1b.y, ab.y), fmaf(ws, v1b.z, ab.z), fmaf(ws, v1b.w, ab.w)); }
        if (num_blocks > 2u) { const float ws = e2 * inv_d * ir2; aa = make_float4(fmaf(ws, v2a.x, aa.x), fmaf(ws, v2a.y, aa.y), fmaf(ws, v2a.z, aa.z), fmaf(ws, v2a.w, aa.w)); ab = make_float4(fmaf(ws, v2b.x, ab.x), fmaf(ws, v2b.y, ab.y), fmaf(ws, v2b.z, ab.z), fmaf(ws, v2b.w, ab.w)); }
        if (num_blocks > 3u) { const float ws = e3 * inv_d * ir3; aa = make_float4(fmaf(ws, v3a.x, aa.x), fmaf(ws, v3a.y, aa.y), fmaf(ws, v3a.z, aa.z), fmaf(ws, v3a.w, aa.w)); ab = make_float4(fmaf(ws, v3b.x, ab.x), fmaf(ws, v3b.y, ab.y), fmaf(ws, v3b.z, ab.z), fmaf(ws, v3b.w, ab.w)); }

        float sq_o = warp_sum(dot8(aa, ab, aa, ab));
        if (lane == 0u) sm_out[q][warp] = sq_o;
        const __nv_bfloat16* nw_ptr = (q == 0u) ? qw : (q == 1u) ? kw : vw;
        __nv_bfloat16* dst_ptr = (q == 0u) ? q_out : (q == 1u) ? k_out : v_out;
        float4 nwa, nwb;
        load_bf16x8_f32(nw_ptr + off8, nwa, nwb);
        __syncthreads();

        const float ir_out = rsqrtf(sum9(sm_out[q]) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
        *(uint4*)(dst_ptr + (size_t)m * INK2_H + off8) = pack_bf16x8(
            make_float4(aa.x * ir_out * nwa.x, aa.y * ir_out * nwa.y, aa.z * ir_out * nwa.z, aa.w * ir_out * nwa.w),
            make_float4(ab.x * ir_out * nwb.x, ab.y * ir_out * nwb.y, ab.z * ir_out * nwb.z, ab.w * ir_out * nwb.w));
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
    k_block_attn_res_3q_rmsnorm<<<M, 288, 0, stream>>>(
        list, num_blocks, d_partial_bf16, d_queries, d_qw, d_kw, d_vw, d_q_out, d_k_out, d_v_out, M);
}

/* ============================================================================
 * 3. MessageGate: 1-Pass 288-Thread Prep + Coalesced 4-Thread/Row 256-bit Apply
 * ============================================================================ */
__global__ void __launch_bounds__(288) k_message_gate_prep(const float* __restrict__ h,
                                                           const float* __restrict__ m_in,
                                                           __nv_bfloat16* __restrict__ cat_out,
                                                           uint32_t M) {
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t off8 = tid * 8u;

    const float* hp = h + (size_t)tok * INK2_H + off8;
    const float* mp = m_in + (size_t)tok * INK2_H + off8;
    const float4 ha = *(const float4*)(hp);
    const float4 hb = *(const float4*)(hp + 4u);
    const float4 ma = *(const float4*)(mp);
    const float4 mb = *(const float4*)(mp + 4u);

    __shared__ float sm_h[9];
    __shared__ float sm_m[9];
    float sq_h = warp_sum(dot8(ha, hb, ha, hb));
    float sq_m = warp_sum(dot8(ma, mb, ma, mb));
    if ((tid & 31u) == 0u) {
        sm_h[tid >> 5] = sq_h;
        sm_m[tid >> 5] = sq_m;
    }
    __syncthreads();

    const float ir_h = rsqrtf(sum9(sm_h) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    const float ir_m = rsqrtf(sum9(sm_m) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);

    __nv_bfloat16* dst = cat_out + (size_t)tok * (2u * INK2_H) + off8;
    *(uint4*)(dst) = pack_bf16x8(
        make_float4(ha.x * ir_h, ha.y * ir_h, ha.z * ir_h, ha.w * ir_h),
        make_float4(hb.x * ir_h, hb.y * ir_h, hb.z * ir_h, hb.w * ir_h));
    *(uint4*)(dst + INK2_H) = pack_bf16x8(
        make_float4(ma.x * ir_m, ma.y * ir_m, ma.z * ir_m, ma.w * ir_m),
        make_float4(mb.x * ir_m, mb.y * ir_m, mb.z * ir_m, mb.w * ir_m));
}

void launch_message_gate_prep(const float* d_h,
                              const float* d_m,
                              __nv_bfloat16* d_cat_normed,
                              uint32_t M,
                              cudaStream_t stream) {
    if (M == 0u) return;
    k_message_gate_prep<<<M, 288, 0, stream>>>(d_h, d_m, d_cat_normed, M);
}

/* M==1 fast path: 4 threads per row, 256-bit coalesced loads -> 16 rows/CTA, 144 CTAs = 3x48 SMs.
 * Reads z[0..63] (256B = 2 cache lines) directly via __ldg -> ZERO SMEM, ZERO __syncthreads()! */
__global__ void __launch_bounds__(64) k_message_gate_apply_m1(const float* __restrict__ h,
                                                              const float* __restrict__ m_in,
                                                              const float* __restrict__ z,
                                                              const __nv_bfloat16* __restrict__ w_forget,
                                                              const __nv_bfloat16* __restrict__ w_gain,
                                                              float* __restrict__ out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t row = blockIdx.x * 16u + (tid >> 2);
    const uint32_t g4  = tid & 3u;
    const uint32_t k0  = g4 * 16u;

    const uint64_t pol = l2_evict_first_policy();
    uint4 fa, fb, ga, gb;
    ld_evict_first_256b_u8(w_forget + (size_t)row * INK2_GATE_RANK + k0, pol, fa, fb);
    ld_evict_first_256b_u8(w_gain   + (size_t)row * INK2_GATE_RANK + k0, pol, ga, gb);

    const float4 z0 = __ldg((const float4*)(z + k0));
    const float4 z1 = __ldg((const float4*)(z + k0 + 4u));
    const float4 z2 = __ldg((const float4*)(z + k0 + 8u));
    const float4 z3 = __ldg((const float4*)(z + k0 + 12u));

    float df = bf16_oct_dot(fa, z0, z1) + bf16_oct_dot(fb, z2, z3);
    float dg = bf16_oct_dot(ga, z0, z1) + bf16_oct_dot(gb, z2, z3);

    const uint32_t gmask = 0xfu << ((tid & 28u));
    df += __shfl_xor_sync(gmask, df, 2);
    df += __shfl_xor_sync(gmask, df, 1);
    dg += __shfl_xor_sync(gmask, dg, 2);
    dg += __shfl_xor_sync(gmask, dg, 1);

    if (g4 == 0u) {
        const float fg = tanhf(df);
        const float mg = tanhf(dg);
        out[row] = (1.0f - fg) * h[row] + mg * m_in[row];
    }
}

/* M>1 tiled path: loads w_forget/w_gain ONCE per row and reuses across up to 8 tokens! */
__global__ void __launch_bounds__(64) k_message_gate_apply_tiled(const float* __restrict__ h,
                                                                 const float* __restrict__ m_in,
                                                                 const float* __restrict__ z,
                                                                 const __nv_bfloat16* __restrict__ w_forget,
                                                                 const __nv_bfloat16* __restrict__ w_gain,
                                                                 float* __restrict__ out,
                                                                 uint32_t M) {
    const uint32_t tok_base = blockIdx.y * 8u;
    const uint32_t bm = (tok_base + 8u <= M) ? 8u : (M - tok_base);
    const uint32_t tid = threadIdx.x;

    __shared__ float sz[8][INK2_GATE_RANK];
    for (uint32_t t = 0u; t < bm; ++t) {
        sz[t][tid] = z[(size_t)(tok_base + t) * INK2_GATE_RANK + tid];
    }
    __syncthreads();

    const uint32_t row = blockIdx.x * 16u + (tid >> 2);
    const uint32_t g4  = tid & 3u;
    const uint32_t k0  = g4 * 16u;

    const uint64_t pol = l2_evict_first_policy();
    uint4 fa, fb, ga, gb;
    ld_evict_first_256b_u8(w_forget + (size_t)row * INK2_GATE_RANK + k0, pol, fa, fb);
    ld_evict_first_256b_u8(w_gain   + (size_t)row * INK2_GATE_RANK + k0, pol, ga, gb);

    for (uint32_t t = 0u; t < bm; ++t) {
        const float4 z0 = *(const float4*)(sz[t] + k0);
        const float4 z1 = *(const float4*)(sz[t] + k0 + 4u);
        const float4 z2 = *(const float4*)(sz[t] + k0 + 8u);
        const float4 z3 = *(const float4*)(sz[t] + k0 + 12u);

        float df = bf16_oct_dot(fa, z0, z1) + bf16_oct_dot(fb, z2, z3);
        float dg = bf16_oct_dot(ga, z0, z1) + bf16_oct_dot(gb, z2, z3);

        df += __shfl_xor_sync(0xffffffffu, df, 2);
        df += __shfl_xor_sync(0xffffffffu, df, 1);
        dg += __shfl_xor_sync(0xffffffffu, dg, 2);
        dg += __shfl_xor_sync(0xffffffffu, dg, 1);

        if (g4 == 0u) {
            const size_t idx = (size_t)(tok_base + t) * INK2_H + row;
            const float fg = tanhf(df);
            const float mg = tanhf(dg);
            out[idx] = (1.0f - fg) * h[idx] + mg * m_in[idx];
        }
    }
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
    constexpr uint32_t n_ctas_x = INK2_H / 16u; /* 144 = 3 * 48 SMs */
    if (M == 1u) {
        k_message_gate_apply_m1<<<n_ctas_x, 64, 0, stream>>>(
            d_h, d_m, d_z, d_w_forget, d_w_gain, d_out);
    } else {
        dim3 grid(n_ctas_x, (M + 7u) / 8u);
        k_message_gate_apply_tiled<<<grid, 64, 0, stream>>>(
            d_h, d_m, d_z, d_w_forget, d_w_gain, d_out, M);
    }
}

/* ============================================================================
 * 4. 1-Pass 288-Thread Vectorized RMSNorm (plain w * x / rms(x), NOT 1+w)
 * ============================================================================ */
template <typename InT>
__global__ void __launch_bounds__(288) k_rmsnorm(const InT* __restrict__ in,
                                                 const __nv_bfloat16* __restrict__ w,
                                                 __nv_bfloat16* __restrict__ out,
                                                 uint32_t M) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t off8 = tid * 8u;

    float4 v0, v1, w0, w1;
    if constexpr (sizeof(InT) == 4) {
        const float* src = (const float*)in + (size_t)m * INK2_H + off8;
        v0 = *(const float4*)(src);
        v1 = *(const float4*)(src + 4u);
    } else {
        load_bf16x8_f32((const __nv_bfloat16*)in + (size_t)m * INK2_H + off8, v0, v1);
    }
    load_bf16x8_f32(w + off8, w0, w1);

    __shared__ float smem[9];
    float sq = warp_sum(dot8(v0, v1, v0, v1));
    if ((tid & 31u) == 0u) smem[tid >> 5] = sq;
    __syncthreads();

    const float ir = rsqrtf(sum9(smem) * (1.0f / (float)INK2_H) + INK2_RMS_EPS);
    *(uint4*)(out + (size_t)m * INK2_H + off8) = pack_bf16x8(
        make_float4(v0.x * ir * w0.x, v0.y * ir * w0.y, v0.z * ir * w0.z, v0.w * ir * w0.w),
        make_float4(v1.x * ir * w1.x, v1.y * ir * w1.y, v1.z * ir * w1.z, v1.w * ir * w1.w));
}

void launch_rmsnorm_f32_to_bf16(const float* d_in,
                                const __nv_bfloat16* d_w,
                                __nv_bfloat16* d_out,
                                uint32_t M,
                                cudaStream_t stream) {
    if (M == 0u) return;
    k_rmsnorm<float><<<M, 288, 0, stream>>>(d_in, d_w, d_out, M);
}

void launch_rmsnorm_bf16_to_bf16(const __nv_bfloat16* d_in,
                                 const __nv_bfloat16* d_w,
                                 __nv_bfloat16* d_out,
                                 uint32_t M,
                                 cudaStream_t stream) {
    if (M == 0u) return;
    k_rmsnorm<__nv_bfloat16><<<M, 288, 0, stream>>>(d_in, d_w, d_out, M);
}

/* ============================================================================
 * 5. Tail-Free 16-Lane Half-Warp 256-bit L2::evict_first BF16 GEMV & Fused Projections
 *    16 lanes x 16 BF16 = 256 BF16/iter -> EXACT division for K=2304 (9), 3072 (12), 4608 (18)!
 * ============================================================================ */

/* Static scratch for deterministic single-pass Split-K=3 ctrl.down (N<=128, M==1) */
static __device__ float    g_smalln_partial[128 * 3];
static __device__ uint32_t g_smalln_cnt[128];

/* Full-warp (32-lane) 4-row-per-warp 128-bit L2::evict_first BF16 GEMV (128 threads = 16 rows/CTA):
 *   32 lanes x 8 BF16 (uint4 = 16B) = 256 BF16/iter (512B contiguous per warp) -> ZERO tail for K=2304 (9) & 3072 (12)!
 *   4 rows/warp shares 1 activation uint4 across 4 rows (4x activation reuse + 4x DRAM MLP). */
template <typename OutT, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_bf16_gemv_4row_fw_fixed(const __nv_bfloat16* __restrict__ x,
                                                                 const __nv_bfloat16* __restrict__ w,
                                                                 OutT* __restrict__ y,
                                                                 uint32_t M, uint32_t N) {
    const uint32_t warp = threadIdx.x >> 5;   /* 0..3 */
    const uint32_t lane = threadIdx.x & 31u;  /* 0..31 */
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 4u;
    const uint32_t m    = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const uint32_t r2 = r0 + 2u;
    const uint32_t r3 = r0 + 3u;
    const bool h1 = (r1 < N), h2 = (r2 < N), h3 = (r3 < N);

    const __nv_bfloat16* xp  = x + (size_t)m * K_FIXED;
    const __nv_bfloat16* wp0 = w + (size_t)r0 * K_FIXED;
    const __nv_bfloat16* wp1 = h1 ? (wp0 + K_FIXED)      : wp0;
    const __nv_bfloat16* wp2 = h2 ? (wp0 + 2u * K_FIXED) : wp0;
    const __nv_bfloat16* wp3 = h3 ? (wp0 + 3u * K_FIXED) : wp0;
    const uint64_t pol = l2_evict_first_policy();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    constexpr uint32_t ITERS = K_FIXED / 256u;
    #pragma unroll 1
    for (uint32_t it = 0u; it < ITERS; ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 xv = __ldg((const uint4*)(xp + k));
        const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
        const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
        const uint4 w2 = ld_evict_first_u4(wp2 + k, pol);
        const uint4 w3 = ld_evict_first_u4(wp3 + k, pol);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                      bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                      bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
        a0 += bf16_oct_dot(w0, x0, x1);
        a1 += bf16_oct_dot(w1, x0, x1);
        a2 += bf16_oct_dot(w2, x0, x1);
        a3 += bf16_oct_dot(w3, x0, x1);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0u) {
        const size_t base = (size_t)m * N;
        if constexpr (sizeof(OutT) == 4) {
            y[base + r0] = a0;
            if (h1) y[base + r1] = a1;
            if (h2) y[base + r2] = a2;
            if (h3) y[base + r3] = a3;
        } else {
            y[base + r0] = f32_to_bf16(a0);
            if (h1) y[base + r1] = f32_to_bf16(a1);
            if (h2) y[base + r2] = f32_to_bf16(a2);
            if (h3) y[base + r3] = f32_to_bf16(a3);
        }
    }
}

/* Full-warp (32-lane) 2-row-per-warp 128-bit L2::evict_first unroll-3 BF16 GEMV for giant N (lm_head: 241.9 GB/s) */
template <typename OutT, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_bf16_gemv_2row_fw_u3_fixed(const __nv_bfloat16* __restrict__ x,
                                                                    const __nv_bfloat16* __restrict__ w,
                                                                    OutT* __restrict__ y,
                                                                    uint32_t M, uint32_t N) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t m    = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < N);

    const __nv_bfloat16* xp  = x + (size_t)m * K_FIXED;
    const __nv_bfloat16* wp0 = w + (size_t)r0 * K_FIXED;
    const __nv_bfloat16* wp1 = has_r1 ? (wp0 + K_FIXED) : wp0;
    const uint64_t pol = l2_evict_first_policy();

    float a0 = 0.0f, a1 = 0.0f;
    constexpr uint32_t ITERS = K_FIXED / 256u;
    #pragma unroll 3
    for (uint32_t it = 0u; it < ITERS; ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 xv = __ldg((const uint4*)(xp + k));
        const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
        const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                      bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                      bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
        a0 += bf16_oct_dot(w0, x0, x1);
        a1 += bf16_oct_dot(w1, x0, x1);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0u) {
        const size_t base = (size_t)m * N;
        if constexpr (sizeof(OutT) == 4) {
            y[base + r0] = a0;
            if (has_r1) y[base + r1] = a1;
        } else {
            y[base + r0] = f32_to_bf16(a0);
            if (has_r1) y[base + r1] = f32_to_bf16(a1);
        }
    }
}

/* Generic 2-row-per-half-warp GEMV for arbitrary K (multiple of 16) */
template <typename OutT>
__global__ void __launch_bounds__(128) k_bf16_gemv_2row(const __nv_bfloat16* __restrict__ x,
                                                        const __nv_bfloat16* __restrict__ w,
                                                        OutT* __restrict__ y,
                                                        uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t hw    = threadIdx.x >> 4;
    const uint32_t hlane = threadIdx.x & 15u;
    const uint32_t r0    = (blockIdx.x * 8u + hw) * 2u;
    const uint32_t m     = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < N);

    const __nv_bfloat16* xp  = x + (size_t)m * K;
    const __nv_bfloat16* wp0 = w + (size_t)r0 * K;
    const __nv_bfloat16* wp1 = has_r1 ? (wp0 + K) : wp0;
    const uint64_t pol = l2_evict_first_policy();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t k = hlane * 16u; k < K; k += 256u) {
        const uint4 xv0 = *(const uint4*)(xp + k);
        const uint4 xv1 = *(const uint4*)(xp + k + 8u);
        uint4 w0a, w0b, w1a, w1b;
        ld_evict_first_256b_u8(wp0 + k, pol, w0a, w0b);
        ld_evict_first_256b_u8(wp1 + k, pol, w1a, w1b);

        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                      bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                      bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                      bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                      bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
        acc0 += bf16_oct_dot(w0a, x0, x1) + bf16_oct_dot(w0b, x2, x3);
        acc1 += bf16_oct_dot(w1a, x0, x1) + bf16_oct_dot(w1b, x2, x3);
    }
    acc0 = halfwarp_sum(acc0);
    acc1 = halfwarp_sum(acc1);
    if (hlane == 0u) {
        if constexpr (sizeof(OutT) == 4) {
            y[(size_t)m * N + r0] = acc0;
            if (has_r1) y[(size_t)m * N + r1] = acc1;
        } else {
            y[(size_t)m * N + r0] = f32_to_bf16(acc0);
            if (has_r1) y[(size_t)m * N + r1] = f32_to_bf16(acc1);
        }
    }
}

/* Split-K=3 ctrl.down GEMV for M==1, N<=128, K==4608:
 *   192 CTAs (4x48 SMs, ZERO wave imbalance!) x 96 threads (3 warps x 32 lanes x 16 BF16 = 1536 exact!).
 *   Deterministic single-pass arrival merge (always sums split 0 + split 1 + split 2). */
template <typename OutT>
__global__ void __launch_bounds__(96) k_bf16_gemv_smalln_k4608_split3(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    uint32_t N) {
    const uint32_t row   = blockIdx.x / 3u;
    const uint32_t split = blockIdx.x - row * 3u; /* 0..2 */
    if (row >= N) return;

    const uint32_t tid = threadIdx.x; /* 0..95 */
    const uint32_t k   = split * 1536u + tid * 16u;
    const uint64_t pol = l2_evict_first_policy();

    uint4 xv0, xv1, wa, wb;
    ld_nc_256b_u8(x + k, xv0, xv1);
    ld_evict_first_256b_u8(w + (size_t)row * 4608u + k, pol, wa, wb);

    const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x),
                                  bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
    const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z),
                                  bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
    const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x),
                                  bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
    const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z),
                                  bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
    float acc = warp_sum(bf16_oct_dot(wa, x0, x1) + bf16_oct_dot(wb, x2, x3));

    __shared__ float sm[3];
    if ((tid & 31u) == 0u) sm[tid >> 5] = acc;
    __syncthreads();

    if (tid == 0u) {
        const float part = sm[0] + sm[1] + sm[2];
        g_smalln_partial[row * 3u + split] = part;
        __threadfence();
        const uint32_t old = atomicAdd(&g_smalln_cnt[row], 1u);
        if (old == 2u) {
            atomicExch(&g_smalln_cnt[row], 0u);
            const float tot = ld_cg_f32(&g_smalln_partial[row * 3u + 0u])
                            + ld_cg_f32(&g_smalln_partial[row * 3u + 1u])
                            + ld_cg_f32(&g_smalln_partial[row * 3u + 2u]);
            if constexpr (sizeof(OutT) == 4) {
                y[row] = tot;
            } else {
                y[row] = f32_to_bf16(tot);
            }
        }
    }
}

/* Generic Small-N GEMV for N <= 128 */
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
    const uint64_t pol = l2_evict_first_policy();
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < K; k += 512u) {
        const uint4 xv0 = *(const uint4*)(xp + k);
        const uint4 xv1 = *(const uint4*)(xp + k + 8u);
        uint4 wa, wb;
        ld_evict_first_256b_u8(wp + k, pol, wa, wb);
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
        if (M == 1u && K == 4608u) {
            k_bf16_gemv_smalln_k4608_split3<__nv_bfloat16><<<N * 3u, 96, 0, stream>>>(d_x, d_w, d_y, N);
        } else {
            dim3 grid(N, M);
            k_bf16_gemv_smalln<__nv_bfloat16><<<grid, 32, 0, stream>>>(d_x, d_w, d_y, M, N, K);
        }
    } else if (K == 2304u && N >= 65536u) {
        dim3 grid((N + 7u) / 8u, M);
        k_bf16_gemv_2row_fw_u3_fixed<__nv_bfloat16, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 2304u) {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_4row_fw_fixed<__nv_bfloat16, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 3072u) {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_4row_fw_fixed<__nv_bfloat16, 3072u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else {
        dim3 grid((N + 15u) / 16u, M);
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
        if (M == 1u && K == 4608u) {
            k_bf16_gemv_smalln_k4608_split3<float><<<N * 3u, 96, 0, stream>>>(d_x, d_w, d_y, N);
        } else {
            dim3 grid(N, M);
            k_bf16_gemv_smalln<float><<<grid, 32, 0, stream>>>(d_x, d_w, d_y, M, N, K);
        }
    } else if (K == 2304u && N >= 65536u) {
        dim3 grid((N + 7u) / 8u, M);
        k_bf16_gemv_2row_fw_u3_fixed<float, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 2304u) {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_4row_fw_fixed<float, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 3072u) {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_4row_fw_fixed<float, 3072u><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else {
        dim3 grid((N + 15u) / 16u, M);
        k_bf16_gemv_2row<float><<<grid, 128, 0, stream>>>(d_x, d_w, d_y, M, N, K);
    }
}

template <typename OutT, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_bf16_gemm_small_u4(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;
    if (r >= N) return;

    const __nv_bfloat16* wp = w + (size_t)r * K_FIXED;
    const uint64_t pol = l2_evict_first_policy();
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (uint32_t it = 0u; it < (K_FIXED / 256u); ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 wv = ld_evict_first_u4(wp + k, pol);
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m >= M) break;
            const uint4 xv = __ldg((const uint4*)(x + (size_t)m * K_FIXED + k));
            const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                          bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                          bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
            acc[m] += bf16_oct_dot(wv, x0, x1);
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        if (m >= M) break;
        const float v = warp_sum(acc[m]);
        if (lane == 0u) {
            if constexpr (sizeof(OutT) == 4) y[(size_t)m * N + r] = v;
            else y[(size_t)m * N + r] = f32_to_bf16(v);
        }
    }
}

void launch_bf16_gemm_small_bf16(const __nv_bfloat16* d_x,
                                 const __nv_bfloat16* d_w,
                                 __nv_bfloat16* d_y,
                                 uint32_t M, uint32_t N, uint32_t K,
                                 cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        k_bf16_gemm_small_u4<__nv_bfloat16, 2304u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 3072u) {
        k_bf16_gemm_small_u4<__nv_bfloat16, 3072u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 4608u) {
        k_bf16_gemm_small_u4<__nv_bfloat16, 4608u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else {
        launch_bf16_gemv_bf16(d_x, d_w, d_y, M, N, K, stream);
    }
}

void launch_bf16_gemm_small_f32(const __nv_bfloat16* d_x,
                                const __nv_bfloat16* d_w,
                                float* d_y,
                                uint32_t M, uint32_t N, uint32_t K,
                                cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        k_bf16_gemm_small_u4<float, 2304u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 3072u) {
        k_bf16_gemm_small_u4<float, 3072u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else if (K == 4608u) {
        k_bf16_gemm_small_u4<float, 4608u><<<(N + 3u) / 4u, 128, 0, stream>>>(d_x, d_w, d_y, M, N);
    } else {
        launch_bf16_gemv_f32(d_x, d_w, d_y, M, N, K, stream);
    }
}

/* Fused 4-way (1638 quads = 6552 rows) or 6-way (2150 quads = 8600 rows) attention projection:
 *   Full-warp 32-lane, 4 rows/warp (all segment sizes are exact multiples of 4!), 4 warps/CTA = 16 rows/CTA.
 *   128-bit L2::evict_first loads -> 9 EXACT iters (ZERO tail, 512B contiguous warp stream, 237+ GB/s). */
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
    uint32_t total_quads) {
    const uint32_t warp = threadIdx.x >> 5;   /* 0..3 */
    const uint32_t lane = threadIdx.x & 31u;  /* 0..31 */
    const uint32_t quad = blockIdx.x * 4u + warp;
    if (quad >= total_quads) return;

    const uint32_t row_glob = quad * 4u;
    const __nv_bfloat16* wp0 = nullptr;
    __nv_bfloat16* dst_bf16 = nullptr;
    float* dst_f32 = nullptr;
    uint32_t local_r0 = 0u;

    /* Boundaries (all exact multiples of 4):
     * Q[0..3072), Gate[3072..6144), R[6144..6528), Sink[6528..6552), K[6552..7576), V[7576..8600) */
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
    const __nv_bfloat16* wp2 = wp0 + 2u * INK2_H;
    const __nv_bfloat16* wp3 = wp0 + 3u * INK2_H;
    const uint64_t pol = l2_evict_first_policy();
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll 1
    for (uint32_t it = 0u; it < 9u; ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 xv = __ldg((const uint4*)(x + k));
        const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
        const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
        const uint4 w2 = ld_evict_first_u4(wp2 + k, pol);
        const uint4 w3 = ld_evict_first_u4(wp3 + k, pol);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                      bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                      bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
        a0 += bf16_oct_dot(w0, x0, x1);
        a1 += bf16_oct_dot(w1, x0, x1);
        a2 += bf16_oct_dot(w2, x0, x1);
        a3 += bf16_oct_dot(w3, x0, x1);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0u) {
        if (dst_f32 != nullptr) {
            dst_f32[local_r0]      = a0;
            dst_f32[local_r0 + 1u] = a1;
            dst_f32[local_r0 + 2u] = a2;
            dst_f32[local_r0 + 3u] = a3;
        } else {
            dst_bf16[local_r0]      = f32_to_bf16(a0);
            dst_bf16[local_r0 + 1u] = f32_to_bf16(a1);
            dst_bf16[local_r0 + 2u] = f32_to_bf16(a2);
            dst_bf16[local_r0 + 3u] = f32_to_bf16(a3);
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
    const uint32_t total_quads = (d_wk != nullptr) ? 2150u : 1638u;
    k_bf16_gemv_attn_fused<<<(total_quads + 3u) / 4u, 128, 0, stream>>>(
        d_x, d_wq, d_wr, d_wgate, d_wsink, d_wk, d_wv,
        d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, total_quads);
}

/* Fused K/V(1024, bf16) + dyn_sconv weight_proj(32, f32) = 1056 rows = 264 quads:
 *   Full-warp 32-lane, 4 rows/warp, 4 warps/CTA -> 66 CTAs, 128-bit L2::evict_first loads! */
__global__ void __launch_bounds__(128) k_bf16_gemv_kv_dynw_fused(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wkv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 4u;
    if (r0 >= (INK2_KV_DIM + 32u)) return;

    const bool is_wp = (r0 >= INK2_KV_DIM);
    const uint32_t local_r0 = is_wp ? (r0 - INK2_KV_DIM) : r0;
    const __nv_bfloat16* wp0 = (is_wp ? wwp : wkv) + (size_t)local_r0 * INK2_H;
    const __nv_bfloat16* wp1 = wp0 + INK2_H;
    const __nv_bfloat16* wp2 = wp0 + 2u * INK2_H;
    const __nv_bfloat16* wp3 = wp0 + 3u * INK2_H;
    const uint64_t pol = l2_evict_first_policy();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 1
    for (uint32_t it = 0u; it < 9u; ++it) {
        const uint32_t k = it * 256u + lane * 8u;
        const uint4 xv = __ldg((const uint4*)(x + k));
        const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
        const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
        const uint4 w2 = ld_evict_first_u4(wp2 + k, pol);
        const uint4 w3 = ld_evict_first_u4(wp3 + k, pol);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv.x), bf16x2_hi_f32(xv.x),
                                      bf16x2_lo_f32(xv.y), bf16x2_hi_f32(xv.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv.z), bf16x2_hi_f32(xv.z),
                                      bf16x2_lo_f32(xv.w), bf16x2_hi_f32(xv.w));
        a0 += bf16_oct_dot(w0, x0, x1);
        a1 += bf16_oct_dot(w1, x0, x1);
        a2 += bf16_oct_dot(w2, x0, x1);
        a3 += bf16_oct_dot(w3, x0, x1);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0u) {
        if (is_wp) {
            dynw_out[local_r0]      = a0;
            dynw_out[local_r0 + 1u] = a1;
            dynw_out[local_r0 + 2u] = a2;
            dynw_out[local_r0 + 3u] = a3;
        } else {
            kv_out[local_r0]      = f32_to_bf16(a0);
            kv_out[local_r0 + 1u] = f32_to_bf16(a1);
            kv_out[local_r0 + 2u] = f32_to_bf16(a2);
            kv_out[local_r0 + 3u] = f32_to_bf16(a3);
        }
    }
}

void launch_bf16_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                    const __nv_bfloat16* d_wkv,
                                    const __nv_bfloat16* d_wwp,
                                    __nv_bfloat16* d_kv_out,
                                    float* d_dynw_out,
                                    cudaStream_t stream) {
    k_bf16_gemv_kv_dynw_fused<<<(INK2_KV_DIM + 32u) / 16u, 128, 0, stream>>>(
        d_x, d_wkv, d_wwp, d_kv_out, d_dynw_out);
}

/* ============================================================================
 * 6. Vectorized Static & Dynamic ShortConvolution (k=4)
 * ============================================================================ */
__global__ void k_static_sconv_prefill(const __nv_bfloat16* __restrict__ x,
                                       const float* __restrict__ w,
                                       float* __restrict__ state,
                                       __nv_bfloat16* __restrict__ out,
                                       uint32_t T, uint32_t C,
                                       int write_state,
                                       __nv_bfloat16* __restrict__ save_in) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float4 wv = *(const float4*)(w + c * 4u);
    float s0 = state[0u * C + c];
    float s1 = state[1u * C + c];
    float s2 = state[2u * C + c];

    for (uint32_t t = 0u; t < T; ++t) {
        const __nv_bfloat16 raw = x[(size_t)t * C + c];
        if (save_in) save_in[(size_t)t * C + c] = raw;
        const float cur = bf16_to_f32(raw);
        const float conv = fmaf(wv.x, s0, fmaf(wv.y, s1, fmaf(wv.z, s2, wv.w * cur)));
        out[(size_t)t * C + c] = f32_to_bf16((conv + cur) * INK2_INV_SQRT_5);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    if (write_state) {
        state[0u * C + c] = s0;
        state[1u * C + c] = s1;
        state[2u * C + c] = s2;
    }
}

void launch_static_sconv_prefill(const __nv_bfloat16* d_x,
                                 const float* d_w,
                                 float* d_state,
                                 __nv_bfloat16* d_out,
                                 uint32_t T, uint32_t C,
                                 cudaStream_t stream,
                                 bool write_state,
                                 __nv_bfloat16* d_save_in) {
    if (T == 0u || C == 0u) return;
    k_static_sconv_prefill<<<(C + 127u) / 128u, 128, 0, stream>>>(
        d_x, d_w, d_state, d_out, T, C, write_state ? 1 : 0, d_save_in);
}

__global__ void __launch_bounds__(64) k_static_sconv_decode(const __nv_bfloat16* __restrict__ x,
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

    const float4 wv = *(const float4*)(w + c * 4u);
    const float s0 = st[0u * C + c];
    const float s1 = st[1u * C + c];
    const float s2 = st[2u * C + c];
    const float cur = bf16_to_f32(x[(size_t)b * C + c]);

    const float conv = fmaf(wv.x, s0, fmaf(wv.y, s1, fmaf(wv.z, s2, wv.w * cur)));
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
    dim3 grid((C + 63u) / 64u, B);
    k_static_sconv_decode<<<grid, 64, 0, stream>>>(
        d_x, d_w, d_state_pool, state_stride, state_offset, d_slot_ids, d_out, B, C);
}

/* Dynamic short conv (full layers 5, 11, 17, 23):
 *   tap 0 = current token, tap 1 = t-1, tap 2 = t-2, tap 3 = t-3, scale = 1/3. */
__global__ void k_dynamic_sconv_prefill(const __nv_bfloat16* __restrict__ x,
                                        const float* __restrict__ dyn_w,
                                        const __nv_bfloat16* __restrict__ stat_w,
                                        float* __restrict__ state,
                                        __nv_bfloat16* __restrict__ out,
                                        uint32_t T,
                                        int write_state,
                                        __nv_bfloat16* __restrict__ save_in) {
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
        const __nv_bfloat16 raw = x[(size_t)t * INK2_KV_DIM + c];
        if (save_in) save_in[(size_t)t * INK2_KV_DIM + c] = raw;
        const float cur = bf16_to_f32(raw);
        const float4 dw = *(const float4*)(dyn_w + ((size_t)t * INK2_HKV + h) * 4u);
        const float conv = fmaf(sw0 + dw.x, cur,
                           fmaf(sw1 + dw.y, s2,
                           fmaf(sw2 + dw.z, s1, (sw3 + dw.w) * s0)));
        out[(size_t)t * INK2_KV_DIM + c] = f32_to_bf16((conv + cur) * INK2_INV_3);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    if (write_state) {
        state[0u * INK2_KV_DIM + c] = s0;
        state[1u * INK2_KV_DIM + c] = s1;
        state[2u * INK2_KV_DIM + c] = s2;
    }
}

void launch_dynamic_sconv_prefill(const __nv_bfloat16* d_x,
                                  const float* d_dyn_w,
                                  const __nv_bfloat16* d_stat_w,
                                  float* d_state,
                                  __nv_bfloat16* d_out,
                                  uint32_t T,
                                  cudaStream_t stream,
                                  bool write_state,
                                  __nv_bfloat16* d_save_in) {
    if (T == 0u) return;
    k_dynamic_sconv_prefill<<<(INK2_KV_DIM + 127u) / 128u, 128, 0, stream>>>(
        d_x, d_dyn_w, d_stat_w, d_state, d_out, T, write_state ? 1 : 0, d_save_in);
}

__global__ void __launch_bounds__(64) k_dynamic_sconv_decode(const __nv_bfloat16* __restrict__ x,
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

    const float4 dw = *(const float4*)(dyn_w + ((size_t)b * INK2_HKV + h) * 4u);
    const float conv = fmaf(sw0 + dw.x, cur,
                       fmaf(sw1 + dw.y, s2,
                       fmaf(sw2 + dw.z, s1, (sw3 + dw.w) * s0)));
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
    dim3 grid(INK2_KV_DIM / 64u, B);
    k_dynamic_sconv_decode<<<grid, 64, 0, stream>>>(
        d_x, d_dyn_w, d_stat_w, d_state_pool, state_stride, state_offset, d_slot_ids, d_out, B);
}

/* ============================================================================
 * 7. Vectorized Q / Rel L2Clip + LogScale, and K (L2Clip) / V (UnweightedRMSNorm) Store
 * ============================================================================ */
__global__ void __launch_bounds__(32) k_q_rel_norm(const __nv_bfloat16* __restrict__ q_in,
                                                   const __nv_bfloat16* __restrict__ q_scale,
                                                   __nv_bfloat16* __restrict__ q_out,
                                                   const __nv_bfloat16* __restrict__ r_in,
                                                   const __nv_bfloat16* __restrict__ r_scale,
                                                   __nv_bfloat16* __restrict__ r_out,
                                                   const uint32_t* __restrict__ pos,
                                                   int is_full,
                                                   uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HQ) return;

    const float tau = is_full ? dev_log_scale(pos[m]) : 1.0f;

    /* Q head: 128 dims -> 4 dims/lane via 64-bit uint2 loads/stores */
    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + lane * 4u;
    const size_t qs_off = (size_t)h * INK2_D + lane * 4u;
    const float4 qi = load_bf16x4_f32(q_in + q_off);
    const float4 qs = load_bf16x4_f32(q_scale + qs_off);
    float4 qv = make_float4(qi.x * qs.x, qi.y * qs.y, qi.z * qs.z, qi.w * qs.w);
    const float q_norm = sqrtf(warp_sum(dot4(qv, qv)));
    const float q_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (q_norm + 1.0e-6f));
    if (is_full) {
        qv.x = bf16_to_f32(f32_to_bf16(qv.x * q_clip)) * tau;
        qv.y = bf16_to_f32(f32_to_bf16(qv.y * q_clip)) * tau;
        qv.z = bf16_to_f32(f32_to_bf16(qv.z * q_clip)) * tau;
        qv.w = bf16_to_f32(f32_to_bf16(qv.w * q_clip)) * tau;
    } else {
        qv.x *= q_clip; qv.y *= q_clip; qv.z *= q_clip; qv.w *= q_clip;
    }
    *(uint2*)(q_out + q_off) = pack_bf16x4(qv);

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

__global__ void __launch_bounds__(32) k_kv_norm_only(const __nv_bfloat16* __restrict__ k_in,
                                                     const __nv_bfloat16* __restrict__ v_in,
                                                     __nv_bfloat16* __restrict__ k_out,
                                                     __nv_bfloat16* __restrict__ v_out,
                                                     uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (m >= M || h >= INK2_HKV) return;

    const size_t off = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const float4 kv = load_bf16x4_f32(k_in + off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    *(uint2*)(k_out + off) = pack_bf16x4(make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip));

    const float4 vv = load_bf16x4_f32(v_in + off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    *(uint2*)(v_out + off) = pack_bf16x4(make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir));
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
    if (i >= count || c >= (INK2_KV_DIM / 8u)) return;
    const uint32_t m = src_start + i;
    const uint32_t rt = (start_pos + m) & (INK2_SWA_WINDOW - 1u);
    const size_t src_off = (size_t)m * (INK2_KV_DIM / 8u) + c;
    const size_t ring_base = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;
    const size_t dst_off = (ring_base + rt) * (INK2_KV_DIM / 8u) + c;
    ((uint4*)ring_k)[dst_off] = ((const uint4*)k_norm)[src_off];
    ((uint4*)ring_v)[dst_off] = ((const uint4*)v_norm)[src_off];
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
    k_kv_ring_commit_sliding<<<grid, INK2_KV_DIM / 8u, 0, stream>>>(
        d_k_norm, d_v_norm, d_ring_k, d_ring_v, swa_idx, sess, start_pos, src_start, count);
}

__global__ void __launch_bounds__(32) k_kv_norm_store_sliding(const __nv_bfloat16* __restrict__ k_in,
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

    const size_t src_off = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t dst_off = (((((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW + ring_t)
                             * INK2_HKV) + h) * INK2_D + lane * 4u;

    const float4 kv = load_bf16x4_f32(k_in + src_off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    *(uint2*)(ring_k + dst_off) = pack_bf16x4(make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip));

    const float4 vv = load_bf16x4_f32(v_in + src_off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    *(uint2*)(ring_v + dst_off) = pack_bf16x4(make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir));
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

__global__ void __launch_bounds__(32) k_kv_norm_store_full(const __nv_bfloat16* __restrict__ k_in,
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

    const size_t src_off = ((size_t)m * INK2_HKV + h) * INK2_D + lane * 4u;
    const size_t dst_off = (((((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS + poff)
                             * INK2_HKV) + h) * INK2_D + lane * 4u;

    const float4 kv = load_bf16x4_f32(k_in + src_off);
    const float k_clip = fminf(1.0f, INK2_QK_CLIP_THRESH / (sqrtf(warp_sum(dot4(kv, kv))) + 1.0e-6f));
    *(uint2*)(pool_k + dst_off) = pack_bf16x4(make_float4(kv.x * k_clip, kv.y * k_clip, kv.z * k_clip, kv.w * k_clip));

    const float4 vv = load_bf16x4_f32(v_in + src_off);
    const float v_ir = rsqrtf(warp_sum(dot4(vv, vv)) * (1.0f / (float)INK2_D) + INK2_RMS_EPS);
    *(uint2*)(pool_v + dst_off) = pack_bf16x4(make_float4(vv.x * v_ir, vv.y * v_ir, vv.z * v_ir, vv.w * v_ir));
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
 * 8. Vectorized Relative Position Bias Logits: R[M, 24, 16] @ proj[16, 1024]
 *    48 CTAs for M=1 (2 CTAs/head x 24 heads), 128 threads x 4 cols = 512 cols/CTA!
 * ============================================================================ */
__global__ void __launch_bounds__(128) k_rel_logits(const __nv_bfloat16* __restrict__ r,
                                                    const __nv_bfloat16* __restrict__ proj,
                                                    __nv_bfloat16* __restrict__ out,
                                                    uint32_t M) {
    const uint32_t m    = blockIdx.y;
    const uint32_t h    = blockIdx.x >> 1;
    const uint32_t half = blockIdx.x & 1u;
    if (m >= M || h >= INK2_HQ) return;

    __shared__ float sr[INK2_D_REL];
    const __nv_bfloat16* rp = r + ((size_t)m * INK2_HQ + h) * INK2_D_REL;
    if (threadIdx.x < INK2_D_REL) {
        sr[threadIdx.x] = bf16_to_f32(rp[threadIdx.x]);
    }
    __syncthreads();

    const uint32_t d4 = half * 512u + threadIdx.x * 4u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < INK2_D_REL; ++k) {
        const float rv = sr[k];
        const uint2 pv = *(const uint2*)(proj + k * INK2_REL_EXTENT + d4);
        a0 = fmaf(rv, bf16x2_lo_f32(pv.x), a0);
        a1 = fmaf(rv, bf16x2_hi_f32(pv.x), a1);
        a2 = fmaf(rv, bf16x2_lo_f32(pv.y), a2);
        a3 = fmaf(rv, bf16x2_hi_f32(pv.y), a3);
    }
    __nv_bfloat16* dst = out + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT + d4;
    *(uint2*)dst = pack_bf16x4(make_float4(a0, a1, a2, a3));
}

void launch_rel_logits(const __nv_bfloat16* d_r,
                       const __nv_bfloat16* d_proj,
                       __nv_bfloat16* d_rel_logits,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    dim3 grid(INK2_HQ * 2u, M);
    k_rel_logits<<<grid, 128, 0, stream>>>(d_r, d_proj, d_rel_logits, M);
}

/* ============================================================================
 * 9. Attention:
 *    A) Exact-FP32 Tiled Shared-Memory FlashAttention (M >= 16)
 *       - 6 warps (192 threads = 12 half-warps) per CTA:
 *         1 KV head x 3 GQA heads x B_q=8 Q tokens = 24 Q vectors sharing every B_k=16 KV tile!
 *       - Cooperatively loads 16x128 K and 16x128 V into SMEM ONCE per tile (24x KV reuse!)
 *       - 100% exact FP32 Q@K^T, online softmax, per-token sink, rel_logits, P@V, sigmoid gate
 *       - B_k=16 matches INK2_KV_PAGE_TOKENS=16 1-to-1 for full paged attention!
 *    B) Multi-Warp (16 half-warps, parallel-expf epilogue) 128-bit Sliding Decode Attention
 *    C) Split-K=4 (96 CTAs = 2 CTAs/SM across all 48 SMs, parallel-expf epilogue) Full Decode
 * ============================================================================ */

/* 9A. Tiled Shared-Memory Exact-FP32 Sliding-Window FlashAttention Prefill (M >= 16) */
__global__ void __launch_bounds__(192) k_attn_sliding_prefill_tiled(
    const __nv_bfloat16* __restrict__ q,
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
    __shared__ uint4 s_k[16][16]; /* 4 KiB: 16 tokens x 128 BF16 (16 uint4s/row, 0 bank conflicts) */
    __shared__ uint4 s_v[16][16]; /* 4 KiB: 16 tokens x 128 BF16 */

    const uint32_t kvh      = blockIdx.x;
    const uint32_t m_base   = blockIdx.y * 8u;
    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;        /* 0..11 */
    const uint32_t hlane    = tid & 15u;       /* 0..15 -> 8 dims/lane */
    const uint32_t gqa_off  = hw % 3u;         /* 0..2 */
    const uint32_t pair_idx = hw / 3u;         /* 0..3 */
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    const uint32_t m0     = m_base + pair_idx * 2u;
    const uint32_t m1     = m0 + 1u;
    const bool valid0     = (m0 < M);
    const bool valid1     = (m1 < M);
    const uint32_t qpos0  = start_pos + m0;
    const uint32_t qpos1  = start_pos + m1;

    const size_t q0_off = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
    const size_t q1_off = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
    const uint4 q0_raw = valid0 ? *(const uint4*)(q + q0_off) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1_raw = valid1 ? *(const uint4*)(q + q1_off) : make_uint4(0u, 0u, 0u, 0u);

    const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const uint32_t m_end_pos = start_pos + ((m_base + 7u < M) ? (m_base + 7u) : (M - 1u));
    const uint32_t q_min_pos = start_pos + m_base;
    const uint32_t k_lo      = (q_min_pos + 1u > INK2_SWA_WINDOW) ? (q_min_pos + 1u - INK2_SWA_WINDOW) : 0u;
    const uint32_t k_hi      = m_end_pos;

    const size_t ring_base = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    for (uint32_t k_base = k_lo; k_base <= k_hi; k_base += 16u) {
        for (uint32_t idx = tid; idx < 256u; idx += 192u) {
            const uint32_t r  = idx >> 4;
            const uint32_t c  = idx & 15u;
            const uint32_t kp = k_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= k_hi) {
                if (kp < start_pos) {
                    const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
                    const size_t off = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                    kv = *(const uint4*)(ring_k + off);
                    vv = *(const uint4*)(ring_v + off);
                } else {
                    const uint32_t cm = kp - start_pos;
                    const size_t off = ((size_t)cm * INK2_HKV + kvh) * INK2_D + c * 8u;
                    kv = *(const uint4*)(chunk_k + off);
                    vv = *(const uint4*)(chunk_v + off);
                }
            }
            s_k[r][c] = kv;
            s_v[r][c] = vv;
        }
        __syncthreads();

        const uint32_t r_lim = (k_base + 15u <= k_hi) ? 16u : (k_hi - k_base + 1u);
        for (uint32_t r = 0u; r < r_lim; ++r) {
            const uint32_t kp = k_base + r;
            const uint4 kv = s_k[r][hlane];
            const uint4 vv = s_v[r][hlane];
            const float v0 = bf16x2_lo_f32(vv.x), v1 = bf16x2_hi_f32(vv.x);
            const float v2 = bf16x2_lo_f32(vv.y), v3 = bf16x2_hi_f32(vv.y);
            const float v4 = bf16x2_lo_f32(vv.z), v5 = bf16x2_hi_f32(vv.z);
            const float v6 = bf16x2_lo_f32(vv.w), v7 = bf16x2_hi_f32(vv.w);

            if (valid0 && kp <= qpos0) {
                const uint32_t dist = qpos0 - kp;
                if (dist < INK2_SWA_WINDOW) {
                    const float dot = bf16_oct_dot(kv,
                        make_float4(bf16x2_lo_f32(q0_raw.x), bf16x2_hi_f32(q0_raw.x),
                                    bf16x2_lo_f32(q0_raw.y), bf16x2_hi_f32(q0_raw.y)),
                        make_float4(bf16x2_lo_f32(q0_raw.z), bf16x2_hi_f32(q0_raw.z),
                                    bf16x2_lo_f32(q0_raw.w), bf16x2_hi_f32(q0_raw.w)));
                    const float score = fmaf(halfwarp_sum(dot), INK2_INV_SQRT_D, bf16_to_f32(relp0[dist]));
                    const float nm = fmaxf(m_max0, score);
                    const float al = expf(m_max0 - nm);
                    const float p  = expf(score - nm);
                    l_sum0 = fmaf(l_sum0, al, p);
                    a0_0 = fmaf(a0_0, al, p * v0); a0_1 = fmaf(a0_1, al, p * v1);
                    a0_2 = fmaf(a0_2, al, p * v2); a0_3 = fmaf(a0_3, al, p * v3);
                    a0_4 = fmaf(a0_4, al, p * v4); a0_5 = fmaf(a0_5, al, p * v5);
                    a0_6 = fmaf(a0_6, al, p * v6); a0_7 = fmaf(a0_7, al, p * v7);
                    m_max0 = nm;
                }
            }

            if (valid1 && kp <= qpos1) {
                const uint32_t dist = qpos1 - kp;
                if (dist < INK2_SWA_WINDOW) {
                    const float dot = bf16_oct_dot(kv,
                        make_float4(bf16x2_lo_f32(q1_raw.x), bf16x2_hi_f32(q1_raw.x),
                                    bf16x2_lo_f32(q1_raw.y), bf16x2_hi_f32(q1_raw.y)),
                        make_float4(bf16x2_lo_f32(q1_raw.z), bf16x2_hi_f32(q1_raw.z),
                                    bf16x2_lo_f32(q1_raw.w), bf16x2_hi_f32(q1_raw.w)));
                    const float score = fmaf(halfwarp_sum(dot), INK2_INV_SQRT_D, bf16_to_f32(relp1[dist]));
                    const float nm = fmaxf(m_max1, score);
                    const float al = expf(m_max1 - nm);
                    const float p  = expf(score - nm);
                    l_sum1 = fmaf(l_sum1, al, p);
                    a1_0 = fmaf(a1_0, al, p * v0); a1_1 = fmaf(a1_1, al, p * v1);
                    a1_2 = fmaf(a1_2, al, p * v2); a1_3 = fmaf(a1_3, al, p * v3);
                    a1_4 = fmaf(a1_4, al, p * v4); a1_5 = fmaf(a1_5, al, p * v5);
                    a1_6 = fmaf(a1_6, al, p * v6); a1_7 = fmaf(a1_7, al, p * v7);
                    m_max1 = nm;
                }
            }
        }
        __syncthreads();
    }

    if (valid0) {
        const float inv_l = 1.0f / l_sum0;
        float4 ga, gb;
        load_bf16x8_f32(gate + q0_off, ga, gb);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l) * dev_sigmoid(ga.x), (a0_1 * inv_l) * dev_sigmoid(ga.y),
                        (a0_2 * inv_l) * dev_sigmoid(ga.z), (a0_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a0_4 * inv_l) * dev_sigmoid(gb.x), (a0_5 * inv_l) * dev_sigmoid(gb.y),
                        (a0_6 * inv_l) * dev_sigmoid(gb.z), (a0_7 * inv_l) * dev_sigmoid(gb.w)));
    }
    if (valid1) {
        const float inv_l = 1.0f / l_sum1;
        float4 ga, gb;
        load_bf16x8_f32(gate + q1_off, ga, gb);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l) * dev_sigmoid(ga.x), (a1_1 * inv_l) * dev_sigmoid(ga.y),
                        (a1_2 * inv_l) * dev_sigmoid(ga.z), (a1_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a1_4 * inv_l) * dev_sigmoid(gb.x), (a1_5 * inv_l) * dev_sigmoid(gb.y),
                        (a1_6 * inv_l) * dev_sigmoid(gb.z), (a1_7 * inv_l) * dev_sigmoid(gb.w)));
    }
}

/* Multi-warp (16 half-warps) race-free chunked prefill sliding-window attention (M < 16) */
__global__ void __launch_bounds__(256) k_attn_sliding_prefill_mw(
    const __nv_bfloat16* __restrict__ q,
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
    const uint32_t m     = blockIdx.y;
    const uint32_t h     = blockIdx.x;
    const uint32_t hw    = threadIdx.x >> 4;  /* 0..15 */
    const uint32_t hlane = threadIdx.x & 15u; /* 0..15 */
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t kvh     = h / INK2_GQA;
    const uint32_t qpos    = start_pos + m;
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
    const uint4 q_raw = *(const uint4*)(q + q_off);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base = ((size_t)sess * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    float m_max = (hw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (hw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t kp = k_start + hw; kp <= qpos; kp += 16u) {
        uint4 kv_k, kv_v;
        if (kp < start_pos) {
            const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
            const size_t kv_off = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + hlane * 8u;
            kv_k = *(const uint4*)(ring_k + kv_off);
            kv_v = *(const uint4*)(ring_v + kv_off);
        } else {
            const uint32_t cm = kp - start_pos;
            const size_t kv_off = ((size_t)cm * INK2_HKV + kvh) * INK2_D + hlane * 8u;
            kv_k = *(const uint4*)(chunk_k + kv_off);
            kv_v = *(const uint4*)(chunk_v + kv_off);
        }

        const float dot = bf16_oct_dot(kv_k,
            make_float4(bf16x2_lo_f32(q_raw.x), bf16x2_hi_f32(q_raw.x),
                        bf16x2_lo_f32(q_raw.y), bf16x2_hi_f32(q_raw.y)),
            make_float4(bf16x2_lo_f32(q_raw.z), bf16x2_hi_f32(q_raw.z),
                        bf16x2_lo_f32(q_raw.w), bf16x2_hi_f32(q_raw.w)));
        float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

        const float new_max = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        const float p = expf(score - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
        a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
        a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
        a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
        a4 = fmaf(a4, alpha, p * bf16x2_lo_f32(kv_v.z));
        a5 = fmaf(a5, alpha, p * bf16x2_hi_f32(kv_v.z));
        a6 = fmaf(a6, alpha, p * bf16x2_lo_f32(kv_v.w));
        a7 = fmaf(a7, alpha, p * bf16x2_hi_f32(kv_v.w));
        m_max = new_max;
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (hlane == 0u) {
        sm_m[hw] = m_max;
        sm_l[hw] = l_sum;
    }
    *(float4*)(&sm_a[hw][hlane * 8u])      = make_float4(a0, a1, a2, a3);
    *(float4*)(&sm_a[hw][hlane * 8u + 4u]) = make_float4(a4, a5, a6, a7);
    __syncthreads();

    if (hw == 0u) {
        /* Parallel 16-lane max + 16-lane expf (1 expf instead of 16 serial expfs!) */
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        float4 ga, gb;
        load_bf16x8_f32(gate + q_off, ga, gb);
        *(uint4*)(out + q_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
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
    if (M >= 16u) {
        dim3 grid(INK2_HKV, (M + 7u) / 8u);
        k_attn_sliding_prefill_tiled<<<grid, 192, 0, stream>>>(
            d_q, d_ring_k, d_ring_v, d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, M);
    } else {
        dim3 grid(INK2_HQ, M);
        k_attn_sliding_prefill_mw<<<grid, 256, 0, stream>>>(
            d_q, d_ring_k, d_ring_v, d_chunk_k, d_chunk_v, swa_idx, sess, start_pos,
            d_rel_logits, d_sinks, d_gate, d_out, M);
    }
}

/* 9B. Multi-Warp (16 half-warps, parallel-expf epilogue) 128-bit Sliding-Window Decode Attention */
__global__ void __launch_bounds__(256) k_attn_sliding(const __nv_bfloat16* __restrict__ q,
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
    const uint32_t m     = blockIdx.y;
    const uint32_t h     = blockIdx.x;
    const uint32_t hw    = threadIdx.x >> 4;  /* 0..15 */
    const uint32_t hlane = threadIdx.x & 15u; /* 0..15 */
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t kvh     = h / INK2_GQA;
    const uint32_t slot    = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos    = pos[m];
    const uint32_t k_start = (qpos + 1u > INK2_SWA_WINDOW) ? (qpos + 1u - INK2_SWA_WINDOW) : 0u;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
    float4 qa, qb;
    load_bf16x8_f32(q + q_off, qa, qb);

    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;
    const size_t ring_base = ((size_t)slot * INK2_N_SWA_LOGICAL + swa_idx) * INK2_SWA_WINDOW;

    float m_max = (hw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (hw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint32_t kp = k_start + hw; kp <= qpos; kp += 16u) {
        const uint32_t rt = kp & (INK2_SWA_WINDOW - 1u);
        const size_t kv_off = (((ring_base + rt) * INK2_HKV) + kvh) * INK2_D + hlane * 8u;
        const uint4 kv_k = *(const uint4*)(ring_k + kv_off);
        const uint4 kv_v = *(const uint4*)(ring_v + kv_off);

        const float dot = bf16_oct_dot(kv_k, qa, qb);
        float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
        const uint32_t dist = qpos - kp;
        if (dist < INK2_REL_EXTENT) {
            score += bf16_to_f32(relp[dist]);
        }

        const float new_max = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
        const float p = expf(score - new_max);
        l_sum = fmaf(l_sum, alpha, p);
        a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
        a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
        a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
        a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
        a4 = fmaf(a4, alpha, p * bf16x2_lo_f32(kv_v.z));
        a5 = fmaf(a5, alpha, p * bf16x2_hi_f32(kv_v.z));
        a6 = fmaf(a6, alpha, p * bf16x2_lo_f32(kv_v.w));
        a7 = fmaf(a7, alpha, p * bf16x2_hi_f32(kv_v.w));
        m_max = new_max;
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (hlane == 0u) {
        sm_m[hw] = m_max;
        sm_l[hw] = l_sum;
    }
    *(float4*)(&sm_a[hw][hlane * 8u])      = make_float4(a0, a1, a2, a3);
    *(float4*)(&sm_a[hw][hlane * 8u + 4u]) = make_float4(a4, a5, a6, a7);
    __syncthreads();

    if (hw == 0u) {
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        float4 ga, gb;
        load_bf16x8_f32(gate + q_off, ga, gb);
        *(uint4*)(out + q_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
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
    k_attn_sliding<<<grid, 256, 0, stream>>>(
        d_q, d_ring_k, d_ring_v, swa_idx, d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
}

/* 9C. Full Paged Attention:
 *     - M >= 16: Exact-FP32 Tiled Shared-Memory FlashAttention (B_q=8 x 3 GQA = 24 Q reuse, B_k=16 == KV page!)
 *                with automatic per-token fallback if slot_ids differ within a tile.
 *     - M == 1:  Split-K=4 (96 CTAs = 2 CTAs/SM across all 48 SMs!) + parallel-expf reduce kernel
 *                (100% CUDA Graph safe via static 51 KiB L2-resident scratch).
 *     - 1 < M < 16: Multi-warp (16 half-warps) 128-bit paged attention. */

static constexpr uint32_t INK2_FULL_SPLITS = 4u;
/* [24 heads][4 splits][132 floats: 0=m_max, 1=l_sum, 4..131=acc (16B-aligned!)] = 50.69 KiB (L2-resident!) */
alignas(16) static __device__ float g_full_attn_partial[INK2_HQ * INK2_FULL_SPLITS * 132u];

__global__ void __launch_bounds__(192, 3) k_attn_full_tiled(
    const __nv_bfloat16* __restrict__ q,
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
    __shared__ uint4 s_k[16][16]; /* 4 KiB: 1 KV page = 16 tokens x 128 BF16 */
    __shared__ uint4 s_v[16][16]; /* 4 KiB */
    __shared__ uint32_t s_same_slot;
    __shared__ uint32_t s_slot0;
    __shared__ uint32_t s_max_qpos;

    const uint32_t kvh      = blockIdx.x;
    const uint32_t m_base   = blockIdx.y * 8u;
    const uint32_t m_end    = (m_base + 8u < M) ? (m_base + 8u) : M;
    const uint32_t tid      = threadIdx.x;
    const uint32_t hw       = tid >> 4;        /* 0..11 */
    const uint32_t hlane    = tid & 15u;       /* 0..15 */
    const uint32_t gqa_off  = hw % 3u;         /* 0..2 */
    const uint32_t pair_idx = hw / 3u;         /* 0..3 */
    const uint32_t h        = kvh * INK2_GQA + gqa_off;

    if (tid == 0u) {
        const uint32_t s0 = slot_ids ? slot_ids[m_base] : 0u;
        uint32_t same = 1u;
        uint32_t mq = pos[m_base];
        for (uint32_t mm = m_base + 1u; mm < m_end; ++mm) {
            if (slot_ids && slot_ids[mm] != s0) same = 0u;
            const uint32_t p = pos[mm];
            if (p > mq) mq = p;
        }
        s_same_slot = same;
        s_slot0     = s0;
        s_max_qpos  = mq;
    }
    __syncthreads();

    const uint32_t m0 = m_base + pair_idx * 2u;
    const uint32_t m1 = m0 + 1u;
    const bool valid0 = (m0 < M);
    const bool valid1 = (m1 < M);

    if (s_same_slot == 0u) {
        /* Concurrent batched-decode fallback (B >= 16 with distinct sessions) */
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t mm = m0 + sub;
            if (mm >= M) continue;
            const uint32_t slot = slot_ids ? slot_ids[mm] : 0u;
            const uint32_t qpos = pos[mm];
            const int32_t* pt   = page_tables + (size_t)slot * max_pages_per_seq;
            const size_t q_off  = ((size_t)mm * INK2_HQ + h) * INK2_D + hlane * 8u;
            const uint4 q_raw   = *(const uint4*)(q + q_off);
            const __nv_bfloat16* relp = rel_logits + ((size_t)mm * INK2_HQ + h) * INK2_REL_EXTENT;

            float m_max = sinks[(size_t)mm * INK2_HQ + h];
            float l_sum = 1.0f;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
            for (uint32_t lp = 0u; lp < num_pages; ++lp) {
                const int32_t ppage = pt[lp];
                const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
                const uint32_t p_start = lp * INK2_KV_PAGE_TOKENS;
                const uint32_t p_end   = (p_start + INK2_KV_PAGE_TOKENS - 1u < qpos)
                                             ? (p_start + INK2_KV_PAGE_TOKENS - 1u) : qpos;
                for (uint32_t kp = p_start; kp <= p_end; ++kp) {
                    const size_t kv_off = (((page_base + (kp - p_start)) * INK2_HKV) + kvh) * INK2_D + hlane * 8u;
                    const uint4 kv_k = *(const uint4*)(pool_k + kv_off);
                    const uint4 kv_v = *(const uint4*)(pool_v + kv_off);
                    const float dot = bf16_oct_dot(kv_k,
                        make_float4(bf16x2_lo_f32(q_raw.x), bf16x2_hi_f32(q_raw.x),
                                    bf16x2_lo_f32(q_raw.y), bf16x2_hi_f32(q_raw.y)),
                        make_float4(bf16x2_lo_f32(q_raw.z), bf16x2_hi_f32(q_raw.z),
                                    bf16x2_lo_f32(q_raw.w), bf16x2_hi_f32(q_raw.w)));
                    float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
                    const uint32_t dist = qpos - kp;
                    if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);
                    const float nm = fmaxf(m_max, score);
                    const float al = expf(m_max - nm);
                    const float p  = expf(score - nm);
                    l_sum = fmaf(l_sum, al, p);
                    a0 = fmaf(a0, al, p * bf16x2_lo_f32(kv_v.x)); a1 = fmaf(a1, al, p * bf16x2_hi_f32(kv_v.x));
                    a2 = fmaf(a2, al, p * bf16x2_lo_f32(kv_v.y)); a3 = fmaf(a3, al, p * bf16x2_hi_f32(kv_v.y));
                    a4 = fmaf(a4, al, p * bf16x2_lo_f32(kv_v.z)); a5 = fmaf(a5, al, p * bf16x2_hi_f32(kv_v.z));
                    a6 = fmaf(a6, al, p * bf16x2_lo_f32(kv_v.w)); a7 = fmaf(a7, al, p * bf16x2_hi_f32(kv_v.w));
                    m_max = nm;
                }
            }
            const float inv_l = 1.0f / l_sum;
            float4 ga, gb;
            load_bf16x8_f32(gate + q_off, ga, gb);
            *(uint4*)(out + q_off) = pack_bf16x8(
                make_float4((a0 * inv_l) * dev_sigmoid(ga.x), (a1 * inv_l) * dev_sigmoid(ga.y),
                            (a2 * inv_l) * dev_sigmoid(ga.z), (a3 * inv_l) * dev_sigmoid(ga.w)),
                make_float4((a4 * inv_l) * dev_sigmoid(gb.x), (a5 * inv_l) * dev_sigmoid(gb.y),
                            (a6 * inv_l) * dev_sigmoid(gb.z), (a7 * inv_l) * dev_sigmoid(gb.w)));
        }
        return;
    }

    /* Exact-FP32 Tiled Shared-Memory FlashAttention (single session, B_q=8 x 3 GQA = 24x reuse, B_k=16 == 1 page!) */
    const uint32_t qpos0 = valid0 ? pos[m0] : 0u;
    const uint32_t qpos1 = valid1 ? pos[m1] : 0u;
    const size_t q0_off  = ((size_t)m0 * INK2_HQ + h) * INK2_D + hlane * 8u;
    const size_t q1_off  = ((size_t)m1 * INK2_HQ + h) * INK2_D + hlane * 8u;
    const uint4 q0_raw   = valid0 ? *(const uint4*)(q + q0_off) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1_raw   = valid1 ? *(const uint4*)(q + q1_off) : make_uint4(0u, 0u, 0u, 0u);

    const __nv_bfloat16* relp0 = valid0 ? (rel_logits + ((size_t)m0 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;
    const __nv_bfloat16* relp1 = valid1 ? (rel_logits + ((size_t)m1 * INK2_HQ + h) * INK2_REL_EXTENT) : nullptr;

    float m_max0 = valid0 ? sinks[(size_t)m0 * INK2_HQ + h] : 0.0f;
    float l_sum0 = 1.0f;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;

    float m_max1 = valid1 ? sinks[(size_t)m1 * INK2_HQ + h] : 0.0f;
    float l_sum1 = 1.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

    const int32_t* pt        = page_tables + (size_t)s_slot0 * max_pages_per_seq;
    const uint32_t max_qpos  = s_max_qpos;
    const uint32_t num_pages = (max_qpos / INK2_KV_PAGE_TOKENS) + 1u;

    for (uint32_t lp = 0u; lp < num_pages; ++lp) {
        const uint32_t k_base  = lp * INK2_KV_PAGE_TOKENS;
        const int32_t  ppage   = pt[lp];
        const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;

        for (uint32_t idx = tid; idx < 256u; idx += 192u) {
            const uint32_t r  = idx >> 4;
            const uint32_t c  = idx & 15u;
            const uint32_t kp = k_base + r;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (kp <= max_qpos) {
                const size_t off = (((page_base + r) * INK2_HKV) + kvh) * INK2_D + c * 8u;
                kv = *(const uint4*)(pool_k + off);
                vv = *(const uint4*)(pool_v + off);
            }
            s_k[r][c] = kv;
            s_v[r][c] = vv;
        }
        __syncthreads();

        const uint32_t r_lim = (k_base + 15u <= max_qpos) ? 16u : (max_qpos - k_base + 1u);
        for (uint32_t r = 0u; r < r_lim; ++r) {
            const uint32_t kp = k_base + r;
            const uint4 kv = s_k[r][hlane];
            const uint4 vv = s_v[r][hlane];
            const float v0 = bf16x2_lo_f32(vv.x), v1 = bf16x2_hi_f32(vv.x);
            const float v2 = bf16x2_lo_f32(vv.y), v3 = bf16x2_hi_f32(vv.y);
            const float v4 = bf16x2_lo_f32(vv.z), v5 = bf16x2_hi_f32(vv.z);
            const float v6 = bf16x2_lo_f32(vv.w), v7 = bf16x2_hi_f32(vv.w);

            if (valid0 && kp <= qpos0) {
                const float dot = bf16_oct_dot(kv,
                    make_float4(bf16x2_lo_f32(q0_raw.x), bf16x2_hi_f32(q0_raw.x),
                                bf16x2_lo_f32(q0_raw.y), bf16x2_hi_f32(q0_raw.y)),
                    make_float4(bf16x2_lo_f32(q0_raw.z), bf16x2_hi_f32(q0_raw.z),
                                bf16x2_lo_f32(q0_raw.w), bf16x2_hi_f32(q0_raw.w)));
                float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
                const uint32_t dist = qpos0 - kp;
                if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp0[dist]);
                const float nm = fmaxf(m_max0, score);
                const float al = expf(m_max0 - nm);
                const float p  = expf(score - nm);
                l_sum0 = fmaf(l_sum0, al, p);
                a0_0 = fmaf(a0_0, al, p * v0); a0_1 = fmaf(a0_1, al, p * v1);
                a0_2 = fmaf(a0_2, al, p * v2); a0_3 = fmaf(a0_3, al, p * v3);
                a0_4 = fmaf(a0_4, al, p * v4); a0_5 = fmaf(a0_5, al, p * v5);
                a0_6 = fmaf(a0_6, al, p * v6); a0_7 = fmaf(a0_7, al, p * v7);
                m_max0 = nm;
            }

            if (valid1 && kp <= qpos1) {
                const float dot = bf16_oct_dot(kv,
                    make_float4(bf16x2_lo_f32(q1_raw.x), bf16x2_hi_f32(q1_raw.x),
                                bf16x2_lo_f32(q1_raw.y), bf16x2_hi_f32(q1_raw.y)),
                    make_float4(bf16x2_lo_f32(q1_raw.z), bf16x2_hi_f32(q1_raw.z),
                                bf16x2_lo_f32(q1_raw.w), bf16x2_hi_f32(q1_raw.w)));
                float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
                const uint32_t dist = qpos1 - kp;
                if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp1[dist]);
                const float nm = fmaxf(m_max1, score);
                const float al = expf(m_max1 - nm);
                const float p  = expf(score - nm);
                l_sum1 = fmaf(l_sum1, al, p);
                a1_0 = fmaf(a1_0, al, p * v0); a1_1 = fmaf(a1_1, al, p * v1);
                a1_2 = fmaf(a1_2, al, p * v2); a1_3 = fmaf(a1_3, al, p * v3);
                a1_4 = fmaf(a1_4, al, p * v4); a1_5 = fmaf(a1_5, al, p * v5);
                a1_6 = fmaf(a1_6, al, p * v6); a1_7 = fmaf(a1_7, al, p * v7);
                m_max1 = nm;
            }
        }
        __syncthreads();
    }

    if (valid0) {
        const float inv_l = 1.0f / l_sum0;
        float4 ga, gb;
        load_bf16x8_f32(gate + q0_off, ga, gb);
        *(uint4*)(out + q0_off) = pack_bf16x8(
            make_float4((a0_0 * inv_l) * dev_sigmoid(ga.x), (a0_1 * inv_l) * dev_sigmoid(ga.y),
                        (a0_2 * inv_l) * dev_sigmoid(ga.z), (a0_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a0_4 * inv_l) * dev_sigmoid(gb.x), (a0_5 * inv_l) * dev_sigmoid(gb.y),
                        (a0_6 * inv_l) * dev_sigmoid(gb.z), (a0_7 * inv_l) * dev_sigmoid(gb.w)));
    }
    if (valid1) {
        const float inv_l = 1.0f / l_sum1;
        float4 ga, gb;
        load_bf16x8_f32(gate + q1_off, ga, gb);
        *(uint4*)(out + q1_off) = pack_bf16x8(
            make_float4((a1_0 * inv_l) * dev_sigmoid(ga.x), (a1_1 * inv_l) * dev_sigmoid(ga.y),
                        (a1_2 * inv_l) * dev_sigmoid(ga.z), (a1_3 * inv_l) * dev_sigmoid(ga.w)),
            make_float4((a1_4 * inv_l) * dev_sigmoid(gb.x), (a1_5 * inv_l) * dev_sigmoid(gb.y),
                        (a1_6 * inv_l) * dev_sigmoid(gb.z), (a1_7 * inv_l) * dev_sigmoid(gb.w)));
    }
}

/* M == 1 Split-K=4 Full Paged Decode Attention (96 CTAs = 2 CTAs/SM across all 48 SMs!) */
__global__ void __launch_bounds__(128) k_attn_full_m1_splitk(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ pool_k,
    const __nv_bfloat16* __restrict__ pool_v,
    uint32_t full_idx,
    const int32_t* __restrict__ page_tables,
    uint32_t max_pages_per_seq,
    const __nv_bfloat16* __restrict__ rel_logits,
    const uint32_t* __restrict__ slot_ids,
    const uint32_t* __restrict__ pos) {
    const uint32_t h     = blockIdx.x;        /* 0..23 */
    const uint32_t split = blockIdx.y;        /* 0..3 */
    const uint32_t hw    = threadIdx.x >> 4;  /* 0..7 */
    const uint32_t hlane = threadIdx.x & 15u; /* 0..15 */

    const uint32_t kvh       = h / INK2_GQA;
    const uint32_t slot      = slot_ids ? slot_ids[0] : 0u;
    const uint32_t qpos      = pos[0];
    const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;

    const size_t q_off = (size_t)h * INK2_D + hlane * 8u;
    const uint4 q_raw = *(const uint4*)(q + q_off);
    const __nv_bfloat16* relp = rel_logits + (size_t)h * INK2_REL_EXTENT;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    /* Each split processes pages lp = split, split+4, ...; 8 half-warps split the 16 tokens/page */
    for (uint32_t lp = split; lp < num_pages; lp += INK2_FULL_SPLITS) {
        const int32_t ppage = pt[lp];
        const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
        const uint32_t p_start = lp * INK2_KV_PAGE_TOKENS;

        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t poff = sub * 8u + hw;
            const uint32_t kp   = p_start + poff;
            if (kp <= qpos) {
                const size_t kv_off = (((page_base + poff) * INK2_HKV) + kvh) * INK2_D + hlane * 8u;
                const uint4 kv_k = *(const uint4*)(pool_k + kv_off);
                const uint4 kv_v = *(const uint4*)(pool_v + kv_off);

                const float dot = bf16_oct_dot(kv_k,
                    make_float4(bf16x2_lo_f32(q_raw.x), bf16x2_hi_f32(q_raw.x),
                                bf16x2_lo_f32(q_raw.y), bf16x2_hi_f32(q_raw.y)),
                    make_float4(bf16x2_lo_f32(q_raw.z), bf16x2_hi_f32(q_raw.z),
                                bf16x2_lo_f32(q_raw.w), bf16x2_hi_f32(q_raw.w)));
                float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
                const uint32_t dist = qpos - kp;
                if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

                const float new_max = fmaxf(m_max, score);
                const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
                const float p = expf(score - new_max);
                l_sum = fmaf(l_sum, alpha, p);
                a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
                a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
                a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
                a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
                a4 = fmaf(a4, alpha, p * bf16x2_lo_f32(kv_v.z));
                a5 = fmaf(a5, alpha, p * bf16x2_hi_f32(kv_v.z));
                a6 = fmaf(a6, alpha, p * bf16x2_lo_f32(kv_v.w));
                a7 = fmaf(a7, alpha, p * bf16x2_hi_f32(kv_v.w));
                m_max = new_max;
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_a[8][128];

    if (hlane == 0u) {
        sm_m[hw] = m_max;
        sm_l[hw] = l_sum;
    }
    *(float4*)(&sm_a[hw][hlane * 8u])      = make_float4(a0, a1, a2, a3);
    *(float4*)(&sm_a[hw][hlane * 8u + 4u]) = make_float4(a4, a5, a6, a7);
    __syncthreads();

    if (hw == 0u) {
        const float my_l = (hlane < 8u) ? sm_l[hlane] : 0.0f;
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        float* dst = g_full_attn_partial + ((size_t)h * INK2_FULL_SPLITS + split) * 132u;
        if (hlane == 0u) {
            dst[0] = gm;
            dst[1] = gl;
        }
        *(float4*)(dst + 4u + hlane * 8u)      = o_lo;
        *(float4*)(dst + 4u + hlane * 8u + 4u) = o_hi;
    }
}

__global__ void __launch_bounds__(32) k_attn_full_m1_reduce(
    const float* __restrict__ sinks,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out) {
    const uint32_t h     = blockIdx.x;
    const uint32_t hlane = threadIdx.x;
    if (hlane >= 16u) return;

    const float sink_m = sinks[h];
    float my_m = (hlane == INK2_FULL_SPLITS) ? sink_m : -FLT_MAX;
    float my_l = (hlane == INK2_FULL_SPLITS) ? 1.0f : 0.0f;
    if (hlane < INK2_FULL_SPLITS) {
        const float* src = g_full_attn_partial + ((size_t)h * INK2_FULL_SPLITS + hlane) * 132u;
        my_m = src[0];
        my_l = src[1];
    }
    float gm = (my_l > 0.0f) ? my_m : -FLT_MAX;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
    }
    const float my_sc = (my_l > 0.0f) ? expf(my_m - gm) : 0.0f;
    const float gl = halfwarp_sum(my_l * my_sc);

    float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t s = 0u; s < INK2_FULL_SPLITS; ++s) {
        const float sc = __shfl_sync(0x0000ffffu, my_sc, (int)s);
        if (sc > 0.0f) {
            const float* src = g_full_attn_partial + ((size_t)h * INK2_FULL_SPLITS + s) * 132u + 4u + hlane * 8u;
            const float4 al = *(const float4*)(src);
            const float4 ah = *(const float4*)(src + 4u);
            o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
            o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
            o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
            o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
        }
    }

    const float inv_l = 1.0f / gl;
    const size_t q_off = (size_t)h * INK2_D + hlane * 8u;
    float4 ga, gb;
    load_bf16x8_f32(gate + q_off, ga, gb);
    *(uint4*)(out + q_off) = pack_bf16x8(
        make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                    (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
        make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                    (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
}

/* Multi-warp (16 half-warps) Full Paged Attention for 1 < M < 16 */
__global__ void __launch_bounds__(256, 2) k_attn_full_mw(
    const __nv_bfloat16* __restrict__ q,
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
    const uint32_t m     = blockIdx.y;
    const uint32_t h     = blockIdx.x;
    const uint32_t hw    = threadIdx.x >> 4;  /* 0..15 */
    const uint32_t hlane = threadIdx.x & 15u; /* 0..15 */
    if (m >= M || h >= INK2_HQ) return;

    const uint32_t kvh       = h / INK2_GQA;
    const uint32_t slot      = slot_ids ? slot_ids[m] : 0u;
    const uint32_t qpos      = pos[m];
    const uint32_t num_pages = (qpos / INK2_KV_PAGE_TOKENS) + 1u;
    const int32_t* pt        = page_tables + (size_t)slot * max_pages_per_seq;

    const size_t q_off = ((size_t)m * INK2_HQ + h) * INK2_D + hlane * 8u;
    const uint4 q_raw = *(const uint4*)(q + q_off);
    const __nv_bfloat16* relp = rel_logits + ((size_t)m * INK2_HQ + h) * INK2_REL_EXTENT;

    float m_max = (hw == 0u) ? sinks[(size_t)m * INK2_HQ + h] : -FLT_MAX;
    float l_sum = (hw == 0u) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    /* 16 half-warps map 1-to-1 to the 16 tokens in every KV page! */
    for (uint32_t lp = 0u; lp < num_pages; ++lp) {
        const uint32_t kp = lp * INK2_KV_PAGE_TOKENS + hw;
        if (kp <= qpos) {
            const int32_t ppage = pt[lp];
            const size_t page_base = ((size_t)ppage * INK2_N_FULL_LOGICAL + full_idx) * INK2_KV_PAGE_TOKENS;
            const size_t kv_off = (((page_base + hw) * INK2_HKV) + kvh) * INK2_D + hlane * 8u;
            const uint4 kv_k = *(const uint4*)(pool_k + kv_off);
            const uint4 kv_v = *(const uint4*)(pool_v + kv_off);

            const float dot = bf16_oct_dot(kv_k,
                make_float4(bf16x2_lo_f32(q_raw.x), bf16x2_hi_f32(q_raw.x),
                            bf16x2_lo_f32(q_raw.y), bf16x2_hi_f32(q_raw.y)),
                make_float4(bf16x2_lo_f32(q_raw.z), bf16x2_hi_f32(q_raw.z),
                            bf16x2_lo_f32(q_raw.w), bf16x2_hi_f32(q_raw.w)));
            float score = halfwarp_sum(dot) * INK2_INV_SQRT_D;
            const uint32_t dist = qpos - kp;
            if (dist < INK2_REL_EXTENT) score += bf16_to_f32(relp[dist]);

            const float new_max = fmaxf(m_max, score);
            const float alpha = (l_sum > 0.0f) ? expf(m_max - new_max) : 0.0f;
            const float p = expf(score - new_max);
            l_sum = fmaf(l_sum, alpha, p);
            a0 = fmaf(a0, alpha, p * bf16x2_lo_f32(kv_v.x));
            a1 = fmaf(a1, alpha, p * bf16x2_hi_f32(kv_v.x));
            a2 = fmaf(a2, alpha, p * bf16x2_lo_f32(kv_v.y));
            a3 = fmaf(a3, alpha, p * bf16x2_hi_f32(kv_v.y));
            a4 = fmaf(a4, alpha, p * bf16x2_lo_f32(kv_v.z));
            a5 = fmaf(a5, alpha, p * bf16x2_hi_f32(kv_v.z));
            a6 = fmaf(a6, alpha, p * bf16x2_lo_f32(kv_v.w));
            a7 = fmaf(a7, alpha, p * bf16x2_hi_f32(kv_v.w));
            m_max = new_max;
        }
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_a[16][128];

    if (hlane == 0u) {
        sm_m[hw] = m_max;
        sm_l[hw] = l_sum;
    }
    *(float4*)(&sm_a[hw][hlane * 8u])      = make_float4(a0, a1, a2, a3);
    *(float4*)(&sm_a[hw][hlane * 8u + 4u]) = make_float4(a4, a5, a6, a7);
    __syncthreads();

    if (hw == 0u) {
        const float my_l = sm_l[hlane];
        float gm = (my_l > 0.0f) ? sm_m[hlane] : -FLT_MAX;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0x0000ffffu, gm, off));
        }
        const float my_sc = (my_l > 0.0f) ? expf(sm_m[hlane] - gm) : 0.0f;
        const float gl = halfwarp_sum(my_l * my_sc);

        float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const float sc = __shfl_sync(0x0000ffffu, my_sc, w);
            if (sc > 0.0f) {
                const float4 al = *(const float4*)(&sm_a[w][hlane * 8u]);
                const float4 ah = *(const float4*)(&sm_a[w][hlane * 8u + 4u]);
                o_lo.x = fmaf(al.x, sc, o_lo.x); o_lo.y = fmaf(al.y, sc, o_lo.y);
                o_lo.z = fmaf(al.z, sc, o_lo.z); o_lo.w = fmaf(al.w, sc, o_lo.w);
                o_hi.x = fmaf(ah.x, sc, o_hi.x); o_hi.y = fmaf(ah.y, sc, o_hi.y);
                o_hi.z = fmaf(ah.z, sc, o_hi.z); o_hi.w = fmaf(ah.w, sc, o_hi.w);
            }
        }
        const float inv_l = 1.0f / gl;
        float4 ga, gb;
        load_bf16x8_f32(gate + q_off, ga, gb);
        *(uint4*)(out + q_off) = pack_bf16x8(
            make_float4((o_lo.x * inv_l) * dev_sigmoid(ga.x), (o_lo.y * inv_l) * dev_sigmoid(ga.y),
                        (o_lo.z * inv_l) * dev_sigmoid(ga.z), (o_lo.w * inv_l) * dev_sigmoid(ga.w)),
            make_float4((o_hi.x * inv_l) * dev_sigmoid(gb.x), (o_hi.y * inv_l) * dev_sigmoid(gb.y),
                        (o_hi.z * inv_l) * dev_sigmoid(gb.z), (o_hi.w * inv_l) * dev_sigmoid(gb.w)));
    }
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
    if (M == 1u) {
        dim3 grid(INK2_HQ, INK2_FULL_SPLITS);
        k_attn_full_m1_splitk<<<grid, 128, 0, stream>>>(
            d_q, d_pool_k, d_pool_v, full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_slot_ids, d_pos);
        k_attn_full_m1_reduce<<<INK2_HQ, 32, 0, stream>>>(d_sinks, d_gate, d_out);
    } else if (M >= 16u) {
        dim3 grid(INK2_HKV, (M + 7u) / 8u);
        k_attn_full_tiled<<<grid, 192, 0, stream>>>(
            d_q, d_pool_k, d_pool_v, full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
    } else {
        dim3 grid(INK2_HQ, M);
        k_attn_full_mw<<<grid, 256, 0, stream>>>(
            d_q, d_pool_k, d_pool_v, full_idx, d_page_tables, max_pages_per_seq,
            d_rel_logits, d_sinks, d_gate, d_slot_ids, d_pos, d_out, M);
    }
}

/* ============================================================================
 * 10. Vectorized Residual & Conversion Helpers, Logit Softcap, Argmax, KV Page Copy
 * ============================================================================ */
__global__ void k_add_bf16_to_f32_vec4(const __nv_bfloat16* __restrict__ a,
                                       const __nv_bfloat16* __restrict__ b,
                                       float* __restrict__ out, uint32_t n4) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 va = load_bf16x4_f32(a + (size_t)i * 4u);
        const float4 vb = load_bf16x4_f32(b + (size_t)i * 4u);
        ((float4*)out)[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}

__global__ void k_add_bf16_to_f32(const __nv_bfloat16* a, const __nv_bfloat16* b, float* out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(a[i]) + bf16_to_f32(b[i]);
}

void launch_residual_add_bf16_to_f32(const __nv_bfloat16* d_a, const __nv_bfloat16* d_b,
                                     float* d_out, uint32_t n_elems, cudaStream_t stream) {
    if (n_elems == 0u) return;
    if ((n_elems & 3u) == 0u) {
        const uint32_t n4 = n_elems >> 2;
        k_add_bf16_to_f32_vec4<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_a, d_b, d_out, n4);
    } else {
        k_add_bf16_to_f32<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(d_a, d_b, d_out, n_elems);
    }
}

__global__ void k_bf16_to_f32_vec4(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, uint32_t n4) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        ((float4*)out)[i] = load_bf16x4_f32(in + (size_t)i * 4u);
    }
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* in, float* out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(in[i]);
}

void launch_bf16_to_f32(const __nv_bfloat16* d_in, float* d_out, uint32_t n_elems, cudaStream_t stream) {
    if (n_elems == 0u) return;
    if ((n_elems & 3u) == 0u) {
        const uint32_t n4 = n_elems >> 2;
        k_bf16_to_f32_vec4<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_in, d_out, n4);
    } else {
        k_bf16_to_f32<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(d_in, d_out, n_elems);
    }
}

__global__ void k_add_f32_bf16_to_bf16_vec4(const float* __restrict__ res,
                                            const __nv_bfloat16* __restrict__ delta,
                                            __nv_bfloat16* __restrict__ out, uint32_t n4) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 r = ((const float4*)res)[i];
        const float4 d = load_bf16x4_f32(delta + (size_t)i * 4u);
        ((uint2*)out)[i] = pack_bf16x4(make_float4(r.x + d.x, r.y + d.y, r.z + d.z, r.w + d.w));
    }
}

__global__ void k_add_f32_bf16_to_bf16(const float* res, const __nv_bfloat16* delta,
                                       __nv_bfloat16* out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(res[i] + bf16_to_f32(delta[i]));
}

void launch_residual_add_f32_bf16_to_bf16(const float* d_res, const __nv_bfloat16* d_delta,
                                          __nv_bfloat16* d_out, uint32_t n_elems, cudaStream_t stream) {
    if (n_elems == 0u) return;
    if ((n_elems & 3u) == 0u) {
        const uint32_t n4 = n_elems >> 2;
        k_add_f32_bf16_to_bf16_vec4<<<(n4 + 63u) / 64u, 64, 0, stream>>>(d_res, d_delta, d_out, n4);
    } else {
        k_add_f32_bf16_to_bf16<<<(n_elems + 255u) / 256u, 256, 0, stream>>>(d_res, d_delta, d_out, n_elems);
    }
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

/* ============================================================================
 * 14. Transactional M=8 DSpark Speculative Verify & Commit Kernels (Slot 0)
 * ============================================================================ */
__global__ void __launch_bounds__(32) k_prep_verify_m8_inputs(
    int32_t anchor_tok,
    const int32_t* __restrict__ draft_out,
    uint32_t start_pos,
    int32_t* __restrict__ tok_in,
    uint32_t* __restrict__ pos_in,
    uint32_t* __restrict__ slot_in)
{
    const uint32_t i = threadIdx.x;
    if (i < 8u) {
        tok_in[i]  = (i == 0u) ? anchor_tok : draft_out[i - 1u];
        pos_in[i]  = start_pos + i;
        slot_in[i] = 0u;
    }
}

void launch_prep_verify_m8_inputs(int32_t anchor_tok,
                                  const int32_t* d_draft_out,
                                  uint32_t start_pos,
                                  int32_t* d_tok_in,
                                  uint32_t* d_pos_in,
                                  uint32_t* d_slot_in,
                                  cudaStream_t stream) {
    k_prep_verify_m8_inputs<<<1, 32, 0, stream>>>(
        anchor_tok, d_draft_out, start_pos, d_tok_in, d_pos_in, d_slot_in);
}

/* Exact 1-launch in-place sconv state commit for acc in 1..8 across all 48 logical layers.
 * Per-layer sconv layout (19968 floats): K[3,1024] @ 0, V[3,1024] @ 3072, ATTN[3,2304] @ 6144, MLP[3,2304] @ 13056.
 * Per-layer verify_in layout (53248 BF16): K[8,1024] @ 0, V[8,1024] @ 8192, ATTN[8,2304] @ 16384, MLP[8,2304] @ 34816. */
__global__ void __launch_bounds__(128) k_sconv_commit_prefix(
    float* __restrict__ sconv_slot0,
    const __nv_bfloat16* __restrict__ verify_in,
    uint32_t acc)
{
    const uint32_t log_idx = blockIdx.y;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (log_idx >= INK2_N_LOGICAL || g >= 6656u) return;

    uint32_t state_off, vin_off, C, c;
    if (g < 1024u) {
        state_off = 0u;     vin_off = 0u;     C = 1024u; c = g;
    } else if (g < 2048u) {
        state_off = 3072u;  vin_off = 8192u;  C = 1024u; c = g - 1024u;
    } else if (g < 4352u) {
        state_off = 6144u;  vin_off = 16384u; C = 2304u; c = g - 2048u;
    } else {
        state_off = 13056u; vin_off = 34816u; C = 2304u; c = g - 4352u;
    }

    float* st = sconv_slot0 + (size_t)log_idx * 19968u + state_off;
    const __nv_bfloat16* vin = verify_in + (size_t)log_idx * 53248u + vin_off;

    const float s1 = st[1u * C + c];
    const float s2 = st[2u * C + c];
    float n0, n1, n2;
    if (acc == 1u) {
        n0 = s1;
        n1 = s2;
        n2 = bf16_to_f32(vin[0u * C + c]);
    } else if (acc == 2u) {
        n0 = s2;
        n1 = bf16_to_f32(vin[0u * C + c]);
        n2 = bf16_to_f32(vin[1u * C + c]);
    } else {
        n0 = bf16_to_f32(vin[(size_t)(acc - 3u) * C + c]);
        n1 = bf16_to_f32(vin[(size_t)(acc - 2u) * C + c]);
        n2 = bf16_to_f32(vin[(size_t)(acc - 1u) * C + c]);
    }
    st[0u * C + c] = n0;
    st[1u * C + c] = n1;
    st[2u * C + c] = n2;
}

void launch_sconv_commit_prefix(float* d_sconv_slot0,
                                const __nv_bfloat16* d_verify_in,
                                uint32_t acc,
                                cudaStream_t stream) {
    if (acc == 0u || acc > 8u) return;
    dim3 grid((6656u + 127u) / 128u, INK2_N_LOGICAL);
    k_sconv_commit_prefix<<<grid, 128, 0, stream>>>(d_sconv_slot0, d_verify_in, acc);
}

/* Exact 1-launch sliding-window KV ring commit across all 40 SWA layers for slot 0 */
__global__ void __launch_bounds__(128) k_swa_verify_commit_all(
    const __nv_bfloat16* __restrict__ verify_k,
    const __nv_bfloat16* __restrict__ verify_v,
    __nv_bfloat16* __restrict__ ring_k,
    __nv_bfloat16* __restrict__ ring_v,
    uint32_t start_pos,
    uint32_t acc)
{
    const uint32_t swa_idx = blockIdx.x;
    const uint32_t i       = blockIdx.y;
    const uint32_t c       = threadIdx.x; /* 0..127 -> 128 * 8 = 1024 BF16 */
    if (swa_idx >= INK2_N_SWA_LOGICAL || i >= acc) return;

    const uint32_t rt = (start_pos + i) & (INK2_SWA_WINDOW - 1u);
    const size_t src_off = ((size_t)swa_idx * 8u + i) * 128u + c;
    const size_t dst_off = ((size_t)swa_idx * INK2_SWA_WINDOW + rt) * 128u + c;
    ((uint4*)ring_k)[dst_off] = ((const uint4*)verify_k)[src_off];
    ((uint4*)ring_v)[dst_off] = ((const uint4*)verify_v)[src_off];
}

void launch_swa_verify_commit_all(const __nv_bfloat16* d_verify_k,
                                  const __nv_bfloat16* d_verify_v,
                                  __nv_bfloat16* d_ring_k,
                                  __nv_bfloat16* d_ring_v,
                                  uint32_t start_pos,
                                  uint32_t acc,
                                  cudaStream_t stream) {
    if (acc == 0u || acc > 8u) return;
    dim3 grid(INK2_N_SWA_LOGICAL, acc);
    k_swa_verify_commit_all<<<grid, 128, 0, stream>>>(
        d_verify_k, d_verify_v, d_ring_k, d_ring_v, start_pos, acc);
}

} /* namespace ink2 */
} /* namespace sparkles */
