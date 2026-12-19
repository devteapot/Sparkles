/*
 * Core SM121 CUDA Kernels for Muse-Glimmer-1.5-30B:
 *   - Normed embedding lookup (BF16 and native ModelOpt NVFP4, weightless RMSNorm)
 *   - Centered RMSNorm (1 + w) & Standard RMSNorm (w)
 *   - Fused Centered RMSNorm + Residual Add (post-attention & post-FFN)
 *   - Fused Split-GateUp SwiGLU activation
 *   - Coalesced SM121 BF16 & ModelOpt NVFP4 GEMV (M = 1..4, BF16 & FP32 outputs)
 *   - Streaming SM121 NVFP4 -> BF16 tile dequantization (M > 4 cuBLAS prefill)
 *   - Post-LM-head output_multiplier + final_logit_softcapping (tanh)
 *   - Exact batched sampler (greedy, temperature, top-k, top-p, min-p, presence penalty)
 *   - Exact teacher-forced target logprob kernel
 *
 * Guarantees: STACK:0, LOCAL:0, CALL.REL == 0 across all kernels.
 */

#include "glimmer_common.cuh"
#include "glimmer_kernels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

namespace sparkles {
namespace glimmer {
namespace {

static constexpr uint32_t kCoreBlock = 256u;

/* ============================================================================
 * 1. MuseGlimmerTextNormedEmbedding (Embedding + Weightless RMSNorm)
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_embed_normed(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const int32_t tok = token_ids[t];
    __nv_bfloat16* dst = out + (uint64_t)t * H;
    if (tok < 0 || (uint32_t)tok >= V) {
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = f32_to_bf16(0.0f);
        }
        return;
    }

    const __nv_bfloat16* src = embed_table + (uint64_t)(uint32_t)tok * H;
    const bool vec_ok = ((H & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u);

    __shared__ float s_red[8];
    float sq = 0.0f;

    if (vec_ok) {
        const uint32_t vdim = H >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 u = sv[i];
            const float x0 = bf16x2_lo_f32(u.x), x1 = bf16x2_hi_f32(u.x);
            const float x2 = bf16x2_lo_f32(u.y), x3 = bf16x2_hi_f32(u.y);
            const float x4 = bf16x2_lo_f32(u.z), x5 = bf16x2_hi_f32(u.z);
            const float x6 = bf16x2_lo_f32(u.w), x7 = bf16x2_hi_f32(u.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            const float x = bf16_to_f32(src[i]);
            sq = fmaf(x, x, sq);
        }
    }

    const float tot = block_sum(sq, s_red);
    const float inv_rms = rsqrtf(tot * fast_rcp_f32((float)H) + eps);

    if (vec_ok) {
        const uint32_t vdim = H >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 u = sv[i];
            const uint2 lo = pack_bf16x4(make_float4(
                bf16x2_lo_f32(u.x) * inv_rms, bf16x2_hi_f32(u.x) * inv_rms,
                bf16x2_lo_f32(u.y) * inv_rms, bf16x2_hi_f32(u.y) * inv_rms));
            const uint2 hi = pack_bf16x4(make_float4(
                bf16x2_lo_f32(u.z) * inv_rms, bf16x2_hi_f32(u.z) * inv_rms,
                bf16x2_lo_f32(u.w) * inv_rms, bf16x2_hi_f32(u.w) * inv_rms));
            dv[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = f32_to_bf16(bf16_to_f32(src[i]) * inv_rms);
        }
    }
}

__global__ void __launch_bounds__(kCoreBlock) k_embed_normed_nvfp4(
    const uint8_t* __restrict__ embed_w,
    const uint8_t* __restrict__ embed_s,
    float scale2,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const int32_t tok = token_ids[t];
    __nv_bfloat16* dst = out + (uint64_t)t * H;
    if (tok < 0 || (uint32_t)tok >= V) {
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = f32_to_bf16(0.0f);
        }
        return;
    }

    const uint32_t half_h  = H >> 1;
    const uint32_t n_blk16 = H >> 4;
    const uint8_t* w_row   = embed_w + (uint64_t)(uint32_t)tok * half_h;
    const uint8_t* s_row   = embed_s + (uint64_t)(uint32_t)tok * n_blk16;
    const bool vec_ok = ((H & 15u) == 0u) &&
                        (((uintptr_t)w_row & 7u) == 0u) &&
                        (((uintptr_t)dst & 15u) == 0u);

    __shared__ float s_red[8];
    float sq = 0.0f;

    if (vec_ok) {
        const uint2* wv = reinterpret_cast<const uint2*>(w_row);
        for (uint32_t b = threadIdx.x; b < n_blk16; b += blockDim.x) {
            const uint2 q  = wv[b];
            const float sc = e4m3_to_f32(s_row[b]) * scale2;
            uint32_t w0, w1, w2, w3;
            e2m1x8_to_bf16x2x4_sm121(q.x, w0, w1, w2, w3);
            float v;
            v = bf16x2_lo_f32(w0) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w0) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w1) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w1) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w2) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w2) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w3) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w3) * sc; sq = fmaf(v, v, sq);

            e2m1x8_to_bf16x2x4_sm121(q.y, w0, w1, w2, w3);
            v = bf16x2_lo_f32(w0) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w0) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w1) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w1) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w2) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w2) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w3) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w3) * sc; sq = fmaf(v, v, sq);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < half_h; i += blockDim.x) {
            const float sc  = e4m3_to_f32(s_row[i >> 3]) * scale2;
            const float2 p  = fp4x2_to_f32x2(w_row[i]);
            const float v0  = p.x * sc;
            const float v1  = p.y * sc;
            sq = fmaf(v0, v0, sq);
            sq = fmaf(v1, v1, sq);
        }
    }

    const float tot     = block_sum(sq, s_red);
    const float inv_rms = rsqrtf(tot * fast_rcp_f32((float)H) + eps);

    if (vec_ok) {
        const uint2* wv = reinterpret_cast<const uint2*>(w_row);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t b = threadIdx.x; b < n_blk16; b += blockDim.x) {
            const uint2 q   = wv[b];
            const float eff = (e4m3_to_f32(s_row[b]) * scale2) * inv_rms;
            uint32_t w0, w1, w2, w3;
            e2m1x8_to_bf16x2x4_sm121(q.x, w0, w1, w2, w3);
            dv[(uint64_t)b * 2u + 0u] = glimmer_pack_bf16x8(
                make_float4(bf16x2_lo_f32(w0) * eff, bf16x2_hi_f32(w0) * eff,
                            bf16x2_lo_f32(w1) * eff, bf16x2_hi_f32(w1) * eff),
                make_float4(bf16x2_lo_f32(w2) * eff, bf16x2_hi_f32(w2) * eff,
                            bf16x2_lo_f32(w3) * eff, bf16x2_hi_f32(w3) * eff));

            e2m1x8_to_bf16x2x4_sm121(q.y, w0, w1, w2, w3);
            dv[(uint64_t)b * 2u + 1u] = glimmer_pack_bf16x8(
                make_float4(bf16x2_lo_f32(w0) * eff, bf16x2_hi_f32(w0) * eff,
                            bf16x2_lo_f32(w1) * eff, bf16x2_hi_f32(w1) * eff),
                make_float4(bf16x2_lo_f32(w2) * eff, bf16x2_hi_f32(w2) * eff,
                            bf16x2_lo_f32(w3) * eff, bf16x2_hi_f32(w3) * eff));
        }
    } else {
        for (uint32_t i = threadIdx.x; i < half_h; i += blockDim.x) {
            const float eff = (e4m3_to_f32(s_row[i >> 3]) * scale2) * inv_rms;
            const float2 p  = fp4x2_to_f32x2(w_row[i]);
            dst[i * 2u + 0u] = f32_to_bf16(p.x * eff);
            dst[i * 2u + 1u] = f32_to_bf16(p.y * eff);
        }
    }
}

/* ============================================================================
 * 2. Centered RMSNorm (1 + w) and Standard RMSNorm (w)
 * ============================================================================ */

template <bool CENTERED>
__global__ void __launch_bounds__(kCoreBlock) k_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t D, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const __nv_bfloat16* src = x + (uint64_t)t * D;
    __nv_bfloat16*       dst = out + (uint64_t)t * D;
    const bool vec_ok = ((D & 7u) == 0u) &&
                        ((((uintptr_t)src | (uintptr_t)w | (uintptr_t)dst) & 15u) == 0u);

    __shared__ float s_red[8];
    float sq = 0.0f;

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 u = sv[i];
            const float x0 = bf16x2_lo_f32(u.x), x1 = bf16x2_hi_f32(u.x);
            const float x2 = bf16x2_lo_f32(u.y), x3 = bf16x2_hi_f32(u.y);
            const float x4 = bf16x2_lo_f32(u.z), x5 = bf16x2_hi_f32(u.z);
            const float x6 = bf16x2_lo_f32(u.w), x7 = bf16x2_hi_f32(u.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = bf16_to_f32(src[i]);
            sq = fmaf(v, v, sq);
        }
    }

    const float tot = block_sum(sq, s_red);
    const float inv_rms = rsqrtf(tot * fast_rcp_f32((float)D) + eps);
    constexpr float kWOff = CENTERED ? 1.0f : 0.0f;

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 xu = sv[i];
            const uint4 wu = wv[i];
            const uint2 lo = pack_bf16x4(make_float4(
                (bf16x2_lo_f32(xu.x) * inv_rms) * (kWOff + bf16x2_lo_f32(wu.x)),
                (bf16x2_hi_f32(xu.x) * inv_rms) * (kWOff + bf16x2_hi_f32(wu.x)),
                (bf16x2_lo_f32(xu.y) * inv_rms) * (kWOff + bf16x2_lo_f32(wu.y)),
                (bf16x2_hi_f32(xu.y) * inv_rms) * (kWOff + bf16x2_hi_f32(wu.y))));
            const uint2 hi = pack_bf16x4(make_float4(
                (bf16x2_lo_f32(xu.z) * inv_rms) * (kWOff + bf16x2_lo_f32(wu.z)),
                (bf16x2_hi_f32(xu.z) * inv_rms) * (kWOff + bf16x2_hi_f32(wu.z)),
                (bf16x2_lo_f32(xu.w) * inv_rms) * (kWOff + bf16x2_lo_f32(wu.w)),
                (bf16x2_hi_f32(xu.w) * inv_rms) * (kWOff + bf16x2_hi_f32(wu.w))));
            dv[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = bf16_to_f32(src[i]);
            const float g = kWOff + bf16_to_f32(w[i]);
            dst[i] = f32_to_bf16((v * inv_rms) * g);
        }
    }
}

/* ============================================================================
 * 3. Fused Centered RMSNorm (1 + w) + Residual Add
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_centered_rmsnorm_residual_add_bf16(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ w,
    uint32_t T, uint32_t D, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __nv_bfloat16*       res = residual + (uint64_t)t * D;
    const __nv_bfloat16* src = sub      + (uint64_t)t * D;
    const bool vec_ok = ((D & 7u) == 0u) &&
                        ((((uintptr_t)res | (uintptr_t)src | (uintptr_t)w) & 15u) == 0u);

    __shared__ float s_red[8];
    float sq = 0.0f;

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 u = sv[i];
            const float x0 = bf16x2_lo_f32(u.x), x1 = bf16x2_hi_f32(u.x);
            const float x2 = bf16x2_lo_f32(u.y), x3 = bf16x2_hi_f32(u.y);
            const float x4 = bf16x2_lo_f32(u.z), x5 = bf16x2_hi_f32(u.z);
            const float x6 = bf16x2_lo_f32(u.w), x7 = bf16x2_hi_f32(u.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = bf16_to_f32(src[i]);
            sq = fmaf(v, v, sq);
        }
    }

    const float tot = block_sum(sq, s_red);
    const float inv_rms = rsqrtf(tot * fast_rcp_f32((float)D) + eps);

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        uint4*       rv = reinterpret_cast<uint4*>(res);
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 ru = rv[i];
            const uint4 su = sv[i];
            const uint4 wu = wv[i];
            const uint2 nlo = pack_bf16x4(make_float4(
                (bf16x2_lo_f32(su.x) * inv_rms) * (1.0f + bf16x2_lo_f32(wu.x)),
                (bf16x2_hi_f32(su.x) * inv_rms) * (1.0f + bf16x2_hi_f32(wu.x)),
                (bf16x2_lo_f32(su.y) * inv_rms) * (1.0f + bf16x2_lo_f32(wu.y)),
                (bf16x2_hi_f32(su.y) * inv_rms) * (1.0f + bf16x2_hi_f32(wu.y))));
            const uint2 nhi = pack_bf16x4(make_float4(
                (bf16x2_lo_f32(su.z) * inv_rms) * (1.0f + bf16x2_lo_f32(wu.z)),
                (bf16x2_hi_f32(su.z) * inv_rms) * (1.0f + bf16x2_hi_f32(wu.z)),
                (bf16x2_lo_f32(su.w) * inv_rms) * (1.0f + bf16x2_lo_f32(wu.w)),
                (bf16x2_hi_f32(su.w) * inv_rms) * (1.0f + bf16x2_hi_f32(wu.w))));
            const uint2 olo = pack_bf16x4(make_float4(
                bf16x2_lo_f32(ru.x) + bf16x2_lo_f32(nlo.x),
                bf16x2_hi_f32(ru.x) + bf16x2_hi_f32(nlo.x),
                bf16x2_lo_f32(ru.y) + bf16x2_lo_f32(nlo.y),
                bf16x2_hi_f32(ru.y) + bf16x2_hi_f32(nlo.y)));
            const uint2 ohi = pack_bf16x4(make_float4(
                bf16x2_lo_f32(ru.z) + bf16x2_lo_f32(nhi.x),
                bf16x2_hi_f32(ru.z) + bf16x2_hi_f32(nhi.x),
                bf16x2_lo_f32(ru.w) + bf16x2_lo_f32(nhi.y),
                bf16x2_hi_f32(ru.w) + bf16x2_hi_f32(nhi.y)));
            rv[i] = make_uint4(olo.x, olo.y, ohi.x, ohi.y);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float n = round_to_bf16_f32((bf16_to_f32(src[i]) * inv_rms) * (1.0f + bf16_to_f32(w[i])));
            res[i] = f32_to_bf16(bf16_to_f32(res[i]) + n);
        }
    }
}

/* ============================================================================
 * 4. Fused Split-GateUp SwiGLU: gate_up[T, 2*I] -> act[T, I]
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_swiglu_split_bf16_vec8(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ act,
    uint32_t T, uint32_t I)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t vdim = I >> 3;
    const uint32_t idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vdim) return;

    const __nv_bfloat16* row = gate_up + (uint64_t)t * (2ull * I);
    const uint4 g = reinterpret_cast<const uint4*>(row)[idx];
    const uint4 u = reinterpret_cast<const uint4*>(row + I)[idx];

    auto swiglu_pair = [](uint32_t gp, uint32_t up) -> uint32_t {
        const float s0 = round_to_bf16_f32(glimmer_silu_f32(bf16x2_lo_f32(gp)));
        const float s1 = round_to_bf16_f32(glimmer_silu_f32(bf16x2_hi_f32(gp)));
        const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(
            s0 * bf16x2_lo_f32(up),
            s1 * bf16x2_hi_f32(up)));
        return *reinterpret_cast<const uint32_t*>(&b);
    };

    const uint4 out_v = make_uint4(
        swiglu_pair(g.x, u.x),
        swiglu_pair(g.y, u.y),
        swiglu_pair(g.z, u.z),
        swiglu_pair(g.w, u.w));
    reinterpret_cast<uint4*>(act + (uint64_t)t * I)[idx] = out_v;
}

__global__ void __launch_bounds__(kCoreBlock) k_swiglu_split_bf16_scalar(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ act,
    uint32_t T, uint32_t I)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;

    const __nv_bfloat16* row = gate_up + (uint64_t)t * (2ull * I);
    const float g = bf16_to_f32(row[i]);
    const float u = bf16_to_f32(row[I + i]);
    const float s = round_to_bf16_f32(glimmer_silu_f32(g));
    act[(uint64_t)t * I + i] = f32_to_bf16(s * u);
}

/* ============================================================================
 * 5. Coalesced SM121 BF16 GEMV / Small-M Matmul (M = 1..4)
 *    8 warps per CTA (256 threads) = 8 output rows per CTA.
 *    Streams W with L1::no_allocate + L2::evict_first; keeps X hot in L1.
 * ============================================================================ */

template <int M_VAL, bool OUT_F32>
__global__ void __launch_bounds__(256) k_bf16_gemv_vec8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    uint32_t N, uint32_t K)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    if (row >= N) return;

    const uint32_t vdim   = K >> 3;
    const uint64_t l2_pol = l2_evict_first_policy();
    const uint4* w_row    = reinterpret_cast<const uint4*>(W + (uint64_t)row * K);
    const uint4* x_base   = reinterpret_cast<const uint4*>(X);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint32_t i = lane; i < vdim; i += 32u) {
        const uint4 wv = glimmer_ld_weight_u4(w_row + i, l2_pol);
        acc0 = glimmer_bf16x8_fma_f32(acc0, x_base[i], wv);
        if constexpr (M_VAL >= 2) acc1 = glimmer_bf16x8_fma_f32(acc1, x_base[(uint64_t)vdim + i], wv);
        if constexpr (M_VAL >= 3) acc2 = glimmer_bf16x8_fma_f32(acc2, x_base[(uint64_t)2u * vdim + i], wv);
        if constexpr (M_VAL >= 4) acc3 = glimmer_bf16x8_fma_f32(acc3, x_base[(uint64_t)3u * vdim + i], wv);
    }

    acc0 = warp_sum(acc0);
    if constexpr (M_VAL >= 2) acc1 = warp_sum(acc1);
    if constexpr (M_VAL >= 3) acc2 = warp_sum(acc2);
    if constexpr (M_VAL >= 4) acc3 = warp_sum(acc3);

    if (lane == 0u) {
        if constexpr (OUT_F32) {
            float* out = reinterpret_cast<float*>(Y);
            out[row] = acc0;
            if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = acc1;
            if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = acc2;
            if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = acc3;
        } else {
            __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
            out[row] = f32_to_bf16(acc0);
            if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = f32_to_bf16(acc1);
            if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = f32_to_bf16(acc2);
            if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = f32_to_bf16(acc3);
        }
    }
}

template <bool OUT_F32>
__global__ void __launch_bounds__(256) k_bf16_gemv_scalar(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    const uint32_t m       = blockIdx.y;
    if (row >= N || m >= M) return;

    const __nv_bfloat16* w_row = W + (uint64_t)row * K;
    const __nv_bfloat16* x_row = X + (uint64_t)m * K;
    float acc = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(w_row[k]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(Y)[(uint64_t)m * N + row] = acc;
        } else {
            reinterpret_cast<__nv_bfloat16*>(Y)[(uint64_t)m * N + row] = f32_to_bf16(acc);
        }
    }
}

/* ============================================================================
 * 5b. Coalesced SM121 ModelOpt NVFP4 GEMV / Small-M Matmul (M = 1..4)
 *     8 warps per CTA (256 threads) = 8 output rows per CTA.
 *     Each lane streams 16B (32 FP4 weights = 2 block-16s) + 2B (2 E4M3 scales)
 *     per step with L1::no_allocate + L2::evict_first; X stays hot in L1.
 * ============================================================================ */

template <int M_VAL, bool OUT_F32>
__global__ void __launch_bounds__(256) k_nvfp4_gemv_vec32(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    void* __restrict__ Y,
    uint32_t N, uint32_t K)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    if (row >= N) return;

    const uint32_t  n_blk32 = K >> 5; /* 1 uint4 packed = 32 FP4 weights = 2 block-16s */
    const uint32_t  vdim    = K >> 3; /* 1 uint4 BF16   = 8 activations */
    const uint64_t  l2_pol  = l2_evict_first_policy();
    const uint4*    w_row   = reinterpret_cast<const uint4*>(W_packed) + (uint64_t)row * n_blk32;
    const uint16_t* s_row   = reinterpret_cast<const uint16_t*>(W_scale) + (uint64_t)row * n_blk32;
    const uint4*    x_base  = reinterpret_cast<const uint4*>(X);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
        const uint4  w4    = glimmer_ld_weight_u4(w_row + blk, l2_pol);
        const float2 sc    = fp8x2_to_f32x2(s_row[blk]);
        const uint32_t x0  = blk << 2;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(w4.x, x_base, (uint64_t)vdim, x0 + 0u, d0, d1, d2, d3);
        glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(w4.y, x_base, (uint64_t)vdim, x0 + 1u, d0, d1, d2, d3);
        acc0 = fmaf(d0, sc.x, acc0);
        if constexpr (M_VAL >= 2) acc1 = fmaf(d1, sc.x, acc1);
        if constexpr (M_VAL >= 3) acc2 = fmaf(d2, sc.x, acc2);
        if constexpr (M_VAL >= 4) acc3 = fmaf(d3, sc.x, acc3);

        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
        glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(w4.z, x_base, (uint64_t)vdim, x0 + 2u, d0, d1, d2, d3);
        glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(w4.w, x_base, (uint64_t)vdim, x0 + 3u, d0, d1, d2, d3);
        acc0 = fmaf(d0, sc.y, acc0);
        if constexpr (M_VAL >= 2) acc1 = fmaf(d1, sc.y, acc1);
        if constexpr (M_VAL >= 3) acc2 = fmaf(d2, sc.y, acc2);
        if constexpr (M_VAL >= 4) acc3 = fmaf(d3, sc.y, acc3);
    }

    const float s2 = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
    acc0 = warp_sum(acc0) * s2;
    if constexpr (M_VAL >= 2) acc1 = warp_sum(acc1) * s2;
    if constexpr (M_VAL >= 3) acc2 = warp_sum(acc2) * s2;
    if constexpr (M_VAL >= 4) acc3 = warp_sum(acc3) * s2;

    if (lane == 0u) {
        if constexpr (OUT_F32) {
            float* out = reinterpret_cast<float*>(Y);
            out[row] = acc0;
            if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = acc1;
            if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = acc2;
            if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = acc3;
        } else {
            __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
            out[row] = f32_to_bf16(acc0);
            if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = f32_to_bf16(acc1);
            if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = f32_to_bf16(acc2);
            if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = f32_to_bf16(acc3);
        }
    }
}

template <bool OUT_F32>
__global__ void __launch_bounds__(256) k_nvfp4_gemv_blk16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    void* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    const uint32_t m       = blockIdx.y;
    if (row >= N || m >= M) return;

    const uint32_t n_blk16 = K >> 4;
    const uint8_t* w_row   = W_packed + (uint64_t)row * (K >> 1);
    const uint8_t* s_row   = W_scale  + (uint64_t)row * n_blk16;
    const __nv_bfloat16* x_row = X + (uint64_t)m * K;

    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blk16; b += 32u) {
        const float sc = e4m3_to_f32(s_row[b]);
        const uint8_t* wb = w_row + (uint64_t)b * 8u;
        const __nv_bfloat16* xb = x_row + (uint64_t)b * 16u;
        float blk_dot = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float2 w2 = fp4x2_to_f32x2(wb[j]);
            blk_dot = fmaf(w2.x, bf16_to_f32(xb[j * 2u + 0u]), blk_dot);
            blk_dot = fmaf(w2.y, bf16_to_f32(xb[j * 2u + 1u]), blk_dot);
        }
        acc = fmaf(blk_dot, sc, acc);
    }

    const float s2 = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
    acc = warp_sum(acc) * s2;
    if (lane == 0u) {
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(Y)[(uint64_t)m * N + row] = acc;
        } else {
            reinterpret_cast<__nv_bfloat16*>(Y)[(uint64_t)m * N + row] = f32_to_bf16(acc);
        }
    }
}

/* ============================================================================
 * 5c. Streaming SM121 ModelOpt NVFP4 -> BF16 Tile Dequantization (M > 4 Prefill)
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_dequant_nvfp4_to_bf16_vec16(
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;

    const uint32_t n_blk16 = K >> 4;
    const float    s2      = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
    const uint64_t l2_pol  = l2_evict_first_policy();
    const uint8_t* qrow    = W_packed + (uint64_t)row * (K >> 1);
    const uint8_t* srow    = W_scale  + (uint64_t)row * n_blk16;
    uint4*         drow_v  = reinterpret_cast<uint4*>(dst + (uint64_t)row * K);

    for (uint32_t b = threadIdx.x; b < n_blk16; b += blockDim.x) {
        const uint2 q  = glimmer_ld_weight_u2(qrow + (uint64_t)b * 8u, l2_pol);
        const float sc = e4m3_to_f32(srow[b]) * s2;
        uint32_t w0, w1, w2, w3;

        e2m1x8_to_bf16x2x4_sm121(q.x, w0, w1, w2, w3);
        drow_v[(uint64_t)b * 2u + 0u] = glimmer_pack_bf16x8(
            make_float4(bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
                        bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc),
            make_float4(bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
                        bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));

        e2m1x8_to_bf16x2x4_sm121(q.y, w0, w1, w2, w3);
        drow_v[(uint64_t)b * 2u + 1u] = glimmer_pack_bf16x8(
            make_float4(bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
                        bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc),
            make_float4(bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
                        bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));
    }
}

__global__ void __launch_bounds__(kCoreBlock) k_dequant_nvfp4_to_bf16_scalar(
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;

    const uint32_t half_k  = K >> 1;
    const uint32_t n_blk16 = K >> 4;
    const float    s2      = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
    const uint8_t* qrow    = W_packed + (uint64_t)row * half_k;
    const uint8_t* srow    = W_scale  + (uint64_t)row * n_blk16;
    __nv_bfloat16* drow    = dst      + (uint64_t)row * K;

    for (uint32_t i = threadIdx.x; i < half_k; i += blockDim.x) {
        const float  sc = e4m3_to_f32(srow[i >> 3]) * s2;
        const float2 p  = fp4x2_to_f32x2(qrow[i]);
        drow[i * 2u + 0u] = f32_to_bf16(p.x * sc);
        drow[i * 2u + 1u] = f32_to_bf16(p.y * sc);
    }
}

/* ============================================================================
 * 6. Post-LM-Head Output Multiplier + Final Logit Softcapping
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_logit_scale_softcap_vec4(
    float* __restrict__ logits,
    uint32_t B, uint32_t V,
    float mult, float softcap, float inv_softcap)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t v4  = V >> 2;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= v4) return;

    float4* row = reinterpret_cast<float4*>(logits + (uint64_t)b * V);
    float4 v = row[idx];
    v.x *= mult; v.y *= mult; v.z *= mult; v.w *= mult;
    if (softcap > 0.0f) {
        v.x = softcap * glimmer_tanh_f32(v.x * inv_softcap);
        v.y = softcap * glimmer_tanh_f32(v.y * inv_softcap);
        v.z = softcap * glimmer_tanh_f32(v.z * inv_softcap);
        v.w = softcap * glimmer_tanh_f32(v.w * inv_softcap);
    }
    row[idx] = v;
}

__global__ void __launch_bounds__(kCoreBlock) k_logit_scale_softcap_scalar(
    float* __restrict__ logits,
    uint32_t B, uint32_t V,
    float mult, float softcap, float inv_softcap)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V) return;

    const uint64_t off = (uint64_t)b * V + i;
    float v = logits[off] * mult;
    if (softcap > 0.0f) {
        v = softcap * glimmer_tanh_f32(v * inv_softcap);
    }
    logits[off] = v;
}

/* ============================================================================
 * 7. Exact Batched Sampler (Greedy + Temp / Top-K / Top-P / Min-P / Presence)
 * ============================================================================ */

static constexpr uint32_t kSamplerThreads = 256u;

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float sortable_u32_to_f32(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return __uint_as_float(u);
}

/* Philox-4x32-10 PRNG returning uniform float in (0, 1]. */
__device__ __forceinline__ float philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint32_t k0 = (uint32_t)(seed & 0xffffffffull);
    uint32_t k1 = (uint32_t)(seed >> 32);
    uint32_t c0 = (uint32_t)(counter & 0xffffffffull);
    uint32_t c1 = (uint32_t)(counter >> 32);
    uint32_t c2 = salt;
    uint32_t c3 = 0x9E3779B9u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        const uint32_t hi0 = (uint32_t)(p0 >> 32);
        const uint32_t lo0 = (uint32_t)(p0 & 0xffffffffull);
        const uint32_t hi1 = (uint32_t)(p1 >> 32);
        const uint32_t lo1 = (uint32_t)(p1 & 0xffffffffull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return ((float)(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float read_adj_logit(
    const float* __restrict__ row,
    const uint32_t* __restrict__ seen_mask,
    bool use_presence,
    float presence_penalty,
    uint32_t i)
{
    float lv = row[i];
    if (use_presence && ((seen_mask[i >> 5] >> (i & 31u)) & 1u)) {
        lv -= presence_penalty;
    }
    return lv;
}

struct SamplerSmem {
    float    val[8];
    int32_t  idx[8];
    uint32_t prefix;
    uint32_t rem_k;
    uint32_t strict_above;
    uint32_t bin_cnt;
    float    target_mass;
    union {
        uint32_t hist_u32[2048];
        float    hist_f32[2048];
    } u;
};

__global__ void __launch_bounds__(kSamplerThreads) k_sample_tokens(
    const float* __restrict__ logits_fp32,
    uint32_t B, uint32_t V,
    const GlimmerSamplingParams* __restrict__ d_params,
    int32_t* __restrict__ d_out_tokens,
    uint32_t* __restrict__ d_seen_masks,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t mask_words)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    const float* row = logits_fp32 + (uint64_t)b * V;
    const GlimmerSamplingParams sp = d_params ? d_params[b] : GlimmerSamplingParams{};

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

    const bool use_presence = (slot_mask != nullptr) && (sp.presence_penalty != 0.0f);
    __shared__ SamplerSmem smem;

    /* Pass 1: find exact max_logit & lowest-index argmax */
    float   local_max = -FLT_MAX;
    int32_t local_arg = 0;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
        if (lv > local_max || (lv == local_max && (int32_t)i < local_arg)) {
            local_max = lv;
            local_arg = (int32_t)i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, local_max, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, local_arg, off);
        if (ov > local_max || (ov == local_max && oi < local_arg)) {
            local_max = ov;
            local_arg = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        smem.val[threadIdx.x >> 5] = local_max;
        smem.idx[threadIdx.x >> 5] = local_arg;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float   mv = smem.val[0];
        int32_t mi = smem.idx[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (smem.val[w] > mv || (smem.val[w] == mv && smem.idx[w] < mi)) {
                mv = smem.val[w];
                mi = smem.idx[w];
            }
        }
        smem.val[0] = mv;
        smem.idx[0] = mi;
    }
    __syncthreads();

    const float   max_logit  = smem.val[0];
    const int32_t argmax_idx = smem.idx[0];
    int32_t chosen = argmax_idx;

    if (sp.temperature > 0.0f && sp.top_k != 1u) {
        const float inv_t    = fast_rcp_f32(sp.temperature);
        const bool  use_minp = (sp.min_p > 0.0f && sp.min_p < 1.0f);
        const float thr_minp = use_minp ? (max_logit + sp.temperature * __logf(sp.min_p)) : -FLT_MAX;
        const bool  use_topk = (sp.top_k > 1u && sp.top_k < V);
        const bool  use_topp = (sp.top_p > 0.0f && sp.top_p < 1.0f);

        float   thr_k       = -FLT_MAX;
        int32_t tie_max_idx = (int32_t)V;
        float   thr_p       = -FLT_MAX;

        /* Top-K 3-pass 11+11+10-bit SMEM radix select */
        if (use_topk) {
            if (threadIdx.x == 0u) {
                smem.prefix       = 0u;
                smem.rem_k        = sp.top_k;
                smem.strict_above = 0u;
                smem.bin_cnt      = 0u;
            }
            __syncthreads();

            for (int p = 0; p < 3; ++p) {
                const uint32_t nb   = (p < 2) ? 2048u : 1024u;
                const uint32_t sh   = (p == 0) ? 21u : ((p == 1) ? 10u : 0u);
                const uint32_t pm   = (p == 0) ? 0u : ((p == 1) ? 0xFFE00000u : 0xFFFFFC00u);
                const uint32_t bmsk = nb - 1u;
                const uint32_t pref = smem.prefix;
                for (uint32_t h = threadIdx.x; h < nb; h += blockDim.x) {
                    smem.u.hist_u32[h] = 0u;
                }
                __syncthreads();

                for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                    const float    lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
                    const uint32_t ku = f32_to_sortable_u32(lv);
                    if ((ku & pm) == pref) {
                        atomicAdd(&smem.u.hist_u32[(ku >> sh) & bmsk], 1u);
                    }
                }
                __syncthreads();

                if (threadIdx.x == 0u) {
                    uint32_t acc = 0u;
                    const uint32_t rk = smem.rem_k;
                    uint32_t chosen_bin = 0u;
                    uint32_t chosen_cnt = 0u;
                    for (int h = (int)nb - 1; h >= 0; --h) {
                        const uint32_t c = smem.u.hist_u32[h];
                        if (acc + c >= rk) {
                            chosen_bin = (uint32_t)h;
                            chosen_cnt = c;
                            break;
                        }
                        acc += c;
                    }
                    smem.strict_above += acc;
                    smem.rem_k        -= acc;
                    smem.prefix       |= (chosen_bin << sh);
                    smem.bin_cnt       = chosen_cnt;
                }
                __syncthreads();
            }

            thr_k = sortable_u32_to_f32(smem.prefix);
            const uint32_t cnt_strict = smem.strict_above;
            const uint32_t cnt_ge     = cnt_strict + smem.bin_cnt;

            if (cnt_ge > sp.top_k && V <= (2048u * 2048u)) {
                const uint32_t need = sp.top_k - cnt_strict;
                if (threadIdx.x == 0u) {
                    smem.prefix = 0u;
                    smem.rem_k  = need;
                }
                __syncthreads();
                for (int ip = 0; ip < 2; ++ip) {
                    const uint32_t sh   = (ip == 0) ? 11u : 0u;
                    const uint32_t pm   = (ip == 0) ? 0u : 0xFFFFF800u;
                    const uint32_t pref = smem.prefix;
                    for (uint32_t h = threadIdx.x; h < 2048u; h += blockDim.x) {
                        smem.u.hist_u32[h] = 0u;
                    }
                    __syncthreads();
                    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                        const float lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
                        if (lv == thr_k && (i & pm) == pref) {
                            atomicAdd(&smem.u.hist_u32[(i >> sh) & 0x7FFu], 1u);
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u) {
                        uint32_t acc = 0u;
                        const uint32_t rk = smem.rem_k;
                        uint32_t chosen_bin = 2047u;
                        for (uint32_t h = 0u; h < 2048u; ++h) {
                            const uint32_t c = smem.u.hist_u32[h];
                            if (acc + c >= rk) {
                                chosen_bin = h;
                                break;
                            }
                            acc += c;
                        }
                        smem.rem_k  -= acc;
                        smem.prefix |= (chosen_bin << sh);
                    }
                    __syncthreads();
                }
                tie_max_idx = (int32_t)(smem.prefix + 1u);
            }
        }

        auto passes_base = [&](uint32_t i, float lv) -> bool {
            if (lv < thr_minp) return false;
            if (use_topk) {
                if (lv < thr_k) return false;
                if (lv == thr_k && (int32_t)i >= tie_max_idx) return false;
            }
            return true;
        };

        /* Top-P 3-pass 11+11+10-bit SMEM radix mass select */
        if (use_topp) {
            if (threadIdx.x == 0u) {
                smem.prefix      = 0u;
                smem.target_mass = 0.0f;
            }
            __syncthreads();

            for (int p = 0; p < 3; ++p) {
                const uint32_t nb   = (p < 2) ? 2048u : 1024u;
                const uint32_t sh   = (p == 0) ? 21u : ((p == 1) ? 10u : 0u);
                const uint32_t pm   = (p == 0) ? 0u : ((p == 1) ? 0xFFE00000u : 0xFFFFFC00u);
                const uint32_t bmsk = nb - 1u;
                const uint32_t pref = smem.prefix;
                for (uint32_t h = threadIdx.x; h < nb; h += blockDim.x) {
                    smem.u.hist_f32[h] = 0.0f;
                }
                __syncthreads();

                for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                    const float lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
                    if (!passes_base(i, lv)) continue;
                    const uint32_t ku = f32_to_sortable_u32(lv);
                    if ((ku & pm) == pref) {
                        const float w = __expf((lv - max_logit) * inv_t);
                        atomicAdd(&smem.u.hist_f32[(ku >> sh) & bmsk], w);
                    }
                }
                __syncthreads();

                if (threadIdx.x == 0u) {
                    if (p == 0) {
                        float Z = 0.0f;
                        for (uint32_t h = 0u; h < nb; ++h) Z += smem.u.hist_f32[h];
                        smem.target_mass = sp.top_p * Z;
                    }
                    const float rem = smem.target_mass;
                    float acc = 0.0f;
                    int chosen_bin = -1;
                    int last_nz    = -1;
                    for (int h = (int)nb - 1; h >= 0; --h) {
                        const float m = smem.u.hist_f32[h];
                        if (m > 0.0f) last_nz = h;
                        if (acc + m >= rem && m > 0.0f) {
                            chosen_bin = h;
                            break;
                        }
                        acc += m;
                    }
                    if (chosen_bin < 0) {
                        chosen_bin = (last_nz >= 0) ? last_nz : 0;
                    }
                    smem.target_mass = fmaxf(rem - acc, 0.0f);
                    smem.prefix     |= ((uint32_t)chosen_bin << sh);
                }
                __syncthreads();
            }
            thr_p = fminf(sortable_u32_to_f32(smem.prefix), max_logit);
            __syncthreads();
        }

        /* Gumbel-max over surviving tokens */
        float   g_best = -FLT_MAX;
        int32_t g_idx  = argmax_idx;
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            const float lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
            if (!passes_base(i, lv)) continue;
            if (use_topp && lv < thr_p) continue;
            const float u = fmaxf(philox_u01(sp.seed, sp.counter, i + b * 2654435761u), 1.0e-7f);
            const float g = (lv - max_logit) * inv_t - __logf(-__logf(u));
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
            smem.val[threadIdx.x >> 5] = g_best;
            smem.idx[threadIdx.x >> 5] = g_idx;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float   mv = smem.val[0];
            int32_t mi = smem.idx[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (smem.val[w] > mv) { mv = smem.val[w]; mi = smem.idx[w]; }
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

/* ============================================================================
 * 8. Exact Teacher-Forced Target Logprob Kernel
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_compute_target_logprobs(
    const float* __restrict__ logits_fp32,
    const int32_t* __restrict__ d_targets,
    float* __restrict__ d_out_logprobs,
    uint32_t B, uint32_t V)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const int32_t tgt = d_targets[b];
    if (tgt < 0 || (uint32_t)tgt >= V) {
        if (threadIdx.x == 0u) d_out_logprobs[b] = 0.0f;
        return;
    }

    const float* row = logits_fp32 + (uint64_t)b * V;
    __shared__ float s_red[8];

    float lmax = -FLT_MAX;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > lmax) lmax = v;
    }
    lmax = warp_max(lmax);
    if ((threadIdx.x & 31u) == 0u) s_red[threadIdx.x >> 5] = lmax;
    __syncthreads();
    float max_v = s_red[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) max_v = fmaxf(max_v, s_red[w]);
    __syncthreads();

    float sum_e = 0.0f;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        sum_e += __expf(row[i] - max_v);
    }
    const float tot_e = block_sum(sum_e, s_red);

    if (threadIdx.x == 0u) {
        const float lse = max_v + __logf(fmaxf(tot_e, 1.0e-38f));
        d_out_logprobs[b] = row[(uint32_t)tgt] - lse;
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_embed_normed(
    const __nv_bfloat16* embed_table,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps,
    cudaStream_t stream)
{
    if (T == 0u || H == 0u) return;
    k_embed_normed<<<T, kCoreBlock, 0, stream>>>(embed_table, token_ids, out, T, H, V, eps);
}

void launch_embed_normed_nvfp4(
    const uint8_t* embed_w,
    const uint8_t* embed_s,
    float scale2,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps,
    cudaStream_t stream)
{
    if (T == 0u || H == 0u) return;
    k_embed_normed_nvfp4<<<T, kCoreBlock, 0, stream>>>(
        embed_w, embed_s, scale2, token_ids, out, T, H, V, eps);
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    uint32_t T, uint32_t D,
    float eps,
    bool centered_weight,
    cudaStream_t stream)
{
    if (T == 0u || D == 0u) return;
    if (centered_weight) {
        k_rmsnorm_bf16<true><<<T, kCoreBlock, 0, stream>>>(x, w, out, T, D, eps);
    } else {
        k_rmsnorm_bf16<false><<<T, kCoreBlock, 0, stream>>>(x, w, out, T, D, eps);
    }
}

void launch_centered_rmsnorm_residual_add_bf16(
    __nv_bfloat16* residual,
    const __nv_bfloat16* sub,
    const __nv_bfloat16* w,
    uint32_t T, uint32_t D,
    float eps,
    cudaStream_t stream)
{
    if (T == 0u || D == 0u) return;
    k_centered_rmsnorm_residual_add_bf16<<<T, kCoreBlock, 0, stream>>>(residual, sub, w, T, D, eps);
}

void launch_swiglu_split_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* act,
    uint32_t T, uint32_t I,
    cudaStream_t stream)
{
    if (T == 0u || I == 0u) return;
    const bool vec_ok = ((I & 7u) == 0u) &&
                        ((((uintptr_t)gate_up | (uintptr_t)act) & 15u) == 0u);
    if (vec_ok) {
        const uint32_t vdim = I >> 3;
        const dim3 grid((vdim + kCoreBlock - 1u) / kCoreBlock, T);
        k_swiglu_split_bf16_vec8<<<grid, kCoreBlock, 0, stream>>>(gate_up, act, T, I);
    } else {
        const dim3 grid((I + kCoreBlock - 1u) / kCoreBlock, T);
        k_swiglu_split_bf16_scalar<<<grid, kCoreBlock, 0, stream>>>(gate_up, act, T, I);
    }
}

void launch_bf16_gemv_bf16(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const uint32_t gx = (N + 7u) / 8u;
    const bool vec_ok = ((K & 7u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (vec_ok && M == 1u) {
        k_bf16_gemv_vec8<1, false><<<gx, 256u, 0, stream>>>(X, W, Y, N, K);
    } else if (vec_ok && M == 2u) {
        k_bf16_gemv_vec8<2, false><<<gx, 256u, 0, stream>>>(X, W, Y, N, K);
    } else if (vec_ok && M == 3u) {
        k_bf16_gemv_vec8<3, false><<<gx, 256u, 0, stream>>>(X, W, Y, N, K);
    } else if (vec_ok && M == 4u) {
        k_bf16_gemv_vec8<4, false><<<gx, 256u, 0, stream>>>(X, W, Y, N, K);
    } else {
        k_bf16_gemv_scalar<false><<<dim3(gx, M), 256u, 0, stream>>>(X, W, Y, M, N, K);
    }
}

void launch_bf16_gemv_f32(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const uint32_t gx = (N + 7u) / 8u;
    const bool vec_ok = ((K & 7u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (vec_ok && M == 1u) {
        k_bf16_gemv_vec8<1, true><<<gx, 256u, 0, stream>>>(X, W, Y, N, K);
    } else if (vec_ok && M == 2u) {
        k_bf16_gemv_vec8<2, true><<<gx, 256u, 0, stream>>>(X, W, Y, N, K);
    } else if (vec_ok && M == 3u) {
        k_bf16_gemv_vec8<3, true><<<gx, 256u, 0, stream>>>(X, W, Y, N, K);
    } else if (vec_ok && M == 4u) {
        k_bf16_gemv_vec8<4, true><<<gx, 256u, 0, stream>>>(X, W, Y, N, K);
    } else {
        k_bf16_gemv_scalar<true><<<dim3(gx, M), 256u, 0, stream>>>(X, W, Y, M, N, K);
    }
}

void launch_nvfp4_gemv_bf16(
    const __nv_bfloat16* X,
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    __nv_bfloat16* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const uint32_t gx = (N + 7u) / 8u;
    const bool vec_ok = ((K & 31u) == 0u) &&
                        ((((uintptr_t)X | (uintptr_t)W_packed) & 15u) == 0u) &&
                        (((uintptr_t)W_scale & 1u) == 0u);
    if (vec_ok && M == 1u) {
        k_nvfp4_gemv_vec32<1, false><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec_ok && M == 2u) {
        k_nvfp4_gemv_vec32<2, false><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec_ok && M == 3u) {
        k_nvfp4_gemv_vec32<3, false><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec_ok && M == 4u) {
        k_nvfp4_gemv_vec32<4, false><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else {
        k_nvfp4_gemv_blk16<false><<<dim3(gx, M), 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, M, N, K);
    }
}

void launch_nvfp4_gemv_f32(
    const __nv_bfloat16* X,
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    float* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const uint32_t gx = (N + 7u) / 8u;
    const bool vec_ok = ((K & 31u) == 0u) &&
                        ((((uintptr_t)X | (uintptr_t)W_packed) & 15u) == 0u) &&
                        (((uintptr_t)W_scale & 1u) == 0u);
    if (vec_ok && M == 1u) {
        k_nvfp4_gemv_vec32<1, true><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec_ok && M == 2u) {
        k_nvfp4_gemv_vec32<2, true><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec_ok && M == 3u) {
        k_nvfp4_gemv_vec32<3, true><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec_ok && M == 4u) {
        k_nvfp4_gemv_vec32<4, true><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else {
        k_nvfp4_gemv_blk16<true><<<dim3(gx, M), 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, M, N, K);
    }
}

void launch_dequant_nvfp4_to_bf16(
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    __nv_bfloat16* dst,
    uint32_t N, uint32_t K,
    cudaStream_t stream)
{
    if (N == 0u || K == 0u) return;
    const bool vec_ok = ((K & 15u) == 0u) &&
                        (((uintptr_t)W_packed & 7u) == 0u) &&
                        (((uintptr_t)dst & 15u) == 0u);
    if (vec_ok) {
        k_dequant_nvfp4_to_bf16_vec16<<<N, kCoreBlock, 0, stream>>>(
            W_packed, W_scale, scale2, row_scale2, dst, N, K);
    } else {
        k_dequant_nvfp4_to_bf16_scalar<<<N, kCoreBlock, 0, stream>>>(
            W_packed, W_scale, scale2, row_scale2, dst, N, K);
    }
}

void launch_logit_scale_softcap(
    float* logits_fp32,
    uint32_t B, uint32_t V,
    float output_multiplier,
    float softcap,
    cudaStream_t stream)
{
    if (B == 0u || V == 0u) return;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool vec_ok = ((V & 3u) == 0u) && (((uintptr_t)logits_fp32 & 15u) == 0u);
    if (vec_ok) {
        const uint32_t v4 = V >> 2;
        const dim3 grid((v4 + kCoreBlock - 1u) / kCoreBlock, B);
        k_logit_scale_softcap_vec4<<<grid, kCoreBlock, 0, stream>>>(
            logits_fp32, B, V, output_multiplier, softcap, inv_softcap);
    } else {
        const dim3 grid((V + kCoreBlock - 1u) / kCoreBlock, B);
        k_logit_scale_softcap_scalar<<<grid, kCoreBlock, 0, stream>>>(
            logits_fp32, B, V, output_multiplier, softcap, inv_softcap);
    }
}

void launch_sample_tokens(
    const float* logits_fp32,
    uint32_t B, uint32_t V,
    const GlimmerSamplingParams* d_params,
    int32_t* d_out_tokens,
    uint32_t* d_seen_masks,
    const uint32_t* d_slot_ids,
    uint32_t mask_words,
    cudaStream_t stream)
{
    if (B == 0u || V == 0u) return;
    k_sample_tokens<<<B, kSamplerThreads, 0, stream>>>(
        logits_fp32, B, V, d_params, d_out_tokens, d_seen_masks, d_slot_ids, mask_words);
}

void launch_compute_target_logprobs(
    const float* logits_fp32,
    const int32_t* d_targets,
    float* d_out_logprobs,
    uint32_t B, uint32_t V,
    cudaStream_t stream)
{
    if (B == 0u || V == 0u) return;
    k_compute_target_logprobs<<<B, kCoreBlock, 0, stream>>>(logits_fp32, d_targets, d_out_logprobs, B, V);
}

} /* namespace glimmer */
} /* namespace sparkles */
