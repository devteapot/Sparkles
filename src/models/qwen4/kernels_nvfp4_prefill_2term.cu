/*
 * Qwen4-35B-A3B SM121 Native 2-Term Residual NVFP4 Prefill Kernels & Launchers.
 *
 * Instantiates `sparkles::sm121::nvfp4_prefill` (OMMA.SF.16864 Early-TMA dense GEMM
 * + PDL-chained grouped MoE prefill) for Qwen4's native `Q4GB10 H2` weight layout
 * (`WeightScaleLayout::Swizzled128x4`, `MoeGateUpLayout::Split`, `SwiGluActivation`),
 * plus zero-bounce fused FP16 / GDN-out-norm-gate 2-term quantizers and BF16 MoE HC reducer.
 */

#include "kernels_nvfp4_prefill_2term.h"
#include "core/sm121_nvfp4_prefill.cuh"

#include <mutex>

namespace qwen4 {

namespace nv4 = sparkles::sm121::nvfp4_prefill;
using namespace sparkles::sm121;

/* Host-side registry mapping internal d_acc_f32 scratch pointers (when skip_bf16_cast=true)
 * to their exact (M, band_H) band-major layout so stripped HC reducers (part_t0, st_T) index
 * [num_bands, M, band_H] with zero caller ABI changes in qwen4_engine.cu. */
struct AccF32LayoutEntry {
    const void* ptr    = nullptr;
    uint32_t    M      = 0u;
    uint32_t    band_H = 0u;
};

static std::mutex        g_acc_f32_layout_mu;
static AccF32LayoutEntry g_acc_f32_layouts[16];
static uint32_t          g_acc_f32_layout_next = 0u;

static inline void register_acc_f32_layout(const void* ptr, uint32_t M, uint32_t band_H) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lk(g_acc_f32_layout_mu);
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (g_acc_f32_layouts[i].ptr == ptr) {
            g_acc_f32_layouts[i].M      = M;
            g_acc_f32_layouts[i].band_H = band_H;
            return;
        }
    }
    g_acc_f32_layouts[g_acc_f32_layout_next] = {ptr, M, band_H};
    g_acc_f32_layout_next = (g_acc_f32_layout_next + 1u) & 15u;
}

static inline void lookup_acc_f32_layout(const void* ptr, uint32_t fallback_M,
                                         uint32_t& out_M, uint32_t& out_band_H)
{
    if (ptr) {
        std::lock_guard<std::mutex> lk(g_acc_f32_layout_mu);
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (g_acc_f32_layouts[i].ptr == ptr) {
                out_M      = g_acc_f32_layouts[i].M;
                out_band_H = g_acc_f32_layouts[i].band_H;
                return;
            }
        }
    }
    out_M      = fallback_M;
    out_band_H = 0u;
}

/* ============================================================================
 * 1. Device Helpers & Fused Quantizers (FP16 / GDN Out-Norm+Gate -> 2-Term NVFP4)
 * ============================================================================ */

static __device__ __forceinline__ uint16_t f32x4_to_e2m1x4(
    float v0, float v1, float v2, float v3)
{
    uint16_t out;
    asm("{\n\t"
        ".reg .b8 b0, b1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "mov.b16 %0, {b0, b1};\n\t"
        "}"
        : "=h"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return out;
}

#if !SPARKLES_HAS_L2_CACHE_HINT
static __device__ __forceinline__ void st_cs_u4_local(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#endif

static __device__ __forceinline__ void st_cs_f4_local(void* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

static __device__ __forceinline__ float moe_hc_fast_sigmoid_tanh(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
    return fmaf(0.5f, t, 0.5f);
}

static __device__ __forceinline__ uint64_t moe_hc_l2_evict_last_policy() {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

static __device__ __forceinline__ void moe_hc_st_evict_first_256b_u8(void* ptr, uint64_t pol, uint4 lo, uint4 hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w), "l"(pol) : "memory");
#else
    (void)pol;
    st_cs_u4_local(ptr, lo);
    st_cs_u4_local(reinterpret_cast<uint4*>(ptr) + 1, hi);
#endif
}

static __device__ __forceinline__ void moe_hc_st_evict_last_u4(void* ptr, uint64_t pol, uint4 v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

static __device__ __forceinline__ uint4 moe_hc_pack_bf16x8(float4 a, float4 b) {
    const __nv_bfloat162_raw a0 = __float22bfloat162_rn(make_float2(a.x, a.y));
    const __nv_bfloat162_raw a1 = __float22bfloat162_rn(make_float2(a.z, a.w));
    const __nv_bfloat162_raw b0 = __float22bfloat162_rn(make_float2(b.x, b.y));
    const __nv_bfloat162_raw b1 = __float22bfloat162_rn(make_float2(b.z, b.w));
    return make_uint4(static_cast<uint32_t>(a0.x) | (static_cast<uint32_t>(a0.y) << 16),
                      static_cast<uint32_t>(a1.x) | (static_cast<uint32_t>(a1.y) << 16),
                      static_cast<uint32_t>(b0.x) | (static_cast<uint32_t>(b0.y) << 16),
                      static_cast<uint32_t>(b1.x) | (static_cast<uint32_t>(b1.y) << 16));
}

/* Single-pass FP16 [M, K] -> 2-term residual NVFP4 (zero FP16->BF16 DRAM bounce for qsa.o_proj). */
template <uint32_t NT>
static __global__ void __launch_bounds__(NT) k_quant_f16_to_nvfp4_2term(
    const __half* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint8_t* __restrict__ X_q_lo,
    uint4* __restrict__ X_sf_2t_T,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    const __half* x_row = X + static_cast<size_t>(tok) * K;
    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
        float bmax_hi = 0.0f;
        float2 f0 = make_float2(0.0f, 0.0f), f1 = f0, f2 = f0, f3 = f0;
        float2 f4 = f0, f5 = f0, f6 = f0, f7 = f0;
        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            if (a32) {
                ld_evict_first_256b_u8(src, ef_pol, u0, u1);
            } else {
                u0 = ld_evict_first_u4(src, ef_pol);
                u1 = ld_evict_first_u4(src + 1, ef_pol);
            }
            f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
            f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
            f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
            f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
            f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
            f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
            f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
            f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
            bmax_hi = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                      fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
        }

        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        uint8_t sf_hi = 0u, sf_lo = 0u;
        if (active) {
            uint2 qh, ql;
            nv4::detail::quant_block16_2term_f32_regs(
                f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y,
                bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
            const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            *reinterpret_cast<uint2*>(X_q_lo + q_off) = ql;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
        const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
        const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
        const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
        if (active && (tid & 7u) == 0u) {
            const uint32_t k128 = tid >> 3;
            X_sf_2t_T[static_cast<size_t>(k128) * M + tok] = make_uint4(h03, h47, l03, l47);
        }
    } else {
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
            const uint4 u0 = src[0], u1 = src[1];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
            const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
            const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
            const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
            const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
            const float bm = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                      fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
            tmax = fmaxf(tmax, bm);
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u, sf_lo = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
                const uint4 u0 = src[0], u1 = src[1];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
                const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
                const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
                const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
                const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
                const float bmax_hi = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                          fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                    fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                          fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
                uint2 qh, ql;
                nv4::detail::quant_block16_2term_f32_regs(
                    f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                    f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y,
                    bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
                const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
                *reinterpret_cast<uint2*>(X_q_lo + q_off) = ql;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
            const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
            const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
            const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                X_sf_2t_T[static_cast<size_t>(k128) * M + tok] = make_uint4(h03, h47, l03, l47);
            }
        }
    }
}

/* Row-wise FP16 -> 1-term NVFP4 activation quantizer (QSA o_proj: d_attn_o [M, 4096] FP16). */
template <uint32_t NT>
static __global__ void __launch_bounds__(NT) k_quant_f16_to_nvfp4_1term(
    const __half* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K)
{
    static constexpr uint32_t NWARPS = NT >> 5;
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const __half*  x_row   = X + static_cast<size_t>(tok) * K;
    __shared__ float s_wmax[NWARPS];

    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        float2 f0{}, f1{}, f2{}, f3{}, f4{}, f5{}, f6{}, f7{};
        float bmax_hi = 0.0f;
        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            const uint4 u0 = src[0], u1 = src[1];
            f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
            f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
            f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
            f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
            f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
            f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
            f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
            f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
            bmax_hi = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                      fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
        }
        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        uint8_t sf_hi = 0u;
        if (active) {
            uint2 qh;
            nv4::detail::quant_block16_1term_f32_regs(
                f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y,
                bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
            const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        if (active && (tid & 7u) == 0u) {
            const uint32_t k128 = tid >> 3;
            X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = make_uint2(h03, h47);
        }
    } else {
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
            const uint4 u0 = src[0], u1 = src[1];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
            const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
            const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
            const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
            const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
            const float bm = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                      fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
            tmax = fmaxf(tmax, bm);
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
                const uint4 u0 = src[0], u1 = src[1];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
                const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
                const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
                const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
                const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
                const float bmax_hi = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                          fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                    fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                          fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
                uint2 qh;
                nv4::detail::quant_block16_1term_f32_regs(
                    f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                    f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y,
                    bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
                const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = make_uint2(h03, h47);
            }
        }
    }
}

/* Fused 1-pass GDN Out-RMSNorm + Z-Gate + 2-Term NVFP4 Quantizer (Hv=32, Dl=128 -> K=4096).
 * Each warp owns 4 heads (= 4 k128 slabs); each group of 4 lanes owns 1 block-16 (4 elems/lane).
 * Eliminates BF16 DRAM bounce & discards dead L2 lines of lin_o_strip and z_raw! */
template <bool Z_IS_BF16, bool O_IS_F16, bool IS_STRIP>
static __global__ void __launch_bounds__(256, 2) k_gdn_out_norm_gate_quant_nvfp4_2term(
    uint8_t* __restrict__ X_q_hi,
    uint8_t* __restrict__ X_q_lo,
    uint4* __restrict__ X_sf_2t_T,
    float* __restrict__ X_scale2,
    const void* __restrict__ lin_o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t dst_t0,
    uint32_t st_T,
    uint32_t M_total,
    float eps)
{
    const uint32_t lt = blockIdx.x;
    if (lt >= st_T) return;
    const uint32_t gt     = dst_t0 + lt;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const float    zxs    = (z_wscales && z_xscales) ? z_xscales[gt] : 1.0f;
    const float4   nw     = reinterpret_cast<const float4*>(norm_w)[lane];
    const uint64_t ef_pol = l2_evict_first_policy();

    float4 v[4];
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h      = warp * 4u + hi;
        const uint64_t off4_o = (static_cast<uint64_t>(IS_STRIP ? lt : gt) * 32u + h) * 32ull + lane;
        const uint64_t off4_z = (static_cast<uint64_t>(gt) * 32u + h) * 32ull + lane;
        float4 ov;
        if constexpr (O_IS_F16) {
            const uint2 ob = reinterpret_cast<const uint2*>(lin_o)[off4_o];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ob.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&ob.y));
            ov = make_float4(a.x, a.y, b.x, b.y);
        } else {
            ov = reinterpret_cast<const float4*>(lin_o)[off4_o];
        }
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ld_evict_first_u2(reinterpret_cast<const uint2*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            const uint4 zu = ld_evict_first_u4(reinterpret_cast<const uint4*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
        }
        if (z_wscales != nullptr) {
            const float4 ws = reinterpret_cast<const float4*>(z_wscales)[static_cast<uint64_t>(h) * 32ull + lane];
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        v[hi] = make_float4(
            ov.x * r * nw.x * fast_sigmoid_f32(zv.x),
            ov.y * r * nw.y * fast_sigmoid_f32(zv.y),
            ov.z * r * nw.z * fast_sigmoid_f32(zv.z),
            ov.w * r * nw.w * fast_sigmoid_f32(zv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }

    const float wmax = warp_max(mx);
    __shared__ float s_wmax[8];
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();

    if constexpr (O_IS_F16) {
        if (tid < 64u) {
            const uint64_t o_tok = static_cast<uint64_t>(IS_STRIP ? lt : gt);
            if ((reinterpret_cast<uintptr_t>(lin_o) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(lin_o) + o_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull);
            }
            if constexpr (Z_IS_BF16) {
                if ((reinterpret_cast<uintptr_t>(z_raw) & 127u) == 0u) {
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(z_raw) + static_cast<uint64_t>(gt) * 8192ull + static_cast<uint64_t>(tid) * 128ull);
                }
            }
        }
        if constexpr (!Z_IS_BF16) {
            if (tid < 128u && (reinterpret_cast<uintptr_t>(z_raw) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(z_raw) + static_cast<uint64_t>(gt) * 16384ull + static_cast<uint64_t>(tid) * 128ull);
            }
        }
    }

    float tok_amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

    const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
    if (tid == 0u) X_scale2[gt] = x_scale2;

    const size_t row_q_base = static_cast<size_t>(gt) * 2048u;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi; /* Exact k128 slab index (0..31)! */
        float bmax_hi = fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w)));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 1));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 2));

        uint8_t  sf_hi = 0u, sf_lo = 0u;
        uint16_t qh16  = 0u, ql16  = 0u;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        if (bmax_hi > 0.0f) {
            sf_hi = nv4::detail::f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
            if (sf_hi == 0u) sf_hi = 1u;
            const float eff_s = e4m3_to_f32(sf_hi) * x_scale2;
            const float inv_s = fast_rcp_f32(eff_s);
            qh16 = f32x4_to_e2m1x4(v[hi].x * inv_s, v[hi].y * inv_s, v[hi].z * inv_s, v[hi].w * inv_s);

            uint32_t d0, d1, d2, d3;
            e2m1x8_to_bf16x2x4_sm121(static_cast<uint32_t>(qh16), d0, d1, d2, d3);
            r0 = fmaf(-bf16x2_lo_f32(d0), eff_s, v[hi].x);
            r1 = fmaf(-bf16x2_hi_f32(d0), eff_s, v[hi].y);
            r2 = fmaf(-bf16x2_lo_f32(d1), eff_s, v[hi].z);
            r3 = fmaf(-bf16x2_hi_f32(d1), eff_s, v[hi].w);
        }
        float bmax_lo = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 1));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 2));
        if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
            sf_lo = nv4::detail::f32_to_ue4m3_fast(bmax_lo * inv_xs2_div6);
            if (sf_lo > 0u) {
                const float eff_sl = e4m3_to_f32(sf_lo) * x_scale2;
                const float inv_sl = fast_rcp_f32(eff_sl);
                ql16 = f32x4_to_e2m1x4(r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl);
            }
        }

        const uint32_t qh32 = static_cast<uint32_t>(qh16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qh16), 1) << 16);
        const uint32_t ql32 = static_cast<uint32_t>(ql16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(ql16), 1) << 16);
        if ((lane & 1u) == 0u) {
            const size_t q_off = row_q_base + static_cast<size_t>(h) * 64u + static_cast<size_t>(lane >> 1) * 4u;
            *reinterpret_cast<uint32_t*>(X_q_hi + q_off) = qh32;
            *reinterpret_cast<uint32_t*>(X_q_lo + q_off) = ql32;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u,  4) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,   8) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 16);
        const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
        const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u,  4) << 8);
        const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,   8) << 16);
        const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 16);
        if (lane == 0u) {
            X_sf_2t_T[static_cast<size_t>(h) * M_total + gt] = make_uint4(h03, h47, l03, l47);
        }
    }
}

/* ============================================================================
 * 2. Fused BF16 Routed-MoE Output + Shared Expert + HC Combine (+ Next Attn-HC)
 * ============================================================================ */

template <int SH_MODE, bool R_BF16, bool MOE_IS_F32 = false>
static __global__ void __launch_bounds__(512, 2) k_moe_bf16_reduce_hc_norm_quant_inject_prefill(
    void* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const void* __restrict__ moe_out,
    const void* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ next_gamma,
    const __nv_bfloat16* __restrict__ next_inj_w,
    uint32_t T,
    uint32_t Tp,
    float eps,
    const float* __restrict__ sh_w_scales,
    const float* __restrict__ sh_x_scales,
    uint32_t part_t0,
    uint32_t moe_M,
    uint32_t moe_band_H,
    bool moe_disc_l2)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* xfp8_4 = reinterpret_cast<uint32_t*>(x_fp8 + static_cast<uint64_t>(t) * 8192ull);

    if (t >= T) {
        for (uint32_t i = tid; i < 2048u; i += 512u) xfp8_4[i] = 0u;
        if (tid == 0u) x_scales[t] = 1.0f;
        return;
    }

    __shared__ float4 s_moe[4][129];
    __shared__ float  s_ss[4][4];
    __shared__ float  s_mx[16];
    __shared__ float  s_inj[4][16];

    const uint32_t s    = tid >> 7;
    const uint32_t ltid = tid & 127u;
    const uint32_t sw   = ltid >> 5;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t r_base = (static_cast<uint64_t>(t) * 4u + s) * 2048ull;
    const uint32_t col16  = ltid * 16u;

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = moe_hc_l2_evict_last_policy();

    /* Overlap 64 MiB R_bf16 256-bit load BEFORE __syncthreads() in parallel with moe_out + sh_out! */
    uint4 r_p0{}, r_p1{};
    if constexpr (R_BF16) {
        ld_evict_first_256b_u8(reinterpret_cast<const __nv_bfloat16*>(R) + r_base + col16, ef_pol, r_p0, r_p1);
    }

    const uint32_t band_f4_shift = (moe_band_H > 0u && ((moe_band_H & (moe_band_H - 1u)) == 0u))
                                       ? static_cast<uint32_t>(__ffs(static_cast<int>(moe_band_H >> 2)) - 1)
                                       : 0u;
    {
        float m0, m1, m2, m3;
        if constexpr (MOE_IS_F32) {
            const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
            uint64_t idx_f4 = m_tok * 512ull + tid;
            if (moe_band_H > 0u) {
                const uint32_t band_f4  = moe_band_H >> 2;
                const uint32_t band     = (band_f4_shift > 0u) ? (tid >> band_f4_shift) : (tid / band_f4);
                const uint32_t local_f4 = (band_f4_shift > 0u) ? (tid & (band_f4 - 1u)) : (tid - band * band_f4);
                idx_f4 = (static_cast<uint64_t>(band) * static_cast<uint64_t>(moe_M) + m_tok) *
                             static_cast<uint64_t>(band_f4) +
                         static_cast<uint64_t>(local_f4);
            }
            const uint4 mf = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_f4, ef_pol);
            m0 = __uint_as_float(mf.x);
            m1 = __uint_as_float(mf.y);
            m2 = __uint_as_float(mf.z);
            m3 = __uint_as_float(mf.w);
        } else {
            (void)moe_M;
            (void)moe_band_H;
            const uint2 mb = ld_evict_first_u2(
                reinterpret_cast<const uint2*>(moe_out) + static_cast<uint64_t>(part_t0 + t) * 512ull + tid, ef_pol);
            m0 = bf16x2_lo_f32(mb.x);
            m1 = bf16x2_hi_f32(mb.x);
            m2 = bf16x2_lo_f32(mb.y);
            m3 = bf16x2_hi_f32(mb.y);
        }

        const float sh_g = moe_hc_fast_sigmoid_tanh(sh_gate_logit[t]);
        if constexpr (SH_MODE == 0) {
            const uint4 u = ld_evict_first_u4(reinterpret_cast<const uint4*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
            const float4 shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
            s_moe[tid & 3u][tid >> 2] = make_float4(fmaf(sh_g, shv.x, m0), fmaf(sh_g, shv.y, m1),
                                                    fmaf(sh_g, shv.z, m2), fmaf(sh_g, shv.w, m3));
        } else {
            const float sh_comb = sh_g * (sh_x_scales ? sh_x_scales[t] : x_scales[t]);
            const float4 ws = sh_w_scales ? __ldg(reinterpret_cast<const float4*>(sh_w_scales) + tid) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 shv;
            if constexpr (SH_MODE == 1) {
                const uint2 b = ld_evict_first_u2(reinterpret_cast<const uint2*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
                shv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
            } else {
                const uint4 u = ld_evict_first_u4(reinterpret_cast<const uint4*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
                shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
            }
            s_moe[tid & 3u][tid >> 2] = make_float4(fmaf(sh_comb * ws.x, shv.x, m0), fmaf(sh_comb * ws.y, shv.y, m1),
                                                    fmaf(sh_comb * ws.z, shv.z, m2), fmaf(sh_comb * ws.w, shv.w, m3));
        }
    }
    const float w_inj = 2.0f * moe_hc_fast_sigmoid_tanh(inj_buf[static_cast<uint64_t>(t) * 4u + s] * 0.25f);
    __syncthreads();

    /* Discard CTA-private dead scratch moe_out (8 KiB F32 = 64 lines or 4 KiB BF16 = 32 lines) and sh_out. */
    if constexpr (MOE_IS_F32) {
        if (moe_disc_l2 && tid < 64u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
            uint64_t byte_off = m_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull;
            if (moe_band_H > 0u) {
                const uint32_t band_lines = moe_band_H >> 5;
                const uint32_t d_band     = (band_f4_shift >= 3u) ? (tid >> (band_f4_shift - 3u)) : (tid / band_lines);
                const uint32_t d_line     = (band_f4_shift >= 3u) ? (tid & (band_lines - 1u)) : (tid - d_band * band_lines);
                byte_off = (static_cast<uint64_t>(d_band) * static_cast<uint64_t>(moe_M) + m_tok) *
                               (static_cast<uint64_t>(moe_band_H) << 2) +
                           static_cast<uint64_t>(d_line) * 128ull;
            }
            l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
        }
    } else {
        if (moe_disc_l2 && tid < 32u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + static_cast<uint64_t>(part_t0 + t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
        }
    }
    if constexpr (SH_MODE == 1) {
        if (moe_disc_l2 && tid < 32u && (reinterpret_cast<uintptr_t>(sh_out) & 127u) == 0u) {
            l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + static_cast<uint64_t>(t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
        }
    } else {
        if (moe_disc_l2 && tid < 64u && (reinterpret_cast<uintptr_t>(sh_out) & 127u) == 0u) {
            l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + static_cast<uint64_t>(t) * 8192ull + static_cast<uint64_t>(tid) * 128ull);
        }
    }

    const float4* g4 = reinterpret_cast<const float4*>(next_gamma + static_cast<uint64_t>(s) * 2048ull + col16);
    const float4 b0 = s_moe[0][ltid];
    const float4 b1 = s_moe[1][ltid];
    const float4 b2 = s_moe[2][ltid];
    const float4 b3 = s_moe[3][ltid];

    float4 v0, v1, v2, v3;
    if constexpr (R_BF16) {
        v0 = make_float4(fmaf(w_inj, b0.x, bf16x2_lo_f32(r_p0.x)), fmaf(w_inj, b0.y, bf16x2_hi_f32(r_p0.x)),
                         fmaf(w_inj, b0.z, bf16x2_lo_f32(r_p0.y)), fmaf(w_inj, b0.w, bf16x2_hi_f32(r_p0.y)));
        v1 = make_float4(fmaf(w_inj, b1.x, bf16x2_lo_f32(r_p0.z)), fmaf(w_inj, b1.y, bf16x2_hi_f32(r_p0.z)),
                         fmaf(w_inj, b1.z, bf16x2_lo_f32(r_p0.w)), fmaf(w_inj, b1.w, bf16x2_hi_f32(r_p0.w)));
        v2 = make_float4(fmaf(w_inj, b2.x, bf16x2_lo_f32(r_p1.x)), fmaf(w_inj, b2.y, bf16x2_hi_f32(r_p1.x)),
                         fmaf(w_inj, b2.z, bf16x2_lo_f32(r_p1.y)), fmaf(w_inj, b2.w, bf16x2_hi_f32(r_p1.y)));
        v3 = make_float4(fmaf(w_inj, b3.x, bf16x2_lo_f32(r_p1.z)), fmaf(w_inj, b3.y, bf16x2_hi_f32(r_p1.z)),
                         fmaf(w_inj, b3.z, bf16x2_lo_f32(r_p1.w)), fmaf(w_inj, b3.w, bf16x2_hi_f32(r_p1.w)));
        moe_hc_st_evict_first_256b_u8(reinterpret_cast<__nv_bfloat16*>(R) + r_base + col16, ef_pol,
                                      moe_hc_pack_bf16x8(v0, v1), moe_hc_pack_bf16x8(v2, v3));
    } else {
        const float* Rf = reinterpret_cast<const float*>(R) + r_base + col16;
        uint4 u0, u1, u2, u3;
        ld_evict_first_256b_u8(Rf + 0u, ef_pol, u0, u1);
        ld_evict_first_256b_u8(Rf + 8u, ef_pol, u2, u3);
        v0 = make_float4(fmaf(w_inj, b0.x, __uint_as_float(u0.x)), fmaf(w_inj, b0.y, __uint_as_float(u0.y)),
                         fmaf(w_inj, b0.z, __uint_as_float(u0.z)), fmaf(w_inj, b0.w, __uint_as_float(u0.w)));
        v1 = make_float4(fmaf(w_inj, b1.x, __uint_as_float(u1.x)), fmaf(w_inj, b1.y, __uint_as_float(u1.y)),
                         fmaf(w_inj, b1.z, __uint_as_float(u1.z)), fmaf(w_inj, b1.w, __uint_as_float(u1.w)));
        v2 = make_float4(fmaf(w_inj, b2.x, __uint_as_float(u2.x)), fmaf(w_inj, b2.y, __uint_as_float(u2.y)),
                         fmaf(w_inj, b2.z, __uint_as_float(u2.z)), fmaf(w_inj, b2.w, __uint_as_float(u2.w)));
        v3 = make_float4(fmaf(w_inj, b3.x, __uint_as_float(u3.x)), fmaf(w_inj, b3.y, __uint_as_float(u3.y)),
                         fmaf(w_inj, b3.z, __uint_as_float(u3.z)), fmaf(w_inj, b3.w, __uint_as_float(u3.w)));
        float4* R4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(R) + r_base + col16);
        st_cs_f4_local(R4 + 0u, v0);
        st_cs_f4_local(R4 + 1u, v1);
        st_cs_f4_local(R4 + 2u, v2);
        st_cs_f4_local(R4 + 3u, v3);
    }

    float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
    ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
    ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
    ss = warp_sum(ss);
    if (lane == 0u) s_ss[s][sw] = ss;
    __syncthreads();

    const float inv = rsqrtf((s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3]) * (1.0f / 2048.0f) + eps);
    const float4 g0 = __ldg(g4 + 0u);
    const float4 g1 = __ldg(g4 + 1u);
    const float4 g2 = __ldg(g4 + 2u);
    const float4 g3 = __ldg(g4 + 3u);
    v0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    v1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    v2 = make_float4(v2.x * inv * g2.x, v2.y * inv * g2.y, v2.z * inv * g2.z, v2.w * inv * g2.w);
    v3 = make_float4(v3.x * inv * g3.x, v3.y * inv * g3.y, v3.z * inv * g3.z, v3.w * inv * g3.w);

    float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0u) s_mx[warp] = mx;

    if (next_inj_w && inj_buf) {
        const uint32_t k16_base = s * 2048u + col16;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint4* wp = reinterpret_cast<const uint4*>(next_inj_w + static_cast<uint64_t>(r) * 8192ull + k16_base);
            const uint4 w0 = __ldg(wp + 0u);
            const uint4 w1 = __ldg(wp + 1u);
            float d = bf16_oct_dot(w0, v0, v1) + bf16_oct_dot(w1, v2, v3);
            d = warp_sum(d);
            if (lane == 0u) s_inj[r][warp] = d;
        }
    }
    __syncthreads();

    if (next_inj_w && inj_buf && tid < 4u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[tid][w];
        inj_buf[static_cast<uint64_t>(t) * 4u + tid] = sum;
    }

    float bmx = s_mx[lane & 15u];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
    const float sc = bmx * (1.0f / 448.0f);
    const float safe_sc = (sc > 1e-30f) ? sc : 1.0f;
    if (tid == 0u) x_scales[t] = safe_sc;

    const float inv_s = fast_rcp_f32(safe_sc);
    const uint32_t q0 = dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s));
    const uint32_t q1 = dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s));
    const uint32_t q2 = dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s));
    const uint32_t q3 = dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s));
    moe_hc_st_evict_last_u4(reinterpret_cast<uint4*>(x_fp8 + static_cast<uint64_t>(t) * 8192ull) + (s * 128u + ltid), el_pol, make_uint4(q0, q1, q2, q3));
}

template <int SH_MODE, bool R_BF16, bool MOE_IS_F32 = false>
static __global__ void __launch_bounds__(256) k_moe_bf16_reduce_hc_simple(
    void* __restrict__ R,
    const void* __restrict__ moe_out,
    const void* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t E,
    uint32_t hc,
    float inv_hc,
    const float* __restrict__ sh_w_scales,
    const float* __restrict__ sh_x_scales,
    uint32_t part_t0,
    uint32_t moe_M,
    uint32_t moe_band_H,
    bool moe_disc_l2)
{
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t  = blockIdx.y;
    const uint32_t E4 = E >> 2;
    if (d4 >= E4) return;

    float v0, v1, v2, v3;
    if constexpr (MOE_IS_F32) {
        const uint64_t ef_pol = l2_evict_first_policy();
        const uint64_t m_tok  = static_cast<uint64_t>(part_t0 + t);
        uint64_t idx_f4 = m_tok * E4 + d4;
        if (moe_band_H > 0u) {
            const uint32_t band_f4  = moe_band_H >> 2;
            const uint32_t band     = d4 / band_f4;
            const uint32_t local_f4 = d4 - band * band_f4;
            idx_f4 = (static_cast<uint64_t>(band) * static_cast<uint64_t>(moe_M) + m_tok) *
                         static_cast<uint64_t>(band_f4) +
                     static_cast<uint64_t>(local_f4);
        }
        const uint4 mf = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_f4, ef_pol);
        v0 = __uint_as_float(mf.x);
        v1 = __uint_as_float(mf.y);
        v2 = __uint_as_float(mf.z);
        v3 = __uint_as_float(mf.w);
        if (moe_disc_l2 && (E & 31u) == 0u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            __syncwarp(__activemask());
            if ((d4 & 7u) == 0u && (d4 + 8u <= E4)) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + idx_f4 * 16ull);
            }
        }
    } else {
        (void)moe_M;
        (void)moe_band_H;
        (void)moe_disc_l2;
        const uint2 mb = reinterpret_cast<const uint2*>(moe_out)[static_cast<uint64_t>(part_t0 + t) * E4 + d4];
        v0 = bf16x2_lo_f32(mb.x);
        v1 = bf16x2_hi_f32(mb.x);
        v2 = bf16x2_lo_f32(mb.y);
        v3 = bf16x2_hi_f32(mb.y);
    }

    const uint64_t ef_pol_sh = l2_evict_first_policy();
    const float sh_g = fast_sigmoid_f32(sh_gate_logit[t]);
    const uint64_t sh_idx = static_cast<uint64_t>(t) * E4 + d4;
    if constexpr (SH_MODE == 0) {
        const uint4 u = ld_evict_first_u4(reinterpret_cast<const uint4*>(sh_out) + sh_idx, ef_pol_sh);
        const float4 shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        v0 = fmaf(sh_g, shv.x, v0); v1 = fmaf(sh_g, shv.y, v1);
        v2 = fmaf(sh_g, shv.z, v2); v3 = fmaf(sh_g, shv.w, v3);
    } else {
        const float sh_comb = sh_g * sh_x_scales[t];
        const float4 ws = reinterpret_cast<const float4*>(sh_w_scales)[d4];
        float4 shv;
        if constexpr (SH_MODE == 1) {
            const uint2 b = ld_evict_first_u2(reinterpret_cast<const uint2*>(sh_out) + sh_idx, ef_pol_sh);
            shv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            const uint4 u = ld_evict_first_u4(reinterpret_cast<const uint4*>(sh_out) + sh_idx, ef_pol_sh);
            shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        v0 = fmaf(sh_comb * ws.x, shv.x, v0); v1 = fmaf(sh_comb * ws.y, shv.y, v1);
        v2 = fmaf(sh_comb * ws.z, shv.z, v2); v3 = fmaf(sh_comb * ws.w, shv.w, v3);
    }
    if (moe_disc_l2 && (E & 63u) == 0u && (reinterpret_cast<uintptr_t>(sh_out) & 127u) == 0u) {
        __syncwarp(__activemask());
        if constexpr (SH_MODE == 1) {
            if ((d4 & 15u) == 0u && (d4 + 16u <= E4)) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + sh_idx * 8ull);
            }
        } else {
            if ((d4 & 7u) == 0u && (d4 + 8u <= E4)) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + sh_idx * 16ull);
            }
        }
    }

    for (uint32_t s = 0u; s < hc; ++s) {
        const float w_inj = 2.0f * fast_sigmoid_f32(inj_logits[static_cast<uint64_t>(t) * hc + s] * inv_hc);
        if constexpr (R_BF16) {
            uint2* dst = reinterpret_cast<uint2*>(R) + (static_cast<uint64_t>(t) * hc + s) * E4 + d4;
            const uint2 p = *dst;
            const float4 nv = make_float4(
                fmaf(w_inj, v0, bf16x2_lo_f32(p.x)), fmaf(w_inj, v1, bf16x2_hi_f32(p.x)),
                fmaf(w_inj, v2, bf16x2_lo_f32(p.y)), fmaf(w_inj, v3, bf16x2_hi_f32(p.y)));
            const __nv_bfloat162_raw a = __float22bfloat162_rn(make_float2(nv.x, nv.y));
            const __nv_bfloat162_raw b = __float22bfloat162_rn(make_float2(nv.z, nv.w));
            *dst = make_uint2(static_cast<uint32_t>(a.x) | (static_cast<uint32_t>(a.y) << 16),
                              static_cast<uint32_t>(b.x) | (static_cast<uint32_t>(b.y) << 16));
        } else {
            float4* dst = reinterpret_cast<float4*>(R) + (static_cast<uint64_t>(t) * hc + s) * E4 + d4;
            const float4 cur = *dst;
            *dst = make_float4(fmaf(w_inj, v0, cur.x), fmaf(w_inj, v1, cur.y),
                               fmaf(w_inj, v2, cur.z), fmaf(w_inj, v3, cur.w));
        }
    }
}

/* ============================================================================
 * 3. Public Host Launch Wrappers
 * ============================================================================ */

size_t nvfp4_2term_moe_scratch_bytes(uint32_t M, uint32_t top_k, uint32_t E, uint32_t H, uint32_t I) {
    return nv4::moe_prefill_scratch_bytes(M, top_k, E, H, I);
}

size_t nvfp4_2term_dense_wsf_T_bytes(uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u || (K & 127u) != 0u) return 0u;
    return nv4::align_up_256(static_cast<size_t>(K >> 7) * static_cast<size_t>(N) * sizeof(uint2));
}

bool launch_nvfp4_2term_transpose_wsf_swizzled(
    const uint8_t* d_w_block_scales,
    uint2*         d_w_sf_T,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream)
{
    return nv4::transpose_nvfp4_wsf<nv4::WeightScaleLayout::Swizzled128x4>(
        d_w_block_scales, d_w_sf_T, N, K, stream) == cudaSuccess;
}

static inline nv4::QuantizedAct2TermView to_core_act(const Nvfp4Act2TermView& v) {
    nv4::QuantizedAct2TermView out{};
    out.x_q_hi     = v.x_q_hi;
    out.x_q_lo     = v.x_q_lo;
    out.x_sf_2t_T  = v.x_sf_2t_T;
    out.x_sf_2t_rm = nullptr;
    out.x_scale2   = v.x_scale2;
    out.M          = v.M;
    out.K          = v.K;
    return out;
}

bool launch_quant_bf16_to_nvfp4_2term(
    const __nv_bfloat16*    d_X,
    const Nvfp4Act2TermView& dst,
    cudaStream_t            stream)
{
    return nv4::quantize_bf16_to_nvfp4_2term(d_X, to_core_act(dst), stream, false, 0u) == cudaSuccess;
}

bool launch_quant_f16_to_nvfp4_2term(
    const __half*           d_X,
    const Nvfp4Act2TermView& dst,
    cudaStream_t            stream)
{
    if (!d_X || !dst.x_q_hi || !dst.x_q_lo || !dst.x_sf_2t_T || !dst.x_scale2 ||
        dst.M == 0u || dst.K == 0u || (dst.K & 127u) != 0u) {
        return false;
    }
    const uint32_t n_blk16 = dst.K >> 4;
    if (n_blk16 <= 128u) {
        k_quant_f16_to_nvfp4_2term<128u><<<dst.M, 128u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2, dst.M, dst.K);
    } else if (n_blk16 <= 192u) {
        k_quant_f16_to_nvfp4_2term<192u><<<dst.M, 192u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2, dst.M, dst.K);
    } else if (n_blk16 <= 256u) {
        k_quant_f16_to_nvfp4_2term<256u><<<dst.M, 256u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2, dst.M, dst.K);
    } else {
        k_quant_f16_to_nvfp4_2term<256u><<<dst.M, 256u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2, dst.M, dst.K);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
    bool                    z_is_bf16,
    const Nvfp4Act2TermView& dst,
    const __half*           lin_o_strip,
    const void*             z_raw,
    const float*            z_w_scales,
    const float*            z_x_scales,
    const float*            norm_w,
    uint32_t                dst_t0,
    uint32_t                st_T,
    float                   eps,
    cudaStream_t            stream)
{
    if (st_T == 0u) return true;
    if (!dst.x_q_hi || !dst.x_q_lo || !dst.x_sf_2t_T || !dst.x_scale2 || dst.K != 4096u || dst.M == 0u) {
        return false;
    }
    if (z_is_bf16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term<true, true, true><<<st_T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, dst.M, eps);
    } else {
        k_gdn_out_norm_gate_quant_nvfp4_2term<false, true, true><<<st_T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, dst.M, eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gdn_out_norm_gate_quant_nvfp4_2term(
    bool                    z_is_bf16,
    bool                    o_is_f16,
    const Nvfp4Act2TermView& dst,
    const void*             lin_o,
    const void*             z_raw,
    const float*            z_w_scales,
    const float*            z_x_scales,
    const float*            norm_w,
    uint32_t                T,
    float                   eps,
    cudaStream_t            stream)
{
    if (T == 0u) return true;
    if (!dst.x_q_hi || !dst.x_q_lo || !dst.x_sf_2t_T || !dst.x_scale2 || dst.K != 4096u || dst.M < T) {
        return false;
    }
    if (z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term<true, true, false><<<T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o, z_raw, z_w_scales, z_x_scales, norm_w, 0u, T, dst.M, eps);
    } else if (z_is_bf16 && !o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term<true, false, false><<<T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o, z_raw, z_w_scales, z_x_scales, norm_w, 0u, T, dst.M, eps);
    } else if (!z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term<false, true, false><<<T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o, z_raw, z_w_scales, z_x_scales, norm_w, 0u, T, dst.M, eps);
    } else {
        k_gdn_out_norm_gate_quant_nvfp4_2term<false, false, false><<<T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o, z_raw, z_w_scales, z_x_scales, norm_w, 0u, T, dst.M, eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_nvfp4_dense_prefill_2term_prequant(
    const Nvfp4Act2TermView& act,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream)
{
    nv4::DenseNvfp4WeightView wv{};
    wv.w_data              = d_w_data;
    wv.w_scale             = d_w_block_scales;
    wv.pretransposed_wsf_T = d_pretransposed_wsf_T;
    wv.row_scale           = nullptr;
    wv.alpha_scale         = alpha_scale;
    wv.N                   = N;
    wv.K                   = K;

    nv4::EpilogueStoreBf16 epi{};
    epi.Y = d_Y_bf16;

    nv4::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = nullptr;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = force_bn;
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = discard_x_l2;
    cfg.streaming_store = false;

    return nv4::launch_nvfp4_dense_prefill_2term<
        nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        to_core_act(act), wv, epi, cfg, stream) == cudaSuccess;
}

bool launch_nvfp4_dense_prefill_2term_bf16(
    const __nv_bfloat16*    d_X,
    const Nvfp4Act2TermView& act_scratch,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream)
{
    nv4::DenseNvfp4WeightView wv{};
    wv.w_data              = d_w_data;
    wv.w_scale             = d_w_block_scales;
    wv.pretransposed_wsf_T = d_pretransposed_wsf_T;
    wv.row_scale           = nullptr;
    wv.alpha_scale         = alpha_scale;
    wv.N                   = N;
    wv.K                   = K;

    nv4::EpilogueStoreBf16 epi{};
    epi.Y = d_Y_bf16;

    nv4::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = nullptr;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = force_bn;
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = discard_x_l2;
    cfg.streaming_store = false;

    return nv4::launch_nvfp4_dense_prefill_2term<
        nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        d_X, to_core_act(act_scratch), wv, epi, cfg, stream) == cudaSuccess;
}

static inline nv4::QuantizedAct1TermView to_core_act_1term(const Nvfp4Act1TermView& v) {
    nv4::QuantizedAct1TermView out{};
    out.x_q_hi     = v.x_q_hi;
    out.x_sf_1t_T  = v.x_sf_1t_T;
    out.x_sf_1t_rm = nullptr;
    out.x_scale2   = v.x_scale2;
    out.M          = v.M;
    out.K          = v.K;
    return out;
}

bool launch_quant_f16_to_nvfp4_1term(
    const __half*           d_X,
    const Nvfp4Act1TermView& dst,
    cudaStream_t            stream)
{
    if (!d_X || !dst.x_q_hi || !dst.x_sf_1t_T || !dst.x_scale2 ||
        dst.M == 0u || dst.K == 0u || (dst.K & 127u) != 0u) {
        return false;
    }
    const uint32_t n_blk16 = dst.K >> 4;
    if (n_blk16 <= 128u) {
        k_quant_f16_to_nvfp4_1term<128u><<<dst.M, 128u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_scale2, dst.M, dst.K);
    } else if (n_blk16 <= 192u) {
        k_quant_f16_to_nvfp4_1term<192u><<<dst.M, 192u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_scale2, dst.M, dst.K);
    } else {
        k_quant_f16_to_nvfp4_1term<256u><<<dst.M, 256u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_scale2, dst.M, dst.K);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_nvfp4_dense_prefill_1term_prequant(
    const Nvfp4Act1TermView& act,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream)
{
    nv4::DenseNvfp4WeightView wv{};
    wv.w_data              = d_w_data;
    wv.w_scale             = d_w_block_scales;
    wv.pretransposed_wsf_T = d_pretransposed_wsf_T;
    wv.row_scale           = nullptr;
    wv.alpha_scale         = alpha_scale;
    wv.N                   = N;
    wv.K                   = K;

    nv4::EpilogueStoreBf16 epi{};
    epi.Y = d_Y_bf16;

    nv4::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = nullptr;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = force_bn;
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = discard_x_l2;
    cfg.streaming_store = false;

    return nv4::launch_nvfp4_dense_prefill_1term<
        nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        to_core_act_1term(act), wv, epi, cfg, stream) == cudaSuccess;
}

bool launch_nvfp4_dense_prefill_1term_bf16(
    const __nv_bfloat16*    d_X,
    const Nvfp4Act1TermView& act_scratch,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream)
{
    nv4::DenseNvfp4WeightView wv{};
    wv.w_data              = d_w_data;
    wv.w_scale             = d_w_block_scales;
    wv.pretransposed_wsf_T = d_pretransposed_wsf_T;
    wv.row_scale           = nullptr;
    wv.alpha_scale         = alpha_scale;
    wv.N                   = N;
    wv.K                   = K;

    nv4::EpilogueStoreBf16 epi{};
    epi.Y = d_Y_bf16;

    nv4::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = nullptr;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = force_bn;
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = discard_x_l2;
    cfg.streaming_store = false;

    return nv4::launch_nvfp4_dense_prefill_1term<
        nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        d_X, to_core_act_1term(act_scratch), wv, epi, cfg, stream) == cudaSuccess;
}

static inline int moe_1term_mode_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_MOE_1TERM_MODE");
        if (!v || v[0] == '\0') return 2; /* Sprint 30C+30E Fidelity-gated default: fixed TMA SWIZZLE_64B 1-term gate_up + down (s2=0.125, L2..L38, T>=512) */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p <= 0) return 0;
        return (p >= 2) ? 2 : 1;
    }();
    return val;
}

static inline uint32_t moe_1term_min_t_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_1TERM_MIN_T");
        if (!v || v[0] == '\0') return 512u; /* Compute-bound prefill chunks only; preserves 2-term short-prompt exactness */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p < 0) return 512u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

static inline uint32_t moe_1term_start_layer_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_1TERM_START_LAYER");
        if (!v || v[0] == '\0') return 2u;
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p < 0) return 2u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

static inline uint32_t moe_1term_end_layer_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_1TERM_END_LAYER");
        if (!v || v[0] == '\0') return 38u;
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p < 0) return 38u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

static inline bool moe_down_bn256_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_MOE_DOWN_BN256");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline uint32_t moe_down_bm_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_DOWN_BM");
        if (!v || v[0] == '\0') return 0u;
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || (p != 64 && p != 128)) return 0u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

bool launch_nvfp4_moe_prefill_2term_qwen4(
    const __nv_bfloat16* d_X,
    const int32_t*       d_topk_ids,
    const float*         d_topk_weights,
    const uint8_t*       d_w_gate,
    const uint8_t*       d_w_gate_scale,
    const float*         d_w_gate_sc,
    const uint8_t*       d_w_up,
    const uint8_t*       d_w_up_scale,
    const float*         d_w_up_sc,
    const uint8_t*       d_w_down,
    const uint8_t*       d_w_down_scale,
    const float*         d_w_down_sc,
    size_t               gate_scale_exp_stride,
    size_t               up_scale_exp_stride,
    size_t               down_scale_exp_stride,
    __nv_bfloat16*       d_Y_bf16,
    uint8_t*             d_scratch_base,
    size_t               scratch_bytes,
    uint32_t             M,
    uint32_t             top_k,
    uint32_t             E,
    uint32_t             H,
    uint32_t             I,
    cudaStream_t         stream,
    bool                 sort_tiles_desc,
    bool                 skip_bf16_cast,
    float**              out_acc_f32,
    uint32_t             layer_idx)
{
    nv4::MoeNvfp4WeightsView wv{};
    wv.w_gate                = d_w_gate;
    wv.w_gate_scale          = d_w_gate_scale;
    wv.w_gate_sc             = d_w_gate_sc;
    wv.w_up                  = d_w_up;
    wv.w_up_scale            = d_w_up_scale;
    wv.w_up_sc               = d_w_up_sc;
    wv.w_down                = d_w_down;
    wv.w_down_scale          = d_w_down_scale;
    wv.w_down_sc             = d_w_down_sc;
    wv.gate_scale_exp_stride = gate_scale_exp_stride;
    wv.up_scale_exp_stride   = up_scale_exp_stride;
    wv.down_scale_exp_stride = down_scale_exp_stride;
    wv.E                     = E;
    wv.H                     = H;
    wv.I                     = I;

    nv4::MoePrefillScratch sc{};
    sc.base  = d_scratch_base;
    sc.bytes = scratch_bytes;

    float*   acc_f32_ptr    = nullptr;
    uint32_t acc_hband_cols = 0u;

    const int      ot_mode  = moe_1term_mode_env();
    const uint32_t ot_min_t = moe_1term_min_t_env();
    const uint32_t ot_start = moe_1term_start_layer_env();
    const uint32_t ot_end   = moe_1term_end_layer_env();
    const bool     use_1t   = (ot_mode > 0) && (M >= ot_min_t) && (layer_idx != 0xFFFFFFFFu) &&
                              (layer_idx >= ot_start) && (layer_idx <= ot_end);

    nv4::MoeLaunchConfig cfg{};
    cfg.force_bm           = moe_down_bm_env(); /* 0=adaptive BM=64/128; SPARKLES_MOE_DOWN_BM={64,128} overrides */
    cfg.mid_scale2         = 0.125f; /* Range [-336, 336] with fine residual precision */
    cfg.enable_pdl         = true;
    cfg.discard_l2         = true;
    cfg.accumulate_out     = false;
    cfg.sort_tiles_desc    = sort_tiles_desc;
    cfg.skip_bf16_cast     = skip_bf16_cast;
    cfg.out_acc_f32        = &acc_f32_ptr;
    cfg.out_acc_hband_cols = &acc_hband_cols;
    cfg.one_term_gate_up   = use_1t;
    cfg.one_term_down      = use_1t && (ot_mode >= 2);
    cfg.down_bn256         = moe_down_bn256_env();

    const bool ok = nv4::launch_nvfp4_moe_prefill_2term<
        nv4::MoeGateUpLayout::Split,
        nv4::WeightScaleLayout::Swizzled128x4,
        nv4::SwiGluActivation>(
        d_X, d_topk_ids, d_topk_weights, wv, d_Y_bf16, sc, M, top_k, cfg, stream) == cudaSuccess;
    if (out_acc_f32 != nullptr) *out_acc_f32 = ok ? acc_f32_ptr : nullptr;
    if (ok && skip_bf16_cast && acc_f32_ptr != nullptr) {
        register_acc_f32_layout(acc_f32_ptr, M, acc_hband_cols);
    }
    return ok;
}

void launch_moe_bf16_reduce_hc_prefill(
    void*                R_buf,
    float*               d_xn,
    uint8_t*             d_x_fp8,
    float*               d_lt_x_scale,
    float*               d_inj,
    const void*          d_moe_out,
    const void*          d_sh_out,
    const float*         d_sh_gate_logit,
    const float*         next_hc_norm,
    const __nv_bfloat16* next_hc_inject_w,
    uint32_t             E,
    uint32_t             hc,
    uint32_t             T,
    uint32_t             Tp_hc,
    float                eps,
    bool                 fuse_next_hc,
    cudaStream_t         stream,
    int                  sh_mode,
    const float*         sh_w_scales,
    const float*         sh_x_scales,
    bool                 r_is_bf16,
    uint32_t             part_t0,
    bool                 moe_is_f32)
{
    (void)d_xn;
    uint32_t moe_M      = T;
    uint32_t moe_band_H = 0u;
    if (moe_is_f32) {
        lookup_acc_f32_layout(d_moe_out, T, moe_M, moe_band_H);
    }
    const bool moe_disc_l2 = nv4::l2_discard_env_enabled();
    if (fuse_next_hc) {
#define LAUNCH_MBF16_F(SM, RB, F32) \
        k_moe_bf16_reduce_hc_norm_quant_inject_prefill<SM, RB, F32><<<Tp_hc, 512u, 0, stream>>>( \
            R_buf, d_x_fp8, d_lt_x_scale, d_inj, d_moe_out, d_sh_out, d_sh_gate_logit, \
            next_hc_norm, next_hc_inject_w, T, Tp_hc, eps, sh_w_scales, sh_x_scales, part_t0, \
            moe_M, moe_band_H, moe_disc_l2)
#define DISPATCH_MBF16_F(F32) do { \
        if (r_is_bf16) { \
            if (sh_mode == 1)      LAUNCH_MBF16_F(1, true, F32); \
            else if (sh_mode == 2) LAUNCH_MBF16_F(2, true, F32); \
            else                   LAUNCH_MBF16_F(0, true, F32); \
        } else { \
            if (sh_mode == 1)      LAUNCH_MBF16_F(1, false, F32); \
            else if (sh_mode == 2) LAUNCH_MBF16_F(2, false, F32); \
            else                   LAUNCH_MBF16_F(0, false, F32); \
        } \
    } while (0)
        if (moe_is_f32) DISPATCH_MBF16_F(true);
        else            DISPATCH_MBF16_F(false);
#undef DISPATCH_MBF16_F
#undef LAUNCH_MBF16_F
    } else {
        const uint32_t E4 = E >> 2;
        const float inv_hc = 1.0f / static_cast<float>(hc);
#define LAUNCH_MBF16_S(SM, RB, F32) \
        k_moe_bf16_reduce_hc_simple<SM, RB, F32><<<dim3((E4 + 255u) / 256u, T), 256u, 0, stream>>>( \
            R_buf, d_moe_out, d_sh_out, d_sh_gate_logit, d_inj, \
            E, hc, inv_hc, sh_w_scales, sh_x_scales, part_t0, \
            moe_M, moe_band_H, moe_disc_l2)
#define DISPATCH_MBF16_S(F32) do { \
        if (r_is_bf16) { \
            if (sh_mode == 1)      LAUNCH_MBF16_S(1, true, F32); \
            else if (sh_mode == 2) LAUNCH_MBF16_S(2, true, F32); \
            else                   LAUNCH_MBF16_S(0, true, F32); \
        } else { \
            if (sh_mode == 1)      LAUNCH_MBF16_S(1, false, F32); \
            else if (sh_mode == 2) LAUNCH_MBF16_S(2, false, F32); \
            else                   LAUNCH_MBF16_S(0, false, F32); \
        } \
    } while (0)
        if (moe_is_f32) DISPATCH_MBF16_S(true);
        else            DISPATCH_MBF16_S(false);
#undef DISPATCH_MBF16_S
#undef LAUNCH_MBF16_S
    }
}

/* ============================================================================
 * 3. SM-Partitioned 2-Stream L2-Resident MoE -> Next-Attn HC Prefill Fusion
 *    (16 SMs HIGH-prio DRAM MoE-NQI || 32 SMs LOW-prio TC hc_down+hc_up+post)
 * ============================================================================ */

template <bool MOE_IS_F32>
static __global__ void __launch_bounds__(512, 2) k_moe_hc_nqi_l2_fused_gs(
    __nv_bfloat16* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const void* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ next_gamma,
    const __nv_bfloat16* __restrict__ next_inj_w,
    uint32_t T,
    float eps,
    const float* __restrict__ sh_w_scales,
    const float* __restrict__ sh_x_scales,
    uint32_t part_t0,
    uint32_t moe_M,
    uint32_t moe_band_H,
    bool moe_disc_l2)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    __shared__ float4 s_moe[4][129];
    __shared__ float  s_ss[4][4];
    __shared__ float  s_mx[16];
    __shared__ float  s_inj[4][16];

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = moe_hc_l2_evict_last_policy();

    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = (static_cast<uint64_t>(t) * 4u + s) * 2048ull;
        uint4 p0, p1;
        ld_evict_first_256b_u8(R + r_base + col16, ef_pol, p0, p1);
        {
            const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
            float m0, m1, m2, m3;
            if constexpr (MOE_IS_F32) {
                uint64_t idx_f4 = m_tok * 512ull + tid;
                if (moe_band_H > 0u) {
                    const uint32_t band_f4  = moe_band_H >> 2;
                    const uint32_t band     = ((band_f4 & (band_f4 - 1u)) == 0u)
                                                  ? (tid >> (static_cast<uint32_t>(__ffs(static_cast<int>(band_f4)) - 1)))
                                                  : (tid / band_f4);
                    const uint32_t local_f4 = tid - band * band_f4;
                    idx_f4 = (static_cast<uint64_t>(band) * static_cast<uint64_t>(moe_M) + m_tok) *
                                 static_cast<uint64_t>(band_f4) +
                             static_cast<uint64_t>(local_f4);
                }
                const uint4 mf = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_f4, ef_pol);
                m0 = __uint_as_float(mf.x);
                m1 = __uint_as_float(mf.y);
                m2 = __uint_as_float(mf.z);
                m3 = __uint_as_float(mf.w);
            } else {
                const uint2 mb = ld_evict_first_u2(reinterpret_cast<const uint2*>(moe_out) + m_tok * 512ull + tid, ef_pol);
                m0 = bf16x2_lo_f32(mb.x);
                m1 = bf16x2_hi_f32(mb.x);
                m2 = bf16x2_lo_f32(mb.y);
                m3 = bf16x2_hi_f32(mb.y);
            }
            const uint2 sb = ld_evict_first_u2(reinterpret_cast<const uint2*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
            const float sh_comb = moe_hc_fast_sigmoid_tanh(sh_gate_logit[t]) * (sh_x_scales ? sh_x_scales[t] : 1.0f);
            const float4 ws = sh_w_scales ? __ldg(reinterpret_cast<const float4*>(sh_w_scales) + tid) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            s_moe[tid & 3u][tid >> 2] = make_float4(
                fmaf(sh_comb * ws.x, bf16x2_lo_f32(sb.x), m0),
                fmaf(sh_comb * ws.y, bf16x2_hi_f32(sb.x), m1),
                fmaf(sh_comb * ws.z, bf16x2_lo_f32(sb.y), m2),
                fmaf(sh_comb * ws.w, bf16x2_hi_f32(sb.y), m3));
        }
        const float w_inj = 2.0f * moe_hc_fast_sigmoid_tanh(inj_buf[static_cast<uint64_t>(t) * 4u + s] * 0.25f);
        __syncthreads();

        if (moe_disc_l2) {
            if constexpr (MOE_IS_F32) {
                if (tid < 64u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
                    const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
                    uint64_t byte_off = m_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull;
                    if (moe_band_H > 0u) {
                        const uint32_t band_lines = moe_band_H >> 5;
                        const uint32_t d_band     = ((band_lines & (band_lines - 1u)) == 0u)
                                                        ? (tid >> (static_cast<uint32_t>(__ffs(static_cast<int>(band_lines)) - 1)))
                                                        : (tid / band_lines);
                        const uint32_t d_line     = tid - d_band * band_lines;
                        byte_off = (static_cast<uint64_t>(d_band) * static_cast<uint64_t>(moe_M) + m_tok) *
                                       (static_cast<uint64_t>(moe_band_H) << 2) +
                                   static_cast<uint64_t>(d_line) * 128ull;
                    }
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
                }
            } else {
                if (tid < 32u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + static_cast<uint64_t>(part_t0 + t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
                }
            }
            if (tid < 32u && (reinterpret_cast<uintptr_t>(sh_out) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + static_cast<uint64_t>(t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
            }
        }

        const float4 b0 = s_moe[0][ltid], b1 = s_moe[1][ltid], b2 = s_moe[2][ltid], b3 = s_moe[3][ltid];
        float4 v0 = make_float4(fmaf(w_inj, b0.x, bf16x2_lo_f32(p0.x)), fmaf(w_inj, b0.y, bf16x2_hi_f32(p0.x)),
                                fmaf(w_inj, b0.z, bf16x2_lo_f32(p0.y)), fmaf(w_inj, b0.w, bf16x2_hi_f32(p0.y)));
        float4 v1 = make_float4(fmaf(w_inj, b1.x, bf16x2_lo_f32(p0.z)), fmaf(w_inj, b1.y, bf16x2_hi_f32(p0.z)),
                                fmaf(w_inj, b1.z, bf16x2_lo_f32(p0.w)), fmaf(w_inj, b1.w, bf16x2_hi_f32(p0.w)));
        float4 v2 = make_float4(fmaf(w_inj, b2.x, bf16x2_lo_f32(p1.x)), fmaf(w_inj, b2.y, bf16x2_hi_f32(p1.x)),
                                fmaf(w_inj, b2.z, bf16x2_lo_f32(p1.y)), fmaf(w_inj, b2.w, bf16x2_hi_f32(p1.y)));
        float4 v3 = make_float4(fmaf(w_inj, b3.x, bf16x2_lo_f32(p1.z)), fmaf(w_inj, b3.y, bf16x2_hi_f32(p1.z)),
                                fmaf(w_inj, b3.z, bf16x2_lo_f32(p1.w)), fmaf(w_inj, b3.w, bf16x2_hi_f32(p1.w)));
        moe_hc_st_evict_first_256b_u8(R + r_base + col16, ef_pol, moe_hc_pack_bf16x8(v0, v1), moe_hc_pack_bf16x8(v2, v3));

        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
        ss = warp_sum(ss);
        if (lane == 0u) s_ss[s][sw] = ss;
        __syncthreads();

        const float inv = rsqrtf((s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3]) * (1.0f / 2048.0f) + eps);
        const float4* g4 = reinterpret_cast<const float4*>(next_gamma + static_cast<uint64_t>(s) * 2048ull + col16);
        { const float4 g = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * g.x, v0.y * inv * g.y, v0.z * inv * g.z, v0.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * g.x, v1.y * inv * g.y, v1.z * inv * g.z, v1.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * g.x, v2.y * inv * g.y, v2.z * inv * g.z, v2.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * g.x, v3.y * inv * g.y, v3.z * inv * g.z, v3.w * inv * g.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[warp] = mx;

        if (next_inj_w != nullptr) {
            const uint32_t k16_base = s * 2048u + col16;
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint4* wp = reinterpret_cast<const uint4*>(next_inj_w + static_cast<uint64_t>(r) * 8192ull + k16_base);
                float d = warp_sum(bf16_oct_dot(__ldg(wp + 0u), v0, v1) + bf16_oct_dot(__ldg(wp + 1u), v2, v3));
                if (lane == 0u) s_inj[r][warp] = d;
            }
        }
        __syncthreads();

        if (next_inj_w != nullptr && tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[tid][w];
            inj_buf[static_cast<uint64_t>(t) * 4u + tid] = sum;
        }
        float bmx = s_mx[lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        moe_hc_st_evict_last_u4(reinterpret_cast<uint4*>(x_fp8 + static_cast<uint64_t>(t) * 8192ull) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        if (t + gridDim.x < T) __syncthreads();
    }
}

struct MoeHcOverlapPool {
    std::mutex   mu;
    int          dev  = -1;
    cudaStream_t s_tc = nullptr;
    cudaEvent_t  ev_ready[2]{nullptr, nullptr};
    cudaEvent_t  ev_done[2]{nullptr, nullptr};

    bool ensure(int cur_dev) {
        if (dev == cur_dev && s_tc) return true;
        int low_p = 0, high_p = 0;
        if (cudaDeviceGetStreamPriorityRange(&low_p, &high_p) != cudaSuccess) return false;
        if (cudaStreamCreateWithPriority(&s_tc, cudaStreamNonBlocking, low_p) != cudaSuccess) return false;
        for (int b = 0; b < 2; ++b) {
            if (cudaEventCreateWithFlags(&ev_ready[b], cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&ev_done[b],  cudaEventDisableTiming) != cudaSuccess) return false;
        }
        dev = cur_dev;
        return true;
    }
};

static MoeHcOverlapPool& get_moe_hc_overlap_pool() {
    static MoeHcOverlapPool s_pool;
    return s_pool;
}

static inline size_t moe_hc_align256(size_t n) { return (n + 255ull) & ~255ull; }

bool launch_moe_hc_mix_l2_fused_prefill(
    __nv_bfloat16*       R_bf16,
    float*               d_inj,
    const void*          d_moe_out,
    bool                 moe_is_f32,
    const __nv_bfloat16* d_sh_out_bf16,
    const float*         d_sh_gate_logit,
    const float*         sh_w_scales,
    const float*         sh_x_scales,
    const float*         next_hc_norm,
    const __nv_bfloat16* next_hc_inject_w,
    const uint8_t*       next_hc_down_w,
    const float*         next_hc_down_sc,
    const uint8_t*       next_hc_up_w,
    const float*         next_hc_up_sc,
    __nv_bfloat16*       dst_mixed_bf16,
    uint8_t*             dst_mixed_fp8,
    float*               dst_mixed_fp8_sc,
    void*                d_scratch,
    size_t               scratch_bytes,
    uint32_t             T,
    uint32_t             E,
    uint32_t             rank,
    uint32_t             hc,
    float                eps,
    cudaStream_t         stream,
    uint32_t             Tp)
{
    static constexpr uint32_t kStripT   = 256u;
    static constexpr uint32_t kSplitK   = 8u;
    static constexpr uint32_t kDramCtas = 32u;
    static constexpr uint32_t kTcGemm   = 64u;
    static constexpr uint32_t kTcPost   = 128u;

    if (T == 0u || E != 2048u || rank != 256u || hc != 4u) return false;
    if (!R_bf16 || !d_inj || !d_moe_out || !d_sh_out_bf16 || !d_sh_gate_logit ||
        !next_hc_norm || !next_hc_down_w || !next_hc_down_sc || !next_hc_up_w || !next_hc_up_sc || !d_scratch) {
        return false;
    }
    if (dst_mixed_fp8 != nullptr && dst_mixed_fp8_sc == nullptr) return false;
    if (!dst_mixed_bf16 && !dst_mixed_fp8) return false;
    if (scratch_bytes < hc_mix_l2_fused_scratch_bytes(kStripT, kSplitK)) return false;
    if ((((uintptr_t)next_hc_down_w & 15u) != 0u) || (((uintptr_t)next_hc_up_w & 15u) != 0u)) return false;
    if (Tp < T) Tp = T;

    uint32_t moe_M = T, moe_band_H = 0u;
    if (moe_is_f32) {
        lookup_acc_f32_layout(d_moe_out, T, moe_M, moe_band_H);
    }
    const bool moe_disc_l2 = nv4::l2_discard_env_enabled();

    uintptr_t cur = ((uintptr_t)d_scratch + 255ull) & ~255ull;
    auto alloc_buf = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = reinterpret_cast<uint8_t*>(cur);
        cur += moe_hc_align256(bytes);
        return p;
    };
    uint8_t*       x_fp8[2];
    float*         x_sc[2];
    uint8_t*       lo_fp8[2];
    float*         lo_sc[2];
    float*         part[2];
    __nv_bfloat16* tmp_bf[2];
    for (int b = 0; b < 2; ++b) {
        x_fp8[b]  = alloc_buf((size_t)kStripT * 8192ull);
        x_sc[b]   = (float*)alloc_buf((size_t)kStripT * sizeof(float));
        lo_fp8[b] = alloc_buf((size_t)kStripT * 256ull);
        lo_sc[b]  = (float*)alloc_buf((size_t)kStripT * sizeof(float));
        part[b]   = (float*)alloc_buf((size_t)kSplitK * (size_t)kStripT * 256ull * sizeof(float));
        tmp_bf[b] = (__nv_bfloat16*)alloc_buf((size_t)kStripT * 2048ull * sizeof(__nv_bfloat16));
    }

    auto launch_moe_nqi = [&](uint32_t grid, uint32_t t0, uint32_t cnt, uint32_t b, cudaStream_t s) {
        if (moe_is_f32) {
            k_moe_hc_nqi_l2_fused_gs<true><<<grid, 512u, 0, s>>>(
                R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                d_moe_out, d_sh_out_bf16 + (uint64_t)t0 * 2048ull, d_sh_gate_logit + t0,
                next_hc_norm, next_hc_inject_w, cnt, eps,
                sh_w_scales, sh_x_scales ? (sh_x_scales + t0) : nullptr,
                t0, moe_M, moe_band_H, moe_disc_l2);
        } else {
            k_moe_hc_nqi_l2_fused_gs<false><<<grid, 512u, 0, s>>>(
                R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                d_moe_out, d_sh_out_bf16 + (uint64_t)t0 * 2048ull, d_sh_gate_logit + t0,
                next_hc_norm, next_hc_inject_w, cnt, eps,
                sh_w_scales, sh_x_scales ? (sh_x_scales + t0) : nullptr,
                t0, moe_M, moe_band_H, moe_disc_l2);
        }
    };

    const uint32_t n_strips = (T + kStripT - 1u) / kStripT;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                           (cap_status != cudaStreamCaptureStatusNone);

    if (n_strips <= 1u || capturing) {
        for (uint32_t si = 0u; si < n_strips; ++si) {
            const uint32_t idx = n_strips - 1u - si;
            const uint32_t t0  = idx * kStripT;
            const uint32_t cnt = std::min(kStripT, T - t0);
            const uint32_t cnt_tp = (idx == n_strips - 1u) ? (Tp - t0) : cnt;
            launch_moe_nqi(cnt, t0, cnt, 0u, stream);
            if (!launch_hc_down_act_quant_prefill_fp8_tc(
                    lo_fp8[0], lo_sc[0], part[0], x_fp8[0], x_sc[0],
                    next_hc_down_w, next_hc_down_sc, cnt, 8192u, 256u, 4u, stream, kSplitK, 0u, 0u)) {
                return false;
            }
            if (!launch_hc_up_post_prefill_fp8_tc_gs(
                    lo_fp8[0], lo_sc[0], next_hc_up_w, next_hc_up_sc, x_fp8[0], x_sc[0],
                    dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                    nullptr, nullptr, tmp_bf[0], cnt, cnt_tp, 2048u, 256u, 4u, stream, 0u, 0u, true, true)) {
                return false;
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
    MoeHcOverlapPool& pool = get_moe_hc_overlap_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    if (!pool.ensure(cur_dev)) return false;

    /* Run DRAM MoE-NQI directly on caller's `stream` (16 SMs, zero entry handoff!) overlapped with
     * LOW-priority helper `pool.s_tc` (32 SMs TC). Single trailing wait on last ev_done joins cleanly. */
    for (uint32_t si = 0u; si < n_strips; ++si) {
        const uint32_t b   = si & 1u;
        const uint32_t idx = n_strips - 1u - si;
        const uint32_t t0  = idx * kStripT;
        const uint32_t cnt = std::min(kStripT, T - t0);
        const uint32_t cnt_tp = (idx == n_strips - 1u) ? (Tp - t0) : cnt;

        if (si >= 2u) {
            if (cudaStreamWaitEvent(stream, pool.ev_done[b], 0) != cudaSuccess) return false;
        }
        launch_moe_nqi(std::min(kDramCtas, cnt), t0, cnt, b, stream);
        if (cudaEventRecord(pool.ev_ready[b], stream) != cudaSuccess) return false;

        if (cudaStreamWaitEvent(pool.s_tc, pool.ev_ready[b], 0) != cudaSuccess) return false;
        if (!launch_hc_down_act_quant_prefill_fp8_tc(
                lo_fp8[b], lo_sc[b], part[b], x_fp8[b], x_sc[b],
                next_hc_down_w, next_hc_down_sc, cnt, 8192u, 256u, 4u, pool.s_tc,
                kSplitK, kTcGemm, kTcPost)) {
            return false;
        }
        if (!launch_hc_up_post_prefill_fp8_tc_gs(
                lo_fp8[b], lo_sc[b], next_hc_up_w, next_hc_up_sc, x_fp8[b], x_sc[b],
                dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                nullptr, nullptr, tmp_bf[b], cnt, cnt_tp, 2048u, 256u, 4u, pool.s_tc,
                kTcGemm, kTcPost, true, true)) {
            return false;
        }
        if (cudaEventRecord(pool.ev_done[b], pool.s_tc) != cudaSuccess) return false;
    }

    if (cudaStreamWaitEvent(stream, pool.ev_done[(n_strips - 1u) & 1u], 0) != cudaSuccess) return false;
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
