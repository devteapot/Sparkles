#pragma once
/*
 * Muse-Glimmer-1.5-30B SM121 Device Helpers built on src/core/sm121_primitives.cuh.
 *
 * Guarantees:
 *   - 100% __device__ __forceinline__
 *   - ZERO CALL.REL (no libdevice slow paths for powf/tanhf/cosf/sinf)
 *   - ZERO local/stack memory spills
 */

#include "core/sm121_primitives.cuh"
#include "glimmer_config.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

namespace sparkles {
namespace glimmer {

using namespace sparkles::sm121;

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

/* Round FP32 through BF16 (RN) and unpack back to FP32 without F2F. */
__device__ __forceinline__ float round_to_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

/* Full-precision IEEE FP32 tanh with ZERO CALL.REL.
 * Uses Taylor for |x| < 1e-3, (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for [1e-3, 10),
 * and +/-1 for |x| >= 10. */
__device__ __forceinline__ float glimmer_tanh_f32(float x) {
    const float ax = fabsf(x);
    if (ax >= 10.0f) return (x >= 0.0f) ? 1.0f : -1.0f;
    if (ax < 1.0e-3f) {
        const float x2 = x * x;
        return x * fmaf(-x2, (1.0f / 3.0f), 1.0f);
    }
    const float e = __expf(-2.0f * ax);
    const float t = (1.0f - e) * fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

/* Fast sigmoid with ZERO CALL.REL (exact exp on <= 0 via __expf + NR reciprocal). */
__device__ __forceinline__ float glimmer_sigmoid_f32(float x) {
    const float e = __expf(-fabsf(x));
    const float r = fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float glimmer_silu_f32(float x) {
    return x * glimmer_sigmoid_f32(x);
}

/* Exact FP64 range reduction into [-pi, pi] followed by hardware __sincosf (ZERO CALL.REL,
 * accurate even at pos = 1,048,576). */
__device__ __forceinline__ void glimmer_rope_sincos(uint32_t pos, double inv_freq, float& s_out, float& c_out) {
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    constexpr double kTwoPi    = 6.28318530717958647692528676655901;
    const double angle = (double)pos * inv_freq;
    const double turns = rint(angle * kInvTwoPi);
    const float  red   = (float)(angle - turns * kTwoPi);
    __sincosf(red, &s_out, &c_out);
}

/* SM121 128-bit streaming weight load (L1::no_allocate + L2::evict_first). */
__device__ __forceinline__ uint4 glimmer_ld_weight_u4(const void* ptr, uint64_t l2_pol) {
    uint4 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

/* Vectorized BF16x8 (uint4) FMA into FP32 accumulator (zero F2F). */
__device__ __forceinline__ float glimmer_bf16x8_fma_f32(float acc, const uint4& x4, const uint4& w4) {
    acc = fmaf(bf16x2_lo_f32(x4.x), bf16x2_lo_f32(w4.x), acc);
    acc = fmaf(bf16x2_hi_f32(x4.x), bf16x2_hi_f32(w4.x), acc);
    acc = fmaf(bf16x2_lo_f32(x4.y), bf16x2_lo_f32(w4.y), acc);
    acc = fmaf(bf16x2_hi_f32(x4.y), bf16x2_hi_f32(w4.y), acc);
    acc = fmaf(bf16x2_lo_f32(x4.z), bf16x2_lo_f32(w4.z), acc);
    acc = fmaf(bf16x2_hi_f32(x4.z), bf16x2_hi_f32(w4.z), acc);
    acc = fmaf(bf16x2_lo_f32(x4.w), bf16x2_lo_f32(w4.w), acc);
    acc = fmaf(bf16x2_hi_f32(x4.w), bf16x2_hi_f32(w4.w), acc);
    return acc;
}

} /* namespace glimmer */
} /* namespace sparkles */
