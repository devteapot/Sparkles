#pragma once
/*
 * Inkling-2-Mini SM121 device helpers built on top of src/core/sm121_primitives.cuh.
 */

#include "core/sm121_primitives.cuh"
#include "inkling2_config.h"

namespace sparkles {
namespace ink2 {

using namespace sparkles::sm121;

/* Decode MXFP8 UE8M0 scale byte: 2^(scale - 127).
 * Note: scale == 0 -> 2^-127 (subnormal/tiny); scale == 255 -> NaN in IEEE, clamp safely. */
__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    if (s == 0u) return 5.877471754111438e-39f; /* 2^-127 */
    if (s == 255u) return 0.0f;
    return __uint_as_float((uint32_t)s << 23);
}

__device__ __forceinline__ float dev_softcap(float x, float cap) {
    return tanhf(x / cap) * cap;
}

/* Inkling-2-Mini Softcapped SwiGLU:
 *   (4 * tanh(g / 4)) * sigmoid(g) * (25 * tanh(u / 25))
 * Note: sigmoid sees RAW gate g! */
__device__ __forceinline__ float dev_softcapped_swiglu(float g, float u) {
    return dev_softcap(g, INK2_GATE_SOFTCAP) * dev_sigmoid(g) * dev_softcap(u, INK2_UP_SOFTCAP);
}

/* Full-attention logarithmic position scaling:
 *   tau(pos) = 1.0 + 0.1 * log(max((pos + 1) / 8192.0, 1.0)) */
__device__ __forceinline__ float dev_log_scale(uint32_t pos) {
    const float ratio = ((float)(pos + 1u)) / INK2_LOG_SCALE_FLOOR;
    return (ratio > 1.0f) ? (1.0f + INK2_LOG_SCALE_ALPHA * logf(ratio)) : 1.0f;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

} /* namespace ink2 */
} /* namespace sparkles */
