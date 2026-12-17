#pragma once
/*
 * Mistral 5 (Nano & Flash — NemotronShortcut) SM121 Device Helpers
 * built on top of src/core/sm121_primitives.cuh.
 */

#include "core/sm121_primitives.cuh"
#include "m5_config.h"

namespace sparkles {
namespace m5 {

using namespace sparkles::sm121;

/* Decode MXFP8 / MXFP4 UE8M0 scale byte: 2^(s - 127).
 * s == 0 -> 2^-127 (subnormal/tiny); s == 255 -> NaN in IEEE, clamp safely to 0. */
__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    if (s == 0u)   return 5.877471754111438e-39f;
    if (s == 255u) return 0.0f;
    return __uint_as_float((uint32_t)s << 23);
}

/* Encode positive FP32 block scale to UE8M0 (round-up ceiling power-of-2, matching Triton mxfp8). */
__device__ __forceinline__ uint8_t f32_to_ue8m0_ceil(float scale) {
    if (!(scale > 0.0f)) return 0u;
    float e = ceilf(log2f(fmaxf(scale, 1.1754943508222875e-38f))) + 127.0f;
    e = fminf(fmaxf(e, 0.0f), 254.0f);
    return (uint8_t)(int)e;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

/* Mistral 5 Clamped Squared-ReLU:
 *   if clamp > 0: y = relu(clamp * tanh(x / clamp))^2
 *   else:         y = relu(x)^2
 * Matches NemotronShortcutClampedActivation & mistral/model/ffn_activations.py:squared_relu. */
__device__ __forceinline__ float dev_clamped_relu2(float x, float clamp_val) {
    float v = x;
    if (clamp_val > 0.0f) {
        v = clamp_val * tanhf(x * fast_rcp_f32(clamp_val));
        /* Match BF16 intermediate rounding from vLLM NemotronShortcutClampedActivation */
        v = __bfloat162float(__float2bfloat16_rn(v));
    }
    v = fmaxf(v, 0.0f);
    return v * v;
}

/* Wide Residual read factor: c_k = sigmoid(read_logit_k) */
__device__ __forceinline__ float wide_read_factor(float read_logit) {
    return fast_sigmoid_f32(read_logit);
}

/* Wide Residual write factor: w_k = 2 * sigmoid(write_logit_k) */
__device__ __forceinline__ float wide_write_factor(float write_logit) {
    return 2.0f * fast_sigmoid_f32(write_logit);
}

/* Wide Residual retention discount: gamma_k = 1 - max_forget * sigmoid(-retention_logit_k) */
__device__ __forceinline__ float wide_retention_factor(float retention_logit, float max_forget) {
    return 1.0f - max_forget * fast_sigmoid_f32(-retention_logit);
}

/* Portable hardware E4M3 FP8 -> FP32 (works on CUDA 13.0-13.5 and sm_100a/sm_103a/sm_120a/sm_121a). */
__device__ __forceinline__ float m5_e4m3_to_f32(uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(hr));
}

/* Unpack 2 E2M1 FP4 nibbles from one packed uint8 byte -> float2 (lo, hi).
 * Uses Blackwell hardware cvt.rn.f16x2.e2m1x2 (PTX 8.7+, CUDA 13.0-13.5, sm_100a/103a/120a/121a). */
__device__ __forceinline__ float2 m5_fp4x2_to_f32x2(uint8_t packed) {
    const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)packed, __NV_E2M1);
    return __half22float2(__half2(h2));
}

/* Encode one float value in [-6, 6] to 4-bit E2M1 nibble (nearest-even). */
__device__ __forceinline__ uint8_t m5_f32_to_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if      (a < 0.25f) mag = 0u; /* 0.0 */
    else if (a < 0.75f) mag = 1u; /* 0.5 */
    else if (a < 1.25f) mag = 2u; /* 1.0 */
    else if (a < 1.75f) mag = 3u; /* 1.5 */
    else if (a < 2.50f) mag = 4u; /* 2.0 */
    else if (a < 3.50f) mag = 5u; /* 3.0 */
    else if (a < 5.00f) mag = 6u; /* 4.0 */
    else                mag = 7u; /* 6.0 */
    return (uint8_t)(sign | mag);
}

} /* namespace m5 */
} /* namespace sparkles */
