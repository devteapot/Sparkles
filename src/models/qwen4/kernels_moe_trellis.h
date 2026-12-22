#pragma once
/*
 * Clean-Room MIT SM121 CUDA Launcher Declarations for 16x16 Trellis MoE Decode
 * ("MOETRL1") in Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Ergonomically mirrors the MOEI3 launcher contract so Track 36E can wire
 * trellis MoE into qwen4_engine.cu cleanly without touching sidecar_format.h:
 *   1. launch_had128_sign_f32_to_f16:
 *        Shared per-layer hidden-side rotation x_rot = H128(x * signs_in) -> FP16.
 *        Executed ONCE per layer for T tokens (reused across all NS active experts!).
 *   2. launch_moe_trellis_pack_active_experts:
 *        Packs [T * NS] selected experts into active CSR (active_exp/off/flats/n_active).
 *   3. launch_moe_trellis_gate_up_t1 / launch_moe_trellis_gate_up_batch:
 *        Computes rotated Gate/Up outputs into d_gu_rot [T * NS, 2, I] FP32.
 *   4. launch_moe_trellis_swiglu_had128:
 *        Fused epilogue: g = H128(g_rot) * svh_g, u = H128(u_rot) * svh_u,
 *        m = silu(g) * u. Writes d_mid (FP32, optional) AND if d_down_suh != nullptr
 *        writes d_mid_rot_f16 = H128(m * d_down_suh[e]) directly for trellis down!
 *   5. launch_moe_trellis_down_t1 / launch_moe_trellis_down_batch:
 *        Computes router-weighted rotated Down outputs (T=1 fuses NS reduction directly
 *        into d_y_rot [H]; T=2..64 writes d_part [T * NS, H] FP32).
 *   6. launch_moe_trellis_reduce_had128_hc:
 *        Fused final reduction + ONCE-per-token inverse H128 * signs_out + shared expert
 *        + Hyper-Connections (HC) stream injection!
 */

#include "trellis_format.h"

namespace qwen4 {

/* 1. Shared per-layer hidden-side rotation: d_x_rot_f16[t] = FP16(H128(d_x_f32[t] * signs(seed))). */
bool launch_had128_sign_f32_to_f16(
    __half* d_x_rot_f16,
    const float* d_x_f32,
    uint32_t T,
    uint32_t H,
    uint32_t sign_seed,
    cudaStream_t stream);

/* 2. Active-expert CSR packing for batched decode (T in 1..64, NE <= 256, NS <= 16). */
bool launch_moe_trellis_pack_active_experts(
    int32_t* d_active_exp,
    uint32_t* d_active_off,
    uint32_t* d_active_flats,
    uint32_t* d_n_active,
    const int32_t* d_selected,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    cudaStream_t stream);

/* 3a. Direct T=1 16x16 Trellis Gate/Up projection -> d_gu_rot [NS, 2, I] FP32. */
bool launch_moe_trellis_gate_up_t1(
    float* d_gu_rot,
    const __half* d_x_rot_f16,
    const int32_t* d_selected,
    const MoeTrellisGuLayerPtrs& weights,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream);

/* 3b. Batched T=1..64 16x16 Trellis Gate/Up projection -> d_gu_rot [T * NS, 2, I] FP32. */
bool launch_moe_trellis_gate_up_batch(
    float* d_gu_rot,
    const __half* d_x_rot_f16,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const MoeTrellisGuLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream);

/* 4. Fused intermediate H128 + svh + SwiGLU (+ optional forward H128 * suh_down -> FP16).
 *    d_mid (FP32 [T*NS, I]) may be nullptr if only d_mid_rot_f16 is needed.
 *    d_mid_rot_f16 (FP16 [T*NS, I]) and d_down_suh ([E, I]) may be nullptr if down is not trellis. */
bool launch_moe_trellis_swiglu_had128(
    float* d_mid,
    __half* d_mid_rot_f16,
    const float* d_gu_rot,
    const int32_t* d_selected,
    const __half* d_g_svh,
    const __half* d_u_svh,
    const __half* d_down_suh,
    uint32_t total_slots,
    uint32_t I,
    cudaStream_t stream);

/* 5a. Direct T=1 16x16 Trellis Down + fused NS reduction in rotated domain -> d_y_rot [H] FP32. */
bool launch_moe_trellis_down_t1(
    float* d_y_rot,
    const __half* d_mid_rot_f16,
    const int32_t* d_selected,
    const float* d_router_w,
    const MoeTrellisDownLayerPtrs& weights,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    cudaStream_t stream);

/* 5b. Batched T=1..64 16x16 Trellis Down -> d_part [T * NS, H] FP32 (router-weighted, rotated). */
bool launch_moe_trellis_down_batch(
    float* d_part,
    const __half* d_mid_rot_f16,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const float* d_router_w,
    const MoeTrellisDownLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    cudaStream_t stream);

/* 6. Fused reduction (if NS_reduce > 1, sums d_part [T*NS, H]; if NS_reduce == 1, reads d_y_rot [T, H])
 *    + ONCE-per-token inverse H128 * signs_out + shared expert + HC stream inject!
 *    If d_router_w != nullptr and NS_reduce > 1, multiplies d_part by d_router_w;
 *    pass nullptr if router_w was already folded into d_part/d_y_rot. */
bool launch_moe_trellis_reduce_had128_hc(
    float* d_out,
    const float* d_part_or_yrot,
    const float* d_router_w,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj_logits,
    uint32_t T,
    uint32_t NS_reduce,
    uint32_t H,
    uint32_t hc,
    uint32_t sign_seed_out,
    cudaStream_t stream);

} /* namespace qwen4 */
