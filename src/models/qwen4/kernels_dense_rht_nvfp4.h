#pragma once
/*
 * Sprint 32A-2: DENSEW4R1 (B16-RHT + H2-GPTQ NVFP4) Decode & 1-Term Prefill
 * CUDA Kernel Interfaces for Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a).
 *
 * Clean-room MIT implementation providing:
 *   1. Fast standalone B16-RHT activation transforms (FP32, BF16, FP16->FP32)
 *      matching moe_int3_rht_sign(col, rht_seed) + normalized 16-pt FWHT bit-for-bit.
 *   2. Ultra-high-BW SM121 256-bit LDG.256 NVFP4 Decode GEMV/GEMM (T = 1..32)
 *      for row-major UE4M3 block-16 scales across all 6 Qwen4 dense shapes,
 *      100% CUDA-Graph capture safe, zero spills, zero libcuda.so.
 *   3. Optional fused shared_gate + shared_up + SwiGLU -> B16-RHT16 decode kernel.
 *   4. Fused B16-RHT -> 1-Term NVFP4 Prefill Activation Quantizers (BF16 & FP32)
 *      producing exact sparkles::sm121::nvfp4_prefill::QuantizedAct1TermView
 *      directly consumable by launch_nvfp4_dense_prefill_1term (OMMA.SF.16864).
 *   5. Load-time row-major UE4M3 scale layout helpers (Swizzled128x4 & W_sf_T).
 */

#include "sidecar_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace qwen4 {

/* ============================================================================
 * 1. Fast Standalone B16-RHT Activation Rotation (T = 1..32 & arbitrary rows)
 *    Exact orthogonal transform: y = (1/4) * H_16 * diag(sign(k, seed)) * x.
 *    Safe for both out-of-place and in-place (d_out == d_in) operation.
 * ============================================================================ */

bool launch_rht16_f32_to_f32_rows(
    float*       d_out,
    const float* d_in,
    uint32_t     rows,
    uint32_t     K,
    uint32_t     rht_seed,
    cudaStream_t stream);

bool launch_rht16_bf16_to_bf16_rows(
    __nv_bfloat16*       d_out,
    const __nv_bfloat16* d_in,
    uint32_t             rows,
    uint32_t             K,
    uint32_t             rht_seed,
    cudaStream_t         stream);

bool launch_rht16_f16_to_f32_rows(
    float*        d_out,
    const __half* d_in,
    uint32_t      rows,
    uint32_t      K,
    uint32_t      rht_seed,
    cudaStream_t  stream);

/* ============================================================================
 * 2. High-Throughput SM121 Row-Major-Scale NVFP4 Decode GEMV/GEMM (T = 1..32)
 *    Computes d_out[T, N] (FP32) = d_x[T, K] @ (W[N, K])^T * global_scale
 *    where W is packed adjacent-nibble E2M1 [N, K/2] with row-major UE4M3
 *    block-16 scales [N, K/16].
 *    - d_splitk_part / d_splitk_flags are optional (same scratch sizing as
 *      eng->d_splitk_part [>= 32*16384 floats] & eng->d_splitk_flags [>= 128 u32]).
 *    - Self-clearing flags; 100% CUDA-Graph capture safe.
 * ============================================================================ */

bool launch_dense_nvfp4_decode_tc(
    float*         d_out,
    const uint8_t* w_data,
    const uint8_t* w_scale,
    float          global_scale,
    const float*   d_x,
    float*         d_splitk_part,
    uint32_t*      d_splitk_flags,
    uint32_t       T,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* Convenience overload taking DenseRhtWeightPtrs directly. */
inline bool launch_dense_nvfp4_decode_tc(
    float*                    d_out,
    const DenseRhtWeightPtrs& w,
    const float*              d_x,
    float*                    d_splitk_part,
    uint32_t*                 d_splitk_flags,
    uint32_t                  T,
    cudaStream_t              stream)
{
    if (!w.ready) return false;
    return launch_dense_nvfp4_decode_tc(
        d_out, w.w_data, w.w_scale, w.global_scale,
        d_x, d_splitk_part, d_splitk_flags, T, w.N, w.K, stream);
}

/* Fused Shared Expert Gate + Up + SwiGLU -> B16-RHT16 Decode (T = 1..32):
 *   d_mid_rot[T, N] = RHT16(silu(d_x_rot @ W_gate^T) * (d_x_rot @ W_up^T))
 * Eliminates 2 kernel launches + 2 intermediate DRAM round-trips for shared_mlp
 * (N = 512, K = 2048). Self-clearing Split-K, 100% CUDA-Graph safe. */
bool launch_dense_nvfp4_shared_gu_swiglu_rht16(
    float*         d_mid_rot,
    const uint8_t* w_gate_data,
    const uint8_t* w_gate_scale,
    float          gate_global_scale,
    const uint8_t* w_up_data,
    const uint8_t* w_up_scale,
    float          up_global_scale,
    const float*   d_x_rot,
    float*         d_splitk_part,
    uint32_t*      d_splitk_flags,
    uint32_t       T,
    uint32_t       N,
    uint32_t       K,
    uint32_t       rht_seed,
    cudaStream_t   stream);

/* ============================================================================
 * 3. Fused B16-RHT -> 1-Term NVFP4 Prefill Activation Quantizers (M = 1..4096+)
 *    Produces exact sparkles::sm121::nvfp4_prefill::QuantizedAct1TermView:
 *      - x_q_hi    : [M, K/2] packed E2M1 primary term (16B/256B aligned)
 *      - x_sf_1t_T : [K/128, M] transposed uint2 {hi0..3, hi4..7} (dense TMA)
 *      - x_scale2  : [M] per-token FP32 dynamic scale = tok_amax / (448 * 6)
 *      - x_sf_1t_rm: optional [M, K/128] row-major uint2
 *    Requires K % 128 == 0.
 * ============================================================================ */

bool launch_rht16_bf16_to_nvfp4_1term(
    const __nv_bfloat16* d_X,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    cudaStream_t         stream,
    uint2*               x_sf_1t_rm = nullptr);

bool launch_rht16_f32_to_nvfp4_1term(
    const float* d_X,
    uint8_t*     x_q_hi,
    uint2*       x_sf_1t_T,
    float*       x_scale2,
    uint32_t     M,
    uint32_t     K,
    uint32_t     rht_seed,
    cudaStream_t stream,
    uint2*       x_sf_1t_rm = nullptr);

/* Fused 1-pass FP16 -> B16-RHT -> 1-Term NVFP4 Prefill Activation Quantizer (QSA o_proj: K=4096).
 * Eliminates FP16->BF16 DRAM bounce; produces exact QuantizedAct1TermView. Requires K % 128 == 0. */
bool launch_rht16_f16_to_nvfp4_1term(
    const __half* d_X,
    uint8_t*      x_q_hi,
    uint2*        x_sf_1t_T,
    float*        x_scale2,
    uint32_t      M,
    uint32_t      K,
    uint32_t      rht_seed,
    cudaStream_t  stream,
    uint2*        x_sf_1t_rm = nullptr);

/* Fused 1-pass GDN Out-RMSNorm + Z-Gate + B16-RHT -> 1-Term NVFP4 Quantizer (Hv=32, Dl=128 -> K=4096)
 * for L2-resident 256-token strips (zero BF16 bounce, zero x_q_lo, half SF traffic, L2 discard). */
bool launch_gdn_out_norm_gate_rht16_nvfp4_1term_strip(
    bool          z_is_bf16,
    uint8_t*      x_q_hi,
    uint2*        x_sf_1t_T,
    float*        x_scale2,
    uint32_t      M_total,
    const __half* lin_o_strip,
    const void*   z_raw,
    const float*  z_w_scales,
    const float*  z_x_scales,
    const float*  norm_w,
    uint32_t      dst_t0,
    uint32_t      st_T,
    float         eps,
    uint32_t      rht_seed,
    cudaStream_t  stream);

/* Fused 1-pass GDN Out-RMSNorm + Z-Gate + B16-RHT -> 1-Term NVFP4 Quantizer for full-chunk lin_o. */
bool launch_gdn_out_norm_gate_rht16_nvfp4_1term(
    bool         z_is_bf16,
    bool         o_is_f16,
    uint8_t*     x_q_hi,
    uint2*       x_sf_1t_T,
    float*       x_scale2,
    uint32_t     M_total,
    const void*  lin_o,
    const void*  z_raw,
    const float* z_w_scales,
    const float* z_x_scales,
    const float* norm_w,
    uint32_t     T,
    float        eps,
    uint32_t     rht_seed,
    cudaStream_t stream);

/* Fused 1-pass BF16 SwiGLU(gate, up) + B16-RHT -> 1-Term NVFP4 Quantizer (shared_down: K=512).
 * Discards dead L2 lines of d_gate_bf16 & d_up_bf16. Requires K % 128 == 0. */
bool launch_swiglu_rht16_nvfp4_1term_bf16(
    const __nv_bfloat16* d_gate_bf16,
    const __nv_bfloat16* d_up_bf16,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    cudaStream_t         stream,
    bool                 discard_inputs_l2 = true);

/* ============================================================================
 * 4. Load-Time Scale Conversion & 1-Term OMMA.SF Dense Prefill Wrappers
 * ============================================================================ */

/* Convert row-major UE4M3 block-16 scales [N, K/16] -> Q4GB10 / cuBLASLt
 * Swizzled128x4 layout [align(N, 128), align(K, 64)/16]. */
bool launch_swizzle_nvfp4_scales_rm_to_128x4(
    const uint8_t* d_rm_scales,
    uint8_t*       d_swizzled_scales,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* Pre-transpose row-major UE4M3 block-16 scales [N, K/16] -> coalesced
 * W_sf_T [K/128, N] (uint2) directly consumable as pretransposed_wsf_T by
 * sparkles::sm121::nvfp4_prefill::launch_nvfp4_dense_prefill_1term. */
bool launch_transpose_nvfp4_scales_rm_to_wsf_T(
    const uint8_t* d_rm_scales,
    uint2*         d_wsf_T,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* Exact byte requirement for W_sf_T [K/128, N] (uint2). */
size_t dense_rht_nvfp4_wsf_T_bytes(uint32_t N, uint32_t K);

/* Non-template wrapper around sm121_nvfp4_prefill::launch_nvfp4_dense_prefill_1term
 * consuming pre-quantized rotated 1-term activation + DENSEW4R1 weights (row-major
 * scales or pre-transposed w_sf_T). Outputs BF16 d_Y_bf16 [M, N]. */
bool launch_dense_rht_nvfp4_prefill_1term_prequant(
    const uint8_t* d_x_q_hi,
    const uint2*   d_x_sf_1t_T,
    const float*   d_x_scale2,
    const uint8_t* d_w_data,
    const uint8_t* d_w_scale_rm,
    const uint2*   d_pretransposed_wsf_T,
    float          global_scale,
    __nv_bfloat16* d_Y_bf16,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    uint2*         d_wsf_T_scratch,
    uint32_t*      d_bm_done,
    bool           discard_x_l2,
    uint32_t       force_bn,
    cudaStream_t   stream);

} /* namespace qwen4 */
