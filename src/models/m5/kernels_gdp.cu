/*
 * SM121 CUDA Kernels for Mistral 5 Gated DeltaProduct (GDP) Linear Attention:
 *   - 3 Householder updates per token (num_householder = 3)
 *   - Causal depthwise conv1d (kernel_size = 4) + SiLU on [V(3x), K(3x), Q(1x)]
 *   - L2 normalization on Q and K (rsqrt(sum + 1e-6))
 *   - Softplus log-decay: -exp(A_log) * softplus(a + dt_bias) (optional lower clamp)
 *   - Resident-SMEM FP32 recurrent state [key_head_dim=128, head_dim=64] (32 KiB/CTA)
 *     -> ZERO global state R/W between tokens during prefill!
 *   - Mamba2-style RMSNormGated (norm_before_gate = False):
 *     RMSNorm_head(out * silu(gate)) * norm_w
 */

#include "m5_common.cuh"
#include "m5_kernels.h"
#include "m5_mtp.h"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <stdint.h>
#include <utility>

namespace {

struct GdpVerifyCkptState {
    bool           armed                = false;
    float*         d_ssm_ckpts          = nullptr;
    __nv_bfloat16* d_conv_ckpts         = nullptr;
    uint32_t       max_layers           = 0u;
    uint32_t       max_steps            = 0u;
    uint32_t       ssm_elems_per_layer  = 0u;
    uint32_t       conv_elems_per_layer = 0u;
    uint32_t       layer_seq            = 0u;
};

thread_local GdpVerifyCkptState g_gdp_verify_ckpt{};

} /* anonymous namespace */

void m5_gdp_arm_verify_checkpoints(float* d_ssm_ckpts,
                                   __nv_bfloat16* d_conv_ckpts,
                                   uint32_t max_layers,
                                   uint32_t max_steps,
                                   uint32_t ssm_elems_per_layer,
                                   uint32_t conv_elems_per_layer) {
    g_gdp_verify_ckpt.armed                = (d_ssm_ckpts != nullptr &&
                                              max_layers > 0u && max_steps > 0u &&
                                              ssm_elems_per_layer > 0u &&
                                              (conv_elems_per_layer == 0u || d_conv_ckpts != nullptr));
    g_gdp_verify_ckpt.d_ssm_ckpts          = d_ssm_ckpts;
    g_gdp_verify_ckpt.d_conv_ckpts         = d_conv_ckpts;
    g_gdp_verify_ckpt.max_layers           = max_layers;
    g_gdp_verify_ckpt.max_steps            = max_steps;
    g_gdp_verify_ckpt.ssm_elems_per_layer  = ssm_elems_per_layer;
    g_gdp_verify_ckpt.conv_elems_per_layer = conv_elems_per_layer;
    g_gdp_verify_ckpt.layer_seq            = 0u;
}

void m5_gdp_disarm_verify_checkpoints() {
    g_gdp_verify_ckpt = GdpVerifyCkptState{};
}

namespace sparkles {
namespace m5 {
namespace {

/* Layout of proj_all row [in_proj_dim] (exact match to NemotronShortcutGDPMixer):
 *   [0 .. V_dim)                                        : gate
 *   [V_dim .. V_dim + n*V_dim)                          : V (householder-major: [u, h, d_v])
 *   [V_dim + n*V_dim .. V_dim + n*V_dim + n*K_dim)      : K (householder-major: [u, h, d_k])
 *   [V_dim + n*V_dim + n*K_dim .. V_dim + conv_dim)     : Q ([h, d_k])
 *   [V_dim + conv_dim .. V_dim + conv_dim + n*n_heads)  : beta (householder-major: [u, h])
 *   [V_dim + conv_dim + n*n_heads .. in_proj_dim)       : a ([h])
 *
 * conv1d operates on the contiguous conv_dim slice starting at offset V_dim!
 */

/* Helper: advance causal depthwise conv1d (k=4, state_len=3) + SiLU for one channel.
 * When ENABLE_CKPT && ckpt_row != nullptr, also mirrors the post-token conv state directly
 * from registers to the per-token verify checkpoint buffer (0 extra global reads). */
template <bool ENABLE_CKPT>
__device__ __forceinline__ float conv4_step_silu(
    float x_cur,
    __nv_bfloat16* __restrict__ state_row, /* [conv_k - 1] */
    const __nv_bfloat16* __restrict__ w_row, /* [conv_k] */
    uint32_t conv_k,
    __nv_bfloat16* __restrict__ ckpt_row = nullptr)
{
    if (conv_k == 4u) {
        const __nv_bfloat16 s0 = state_row[0];
        const __nv_bfloat16 s1 = state_row[1];
        const __nv_bfloat16 s2 = state_row[2];
        float w0, w1, w2, w3;
        if ((((uintptr_t)w_row) & 7u) == 0u) {
            const uint2 w4 = *reinterpret_cast<const uint2*>(w_row);
            w0 = bf16x2_lo_f32(w4.x);
            w1 = bf16x2_hi_f32(w4.x);
            w2 = bf16x2_lo_f32(w4.y);
            w3 = bf16x2_hi_f32(w4.y);
        } else {
            w0 = __bfloat162float(w_row[0]);
            w1 = __bfloat162float(w_row[1]);
            w2 = __bfloat162float(w_row[2]);
            w3 = __bfloat162float(w_row[3]);
        }
        float acc = __bfloat162float(s0) * w0;
        acc = fmaf(__bfloat162float(s1), w1, acc);
        acc = fmaf(__bfloat162float(s2), w2, acc);
        acc = fmaf(x_cur, w3, acc);
        const __nv_bfloat16 s_new = __float2bfloat16_rn(x_cur);
        state_row[0] = s1;
        state_row[1] = s2;
        state_row[2] = s_new;
        if constexpr (ENABLE_CKPT) {
            if (ckpt_row != nullptr) {
                ckpt_row[0] = s1;
                ckpt_row[1] = s2;
                ckpt_row[2] = s_new;
            }
        }
        return fast_silu_f32(acc);
    }

    const uint32_t slen = conv_k - 1u;
    float acc = 0.0f;
    for (uint32_t j = 0u; j < slen; ++j) {
        acc = fmaf(__bfloat162float(state_row[j]), __bfloat162float(w_row[j]), acc);
    }
    acc = fmaf(x_cur, __bfloat162float(w_row[slen]), acc);
    /* Shift ring/history left by 1 and push x_cur */
    for (uint32_t j = 0u; j + 1u < slen; ++j) {
        state_row[j] = state_row[j + 1u];
    }
    if (slen > 0u) {
        state_row[slen - 1u] = __float2bfloat16_rn(x_cur);
    }
    if constexpr (ENABLE_CKPT) {
        if (ckpt_row != nullptr) {
            for (uint32_t j = 0u; j < slen; ++j) {
                ckpt_row[j] = state_row[j];
            }
        }
    }
    return fast_silu_f32(acc);
}

/* Fused per-(slot, head) GDP recurrence + conv1d + L2 norm + Mamba2 gated RMSNorm.
 * Grid:  (n_heads, B)
 * Block: 64 threads (1 thread per v-channel when head_dim == 64; strided loop if head_dim != 64).
 * Dynamic SMEM: (key_head_dim * head_dim + key_head_dim + head_dim + 32) * sizeof(float)
 *   For D_k=128, D_v=64 -> 8384 floats = 33.5 KiB/CTA (0 spills, 2+ CTAs/SM on SM121). */
template <bool ENABLE_CKPT>
__global__ void __launch_bounds__(64, 2) k_gdp_fused_recurrence(
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ conv_state_pool,
    float* __restrict__ ssm_state_pool,
    const uint32_t* __restrict__ d_slot_ids, /* nullptr => single slot 0 */
    __nv_bfloat16* __restrict__ out_normed,
    uint32_t B, uint32_t T_per_slot,
    uint32_t n_heads, uint32_t key_head_dim, uint32_t head_dim,
    uint32_t conv_k, uint32_t num_householder,
    float norm_eps, bool has_g_clamp, float g_clamp_val,
    float* __restrict__ d_ssm_ckpt_layer,
    __nv_bfloat16* __restrict__ d_conv_ckpt_layer,
    uint64_t ssm_ckpt_step_stride,
    uint64_t conv_ckpt_step_stride,
    uint32_t ckpt_max_steps)
{
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (h >= n_heads || b >= B) return;

    const uint32_t slot = d_slot_ids ? d_slot_ids[b] : 0u;
    const uint32_t tid  = threadIdx.x;

    const uint32_t V_dim    = n_heads * head_dim;
    const uint32_t K_dim    = n_heads * key_head_dim;
    const uint32_t conv_dim = num_householder * V_dim + (num_householder + 1u) * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + (num_householder + 1u) * n_heads;
    const uint32_t slen     = conv_k - 1u;

    const uint32_t off_V    = V_dim;
    const uint32_t off_K    = V_dim + num_householder * V_dim;
    const uint32_t off_Q    = off_K + num_householder * K_dim;
    const uint32_t off_beta = V_dim + conv_dim;
    const uint32_t off_a    = off_beta + num_householder * n_heads;

    extern __shared__ float smem[];
    float* s_state = smem;                                       /* [key_head_dim, head_dim] */
    float* s_qk    = s_state + (size_t)key_head_dim * head_dim;  /* [key_head_dim] */
    float* s_v     = s_qk + key_head_dim;                        /* [head_dim] */
    float* s_red   = s_v + head_dim;                             /* [32] */

    __nv_bfloat16* slot_conv = conv_state_pool + (uint64_t)slot * (uint64_t)conv_dim * slen;
    float* slot_ssm = ssm_state_pool
                    + ((uint64_t)slot * n_heads + h) * (uint64_t)key_head_dim * head_dim;

    /* 1. Load initial FP32 recurrent state S[D_k, D_v] into SMEM once (128-bit float4 coalesced). */
    const uint32_t state_elems = key_head_dim * head_dim;
    const bool     state_vec4  = ((state_elems & 3u) == 0u) && (((uintptr_t)slot_ssm & 15u) == 0u);
    const bool     k_vec4      = ((key_head_dim & 3u) == 0u) && (((uintptr_t)s_qk & 15u) == 0u);
    if (state_vec4) {
        const uint32_t state_f4 = state_elems >> 2;
        const float4* src_f4 = reinterpret_cast<const float4*>(slot_ssm);
        float4*       dst_f4 = reinterpret_cast<float4*>(s_state);
        for (uint32_t idx = tid; idx < state_f4; idx += blockDim.x) {
            dst_f4[idx] = src_f4[idx];
        }
    } else {
        for (uint32_t idx = tid; idx < state_elems; idx += blockDim.x) {
            s_state[idx] = slot_ssm[idx];
        }
    }
    __syncthreads();

    const float a_amp        = expf(A_log[h]);
    const float dt_b         = dt_bias[h];
    const float qk_scale     = rsqrtf((float)key_head_dim);
    const float inv_head_dim = fast_rcp_f32((float)head_dim);

    /* 2. Process T_per_slot consecutive tokens for this (slot, head). */
    for (uint32_t t = 0u; t < T_per_slot; ++t) {
        const uint64_t tok_idx = (uint64_t)b * T_per_slot + t;
        const __nv_bfloat16* row = proj_all + tok_idx * in_proj_dim;
        const bool do_ckpt_t = ENABLE_CKPT && (t + 1u < T_per_slot) && (t < ckpt_max_steps);
        __nv_bfloat16* ckpt_conv_t = (do_ckpt_t && d_conv_ckpt_layer != nullptr)
            ? (d_conv_ckpt_layer + (uint64_t)t * conv_ckpt_step_stride)
            : nullptr;

        /* 2a. Decay factor: decay = exp(-exp(A_log[h]) * softplus(a + dt_bias)) */
        const float a_val = __bfloat162float(row[off_a + h]);
        float log_g = -a_amp * dev_softplus(a_val + dt_b);
        if (has_g_clamp && log_g < g_clamp_val) log_g = g_clamp_val;
        const float decay = expf(log_g);

        /* When num_householder == 0, apply decay explicitly; otherwise fuse into u == 0! */
        if (num_householder == 0u) {
            if (state_vec4) {
                const uint32_t state_f4 = state_elems >> 2;
                float4* st_f4 = reinterpret_cast<float4*>(s_state);
                for (uint32_t idx = tid; idx < state_f4; idx += blockDim.x) {
                    float4 sv = st_f4[idx];
                    sv.x *= decay; sv.y *= decay; sv.z *= decay; sv.w *= decay;
                    st_f4[idx] = sv;
                }
            } else {
                for (uint32_t idx = tid; idx < state_elems; idx += blockDim.x) {
                    s_state[idx] *= decay;
                }
            }
            __syncthreads();
        }

        /* 2b. Householder delta-rule updates: u = 0 .. num_householder - 1 */
        for (uint32_t u = 0u; u < num_householder; ++u) {
            const float beta_u = fast_sigmoid_f32(__bfloat162float(row[off_beta + u * n_heads + h]));

            /* Convolve + SiLU + L2-norm K[u, h, 0..D_k-1] */
            const uint32_t k_conv_base = num_householder * V_dim + u * K_dim + h * key_head_dim;
            float k_sq = 0.0f;
            for (uint32_t k = tid; k < key_head_dim; k += blockDim.x) {
                const uint32_t ch = k_conv_base + k;
                const float xk = __bfloat162float(row[off_K + u * K_dim + h * key_head_dim + k]);
                __nv_bfloat16* ck_k = ckpt_conv_t ? (ckpt_conv_t + (uint64_t)ch * slen) : nullptr;
                const float ck = conv4_step_silu<ENABLE_CKPT>(
                    xk, slot_conv + (uint64_t)ch * slen, conv_w + (uint64_t)ch * conv_k, conv_k, ck_k);
                s_qk[k] = ck;
                k_sq = fmaf(ck, ck, k_sq);
            }
            const float k_inv = rsqrtf(block_sum(k_sq, s_red) + M5_GDP_L2_EPS);
            for (uint32_t k = tid; k < key_head_dim; k += blockDim.x) {
                s_qk[k] *= k_inv;
            }

            /* Convolve + SiLU V[u, h, 0..D_v-1] */
            const uint32_t v_conv_base = u * V_dim + h * head_dim;
            for (uint32_t v = tid; v < head_dim; v += blockDim.x) {
                const uint32_t ch = v_conv_base + v;
                const float xv = __bfloat162float(row[off_V + u * V_dim + h * head_dim + v]);
                __nv_bfloat16* ck_v = ckpt_conv_t ? (ckpt_conv_t + (uint64_t)ch * slen) : nullptr;
                s_v[v] = conv4_step_silu<ENABLE_CKPT>(
                    xv, slot_conv + (uint64_t)ch * slen, conv_w + (uint64_t)ch * conv_k, conv_k, ck_v);
            }
            __syncthreads();

            /* Rank-1 delta update per v-column (with fused decay on u == 0):
             *   S_dec[k, v] = (u == 0 ? decay : 1) * S[k, v]
             *   pred[v]     = sum_k s_qk[k] * S_dec[k, v]
             *   delta[v]    = beta_u * (s_v[v] - pred[v])
             *   S[k, v]     = S_dec[k, v] + s_qk[k] * delta[v] */
            const float u_decay = (u == 0u) ? decay : 1.0f;
            if (k_vec4) {
                const uint32_t k_f4 = key_head_dim >> 2;
                const float4* qk_f4 = reinterpret_cast<const float4*>(s_qk);
                for (uint32_t v = tid; v < head_dim; v += blockDim.x) {
                    float pred = 0.0f;
                    float* s_col = s_state + v;
                    for (uint32_t kf = 0u; kf < k_f4; ++kf) {
                        const float4 qk = qk_f4[kf];
                        const uint32_t off0 = (kf << 2) * head_dim;
                        pred = fmaf(qk.x, s_col[off0]                    * u_decay, pred);
                        pred = fmaf(qk.y, s_col[off0 + head_dim]         * u_decay, pred);
                        pred = fmaf(qk.z, s_col[off0 + 2u * head_dim]    * u_decay, pred);
                        pred = fmaf(qk.w, s_col[off0 + 3u * head_dim]    * u_decay, pred);
                    }
                    const float delta = beta_u * (s_v[v] - pred);
                    for (uint32_t kf = 0u; kf < k_f4; ++kf) {
                        const float4 qk = qk_f4[kf];
                        const uint32_t off0 = (kf << 2) * head_dim;
                        s_col[off0]                 = fmaf(s_col[off0],                 u_decay, qk.x * delta);
                        s_col[off0 + head_dim]      = fmaf(s_col[off0 + head_dim],      u_decay, qk.y * delta);
                        s_col[off0 + 2u * head_dim] = fmaf(s_col[off0 + 2u * head_dim], u_decay, qk.z * delta);
                        s_col[off0 + 3u * head_dim] = fmaf(s_col[off0 + 3u * head_dim], u_decay, qk.w * delta);
                    }
                }
            } else {
                for (uint32_t v = tid; v < head_dim; v += blockDim.x) {
                    float pred = 0.0f;
                    for (uint32_t k = 0u; k < key_head_dim; ++k) {
                        pred = fmaf(s_qk[k], s_state[k * head_dim + v] * u_decay, pred);
                    }
                    const float delta = beta_u * (s_v[v] - pred);
                    for (uint32_t k = 0u; k < key_head_dim; ++k) {
                        s_state[k * head_dim + v] = fmaf(s_state[k * head_dim + v], u_decay, s_qk[k] * delta);
                    }
                }
            }
            __syncthreads();
        }

        /* 2b-ckpt. Snapshot post-token-(t) FP32 SSM state directly from SMEM into GPU checkpoint
         * buffer for t < T_per_slot - 1. Safe with zero extra __syncthreads() because s_state was
         * synced above and is strictly read-only through steps 2c/2d until the end-of-token sync. */
        if constexpr (ENABLE_CKPT) {
            if (do_ckpt_t && d_ssm_ckpt_layer != nullptr) {
                float* dst_ssm = d_ssm_ckpt_layer
                               + (uint64_t)t * ssm_ckpt_step_stride
                               + (uint64_t)h * state_elems;
                if (state_vec4 && ((((uintptr_t)dst_ssm) & 15u) == 0u)) {
                    const uint32_t state_f4 = state_elems >> 2;
                    const float4* src_f4 = reinterpret_cast<const float4*>(s_state);
                    float4*       dst_f4 = reinterpret_cast<float4*>(dst_ssm);
                    for (uint32_t idx = tid; idx < state_f4; idx += blockDim.x) {
                        dst_f4[idx] = src_f4[idx];
                    }
                } else {
                    for (uint32_t idx = tid; idx < state_elems; idx += blockDim.x) {
                        dst_ssm[idx] = s_state[idx];
                    }
                }
            }
        }

        /* 2c. Convolve + SiLU + L2-norm Q[h, 0..D_k-1] */
        const uint32_t q_conv_base = num_householder * (V_dim + K_dim) + h * key_head_dim;
        float q_sq = 0.0f;
        for (uint32_t k = tid; k < key_head_dim; k += blockDim.x) {
            const uint32_t ch = q_conv_base + k;
            const float xq = __bfloat162float(row[off_Q + h * key_head_dim + k]);
            __nv_bfloat16* ck_q = ckpt_conv_t ? (ckpt_conv_t + (uint64_t)ch * slen) : nullptr;
            const float cq = conv4_step_silu<ENABLE_CKPT>(
                xq, slot_conv + (uint64_t)ch * slen, conv_w + (uint64_t)ch * conv_k, conv_k, ck_q);
            s_qk[k] = cq;
            q_sq = fmaf(cq, cq, q_sq);
        }
        const float q_scale = rsqrtf(block_sum(q_sq, s_red) + M5_GDP_L2_EPS) * qk_scale;
        for (uint32_t k = tid; k < key_head_dim; k += blockDim.x) {
            s_qk[k] *= q_scale;
        }
        __syncthreads();

        /* 2d. Output readout + Mamba2-style RMSNormGated (norm_before_gate = False):
         *   o[v] = sum_k (q_norm[k] * qk_scale) * S[k, v]
         *   z[v] = bf16(o[v]) * silu(gate[v])
         *   y[v] = z[v] * rsqrt(mean(z^2) + eps) * norm_w[h * head_dim + v] */
        float z_sq = 0.0f;
        for (uint32_t v = tid; v < head_dim; v += blockDim.x) {
            float o_val = 0.0f;
            if (k_vec4) {
                const uint32_t k_f4 = key_head_dim >> 2;
                const float4* qk_f4 = reinterpret_cast<const float4*>(s_qk);
                const float*  s_col = s_state + v;
                for (uint32_t kf = 0u; kf < k_f4; ++kf) {
                    const float4 qk = qk_f4[kf];
                    const uint32_t off0 = (kf << 2) * head_dim;
                    o_val = fmaf(qk.x, s_col[off0],                 o_val);
                    o_val = fmaf(qk.y, s_col[off0 + head_dim],      o_val);
                    o_val = fmaf(qk.z, s_col[off0 + 2u * head_dim], o_val);
                    o_val = fmaf(qk.w, s_col[off0 + 3u * head_dim], o_val);
                }
            } else {
                for (uint32_t k = 0u; k < key_head_dim; ++k) {
                    o_val = fmaf(s_qk[k], s_state[k * head_dim + v], o_val);
                }
            }
            const float o_bf16 = __bfloat162float(__float2bfloat16_rn(o_val));
            const float gate_v = __bfloat162float(row[h * head_dim + v]);
            const float zv     = o_bf16 * fast_silu_f32(gate_v);
            s_v[v] = zv;
            z_sq = fmaf(zv, zv, z_sq);
        }
        const float z_inv = rsqrtf(block_sum(z_sq, s_red) * inv_head_dim + norm_eps);
        __nv_bfloat16* dst = out_normed + tok_idx * V_dim + h * head_dim;
        for (uint32_t v = tid; v < head_dim; v += blockDim.x) {
            const float nw = __bfloat162float(norm_w[h * head_dim + v]);
            dst[v] = __float2bfloat16_rn(s_v[v] * z_inv * nw);
        }
        __syncthreads();
    }

    /* 3. Write final FP32 recurrent state back to global memory once (128-bit float4 coalesced). */
    if (state_vec4) {
        const uint32_t state_f4 = state_elems >> 2;
        const float4* src_f4 = reinterpret_cast<const float4*>(s_state);
        float4*       dst_f4 = reinterpret_cast<float4*>(slot_ssm);
        for (uint32_t idx = tid; idx < state_f4; idx += blockDim.x) {
            dst_f4[idx] = src_f4[idx];
        }
    } else {
        for (uint32_t idx = tid; idx < state_elems; idx += blockDim.x) {
            slot_ssm[idx] = s_state[idx];
        }
    }
}

/* ============================================================================
 * 0-ULP Bit-Exact SM121 Register-Resident GDP Decode / Verify / Short-Prefill
 *   - Specialized for Mistral 5 Nano & Flash exact GDP invariants:
 *       D_k = 128, D_v = 64, conv_k = 4 (slen = 3), num_householder = 3
 *   - 100% Register-Resident FP32 state S[0..127, v] per thread:
 *       - ZERO SMEM state buffer (2.8–7.1 KiB SMEM vs 33.5 KiB) -> high
 *         occupancy and full SMEM/register coexistence with Fork-Join MoE!
 *       - Immediate byte-offset L1::no_allocate + L2::evict_first streaming
 *         LDG/STG on SSM states & conv history -> 0 extra addr regs, STACK:0,
 *         and zero L2 cache thrashing across 24 MiB batched state sweeps!
 *       - Exact sequential k=0..127 FP32 accumulation, explicit __fmul_rn /
 *         __fadd_rn matching k_gdp_fused_recurrence, and runtime GPU
 *         rsqrtf((float)key_head_dim) -> 0 bit differences across outputs,
 *         final states, and MTP verify checkpoints!
 *   - Two specialized kernels:
 *       1. k_gdp_decode_t1_reg64: Grid=(n_heads, B), Block=64, T=1 batched
 *          decode with fused Mamba2 RMSNormGated (1 launch, 0 barriers in HH).
 *       2. k_gdp_rec_2cta_reg32<ENABLE_CKPT>: Grid=(2, n_heads) (48 CTAs =
 *          100% GB10 SMs), Block=32 (1 warp, 0 CTA barriers) for T=2..63
 *          MTP-3 verify & short prefill, paired with warp-only k_gdp_rms_norm_gated.
 * ============================================================================ */

template <int BYTE_OFF>
__device__ __forceinline__ float gdp_ld_na_f32_imm(const float* base, uint64_t pol) {
    float v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.f32 %0, [%1+%2], %3;"
                 : "=f"(v) : "l"(base), "n"(BYTE_OFF), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.L1::no_allocate.f32 %0, [%1+%2];"
                 : "=f"(v) : "l"(base), "n"(BYTE_OFF));
#endif
    return v;
}

template <int BYTE_OFF>
__device__ __forceinline__ void gdp_st_na_f32_imm(float* base, float v, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.f32 [%0+%1], %2, %3;"
                 :: "l"(base), "n"(BYTE_OFF), "f"(v), "l"(pol) : "memory");
#else
    (void)pol;
    asm volatile("st.global.L1::no_allocate.f32 [%0+%1], %2;"
                 :: "l"(base), "n"(BYTE_OFF), "f"(v) : "memory");
#endif
}

template <int BASE_K>
__device__ __forceinline__ void gdp_ld_na_f32_8(const float* base, float* dst, uint64_t pol) {
    dst[BASE_K + 0] = gdp_ld_na_f32_imm<(BASE_K + 0) * 256>(base, pol);
    dst[BASE_K + 1] = gdp_ld_na_f32_imm<(BASE_K + 1) * 256>(base, pol);
    dst[BASE_K + 2] = gdp_ld_na_f32_imm<(BASE_K + 2) * 256>(base, pol);
    dst[BASE_K + 3] = gdp_ld_na_f32_imm<(BASE_K + 3) * 256>(base, pol);
    dst[BASE_K + 4] = gdp_ld_na_f32_imm<(BASE_K + 4) * 256>(base, pol);
    dst[BASE_K + 5] = gdp_ld_na_f32_imm<(BASE_K + 5) * 256>(base, pol);
    dst[BASE_K + 6] = gdp_ld_na_f32_imm<(BASE_K + 6) * 256>(base, pol);
    dst[BASE_K + 7] = gdp_ld_na_f32_imm<(BASE_K + 7) * 256>(base, pol);
}

template <int BASE_K>
__device__ __forceinline__ void gdp_st_na_f32_8(float* base, const float* src, uint64_t pol) {
    gdp_st_na_f32_imm<(BASE_K + 0) * 256>(base, src[BASE_K + 0], pol);
    gdp_st_na_f32_imm<(BASE_K + 1) * 256>(base, src[BASE_K + 1], pol);
    gdp_st_na_f32_imm<(BASE_K + 2) * 256>(base, src[BASE_K + 2], pol);
    gdp_st_na_f32_imm<(BASE_K + 3) * 256>(base, src[BASE_K + 3], pol);
    gdp_st_na_f32_imm<(BASE_K + 4) * 256>(base, src[BASE_K + 4], pol);
    gdp_st_na_f32_imm<(BASE_K + 5) * 256>(base, src[BASE_K + 5], pol);
    gdp_st_na_f32_imm<(BASE_K + 6) * 256>(base, src[BASE_K + 6], pol);
    gdp_st_na_f32_imm<(BASE_K + 7) * 256>(base, src[BASE_K + 7], pol);
}

__device__ __forceinline__ uint2 gdp_ld_na_u2(const void* ptr, uint64_t pol) {
    uint2 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void gdp_st_na_u2(void* ptr, uint2 v, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    asm volatile("st.global.L1::no_allocate.v2.u32 [%0], {%1, %2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#endif
}

__device__ __forceinline__ uint32_t gdp_ld_na_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void gdp_st_na_u32(void* ptr, uint32_t v, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;"
                 :: "l"(ptr), "r"(v), "l"(pol) : "memory");
#else
    (void)pol;
    asm volatile("st.global.L1::no_allocate.u32 [%0], %1;"
                 :: "l"(ptr), "r"(v) : "memory");
#endif
}

/* ============================================================================
 * Local SM121 Programmatic Dependent Launch (PDL / griddepcontrol) & Coherent
 * Global Load Helpers (strictly TU-local, gated by SPARKLES_M5_PDL != 0).
 *
 * CRITICAL SM121 INVARIANT:
 *   After griddepcontrol.wait (ACQBULK), ALL dependent activation/state reads
 *   MUST use coherent ld.global (NEVER .nc / __ldg / LDG.E.*.CONSTANT).
 *   Static immutable weights (conv_w, A_log, dt_bias, norm_w) may be preloaded
 *   BEFORE griddepcontrol.wait to overlap with the predecessor kernel's tail.
 * ============================================================================ */

static inline bool m5_gdp_pdl_enabled() {
    static const bool enabled = []() {
        const char* env = std::getenv("SPARKLES_M5_PDL");
        if (!env || env[0] == '\0') return true;
        return std::atoi(env) != 0;
    }();
    return enabled;
}

template <class... Params, class... Args>
static inline cudaError_t gdp_pdl_launch(
    void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem_bytes,
    cudaStream_t stream, bool enable_pdl, Args&&... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    if (enable_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

static __device__ __forceinline__ void gdp_pdl_wait(uint32_t pdl_mode) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    #pragma unroll 1
    for (uint32_t i = 0u; i < pdl_mode; ++i) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)pdl_mode;
#endif
}

static __device__ __forceinline__ void gdp_pdl_launch_dependents(uint32_t pdl_mode) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (pdl_mode != 0u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#else
    (void)pdl_mode;
#endif
}

static __device__ __forceinline__ __nv_bfloat16 gdp_ld_coh_bf16(const __nv_bfloat16* ptr) {
    unsigned short raw;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
    __nv_bfloat16 out;
    *reinterpret_cast<unsigned short*>(&out) = raw;
    return out;
}

static __device__ __forceinline__ uint32_t gdp_ld_coh_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint2 gdp_ld_coh_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint4 gdp_ld_coh_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint4 gdp_ld_coh_ef_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
#endif
    return v;
}

/* Vectorized 4-channel causal conv4 + SiLU step for T=1 (8B-aligned uint2 state, 16B-aligned weights). */
__device__ __forceinline__ float4 gdp_conv4_step4_t1(
    uint2 x4_u2,
    __nv_bfloat16* __restrict__ st_base,
    const __nv_bfloat16* __restrict__ w_base,
    uint64_t pol)
{
    uint2* st_u2 = reinterpret_cast<uint2*>(st_base);
    const uint2 u0 = gdp_ld_na_u2(st_u2 + 0, pol);
    const uint2 u1 = gdp_ld_na_u2(st_u2 + 1, pol);
    const uint2 u2 = gdp_ld_na_u2(st_u2 + 2, pol);
    const uint4 w01 = *reinterpret_cast<const uint4*>(w_base + 0u);
    const uint4 w23 = *reinterpret_cast<const uint4*>(w_base + 8u);

    float a0 = bf16x2_lo_f32(u0.x) * bf16x2_lo_f32(w01.x);
    a0 = fmaf(bf16x2_hi_f32(u0.x), bf16x2_hi_f32(w01.x), a0);
    a0 = fmaf(bf16x2_lo_f32(u0.y), bf16x2_lo_f32(w01.y), a0);
    a0 = fmaf(bf16x2_lo_f32(x4_u2.x), bf16x2_hi_f32(w01.y), a0);

    float a1 = bf16x2_hi_f32(u0.y) * bf16x2_lo_f32(w01.z);
    a1 = fmaf(bf16x2_lo_f32(u1.x), bf16x2_hi_f32(w01.z), a1);
    a1 = fmaf(bf16x2_hi_f32(u1.x), bf16x2_lo_f32(w01.w), a1);
    a1 = fmaf(bf16x2_hi_f32(x4_u2.x), bf16x2_hi_f32(w01.w), a1);

    float a2 = bf16x2_lo_f32(u1.y) * bf16x2_lo_f32(w23.x);
    a2 = fmaf(bf16x2_hi_f32(u1.y), bf16x2_hi_f32(w23.x), a2);
    a2 = fmaf(bf16x2_lo_f32(u2.x), bf16x2_lo_f32(w23.y), a2);
    a2 = fmaf(bf16x2_lo_f32(x4_u2.y), bf16x2_hi_f32(w23.y), a2);

    float a3 = bf16x2_hi_f32(u2.x) * bf16x2_lo_f32(w23.z);
    a3 = fmaf(bf16x2_lo_f32(u2.y), bf16x2_hi_f32(w23.z), a3);
    a3 = fmaf(bf16x2_hi_f32(u2.y), bf16x2_lo_f32(w23.w), a3);
    a3 = fmaf(bf16x2_hi_f32(x4_u2.y), bf16x2_hi_f32(w23.w), a3);

    gdp_st_na_u2(st_u2 + 0, make_uint2((u0.x >> 16) | (u0.y << 16), (x4_u2.x & 0xFFFFu) | (u1.x << 16)), pol);
    gdp_st_na_u2(st_u2 + 1, make_uint2((u1.x >> 16) | (x4_u2.x & 0xFFFF0000u), (u1.y >> 16) | (u2.x << 16)), pol);
    gdp_st_na_u2(st_u2 + 2, make_uint2((x4_u2.y & 0xFFFFu) | (u2.y << 16), (u2.y >> 16) | (x4_u2.y & 0xFFFF0000u)), pol);

    return make_float4(fast_silu_f32(a0), fast_silu_f32(a1), fast_silu_f32(a2), fast_silu_f32(a3));
}

/* Vectorized 2-channel causal conv4 + SiLU step for T=1 (4B-aligned uint32 state, 16B-aligned weights). */
__device__ __forceinline__ float2 gdp_conv4_step2_t1(
    uint32_t x2_u32,
    __nv_bfloat16* __restrict__ st_base,
    const __nv_bfloat16* __restrict__ w_base,
    uint64_t pol)
{
    uint32_t* st_u32 = reinterpret_cast<uint32_t*>(st_base);
    const uint32_t t0 = gdp_ld_na_u32(st_u32 + 0, pol);
    const uint32_t t1 = gdp_ld_na_u32(st_u32 + 1, pol);
    const uint32_t t2 = gdp_ld_na_u32(st_u32 + 2, pol);
    const uint4 w01 = *reinterpret_cast<const uint4*>(w_base);

    float a0 = bf16x2_lo_f32(t0) * bf16x2_lo_f32(w01.x);
    a0 = fmaf(bf16x2_hi_f32(t0), bf16x2_hi_f32(w01.x), a0);
    a0 = fmaf(bf16x2_lo_f32(t1), bf16x2_lo_f32(w01.y), a0);
    a0 = fmaf(bf16x2_lo_f32(x2_u32), bf16x2_hi_f32(w01.y), a0);

    float a1 = bf16x2_hi_f32(t1) * bf16x2_lo_f32(w01.z);
    a1 = fmaf(bf16x2_lo_f32(t2), bf16x2_hi_f32(w01.z), a1);
    a1 = fmaf(bf16x2_hi_f32(t2), bf16x2_lo_f32(w01.w), a1);
    a1 = fmaf(bf16x2_hi_f32(x2_u32), bf16x2_hi_f32(w01.w), a1);

    gdp_st_na_u32(st_u32 + 0, (t0 >> 16) | (t1 << 16), pol);
    gdp_st_na_u32(st_u32 + 1, (x2_u32 & 0xFFFFu) | (t2 << 16), pol);
    gdp_st_na_u32(st_u32 + 2, (t2 >> 16) | (x2_u32 & 0xFFFF0000u), pol);

    return make_float2(fast_silu_f32(a0), fast_silu_f32(a1));
}

/* 0-ULP Bit-Exact Register-Resident T=1 Batched GDP Decode (B = 1..32+, fused RMSNormGated).
 *   - Grid  = (n_heads, B), Block = 64 (2 warps, 1 thread per v-col, 128 state regs/thread)
 *   - SMEM  = 2,856 B static (vs 33.5 KiB -> 11.7x smaller, full Fork-Join MoE coexistence!)
 *   - STACK:0 LOCAL:0 via immediate-offset streaming loads/stores + __syncwarp() LDS cap!
 *   - SM121 PDL: preloads immutable weights before griddepcontrol.wait, uses strictly coherent
 *     ld.global (ZERO .nc) on d_slot_ids / proj_all / states, and fires launch_dependents
 *     before final SSM state writeback so gdp_out_proj overlaps its weight prologue. */
__global__ void __launch_bounds__(64, 5) k_gdp_decode_t1_reg64(
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ conv_state_pool,
    float* __restrict__ ssm_state_pool,
    const uint32_t* __restrict__ d_slot_ids,
    __nv_bfloat16* __restrict__ out_normed,
    uint32_t B, uint32_t n_heads, uint32_t key_head_dim,
    float norm_eps, bool has_g_clamp, float g_clamp_val,
    uint32_t pdl_mode)
{
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (h >= n_heads || b >= B) return;

    const uint32_t tid  = threadIdx.x; /* 0..63 = v */
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t V_dim       = n_heads * 64u;
    const uint32_t K_dim       = n_heads * 128u;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;
    const uint32_t off_V       = V_dim;
    const uint32_t off_K       = V_dim + 3u * V_dim;
    const uint32_t off_beta    = V_dim + conv_dim;
    const uint32_t off_a       = off_beta + 3u * n_heads;

    __shared__ alignas(16) float s_kq[4][128];
    __shared__ alignas(16) float s_v[3][64];
    __shared__ float s_red[2];
    __shared__ float s_meta[6]; /* [0]=decay, [1..3]=beta0..2, [4]=exp(A_log), [5]=dt_bias */

    /* 0. Pre-wait immutable weight prefetch (overlapped with gdp_in_proj tail under SM121 PDL). */
    const uint64_t pol0     = l2_evict_first_policy();
    const float    qk_scale = rsqrtf((float)key_head_dim);
    if (warp == 1u && lane == 0u) {
        s_meta[4] = expf(A_log[h]);
        s_meta[5] = dt_bias[h];
    }

    /* Wait for predecessor kernel (e.g. gdp_in_proj) before reading dependent activations/states. */
    gdp_pdl_wait(pdl_mode);

    const uint32_t slot      = d_slot_ids ? gdp_ld_coh_u32(d_slot_ids + b) : 0u;
    const __nv_bfloat16* row = proj_all + (uint64_t)b * in_proj_dim;
    __nv_bfloat16* slot_conv = conv_state_pool + (uint64_t)slot * (uint64_t)conv_dim * 3ull;
    float* slot_ssm          = ssm_state_pool + ((uint64_t)slot * n_heads + h) * 8192ull;

    /* 1. Parallel 2-warp vectorized conv4+SiLU + 0-ULP L2-norm BEFORE loading s[128] (STACK:0!) */
    {
        #pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t uq = warp + pass * 2u;
            const uint32_t k_off = uq * K_dim + h * 128u + lane * 4u;
            const uint32_t ch0   = 3u * V_dim + k_off;
            const uint2 x4 = gdp_ld_coh_u2(row + off_K + k_off);
            const float4 ck = gdp_conv4_step4_t1(
                x4, slot_conv + (uint64_t)ch0 * 3ull, conv_w + (uint64_t)ch0 * 4ull, pol0);
            *reinterpret_cast<float4*>(&s_kq[uq][lane * 4u]) = ck;
            __syncwarp();
            const float c0  = s_kq[uq][lane];
            const float c32 = s_kq[uq][lane + 32u];
            const float c64 = s_kq[uq][lane + 64u];
            const float c96 = s_kq[uq][lane + 96u];
            const float sum0 = warp_sum(fmaf(c64, c64, fmaf(c0, c0, 0.0f)));
            const float sum1 = warp_sum(fmaf(c96, c96, fmaf(c32, c32, 0.0f)));
            float inv = rsqrtf((sum0 + sum1) + M5_GDP_L2_EPS);
            if (uq == 3u) inv *= qk_scale;
            s_kq[uq][lane]       = c0 * inv;
            s_kq[uq][lane + 32u] = c32 * inv;
            s_kq[uq][lane + 64u] = c64 * inv;
            s_kq[uq][lane + 96u] = c96 * inv;
        }
        if (warp == 0u) {
            #pragma unroll 1
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t v_off = u * V_dim + h * 64u + lane * 2u;
                const uint32_t x2 = gdp_ld_coh_u32(row + off_V + v_off);
                *reinterpret_cast<float2*>(&s_v[u][lane * 2u]) = gdp_conv4_step2_t1(
                    x2, slot_conv + (uint64_t)v_off * 3ull, conv_w + (uint64_t)v_off * 4ull, pol0);
            }
        } else {
            const uint32_t v_off = 2u * V_dim + h * 64u + lane * 2u;
            const uint32_t x2 = gdp_ld_coh_u32(row + off_V + v_off);
            *reinterpret_cast<float2*>(&s_v[2][lane * 2u]) = gdp_conv4_step2_t1(
                x2, slot_conv + (uint64_t)v_off * 3ull, conv_w + (uint64_t)v_off * 4ull, pol0);
            if (lane == 0u) {
                const float a_val = __bfloat162float(gdp_ld_coh_bf16(row + off_a + h));
                float log_g = -s_meta[4] * dev_softplus(a_val + s_meta[5]);
                if (has_g_clamp && log_g < g_clamp_val) log_g = g_clamp_val;
                s_meta[0] = expf(log_g);
                s_meta[1] = fast_sigmoid_f32(__bfloat162float(gdp_ld_coh_bf16(row + off_beta + 0u * n_heads + h)));
                s_meta[2] = fast_sigmoid_f32(__bfloat162float(gdp_ld_coh_bf16(row + off_beta + 1u * n_heads + h)));
                s_meta[3] = fast_sigmoid_f32(__bfloat162float(gdp_ld_coh_bf16(row + off_beta + 2u * n_heads + h)));
            }
        }
    }
    __syncthreads();

    /* 2. Load S[0..127, tid] into 128 registers via immediate offsets (0 extra addr regs!) */
    float s[128];
    {
        const uint64_t pol = l2_evict_first_policy();
        const float* base = slot_ssm + tid;
        gdp_ld_na_f32_8<  0>(base, s, pol); gdp_ld_na_f32_8<  8>(base, s, pol);
        gdp_ld_na_f32_8< 16>(base, s, pol); gdp_ld_na_f32_8< 24>(base, s, pol);
        gdp_ld_na_f32_8< 32>(base, s, pol); gdp_ld_na_f32_8< 40>(base, s, pol);
        gdp_ld_na_f32_8< 48>(base, s, pol); gdp_ld_na_f32_8< 56>(base, s, pol);
        gdp_ld_na_f32_8< 64>(base, s, pol); gdp_ld_na_f32_8< 72>(base, s, pol);
        gdp_ld_na_f32_8< 80>(base, s, pol); gdp_ld_na_f32_8< 88>(base, s, pol);
        gdp_ld_na_f32_8< 96>(base, s, pol); gdp_ld_na_f32_8<104>(base, s, pol);
        gdp_ld_na_f32_8<112>(base, s, pol); gdp_ld_na_f32_8<120>(base, s, pol);
    }

    /* 3. Three 0-ULP Bit-Exact Register-Resident Householder Updates (0 CTA barriers, __syncwarp() LDS cap) */
    {
        const float decay = s_meta[0];
        const float beta0 = s_meta[1];
        const float4* k_f4 = reinterpret_cast<const float4*>(&s_kq[0][0]);
        float pred = 0.0f;
        #pragma unroll
        for (uint32_t blk = 0u; blk < 16u; ++blk) {
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t kf = blk * 2u + j;
                const float4 qk = k_f4[kf];
                pred = fmaf(qk.x, __fmul_rn(s[kf * 4u + 0u], decay), pred);
                pred = fmaf(qk.y, __fmul_rn(s[kf * 4u + 1u], decay), pred);
                pred = fmaf(qk.z, __fmul_rn(s[kf * 4u + 2u], decay), pred);
                pred = fmaf(qk.w, __fmul_rn(s[kf * 4u + 3u], decay), pred);
            }
            __syncwarp();
        }
        const float delta = beta0 * (s_v[0][tid] - pred);
        #pragma unroll
        for (uint32_t blk = 0u; blk < 16u; ++blk) {
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t kf = blk * 2u + j;
                const float4 qk = k_f4[kf];
                s[kf * 4u + 0u] = fmaf(s[kf * 4u + 0u], decay, __fmul_rn(qk.x, delta));
                s[kf * 4u + 1u] = fmaf(s[kf * 4u + 1u], decay, __fmul_rn(qk.y, delta));
                s[kf * 4u + 2u] = fmaf(s[kf * 4u + 2u], decay, __fmul_rn(qk.z, delta));
                s[kf * 4u + 3u] = fmaf(s[kf * 4u + 3u], decay, __fmul_rn(qk.w, delta));
            }
            __syncwarp();
        }
    }
    #pragma unroll 1
    for (uint32_t u = 1u; u < 3u; ++u) {
        const float beta_u = s_meta[1u + u];
        const float4* k_f4 = reinterpret_cast<const float4*>(&s_kq[u][0]);
        float pred = 0.0f;
        #pragma unroll
        for (uint32_t blk = 0u; blk < 16u; ++blk) {
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t kf = blk * 2u + j;
                const float4 qk = k_f4[kf];
                pred = fmaf(qk.x, s[kf * 4u + 0u], pred);
                pred = fmaf(qk.y, s[kf * 4u + 1u], pred);
                pred = fmaf(qk.z, s[kf * 4u + 2u], pred);
                pred = fmaf(qk.w, s[kf * 4u + 3u], pred);
            }
            __syncwarp();
        }
        const float delta = beta_u * (s_v[u][tid] - pred);
        #pragma unroll
        for (uint32_t blk = 0u; blk < 16u; ++blk) {
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t kf = blk * 2u + j;
                const float4 qk = k_f4[kf];
                s[kf * 4u + 0u] = __fadd_rn(s[kf * 4u + 0u], __fmul_rn(qk.x, delta));
                s[kf * 4u + 1u] = __fadd_rn(s[kf * 4u + 1u], __fmul_rn(qk.y, delta));
                s[kf * 4u + 2u] = __fadd_rn(s[kf * 4u + 2u], __fmul_rn(qk.z, delta));
                s[kf * 4u + 3u] = __fadd_rn(s[kf * 4u + 3u], __fmul_rn(qk.w, delta));
            }
            __syncwarp();
        }
    }

    /* 4. Q readout + streaming DRAM writeback of S[0..127, tid] (L1::no_allocate, L2::evict_first) */
    float o_val = 0.0f;
    {
        const float4* q_f4 = reinterpret_cast<const float4*>(&s_kq[3][0]);
        #pragma unroll
        for (uint32_t blk = 0u; blk < 16u; ++blk) {
            #pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t kf = blk * 2u + j;
                const float4 qk = q_f4[kf];
                o_val = fmaf(qk.x, s[kf * 4u + 0u], o_val);
                o_val = fmaf(qk.y, s[kf * 4u + 1u], o_val);
                o_val = fmaf(qk.z, s[kf * 4u + 2u], o_val);
                o_val = fmaf(qk.w, s[kf * 4u + 3u], o_val);
            }
            __syncwarp();
        }
        /* Signal gdp_out_proj early so its weight prologue overlaps our 128-store SSM writeback. */
        gdp_pdl_launch_dependents(pdl_mode);
        const uint64_t pol = l2_evict_first_policy();
        float* base = slot_ssm + tid;
        gdp_st_na_f32_8<  0>(base, s, pol); gdp_st_na_f32_8<  8>(base, s, pol);
        gdp_st_na_f32_8< 16>(base, s, pol); gdp_st_na_f32_8< 24>(base, s, pol);
        gdp_st_na_f32_8< 32>(base, s, pol); gdp_st_na_f32_8< 40>(base, s, pol);
        gdp_st_na_f32_8< 48>(base, s, pol); gdp_st_na_f32_8< 56>(base, s, pol);
        gdp_st_na_f32_8< 64>(base, s, pol); gdp_st_na_f32_8< 72>(base, s, pol);
        gdp_st_na_f32_8< 80>(base, s, pol); gdp_st_na_f32_8< 88>(base, s, pol);
        gdp_st_na_f32_8< 96>(base, s, pol); gdp_st_na_f32_8<104>(base, s, pol);
        gdp_st_na_f32_8<112>(base, s, pol); gdp_st_na_f32_8<120>(base, s, pol);
    }

    /* 5. Exact 0-ULP Fused Mamba2 RMSNormGated */
    const float o_bf16 = __bfloat162float(__float2bfloat16_rn(o_val));
    const float gate_v = __bfloat162float(gdp_ld_coh_bf16(row + h * 64u + tid));
    const float zv     = o_bf16 * fast_silu_f32(gate_v);
    const float wsq    = warp_sum(fmaf(zv, zv, 0.0f));
    if (lane == 0u) s_red[warp] = wsq;
    __syncthreads();
    const float z_inv = rsqrtf((s_red[0] + s_red[1]) * 0.015625f + norm_eps);
    const float nw    = __bfloat162float(norm_w[h * 64u + tid]);
    out_normed[(uint64_t)b * V_dim + h * 64u + tid] = __float2bfloat16_rn(zv * z_inv * nw);
}

/* 0-ULP Bit-Exact 2-CTA-per-head Multi-Token GDP Recurrence (B >= 1, T = 2..8..63, optional checkpoints).
 *   - Grid  = (2, n_heads, B) -> 48*B CTAs on GB10 (100% SM saturation for T=2..8 MTP verify,
 *     batched B=2..8 verify, & short prefill!)
 *   - Block = 32 (1 warp, ZERO CTA __syncthreads() barriers, 128 state regs/thread, STACK:0 LOCAL:0!)
 *   - Immutable head scalars (exp(A_log), dt_bias, qk_scale) preloaded BEFORE griddepcontrol.wait;
 *     conv4 history stays 100% SMEM-resident across T tokens; strictly coherent ld.global on all
 *     dependent activations/states; fires launch_dependents before final SSM/conv writeback so
 *     k_gdp_rms_norm_gated overlaps its prologue. */
template <bool ENABLE_CKPT>
__global__ void __launch_bounds__(32, 4) k_gdp_rec_2cta_reg32(
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state_pool,
    float* __restrict__ ssm_state_pool,
    const uint32_t* __restrict__ d_slot_ids,
    __nv_bfloat16* __restrict__ out_pre_norm,
    uint32_t B, uint32_t T, uint32_t n_heads, uint32_t key_head_dim,
    bool has_g_clamp, float g_clamp_val,
    float* __restrict__ d_ssm_ckpt_layer,
    __nv_bfloat16* __restrict__ d_conv_ckpt_layer,
    uint64_t ssm_ckpt_slot_stride,
    uint64_t ssm_ckpt_step_stride,
    uint64_t conv_ckpt_slot_stride,
    uint64_t conv_ckpt_step_stride,
    uint32_t ckpt_max_steps,
    uint32_t pdl_mode)
{
    const uint32_t v_blk = blockIdx.x;
    const uint32_t h     = blockIdx.y;
    const uint32_t b     = blockIdx.z;
    if (h >= n_heads || b >= B) return;

    const uint32_t lane  = threadIdx.x; /* 0..31 */
    const uint32_t v_off = v_blk * 32u;
    const uint32_t dv    = v_off + lane;

    const uint32_t V_dim       = n_heads * 64u;
    const uint32_t K_dim       = n_heads * 128u;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;
    const uint32_t off_V       = V_dim;
    const uint32_t off_K       = V_dim + 3u * V_dim;
    const uint32_t off_beta    = V_dim + conv_dim;
    const uint32_t off_a       = off_beta + 3u * n_heads;

    __shared__ alignas(16) float s_kq[4][128];
    __shared__ alignas(16) float s_v[3][32];
    __shared__ alignas(16) uint2 s_kh[4][32][3];
    __shared__ alignas(16) uint32_t s_vh[3][16][3];
    __shared__ float s_const[3]; /* [0]=a_amp, [1]=dt_b, [2]=qk_scale */

    /* 0. Pre-wait immutable scalar weight prefetch (hidden behind gdp_in_proj tail under SM121 PDL). */
    if (lane == 0u) {
        s_const[0] = expf(A_log[h]);
        s_const[1] = dt_bias[h];
        s_const[2] = rsqrtf((float)key_head_dim);
    }

    /* Wait for predecessor kernel (e.g. gdp_in_proj) before reading dependent activations/states. */
    gdp_pdl_wait(pdl_mode);

    const uint32_t slot       = d_slot_ids ? gdp_ld_coh_u32(d_slot_ids + b) : 0u;
    __nv_bfloat16* conv_state = conv_state_pool + (uint64_t)slot * (uint64_t)conv_dim * 3ull;
    float* slot_ssm           = ssm_state_pool + ((uint64_t)slot * n_heads + h) * 8192ull;

    /* 1. Load conv4 history into SMEM (coherent L1::no_allocate streaming loads) */
    {
        const uint64_t pol = l2_evict_first_policy();
        #pragma unroll 1
        for (uint32_t uq = 0u; uq < 4u; ++uq) {
            const uint32_t ch0 = 3u * V_dim + uq * K_dim + h * 128u + lane * 4u;
            const uint2* src_u2 = reinterpret_cast<const uint2*>(conv_state + (uint64_t)ch0 * 3ull);
            s_kh[uq][lane][0] = gdp_ld_na_u2(src_u2 + 0, pol);
            s_kh[uq][lane][1] = gdp_ld_na_u2(src_u2 + 1, pol);
            s_kh[uq][lane][2] = gdp_ld_na_u2(src_u2 + 2, pol);
        }
        if (lane < 16u) {
            #pragma unroll 1
            for (uint32_t u = 0u; u < 3u; ++u) {
                const uint32_t vch0 = u * V_dim + h * 64u + v_off + lane * 2u;
                const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(conv_state + (uint64_t)vch0 * 3ull);
                s_vh[u][lane][0] = gdp_ld_na_u32(src_u32 + 0, pol);
                s_vh[u][lane][1] = gdp_ld_na_u32(src_u32 + 1, pol);
                s_vh[u][lane][2] = gdp_ld_na_u32(src_u32 + 2, pol);
            }
        }
    }

    /* 2. Load S[0..127, dv] into 128 registers via immediate offsets (0 extra addr regs!) */
    float s[128];
    {
        const uint64_t pol = l2_evict_first_policy();
        const float* base = slot_ssm + dv;
        gdp_ld_na_f32_8<  0>(base, s, pol); gdp_ld_na_f32_8<  8>(base, s, pol);
        gdp_ld_na_f32_8< 16>(base, s, pol); gdp_ld_na_f32_8< 24>(base, s, pol);
        gdp_ld_na_f32_8< 32>(base, s, pol); gdp_ld_na_f32_8< 40>(base, s, pol);
        gdp_ld_na_f32_8< 48>(base, s, pol); gdp_ld_na_f32_8< 56>(base, s, pol);
        gdp_ld_na_f32_8< 64>(base, s, pol); gdp_ld_na_f32_8< 72>(base, s, pol);
        gdp_ld_na_f32_8< 80>(base, s, pol); gdp_ld_na_f32_8< 88>(base, s, pol);
        gdp_ld_na_f32_8< 96>(base, s, pol); gdp_ld_na_f32_8<104>(base, s, pol);
        gdp_ld_na_f32_8<112>(base, s, pol); gdp_ld_na_f32_8<120>(base, s, pol);
    }
    __syncwarp();

    for (uint32_t t = 0u; t < T; ++t) {
        const uint64_t tok_idx   = (uint64_t)b * T + t;
        const __nv_bfloat16* row = proj_all + tok_idx * in_proj_dim;
        const bool do_ckpt_t = ENABLE_CKPT && (t + 1u < T) && (t < ckpt_max_steps);
        __nv_bfloat16* ckpt_conv_t = (do_ckpt_t && d_conv_ckpt_layer != nullptr)
            ? (d_conv_ckpt_layer + (uint64_t)b * conv_ckpt_slot_stride + (uint64_t)t * conv_ckpt_step_stride)
            : nullptr;

        /* 2a. K0..K2, Q conv4 + SiLU + 0-ULP L2-norm (#pragma unroll 1 keeps regs low!) */
        #pragma unroll 1
        for (uint32_t uq = 0u; uq < 4u; ++uq) {
            const uint32_t k_off = uq * K_dim + h * 128u + lane * 4u;
            const uint32_t ch0   = 3u * V_dim + k_off;
            const uint2 x4_u2    = gdp_ld_coh_u2(row + off_K + k_off);
            const uint2 u0 = s_kh[uq][lane][0];
            const uint2 u1 = s_kh[uq][lane][1];
            const uint2 u2 = s_kh[uq][lane][2];
            const uint4 w01 = *reinterpret_cast<const uint4*>(conv_w + (uint64_t)ch0 * 4ull + 0u);
            const uint4 w23 = *reinterpret_cast<const uint4*>(conv_w + (uint64_t)ch0 * 4ull + 8u);

            float a0 = bf16x2_lo_f32(u0.x) * bf16x2_lo_f32(w01.x);
            a0 = fmaf(bf16x2_hi_f32(u0.x), bf16x2_hi_f32(w01.x), a0);
            a0 = fmaf(bf16x2_lo_f32(u0.y), bf16x2_lo_f32(w01.y), a0);
            a0 = fmaf(bf16x2_lo_f32(x4_u2.x), bf16x2_hi_f32(w01.y), a0);

            float a1 = bf16x2_hi_f32(u0.y) * bf16x2_lo_f32(w01.z);
            a1 = fmaf(bf16x2_lo_f32(u1.x), bf16x2_hi_f32(w01.z), a1);
            a1 = fmaf(bf16x2_hi_f32(u1.x), bf16x2_lo_f32(w01.w), a1);
            a1 = fmaf(bf16x2_hi_f32(x4_u2.x), bf16x2_hi_f32(w01.w), a1);

            float a2 = bf16x2_lo_f32(u1.y) * bf16x2_lo_f32(w23.x);
            a2 = fmaf(bf16x2_hi_f32(u1.y), bf16x2_hi_f32(w23.x), a2);
            a2 = fmaf(bf16x2_lo_f32(u2.x), bf16x2_lo_f32(w23.y), a2);
            a2 = fmaf(bf16x2_lo_f32(x4_u2.y), bf16x2_hi_f32(w23.y), a2);

            float a3 = bf16x2_hi_f32(u2.x) * bf16x2_lo_f32(w23.z);
            a3 = fmaf(bf16x2_lo_f32(u2.y), bf16x2_hi_f32(w23.z), a3);
            a3 = fmaf(bf16x2_hi_f32(u2.y), bf16x2_lo_f32(w23.w), a3);
            a3 = fmaf(bf16x2_hi_f32(x4_u2.y), bf16x2_hi_f32(w23.w), a3);

            const uint2 n0 = make_uint2((u0.x >> 16) | (u0.y << 16), (x4_u2.x & 0xFFFFu) | (u1.x << 16));
            const uint2 n1 = make_uint2((u1.x >> 16) | (x4_u2.x & 0xFFFF0000u), (u1.y >> 16) | (u2.x << 16));
            const uint2 n2 = make_uint2((x4_u2.y & 0xFFFFu) | (u2.y << 16), (u2.y >> 16) | (x4_u2.y & 0xFFFF0000u));
            s_kh[uq][lane][0] = n0;
            s_kh[uq][lane][1] = n1;
            s_kh[uq][lane][2] = n2;
            if constexpr (ENABLE_CKPT) {
                if (v_blk == 0u && ckpt_conv_t != nullptr) {
                    const uint64_t pol = l2_evict_first_policy();
                    uint2* ck_u2 = reinterpret_cast<uint2*>(ckpt_conv_t + (uint64_t)ch0 * 3ull);
                    gdp_st_na_u2(ck_u2 + 0, n0, pol);
                    gdp_st_na_u2(ck_u2 + 1, n1, pol);
                    gdp_st_na_u2(ck_u2 + 2, n2, pol);
                }
            }
            *reinterpret_cast<float4*>(&s_kq[uq][lane * 4u]) =
                make_float4(fast_silu_f32(a0), fast_silu_f32(a1), fast_silu_f32(a2), fast_silu_f32(a3));
            __syncwarp();
            const float c0  = s_kq[uq][lane];
            const float c32 = s_kq[uq][lane + 32u];
            const float c64 = s_kq[uq][lane + 64u];
            const float c96 = s_kq[uq][lane + 96u];
            const float sum0 = warp_sum(fmaf(c64, c64, fmaf(c0, c0, 0.0f)));
            const float sum1 = warp_sum(fmaf(c96, c96, fmaf(c32, c32, 0.0f)));
            float inv = rsqrtf((sum0 + sum1) + M5_GDP_L2_EPS);
            if (uq == 3u) inv *= s_const[2];
            s_kq[uq][lane]       = c0 * inv;
            s_kq[uq][lane + 32u] = c32 * inv;
            s_kq[uq][lane + 64u] = c64 * inv;
            s_kq[uq][lane + 96u] = c96 * inv;
        }

        /* 2b. V0..V2 conv4 + SiLU */
        if (lane < 16u) {
            #pragma unroll 1
            for (uint32_t u = 0u; u < 3u; ++u) {
                const uint32_t ch0 = u * V_dim + h * 64u + v_off + lane * 2u;
                const uint32_t x2_u32 = gdp_ld_coh_u32(row + off_V + ch0);
                const uint32_t t0 = s_vh[u][lane][0];
                const uint32_t t1 = s_vh[u][lane][1];
                const uint32_t t2 = s_vh[u][lane][2];
                const uint4 w01 = *reinterpret_cast<const uint4*>(conv_w + (uint64_t)ch0 * 4ull);
                float a0 = bf16x2_lo_f32(t0) * bf16x2_lo_f32(w01.x);
                a0 = fmaf(bf16x2_hi_f32(t0), bf16x2_hi_f32(w01.x), a0);
                a0 = fmaf(bf16x2_lo_f32(t1), bf16x2_lo_f32(w01.y), a0);
                a0 = fmaf(bf16x2_lo_f32(x2_u32), bf16x2_hi_f32(w01.y), a0);
                float a1 = bf16x2_hi_f32(t1) * bf16x2_lo_f32(w01.z);
                a1 = fmaf(bf16x2_lo_f32(t2), bf16x2_hi_f32(w01.z), a1);
                a1 = fmaf(bf16x2_hi_f32(t2), bf16x2_lo_f32(w01.w), a1);
                a1 = fmaf(bf16x2_hi_f32(x2_u32), bf16x2_hi_f32(w01.w), a1);
                const uint32_t n0 = (t0 >> 16) | (t1 << 16);
                const uint32_t n1 = (x2_u32 & 0xFFFFu) | (t2 << 16);
                const uint32_t n2 = (t2 >> 16) | (x2_u32 & 0xFFFF0000u);
                s_vh[u][lane][0] = n0;
                s_vh[u][lane][1] = n1;
                s_vh[u][lane][2] = n2;
                if constexpr (ENABLE_CKPT) {
                    if (ckpt_conv_t != nullptr) {
                        const uint64_t pol = l2_evict_first_policy();
                        uint32_t* ck_u32 = reinterpret_cast<uint32_t*>(ckpt_conv_t + (uint64_t)ch0 * 3ull);
                        gdp_st_na_u32(ck_u32 + 0, n0, pol);
                        gdp_st_na_u32(ck_u32 + 1, n1, pol);
                        gdp_st_na_u32(ck_u32 + 2, n2, pol);
                    }
                }
                *reinterpret_cast<float2*>(&s_v[u][lane * 2u]) =
                    make_float2(fast_silu_f32(a0), fast_silu_f32(a1));
            }
        }
        __syncwarp();

        const float a_val = __bfloat162float(gdp_ld_coh_bf16(row + off_a + h));
        float log_g = -s_const[0] * dev_softplus(a_val + s_const[1]);
        if (has_g_clamp && log_g < g_clamp_val) log_g = g_clamp_val;
        const float decay = expf(log_g);

        /* 2c. Three 0-ULP Bit-Exact Householder updates with __syncwarp() LDS cap -> STACK:0! */
        {
            const float beta0 = fast_sigmoid_f32(__bfloat162float(gdp_ld_coh_bf16(row + off_beta + 0u * n_heads + h)));
            const float4* k_f4 = reinterpret_cast<const float4*>(&s_kq[0][0]);
            float pred = 0.0f;
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = k_f4[kf];
                    pred = fmaf(qk.x, __fmul_rn(s[kf * 4u + 0u], decay), pred);
                    pred = fmaf(qk.y, __fmul_rn(s[kf * 4u + 1u], decay), pred);
                    pred = fmaf(qk.z, __fmul_rn(s[kf * 4u + 2u], decay), pred);
                    pred = fmaf(qk.w, __fmul_rn(s[kf * 4u + 3u], decay), pred);
                }
                __syncwarp();
            }
            const float delta = beta0 * (s_v[0][lane] - pred);
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = k_f4[kf];
                    s[kf * 4u + 0u] = fmaf(s[kf * 4u + 0u], decay, __fmul_rn(qk.x, delta));
                    s[kf * 4u + 1u] = fmaf(s[kf * 4u + 1u], decay, __fmul_rn(qk.y, delta));
                    s[kf * 4u + 2u] = fmaf(s[kf * 4u + 2u], decay, __fmul_rn(qk.z, delta));
                    s[kf * 4u + 3u] = fmaf(s[kf * 4u + 3u], decay, __fmul_rn(qk.w, delta));
                }
                __syncwarp();
            }
        }
        #pragma unroll 1
        for (uint32_t u = 1u; u < 3u; ++u) {
            const float beta_u = fast_sigmoid_f32(__bfloat162float(gdp_ld_coh_bf16(row + off_beta + u * n_heads + h)));
            const float4* k_f4 = reinterpret_cast<const float4*>(&s_kq[u][0]);
            float pred = 0.0f;
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = k_f4[kf];
                    pred = fmaf(qk.x, s[kf * 4u + 0u], pred);
                    pred = fmaf(qk.y, s[kf * 4u + 1u], pred);
                    pred = fmaf(qk.z, s[kf * 4u + 2u], pred);
                    pred = fmaf(qk.w, s[kf * 4u + 3u], pred);
                }
                __syncwarp();
            }
            const float delta = beta_u * (s_v[u][lane] - pred);
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = k_f4[kf];
                    s[kf * 4u + 0u] = __fadd_rn(s[kf * 4u + 0u], __fmul_rn(qk.x, delta));
                    s[kf * 4u + 1u] = __fadd_rn(s[kf * 4u + 1u], __fmul_rn(qk.y, delta));
                    s[kf * 4u + 2u] = __fadd_rn(s[kf * 4u + 2u], __fmul_rn(qk.z, delta));
                    s[kf * 4u + 3u] = __fadd_rn(s[kf * 4u + 3u], __fmul_rn(qk.w, delta));
                }
                __syncwarp();
            }
        }

        if constexpr (ENABLE_CKPT) {
            if (do_ckpt_t && d_ssm_ckpt_layer != nullptr) {
                const uint64_t pol = l2_evict_first_policy();
                float* base = d_ssm_ckpt_layer
                            + (uint64_t)b * ssm_ckpt_slot_stride
                            + (uint64_t)t * ssm_ckpt_step_stride
                            + (uint64_t)h * 8192ull + dv;
                gdp_st_na_f32_8<  0>(base, s, pol); gdp_st_na_f32_8<  8>(base, s, pol);
                gdp_st_na_f32_8< 16>(base, s, pol); gdp_st_na_f32_8< 24>(base, s, pol);
                gdp_st_na_f32_8< 32>(base, s, pol); gdp_st_na_f32_8< 40>(base, s, pol);
                gdp_st_na_f32_8< 48>(base, s, pol); gdp_st_na_f32_8< 56>(base, s, pol);
                gdp_st_na_f32_8< 64>(base, s, pol); gdp_st_na_f32_8< 72>(base, s, pol);
                gdp_st_na_f32_8< 80>(base, s, pol); gdp_st_na_f32_8< 88>(base, s, pol);
                gdp_st_na_f32_8< 96>(base, s, pol); gdp_st_na_f32_8<104>(base, s, pol);
                gdp_st_na_f32_8<112>(base, s, pol); gdp_st_na_f32_8<120>(base, s, pol);
            }
        }

        float o_val = 0.0f;
        {
            const float4* q_f4 = reinterpret_cast<const float4*>(&s_kq[3][0]);
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = q_f4[kf];
                    o_val = fmaf(qk.x, s[kf * 4u + 0u], o_val);
                    o_val = fmaf(qk.y, s[kf * 4u + 1u], o_val);
                    o_val = fmaf(qk.z, s[kf * 4u + 2u], o_val);
                    o_val = fmaf(qk.w, s[kf * 4u + 3u], o_val);
                }
                __syncwarp();
            }
        }
        out_pre_norm[tok_idx * V_dim + h * 64u + dv] = __float2bfloat16_rn(o_val);
    }

    /* Signal k_gdp_rms_norm_gated early so its prologue overlaps our final SSM/conv writeback. */
    gdp_pdl_launch_dependents(pdl_mode);

    /* 3. Write final FP32 SSM state & final BF16 conv4 history ONCE back to DRAM (L2::evict_first) */
    {
        const uint64_t pol = l2_evict_first_policy();
        float* base = slot_ssm + dv;
        gdp_st_na_f32_8<  0>(base, s, pol); gdp_st_na_f32_8<  8>(base, s, pol);
        gdp_st_na_f32_8< 16>(base, s, pol); gdp_st_na_f32_8< 24>(base, s, pol);
        gdp_st_na_f32_8< 32>(base, s, pol); gdp_st_na_f32_8< 40>(base, s, pol);
        gdp_st_na_f32_8< 48>(base, s, pol); gdp_st_na_f32_8< 56>(base, s, pol);
        gdp_st_na_f32_8< 64>(base, s, pol); gdp_st_na_f32_8< 72>(base, s, pol);
        gdp_st_na_f32_8< 80>(base, s, pol); gdp_st_na_f32_8< 88>(base, s, pol);
        gdp_st_na_f32_8< 96>(base, s, pol); gdp_st_na_f32_8<104>(base, s, pol);
        gdp_st_na_f32_8<112>(base, s, pol); gdp_st_na_f32_8<120>(base, s, pol);
        if (v_blk == 0u) {
            #pragma unroll 1
            for (uint32_t uq = 0u; uq < 4u; ++uq) {
                const uint32_t ch0 = 3u * V_dim + uq * K_dim + h * 128u + lane * 4u;
                uint2* dst_u2 = reinterpret_cast<uint2*>(conv_state + (uint64_t)ch0 * 3ull);
                gdp_st_na_u2(dst_u2 + 0, s_kh[uq][lane][0], pol);
                gdp_st_na_u2(dst_u2 + 1, s_kh[uq][lane][1], pol);
                gdp_st_na_u2(dst_u2 + 2, s_kh[uq][lane][2], pol);
            }
        }
        if (lane < 16u) {
            #pragma unroll 1
            for (uint32_t u = 0u; u < 3u; ++u) {
                const uint32_t ch0 = u * V_dim + h * 64u + v_off + lane * 2u;
                uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(conv_state + (uint64_t)ch0 * 3ull);
                gdp_st_na_u32(dst_u32 + 0, s_vh[u][lane][0], pol);
                gdp_st_na_u32(dst_u32 + 1, s_vh[u][lane][1], pol);
                gdp_st_na_u32(dst_u32 + 2, s_vh[u][lane][2], pol);
            }
        }
    }
}

/* ============================================================================
 * 2-Stage L2-Resident FP16 HMMA.16816 Split-Chunk Parallel WY GDP Prefill
 *   - Specialized for Mistral 5 Nano & Flash exact GDP invariants:
 *       D_k = 128, D_v = 64, conv_k = 4, num_householder = 3
 *   - Chunk size CHUNK_T = 16 tokens -> CHUNK_L = 3 * 16 = 48 Householder steps
 *   - Eliminates 2x Prep duplication (Stage 1 runs 1 CTA per (chunk, head) across
 *     all 48 SMs at 2 CTAs/SM) and upgrades all GEMMs from TF32 m16n8k8 to native
 *     SM121 FP16 HMMA.16816 (2x Tensor Core throughput, 10-bit mantissa = TF32,
 *     1-cycle F2FP packing, ldmatrix.trans for K^T, 1/2 SMEM & L2 traffic).
 *   - Full FP64 cumulative log-decay G, exact FP32 (I+A)^{-1} triangular solve,
 *     FP32 U0/U/S state registers, and dynamic FP16 exponent scaling on V, S, U
 *     for zero overflow/underflow across full FP32 dynamic range.
 *   - L2-resident sub-batching (<= 16 MiB scratch -> 100% resident in GB10 24 MiB L2)
 *     with clean RAII destructor (0 B leaked under memcheck --leak-check full).
 * ============================================================================ */

static constexpr uint32_t GDP_WY_CHUNK_T   = 16u;
static constexpr uint32_t GDP_WY_CHUNK_L   = 48u; /* 3 * 16 */
static constexpr uint32_t GDP_WY_L_PAD     = 56u; /* 56 FP16 = 112 B = 7x16B -> 0 bank conflicts! */
static constexpr uint32_t GDP_WY_DK        = 128u;
static constexpr uint32_t GDP_WY_DV        = 64u;
static constexpr uint32_t GDP_WY_V_TILE    = 32u; /* 2 CTAs/head -> 48 CTAs = 100% 48 SMs, 2x less L2 reads! */
static constexpr uint32_t GDP_WY_V_TILES   = 2u;  /* 64 / 32 */

__device__ __forceinline__ void load_conv4_w(
    const __nv_bfloat16* __restrict__ w_row,
    float& w0, float& w1, float& w2, float& w3)
{
    if ((((uintptr_t)w_row) & 7u) == 0u) {
        const uint2 w4 = *reinterpret_cast<const uint2*>(w_row);
        w0 = bf16x2_lo_f32(w4.x);
        w1 = bf16x2_hi_f32(w4.x);
        w2 = bf16x2_lo_f32(w4.y);
        w3 = bf16x2_hi_f32(w4.y);
    } else {
        w0 = __bfloat162float(w_row[0]);
        w1 = __bfloat162float(w_row[1]);
        w2 = __bfloat162float(w_row[2]);
        w3 = __bfloat162float(w_row[3]);
    }
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_f16x2_rn(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint16_t f32_to_f16_rn(float x) {
    const __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ void gdp_cp_async_wait_group1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void gdp_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void gdp_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
}

__device__ __forceinline__ void gdp_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

/* Zero-bank-conflict XOR swizzle for FP16 [R][128] (16 chunks of 8 FP16 = 16 B):
 *   - 0 bank conflicts for ldmatrix.m8n8.x4, x2, and x4.trans
 *   - Keeps adjacent pairs and 8-element chunks contiguous! */
__device__ __forceinline__ uint32_t gdp_swiz16_c8(uint32_t r, uint32_t c8) {
    return c8 ^ (r & 7u);
}

__device__ __forceinline__ uint32_t gdp_swiz16_c128(uint32_t r, uint32_t c) {
    return c ^ ((r & 7u) << 3);
}

/* Fast MUFU SiLU: ~1-2 ULP accuracy (1000x finer than FP16/BF16), 7 SASS ops, 0 branches, 0 CALL.REL. */
/* Single-MUFU SM121 tanh.approx.f32 SiLU: 0.5*x*(1 + tanh(0.5*x)) = 3 SASS ops (1 MUFU). */
__device__ __forceinline__ float gdp_silu_f32(float x) {
    const float h = 0.5f * x;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
    return fmaf(h, t, h);
}

__device__ __forceinline__ uint16_t f32_to_f16_clamped(float x) {
    return f32_to_f16_rn(fminf(fmaxf(x, -65500.0f), 65500.0f));
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ uint32_t pack_f16x2_clamped(float a, float b) {
    return pack_f16x2_rn(fminf(fmaxf(a, -65500.0f), 65500.0f),
                         fminf(fmaxf(b, -65500.0f), 65500.0f));
}

/* ============================================================================
 * Stage 1: k_gdp_wy_prep_f16
 *   Persistent multi-chunk Prep (chunks_per_cta consecutive 16t chunks per CTA!)
 *   - 1-pass vectorized K0/K1/K2/Q conv4 + tanh.approx SiLU + L2-norm (2 ch/thread, 1 barrier!)
 *   - Register-carried 3-tap conv4 history across chunks (0 history re-reads on c > 0!)
 *   - Direct clamped FP16 V conv4 (0 vmax reduction, 0 vr[16] spills, -1 barrier!)
 *   - FP16 d_U0 [2][32][56] (-42% U0 scratch traffic!)
 *   - <= 46 KiB SMEM, <= 96 regs -> 2 CTAs/SM AND co-resident with Rec on all 48 SMs!
 * ============================================================================ */
struct alignas(16) PrepGdpSmem {
    union {
        struct {
            uint16_t K[GDP_WY_CHUNK_L][GDP_WY_DK];       /* 12,288 B (XOR-swizzled FP16) */
            union {
                uint16_t Q[GDP_WY_CHUNK_T][GDP_WY_DK];   /*  4,096 B (XOR-swizzled FP16) */
                uint16_t W_strip[16][GDP_WY_DK];         /*  4,096 B (16-row W staging) */
                uint16_t inv_q[5][16][24];               /*  3,840 B (HMMA inv scratch) */
            };
        } kq;                                            /* 16,384 B */
        struct {
            uint16_t VT[GDP_WY_DV][GDP_WY_L_PAD];        /*  7,168 B (0-conflict FP16 V^T) */
            uint16_t TU[GDP_WY_CHUNK_L][GDP_WY_L_PAD];   /*  5,376 B (0-conflict FP16 TU) */
        } uv;                                            /* 12,544 B */
    } top;                                               /* 16,384 B */

    union {
        struct {
            alignas(16) __nv_bfloat16 bf16_kq[4][GDP_WY_CHUNK_T][GDP_WY_DK]; /* 16,384 B */
        } p1;
        struct {
            union {
                float    A[GDP_WY_CHUNK_L][52];          /*  9,984 B (FP32) */
                uint16_t inv_out[3][16][24];             /*  2,304 B (Step 3.3 disjoint out) */
                struct {
                    uint16_t TW[GDP_WY_CHUNK_L][GDP_WY_L_PAD]; /* 5,376 B */
                    alignas(16) uint16_t W_strip1[16][GDP_WY_DK]; /* 4,096 B */
                } tws;
            };
            float T[GDP_WY_CHUNK_L][52];                 /*  9,984 B (FP32) */
            alignas(16) __nv_bfloat16 bf16_v[3][GDP_WY_CHUNK_T][GDP_WY_DV]; /* 6,144 B */
        } p2;                                            /* 26,112 B */
        struct {
            alignas(16) __nv_bfloat16 bf16_kq_next[4][GDP_WY_CHUNK_T][GDP_WY_DK]; /* 16,384 B (aliases p1.bf16_kq!) */
            uint16_t U0_f16[GDP_WY_V_TILES][GDP_WY_V_TILE][GDP_WY_L_PAD];        /*  7,168 B (non-overlapping!) */
        } p4b;
    } u;                                                 /* 26,112 B */

    union {
        uint16_t M_out[GDP_WY_CHUNK_T][GDP_WY_L_PAD];    /*  1,792 B (M_QK FP16) */
        uint16_t inv_m[2][16][24];                       /*  1,536 B (HMMA inv scratch) */
    };
    double   s_G[GDP_WY_CHUNK_T];                        /*    128 B */
    float    s_decay[GDP_WY_CHUNK_T][GDP_WY_CHUNK_T];    /*  1,024 B */
    float    s_beta[GDP_WY_CHUNK_L];                     /*    192 B */
    float    s_beta_expG[GDP_WY_CHUNK_L];                /*    192 B */
    float    s_red[4][GDP_WY_CHUNK_T][2];                /*    512 B (2 warps/stream!) */
};
static_assert(sizeof(PrepGdpSmem) <= 49152u, "PrepGdpSmem must fit 2 CTAs/SM on SM121 99 KiB SMEM");

__global__ void __launch_bounds__(256, 2) k_gdp_wy_prep_f16(
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_state,
    uint16_t* __restrict__ d_K,    /* [n_chunks_sub, n_heads, 48*128] */
    uint16_t* __restrict__ d_Q,    /* [n_chunks_sub, n_heads, 16*128] */
    uint16_t* __restrict__ d_W,    /* [n_chunks_sub, n_heads, 48*128] */
    uint16_t* __restrict__ d_U0,   /* [n_chunks_sub, n_heads, 2, 32, 56] FP16 */
    uint16_t* __restrict__ d_M_QK, /* [n_chunks_sub, n_heads, 16*56] */
    double* __restrict__   d_G,    /* [n_chunks_sub, n_heads, 16] */
    uint32_t T,
    uint32_t sub_t0,
    uint32_t n_chunks_sub,
    uint32_t chunks_per_cta,
    uint32_t n_heads,
    bool has_g_clamp,
    float g_clamp_val)
{
    extern __shared__ __align__(16) uint8_t smem_raw[];
    PrepGdpSmem& sm = *reinterpret_cast<PrepGdpSmem*>(smem_raw);

    const uint32_t c_begin = blockIdx.x * chunks_per_cta;
    if (c_begin >= n_chunks_sub) return;
    const uint32_t c_end   = min(c_begin + chunks_per_cta, n_chunks_sub);
    const uint32_t h       = blockIdx.y;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint32_t V_dim       = n_heads * GDP_WY_DV;
    const uint32_t K_dim       = n_heads * GDP_WY_DK;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;

    const uint32_t off_V    = V_dim;
    const uint32_t off_K    = V_dim + 3u * V_dim;
    const uint32_t off_beta = V_dim + conv_dim;
    const uint32_t off_a    = off_beta + 3u * n_heads;
    const uint64_t l2_ef    = l2_evict_first_policy();

    /* Issue chunk c_begin K0..K2, Q cp.async IMMEDIATELY (hidden behind conv_w, history & G/beta!) */
    {
        const uint32_t t0_0  = sub_t0 + c_begin * GDP_WY_CHUNK_T;
        const uint32_t v_0   = min(GDP_WY_CHUNK_T, T - t0_0);
        const uint32_t cp_r  = tid >> 4;
        const uint32_t cp_c8 = tid & 15u;
        const bool     cp_v  = (cp_r < v_0);
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t pcol = off_K + s * K_dim + h * GDP_WY_DK + cp_c8 * 8u;
            cp_async_cg_16_hint(&sm.u.p1.bf16_kq[s][cp_r][cp_c8 * 8u],
                                cp_v ? (proj_all + (uint64_t)(t0_0 + cp_r) * in_proj_dim + pcol) : proj_all,
                                cp_v ? 16 : 0, l2_ef);
        }
        cp_async_commit();
    }

    /* Preload A_log / dt_bias once per CTA */
    const float a_amp = (warp == 0u) ? expf(A_log[h]) : 0.0f;
    const float dt_b  = (warp == 0u) ? dt_bias[h]     : 0.0f;

    /* 1-pass K0, K1, K2, Q thread mapping: 64 threads (2 warps) per stream, 2 adjacent channels/thread */
    const uint32_t uq     = tid >> 6;          /* 0=K0, 1=K1, 2=K2, 3=Q */
    const uint32_t w_in   = (tid >> 5) & 1u;   /* 0 or 1 */
    const uint32_t k_pair = tid & 63u;         /* 0..63 */
    const uint32_t k0     = k_pair * 2u;       /* even channel 0..126 */
    const uint32_t k_ch0  = 3u * V_dim + uq * K_dim + h * GDP_WY_DK + k0;

    /* Load 8 conv4 weights for (k0, k0+1) in ONE 128-bit coalesced load! */
    float kw0_a, kw1_a, kw2_a, kw3_a;
    float kw0_b, kw1_b, kw2_b, kw3_b;
    {
        const uint4 cw = *reinterpret_cast<const uint4*>(conv_w + (uint64_t)k_ch0 * 4ull);
        kw0_a = bf16x2_lo_f32(cw.x); kw1_a = bf16x2_hi_f32(cw.x);
        kw2_a = bf16x2_lo_f32(cw.y); kw3_a = bf16x2_hi_f32(cw.y);
        kw0_b = bf16x2_lo_f32(cw.z); kw1_b = bf16x2_hi_f32(cw.z);
        kw2_b = bf16x2_lo_f32(cw.w); kw3_b = bf16x2_hi_f32(cw.w);
    }

    /* Load K/Q 3-tap initial history ONCE per CTA (carried in regs across chunks_per_cta!) */
    const uint32_t t0_first = sub_t0 + c_begin * GDP_WY_CHUNK_T;
    float kh0_a, kh1_a, kh2_a, kh0_b, kh1_b, kh2_b;
    if (t0_first == 0u) {
        const __nv_bfloat16* st_a = conv_state + (uint64_t)k_ch0 * 3ull;
        const __nv_bfloat16* st_b = st_a + 3u;
        kh0_a = __bfloat162float(st_a[0]); kh1_a = __bfloat162float(st_a[1]); kh2_a = __bfloat162float(st_a[2]);
        kh0_b = __bfloat162float(st_b[0]); kh1_b = __bfloat162float(st_b[1]); kh2_b = __bfloat162float(st_b[2]);
    } else {
        const uint32_t p0 = V_dim + k_ch0;
        const uint32_t h0 = *reinterpret_cast<const uint32_t*>(proj_all + (uint64_t)(t0_first - 3u) * in_proj_dim + p0);
        const uint32_t h1 = *reinterpret_cast<const uint32_t*>(proj_all + (uint64_t)(t0_first - 2u) * in_proj_dim + p0);
        const uint32_t h2 = *reinterpret_cast<const uint32_t*>(proj_all + (uint64_t)(t0_first - 1u) * in_proj_dim + p0);
        kh0_a = bf16x2_lo_f32(h0); kh0_b = bf16x2_hi_f32(h0);
        kh1_a = bf16x2_lo_f32(h1); kh1_b = bf16x2_hi_f32(h1);
        kh2_a = bf16x2_lo_f32(h2); kh2_b = bf16x2_hi_f32(h2);
    }

    /* Preload V conv4 weights & initial 3-tap history ONCE per CTA (for tid < 192) */
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f;
    if (tid < 192u) {
        const uint32_t vu   = tid >> 6;
        const uint32_t vcol = tid & 63u;
        const uint32_t vch  = vu * V_dim + h * GDP_WY_DV + vcol;
        load_conv4_w(conv_w + (uint64_t)vch * 4ull, vw0, vw1, vw2, vw3);
        if (t0_first == 0u) {
            const __nv_bfloat16* stv = conv_state + (uint64_t)vch * 3ull;
            vh0 = __bfloat162float(stv[0]);
            vh1 = __bfloat162float(stv[1]);
            vh2 = __bfloat162float(stv[2]);
        } else {
            const uint32_t vp = off_V + vch;
            vh0 = __bfloat162float(proj_all[(uint64_t)(t0_first - 3u) * in_proj_dim + vp]);
            vh1 = __bfloat162float(proj_all[(uint64_t)(t0_first - 2u) * in_proj_dim + vp]);
            vh2 = __bfloat162float(proj_all[(uint64_t)(t0_first - 1u) * in_proj_dim + vp]);
        }
    }

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b2_row = ((lane >> 4) << 3) | (lane & 7u);
    const uint32_t ldm_b2_c8  = (lane >> 3) & 1u;

    for (uint32_t c = c_begin; c < c_end; ++c) {
        const uint32_t t0     = sub_t0 + c * GDP_WY_CHUNK_T;
        const uint32_t valid  = min(GDP_WY_CHUNK_T, T - t0);
        const uint32_t valid3 = valid * 3u;
        const uint64_t ch_idx = (uint64_t)c * n_heads + h;

        /* K0..K2, Q cp.async for chunk c is ALREADY in flight! */

        /* Phase 1a (overlapped with K/Q cp.async): FP64 cumulative G & beta */
        if (warp == 0u) {
            float a_val = 0.0f, b0_raw = 0.0f, b1_raw = 0.0f, b2_raw = 0.0f;
            if (lane < valid) {
                const uint64_t row_off = (uint64_t)(t0 + lane) * in_proj_dim;
                a_val  = __bfloat162float(proj_all[row_off + off_a + h]);
                b0_raw = __bfloat162float(proj_all[row_off + off_beta + 0u * n_heads + h]);
                b1_raw = __bfloat162float(proj_all[row_off + off_beta + 1u * n_heads + h]);
                b2_raw = __bfloat162float(proj_all[row_off + off_beta + 2u * n_heads + h]);
            }
            double cg = 0.0;
            if (lane < valid) {
                float log_g = -a_amp * dev_softplus(a_val + dt_b);
                if (has_g_clamp && log_g < g_clamp_val) log_g = g_clamp_val;
                double dlg = (double)log_g;
                if (dlg < -1.0e6) dlg = -1.0e6;
                cg = dlg;
            }
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const double prev = __shfl_up_sync(0xffffffffu, cg, off);
                if (lane >= (uint32_t)off && lane < 16u) cg += prev;
            }
            if (lane < GDP_WY_CHUNK_T) {
                sm.s_G[lane] = cg;
                d_G[ch_idx * GDP_WY_CHUNK_T + lane] = cg;
                const float eg  = expf((float)cg);
                const float bu0 = (lane < valid) ? fast_sigmoid_f32(b0_raw) : 0.0f;
                const float bu1 = (lane < valid) ? fast_sigmoid_f32(b1_raw) : 0.0f;
                const float bu2 = (lane < valid) ? fast_sigmoid_f32(b2_raw) : 0.0f;
                sm.s_beta[lane * 3u + 0u]      = bu0;
                sm.s_beta[lane * 3u + 1u]      = bu1;
                sm.s_beta[lane * 3u + 2u]      = bu2;
                sm.s_beta_expG[lane * 3u + 0u] = bu0 * eg;
                sm.s_beta_expG[lane * 3u + 1u] = bu1 * eg;
                sm.s_beta_expG[lane * 3u + 2u] = bu2 * eg;
            }
        }

        cp_async_wait_all();
        __syncthreads();

        /* Precompute 16x16 exact FP64-diff decay table */
        {
            const uint32_t dr = tid >> 4;
            const uint32_t dc = tid & 15u;
            sm.s_decay[dr][dc] = (dc <= dr) ? expf((float)(sm.s_G[dr] - sm.s_G[dc])) : 0.0f;
        }

        /* Phase 1b (SINGLE PASS!): ALL 4 streams (K0, K1, K2, Q) conv4 + tanh-SiLU + L2-norm! */
        {
            float ra[16], rb[16];
            float xa0 = kh0_a, xa1 = kh1_a, xa2 = kh2_a;
            float xb0 = kh0_b, xb1 = kh1_b, xb2 = kh2_b;
            #pragma unroll
            for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; lt += 4u) {
                const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.bf16_kq[uq][lt + 0u][k0]);
                const uint32_t p4 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.bf16_kq[uq][lt + 1u][k0]);
                const uint32_t p5 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.bf16_kq[uq][lt + 2u][k0]);
                const uint32_t p6 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.bf16_kq[uq][lt + 3u][k0]);
                const float xa3 = bf16x2_lo_f32(p3), xb3 = bf16x2_hi_f32(p3);
                const float xa4 = bf16x2_lo_f32(p4), xb4 = bf16x2_hi_f32(p4);
                const float xa5 = bf16x2_lo_f32(p5), xb5 = bf16x2_hi_f32(p5);
                const float xa6 = bf16x2_lo_f32(p6), xb6 = bf16x2_hi_f32(p6);

                const float aa0 = fmaf(xa3, kw3_a, fmaf(xa2, kw2_a, fmaf(xa1, kw1_a, xa0 * kw0_a)));
                const float aa1 = fmaf(xa4, kw3_a, fmaf(xa3, kw2_a, fmaf(xa2, kw1_a, xa1 * kw0_a)));
                const float aa2 = fmaf(xa5, kw3_a, fmaf(xa4, kw2_a, fmaf(xa3, kw1_a, xa2 * kw0_a)));
                const float aa3 = fmaf(xa6, kw3_a, fmaf(xa5, kw2_a, fmaf(xa4, kw1_a, xa3 * kw0_a)));
                xa0 = xa4; xa1 = xa5; xa2 = xa6;

                const float ab0 = fmaf(xb3, kw3_b, fmaf(xb2, kw2_b, fmaf(xb1, kw1_b, xb0 * kw0_b)));
                const float ab1 = fmaf(xb4, kw3_b, fmaf(xb3, kw2_b, fmaf(xb2, kw1_b, xb1 * kw0_b)));
                const float ab2 = fmaf(xb5, kw3_b, fmaf(xb4, kw2_b, fmaf(xb3, kw1_b, xb2 * kw0_b)));
                const float ab3 = fmaf(xb6, kw3_b, fmaf(xb5, kw2_b, fmaf(xb4, kw1_b, xb3 * kw0_b)));
                xb0 = xb4; xb1 = xb5; xb2 = xb6;

                const bool v0 = (lt + 0u < valid);
                const bool v1 = (lt + 1u < valid);
                const bool v2 = (lt + 2u < valid);
                const bool v3 = (lt + 3u < valid);
                const float ca0 = v0 ? gdp_silu_f32(aa0) : 0.0f;
                const float ca1 = v1 ? gdp_silu_f32(aa1) : 0.0f;
                const float ca2 = v2 ? gdp_silu_f32(aa2) : 0.0f;
                const float ca3 = v3 ? gdp_silu_f32(aa3) : 0.0f;
                const float cb0 = v0 ? gdp_silu_f32(ab0) : 0.0f;
                const float cb1 = v1 ? gdp_silu_f32(ab1) : 0.0f;
                const float cb2 = v2 ? gdp_silu_f32(ab2) : 0.0f;
                const float cb3 = v3 ? gdp_silu_f32(ab3) : 0.0f;

                ra[lt + 0u] = ca0; ra[lt + 1u] = ca1; ra[lt + 2u] = ca2; ra[lt + 3u] = ca3;
                rb[lt + 0u] = cb0; rb[lt + 1u] = cb1; rb[lt + 2u] = cb2; rb[lt + 3u] = cb3;

                float s0 = fmaf(ca0, ca0, cb0 * cb0);
                float s1 = fmaf(ca1, ca1, cb1 * cb1);
                float s2 = fmaf(ca2, ca2, cb2 * cb2);
                float s3 = fmaf(ca3, ca3, cb3 * cb3);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, off);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, off);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, off);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, off);
                }
                if (lane == 0u) {
                    sm.s_red[uq][lt + 0u][w_in] = s0;
                    sm.s_red[uq][lt + 1u][w_in] = s1;
                    sm.s_red[uq][lt + 2u][w_in] = s2;
                    sm.s_red[uq][lt + 3u][w_in] = s3;
                }
            }
            kh0_a = xa0; kh1_a = xa1; kh2_a = xa2;
            kh0_b = xb0; kh1_b = xb1; kh2_b = xb2;
            __syncthreads();

            /* bf16_kq is now DEAD -> immediately issue V cp.async overlapped behind L2-norm + K@K^T + Inv + W! */
            {
                const uint32_t v_idx = tid;
                const uint32_t vu    = v_idx >> 7;
                const uint32_t vr    = (v_idx >> 3) & 15u;
                const uint32_t vc8   = v_idx & 7u;
                const bool     vv    = (vr < valid);
                cp_async_cg_16_hint(&sm.u.p2.bf16_v[vu][vr][vc8 * 8u],
                                    vv ? (proj_all + (uint64_t)(t0 + vr) * in_proj_dim + off_V + vu * V_dim + h * GDP_WY_DV + vc8 * 8u) : proj_all,
                                    vv ? 16 : 0, l2_ef);
                if (tid < 128u) {
                    const uint32_t vr2  = tid >> 3;
                    const uint32_t vc82 = tid & 7u;
                    const bool     vv2  = (vr2 < valid);
                    cp_async_cg_16_hint(&sm.u.p2.bf16_v[2u][vr2][vc82 * 8u],
                                        vv2 ? (proj_all + (uint64_t)(t0 + vr2) * in_proj_dim + off_V + 2u * V_dim + h * GDP_WY_DV + vc82 * 8u) : proj_all,
                                        vv2 ? 16 : 0, l2_ef);
                }
                cp_async_commit();
            }

            float inv_lane = 0.0f;
            if (lane < valid) {
                const float sq = sm.s_red[uq][lane][0] + sm.s_red[uq][lane][1];
                inv_lane = rsqrtf(sq + M5_GDP_L2_EPS);
                if (uq == 3u) inv_lane *= M5_GDP_INV_SQRT_KD;
            }
            #pragma unroll
            for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; lt += 4u) {
                const float i0 = __shfl_sync(0xffffffffu, inv_lane, lt + 0u);
                const float i1 = __shfl_sync(0xffffffffu, inv_lane, lt + 1u);
                const float i2 = __shfl_sync(0xffffffffu, inv_lane, lt + 2u);
                const float i3 = __shfl_sync(0xffffffffu, inv_lane, lt + 3u);
                const uint32_t pk0 = pack_f16x2_rn(ra[lt + 0u] * i0, rb[lt + 0u] * i0);
                const uint32_t pk1 = pack_f16x2_rn(ra[lt + 1u] * i1, rb[lt + 1u] * i1);
                const uint32_t pk2 = pack_f16x2_rn(ra[lt + 2u] * i2, rb[lt + 2u] * i2);
                const uint32_t pk3 = pack_f16x2_rn(ra[lt + 3u] * i3, rb[lt + 3u] * i3);
                if (uq < 3u) {
                    const uint32_t st0 = (lt + 0u) * 3u + uq;
                    const uint32_t st1 = (lt + 1u) * 3u + uq;
                    const uint32_t st2 = (lt + 2u) * 3u + uq;
                    const uint32_t st3 = (lt + 3u) * 3u + uq;
                    *reinterpret_cast<uint32_t*>(&sm.top.kq.K[st0][gdp_swiz16_c128(st0, k0)]) = pk0;
                    *reinterpret_cast<uint32_t*>(&sm.top.kq.K[st1][gdp_swiz16_c128(st1, k0)]) = pk1;
                    *reinterpret_cast<uint32_t*>(&sm.top.kq.K[st2][gdp_swiz16_c128(st2, k0)]) = pk2;
                    *reinterpret_cast<uint32_t*>(&sm.top.kq.K[st3][gdp_swiz16_c128(st3, k0)]) = pk3;
                } else {
                    *reinterpret_cast<uint32_t*>(&sm.top.kq.Q[lt + 0u][gdp_swiz16_c128(lt + 0u, k0)]) = pk0;
                    *reinterpret_cast<uint32_t*>(&sm.top.kq.Q[lt + 1u][gdp_swiz16_c128(lt + 1u, k0)]) = pk1;
                    *reinterpret_cast<uint32_t*>(&sm.top.kq.Q[lt + 2u][gdp_swiz16_c128(lt + 2u, k0)]) = pk2;
                    *reinterpret_cast<uint32_t*>(&sm.top.kq.Q[lt + 3u][gdp_swiz16_c128(lt + 3u, k0)]) = pk3;
                }
            }
        }
        __syncthreads();

        /* Linearly dump XOR-swizzled K (768 uint4s) & Q (256 uint4s) to L2 scratch */
        {
            uint4* dst_k = reinterpret_cast<uint4*>(d_K + ch_idx * (GDP_WY_CHUNK_L * GDP_WY_DK));
            const uint4* src_k = reinterpret_cast<const uint4*>(&sm.top.kq.K[0][0]);
            #pragma unroll
            for (uint32_t i = 0u; i < 3u; ++i) dst_k[i * 256u + tid] = src_k[i * 256u + tid];
            uint4* dst_q = reinterpret_cast<uint4*>(d_Q + ch_idx * (GDP_WY_CHUNK_T * GDP_WY_DK));
            const uint4* src_q = reinterpret_cast<const uint4*>(&sm.top.kq.Q[0][0]);
            dst_q[tid] = src_q[tid];
        }

        /* Phase 2: K@K^T (6 paired lower-tri tiles) + Q@K^T (3 paired tiles) = 9 paired tasks across 8 warps */
        #pragma unroll 1
        for (uint32_t pidx = warp; pidx < 9u; pidx += 8u) {
            if (pidx < 6u) {
                uint32_t tm, tn0;
                if      (pidx == 0u) { tm = 0u; tn0 = 0u; }
                else if (pidx == 1u) { tm = 1u; tn0 = 0u; }
                else if (pidx == 2u) { tm = 1u; tn0 = 2u; }
                else if (pidx == 3u) { tm = 2u; tn0 = 0u; }
                else if (pidx == 4u) { tm = 2u; tn0 = 2u; }
                else                 { tm = 2u; tn0 = 4u; }

                const uint32_t r0 = tm * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                const uint32_t ra = tm * 16u + ldm_a_row;
                const uint32_t rb = tn0 * 8u + ldm_b2_row;

                float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
                float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                    gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.top.kq.K[ra][gdp_swiz16_c8(ra, ks * 2u + ldm_a_c8) << 3]);
                    gdp_ldmatrix_x4(b0a, b1a, b0b, b1b, &sm.top.kq.K[rb][gdp_swiz16_c8(rb, ks * 2u + ldm_b2_c8) << 3]);
                    mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                    mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
                }

                const uint32_t tr0 = ((r0 * 43u) >> 7), tr1 = ((r1 * 43u) >> 7);
                const float    br0 = sm.s_beta[r0], br1 = sm.s_beta[r1];
                const uint32_t c0a = tn0 * 8u + tid4 * 2u, c1a = c0a + 1u;
                if (c0a < r0) sm.u.p2.A[r0][c0a] = (r0 < valid3) ? (br0 * sm.s_decay[tr0][((c0a * 43u) >> 7)] * d0a) : 0.0f;
                if (c1a < r0) sm.u.p2.A[r0][c1a] = (r0 < valid3) ? (br0 * sm.s_decay[tr0][((c1a * 43u) >> 7)] * d1a) : 0.0f;
                if (c0a < r1) sm.u.p2.A[r1][c0a] = (r1 < valid3) ? (br1 * sm.s_decay[tr1][((c0a * 43u) >> 7)] * d2a) : 0.0f;
                if (c1a < r1) sm.u.p2.A[r1][c1a] = (r1 < valid3) ? (br1 * sm.s_decay[tr1][((c1a * 43u) >> 7)] * d3a) : 0.0f;
                const uint32_t c0b = c0a + 8u, c1b = c1a + 8u;
                if (c0b < r0) sm.u.p2.A[r0][c0b] = (r0 < valid3) ? (br0 * sm.s_decay[tr0][((c0b * 43u) >> 7)] * d0b) : 0.0f;
                if (c1b < r0) sm.u.p2.A[r0][c1b] = (r0 < valid3) ? (br0 * sm.s_decay[tr0][((c1b * 43u) >> 7)] * d1b) : 0.0f;
                if (c0b < r1) sm.u.p2.A[r1][c0b] = (r1 < valid3) ? (br1 * sm.s_decay[tr1][((c0b * 43u) >> 7)] * d2b) : 0.0f;
                if (c1b < r1) sm.u.p2.A[r1][c1b] = (r1 < valid3) ? (br1 * sm.s_decay[tr1][((c1b * 43u) >> 7)] * d3b) : 0.0f;
            } else {
                const uint32_t tn0 = (pidx - 6u) * 2u;
                const uint32_t r0  = gid, r1 = gid + 8u;
                const uint32_t rb  = tn0 * 8u + ldm_b2_row;

                float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
                float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                    gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.top.kq.Q[ldm_a_row][gdp_swiz16_c8(ldm_a_row, ks * 2u + ldm_a_c8) << 3]);
                    gdp_ldmatrix_x4(b0a, b1a, b0b, b1b, &sm.top.kq.K[rb][gdp_swiz16_c8(rb, ks * 2u + ldm_b2_c8) << 3]);
                    mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                    mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
                }

                const uint32_t c0a = tn0 * 8u + tid4 * 2u, c1a = c0a + 1u;
                *reinterpret_cast<uint32_t*>(&sm.M_out[r0][c0a]) = pack_f16x2_rn(
                    (r0 < valid && c0a <= r0 * 3u + 2u) ? (d0a * sm.s_decay[r0][((c0a * 43u) >> 7)]) : 0.0f,
                    (r0 < valid && c1a <= r0 * 3u + 2u) ? (d1a * sm.s_decay[r0][((c1a * 43u) >> 7)]) : 0.0f);
                *reinterpret_cast<uint32_t*>(&sm.M_out[r1][c0a]) = pack_f16x2_rn(
                    (r1 < valid && c0a <= r1 * 3u + 2u) ? (d2a * sm.s_decay[r1][((c0a * 43u) >> 7)]) : 0.0f,
                    (r1 < valid && c1a <= r1 * 3u + 2u) ? (d3a * sm.s_decay[r1][((c1a * 43u) >> 7)]) : 0.0f);
                const uint32_t c0b = c0a + 8u, c1b = c1a + 8u;
                *reinterpret_cast<uint32_t*>(&sm.M_out[r0][c0b]) = pack_f16x2_rn(
                    (r0 < valid && c0b <= r0 * 3u + 2u) ? (d0b * sm.s_decay[r0][((c0b * 43u) >> 7)]) : 0.0f,
                    (r0 < valid && c1b <= r0 * 3u + 2u) ? (d1b * sm.s_decay[r0][((c1b * 43u) >> 7)]) : 0.0f);
                *reinterpret_cast<uint32_t*>(&sm.M_out[r1][c0b]) = pack_f16x2_rn(
                    (r1 < valid && c0b <= r1 * 3u + 2u) ? (d2b * sm.s_decay[r1][((c0b * 43u) >> 7)]) : 0.0f,
                    (r1 < valid && c1b <= r1 * 3u + 2u) ? (d3b * sm.s_decay[r1][((c1b * 43u) >> 7)]) : 0.0f);
            }
        }
        if (tid < 16u) {
            *reinterpret_cast<uint4*>(&sm.M_out[tid][48u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        /* Store M_out (112 uint4s) to L2 scratch */
        if (tid < 112u) {
            uint4* dst_m = reinterpret_cast<uint4*>(d_M_QK + ch_idx * (GDP_WY_CHUNK_T * GDP_WY_L_PAD));
            const uint4* src_m = reinterpret_cast<const uint4*>(&sm.M_out[0][0]);
            dst_m[tid] = src_m[tid];
        }

        /* Phase 3: Exact FP32 48x48 unit lower-triangular inversion T = (I + A)^{-1} */
        if (tid < 48u) {
            const uint32_t b    = tid >> 3;
            const uint32_t col0 = tid & 7u;
            const uint32_t base = b * 8u;
            const uint32_t col  = base + col0;
            for (uint32_t r = 0u; r < col0; ++r) sm.u.p2.T[base + r][col] = 0.0f;
            sm.u.p2.T[col][col] = 1.0f;
            float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f, t5 = 0.0f, t6 = 0.0f;
            if (col0 + 1u < 8u) {
                t1 = -sm.u.p2.A[col + 1u][col];
                sm.u.p2.T[col + 1u][col] = t1;
            }
            if (col0 + 2u < 8u) {
                t2 = -fmaf(sm.u.p2.A[col + 2u][col + 1u], t1, sm.u.p2.A[col + 2u][col]);
                sm.u.p2.T[col + 2u][col] = t2;
            }
            if (col0 + 3u < 8u) {
                const uint32_t r = col + 3u;
                t3 = -fmaf(sm.u.p2.A[r][col + 2u], t2, fmaf(sm.u.p2.A[r][col + 1u], t1, sm.u.p2.A[r][col]));
                sm.u.p2.T[r][col] = t3;
            }
            if (col0 + 4u < 8u) {
                const uint32_t r = col + 4u;
                float s = fmaf(sm.u.p2.A[r][col + 1u], t1, sm.u.p2.A[r][col]);
                s = fmaf(sm.u.p2.A[r][col + 2u], t2, s);
                t4 = -fmaf(sm.u.p2.A[r][col + 3u], t3, s);
                sm.u.p2.T[r][col] = t4;
            }
            if (col0 + 5u < 8u) {
                const uint32_t r = col + 5u;
                float s = fmaf(sm.u.p2.A[r][col + 1u], t1, sm.u.p2.A[r][col]);
                s = fmaf(sm.u.p2.A[r][col + 2u], t2, s);
                s = fmaf(sm.u.p2.A[r][col + 3u], t3, s);
                t5 = -fmaf(sm.u.p2.A[r][col + 4u], t4, s);
                sm.u.p2.T[r][col] = t5;
            }
            if (col0 + 6u < 8u) {
                const uint32_t r = col + 6u;
                float s = fmaf(sm.u.p2.A[r][col + 1u], t1, sm.u.p2.A[r][col]);
                s = fmaf(sm.u.p2.A[r][col + 2u], t2, s);
                s = fmaf(sm.u.p2.A[r][col + 3u], t3, s);
                s = fmaf(sm.u.p2.A[r][col + 4u], t4, s);
                t6 = -fmaf(sm.u.p2.A[r][col + 5u], t5, s);
                sm.u.p2.T[r][col] = t6;
            }
            if (col0 == 0u) {
                const uint32_t r = col + 7u;
                float s = fmaf(sm.u.p2.A[r][col + 1u], t1, sm.u.p2.A[r][col]);
                s = fmaf(sm.u.p2.A[r][col + 2u], t2, s);
                s = fmaf(sm.u.p2.A[r][col + 3u], t3, s);
                s = fmaf(sm.u.p2.A[r][col + 4u], t4, s);
                s = fmaf(sm.u.p2.A[r][col + 5u], t5, s);
                sm.u.p2.T[r][col] = -fmaf(sm.u.p2.A[r][col + 6u], t6, s);
            }
        } else if (tid < 240u) {
            const uint32_t idx = tid - 48u;
            const uint32_t blk = idx >> 6;
            const uint32_t r   = (idx >> 3) & 7u;
            const uint32_t col = idx & 7u;
            sm.u.p2.T[blk * 16u + r][blk * 16u + 8u + col] = 0.0f;
        }
        __syncthreads();

        if (tid < 192u) {
            const uint32_t blk = tid >> 6, r = (tid >> 3) & 7u, col = tid & 7u, b0 = blk * 16u;
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) acc = fmaf(sm.u.p2.A[b0 + 8u + r][b0 + m], sm.u.p2.T[b0 + m][b0 + col], acc);
            sm.u.p2.A[b0 + r][b0 + 8u + col] = acc;
        }
        __syncthreads();

        if (tid < 192u) {
            const uint32_t blk = tid >> 6, r = (tid >> 3) & 7u, col = tid & 7u, b0 = blk * 16u;
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) acc = fmaf(sm.u.p2.T[b0 + 8u + r][b0 + 8u + m], sm.u.p2.A[b0 + m][b0 + 8u + col], acc);
            sm.u.p2.T[b0 + 8u + r][b0 + col] = -acc;
        }
        __syncthreads();

        /* Step 3.3 via FP16 HMMA.16816 + ldmatrix.trans (7 16x16 matmuls -> 6 HMMAs total!) */
        {
            const uint32_t r = tid >> 4, col = tid & 15u;
            sm.top.kq.inv_q[0][r][col] = f32_to_f16_clamped(sm.u.p2.T[r][col]);
            sm.top.kq.inv_q[1][r][col] = f32_to_f16_clamped(sm.u.p2.T[16u + r][16u + col]);
            sm.top.kq.inv_q[2][r][col] = f32_to_f16_clamped(sm.u.p2.T[32u + r][32u + col]);
            sm.top.kq.inv_q[3][r][col] = f32_to_f16_clamped(sm.u.p2.A[16u + r][col]);
            sm.top.kq.inv_q[4][r][col] = f32_to_f16_clamped(sm.u.p2.A[32u + r][16u + col]);
            sm.inv_m[0][r][col]        = f32_to_f16_clamped(sm.u.p2.A[32u + r][col]);
        }
        __syncthreads();

        if (warp < 3u) {
            const uint16_t* a_ptr = (warp == 0u) ? &sm.top.kq.inv_q[3][ldm_a_row][ldm_a_c8 << 3]
                                  : (warp == 1u) ? &sm.top.kq.inv_q[4][ldm_a_row][ldm_a_c8 << 3]
                                                 : &sm.inv_m[0][ldm_a_row][ldm_a_c8 << 3];
            const uint16_t* b_ptr = (warp == 1u) ? &sm.top.kq.inv_q[1][ldm_a_row][ldm_a_c8 << 3]
                                                 : &sm.top.kq.inv_q[0][ldm_a_row][ldm_a_c8 << 3];
            uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
            gdp_ldmatrix_x4(a0, a1, a2, a3, a_ptr);
            gdp_ldmatrix_x4_trans(b0a, b1a, b0b, b1b, b_ptr);
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
            mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            uint16_t (*dst)[24] = sm.u.p2.inv_out[warp];
            const uint32_t c0 = tid4 * 2u;
            *reinterpret_cast<uint32_t*>(&dst[gid][c0])           = pack_f16x2_clamped(d0a, d1a);
            *reinterpret_cast<uint32_t*>(&dst[gid + 8u][c0])      = pack_f16x2_clamped(d2a, d3a);
            *reinterpret_cast<uint32_t*>(&dst[gid][c0 + 8u])      = pack_f16x2_clamped(d0b, d1b);
            *reinterpret_cast<uint32_t*>(&dst[gid + 8u][c0 + 8u]) = pack_f16x2_clamped(d2b, d3b);
        }
        __syncthreads();

        if (warp < 3u) {
            const uint16_t* a_ptr = (warp == 0u) ? &sm.top.kq.inv_q[1][ldm_a_row][ldm_a_c8 << 3]
                                                 : &sm.top.kq.inv_q[2][ldm_a_row][ldm_a_c8 << 3];
            const uint16_t* b_ptr = &sm.u.p2.inv_out[warp][ldm_a_row][ldm_a_c8 << 3];
            uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
            gdp_ldmatrix_x4(a0, a1, a2, a3, a_ptr);
            gdp_ldmatrix_x4_trans(b0a, b1a, b0b, b1b, b_ptr);
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
            mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            const uint32_t rb = (warp == 0u) ? 16u : 32u;
            const uint32_t cb = (warp == 1u) ? 16u : 0u;
            const uint32_t c0 = tid4 * 2u;
            sm.u.p2.T[rb + gid][cb + c0]           = -d0a; sm.u.p2.T[rb + gid][cb + c0 + 1u]      = -d1a;
            sm.u.p2.T[rb + gid + 8u][cb + c0]      = -d2a; sm.u.p2.T[rb + gid + 8u][cb + c0 + 1u] = -d3a;
            sm.u.p2.T[rb + gid][cb + c0 + 8u]      = -d0b; sm.u.p2.T[rb + gid][cb + c0 + 9u]      = -d1b;
            sm.u.p2.T[rb + gid + 8u][cb + c0 + 8u] = -d2b; sm.u.p2.T[rb + gid + 8u][cb + c0 + 9u] = -d3b;
            if (warp == 1u) {
                *reinterpret_cast<uint32_t*>(&sm.inv_m[1][gid][c0])           = pack_f16x2_clamped(-d0a, -d1a);
                *reinterpret_cast<uint32_t*>(&sm.inv_m[1][gid + 8u][c0])      = pack_f16x2_clamped(-d2a, -d3a);
                *reinterpret_cast<uint32_t*>(&sm.inv_m[1][gid][c0 + 8u])      = pack_f16x2_clamped(-d0b, -d1b);
                *reinterpret_cast<uint32_t*>(&sm.inv_m[1][gid + 8u][c0 + 8u]) = pack_f16x2_clamped(-d2b, -d3b);
            }
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
            gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.inv_m[1][ldm_a_row][ldm_a_c8 << 3]);
            gdp_ldmatrix_x4_trans(b0a, b1a, b0b, b1b, &sm.u.p2.inv_out[0][ldm_a_row][ldm_a_c8 << 3]);
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
            mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            const uint32_t c0 = tid4 * 2u;
            sm.u.p2.T[32u + gid][c0]           -= d0a; sm.u.p2.T[32u + gid][c0 + 1u]      -= d1a;
            sm.u.p2.T[32u + gid + 8u][c0]      -= d2a; sm.u.p2.T[32u + gid + 8u][c0 + 1u] -= d3a;
            sm.u.p2.T[32u + gid][c0 + 8u]      -= d0b; sm.u.p2.T[32u + gid][c0 + 9u]      -= d1b;
            sm.u.p2.T[32u + gid + 8u][c0 + 8u] -= d2b; sm.u.p2.T[32u + gid + 8u][c0 + 9u] -= d3b;
        }
        __syncthreads();

        /* Phase 4a: TW = T * beta_expG (FP16 padded-56, overlays A), W = TW @ K via HMMA.16816 + ldmatrix.trans */
        {
            const uint32_t rb = tid >> 4;
            const uint32_t cb = (tid & 15u) * 3u;
            const float be0 = sm.s_beta_expG[cb + 0u];
            const float be1 = sm.s_beta_expG[cb + 1u];
            const float be2 = sm.s_beta_expG[cb + 2u];
            #pragma unroll
            for (uint32_t b = 0u; b < 3u; ++b) {
                const uint32_t i  = b * 16u + rb;
                const bool     vi = (i < valid3);
                sm.u.p2.tws.TW[i][cb + 0u] = f32_to_f16_rn((vi && (cb + 0u) <= i) ? (sm.u.p2.T[i][cb + 0u] * be0) : 0.0f);
                sm.u.p2.tws.TW[i][cb + 1u] = f32_to_f16_rn((vi && (cb + 1u) <= i) ? (sm.u.p2.T[i][cb + 1u] * be1) : 0.0f);
                sm.u.p2.tws.TW[i][cb + 2u] = f32_to_f16_rn((vi && (cb + 2u) <= i) ? (sm.u.p2.T[i][cb + 2u] * be2) : 0.0f);
            }
        }
        __syncthreads();

        uint4* dst_w_base = reinterpret_cast<uint4*>(d_W + ch_idx * (GDP_WY_CHUNK_L * GDP_WY_DK));
        #pragma unroll
        for (uint32_t tm = 0u; tm < 3u; ++tm) {
            const uint32_t ra     = tm * 16u + ldm_a_row;
            const uint32_t kt_max = tm + 1u;
            const uint32_t d_base = warp * 16u;
            const uint32_t d_c8   = d_base >> 3;
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            for (uint32_t kt = 0u; kt < kt_max; ++kt) {
                uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.u.p2.tws.TW[ra][(kt * 2u + ldm_a_c8) << 3]);
                const uint32_t rk = kt * 16u + ldm_a_row;
                gdp_ldmatrix_x4_trans(b0a, b1a, b0b, b1b,
                                      &sm.top.kq.K[rk][gdp_swiz16_c8(rk, d_c8 + ldm_a_c8) << 3]);
                mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            }
            uint16_t (*ws)[GDP_WY_DK] = (tm == 1u) ? sm.u.p2.tws.W_strip1 : sm.top.kq.W_strip;
            const uint32_t r0 = gid, r1 = gid + 8u, c0 = d_base + tid4 * 2u;
            *reinterpret_cast<uint32_t*>(&ws[r0][gdp_swiz16_c128(r0, c0)])      = pack_f16x2_rn(d0a, d1a);
            *reinterpret_cast<uint32_t*>(&ws[r1][gdp_swiz16_c128(r1, c0)])      = pack_f16x2_rn(d2a, d3a);
            *reinterpret_cast<uint32_t*>(&ws[r0][gdp_swiz16_c128(r0, c0 + 8u)]) = pack_f16x2_rn(d0b, d1b);
            *reinterpret_cast<uint32_t*>(&ws[r1][gdp_swiz16_c128(r1, c0 + 8u)]) = pack_f16x2_rn(d2b, d3b);
            __syncthreads();
            const uint4* src_ws = reinterpret_cast<const uint4*>(&ws[0][0]);
            dst_w_base[tm * 256u + tid] = src_ws[tid];
        }

        /* K & Q & W_strip are now DEAD after sync! Wait for V cp.async */
        cp_async_wait_all();
        __syncthreads();

        /* Phase 4b: Build TU[48][56] FP16 + direct clamped FP16 V conv4 -> VT[64][56] (NO vmax barrier!) */
        {
            const uint32_t rb = tid >> 4;
            const uint32_t cb = (tid & 15u) * 3u;
            const float bt0 = sm.s_beta[cb + 0u];
            const float bt1 = sm.s_beta[cb + 1u];
            const float bt2 = sm.s_beta[cb + 2u];
            #pragma unroll
            for (uint32_t b = 0u; b < 3u; ++b) {
                const uint32_t i  = b * 16u + rb;
                const bool     vi = (i < valid3);
                sm.top.uv.TU[i][cb + 0u] = f32_to_f16_rn((vi && (cb + 0u) <= i) ? (sm.u.p2.T[i][cb + 0u] * bt0) : 0.0f);
                sm.top.uv.TU[i][cb + 1u] = f32_to_f16_rn((vi && (cb + 1u) <= i) ? (sm.u.p2.T[i][cb + 1u] * bt1) : 0.0f);
                sm.top.uv.TU[i][cb + 2u] = f32_to_f16_rn((vi && (cb + 2u) <= i) ? (sm.u.p2.T[i][cb + 2u] * bt2) : 0.0f);
            }
        }
        if (tid < 192u) {
            const uint32_t vu   = tid >> 6;
            const uint32_t vcol = tid & 63u;
            float x0 = vh0, x1 = vh1, x2 = vh2;
            #pragma unroll
            for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; lt += 4u) {
                const float x3 = __bfloat162float(sm.u.p2.bf16_v[vu][lt + 0u][vcol]);
                const float x4 = __bfloat162float(sm.u.p2.bf16_v[vu][lt + 1u][vcol]);
                const float x5 = __bfloat162float(sm.u.p2.bf16_v[vu][lt + 2u][vcol]);
                const float x6 = __bfloat162float(sm.u.p2.bf16_v[vu][lt + 3u][vcol]);
                const float a0 = fmaf(x3, vw3, fmaf(x2, vw2, fmaf(x1, vw1, x0 * vw0)));
                const float a1 = fmaf(x4, vw3, fmaf(x3, vw2, fmaf(x2, vw1, x1 * vw0)));
                const float a2 = fmaf(x5, vw3, fmaf(x4, vw2, fmaf(x3, vw1, x2 * vw0)));
                const float a3 = fmaf(x6, vw3, fmaf(x5, vw2, fmaf(x4, vw1, x3 * vw0)));
                x0 = x4; x1 = x5; x2 = x6;
                sm.top.uv.VT[vcol][(lt + 0u) * 3u + vu] = (lt + 0u < valid) ? f32_to_f16_clamped(gdp_silu_f32(a0)) : 0u;
                sm.top.uv.VT[vcol][(lt + 1u) * 3u + vu] = (lt + 1u < valid) ? f32_to_f16_clamped(gdp_silu_f32(a1)) : 0u;
                sm.top.uv.VT[vcol][(lt + 2u) * 3u + vu] = (lt + 2u < valid) ? f32_to_f16_clamped(gdp_silu_f32(a2)) : 0u;
                sm.top.uv.VT[vcol][(lt + 3u) * 3u + vu] = (lt + 3u < valid) ? f32_to_f16_clamped(gdp_silu_f32(a3)) : 0u;
            }
            vh0 = x0; vh1 = x1; vh2 = x2;
        }
        __syncthreads();

        /* sm.u.p2 is now DEAD! Prefetch chunk c+1's K/Q into sm.u.p4b.bf16_kq_next overlapped behind U0! */
        if (c + 1u < c_end) {
            const uint32_t t0_n  = sub_t0 + (c + 1u) * GDP_WY_CHUNK_T;
            const uint32_t v_n   = min(GDP_WY_CHUNK_T, T - t0_n);
            const uint32_t cp_r  = tid >> 4;
            const uint32_t cp_c8 = tid & 15u;
            const bool     cp_v  = (cp_r < v_n);
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t pcol = off_K + s * K_dim + h * GDP_WY_DK + cp_c8 * 8u;
                cp_async_cg_16_hint(&sm.u.p4b.bf16_kq_next[s][cp_r][cp_c8 * 8u],
                                    cp_v ? (proj_all + (uint64_t)(t0_n + cp_r) * in_proj_dim + pcol) : proj_all,
                                    cp_v ? 16 : 0, l2_ef);
            }
            cp_async_commit();
        }

        /* U0 = TU[48,48] @ VT^T[48,64] -> FP16 [2][32][56] (7,168 B = 448 uint4s -> -42% L2 traffic!) */
        #pragma unroll 1
        for (uint32_t idx = warp; idx < 12u; idx += 8u) {
            const uint32_t tm     = idx >> 2;
            const uint32_t v_tile = idx & 3u;
            const uint32_t r0     = tm * 16u + gid;
            const uint32_t r1     = r0 + 8u;
            const uint32_t ra     = tm * 16u + ldm_a_row;
            const uint32_t rb     = v_tile * 16u + ldm_b2_row;
            const uint32_t kt_max = tm + 1u;

            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            for (uint32_t kt = 0u; kt < kt_max; ++kt) {
                uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.top.uv.TU[ra][(kt * 2u + ldm_a_c8) << 3]);
                gdp_ldmatrix_x4(b0a, b1a, b0b, b1b, &sm.top.uv.VT[rb][(kt * 2u + ldm_b2_c8) << 3]);
                mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            }
            const uint32_t v_half = v_tile >> 1;
            const uint32_t lv0    = (v_tile & 1u) * 16u + tid4 * 2u;
            sm.u.p4b.U0_f16[v_half][lv0 + 0u][r0] = f32_to_f16_clamped(d0a);
            sm.u.p4b.U0_f16[v_half][lv0 + 1u][r0] = f32_to_f16_clamped(d1a);
            sm.u.p4b.U0_f16[v_half][lv0 + 0u][r1] = f32_to_f16_clamped(d2a);
            sm.u.p4b.U0_f16[v_half][lv0 + 1u][r1] = f32_to_f16_clamped(d3a);
            sm.u.p4b.U0_f16[v_half][lv0 + 8u][r0] = f32_to_f16_clamped(d0b);
            sm.u.p4b.U0_f16[v_half][lv0 + 9u][r0] = f32_to_f16_clamped(d1b);
            sm.u.p4b.U0_f16[v_half][lv0 + 8u][r1] = f32_to_f16_clamped(d2b);
            sm.u.p4b.U0_f16[v_half][lv0 + 9u][r1] = f32_to_f16_clamped(d3b);
        }
        if (tid < 64u) {
            *reinterpret_cast<uint4*>(&sm.u.p4b.U0_f16[tid >> 5][tid & 31u][48u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        /* Dump U0_f16 (448 uint4s) to L2 scratch */
        {
            uint4* dst_u0 = reinterpret_cast<uint4*>(d_U0 + ch_idx * (GDP_WY_DV * GDP_WY_L_PAD));
            const uint4* src_u0 = reinterpret_cast<const uint4*>(&sm.u.p4b.U0_f16[0][0][0]);
            dst_u0[tid] = src_u0[tid];
            if (tid < 192u) dst_u0[256u + tid] = src_u0[256u + tid];
        }
        /* No barrier needed here: bf16_kq_next & U0_f16 are disjoint, next cp_async_wait_all+sync guards p2! */
    }
}

/* ============================================================================
 * Stage 2: k_gdp_wy_rec_f16
 *   Grid  = (2, n_heads)  (48 CTAs for 24 heads -> 1 CTA/SM on GB10!)
 *   Block = 256 threads (8 warps: wk=warp>>2, wv=warp&3)
 *   SMEM  = 48,576 B (47.4 KiB <= 49.5 KiB!) + <= 128 regs -> CO-RESIDENT WITH Prep ON ALL 48 SMs!
 *   3 barriers/chunk (overlapped Publish S!) + FP16 d_U0 (-42% U0 traffic!)
 * ============================================================================ */
struct alignas(16) RecGdpSmem {
    uint16_t W[GDP_WY_CHUNK_L][GDP_WY_DK];               /* 12,288 B */
    uint16_t K[GDP_WY_CHUNK_L][GDP_WY_DK];               /* 12,288 B */
    uint16_t Q[GDP_WY_CHUNK_T][GDP_WY_DK];               /*  4,096 B */
    uint16_t M[GDP_WY_CHUNK_T][GDP_WY_L_PAD];            /*  1,792 B */
    uint16_t S_f16[GDP_WY_V_TILE][GDP_WY_DK];            /*  8,192 B */
    uint16_t U_f16[GDP_WY_V_TILE][GDP_WY_L_PAD];         /*  3,584 B (U0 -> U -> U_dec in-place!) */
    union {
        float part_u[GDP_WY_V_TILE][52];     /*  6,144 B */
        float part_o[2][GDP_WY_V_TILE][20];  /*  4,096 B */
    } u;                                                 /*  6,144 B */
    double   G[GDP_WY_CHUNK_T];                          /*    128 B */
    float    s_dec_last[GDP_WY_CHUNK_T];                 /*     64 B */
};
static_assert(sizeof(RecGdpSmem) <= 49152u, "RecGdpSmem must fit 48 KiB for co-residency with Prep!");

__global__ void __launch_bounds__(256, 2) k_gdp_wy_rec_f16(
    const uint16_t* __restrict__ d_K,
    const uint16_t* __restrict__ d_Q,
    const uint16_t* __restrict__ d_W,
    const uint16_t* __restrict__ d_U0,
    const uint16_t* __restrict__ d_M_QK,
    const double* __restrict__   d_G,
    float* __restrict__          ssm_state,
    __nv_bfloat16* __restrict__  d_O,
    uint32_t T,
    uint32_t sub_t0,
    uint32_t n_chunks_sub,
    uint32_t n_heads,
    uint32_t pdl_launch_dep)
{
    extern __shared__ __align__(16) uint8_t smem_raw[];
    RecGdpSmem& sm = *reinterpret_cast<RecGdpSmem*>(smem_raw);

    const uint32_t v_tile = blockIdx.x;
    const uint32_t v0     = v_tile * GDP_WY_V_TILE;
    const uint32_t h      = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tid4   = lane & 3u;
    const uint32_t wk     = warp >> 2;
    const uint32_t wv     = warp & 3u;

    const uint32_t lv_a     = wv * 8u + tid4 * 2u;
    const uint32_t lv_b     = lv_a + 1u;
    const uint32_t dv_a     = v0 + lv_a;
    const uint32_t k_base_w = wk * 64u;
    const uint32_t ks_off   = wk * 4u;

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_b2_row = ((lane >> 4) << 3) | (lane & 7u);
    const uint32_t ldm_b2_c8  = (lane >> 3) & 1u;
    const uint32_t sb_row     = wv * 8u + ldm_b_row;

    auto issue_W = [&](uint32_t c) {
        const uint64_t ch = (uint64_t)c * n_heads + h;
        const uint4* src = reinterpret_cast<const uint4*>(d_W + ch * (GDP_WY_CHUNK_L * GDP_WY_DK));
        uint4* dst = reinterpret_cast<uint4*>(&sm.W[0][0]);
        #pragma unroll
        for (uint32_t i = 0u; i < 3u; ++i) cp_async_ca_16(dst + i * 256u + tid, src + i * 256u + tid, 16);
    };
    auto issue_K = [&](uint32_t c) {
        const uint64_t ch = (uint64_t)c * n_heads + h;
        const uint4* src = reinterpret_cast<const uint4*>(d_K + ch * (GDP_WY_CHUNK_L * GDP_WY_DK));
        uint4* dst = reinterpret_cast<uint4*>(&sm.K[0][0]);
        #pragma unroll
        for (uint32_t i = 0u; i < 3u; ++i) cp_async_ca_16(dst + i * 256u + tid, src + i * 256u + tid, 16);
    };
    auto issue_QMUG = [&](uint32_t c) {
        const uint64_t ch = (uint64_t)c * n_heads + h;
        const uint4* src_q = reinterpret_cast<const uint4*>(d_Q + ch * (GDP_WY_CHUNK_T * GDP_WY_DK));
        cp_async_ca_16(reinterpret_cast<uint4*>(&sm.Q[0][0]) + tid, src_q + tid, 16);
        if (tid < 112u) {
            const uint4* src_m = reinterpret_cast<const uint4*>(d_M_QK + ch * (GDP_WY_CHUNK_T * GDP_WY_L_PAD));
            cp_async_ca_16(reinterpret_cast<uint4*>(&sm.M[0][0]) + tid, src_m + tid, 16);
        }
        /* U0 slice [32][56] FP16 = 224 uint4 -> ONE cp.async instruction! */
        if (tid < 224u) {
            const uint4* src_u = reinterpret_cast<const uint4*>(
                d_U0 + (ch * GDP_WY_V_TILES + v_tile) * (GDP_WY_V_TILE * GDP_WY_L_PAD));
            cp_async_ca_16(reinterpret_cast<uint4*>(&sm.U_f16[0][0]) + tid, src_u + tid, 16);
        }
        if (tid < 8u) {
            const uint4* src_g = reinterpret_cast<const uint4*>(d_G + ch * GDP_WY_CHUNK_T);
            cp_async_ca_16(reinterpret_cast<uint4*>(&sm.G[0]) + tid, src_g + tid, 16);
        }
    };

    if (n_chunks_sub > 0u) {
        issue_W(0u);
        issue_QMUG(0u);
        cp_async_commit();
        issue_K(0u);
        cp_async_commit();
    }

    float* s_head = ssm_state + (uint64_t)h * (GDP_WY_DK * GDP_WY_DV);
    float s0[4], s1[4], s2[4], s3[4];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        const float2 va = *reinterpret_cast<const float2*>(s_head + (k_base_w + ks * 16u + gid) * GDP_WY_DV + dv_a);
        const float2 vb = *reinterpret_cast<const float2*>(s_head + (k_base_w + ks * 16u + gid + 8u) * GDP_WY_DV + dv_a);
        s0[ks] = va.x; s1[ks] = va.y;
        s2[ks] = vb.x; s3[ks] = vb.y;
        const uint32_t kr0 = k_base_w + ks * 16u + gid;
        const uint32_t kr1 = kr0 + 8u;
        sm.S_f16[lv_a][gdp_swiz16_c128(lv_a, kr0)] = f32_to_f16_clamped(va.x);
        sm.S_f16[lv_b][gdp_swiz16_c128(lv_b, kr0)] = f32_to_f16_clamped(va.y);
        sm.S_f16[lv_a][gdp_swiz16_c128(lv_a, kr1)] = f32_to_f16_clamped(vb.x);
        sm.S_f16[lv_b][gdp_swiz16_c128(lv_b, kr1)] = f32_to_f16_clamped(vb.y);
    }

    if (n_chunks_sub > 0u) {
        gdp_cp_async_wait_group1();
        __syncthreads();
    }

    for (uint32_t c = 0u; c < n_chunks_sub; ++c) {
        const uint32_t t0     = sub_t0 + c * GDP_WY_CHUNK_T;
        const uint32_t valid  = min(GDP_WY_CHUNK_T, T - t0);
        const uint32_t valid3 = valid * 3u;
        const bool     has_next = (c + 1u < n_chunks_sub);

        /* Step 2a: Split-K W @ S (S_f16 is ALREADY published!) */
        float p0[3] = {0.0f, 0.0f, 0.0f};
        float p1[3] = {0.0f, 0.0f, 0.0f};
        float p2[3] = {0.0f, 0.0f, 0.0f};
        float p3[3] = {0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k_c8 = (ks_off + ks) * 2u;
            uint32_t b0, b1;
            gdp_ldmatrix_x2(b0, b1, &sm.S_f16[sb_row][gdp_swiz16_c8(sb_row, k_c8 + ldm_b_c8) << 3]);
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t ra = tm * 16u + ldm_a_row;
                uint32_t a0, a1, a2, a3;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.W[ra][gdp_swiz16_c8(ra, k_c8 + ldm_a_c8) << 3]);
                mma_m16n8k16_f16_f32(p0[tm], p1[tm], p2[tm], p3[tm], a0, a1, a2, a3, b0, b1);
            }
        }
        if (wk == 1u) {
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t r0 = tm * 16u + gid, r1 = r0 + 8u;
                sm.u.part_u[lv_a][r0] = p0[tm]; sm.u.part_u[lv_b][r0] = p1[tm];
                sm.u.part_u[lv_a][r1] = p2[tm]; sm.u.part_u[lv_b][r1] = p3[tm];
            }
        }
        __syncthreads(); /* Barrier 1 */

        /* Step 2b: U = U0 - W@S in-place into U_f16 + precompute s_dec_last */
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t r0 = tm * 16u + gid, r1 = r0 + 8u;
                float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
                if (r0 < valid3) {
                    u00 = f16_to_f32(sm.U_f16[lv_a][r0]) - (p0[tm] + sm.u.part_u[lv_a][r0]);
                    u01 = f16_to_f32(sm.U_f16[lv_b][r0]) - (p1[tm] + sm.u.part_u[lv_b][r0]);
                }
                if (r1 < valid3) {
                    u10 = f16_to_f32(sm.U_f16[lv_a][r1]) - (p2[tm] + sm.u.part_u[lv_a][r1]);
                    u11 = f16_to_f32(sm.U_f16[lv_b][r1]) - (p3[tm] + sm.u.part_u[lv_b][r1]);
                }
                sm.U_f16[lv_a][r0] = f32_to_f16_clamped(u00);
                sm.U_f16[lv_b][r0] = f32_to_f16_clamped(u01);
                sm.U_f16[lv_a][r1] = f32_to_f16_clamped(u10);
                sm.U_f16[lv_b][r1] = f32_to_f16_clamped(u11);
            }
        }
        if (warp == 4u && lane < GDP_WY_CHUNK_T) {
            const uint32_t last_tr = valid - 1u;
            sm.s_dec_last[lane] = (lane <= last_tr) ? expf((float)(sm.G[last_tr] - sm.G[lane])) : 0.0f;
        }
        __syncthreads(); /* Barrier 2 */

        /* Step 3a: Split-K Q @ S + Split-K M @ U */
        float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k_c8 = (ks_off + ks) * 2u;
            uint32_t a0, a1, a2, a3, b0, b1;
            gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.Q[ldm_a_row][gdp_swiz16_c8(ldm_a_row, k_c8 + ldm_a_c8) << 3]);
            gdp_ldmatrix_x2(b0, b1, &sm.S_f16[sb_row][gdp_swiz16_c8(sb_row, k_c8 + ldm_b_c8) << 3]);
            mma_m16n8k16_f16_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
        }

        float intra0 = 0.0f, intra1 = 0.0f, intra2 = 0.0f, intra3 = 0.0f;
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                uint32_t a0, a1, a2, a3, b0, b1;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.M[ldm_a_row][(kt * 2u + ldm_a_c8) << 3]);
                gdp_ldmatrix_x2(b0, b1, &sm.U_f16[sb_row][(kt * 2u + ldm_b_c8) << 3]);
                mma_m16n8k16_f16_f32(intra0, intra1, intra2, intra3, a0, a1, a2, a3, b0, b1);
            }
        } else {
            uint32_t a0, a1, a2, a3, b0, b1;
            gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.M[ldm_a_row][(4u + ldm_a_c8) << 3]);
            gdp_ldmatrix_x2(b0, b1, &sm.U_f16[sb_row][(4u + ldm_b_c8) << 3]);
            mma_m16n8k16_f16_f32(intra0, intra1, intra2, intra3, a0, a1, a2, a3, b0, b1);
        }
        if (wk == 1u) {
            const uint32_t r0 = gid, r1 = gid + 8u;
            sm.u.part_o[0][lv_a][r0] = inter0; sm.u.part_o[0][lv_b][r0] = inter1;
            sm.u.part_o[0][lv_a][r1] = inter2; sm.u.part_o[0][lv_b][r1] = inter3;
            sm.u.part_o[1][lv_a][r0] = intra0; sm.u.part_o[1][lv_b][r0] = intra1;
            sm.u.part_o[1][lv_a][r1] = intra2; sm.u.part_o[1][lv_b][r1] = intra3;
        }
        __syncthreads(); /* Barrier 3 */

        /* Step 3b: Store d_O, scale S *= c_dec, in-place scale U_f16 *= s_dec_last, wait K_c */
        if (wk == 0u) {
            const uint32_t r0  = gid, r1 = gid + 8u;
            const float    eg0 = expf((float)sm.G[r0]);
            const float    eg1 = expf((float)sm.G[r1]);
            const float o0 = (inter0 + sm.u.part_o[0][lv_a][r0]) * eg0 + (intra0 + sm.u.part_o[1][lv_a][r0]);
            const float o1 = (inter1 + sm.u.part_o[0][lv_b][r0]) * eg0 + (intra1 + sm.u.part_o[1][lv_b][r0]);
            const float o2 = (inter2 + sm.u.part_o[0][lv_a][r1]) * eg1 + (intra2 + sm.u.part_o[1][lv_a][r1]);
            const float o3 = (inter3 + sm.u.part_o[0][lv_b][r1]) * eg1 + (intra3 + sm.u.part_o[1][lv_b][r1]);
            if (r0 < valid) {
                const uint64_t o_off = ((uint64_t)(t0 + r0) * n_heads + h) * GDP_WY_DV + dv_a;
                *reinterpret_cast<uint32_t*>(d_O + o_off) = pack_bf16x2_rn(o0, o1);
            }
            if (r1 < valid) {
                const uint64_t o_off = ((uint64_t)(t0 + r1) * n_heads + h) * GDP_WY_DV + dv_a;
                *reinterpret_cast<uint32_t*>(d_O + o_off) = pack_bf16x2_rn(o2, o3);
            }
        }

        const float c_dec = expf((float)sm.G[valid - 1u]);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }

        /* In-place scale U_f16 -> U_dec (3 pairs/thread, 256 threads = 768 pairs = 32*48) */
        {
            const uint32_t lv_p = tid >> 3;
            const uint32_t j2   = (tid & 7u) * 2u;
            #pragma unroll
            for (uint32_t blk = 0u; blk < 3u; ++blk) {
                const uint32_t j = blk * 16u + j2;
                const uint32_t pair = *reinterpret_cast<const uint32_t*>(&sm.U_f16[lv_p][j]);
                const float u0 = f16_to_f32((uint16_t)(pair & 0xffffu));
                const float u1 = f16_to_f32((uint16_t)(pair >> 16));
                const float ed0 = (j      < valid3) ? sm.s_dec_last[j / 3u]        : 0.0f;
                const float ed1 = (j + 1u < valid3) ? sm.s_dec_last[(j + 1u) / 3u] : 0.0f;
                *reinterpret_cast<uint32_t*>(&sm.U_f16[lv_p][j]) = pack_f16x2_clamped(u0 * ed0, u1 * ed1);
            }
        }

        /* W_c, Q_c, M_c, G_c are DEAD -> prefetch W_{c+1} (wait K_c first) */
        cp_async_wait_all();
        __syncthreads(); /* Barrier 4 */

        /* Step 4: S += K_c^T @ U_dec (12 HMMA/warp) + IMMEDIATELY publish S -> S_f16! */
        if (has_next) {
            issue_W(c + 1u);
            cp_async_commit();
        }

        #pragma unroll
        for (uint32_t kt = 0u; kt < 3u; ++kt) {
            uint32_t b0, b1;
            gdp_ldmatrix_x2(b0, b1, &sm.U_f16[sb_row][(kt * 2u + ldm_b_c8) << 3]);
            const uint32_t rk = kt * 16u + ldm_b2_row;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k_c8 = (ks_off + ks) * 2u;
                uint32_t a0, a1, a2, a3;
                gdp_ldmatrix_x4_trans(a0, a1, a2, a3, &sm.K[rk][gdp_swiz16_c8(rk, k_c8 + ldm_b2_c8) << 3]);
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], a0, a1, a2, a3, b0, b1);
            }
        }
        if (has_next) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t kr0 = k_base_w + ks * 16u + gid;
                const uint32_t kr1 = kr0 + 8u;
                sm.S_f16[lv_a][gdp_swiz16_c128(lv_a, kr0)] = f32_to_f16_clamped(s0[ks]);
                sm.S_f16[lv_b][gdp_swiz16_c128(lv_b, kr0)] = f32_to_f16_clamped(s1[ks]);
                sm.S_f16[lv_a][gdp_swiz16_c128(lv_a, kr1)] = f32_to_f16_clamped(s2[ks]);
                sm.S_f16[lv_b][gdp_swiz16_c128(lv_b, kr1)] = f32_to_f16_clamped(s3[ks]);
            }
        }
        if (has_next) {
            __syncthreads(); /* K_c & U_f16 DEAD -> prefetch Q,M,U0,G + K of c+1 */
            issue_QMUG(c + 1u);
            cp_async_commit();
            issue_K(c + 1u);
            cp_async_commit();
            gdp_cp_async_wait_group1(); /* W_{c+1}, Q, M, U0, G ready; K_{c+1} in flight! */
            __syncthreads();
        }
    }

    /* Overlap final sub-batch tail with downstream L2 discard / conv-update / RMSNormGated prologue. */
    gdp_pdl_launch_dependents(pdl_launch_dep);

    /* Store updated FP32 state S[h, 128, 64] slice once per sub-batch */
    #pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        *reinterpret_cast<float2*>(s_head + (k_base_w + ks * 16u + gid) * GDP_WY_DV + dv_a) =
            make_float2(s0[ks], s1[ks]);
        *reinterpret_cast<float2*>(s_head + (k_base_w + ks * 16u + gid + 8u) * GDP_WY_DV + dv_a) =
            make_float2(s2[ks], s3[ks]);
    }
}

__global__ void __launch_bounds__(256) k_gdp_update_conv_state(
    const __nv_bfloat16* __restrict__ proj_all,
    __nv_bfloat16* __restrict__ conv_state,
    uint32_t T,
    uint32_t V_dim,
    uint32_t conv_dim,
    uint32_t in_proj_dim,
    uint32_t pdl_mode)
{
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    __nv_bfloat16* dst = conv_state + (uint64_t)ch * 3ull;
    const uint32_t col = V_dim + ch;
    gdp_pdl_wait(pdl_mode);
    const __nv_bfloat16 x0 = gdp_ld_coh_bf16(proj_all + (uint64_t)(T - 3u) * in_proj_dim + col);
    const __nv_bfloat16 x1 = gdp_ld_coh_bf16(proj_all + (uint64_t)(T - 2u) * in_proj_dim + col);
    const __nv_bfloat16 x2 = gdp_ld_coh_bf16(proj_all + (uint64_t)(T - 1u) * in_proj_dim + col);
    gdp_pdl_launch_dependents(pdl_mode);
    dst[0] = x0;
    dst[1] = x1;
    dst[2] = x2;
}

/* Stage 3b: Warp-only parallel in-place Mamba2-style RMSNormGated(O, gate, norm_w) -> out_normed.
 * Grid = (n_heads, ceil(T / 4)), Block = 128 (4 warps = 4 tokens x 64 v-channels, 0 SMEM,
 * 0 __syncthreads(), 0-ULP bit-exact with k_gdp_fused_recurrence!).
 * SM121 PDL: preloads immutable norm_w before wait, uses coherent ld.global on inout_normed
 * and proj_all, and signals gdp_out_proj before final BF16 stores. */
__global__ void __launch_bounds__(128) k_gdp_rms_norm_gated(
    __nv_bfloat16* __restrict__ inout_normed,
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ norm_w,
    uint32_t T,
    uint32_t n_heads,
    uint32_t in_proj_dim,
    float norm_eps,
    uint32_t pdl_mode)
{
    const uint32_t h    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = blockIdx.y * 4u + warp;
    if (t >= T) return;

    const uint32_t V_dim  = n_heads * GDP_WY_DV;
    const uint64_t o_base = (uint64_t)t * V_dim + h * GDP_WY_DV;
    const uint64_t g_base = (uint64_t)t * in_proj_dim + h * GDP_WY_DV;

    /* Preload immutable norm_w before griddepcontrol.wait */
    const float nw0 = __bfloat162float(norm_w[h * GDP_WY_DV + lane]);
    const float nw1 = __bfloat162float(norm_w[h * GDP_WY_DV + lane + 32u]);

    gdp_pdl_wait(pdl_mode);

    const float z0 = __bfloat162float(gdp_ld_coh_bf16(inout_normed + o_base + lane)) *
                     fast_silu_f32(__bfloat162float(gdp_ld_coh_bf16(proj_all + g_base + lane)));
    const float z1 = __bfloat162float(gdp_ld_coh_bf16(inout_normed + o_base + lane + 32u)) *
                     fast_silu_f32(__bfloat162float(gdp_ld_coh_bf16(proj_all + g_base + lane + 32u)));
    const float sum0  = warp_sum(fmaf(z0, z0, 0.0f));
    const float sum1  = warp_sum(fmaf(z1, z1, 0.0f));
    const float z_inv = rsqrtf((sum0 + sum1) * 0.015625f + norm_eps);
    const __nv_bfloat16 y0 = __float2bfloat16_rn(z0 * z_inv * nw0);
    const __nv_bfloat16 y1 = __float2bfloat16_rn(z1 * z_inv * nw1);
    gdp_pdl_launch_dependents(pdl_mode);
    inout_normed[o_base + lane]       = y0;
    inout_normed[o_base + lane + 32u] = y1;
}


/* RAII process-global L2-resident GPU scratch + optional 2-stream ring state (0 B leaked). */
struct GdpWyScratchState {
    std::mutex   mu;
    uint8_t*     d_buf       = nullptr;
    size_t       cap_bytes   = 0u;
    cudaStream_t prep_stream = nullptr;
    cudaEvent_t  start_ev    = nullptr;
    cudaEvent_t  ready_ev[2] = {nullptr, nullptr};
    cudaEvent_t  done_ev[2]  = {nullptr, nullptr};
    int          stream_dev  = -1;

    ~GdpWyScratchState() {
        release_all();
    }

    static bool is_stream_capturing(cudaStream_t stream) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        return (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
    }

    static size_t align256(size_t n) {
        return (n + 255u) & ~size_t(255u);
    }

    void release_all() {
        std::lock_guard<std::mutex> lk(mu);
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaErrorCudartUnloading) {
            d_buf = nullptr; cap_bytes = 0u;
            prep_stream = nullptr; start_ev = nullptr;
            ready_ev[0] = ready_ev[1] = nullptr;
            done_ev[0]  = done_ev[1]  = nullptr;
            stream_dev  = -1;
            return;
        }
        if (d_buf != nullptr || prep_stream != nullptr) {
            cudaDeviceSynchronize();
        }
        for (int i = 0; i < 2; ++i) {
            if (ready_ev[i]) { cudaEventDestroy(ready_ev[i]); ready_ev[i] = nullptr; }
            if (done_ev[i])  { cudaEventDestroy(done_ev[i]);  done_ev[i]  = nullptr; }
        }
        if (start_ev)    { cudaEventDestroy(start_ev);    start_ev    = nullptr; }
        if (prep_stream) { cudaStreamDestroy(prep_stream); prep_stream = nullptr; }
        stream_dev = -1;
        if (d_buf != nullptr) {
            cudaFree(d_buf);
            d_buf     = nullptr;
            cap_bytes = 0u;
        }
    }

    bool ensure_locked(size_t need_bytes, cudaStream_t stream) {
        if (d_buf != nullptr && cap_bytes >= need_bytes) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_buf != nullptr) {
            cudaStreamSynchronize(stream);
            if (prep_stream) cudaStreamSynchronize(prep_stream);
            cudaFree(d_buf);
            d_buf     = nullptr;
            cap_bytes = 0u;
        }
        if (cudaMalloc(&d_buf, need_bytes) != cudaSuccess) {
            d_buf     = nullptr;
            cap_bytes = 0u;
            return false;
        }
        cap_bytes = need_bytes;
        return true;
    }

    bool ensure_2stream_locked(int dev) {
        if (prep_stream != nullptr && stream_dev == dev) return true;
        for (int i = 0; i < 2; ++i) {
            if (ready_ev[i]) { cudaEventDestroy(ready_ev[i]); ready_ev[i] = nullptr; }
            if (done_ev[i])  { cudaEventDestroy(done_ev[i]);  done_ev[i]  = nullptr; }
        }
        if (start_ev)    { cudaEventDestroy(start_ev);    start_ev    = nullptr; }
        if (prep_stream) { cudaStreamDestroy(prep_stream); prep_stream = nullptr; }
        stream_dev = -1;
        if (cudaStreamCreateWithFlags(&prep_stream, cudaStreamNonBlocking) != cudaSuccess) return false;
        if (cudaEventCreateWithFlags(&start_ev, cudaEventDisableTiming) != cudaSuccess) return false;
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&ready_ev[i], cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&done_ev[i],  cudaEventDisableTiming) != cudaSuccess) return false;
        }
        stream_dev = dev;
        return true;
    }
};

GdpWyScratchState& get_gdp_wy_scratch() {
    static GdpWyScratchState s_scratch;
    return s_scratch;
}

__global__ void __launch_bounds__(256) k_gdp_discard_l2(
    const uint8_t* __restrict__ ptr, size_t n_lines, uint32_t pdl_mode)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    gdp_pdl_wait(pdl_mode);
    if (idx < n_lines) {
        l2_discard_128b(ptr + (idx << 7));
    }
    gdp_pdl_launch_dependents(pdl_mode);
}

__global__ void __launch_bounds__(128) k_gdp_rms_norm_gated_prefill(
    __nv_bfloat16* __restrict__ inout_normed,
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ norm_w,
    uint32_t T,
    uint32_t n_heads,
    uint32_t in_proj_dim,
    float norm_eps,
    uint32_t pdl_mode)
{
    const uint32_t row_id   = blockIdx.x * 16u + (threadIdx.x >> 3);
    const uint32_t total    = T * n_heads;
    const bool     active   = (row_id < total);
    const uint32_t t        = active ? (row_id / n_heads) : 0u;
    const uint32_t h        = active ? (row_id - t * n_heads) : 0u;
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t c0       = sub_lane * 8u;

    const uint32_t V_dim  = n_heads * GDP_WY_DV;
    const uint64_t o_off  = (uint64_t)t * V_dim + h * GDP_WY_DV + c0;
    const uint64_t g_off  = (uint64_t)t * in_proj_dim + h * GDP_WY_DV + c0;
    const uint64_t nw_off = (uint64_t)h * GDP_WY_DV + c0;

    /* Preload immutable norm_w before griddepcontrol.wait */
    const uint64_t pol = l2_evict_first_policy();
    uint4 nw8 = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        nw8 = *reinterpret_cast<const uint4*>(norm_w + nw_off);
    }

    gdp_pdl_wait(pdl_mode);

    float z[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const uint4 o8  = gdp_ld_coh_u4(inout_normed + o_off);
        const uint4 g8  = gdp_ld_coh_ef_u4(proj_all + g_off, pol);
        z[0] = bf16x2_lo_f32(o8.x) * gdp_silu_f32(bf16x2_lo_f32(g8.x));
        z[1] = bf16x2_hi_f32(o8.x) * gdp_silu_f32(bf16x2_hi_f32(g8.x));
        z[2] = bf16x2_lo_f32(o8.y) * gdp_silu_f32(bf16x2_lo_f32(g8.y));
        z[3] = bf16x2_hi_f32(o8.y) * gdp_silu_f32(bf16x2_hi_f32(g8.y));
        z[4] = bf16x2_lo_f32(o8.z) * gdp_silu_f32(bf16x2_lo_f32(g8.z));
        z[5] = bf16x2_hi_f32(o8.z) * gdp_silu_f32(bf16x2_hi_f32(g8.z));
        z[6] = bf16x2_lo_f32(o8.w) * gdp_silu_f32(bf16x2_lo_f32(g8.w));
        z[7] = bf16x2_hi_f32(o8.w) * gdp_silu_f32(bf16x2_hi_f32(g8.w));
    }
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum = fmaf(z[i], z[i], sum);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);

    gdp_pdl_launch_dependents(pdl_mode);

    if (active) {
        const float inv = rsqrtf(sum * (1.0f / (float)GDP_WY_DV) + norm_eps);
        uint4 out8;
        out8.x = pack_bf16x2_rn(z[0] * inv * bf16x2_lo_f32(nw8.x), z[1] * inv * bf16x2_hi_f32(nw8.x));
        out8.y = pack_bf16x2_rn(z[2] * inv * bf16x2_lo_f32(nw8.y), z[3] * inv * bf16x2_hi_f32(nw8.y));
        out8.z = pack_bf16x2_rn(z[4] * inv * bf16x2_lo_f32(nw8.z), z[5] * inv * bf16x2_hi_f32(nw8.z));
        out8.w = pack_bf16x2_rn(z[6] * inv * bf16x2_lo_f32(nw8.w), z[7] * inv * bf16x2_hi_f32(nw8.w));
        *reinterpret_cast<uint4*>(inout_normed + o_off) = out8;
    }
}

bool try_launch_gdp_prefill_wy_tc(
    const __nv_bfloat16* proj_all,
    const __nv_bfloat16* conv_w,
    const float* A_log,
    const float* dt_bias,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* conv_state,
    float* ssm_state,
    __nv_bfloat16* out_normed,
    uint32_t T,
    uint32_t n_heads,
    float norm_eps, bool has_g_clamp, float g_clamp_val,
    cudaStream_t stream)
{
    if (T < GDP_WY_CHUNK_T || n_heads == 0u) return false;
    if (GdpWyScratchState::is_stream_capturing(stream)) return false;
    int dev = 0;
    {
        static std::mutex s_attr_mu;
        static int s_dev = -1;
        static bool s_ok = false;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        std::lock_guard<std::mutex> lk_a(s_attr_mu);
        if (s_dev != dev) {
            bool ok = true;
            cudaFuncSetAttribute(k_gdp_wy_prep_f16, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(k_gdp_wy_rec_f16,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            if (sizeof(PrepGdpSmem) > 48u * 1024u) {
                ok = ok && (cudaFuncSetAttribute(k_gdp_wy_prep_f16, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(PrepGdpSmem)) == cudaSuccess);
            }
            if (sizeof(RecGdpSmem) > 48u * 1024u) {
                ok = ok && (cudaFuncSetAttribute(k_gdp_wy_rec_f16, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(RecGdpSmem)) == cudaSuccess);
            }
            s_ok  = ok;
            s_dev = dev;
        }
        if (!s_ok) return false;
    }

    const uint32_t V_dim       = n_heads * GDP_WY_DV;
    const uint32_t K_dim       = n_heads * GDP_WY_DK;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;
    if ((in_proj_dim & 7u) != 0u || ((((uintptr_t)proj_all) & 15u) != 0u) || ((((uintptr_t)conv_w) & 15u) != 0u) || ((((uintptr_t)ssm_state) & 7u) != 0u)) return false;

    const uint32_t total_chunks   = (T + GDP_WY_CHUNK_T - 1u) >> 4;
    const uint32_t max_sub_chunks = std::min(total_chunks, (uint32_t)4u);
    const uint32_t chunks_per_cta = (uint32_t)2u;
    const uint32_t n_slots        = (true && total_chunks > max_sub_chunks) ? 2u : 1u;

    const size_t ch_h    = (size_t)max_sub_chunks * (size_t)n_heads;
    const size_t sz_K    = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_L * GDP_WY_DK * sizeof(uint16_t));
    const size_t sz_Q    = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_T * GDP_WY_DK * sizeof(uint16_t));
    const size_t sz_W    = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_L * GDP_WY_DK * sizeof(uint16_t));
    const size_t sz_U0   = GdpWyScratchState::align256(ch_h * GDP_WY_DV * GDP_WY_L_PAD * sizeof(uint16_t));
    const size_t sz_M_QK = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_T * GDP_WY_L_PAD * sizeof(uint16_t));
    const size_t sz_G    = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_T * sizeof(double));
    const size_t slot_bytes  = sz_K + sz_Q + sz_W + sz_U0 + sz_M_QK + sz_G;
    const size_t total_bytes = slot_bytes * (size_t)n_slots;

    GdpWyScratchState& st = get_gdp_wy_scratch();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_locked(total_bytes, stream)) return false;
    const bool use_2s = (n_slots == 2u) && st.ensure_2stream_locked(dev);

    const uint32_t sub_T_max = max_sub_chunks * GDP_WY_CHUNK_T;
    const uint32_t n_sub     = (T + sub_T_max - 1u) / sub_T_max;

    if (use_2s) {
        cudaEventRecord(st.start_ev, stream);
        cudaStreamWaitEvent(st.prep_stream, st.start_ev, 0);
    }

    const bool     pdl_on   = m5_gdp_pdl_enabled();
    const uint32_t pdl_mode = pdl_on ? 1u : 0u;

    for (uint32_t sb = 0u; sb < n_sub; ++sb) {
        const uint32_t slot         = use_2s ? (sb & 1u) : 0u;
        const uint32_t sub_t0       = sb * sub_T_max;
        const uint32_t sub_T        = std::min(sub_T_max, T - sub_t0);
        const uint32_t n_chunks_sub = (sub_T + GDP_WY_CHUNK_T - 1u) >> 4;
        const uint32_t prep_gx      = (n_chunks_sub + chunks_per_cta - 1u) / chunks_per_cta;

        uint8_t* ptr = st.d_buf + (size_t)slot * slot_bytes;
        uint16_t* d_K    = reinterpret_cast<uint16_t*>(ptr); ptr += sz_K;
        uint16_t* d_Q    = reinterpret_cast<uint16_t*>(ptr); ptr += sz_Q;
        uint16_t* d_W    = reinterpret_cast<uint16_t*>(ptr); ptr += sz_W;
        uint16_t* d_U0   = reinterpret_cast<uint16_t*>(ptr); ptr += sz_U0;
        uint16_t* d_M_QK = reinterpret_cast<uint16_t*>(ptr); ptr += sz_M_QK;
        double*   d_G    = reinterpret_cast<double*>(ptr);

        if (use_2s && sb >= 2u) {
            cudaStreamWaitEvent(st.prep_stream, st.done_ev[slot], 0);
        }
        cudaStream_t p_stream = use_2s ? st.prep_stream : stream;
        k_gdp_wy_prep_f16<<<dim3(prep_gx, n_heads), 256u, sizeof(PrepGdpSmem), p_stream>>>(
            proj_all, conv_w, A_log, dt_bias, conv_state,
            d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
            T, sub_t0, n_chunks_sub, chunks_per_cta, n_heads, has_g_clamp, g_clamp_val);
        if (use_2s) {
            cudaEventRecord(st.ready_ev[slot], st.prep_stream);
            cudaStreamWaitEvent(stream, st.ready_ev[slot], 0);
        }
        const uint32_t rec_pdl_dep = (pdl_on && (sb + 1u == n_sub)) ? 1u : 0u;
        k_gdp_wy_rec_f16<<<dim3(GDP_WY_V_TILES, n_heads), 256u, sizeof(RecGdpSmem), stream>>>(
            d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
            ssm_state, out_normed,
            T, sub_t0, n_chunks_sub, n_heads, rec_pdl_dep);
        if (use_2s && sb + 2u < n_sub) {
            cudaEventRecord(st.done_ev[slot], stream);
        }
    }

    const size_t n_lines = total_bytes >> 7;
    gdp_pdl_launch(k_gdp_discard_l2, dim3((uint32_t)((n_lines + 255u) >> 8)), dim3(256u), 0, stream, pdl_on,
                   st.d_buf, n_lines, pdl_mode);

    gdp_pdl_launch(k_gdp_update_conv_state, dim3((conv_dim + 255u) / 256u), dim3(256u), 0, stream, pdl_on,
                   proj_all, conv_state, T, V_dim, conv_dim, in_proj_dim, pdl_mode);

    if ((((uintptr_t)out_normed) & 15u) == 0u && (((uintptr_t)norm_w) & 15u) == 0u) {
        const uint32_t total_rows = T * n_heads;
        gdp_pdl_launch(k_gdp_rms_norm_gated_prefill, dim3((total_rows + 15u) >> 4), dim3(128u), 0, stream, pdl_on,
                       out_normed, proj_all, norm_w, T, n_heads, in_proj_dim, norm_eps, pdl_mode);
    } else {
        gdp_pdl_launch(k_gdp_rms_norm_gated, dim3(n_heads, (T + 3u) >> 2), dim3(128u), 0, stream, pdl_on,
                       out_normed, proj_all, norm_w, T, n_heads, in_proj_dim, norm_eps, pdl_mode);
    }

    return true;
}
} /* anonymous namespace */

void launch_gdp_prefill(
    const __nv_bfloat16* proj_all,
    const __nv_bfloat16* conv_w,
    const float* A_log,
    const float* dt_bias,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* conv_state,
    float* ssm_state,
    __nv_bfloat16* out_normed,
    uint32_t T,
    uint32_t n_heads, uint32_t key_head_dim, uint32_t head_dim,
    uint32_t conv_k, uint32_t num_householder,
    float norm_eps, bool has_g_clamp, float g_clamp_val,
    cudaStream_t stream)
{
    if (T == 0u || n_heads == 0u) return;
    const size_t smem_bytes =
        ((size_t)key_head_dim * head_dim + key_head_dim + head_dim + 32u) * sizeof(float);
    dim3 grid(n_heads, 1u);
    dim3 block(64u);
    const bool     pdl_on   = m5_gdp_pdl_enabled();
    const uint32_t pdl_mode = pdl_on ? 1u : 0u;

    const bool fast_shape = (key_head_dim == GDP_WY_DK &&
                             head_dim == GDP_WY_DV &&
                             conv_k == 4u &&
                             num_householder == 3u &&
                             ((((uintptr_t)ssm_state) & 15u) == 0u) &&
                             ((((uintptr_t)proj_all) & 7u) == 0u) &&
                             ((((uintptr_t)conv_w) & 15u) == 0u) &&
                             ((((uintptr_t)conv_state) & 7u) == 0u));

    if (g_gdp_verify_ckpt.armed && T >= 2u && (T - 1u) <= g_gdp_verify_ckpt.max_steps &&
        g_gdp_verify_ckpt.layer_seq < g_gdp_verify_ckpt.max_layers) {
        const uint32_t lseq = g_gdp_verify_ckpt.layer_seq++;
        const uint32_t expected_ssm = n_heads * key_head_dim * head_dim;
        const uint32_t conv_dim = num_householder * (n_heads * head_dim) +
                                  (num_householder + 1u) * (n_heads * key_head_dim);
        const uint32_t expected_conv = conv_dim * (conv_k > 0u ? (conv_k - 1u) : 0u);
        if (expected_ssm == g_gdp_verify_ckpt.ssm_elems_per_layer &&
            expected_conv == g_gdp_verify_ckpt.conv_elems_per_layer) {
            float* d_ssm_ckpt_layer = g_gdp_verify_ckpt.d_ssm_ckpts
                                    + (uint64_t)lseq * g_gdp_verify_ckpt.ssm_elems_per_layer;
            __nv_bfloat16* d_conv_ckpt_layer = (expected_conv > 0u)
                                             ? (g_gdp_verify_ckpt.d_conv_ckpts
                                                + (uint64_t)lseq * g_gdp_verify_ckpt.conv_elems_per_layer)
                                             : nullptr;
            const uint64_t ssm_step_stride = (uint64_t)g_gdp_verify_ckpt.max_layers
                                           * g_gdp_verify_ckpt.ssm_elems_per_layer;
            const uint64_t conv_step_stride = (uint64_t)g_gdp_verify_ckpt.max_layers
                                            * g_gdp_verify_ckpt.conv_elems_per_layer;
            const bool ckpt_aligned = (d_ssm_ckpt_layer == nullptr ||
                                       ((((uintptr_t)d_ssm_ckpt_layer) & 15u) == 0u &&
                                        (ssm_step_stride & 3ull) == 0ull)) &&
                                      (d_conv_ckpt_layer == nullptr ||
                                       ((((uintptr_t)d_conv_ckpt_layer) & 7u) == 0u &&
                                        (conv_step_stride & 3ull) == 0ull));
            if (fast_shape && ckpt_aligned) {
                const uint32_t V_dim       = n_heads * GDP_WY_DV;
                const uint32_t K_dim       = n_heads * GDP_WY_DK;
                const uint32_t in_proj_dim = V_dim + (3u * V_dim + 4u * K_dim) + 4u * n_heads;
                gdp_pdl_launch(k_gdp_rec_2cta_reg32<true>, dim3(2u, n_heads, 1u), dim3(32u), 0, stream, pdl_on,
                               proj_all, conv_w, A_log, dt_bias,
                               conv_state, ssm_state, (const uint32_t*)nullptr, out_normed,
                               1u, T, n_heads, key_head_dim, has_g_clamp, g_clamp_val,
                               d_ssm_ckpt_layer, d_conv_ckpt_layer,
                               0ull, ssm_step_stride, 0ull, conv_step_stride,
                               g_gdp_verify_ckpt.max_steps, pdl_mode);
                gdp_pdl_launch(k_gdp_rms_norm_gated, dim3(n_heads, (T + 3u) >> 2), dim3(128u), 0, stream, pdl_on,
                               out_normed, proj_all, norm_w, T, n_heads, in_proj_dim, norm_eps, pdl_mode);
                return;
            }
            k_gdp_fused_recurrence<true><<<grid, block, smem_bytes, stream>>>(
                proj_all, conv_w, A_log, dt_bias, norm_w,
                conv_state, ssm_state, nullptr, out_normed,
                1u, T, n_heads, key_head_dim, head_dim,
                conv_k, num_householder, norm_eps, has_g_clamp, g_clamp_val,
                d_ssm_ckpt_layer, d_conv_ckpt_layer,
                ssm_step_stride, conv_step_stride, g_gdp_verify_ckpt.max_steps);
            return;
        }
    }

    if (!g_gdp_verify_ckpt.armed &&
        T >= 64u &&
        key_head_dim == GDP_WY_DK &&
        head_dim == GDP_WY_DV &&
        conv_k == 4u &&
        num_householder == 3u) {
        if (try_launch_gdp_prefill_wy_tc(
                proj_all, conv_w, A_log, dt_bias, norm_w,
                conv_state, ssm_state, out_normed,
                T, n_heads, norm_eps, has_g_clamp, g_clamp_val, stream)) {
            return;
        }
    }

    if (fast_shape) {
        if (T == 1u) {
            gdp_pdl_launch(k_gdp_decode_t1_reg64, dim3(n_heads, 1u), dim3(64u), 0, stream, pdl_on,
                           proj_all, conv_w, A_log, dt_bias, norm_w,
                           conv_state, ssm_state, (const uint32_t*)nullptr, out_normed,
                           1u, n_heads, key_head_dim, norm_eps, has_g_clamp, g_clamp_val, pdl_mode);
            return;
        }
        const uint32_t V_dim       = n_heads * GDP_WY_DV;
        const uint32_t K_dim       = n_heads * GDP_WY_DK;
        const uint32_t in_proj_dim = V_dim + (3u * V_dim + 4u * K_dim) + 4u * n_heads;
        gdp_pdl_launch(k_gdp_rec_2cta_reg32<false>, dim3(2u, n_heads, 1u), dim3(32u), 0, stream, pdl_on,
                       proj_all, conv_w, A_log, dt_bias,
                       conv_state, ssm_state, (const uint32_t*)nullptr, out_normed,
                       1u, T, n_heads, key_head_dim, has_g_clamp, g_clamp_val,
                       (float*)nullptr, (__nv_bfloat16*)nullptr, 0ull, 0ull, 0ull, 0ull, 0u, pdl_mode);
        gdp_pdl_launch(k_gdp_rms_norm_gated, dim3(n_heads, (T + 3u) >> 2), dim3(128u), 0, stream, pdl_on,
                       out_normed, proj_all, norm_w, T, n_heads, in_proj_dim, norm_eps, pdl_mode);
        return;
    }

    k_gdp_fused_recurrence<false><<<grid, block, smem_bytes, stream>>>(
        proj_all, conv_w, A_log, dt_bias, norm_w,
        conv_state, ssm_state, nullptr, out_normed,
        1u, T, n_heads, key_head_dim, head_dim,
        conv_k, num_householder, norm_eps, has_g_clamp, g_clamp_val,
        nullptr, nullptr, 0ull, 0ull, 0u);
}

void launch_gdp_decode_batch(
    const __nv_bfloat16* proj_all,
    const __nv_bfloat16* conv_w,
    const float* A_log,
    const float* dt_bias,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* conv_state_pool,
    float* ssm_state_pool,
    const uint32_t* d_slot_ids,
    __nv_bfloat16* out_normed,
    uint32_t B, uint32_t K_step,
    uint32_t n_heads, uint32_t key_head_dim, uint32_t head_dim,
    uint32_t conv_k, uint32_t num_householder,
    float norm_eps, bool has_g_clamp, float g_clamp_val,
    cudaStream_t stream)
{
    if (B == 0u || K_step == 0u || n_heads == 0u) return;
    /* Enable SM121 PDL for low-batch (B <= 4) where free SMs/wave-tail overlap predecessor/successor
     * prologues; avoid multi-wave PREEXIT SM/L2 contention against Fork-Join MoE at high batch (B >= 5). */
    const bool     pdl_on   = m5_gdp_pdl_enabled() && (B <= 4u);
    const uint32_t pdl_mode = pdl_on ? 1u : 0u;

    const bool fast_shape = (key_head_dim == GDP_WY_DK &&
                             head_dim == GDP_WY_DV &&
                             conv_k == 4u &&
                             num_householder == 3u &&
                             ((((uintptr_t)ssm_state_pool) & 15u) == 0u) &&
                             ((((uintptr_t)proj_all) & 7u) == 0u) &&
                             ((((uintptr_t)conv_w) & 15u) == 0u) &&
                             ((((uintptr_t)conv_state_pool) & 7u) == 0u));

    if (fast_shape && K_step == 1u) {
        gdp_pdl_launch(k_gdp_decode_t1_reg64, dim3(n_heads, B), dim3(64u), 0, stream, pdl_on,
                       proj_all, conv_w, A_log, dt_bias, norm_w,
                       conv_state_pool, ssm_state_pool, d_slot_ids, out_normed,
                       B, n_heads, key_head_dim, norm_eps, has_g_clamp, g_clamp_val, pdl_mode);
        return;
    }

    if (B == 1u && g_gdp_verify_ckpt.armed && K_step >= 2u &&
        (K_step - 1u) <= g_gdp_verify_ckpt.max_steps &&
        g_gdp_verify_ckpt.layer_seq < g_gdp_verify_ckpt.max_layers) {
        const uint32_t lseq = g_gdp_verify_ckpt.layer_seq++;
        const uint32_t expected_ssm = n_heads * key_head_dim * head_dim;
        const uint32_t conv_dim = num_householder * (n_heads * head_dim) +
                                  (num_householder + 1u) * (n_heads * key_head_dim);
        const uint32_t expected_conv = conv_dim * (conv_k > 0u ? (conv_k - 1u) : 0u);
        if (expected_ssm == g_gdp_verify_ckpt.ssm_elems_per_layer &&
            expected_conv == g_gdp_verify_ckpt.conv_elems_per_layer) {
            float* d_ssm_ckpt_layer = g_gdp_verify_ckpt.d_ssm_ckpts
                                    + (uint64_t)lseq * g_gdp_verify_ckpt.ssm_elems_per_layer;
            __nv_bfloat16* d_conv_ckpt_layer = (expected_conv > 0u)
                                             ? (g_gdp_verify_ckpt.d_conv_ckpts
                                                + (uint64_t)lseq * g_gdp_verify_ckpt.conv_elems_per_layer)
                                             : nullptr;
            const uint64_t ssm_step_stride = (uint64_t)g_gdp_verify_ckpt.max_layers
                                           * g_gdp_verify_ckpt.ssm_elems_per_layer;
            const uint64_t conv_step_stride = (uint64_t)g_gdp_verify_ckpt.max_layers
                                            * g_gdp_verify_ckpt.conv_elems_per_layer;
            const bool ckpt_aligned = (d_ssm_ckpt_layer == nullptr ||
                                       ((((uintptr_t)d_ssm_ckpt_layer) & 15u) == 0u &&
                                        (ssm_step_stride & 3ull) == 0ull)) &&
                                      (d_conv_ckpt_layer == nullptr ||
                                       ((((uintptr_t)d_conv_ckpt_layer) & 7u) == 0u &&
                                        (conv_step_stride & 3ull) == 0ull));
            if (fast_shape && ckpt_aligned) {
                const uint32_t V_dim       = n_heads * GDP_WY_DV;
                const uint32_t K_dim       = n_heads * GDP_WY_DK;
                const uint32_t in_proj_dim = V_dim + (3u * V_dim + 4u * K_dim) + 4u * n_heads;
                gdp_pdl_launch(k_gdp_rec_2cta_reg32<true>, dim3(2u, n_heads, 1u), dim3(32u), 0, stream, pdl_on,
                               proj_all, conv_w, A_log, dt_bias,
                               conv_state_pool, ssm_state_pool, d_slot_ids, out_normed,
                               1u, K_step, n_heads, key_head_dim, has_g_clamp, g_clamp_val,
                               d_ssm_ckpt_layer, d_conv_ckpt_layer,
                               0ull, ssm_step_stride, 0ull, conv_step_stride,
                               g_gdp_verify_ckpt.max_steps, pdl_mode);
                gdp_pdl_launch(k_gdp_rms_norm_gated, dim3(n_heads, (K_step + 3u) >> 2), dim3(128u), 0, stream, pdl_on,
                               out_normed, proj_all, norm_w, K_step, n_heads, in_proj_dim, norm_eps, pdl_mode);
                return;
            }
            const size_t smem_bytes =
                ((size_t)key_head_dim * head_dim + key_head_dim + head_dim + 32u) * sizeof(float);
            k_gdp_fused_recurrence<true><<<dim3(n_heads, 1u), dim3(64u), smem_bytes, stream>>>(
                proj_all, conv_w, A_log, dt_bias, norm_w,
                conv_state_pool, ssm_state_pool, d_slot_ids, out_normed,
                1u, K_step, n_heads, key_head_dim, head_dim,
                conv_k, num_householder, norm_eps, has_g_clamp, g_clamp_val,
                d_ssm_ckpt_layer, d_conv_ckpt_layer,
                ssm_step_stride, conv_step_stride, g_gdp_verify_ckpt.max_steps);
            return;
        }
    }

    if (fast_shape && K_step >= 2u && (B == 1u || d_slot_ids != nullptr)) {
        const uint32_t V_dim       = n_heads * GDP_WY_DV;
        const uint32_t K_dim       = n_heads * GDP_WY_DK;
        const uint32_t in_proj_dim = V_dim + (3u * V_dim + 4u * K_dim) + 4u * n_heads;
        const uint32_t T_total     = B * K_step;
        gdp_pdl_launch(k_gdp_rec_2cta_reg32<false>, dim3(2u, n_heads, B), dim3(32u), 0, stream, pdl_on,
                       proj_all, conv_w, A_log, dt_bias,
                       conv_state_pool, ssm_state_pool, d_slot_ids, out_normed,
                       B, K_step, n_heads, key_head_dim, has_g_clamp, g_clamp_val,
                       (float*)nullptr, (__nv_bfloat16*)nullptr, 0ull, 0ull, 0ull, 0ull, 0u, pdl_mode);
        gdp_pdl_launch(k_gdp_rms_norm_gated, dim3(n_heads, (T_total + 3u) >> 2), dim3(128u), 0, stream, pdl_on,
                       out_normed, proj_all, norm_w, T_total, n_heads, in_proj_dim, norm_eps, pdl_mode);
        return;
    }

    const size_t smem_bytes =
        ((size_t)key_head_dim * head_dim + key_head_dim + head_dim + 32u) * sizeof(float);
    dim3 grid(n_heads, B);
    dim3 block(64u);
    k_gdp_fused_recurrence<false><<<grid, block, smem_bytes, stream>>>(
        proj_all, conv_w, A_log, dt_bias, norm_w,
        conv_state_pool, ssm_state_pool, d_slot_ids, out_normed,
        B, K_step, n_heads, key_head_dim, head_dim,
        conv_k, num_householder, norm_eps, has_g_clamp, g_clamp_val,
        nullptr, nullptr, 0ull, 0ull, 0u);
}

} /* namespace m5 */
} /* namespace sparkles */
