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
#include <mutex>
#include <stdint.h>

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
 *   - SMEM  = 2,840 B static (vs 33.5 KiB -> 11.8x smaller, full Fork-Join MoE coexistence!)
 *   - STACK:0 LOCAL:0 via immediate-offset streaming loads/stores + __syncwarp() LDS cap! */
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
    float norm_eps, bool has_g_clamp, float g_clamp_val)
{
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (h >= n_heads || b >= B) return;

    const uint32_t tid  = threadIdx.x; /* 0..63 = v */
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slot = d_slot_ids ? d_slot_ids[b] : 0u;

    const uint32_t V_dim       = n_heads * 64u;
    const uint32_t K_dim       = n_heads * 128u;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;
    const uint32_t off_V       = V_dim;
    const uint32_t off_K       = V_dim + 3u * V_dim;
    const uint32_t off_beta    = V_dim + conv_dim;
    const uint32_t off_a       = off_beta + 3u * n_heads;

    const __nv_bfloat16* row = proj_all + (uint64_t)b * in_proj_dim;
    __nv_bfloat16* slot_conv = conv_state_pool + (uint64_t)slot * (uint64_t)conv_dim * 3ull;
    float* slot_ssm          = ssm_state_pool + ((uint64_t)slot * n_heads + h) * 8192ull;

    __shared__ alignas(16) float s_kq[4][128];
    __shared__ alignas(16) float s_v[3][64];
    __shared__ float s_red[2];
    __shared__ float s_meta[4];

    /* 1. Parallel 2-warp vectorized conv4+SiLU + 0-ULP L2-norm BEFORE loading s[128] (STACK:0!) */
    {
        const uint64_t pol = l2_evict_first_policy();
        const float qk_scale = rsqrtf((float)key_head_dim);
        #pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t uq = warp + pass * 2u;
            const uint32_t k_off = uq * K_dim + h * 128u + lane * 4u;
            const uint32_t ch0   = 3u * V_dim + k_off;
            const uint2 x4 = *reinterpret_cast<const uint2*>(row + off_K + k_off);
            const float4 ck = gdp_conv4_step4_t1(
                x4, slot_conv + (uint64_t)ch0 * 3ull, conv_w + (uint64_t)ch0 * 4ull, pol);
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
                const uint32_t x2 = *reinterpret_cast<const uint32_t*>(row + off_V + v_off);
                *reinterpret_cast<float2*>(&s_v[u][lane * 2u]) = gdp_conv4_step2_t1(
                    x2, slot_conv + (uint64_t)v_off * 3ull, conv_w + (uint64_t)v_off * 4ull, pol);
            }
        } else {
            const uint32_t v_off = 2u * V_dim + h * 64u + lane * 2u;
            const uint32_t x2 = *reinterpret_cast<const uint32_t*>(row + off_V + v_off);
            *reinterpret_cast<float2*>(&s_v[2][lane * 2u]) = gdp_conv4_step2_t1(
                x2, slot_conv + (uint64_t)v_off * 3ull, conv_w + (uint64_t)v_off * 4ull, pol);
            if (lane == 0u) {
                const float a_val = __bfloat162float(row[off_a + h]);
                float log_g = -expf(A_log[h]) * dev_softplus(a_val + dt_bias[h]);
                if (has_g_clamp && log_g < g_clamp_val) log_g = g_clamp_val;
                s_meta[0] = expf(log_g);
                s_meta[1] = fast_sigmoid_f32(__bfloat162float(row[off_beta + 0u * n_heads + h]));
                s_meta[2] = fast_sigmoid_f32(__bfloat162float(row[off_beta + 1u * n_heads + h]));
                s_meta[3] = fast_sigmoid_f32(__bfloat162float(row[off_beta + 2u * n_heads + h]));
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
    const float gate_v = __bfloat162float(row[h * 64u + tid]);
    const float zv     = o_bf16 * fast_silu_f32(gate_v);
    const float wsq    = warp_sum(fmaf(zv, zv, 0.0f));
    if (lane == 0u) s_red[warp] = wsq;
    __syncthreads();
    const float z_inv = rsqrtf((s_red[0] + s_red[1]) * 0.015625f + norm_eps);
    const float nw    = __bfloat162float(norm_w[h * 64u + tid]);
    out_normed[(uint64_t)b * V_dim + h * 64u + tid] = __float2bfloat16_rn(zv * z_inv * nw);
}

/* 0-ULP Bit-Exact 2-CTA-per-head Multi-Token GDP Recurrence (B == 1, T >= 2, optional checkpoints).
 *   - Grid  = (2, n_heads) -> 48 CTAs on GB10 (100% SM saturation for MTP-3 verify & T<64 prefill!)
 *   - Block = 32 (1 warp, ZERO CTA __syncthreads() barriers, 128 state regs/thread, STACK:0 LOCAL:0!)
 *   - Conv4 history stays 100% SMEM-resident across T tokens; writes BF16 pre-norm O to out_pre_norm
 *     followed by warp-only k_gdp_rms_norm_gated. */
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
    uint32_t T, uint32_t n_heads, uint32_t key_head_dim,
    bool has_g_clamp, float g_clamp_val,
    float* __restrict__ d_ssm_ckpt_layer,
    __nv_bfloat16* __restrict__ d_conv_ckpt_layer,
    uint64_t ssm_ckpt_step_stride,
    uint64_t conv_ckpt_step_stride,
    uint32_t ckpt_max_steps)
{
    const uint32_t v_blk = blockIdx.x;
    const uint32_t h     = blockIdx.y;
    if (h >= n_heads) return;

    const uint32_t lane  = threadIdx.x; /* 0..31 */
    const uint32_t v_off = v_blk * 32u;
    const uint32_t dv    = v_off + lane;
    const uint32_t slot  = d_slot_ids ? d_slot_ids[0] : 0u;

    const uint32_t V_dim       = n_heads * 64u;
    const uint32_t K_dim       = n_heads * 128u;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;
    const uint32_t off_V       = V_dim;
    const uint32_t off_K       = V_dim + 3u * V_dim;
    const uint32_t off_beta    = V_dim + conv_dim;
    const uint32_t off_a       = off_beta + 3u * n_heads;

    __nv_bfloat16* conv_state = conv_state_pool + (uint64_t)slot * (uint64_t)conv_dim * 3ull;
    float* slot_ssm           = ssm_state_pool + ((uint64_t)slot * n_heads + h) * 8192ull;

    __shared__ alignas(16) float s_kq[4][128];
    __shared__ alignas(16) float s_v[3][32];
    __shared__ alignas(16) uint2 s_kh[4][32][3];
    __shared__ alignas(16) uint32_t s_vh[3][16][3];
    __shared__ float s_const[3]; /* [0]=a_amp, [1]=dt_b, [2]=qk_scale */

    /* 1. Load conv4 history and head scalars into SMEM */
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
        if (lane == 0u) {
            s_const[0] = expf(A_log[h]);
            s_const[1] = dt_bias[h];
            s_const[2] = rsqrtf((float)key_head_dim);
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
        const __nv_bfloat16* row = proj_all + (uint64_t)t * in_proj_dim;
        const bool do_ckpt_t = ENABLE_CKPT && (t + 1u < T) && (t < ckpt_max_steps);
        __nv_bfloat16* ckpt_conv_t = (do_ckpt_t && d_conv_ckpt_layer != nullptr)
            ? (d_conv_ckpt_layer + (uint64_t)t * conv_ckpt_step_stride)
            : nullptr;

        /* 2a. K0..K2, Q conv4 + SiLU + 0-ULP L2-norm (#pragma unroll 1 keeps regs low!) */
        #pragma unroll 1
        for (uint32_t uq = 0u; uq < 4u; ++uq) {
            const uint32_t k_off = uq * K_dim + h * 128u + lane * 4u;
            const uint32_t ch0   = 3u * V_dim + k_off;
            const uint2 x4_u2    = *reinterpret_cast<const uint2*>(row + off_K + k_off);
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
                const uint32_t x2_u32 = *reinterpret_cast<const uint32_t*>(row + off_V + ch0);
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

        const float a_val = __bfloat162float(row[off_a + h]);
        float log_g = -s_const[0] * dev_softplus(a_val + s_const[1]);
        if (has_g_clamp && log_g < g_clamp_val) log_g = g_clamp_val;
        const float decay = expf(log_g);

        /* 2c. Three 0-ULP Bit-Exact Householder updates with __syncwarp() LDS cap -> STACK:0! */
        {
            const float beta0 = fast_sigmoid_f32(__bfloat162float(row[off_beta + 0u * n_heads + h]));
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
            const float beta_u = fast_sigmoid_f32(__bfloat162float(row[off_beta + u * n_heads + h]));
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
                float* base = d_ssm_ckpt_layer + (uint64_t)t * ssm_ckpt_step_stride + (uint64_t)h * 8192ull + dv;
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
        out_pre_norm[(uint64_t)t * V_dim + h * 64u + dv] = __float2bfloat16_rn(o_val);
    }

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
 * Chunked Parallel WY + SM121 TF32 Tensor Core (m16n8k8) GDP Prefill
 *   - Specialized for Mistral 5 Nano & Flash exact GDP invariants:
 *       D_k = 128, D_v = 64, conv_k = 4, num_householder = 3
 *   - Chunk size CHUNK_T = 16 tokens -> CHUNK_L = 3 * 16 = 48 Householder steps
 *   - Full FP32 intermediate buffers (K, Q, W, U0, M_QK, S, U), FP64 cumulative
 *     log-decay prefix sum G (zero cancellation on steep-decay heads with
 *     A_log up to 7.84+), and native SM121 TF32 Tensor Cores (10-bit mantissa,
 *     cvt.rna.tf32.f32) with L2-resident sub-batching (128t -> ~14.4 MiB scratch).
 *   - 3-stage pipeline:
 *       1. k_gdp_wy_prep_tc: parallel across (n_chunks, n_heads). Fuses causal
 *          conv4+SiLU+L2-norm (K, Q, V), FP64 softplus log-decay prefix sum G,
 *          TF32 m16n8k8 Gram matrices (K@K^T, Q@K^T), FP32 (I+A)^{-1} solve,
 *          and TF32 WY factors W = (T*diag(beta*exp(G)))@K and
 *          U0 = (T*diag(beta))@V.
 *       2. k_gdp_wy_recurrence_tc: Grid = (2, n_heads) (48 CTAs on GB10 for
 *          Nano -> 100% SM utilization). Each warp holds 8 V-rows x 128 K-cols
 *          of FP32 state S in 32 registers/thread across all chunks, updating
 *          U = U0 - W@S, O = exp(G)*(Q@S) + M_QK@U, S = exp(G_end)*S + K^T@U_dec
 *          using native SM121 TF32 m16n8k8 Tensor Cores!
 *       3. k_gdp_update_conv_state + k_gdp_rms_norm_gated: parallel conv_state
 *          tail copy and Mamba2-style RMSNormGated(O, gate, norm_w).
 * ============================================================================ */

static constexpr uint32_t GDP_WY_CHUNK_T   = 16u;
static constexpr uint32_t GDP_WY_CHUNK_L   = 48u; /* 3 * 16 */
static constexpr uint32_t GDP_WY_DK        = 128u;
static constexpr uint32_t GDP_WY_DV        = 64u;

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

/* Dual-access zero-bank-conflict XOR swizzle for [R][128] 32-bit SMEM arrays:
 *   - 0 bank conflicts for row-major ldmatrix.x4 / ldmatrix.x2 (16B chunks c4 in 0..31)
 *   - 0 bank conflicts for col-major scalar LDS (4 rows x 8 cols per warp) */
__device__ __forceinline__ uint32_t gdp_swiz_c128(uint32_t r, uint32_t c) {
    return c ^ (((r & 3u) << 3) | (r & 4u));
}

__device__ __forceinline__ uint32_t gdp_swiz_c4(uint32_t r, uint32_t c4) {
    return c4 ^ (((r & 3u) << 1) | ((r & 4u) >> 2));
}

__device__ __forceinline__ float gdp_silu_f32(float x) {
    return fast_silu_f32(x);
}

struct alignas(16) FusedGdpSmem {
    uint32_t K[GDP_WY_CHUNK_L][GDP_WY_DK];         /* 24,576 B (XOR-swizzled TF32) */
    uint32_t Q[GDP_WY_CHUNK_T][132];               /*  8,448 B (TF32) */
    uint32_t M[GDP_WY_CHUNK_T][52];                /*  3,328 B (TF32) */
    float    U_f32[32][52];                        /*  6,656 B (exact FP32 U0 / U) */
    union {
        struct {
            alignas(16) __nv_bfloat16 bf16_kq[4][GDP_WY_CHUNK_T][GDP_WY_DK]; /* 16,384 B [0..16,384) */
        } p1;                                      /* 16,384 B */
        struct {
            uint32_t W[GDP_WY_CHUNK_L][GDP_WY_DK]; /* 24,576 B [0..24,576) */
            union {
                float    T[GDP_WY_CHUNK_L][52];    /*  9,984 B [24,576..34,560) */
                uint32_t TU[GDP_WY_CHUNK_L][52];   /*  9,984 B (in-place TF32 in Phase 4b) */
            };
            union {
                float    A[GDP_WY_CHUNK_L][52];    /*  9,984 B [34,560..44,544) */
                uint32_t TW[GDP_WY_CHUNK_L][52];   /*  9,984 B */
                uint32_t VT[32][52];               /*  6,656 B */
            };
            alignas(16) __nv_bfloat16 bf16_v[3][GDP_WY_CHUNK_T][32]; /* 3,072 B [44,544..47,616) */
        } prep;                                    /* 47,616 B */
        struct {
            union {
                uint32_t W[GDP_WY_CHUNK_L][GDP_WY_DK]; /* 24,576 B [0..24,576) */
                struct {
                    uint8_t _kq_overlap[16384];        /* [0..16,384): live p1.bf16_kq(c+1) cp.async! */
                    float   part_o[2][16][32];         /* [16,384..20,480): 4,096 B, 100% DISJOINT! */
                };
            };
            uint32_t S[32][132];                       /* 16,896 B [24,576..41,472) */
            union {
                float    part_u[32][52];               /*  6,656 B [41,472..48,128) */
                uint32_t U_tf32[32][52];               /*  6,656 B [41,472..48,128) */
            };
        } rec;                                         /* 48,128 B */
    } u;                                           /* 48,128 B */
    __nv_bfloat16 v_hist[3][3][32];                /*    576 B (zero-DRAM V conv4 carry across chunks) */
    double s_G[GDP_WY_CHUNK_T];                    /*    128 B (exact FP64 cumulative log-decay) */
    float  s_decay[GDP_WY_CHUNK_T][GDP_WY_CHUNK_T];/*  1,024 B (exact FP64-diff -> FP32 exp(G[r]-G[c])) */
    float  s_beta[GDP_WY_CHUNK_L];                 /*    192 B */
    float  s_beta_expG[GDP_WY_CHUNK_L];            /*    192 B */
    float  s_red[4][GDP_WY_CHUNK_T][4];            /*  1,024 B (disjoint Pass 0 [0,1] & Pass 1 [2,3] -> 0 WAR!) */
};
static_assert(sizeof(FusedGdpSmem) <= 98304u, "FusedGdpSmem must fit SM121 99 KiB opt-in SMEM");

/* Fully Fused Zero-Global-Scratch SM121 TF32 Chunked WY GDP Prefill Kernel:
 *   - Grid  = (2, n_heads) (32 V-cols/CTA -> 48 CTAs = 100% of GB10's 48 SMs!)
 *   - Block = 256 threads (8 warps = 2 warps/SM sub-partition: wk = warp>>2, wv = warp&3)
 *   - Dynamic SMEM = sizeof(FusedGdpSmem) (~93 KiB): K, Q, M, A, T, TW, W, VT, U, S stay
 *     100% SMEM/register-resident across ALL chunks! ZERO global scratch writes or reads!
 *   - Register-resident ILP=4 conv4+SiLU+L2-norm (0 FP32 SMEM round-trip, 0 DRAM history re-reads),
 *     exact FP64 cumulative log-decay G + 16x16 s_decay table, exact FP32 16x16 diag + TF32 HMMA
 *     off-diag block inversion, paired-N A-reuse HMMAs, and early c+1 cp.async overlap after Step 2a! */
__global__ void __launch_bounds__(256, 1) k_gdp_wy_fused_tc(
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_state,
    float* __restrict__ ssm_state,     /* [n_heads, 128, 64] FP32 in/out */
    __nv_bfloat16* __restrict__ d_O,   /* [T, n_heads, 64] BF16 out (pre-RMSNormGated) */
    uint32_t T,
    uint32_t n_heads,
    bool has_g_clamp,
    float g_clamp_val)
{
    extern __shared__ __align__(16) uint8_t smem_raw[];
    FusedGdpSmem& sm = *reinterpret_cast<FusedGdpSmem*>(smem_raw);

    const uint32_t v0   = blockIdx.x * 32u;
    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t wk   = warp >> 2; /* 0..1 (K-half: 0..63 / 64..127) */
    const uint32_t wv   = warp & 3u; /* 0..3 (V-quarter: 8 cols/warp) */

    const uint32_t V_dim       = n_heads * GDP_WY_DV;
    const uint32_t K_dim       = n_heads * GDP_WY_DK;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;

    const uint32_t off_V    = V_dim;
    const uint32_t off_K    = V_dim + 3u * V_dim;
    const uint32_t off_beta = V_dim + conv_dim;
    const uint32_t off_a    = off_beta + 3u * n_heads;

    const uint32_t num_chunks = (T + GDP_WY_CHUNK_T - 1u) >> 4;
    const uint32_t lv_a       = wv * 8u + tid4 * 2u;
    const uint32_t lv_b       = lv_a + 1u;
    const uint32_t dv_a       = v0 + lv_a;
    const uint32_t k_base_w   = wk * 64u;
    const uint32_t ks_off     = wk * 8u;

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c4   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c4   = (lane >> 3) & 1u;
    const uint32_t sb_row     = wv * 8u + ldm_b_row;

    const float a_amp = expf(A_log[h]);
    const float dt_b  = dt_bias[h];

    /* Load initial FP32 state S[h, 128, 64] into 16 registers/thread ONCE across all chunks! */
    float* s_head = ssm_state + (uint64_t)h * (GDP_WY_DK * GDP_WY_DV);
    float s0[4], s1[4], s2[4], s3[4];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        const float2 va = *reinterpret_cast<const float2*>(s_head + (k_base_w + ks * 16u + gid) * GDP_WY_DV + dv_a);
        const float2 vb = *reinterpret_cast<const float2*>(s_head + (k_base_w + ks * 16u + gid + 8u) * GDP_WY_DV + dv_a);
        s0[ks] = va.x; s1[ks] = va.y;
        s2[ks] = vb.x; s3[ks] = vb.y;
    }

    /* Preload conv4 weights AND initial 3-tap history in registers for K0..K2, Q (0 DRAM history re-reads!) */
    const uint32_t half_blk = tid >> 7;      /* 0 or 1 */
    const uint32_t w_in     = (tid >> 5) & 3u;
    const uint32_t k_ch     = tid & 127u;    /* 0..127 */

    float kw0_0, kw1_0, kw2_0, kw3_0;
    float kw0_1, kw1_1, kw2_1, kw3_1;
    float kh0_0, kh1_0, kh2_0;
    float kh0_1, kh1_1, kh2_1;
    {
        const uint32_t ch0 = 3u * V_dim + (0u + half_blk) * K_dim + h * GDP_WY_DK + k_ch;
        const uint32_t ch1 = 3u * V_dim + (2u + half_blk) * K_dim + h * GDP_WY_DK + k_ch;
        load_conv4_w(conv_w + (uint64_t)ch0 * 4ull, kw0_0, kw1_0, kw2_0, kw3_0);
        load_conv4_w(conv_w + (uint64_t)ch1 * 4ull, kw0_1, kw1_1, kw2_1, kw3_1);
        const __nv_bfloat16* st0 = conv_state + (uint64_t)ch0 * 3ull;
        const __nv_bfloat16* st1 = conv_state + (uint64_t)ch1 * 3ull;
        kh0_0 = __bfloat162float(st0[0]); kh1_0 = __bfloat162float(st0[1]); kh2_0 = __bfloat162float(st0[2]);
        kh0_1 = __bfloat162float(st1[0]); kh1_1 = __bfloat162float(st1[1]); kh2_1 = __bfloat162float(st1[2]);
    }

    /* Preload conv4 weights for V + initial V conv_state into sm.v_hist[3][3][32] */
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    const uint32_t v_half   = (tid < 192u) ? (tid / 96u) : 0u;
    const uint32_t v_uv     = (tid < 192u) ? (tid - v_half * 96u) : 0u;
    const uint32_t v_u      = v_uv >> 5;   /* 0..2 */
    const uint32_t v_lv     = v_uv & 31u;  /* 0..31 */
    const uint32_t v_ch     = v_u * V_dim + h * GDP_WY_DV + v0 + v_lv;
    if (tid < 192u) {
        load_conv4_w(conv_w + (uint64_t)v_ch * 4ull, vw0, vw1, vw2, vw3);
    }
    if (tid < 96u) {
        const uint32_t vu   = tid >> 5;
        const uint32_t vlv  = tid & 31u;
        const uint32_t vch0 = vu * V_dim + h * GDP_WY_DV + v0 + vlv;
        const __nv_bfloat16* st_row = conv_state + (uint64_t)vch0 * 3ull;
        sm.v_hist[vu][0][vlv] = st_row[0];
        sm.v_hist[vu][1][vlv] = st_row[1];
        sm.v_hist[vu][2][vlv] = st_row[2];
    }

    const uint32_t cp_r  = tid >> 4;   /* 0..15 (16 tokens in parallel) */
    const uint32_t cp_c8 = tid & 15u;  /* 0..15 (16 x uint4 = 256B = 128 BF16) */

    auto issue_kq_cp_async = [&](uint32_t chunk_c) {
        const uint32_t ct0  = chunk_c * GDP_WY_CHUNK_T;
        const uint32_t cval = min(GDP_WY_CHUNK_T, T - ct0);
        const bool     cp_v = (cp_r < cval);
        #pragma unroll
        for (uint32_t uq = 0u; uq < 4u; ++uq) {
            const uint32_t pcol = off_K + uq * K_dim + h * GDP_WY_DK + cp_c8 * 8u;
            cp_async_ca_16(&sm.u.p1.bf16_kq[uq][cp_r][cp_c8 * 8u],
                           cp_v ? (proj_all + (uint64_t)(ct0 + cp_r) * in_proj_dim + pcol) : proj_all,
                           cp_v ? 16 : 0);
        }
        cp_async_commit();
    };

    if (num_chunks > 0u) issue_kq_cp_async(0u);

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t t0     = c * GDP_WY_CHUNK_T;
        const uint32_t valid  = min(GDP_WY_CHUNK_T, T - t0);
        const uint32_t valid3 = valid * 3u;

        /* ---- Phase 1a (overlapped with chunk c's K/Q cp.async!): FP64 cumulative G & beta ---- */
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

        /* Precompute ALL 16x16 exact FP64-diff decay weights in 1 parallel op/thread (0 FP64 in Phase 2!). */
        {
            const uint32_t dr = tid >> 4;
            const uint32_t dc = tid & 15u;
            sm.s_decay[dr][dc] = (dc <= dr) ? expf((float)(sm.s_G[dr] - sm.s_G[dc])) : 0.0f;
        }

        /* ---- Phase 1b+1c: Register-Resident ILP=4 Conv4 + SiLU + L2-norm (0 FP32 SMEM round-trip!) ---- */
        {
            /* Pass 0: K0 (half_blk=0) and K1 (half_blk=1) */
            float r[16];
            float x0 = kh0_0, x1 = kh1_0, x2 = kh2_0;
            #pragma unroll
            for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; lt += 4u) {
                const float x3 = __bfloat162float(sm.u.p1.bf16_kq[half_blk][lt + 0u][k_ch]);
                const float x4 = __bfloat162float(sm.u.p1.bf16_kq[half_blk][lt + 1u][k_ch]);
                const float x5 = __bfloat162float(sm.u.p1.bf16_kq[half_blk][lt + 2u][k_ch]);
                const float x6 = __bfloat162float(sm.u.p1.bf16_kq[half_blk][lt + 3u][k_ch]);
                const float a0 = fmaf(x3, kw3_0, fmaf(x2, kw2_0, fmaf(x1, kw1_0, x0 * kw0_0)));
                const float a1 = fmaf(x4, kw3_0, fmaf(x3, kw2_0, fmaf(x2, kw1_0, x1 * kw0_0)));
                const float a2 = fmaf(x5, kw3_0, fmaf(x4, kw2_0, fmaf(x3, kw1_0, x2 * kw0_0)));
                const float a3 = fmaf(x6, kw3_0, fmaf(x5, kw2_0, fmaf(x4, kw1_0, x3 * kw0_0)));
                x0 = x4; x1 = x5; x2 = x6;
                const float ck0 = (lt + 0u < valid) ? gdp_silu_f32(a0) : 0.0f;
                const float ck1 = (lt + 1u < valid) ? gdp_silu_f32(a1) : 0.0f;
                const float ck2 = (lt + 2u < valid) ? gdp_silu_f32(a2) : 0.0f;
                const float ck3 = (lt + 3u < valid) ? gdp_silu_f32(a3) : 0.0f;
                r[lt + 0u] = ck0; r[lt + 1u] = ck1; r[lt + 2u] = ck2; r[lt + 3u] = ck3;
                float s0 = ck0 * ck0, s1 = ck1 * ck1, s2 = ck2 * ck2, s3 = ck3 * ck3;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, off);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, off);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, off);
                    s3 += __shfl_xor_sync(0xffffffffu, s3, off);
                }
                if (lane == 0u) {
                    sm.s_red[half_blk][lt + 0u][w_in] = s0;
                    sm.s_red[half_blk][lt + 1u][w_in] = s1;
                    sm.s_red[half_blk][lt + 2u][w_in] = s2;
                    sm.s_red[half_blk][lt + 3u][w_in] = s3;
                }
            }
            kh0_0 = x0; kh1_0 = x1; kh2_0 = x2;
            __syncthreads();

            float inv_lane = 0.0f;
            if (lane < valid) {
                const float sq = (sm.s_red[half_blk][lane][0] + sm.s_red[half_blk][lane][1])
                               + (sm.s_red[half_blk][lane][2] + sm.s_red[half_blk][lane][3]);
                inv_lane = rsqrtf(sq + M5_GDP_L2_EPS);
            }
            #pragma unroll
            for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; lt += 4u) {
                const float i0 = __shfl_sync(0xffffffffu, inv_lane, lt + 0u);
                const float i1 = __shfl_sync(0xffffffffu, inv_lane, lt + 1u);
                const float i2 = __shfl_sync(0xffffffffu, inv_lane, lt + 2u);
                const float i3 = __shfl_sync(0xffffffffu, inv_lane, lt + 3u);
                const uint32_t st0 = (lt + 0u) * 3u + half_blk;
                const uint32_t st1 = (lt + 1u) * 3u + half_blk;
                const uint32_t st2 = (lt + 2u) * 3u + half_blk;
                const uint32_t st3 = (lt + 3u) * 3u + half_blk;
                sm.K[st0][gdp_swiz_c128(st0, k_ch)] = f32_to_tf32_rna(r[lt + 0u] * i0);
                sm.K[st1][gdp_swiz_c128(st1, k_ch)] = f32_to_tf32_rna(r[lt + 1u] * i1);
                sm.K[st2][gdp_swiz_c128(st2, k_ch)] = f32_to_tf32_rna(r[lt + 2u] * i2);
                sm.K[st3][gdp_swiz_c128(st3, k_ch)] = f32_to_tf32_rna(r[lt + 3u] * i3);
            }
        }
        {
            /* Pass 1: K2 (half_blk=0) and Q (half_blk=1) */
            float r[16];
            const uint32_t uq = 2u + half_blk;
            float x0 = kh0_1, x1 = kh1_1, x2 = kh2_1;
            #pragma unroll
            for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; lt += 4u) {
                const float x3 = __bfloat162float(sm.u.p1.bf16_kq[uq][lt + 0u][k_ch]);
                const float x4 = __bfloat162float(sm.u.p1.bf16_kq[uq][lt + 1u][k_ch]);
                const float x5 = __bfloat162float(sm.u.p1.bf16_kq[uq][lt + 2u][k_ch]);
                const float x6 = __bfloat162float(sm.u.p1.bf16_kq[uq][lt + 3u][k_ch]);
                const float a0 = fmaf(x3, kw3_1, fmaf(x2, kw2_1, fmaf(x1, kw1_1, x0 * kw0_1)));
                const float a1 = fmaf(x4, kw3_1, fmaf(x3, kw2_1, fmaf(x2, kw1_1, x1 * kw0_1)));
                const float a2 = fmaf(x5, kw3_1, fmaf(x4, kw2_1, fmaf(x3, kw1_1, x2 * kw0_1)));
                const float a3 = fmaf(x6, kw3_1, fmaf(x5, kw2_1, fmaf(x4, kw1_1, x3 * kw0_1)));
                x0 = x4; x1 = x5; x2 = x6;
                const float ck0 = (lt + 0u < valid) ? gdp_silu_f32(a0) : 0.0f;
                const float ck1 = (lt + 1u < valid) ? gdp_silu_f32(a1) : 0.0f;
                const float ck2 = (lt + 2u < valid) ? gdp_silu_f32(a2) : 0.0f;
                const float ck3 = (lt + 3u < valid) ? gdp_silu_f32(a3) : 0.0f;
                r[lt + 0u] = ck0; r[lt + 1u] = ck1; r[lt + 2u] = ck2; r[lt + 3u] = ck3;
                float s0 = ck0 * ck0, s1 = ck1 * ck1, s2 = ck2 * ck2, s3 = ck3 * ck3;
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
            kh0_1 = x0; kh1_1 = x1; kh2_1 = x2;
            __syncthreads();

            float inv_lane = 0.0f;
            if (lane < valid) {
                const float sq = (sm.s_red[uq][lane][0] + sm.s_red[uq][lane][1])
                               + (sm.s_red[uq][lane][2] + sm.s_red[uq][lane][3]);
                inv_lane = rsqrtf(sq + M5_GDP_L2_EPS);
                if (half_blk == 1u) inv_lane *= M5_GDP_INV_SQRT_KD;
            }
            if (half_blk == 0u) {
                #pragma unroll
                for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; lt += 4u) {
                    const float i0 = __shfl_sync(0xffffffffu, inv_lane, lt + 0u);
                    const float i1 = __shfl_sync(0xffffffffu, inv_lane, lt + 1u);
                    const float i2 = __shfl_sync(0xffffffffu, inv_lane, lt + 2u);
                    const float i3 = __shfl_sync(0xffffffffu, inv_lane, lt + 3u);
                    const uint32_t st0 = (lt + 0u) * 3u + 2u;
                    const uint32_t st1 = (lt + 1u) * 3u + 2u;
                    const uint32_t st2 = (lt + 2u) * 3u + 2u;
                    const uint32_t st3 = (lt + 3u) * 3u + 2u;
                    sm.K[st0][gdp_swiz_c128(st0, k_ch)] = f32_to_tf32_rna(r[lt + 0u] * i0);
                    sm.K[st1][gdp_swiz_c128(st1, k_ch)] = f32_to_tf32_rna(r[lt + 1u] * i1);
                    sm.K[st2][gdp_swiz_c128(st2, k_ch)] = f32_to_tf32_rna(r[lt + 2u] * i2);
                    sm.K[st3][gdp_swiz_c128(st3, k_ch)] = f32_to_tf32_rna(r[lt + 3u] * i3);
                }
            } else {
                #pragma unroll
                for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; lt += 4u) {
                    const float i0 = __shfl_sync(0xffffffffu, inv_lane, lt + 0u);
                    const float i1 = __shfl_sync(0xffffffffu, inv_lane, lt + 1u);
                    const float i2 = __shfl_sync(0xffffffffu, inv_lane, lt + 2u);
                    const float i3 = __shfl_sync(0xffffffffu, inv_lane, lt + 3u);
                    sm.Q[lt + 0u][k_ch] = f32_to_tf32_rna(r[lt + 0u] * i0);
                    sm.Q[lt + 1u][k_ch] = f32_to_tf32_rna(r[lt + 1u] * i1);
                    sm.Q[lt + 2u][k_ch] = f32_to_tf32_rna(r[lt + 2u] * i2);
                    sm.Q[lt + 3u][k_ch] = f32_to_tf32_rna(r[lt + 3u] * i3);
                }
            }
        }
        __syncthreads();

        /* ---- Phase 2: Paired-N A-Reuse TF32 Gram Matrices KK (-> A) & QK (-> M) + Early V cp.async! ---- */
        #pragma unroll 1
        for (uint32_t pidx = warp; pidx < 9u; pidx += 8u) {
            if (pidx < 6u) {
                const uint32_t tm  = (pidx == 0u) ? 0u : ((pidx < 3u) ? 1u : 2u);
                const uint32_t tn0 = (pidx == 0u) ? 0u : ((pidx < 3u) ? ((pidx - 1u) * 2u) : ((pidx - 3u) * 2u));
                const uint32_t r0  = tm * 16u + gid;
                const uint32_t r1  = r0 + 8u;
                const uint32_t ra  = tm * 16u + ldm_a_row;
                const uint32_t rb0 = tn0 * 8u + ldm_b_row;
                const uint32_t rb1 = rb0 + 8u;

                float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
                float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 16u; ++ks) {
                    uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                    gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.K[ra][gdp_swiz_c4(ra, ks * 2u + ldm_a_c4) << 2]);
                    gdp_ldmatrix_x2(b0a, b1a,       &sm.K[rb0][gdp_swiz_c4(rb0, ks * 2u + ldm_b_c4) << 2]);
                    gdp_ldmatrix_x2(b0b, b1b,       &sm.K[rb1][gdp_swiz_c4(rb1, ks * 2u + ldm_b_c4) << 2]);
                    mma_m16n8k8_tf32_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                    mma_m16n8k8_tf32_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
                }

                const uint32_t tr0 = r0 / 3u, tr1 = r1 / 3u;
                const float    br0 = sm.s_beta[r0], br1 = sm.s_beta[r1];
                const uint32_t c0a = tn0 * 8u + tid4 * 2u, c1a = c0a + 1u;
                if (c0a < r0) sm.u.prep.A[r0][c0a] = (r0 < valid3) ? (br0 * sm.s_decay[tr0][c0a / 3u] * d0a) : 0.0f;
                if (c1a < r0) sm.u.prep.A[r0][c1a] = (r0 < valid3) ? (br0 * sm.s_decay[tr0][c1a / 3u] * d1a) : 0.0f;
                if (c0a < r1) sm.u.prep.A[r1][c0a] = (r1 < valid3) ? (br1 * sm.s_decay[tr1][c0a / 3u] * d2a) : 0.0f;
                if (c1a < r1) sm.u.prep.A[r1][c1a] = (r1 < valid3) ? (br1 * sm.s_decay[tr1][c1a / 3u] * d3a) : 0.0f;
                const uint32_t c0b = c0a + 8u, c1b = c1a + 8u;
                if (c0b < r0) sm.u.prep.A[r0][c0b] = (r0 < valid3) ? (br0 * sm.s_decay[tr0][c0b / 3u] * d0b) : 0.0f;
                if (c1b < r0) sm.u.prep.A[r0][c1b] = (r0 < valid3) ? (br0 * sm.s_decay[tr0][c1b / 3u] * d1b) : 0.0f;
                if (c0b < r1) sm.u.prep.A[r1][c0b] = (r1 < valid3) ? (br1 * sm.s_decay[tr1][c0b / 3u] * d2b) : 0.0f;
                if (c1b < r1) sm.u.prep.A[r1][c1b] = (r1 < valid3) ? (br1 * sm.s_decay[tr1][c1b / 3u] * d3b) : 0.0f;
            } else {
                const uint32_t tn0 = (pidx - 6u) * 2u;
                const uint32_t r0  = gid, r1 = gid + 8u;
                const uint32_t rb0 = tn0 * 8u + ldm_b_row, rb1 = rb0 + 8u;

                float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
                float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 16u; ++ks) {
                    uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                    gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.Q[ldm_a_row][(ks * 2u + ldm_a_c4) << 2]);
                    gdp_ldmatrix_x2(b0a, b1a,       &sm.K[rb0][gdp_swiz_c4(rb0, ks * 2u + ldm_b_c4) << 2]);
                    gdp_ldmatrix_x2(b0b, b1b,       &sm.K[rb1][gdp_swiz_c4(rb1, ks * 2u + ldm_b_c4) << 2]);
                    mma_m16n8k8_tf32_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                    mma_m16n8k8_tf32_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
                }

                const uint32_t c0a = tn0 * 8u + tid4 * 2u, c1a = c0a + 1u;
                sm.M[r0][c0a] = f32_to_tf32_rna((r0 < valid && c0a <= r0 * 3u + 2u) ? (d0a * sm.s_decay[r0][c0a / 3u]) : 0.0f);
                sm.M[r0][c1a] = f32_to_tf32_rna((r0 < valid && c1a <= r0 * 3u + 2u) ? (d1a * sm.s_decay[r0][c1a / 3u]) : 0.0f);
                sm.M[r1][c0a] = f32_to_tf32_rna((r1 < valid && c0a <= r1 * 3u + 2u) ? (d2a * sm.s_decay[r1][c0a / 3u]) : 0.0f);
                sm.M[r1][c1a] = f32_to_tf32_rna((r1 < valid && c1a <= r1 * 3u + 2u) ? (d3a * sm.s_decay[r1][c1a / 3u]) : 0.0f);
                const uint32_t c0b = c0a + 8u, c1b = c1a + 8u;
                sm.M[r0][c0b] = f32_to_tf32_rna((r0 < valid && c0b <= r0 * 3u + 2u) ? (d0b * sm.s_decay[r0][c0b / 3u]) : 0.0f);
                sm.M[r0][c1b] = f32_to_tf32_rna((r0 < valid && c1b <= r0 * 3u + 2u) ? (d1b * sm.s_decay[r0][c1b / 3u]) : 0.0f);
                sm.M[r1][c0b] = f32_to_tf32_rna((r1 < valid && c0b <= r1 * 3u + 2u) ? (d2b * sm.s_decay[r1][c0b / 3u]) : 0.0f);
                sm.M[r1][c1b] = f32_to_tf32_rna((r1 < valid && c1b <= r1 * 3u + 2u) ? (d3b * sm.s_decay[r1][c1b / 3u]) : 0.0f);
            }
        }
        /* Early 128-bit cp.async of 16 rows of V[0..2] (100% hidden behind Phase 3 + Phase 4a; 0 history DRAM reads!) */
        if (tid < 192u) {
            const uint32_t vc4  = tid & 3u;
            const uint32_t vrow = tid >> 2;
            const uint32_t vu   = vrow >> 4;
            const uint32_t vr   = vrow & 15u;
            const bool     vv   = (vr < valid);
            const uint32_t vp   = off_V + vu * V_dim + h * GDP_WY_DV + v0 + vc4 * 8u;
            cp_async_ca_16(&sm.u.prep.bf16_v[vu][vr][vc4 * 8u],
                           vv ? (proj_all + (uint64_t)(t0 + vr) * in_proj_dim + vp) : proj_all,
                           vv ? 16 : 0);
        }
        cp_async_commit();
        __syncthreads();

        /* ---- Phase 3: Exact FP32 16x16 Diagonal Block Inversion + TF32 HMMA Off-Diagonal 16x16 Blocks ---- */
        if (tid < 48u) {
            const uint32_t b    = tid >> 3;
            const uint32_t col0 = tid & 7u;
            const uint32_t base = b * 8u;
            const uint32_t col  = base + col0;
            for (uint32_t r = 0u; r < col0; ++r) {
                sm.u.prep.T[base + r][col] = 0.0f;
            }
            sm.u.prep.T[col][col] = 1.0f;
            float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f, t5 = 0.0f, t6 = 0.0f;
            if (col0 + 1u < 8u) {
                const uint32_t r = col + 1u;
                t1 = -sm.u.prep.A[r][col];
                sm.u.prep.T[r][col] = t1;
            }
            if (col0 + 2u < 8u) {
                const uint32_t r = col + 2u;
                t2 = -fmaf(sm.u.prep.A[r][col + 1u], t1, sm.u.prep.A[r][col]);
                sm.u.prep.T[r][col] = t2;
            }
            if (col0 + 3u < 8u) {
                const uint32_t r = col + 3u;
                float s = sm.u.prep.A[r][col];
                s = fmaf(sm.u.prep.A[r][col + 1u], t1, s);
                s = fmaf(sm.u.prep.A[r][col + 2u], t2, s);
                t3 = -s;
                sm.u.prep.T[r][col] = t3;
            }
            if (col0 + 4u < 8u) {
                const uint32_t r = col + 4u;
                float s = sm.u.prep.A[r][col];
                s = fmaf(sm.u.prep.A[r][col + 1u], t1, s);
                s = fmaf(sm.u.prep.A[r][col + 2u], t2, s);
                s = fmaf(sm.u.prep.A[r][col + 3u], t3, s);
                t4 = -s;
                sm.u.prep.T[r][col] = t4;
            }
            if (col0 + 5u < 8u) {
                const uint32_t r = col + 5u;
                float s = sm.u.prep.A[r][col];
                s = fmaf(sm.u.prep.A[r][col + 1u], t1, s);
                s = fmaf(sm.u.prep.A[r][col + 2u], t2, s);
                s = fmaf(sm.u.prep.A[r][col + 3u], t3, s);
                s = fmaf(sm.u.prep.A[r][col + 4u], t4, s);
                t5 = -s;
                sm.u.prep.T[r][col] = t5;
            }
            if (col0 + 6u < 8u) {
                const uint32_t r = col + 6u;
                float s = sm.u.prep.A[r][col];
                s = fmaf(sm.u.prep.A[r][col + 1u], t1, s);
                s = fmaf(sm.u.prep.A[r][col + 2u], t2, s);
                s = fmaf(sm.u.prep.A[r][col + 3u], t3, s);
                s = fmaf(sm.u.prep.A[r][col + 4u], t4, s);
                s = fmaf(sm.u.prep.A[r][col + 5u], t5, s);
                t6 = -s;
                sm.u.prep.T[r][col] = t6;
            }
            if (col0 == 0u) {
                const uint32_t r = col + 7u;
                float s = sm.u.prep.A[r][col];
                s = fmaf(sm.u.prep.A[r][col + 1u], t1, s);
                s = fmaf(sm.u.prep.A[r][col + 2u], t2, s);
                s = fmaf(sm.u.prep.A[r][col + 3u], t3, s);
                s = fmaf(sm.u.prep.A[r][col + 4u], t4, s);
                s = fmaf(sm.u.prep.A[r][col + 5u], t5, s);
                s = fmaf(sm.u.prep.A[r][col + 6u], t6, s);
                sm.u.prep.T[r][col] = -s;
            }
        } else if (tid < 240u) {
            const uint32_t idx = tid - 48u;
            const uint32_t blk = idx >> 6;
            const uint32_t r   = (idx >> 3) & 7u;
            const uint32_t col = idx & 7u;
            sm.u.prep.T[blk * 16u + r][blk * 16u + 8u + col] = 0.0f;
        }
        __syncthreads();

        if (tid < 192u) {
            const uint32_t blk = tid >> 6;
            const uint32_t r   = (tid >> 3) & 7u;
            const uint32_t col = tid & 7u;
            const uint32_t b0  = blk * 16u;
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                acc = fmaf(sm.u.prep.A[b0 + 8u + r][b0 + m], sm.u.prep.T[b0 + m][b0 + col], acc);
            }
            sm.u.prep.A[b0 + r][b0 + 8u + col] = acc;
        }
        __syncthreads();

        if (tid < 192u) {
            const uint32_t blk = tid >> 6;
            const uint32_t r   = (tid >> 3) & 7u;
            const uint32_t col = tid & 7u;
            const uint32_t b0  = blk * 16u;
            float acc = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                acc = fmaf(sm.u.prep.T[b0 + 8u + r][b0 + 8u + m], sm.u.prep.A[b0 + m][b0 + 8u + col], acc);
            }
            sm.u.prep.T[b0 + 8u + r][b0 + col] = -acc;
        }
        __syncthreads();

        /* Off-diagonal 16x16 blocks in exact FP32 (ILP=3 unrolled, zero branch, zero bank conflicts!) */
        {
            const uint32_t r   = tid >> 4;
            const uint32_t col = tid & 15u;
            float p10 = 0.0f, p21 = 0.0f, p20 = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 16u; ++m) {
                const float t00 = sm.u.prep.T[m][col];
                const float t11 = sm.u.prep.T[16u + m][16u + col];
                p10 = fmaf(sm.u.prep.A[16u + r][m],       t00, p10);
                p21 = fmaf(sm.u.prep.A[32u + r][16u + m], t11, p21);
                p20 = fmaf(sm.u.prep.A[32u + r][m],       t00, p20);
            }
            sm.u.prep.A[r][16u + col]       = p10;
            sm.u.prep.A[16u + r][32u + col] = p21;
            sm.u.prep.A[r][32u + col]       = p20;
        }
        __syncthreads();

        {
            const uint32_t r   = tid >> 4;
            const uint32_t col = tid & 15u;
            float q10 = 0.0f, q21 = 0.0f, q20 = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 16u; ++m) {
                const float t22 = sm.u.prep.T[32u + r][32u + m];
                q10 = fmaf(sm.u.prep.T[16u + r][16u + m], sm.u.prep.A[m][16u + col],       q10);
                q21 = fmaf(t22,                           sm.u.prep.A[16u + m][32u + col], q21);
                q20 = fmaf(t22,                           sm.u.prep.A[m][32u + col],       q20);
            }
            sm.u.prep.T[16u + r][col]       = -q10;
            sm.u.prep.T[32u + r][16u + col] = -q21;
            sm.u.prep.T[32u + r][col]       = -q20;
        }
        __syncthreads();

        {
            const uint32_t r   = tid >> 4;
            const uint32_t col = tid & 15u;
            float s = 0.0f;
            #pragma unroll
            for (uint32_t m = 0u; m < 16u; ++m) {
                s = fmaf(sm.u.prep.T[32u + r][16u + m], sm.u.prep.A[m][16u + col], s);
            }
            sm.u.prep.T[32u + r][col] -= s;
        }
        __syncthreads();

        /* ---- Phase 4a: Division-free TW = T * beta_expG, Paired-N A-Reuse W = TW @ K ---- */
        {
            const uint32_t rb = tid >> 4;          /* 0..15 */
            const uint32_t cb = (tid & 15u) * 3u;  /* 0..45 */
            const float be0 = sm.s_beta_expG[cb + 0u];
            const float be1 = sm.s_beta_expG[cb + 1u];
            const float be2 = sm.s_beta_expG[cb + 2u];
            #pragma unroll
            for (uint32_t b = 0u; b < 3u; ++b) {
                const uint32_t i = b * 16u + rb;
                const bool     vi = (i < valid3);
                sm.u.prep.TW[i][cb + 0u] = f32_to_tf32_rna((vi && (cb + 0u) <= i) ? (sm.u.prep.T[i][cb + 0u] * be0) : 0.0f);
                sm.u.prep.TW[i][cb + 1u] = f32_to_tf32_rna((vi && (cb + 1u) <= i) ? (sm.u.prep.T[i][cb + 1u] * be1) : 0.0f);
                sm.u.prep.TW[i][cb + 2u] = f32_to_tf32_rna((vi && (cb + 2u) <= i) ? (sm.u.prep.T[i][cb + 2u] * be2) : 0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t tm = 0u; tm < 3u; ++tm) {
            const uint32_t r0     = tm * 16u + gid;
            const uint32_t r1     = r0 + 8u;
            const uint32_t ra     = tm * 16u + ldm_a_row;
            const uint32_t kt_max = (tm + 1u) * 2u;
            const uint32_t d_base = warp * 16u;
            const uint32_t bn0    = d_base + gid;
            const uint32_t bn1    = bn0 + 8u;
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            for (uint32_t kt = 0u; kt < kt_max; ++kt) {
                uint32_t a0, a1, a2, a3;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.u.prep.TW[ra][(kt * 2u + ldm_a_c4) << 2]);
                const uint32_t t_lo = kt * 8u + tid4;
                const uint32_t t_hi = t_lo + 4u;
                const uint32_t b0a  = sm.K[t_lo][gdp_swiz_c128(t_lo, bn0)];
                const uint32_t b1a  = sm.K[t_hi][gdp_swiz_c128(t_hi, bn0)];
                const uint32_t b0b  = sm.K[t_lo][gdp_swiz_c128(t_lo, bn1)];
                const uint32_t b1b  = sm.K[t_hi][gdp_swiz_c128(t_hi, bn1)];
                mma_m16n8k8_tf32_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                mma_m16n8k8_tf32_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            }
            const uint32_t c0 = d_base + tid4 * 2u;
            sm.u.prep.W[r0][gdp_swiz_c128(r0, c0)]      = f32_to_tf32_rna(d0a);
            sm.u.prep.W[r0][gdp_swiz_c128(r0, c0 + 1u)] = f32_to_tf32_rna(d1a);
            sm.u.prep.W[r1][gdp_swiz_c128(r1, c0)]      = f32_to_tf32_rna(d2a);
            sm.u.prep.W[r1][gdp_swiz_c128(r1, c0 + 1u)] = f32_to_tf32_rna(d3a);
            sm.u.prep.W[r0][gdp_swiz_c128(r0, c0 + 8u)] = f32_to_tf32_rna(d0b);
            sm.u.prep.W[r0][gdp_swiz_c128(r0, c0 + 9u)] = f32_to_tf32_rna(d1b);
            sm.u.prep.W[r1][gdp_swiz_c128(r1, c0 + 8u)] = f32_to_tf32_rna(d2b);
            sm.u.prep.W[r1][gdp_swiz_c128(r1, c0 + 9u)] = f32_to_tf32_rna(d3b);
        }
        cp_async_wait_all();
        __syncthreads();

        /* ---- Phase 4b: Division-free TU = T * beta, ILP=4 SMEM V conv4 -> VT, Paired-N U0 = TU @ V ---- */
        {
            const uint32_t rb = tid >> 4;
            const uint32_t cb = (tid & 15u) * 3u;
            const float bt0 = sm.s_beta[cb + 0u];
            const float bt1 = sm.s_beta[cb + 1u];
            const float bt2 = sm.s_beta[cb + 2u];
            #pragma unroll
            for (uint32_t b = 0u; b < 3u; ++b) {
                const uint32_t i = b * 16u + rb;
                const bool     vi = (i < valid3);
                sm.u.prep.TU[i][cb + 0u] = f32_to_tf32_rna((vi && (cb + 0u) <= i) ? (sm.u.prep.T[i][cb + 0u] * bt0) : 0.0f);
                sm.u.prep.TU[i][cb + 1u] = f32_to_tf32_rna((vi && (cb + 1u) <= i) ? (sm.u.prep.T[i][cb + 1u] * bt1) : 0.0f);
                sm.u.prep.TU[i][cb + 2u] = f32_to_tf32_rna((vi && (cb + 2u) <= i) ? (sm.u.prep.T[i][cb + 2u] * bt2) : 0.0f);
            }
        }

        if (tid < 192u) {
            const uint32_t lt_start = v_half * 8u;
            if (lt_start < valid) {
                float x0 = __bfloat162float((v_half == 0u) ? sm.v_hist[v_u][0][v_lv] : sm.u.prep.bf16_v[v_u][5][v_lv]);
                float x1 = __bfloat162float((v_half == 0u) ? sm.v_hist[v_u][1][v_lv] : sm.u.prep.bf16_v[v_u][6][v_lv]);
                float x2 = __bfloat162float((v_half == 0u) ? sm.v_hist[v_u][2][v_lv] : sm.u.prep.bf16_v[v_u][7][v_lv]);
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; dt += 4u) {
                    const uint32_t lt = lt_start + dt;
                    const float x3 = __bfloat162float(sm.u.prep.bf16_v[v_u][lt + 0u][v_lv]);
                    const float x4 = __bfloat162float(sm.u.prep.bf16_v[v_u][lt + 1u][v_lv]);
                    const float x5 = __bfloat162float(sm.u.prep.bf16_v[v_u][lt + 2u][v_lv]);
                    const float x6 = __bfloat162float(sm.u.prep.bf16_v[v_u][lt + 3u][v_lv]);
                    const float a0 = fmaf(x3, vw3, fmaf(x2, vw2, fmaf(x1, vw1, x0 * vw0)));
                    const float a1 = fmaf(x4, vw3, fmaf(x3, vw2, fmaf(x2, vw1, x1 * vw0)));
                    const float a2 = fmaf(x5, vw3, fmaf(x4, vw2, fmaf(x3, vw1, x2 * vw0)));
                    const float a3 = fmaf(x6, vw3, fmaf(x5, vw2, fmaf(x4, vw1, x3 * vw0)));
                    x0 = x4; x1 = x5; x2 = x6;
                    sm.u.prep.VT[v_lv][(lt + 0u) * 3u + v_u] = f32_to_tf32_rna((lt + 0u < valid) ? gdp_silu_f32(a0) : 0.0f);
                    sm.u.prep.VT[v_lv][(lt + 1u) * 3u + v_u] = f32_to_tf32_rna((lt + 1u < valid) ? gdp_silu_f32(a1) : 0.0f);
                    sm.u.prep.VT[v_lv][(lt + 2u) * 3u + v_u] = f32_to_tf32_rna((lt + 2u < valid) ? gdp_silu_f32(a2) : 0.0f);
                    sm.u.prep.VT[v_lv][(lt + 3u) * 3u + v_u] = f32_to_tf32_rna((lt + 3u < valid) ? gdp_silu_f32(a3) : 0.0f);
                }
            } else {
                #pragma unroll
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    sm.u.prep.VT[v_lv][(lt_start + dt) * 3u + v_u] = 0u;
                }
            }
        }
        __syncthreads();

        /* Save last 3 V rows into sm.v_hist for chunk c+1 (0 DRAM history re-reads!) */
        if (tid < 96u && valid == GDP_WY_CHUNK_T) {
            const uint32_t vu  = tid >> 5;
            const uint32_t vlv = tid & 31u;
            sm.v_hist[vu][0][vlv] = sm.u.prep.bf16_v[vu][13][vlv];
            sm.v_hist[vu][1][vlv] = sm.u.prep.bf16_v[vu][14][vlv];
            sm.v_hist[vu][2][vlv] = sm.u.prep.bf16_v[vu][15][vlv];
        }

        /* 6 paired-N tiles of U0 = TU[48,48] @ V[48,32] across warps 0..5 -> sm.U_f32[32][52] */
        if (warp < 6u) {
            const uint32_t tm     = warp >> 1;
            const uint32_t nt0    = (warp & 1u) * 2u;
            const uint32_t r0     = tm * 16u + gid;
            const uint32_t r1     = r0 + 8u;
            const uint32_t ra     = tm * 16u + ldm_a_row;
            const uint32_t rb0    = nt0 * 8u + ldm_b_row;
            const uint32_t rb1    = rb0 + 8u;
            const uint32_t kt_max = (tm + 1u) * 2u;
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            for (uint32_t kt = 0u; kt < kt_max; ++kt) {
                uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.u.prep.TU[ra][(kt * 2u + ldm_a_c4) << 2]);
                gdp_ldmatrix_x2(b0a, b1a,       &sm.u.prep.VT[rb0][(kt * 2u + ldm_b_c4) << 2]);
                gdp_ldmatrix_x2(b0b, b1b,       &sm.u.prep.VT[rb1][(kt * 2u + ldm_b_c4) << 2]);
                mma_m16n8k8_tf32_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                mma_m16n8k8_tf32_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            }
            const uint32_t lv0 = nt0 * 8u + tid4 * 2u;
            sm.U_f32[lv0][r0]      = d0a; sm.U_f32[lv0 + 1u][r0] = d1a;
            sm.U_f32[lv0][r1]      = d2a; sm.U_f32[lv0 + 1u][r1] = d3a;
            sm.U_f32[lv0 + 8u][r0] = d0b; sm.U_f32[lv0 + 9u][r0] = d1b;
            sm.U_f32[lv0 + 8u][r1] = d2b; sm.U_f32[lv0 + 9u][r1] = d3b;
        }
        __syncthreads();

        /* ---- Step 1: Publish register state S -> sm.u.rec.S[32][132] (TU & VT are dead, W stays live!) ---- */
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            sm.u.rec.S[lv_a][k_base_w + ks * 16u + gid]      = f32_to_tf32_rna(s0[ks]);
            sm.u.rec.S[lv_b][k_base_w + ks * 16u + gid]      = f32_to_tf32_rna(s1[ks]);
            sm.u.rec.S[lv_a][k_base_w + ks * 16u + gid + 8u] = f32_to_tf32_rna(s2[ks]);
            sm.u.rec.S[lv_b][k_base_w + ks * 16u + gid + 8u] = f32_to_tf32_rna(s3[ks]);
        }
        __syncthreads();

        /* ---- Step 2a: Split-K W @ S (ks-outer -> 3x B-reuse!) ---- */
        float p0[3] = {0.0f, 0.0f, 0.0f};
        float p1[3] = {0.0f, 0.0f, 0.0f};
        float p2[3] = {0.0f, 0.0f, 0.0f};
        float p3[3] = {0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t k_step = ks_off + ks;
            uint32_t b0, b1;
            gdp_ldmatrix_x2(b0, b1, &sm.u.rec.S[sb_row][(k_step * 2u + ldm_b_c4) << 2]);
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t ra = tm * 16u + ldm_a_row;
                uint32_t a0, a1, a2, a3;
                gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.u.rec.W[ra][gdp_swiz_c4(ra, k_step * 2u + ldm_a_c4) << 2]);
                mma_m16n8k8_tf32_f32(p0[tm], p1[tm], p2[tm], p3[tm], a0, a1, a2, a3, b0, b1);
            }
        }
        if (wk == 1u) {
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t r0 = tm * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                sm.u.rec.part_u[lv_a][r0] = p0[tm];
                sm.u.rec.part_u[lv_b][r0] = p1[tm];
                sm.u.rec.part_u[lv_a][r1] = p2[tm];
                sm.u.rec.part_u[lv_b][r1] = p3[tm];
            }
        }
        __syncthreads();

        /* W [0..16,384) is DEAD (part_o lives at [16,384..20,480)) -> launch c+1 K/Q cp.async RIGHT HERE!
         * Overlaps across ALL of Step 2b + Step 3a + Step 3b + Step 4! */
        if (c + 1u < num_chunks) {
            issue_kq_cp_async(c + 1u);
        }

        /* ---- Step 2b: wk=0 finalizes U = U0 - (p_lo + p_hi) -> sm.U_f32 & sm.u.rec.U_tf32 ---- */
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t r0 = tm * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
                if (r0 < valid3) {
                    u00 = sm.U_f32[lv_a][r0] - (p0[tm] + sm.u.rec.part_u[lv_a][r0]);
                    u01 = sm.U_f32[lv_b][r0] - (p1[tm] + sm.u.rec.part_u[lv_b][r0]);
                }
                if (r1 < valid3) {
                    u10 = sm.U_f32[lv_a][r1] - (p2[tm] + sm.u.rec.part_u[lv_a][r1]);
                    u11 = sm.U_f32[lv_b][r1] - (p3[tm] + sm.u.rec.part_u[lv_b][r1]);
                }
                sm.U_f32[lv_a][r0]        = u00;
                sm.U_f32[lv_b][r0]        = u01;
                sm.U_f32[lv_a][r1]        = u10;
                sm.U_f32[lv_b][r1]        = u11;
                sm.u.rec.U_tf32[lv_a][r0] = f32_to_tf32_rna(u00);
                sm.u.rec.U_tf32[lv_b][r0] = f32_to_tf32_rna(u01);
                sm.u.rec.U_tf32[lv_a][r1] = f32_to_tf32_rna(u10);
                sm.u.rec.U_tf32[lv_b][r1] = f32_to_tf32_rna(u11);
            }
        }
        __syncthreads();

        /* ---- Step 3a: Split-K O = exp(G)*(Q@S) + M@U ---- */
        float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t k_step = ks_off + ks;
            uint32_t a0, a1, a2, a3, b0, b1;
            gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.Q[ldm_a_row][(k_step * 2u + ldm_a_c4) << 2]);
            gdp_ldmatrix_x2(b0, b1,         &sm.u.rec.S[sb_row][(k_step * 2u + ldm_b_c4) << 2]);
            mma_m16n8k8_tf32_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
        }
        float intra0 = 0.0f, intra1 = 0.0f, intra2 = 0.0f, intra3 = 0.0f;
        const uint32_t kt_off = wk * 3u;
        #pragma unroll
        for (uint32_t kt = 0u; kt < 3u; ++kt) {
            const uint32_t k_step = kt_off + kt;
            uint32_t a0, a1, a2, a3, b0, b1;
            gdp_ldmatrix_x4(a0, a1, a2, a3, &sm.M[ldm_a_row][(k_step * 2u + ldm_a_c4) << 2]);
            gdp_ldmatrix_x2(b0, b1,         &sm.u.rec.U_tf32[sb_row][(k_step * 2u + ldm_b_c4) << 2]);
            mma_m16n8k8_tf32_f32(intra0, intra1, intra2, intra3, a0, a1, a2, a3, b0, b1);
        }
        if (wk == 1u) {
            const uint32_t r0 = gid;
            const uint32_t r1 = gid + 8u;
            sm.u.rec.part_o[0][r0][lv_a] = inter0; sm.u.rec.part_o[0][r0][lv_b] = inter1;
            sm.u.rec.part_o[0][r1][lv_a] = inter2; sm.u.rec.part_o[0][r1][lv_b] = inter3;
            sm.u.rec.part_o[1][r0][lv_a] = intra0; sm.u.rec.part_o[1][r0][lv_b] = intra1;
            sm.u.rec.part_o[1][r1][lv_a] = intra2; sm.u.rec.part_o[1][r1][lv_b] = intra3;
        }
        __syncthreads();

        /* ---- Step 3b + Step 4-prep: store d_O, scale S, scale U -> U_tf32 ---- */
        if (wk == 0u) {
            const uint32_t r0  = gid;
            const uint32_t r1  = gid + 8u;
            const float    eg0 = expf((float)sm.s_G[r0]);
            const float    eg1 = expf((float)sm.s_G[r1]);
            const float o0 = (inter0 + sm.u.rec.part_o[0][r0][lv_a]) * eg0 + (intra0 + sm.u.rec.part_o[1][r0][lv_a]);
            const float o1 = (inter1 + sm.u.rec.part_o[0][r0][lv_b]) * eg0 + (intra1 + sm.u.rec.part_o[1][r0][lv_b]);
            const float o2 = (inter2 + sm.u.rec.part_o[0][r1][lv_a]) * eg1 + (intra2 + sm.u.rec.part_o[1][r1][lv_a]);
            const float o3 = (inter3 + sm.u.rec.part_o[0][r1][lv_b]) * eg1 + (intra3 + sm.u.rec.part_o[1][r1][lv_b]);
            if (r0 < valid) {
                const uint64_t o_off = ((uint64_t)(t0 + r0) * n_heads + h) * GDP_WY_DV + dv_a;
                *reinterpret_cast<uint32_t*>(d_O + o_off) = pack_bf16x2_rn(o0, o1);
            }
            if (r1 < valid) {
                const uint64_t o_off = ((uint64_t)(t0 + r1) * n_heads + h) * GDP_WY_DV + dv_a;
                *reinterpret_cast<uint32_t*>(d_O + o_off) = pack_bf16x2_rn(o2, o3);
            }
        }

        const float c_dec = expf((float)sm.s_G[valid - 1u]);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }

        const uint32_t lv_sc   = tid >> 3;
        const uint32_t j_off   = tid & 7u;
        const uint32_t last_tr = valid - 1u;
        #pragma unroll
        for (uint32_t j = j_off; j < GDP_WY_CHUNK_L; j += 8u) {
            const float ed = (j < valid3) ? sm.s_decay[last_tr][j / 3u] : 0.0f;
            sm.u.rec.U_tf32[lv_sc][j] = f32_to_tf32_rna(sm.U_f32[lv_sc][j] * ed);
        }
        __syncthreads();

        /* ---- Step 4: kt-outer / ks-inner S = exp(G_end)*S + K^T @ U_dec (4x fewer LDSM.x2 + 4x HMMA ILP!) ---- */
        #pragma unroll
        for (uint32_t kt = 0u; kt < 6u; ++kt) {
            const uint32_t t_lo = kt * 8u + tid4;
            const uint32_t t_hi = t_lo + 4u;
            uint32_t b0, b1;
            gdp_ldmatrix_x2(b0, b1, &sm.u.rec.U_tf32[sb_row][(kt * 2u + ldm_b_c4) << 2]);
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t kr0 = k_base_w + ks * 16u + gid;
                const uint32_t kr1 = kr0 + 8u;
                const uint32_t a0  = sm.K[t_lo][gdp_swiz_c128(t_lo, kr0)];
                const uint32_t a1  = sm.K[t_lo][gdp_swiz_c128(t_lo, kr1)];
                const uint32_t a2  = sm.K[t_hi][gdp_swiz_c128(t_hi, kr0)];
                const uint32_t a3  = sm.K[t_hi][gdp_swiz_c128(t_hi, kr1)];
                mma_m16n8k8_tf32_f32(s0[ks], s1[ks], s2[ks], s3[ks], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    /* Write final FP32 state S[h, 128, 64] back to DRAM ONCE (coalesced float2!) */
    #pragma unroll
    for (uint32_t ks = 0u; ks < 4u; ++ks) {
        *reinterpret_cast<float2*>(s_head + (k_base_w + ks * 16u + gid) * GDP_WY_DV + dv_a) =
            make_float2(s0[ks], s1[ks]);
        *reinterpret_cast<float2*>(s_head + (k_base_w + ks * 16u + gid + 8u) * GDP_WY_DV + dv_a) =
            make_float2(s2[ks], s3[ks]);
    }
}

/* Stage 3a: Update final causal conv_state[conv_dim, 3] from last 3 tokens of proj_all (T >= 3). */
__global__ void __launch_bounds__(256) k_gdp_update_conv_state(
    const __nv_bfloat16* __restrict__ proj_all,
    __nv_bfloat16* __restrict__ conv_state,
    uint32_t T,
    uint32_t V_dim,
    uint32_t conv_dim,
    uint32_t in_proj_dim)
{
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    __nv_bfloat16* dst = conv_state + (uint64_t)ch * 3ull;
    const uint32_t col = V_dim + ch;
    dst[0] = proj_all[(uint64_t)(T - 3u) * in_proj_dim + col];
    dst[1] = proj_all[(uint64_t)(T - 2u) * in_proj_dim + col];
    dst[2] = proj_all[(uint64_t)(T - 1u) * in_proj_dim + col];
}

/* Stage 3b: Warp-only parallel in-place Mamba2-style RMSNormGated(O, gate, norm_w) -> out_normed.
 * Grid = (n_heads, ceil(T / 4)), Block = 128 (4 warps = 4 tokens x 64 v-channels, 0 SMEM,
 * 0 __syncthreads(), 0-ULP bit-exact with k_gdp_fused_recurrence!). */
__global__ void __launch_bounds__(128) k_gdp_rms_norm_gated(
    __nv_bfloat16* __restrict__ inout_normed,
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ norm_w,
    uint32_t T,
    uint32_t n_heads,
    uint32_t in_proj_dim,
    float norm_eps)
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

    const float z0 = __bfloat162float(inout_normed[o_base + lane]) *
                     fast_silu_f32(__bfloat162float(proj_all[g_base + lane]));
    const float z1 = __bfloat162float(inout_normed[o_base + lane + 32u]) *
                     fast_silu_f32(__bfloat162float(proj_all[g_base + lane + 32u]));
    const float sum0  = warp_sum(fmaf(z0, z0, 0.0f));
    const float sum1  = warp_sum(fmaf(z1, z1, 0.0f));
    const float z_inv = rsqrtf((sum0 + sum1) * 0.015625f + norm_eps);
    const float nw0   = __bfloat162float(norm_w[h * GDP_WY_DV + lane]);
    const float nw1   = __bfloat162float(norm_w[h * GDP_WY_DV + lane + 32u]);
    inout_normed[o_base + lane]       = __float2bfloat16_rn(z0 * z_inv * nw0);
    inout_normed[o_base + lane + 32u] = __float2bfloat16_rn(z1 * z_inv * nw1);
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

    static std::mutex s_attr_mu;
    static int        s_configured_dev = -1;
    static bool       s_smem_ok        = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    {
        std::lock_guard<std::mutex> lk(s_attr_mu);
        if (s_configured_dev != dev) {
            const cudaError_t err = cudaFuncSetAttribute(
                k_gdp_wy_fused_tc,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)sizeof(FusedGdpSmem));
            s_smem_ok        = (err == cudaSuccess);
            s_configured_dev = dev;
        }
        if (!s_smem_ok) return false;
    }

    const uint32_t V_dim       = n_heads * GDP_WY_DV;
    const uint32_t K_dim       = n_heads * GDP_WY_DK;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;
    if ((in_proj_dim & 7u) != 0u || ((((uintptr_t)proj_all) & 15u) != 0u)) return false;

    k_gdp_wy_fused_tc<<<dim3(2u, n_heads), 256u, sizeof(FusedGdpSmem), stream>>>(
        proj_all, conv_w, A_log, dt_bias, conv_state, ssm_state, out_normed,
        T, n_heads, has_g_clamp, g_clamp_val);

    k_gdp_update_conv_state<<<(conv_dim + 255u) / 256u, 256u, 0, stream>>>(
        proj_all, conv_state, T, V_dim, conv_dim, in_proj_dim);

    k_gdp_rms_norm_gated<<<dim3(n_heads, (T + 3u) >> 2), 128u, 0, stream>>>(
        out_normed, proj_all, norm_w,
        T, n_heads, in_proj_dim, norm_eps);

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
                k_gdp_rec_2cta_reg32<true><<<dim3(2u, n_heads), 32u, 0, stream>>>(
                    proj_all, conv_w, A_log, dt_bias,
                    conv_state, ssm_state, nullptr, out_normed,
                    T, n_heads, key_head_dim, has_g_clamp, g_clamp_val,
                    d_ssm_ckpt_layer, d_conv_ckpt_layer,
                    ssm_step_stride, conv_step_stride, g_gdp_verify_ckpt.max_steps);
                k_gdp_rms_norm_gated<<<dim3(n_heads, (T + 3u) >> 2), 128u, 0, stream>>>(
                    out_normed, proj_all, norm_w, T, n_heads, in_proj_dim, norm_eps);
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
            k_gdp_decode_t1_reg64<<<dim3(n_heads, 1u), 64u, 0, stream>>>(
                proj_all, conv_w, A_log, dt_bias, norm_w,
                conv_state, ssm_state, nullptr, out_normed,
                1u, n_heads, key_head_dim, norm_eps, has_g_clamp, g_clamp_val);
            return;
        }
        const uint32_t V_dim       = n_heads * GDP_WY_DV;
        const uint32_t K_dim       = n_heads * GDP_WY_DK;
        const uint32_t in_proj_dim = V_dim + (3u * V_dim + 4u * K_dim) + 4u * n_heads;
        k_gdp_rec_2cta_reg32<false><<<dim3(2u, n_heads), 32u, 0, stream>>>(
            proj_all, conv_w, A_log, dt_bias,
            conv_state, ssm_state, nullptr, out_normed,
            T, n_heads, key_head_dim, has_g_clamp, g_clamp_val,
            nullptr, nullptr, 0ull, 0ull, 0u);
        k_gdp_rms_norm_gated<<<dim3(n_heads, (T + 3u) >> 2), 128u, 0, stream>>>(
            out_normed, proj_all, norm_w, T, n_heads, in_proj_dim, norm_eps);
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

    const bool fast_shape = (key_head_dim == GDP_WY_DK &&
                             head_dim == GDP_WY_DV &&
                             conv_k == 4u &&
                             num_householder == 3u &&
                             ((((uintptr_t)ssm_state_pool) & 15u) == 0u) &&
                             ((((uintptr_t)proj_all) & 7u) == 0u) &&
                             ((((uintptr_t)conv_w) & 15u) == 0u) &&
                             ((((uintptr_t)conv_state_pool) & 7u) == 0u));

    if (fast_shape && K_step == 1u) {
        k_gdp_decode_t1_reg64<<<dim3(n_heads, B), 64u, 0, stream>>>(
            proj_all, conv_w, A_log, dt_bias, norm_w,
            conv_state_pool, ssm_state_pool, d_slot_ids, out_normed,
            B, n_heads, key_head_dim, norm_eps, has_g_clamp, g_clamp_val);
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
