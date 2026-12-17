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
 * Chunked Parallel WY + SM121 HMMA.16816 Tensor Core GDP Prefill
 *   - Specialized for Mistral 5 Nano & Flash exact GDP invariants:
 *       D_k = 128, D_v = 64, conv_k = 4, num_householder = 3
 *   - Chunk size CHUNK_T = 16 tokens -> CHUNK_L = 3 * 16 = 48 Householder steps
 *   - 3-stage pipeline:
 *       1. k_gdp_wy_prep_tc: parallel across (n_chunks, n_heads). Fuses causal
 *          conv4+SiLU+L2-norm (K, Q, V), softplus log-decay prefix sum G,
 *          HMMA.16816 Gram matrices (K@K^T, Q@K^T), FP32 (I+A)^{-1} solve,
 *          and HMMA.16816 WY factors W = (T*diag(beta*exp(G)))@K and
 *          U0 = (T*diag(beta))@V. Zero global staging for V, beta, or g!
 *       2. k_gdp_wy_recurrence_tc: Grid = (2, n_heads) (48 CTAs on GB10 for
 *          Nano -> 100% SM utilization). Each warp holds 8 V-rows x 128 K-cols
 *          of FP32 state S in 32 registers/thread across all chunks, updating
 *          U = U0 - W@S, O = exp(G)*(Q@S) + M_QK@U, S = exp(G_end)*S + K^T@U_dec
 *          using native SM121 HMMA.16816 Tensor Cores!
 *       3. k_gdp_update_conv_state + k_gdp_rms_norm_gated: parallel conv_state
 *          tail copy and Mamba2-style RMSNormGated(O, gate, norm_w).
 * ============================================================================ */

static constexpr uint32_t GDP_WY_CHUNK_T   = 16u;
static constexpr uint32_t GDP_WY_CHUNK_L   = 48u; /* 3 * 16 */
static constexpr uint32_t GDP_WY_DK        = 128u;
static constexpr uint32_t GDP_WY_DV        = 64u;
static constexpr uint32_t GDP_WY_MAX_SUB_T = 2048u; /* Caps peak scratch to ~113 MiB */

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

/* Stage 1: Grid = (n_chunks, n_heads), Block = 128 (4 warps).
 * SMEM = ~33.6 KiB (2-3 CTAs/SM on SM121, 0 spills). */
__global__ void __launch_bounds__(128, 2) k_gdp_wy_prep_tc(
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ d_K,    /* [n_chunks, n_heads, 48, 128] */
    __nv_bfloat16* __restrict__ d_Q,    /* [n_chunks, n_heads, 16, 128] */
    __nv_bfloat16* __restrict__ d_W,    /* [n_chunks, n_heads, 48, 128] */
    __nv_bfloat16* __restrict__ d_U0,   /* [n_chunks, n_heads, 48, 64]  */
    __nv_bfloat16* __restrict__ d_M_QK, /* [n_chunks, n_heads, 16, 48]  */
    float* __restrict__ d_G,            /* [n_chunks, n_heads, 16]      */
    uint32_t T,
    uint32_t n_heads,
    bool has_g_clamp,
    float g_clamp_val)
{
    const uint32_t c      = blockIdx.x;
    const uint32_t h      = blockIdx.y;
    const uint32_t t0     = c * GDP_WY_CHUNK_T;
    const uint32_t valid  = (t0 < T) ? min(GDP_WY_CHUNK_T, T - t0) : 0u;
    const uint32_t valid3 = valid * 3u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t V_dim       = n_heads * GDP_WY_DV;
    const uint32_t K_dim       = n_heads * GDP_WY_DK;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;

    const uint32_t off_V    = V_dim;
    const uint32_t off_K    = V_dim + 3u * V_dim;
    const uint32_t off_Q    = off_K + 3u * K_dim;
    const uint32_t off_beta = V_dim + conv_dim;
    const uint32_t off_a    = off_beta + 3u * n_heads;

    const uint64_t ch_idx     = (uint64_t)c * n_heads + h;
    __nv_bfloat16* d_K_ch     = d_K    + ch_idx * (GDP_WY_CHUNK_L * GDP_WY_DK);
    __nv_bfloat16* d_Q_ch     = d_Q    + ch_idx * (GDP_WY_CHUNK_T * GDP_WY_DK);
    __nv_bfloat16* d_W_ch     = d_W    + ch_idx * (GDP_WY_CHUNK_L * GDP_WY_DK);
    __nv_bfloat16* d_U0_ch    = d_U0   + ch_idx * (GDP_WY_CHUNK_L * GDP_WY_DV);
    __nv_bfloat16* d_M_QK_ch  = d_M_QK + ch_idx * (GDP_WY_CHUNK_T * GDP_WY_CHUNK_L);
    float*         d_G_ch     = d_G    + ch_idx * GDP_WY_CHUNK_T;

    __shared__ float s_G[GDP_WY_CHUNK_T];
    __shared__ float s_G_step[GDP_WY_CHUNK_L];
    __shared__ float s_beta[GDP_WY_CHUNK_L];
    __shared__ float s_beta_expG[GDP_WY_CHUNK_L];
    __shared__ float s_red[GDP_WY_CHUNK_T][4];

    /* Stride 136 (68 banks -> +4 mod 32) and stride 56 (28 banks -> -4 mod 32):
     * 16B aligned AND 0 bank conflicts for HMMA.16816 (gid, tid4) loads! */
    __shared__ alignas(16) union {
        __nv_bfloat16 K[GDP_WY_CHUNK_L][136];   /* 13.056 KiB */
        __nv_bfloat16 KT[GDP_WY_DK][56];        /* 14.336 KiB */
        __nv_bfloat16 VT[GDP_WY_DV][56];        /*  7.168 KiB */
    } u_kv;

    __shared__ alignas(16) union {
        float         f32[GDP_WY_CHUNK_T][GDP_WY_DK];      /* 8.192 KiB */
        float         A[GDP_WY_CHUNK_L][GDP_WY_CHUNK_L];   /* 9.216 KiB */
        __nv_bfloat16 TW[GDP_WY_CHUNK_L][56];              /* 5.376 KiB */
    } u_mid;

    __shared__ alignas(16) union {
        __nv_bfloat16 Q[GDP_WY_CHUNK_T][136];              /* 4.352 KiB */
        float         T[GDP_WY_CHUNK_L][GDP_WY_CHUNK_L + 1u]; /* 9.408 KiB */
    } u_qt;

    /* ---- Phase 1a: Cumulative log-decay G[0..15], G_step[0..47], beta[0..47] ---- */
    if (warp == 0u) {
        const float a_amp = expf(A_log[h]);
        const float dt_b  = dt_bias[h];
        float cg = 0.0f;
        if (lane < valid) {
            const float a_val = __bfloat162float(
                proj_all[(uint64_t)(t0 + lane) * in_proj_dim + off_a + h]);
            float log_g = -a_amp * dev_softplus(a_val + dt_b);
            if (has_g_clamp && log_g < g_clamp_val) log_g = g_clamp_val;
            if (log_g < -120.0f) log_g = -120.0f;
            cg = log_g;
        }
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cg, off);
            if (lane >= (uint32_t)off && lane < 16u) cg += prev;
        }
        if (lane < GDP_WY_CHUNK_T) {
            s_G[lane]                = cg;
            d_G_ch[lane]             = cg;
            s_G_step[lane * 3u + 0u] = cg;
            s_G_step[lane * 3u + 1u] = cg;
            s_G_step[lane * 3u + 2u] = cg;

            const float eg = expf(cg);
            #pragma unroll
            for (uint32_t u = 0u; u < 3u; ++u) {
                float bu = 0.0f;
                if (lane < valid) {
                    bu = fast_sigmoid_f32(__bfloat162float(
                        proj_all[(uint64_t)(t0 + lane) * in_proj_dim + off_beta + u * n_heads + h]));
                }
                s_beta[lane * 3u + u]      = bu;
                s_beta_expG[lane * 3u + u] = bu * eg;
            }
        }
    }

    /* ---- Phase 1b: Causal conv4 + SiLU + L2-norm for K[u=0..2, h, 0..127] ---- */
    const uint32_t k = tid; /* 0..127 */
    #pragma unroll
    for (uint32_t u = 0u; u < 3u; ++u) {
        const uint32_t ch       = 3u * V_dim + u * K_dim + h * GDP_WY_DK + k;
        const uint32_t proj_col = off_K + u * K_dim + h * GDP_WY_DK + k;
        float w0, w1, w2, w3;
        load_conv4_w(conv_w + (uint64_t)ch * 4ull, w0, w1, w2, w3);

        float x0, x1, x2;
        if (c == 0u) {
            const __nv_bfloat16* st_row = conv_state + (uint64_t)ch * 3ull;
            x0 = __bfloat162float(st_row[0]);
            x1 = __bfloat162float(st_row[1]);
            x2 = __bfloat162float(st_row[2]);
        } else {
            x0 = __bfloat162float(proj_all[(uint64_t)(t0 - 3u) * in_proj_dim + proj_col]);
            x1 = __bfloat162float(proj_all[(uint64_t)(t0 - 2u) * in_proj_dim + proj_col]);
            x2 = __bfloat162float(proj_all[(uint64_t)(t0 - 1u) * in_proj_dim + proj_col]);
        }

        #pragma unroll
        for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; ++lt) {
            float ck = 0.0f;
            if (lt < valid) {
                const float x3 = __bfloat162float(
                    proj_all[(uint64_t)(t0 + lt) * in_proj_dim + proj_col]);
                float acc = x0 * w0;
                acc = fmaf(x1, w1, acc);
                acc = fmaf(x2, w2, acc);
                acc = fmaf(x3, w3, acc);
                ck  = fast_silu_f32(acc);
                x0 = x1; x1 = x2; x2 = x3;
            }
            u_mid.f32[lt][k] = ck;
            const float wsq = warp_sum(ck * ck);
            if (lane == 0u) s_red[lt][warp] = wsq;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; ++lt) {
            const uint32_t step = lt * 3u + u;
            __nv_bfloat16 kn = __float2bfloat16_rn(0.0f);
            if (lt < valid) {
                const float k_sq = (s_red[lt][0] + s_red[lt][1]) + (s_red[lt][2] + s_red[lt][3]);
                kn = __float2bfloat16_rn(u_mid.f32[lt][k] * rsqrtf(k_sq + M5_GDP_L2_EPS));
            }
            u_kv.K[step][k]             = kn;
            d_K_ch[step * GDP_WY_DK + k] = kn;
        }
        __syncthreads();
    }

    /* ---- Phase 1c: Causal conv4 + SiLU + L2-norm for Q[h, 0..127] ---- */
    {
        const uint32_t ch       = 3u * (V_dim + K_dim) + h * GDP_WY_DK + k;
        const uint32_t proj_col = off_Q + h * GDP_WY_DK + k;
        float w0, w1, w2, w3;
        load_conv4_w(conv_w + (uint64_t)ch * 4ull, w0, w1, w2, w3);

        float x0, x1, x2;
        if (c == 0u) {
            const __nv_bfloat16* st_row = conv_state + (uint64_t)ch * 3ull;
            x0 = __bfloat162float(st_row[0]);
            x1 = __bfloat162float(st_row[1]);
            x2 = __bfloat162float(st_row[2]);
        } else {
            x0 = __bfloat162float(proj_all[(uint64_t)(t0 - 3u) * in_proj_dim + proj_col]);
            x1 = __bfloat162float(proj_all[(uint64_t)(t0 - 2u) * in_proj_dim + proj_col]);
            x2 = __bfloat162float(proj_all[(uint64_t)(t0 - 1u) * in_proj_dim + proj_col]);
        }

        #pragma unroll
        for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; ++lt) {
            float cq = 0.0f;
            if (lt < valid) {
                const float x3 = __bfloat162float(
                    proj_all[(uint64_t)(t0 + lt) * in_proj_dim + proj_col]);
                float acc = x0 * w0;
                acc = fmaf(x1, w1, acc);
                acc = fmaf(x2, w2, acc);
                acc = fmaf(x3, w3, acc);
                cq  = fast_silu_f32(acc);
                x0 = x1; x1 = x2; x2 = x3;
            }
            u_mid.f32[lt][k] = cq;
            const float wsq = warp_sum(cq * cq);
            if (lane == 0u) s_red[lt][warp] = wsq;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; ++lt) {
            __nv_bfloat16 qn = __float2bfloat16_rn(0.0f);
            if (lt < valid) {
                const float q_sq = (s_red[lt][0] + s_red[lt][1]) + (s_red[lt][2] + s_red[lt][3]);
                const float qs   = rsqrtf(q_sq + M5_GDP_L2_EPS) * M5_GDP_INV_SQRT_KD;
                qn = __float2bfloat16_rn(u_mid.f32[lt][k] * qs);
            }
            u_qt.Q[lt][k]              = qn;
            d_Q_ch[lt * GDP_WY_DK + k] = qn;
        }
        __syncthreads();
    }

    /* ---- Phase 2: HMMA.16816 Gram Matrices KK (strictly lower -> u_mid.A) & QK (-> d_M_QK) ---- */
    {
        float* a_flat = &u_mid.A[0][0];
        for (uint32_t idx = tid; idx < GDP_WY_CHUNK_L * GDP_WY_CHUNK_L; idx += 128u) {
            a_flat[idx] = 0.0f;
        }
    }
    __syncthreads();

    /* 2a. 12 lower-triangular 16x8 tiles of KK = K[48,128] @ K[48,128]^T -> 3 tiles per warp */
    #pragma unroll
    for (uint32_t ti = 0u; ti < 3u; ++ti) {
        const uint32_t idx = warp + ti * 4u;
        const uint32_t tm  = (idx < 2u) ? 0u : ((idx < 6u) ? 1u : 2u);
        const uint32_t tn  = (idx < 2u) ? idx : ((idx < 6u) ? (idx - 2u) : (idx - 6u));
        const uint32_t r0  = tm * 16u + gid;
        const uint32_t r1  = r0 + 8u;
        const uint32_t bn  = tn * 8u + gid;
        const uint32_t c0  = tn * 8u + tid4 * 2u;
        const uint32_t c1  = c0 + 1u;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t k_lo = ks * 16u + tid4 * 2u;
            const uint32_t k_hi = k_lo + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&u_kv.K[r0][k_lo]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u_kv.K[r1][k_lo]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&u_kv.K[r0][k_hi]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u_kv.K[r1][k_hi]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u_kv.K[bn][k_lo]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u_kv.K[bn][k_hi]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }

        const float gr0 = s_G_step[r0];
        const float gr1 = s_G_step[r1];
        const float gc0 = s_G_step[c0];
        const float gc1 = s_G_step[c1];
        const float br0 = s_beta[r0];
        const float br1 = s_beta[r1];
        if (r0 < valid3) {
            if (c0 < r0) u_mid.A[r0][c0] = br0 * expf(gr0 - gc0) * d0;
            if (c1 < r0) u_mid.A[r0][c1] = br0 * expf(gr0 - gc1) * d1;
        }
        if (r1 < valid3) {
            if (c0 < r1) u_mid.A[r1][c0] = br1 * expf(gr1 - gc0) * d2;
            if (c1 < r1) u_mid.A[r1][c1] = br1 * expf(gr1 - gc1) * d3;
        }
    }

    /* 2b. 6 tiles (16x8) of causal decayed QK = Q[16,128] @ K[48,128]^T -> d_M_QK[16,48] */
    for (uint32_t tn = warp; tn < 6u; tn += 4u) {
        const uint32_t r0 = gid;
        const uint32_t r1 = gid + 8u;
        const uint32_t bn = tn * 8u + gid;
        const uint32_t c0 = tn * 8u + tid4 * 2u;
        const uint32_t c1 = c0 + 1u;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t k_lo = ks * 16u + tid4 * 2u;
            const uint32_t k_hi = k_lo + 8u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&u_qt.Q[r0][k_lo]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u_qt.Q[r1][k_lo]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&u_qt.Q[r0][k_hi]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u_qt.Q[r1][k_hi]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u_kv.K[bn][k_lo]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u_kv.K[bn][k_hi]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }

        const float gr0 = s_G[r0];
        const float gr1 = s_G[r1];
        const float gc0 = s_G_step[c0];
        const float gc1 = s_G_step[c1];
        const float m0 = (r0 < valid && c0 <= r0 * 3u + 2u) ? (d0 * expf(gr0 - gc0)) : 0.0f;
        const float m1 = (r0 < valid && c1 <= r0 * 3u + 2u) ? (d1 * expf(gr0 - gc1)) : 0.0f;
        const float m2 = (r1 < valid && c0 <= r1 * 3u + 2u) ? (d2 * expf(gr1 - gc0)) : 0.0f;
        const float m3 = (r1 < valid && c1 <= r1 * 3u + 2u) ? (d3 * expf(gr1 - gc1)) : 0.0f;
        *reinterpret_cast<uint32_t*>(d_M_QK_ch + r0 * GDP_WY_CHUNK_L + c0) = pack_bf16x2_rn(m0, m1);
        *reinterpret_cast<uint32_t*>(d_M_QK_ch + r1 * GDP_WY_CHUNK_L + c0) = pack_bf16x2_rn(m2, m3);
    }
    __syncthreads();

    /* ---- Phase 3: FP32 Forward Substitution T = (I + A)^{-1} (48x48, symmetric 12 cols/warp) ---- */
    #pragma unroll
    for (uint32_t ci = 0u; ci < 6u; ++ci) {
        #pragma unroll
        for (uint32_t side = 0u; side < 2u; ++side) {
            const uint32_t col = (side == 0u) ? (ci * 4u + warp) : (47u - (ci * 4u + warp));
            float x0 = (lane == 0u) ? 1.0f : 0.0f;
            float x1 = 0.0f;
            const uint32_t m0 = col + lane;
            const uint32_t m1 = col + 32u + lane;
            for (uint32_t i = col + 1u; i < GDP_WY_CHUNK_L; ++i) {
                float term = 0.0f;
                if (m0 < i) term = fmaf(u_mid.A[i][m0], x0, term);
                if (m1 < i) term = fmaf(u_mid.A[i][m1], x1, term);
                const float sum = warp_sum(term);
                const uint32_t diff = i - col;
                if (lane == diff)       x0 = -sum;
                if (lane + 32u == diff) x1 = -sum;
            }
            if (m0 < GDP_WY_CHUNK_L) u_qt.T[m0][col] = x0;
            if (m1 < GDP_WY_CHUNK_L) u_qt.T[m1][col] = x1;
        }
    }
    __syncthreads();

    /* ---- Phase 4a: W = (T * diag(beta * exp(G))) @ K ([48,48] x [48,128] -> d_W) ---- */
    for (uint32_t idx = tid; idx < GDP_WY_CHUNK_L * GDP_WY_CHUNK_L; idx += 128u) {
        const uint32_t i = idx / GDP_WY_CHUNK_L;
        const uint32_t j = idx - i * GDP_WY_CHUNK_L;
        const float val  = (j <= i && i < valid3) ? (u_qt.T[i][j] * s_beta_expG[j]) : 0.0f;
        u_mid.TW[i][j]   = __float2bfloat16_rn(val);
    }
    /* Load L1-hot d_K_ch[48,128] transposed into u_kv.KT[128][56] */
    for (uint32_t idx = tid; idx < GDP_WY_CHUNK_L * 32u; idx += 128u) {
        const uint32_t j  = idx >> 5;
        const uint32_t d4 = idx & 31u;
        const uint2 kv    = *reinterpret_cast<const uint2*>(d_K_ch + j * GDP_WY_DK + d4 * 4u);
        const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&kv);
        u_kv.KT[d4 * 4u + 0u][j] = kp[0];
        u_kv.KT[d4 * 4u + 1u][j] = kp[1];
        u_kv.KT[d4 * 4u + 2u][j] = kp[2];
        u_kv.KT[d4 * 4u + 3u][j] = kp[3];
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0u; tm < 3u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t d_base = warp * 32u + nt * 8u;
            const uint32_t bn     = d_base + gid;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (uint32_t kt = 0u; kt < 3u; ++kt) {
                const uint32_t t_lo = kt * 16u + tid4 * 2u;
                const uint32_t t_hi = t_lo + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&u_mid.TW[r0][t_lo]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u_mid.TW[r1][t_lo]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&u_mid.TW[r0][t_hi]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u_mid.TW[r1][t_hi]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u_kv.KT[bn][t_lo]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u_kv.KT[bn][t_hi]);
                mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t c0 = d_base + tid4 * 2u;
            *reinterpret_cast<uint32_t*>(d_W_ch + r0 * GDP_WY_DK + c0) = pack_bf16x2_rn(d0, d1);
            *reinterpret_cast<uint32_t*>(d_W_ch + r1 * GDP_WY_DK + c0) = pack_bf16x2_rn(d2, d3);
        }
    }
    __syncthreads();

    /* ---- Phase 4b: Fused conv4+SiLU on V -> u_kv.VT[64][56] & U0 = (T*diag(beta)) @ V ---- */
    for (uint32_t idx = tid; idx < GDP_WY_CHUNK_L * GDP_WY_CHUNK_L; idx += 128u) {
        const uint32_t i = idx / GDP_WY_CHUNK_L;
        const uint32_t j = idx - i * GDP_WY_CHUNK_L;
        const float val  = (j <= i && i < valid3) ? (u_qt.T[i][j] * s_beta[j]) : 0.0f;
        u_mid.TW[i][j]   = __float2bfloat16_rn(val);
    }

    for (uint32_t uv = tid; uv < 3u * GDP_WY_DV; uv += 128u) {
        const uint32_t u        = uv >> 6;
        const uint32_t v        = uv & 63u;
        const uint32_t ch       = u * V_dim + h * GDP_WY_DV + v;
        const uint32_t proj_col = off_V + u * V_dim + h * GDP_WY_DV + v;
        float w0, w1, w2, w3;
        load_conv4_w(conv_w + (uint64_t)ch * 4ull, w0, w1, w2, w3);

        float x0, x1, x2;
        if (c == 0u) {
            const __nv_bfloat16* st_row = conv_state + (uint64_t)ch * 3ull;
            x0 = __bfloat162float(st_row[0]);
            x1 = __bfloat162float(st_row[1]);
            x2 = __bfloat162float(st_row[2]);
        } else {
            x0 = __bfloat162float(proj_all[(uint64_t)(t0 - 3u) * in_proj_dim + proj_col]);
            x1 = __bfloat162float(proj_all[(uint64_t)(t0 - 2u) * in_proj_dim + proj_col]);
            x2 = __bfloat162float(proj_all[(uint64_t)(t0 - 1u) * in_proj_dim + proj_col]);
        }

        #pragma unroll
        for (uint32_t lt = 0u; lt < GDP_WY_CHUNK_T; ++lt) {
            float cv = 0.0f;
            if (lt < valid) {
                const float x3 = __bfloat162float(
                    proj_all[(uint64_t)(t0 + lt) * in_proj_dim + proj_col]);
                float acc = x0 * w0;
                acc = fmaf(x1, w1, acc);
                acc = fmaf(x2, w2, acc);
                acc = fmaf(x3, w3, acc);
                cv  = fast_silu_f32(acc);
                x0 = x1; x1 = x2; x2 = x3;
            }
            u_kv.VT[v][lt * 3u + u] = __float2bfloat16_rn(cv);
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0u; tm < 3u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            const uint32_t d_base = warp * 16u + nt * 8u;
            const uint32_t bn     = d_base + gid;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (uint32_t kt = 0u; kt < 3u; ++kt) {
                const uint32_t t_lo = kt * 16u + tid4 * 2u;
                const uint32_t t_hi = t_lo + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&u_mid.TW[r0][t_lo]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u_mid.TW[r1][t_lo]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&u_mid.TW[r0][t_hi]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u_mid.TW[r1][t_hi]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u_kv.VT[bn][t_lo]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u_kv.VT[bn][t_hi]);
                mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t c0 = d_base + tid4 * 2u;
            *reinterpret_cast<uint32_t*>(d_U0_ch + r0 * GDP_WY_DV + c0) = pack_bf16x2_rn(d0, d1);
            *reinterpret_cast<uint32_t*>(d_U0_ch + r1 * GDP_WY_DV + c0) = pack_bf16x2_rn(d2, d3);
        }
    }
}

/* Stage 2: Tensor-Core Chunk-to-Chunk Recurrence.
 * Grid = (2, n_heads) (32 V-cols/CTA -> 48 CTAs on GB10 for Nano), Block = 128 (4 warps).
 * Each warp keeps 8 V-cols x 128 K-rows of FP32 state S[h, k, v] in 32 regs/thread across ALL chunks!
 * SMEM = 28.9 KiB (3 CTAs/SM, 0 spills). */
__global__ void __launch_bounds__(128, 2) k_gdp_wy_recurrence_tc(
    __nv_bfloat16* __restrict__ d_O,       /* [T, n_heads, 64] */
    float* __restrict__ ssm_state,         /* [n_heads, 128, 64] FP32 in/out */
    const __nv_bfloat16* __restrict__ d_K, /* [n_chunks, n_heads, 48, 128] */
    const __nv_bfloat16* __restrict__ d_Q, /* [n_chunks, n_heads, 16, 128] */
    const __nv_bfloat16* __restrict__ d_W, /* [n_chunks, n_heads, 48, 128] */
    const __nv_bfloat16* __restrict__ d_U0,/* [n_chunks, n_heads, 48, 64]  */
    const __nv_bfloat16* __restrict__ d_M_QK, /* [n_chunks, n_heads, 16, 48] */
    const float* __restrict__ d_G,         /* [n_chunks, n_heads, 16] */
    uint32_t T,
    uint32_t n_heads)
{
    const uint32_t v0   = blockIdx.x * 32u;
    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t num_chunks = (T + GDP_WY_CHUNK_T - 1u) >> 4;
    const uint32_t lv_a       = warp * 8u + tid4 * 2u;
    const uint32_t lv_b       = lv_a + 1u;
    const uint32_t dv_a       = v0 + lv_a;

    /* Load initial FP32 state S[h, ks*16 + gid + {0,8}, dv_a..dv_a+1] into registers (coalesced float2!) */
    float* s_head = ssm_state + (uint64_t)h * (GDP_WY_DK * GDP_WY_DV);
    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const float2 va = *reinterpret_cast<const float2*>(s_head + (ks * 16u + gid) * GDP_WY_DV + dv_a);
        const float2 vb = *reinterpret_cast<const float2*>(s_head + (ks * 16u + gid + 8u) * GDP_WY_DV + dv_a);
        s0[ks] = va.x; s1[ks] = va.y;
        s2[ks] = vb.x; s3[ks] = vb.y;
    }

    __shared__ alignas(16) __nv_bfloat16 s_S[32][136]; /* 8.704 KiB: [32 V][128 K] */
    __shared__ alignas(16) union {
        __nv_bfloat16 W[GDP_WY_CHUNK_L][136];          /* 13.056 KiB */
        __nv_bfloat16 Q[GDP_WY_CHUNK_T][136];          /*  4.352 KiB */
        __nv_bfloat16 KT[GDP_WY_DK][56];               /* 14.336 KiB */
    } u_buf;
    __shared__ alignas(16) __nv_bfloat16 s_U[32][56];             /* 3.584 KiB: [32 V][48 step] */
    __shared__ alignas(16) __nv_bfloat16 s_M[GDP_WY_CHUNK_T][56]; /* 1.792 KiB: [16 t][48 step] */
    __shared__ float s_G[GDP_WY_CHUNK_T];
    __shared__ float s_G_step[GDP_WY_CHUNK_L];
    __shared__ float s_exp_end[GDP_WY_CHUNK_L];

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t t0     = c * GDP_WY_CHUNK_T;
        const uint32_t valid  = min(GDP_WY_CHUNK_T, T - t0);
        const uint32_t valid3 = valid * 3u;
        const uint64_t ch_idx = (uint64_t)c * n_heads + h;

        const __nv_bfloat16* K_in  = d_K    + ch_idx * (GDP_WY_CHUNK_L * GDP_WY_DK);
        const __nv_bfloat16* Q_in  = d_Q    + ch_idx * (GDP_WY_CHUNK_T * GDP_WY_DK);
        const __nv_bfloat16* W_in  = d_W    + ch_idx * (GDP_WY_CHUNK_L * GDP_WY_DK);
        const __nv_bfloat16* U0_in = d_U0   + ch_idx * (GDP_WY_CHUNK_L * GDP_WY_DV);
        const __nv_bfloat16* M_in  = d_M_QK + ch_idx * (GDP_WY_CHUNK_T * GDP_WY_CHUNK_L);
        const float*         G_in  = d_G    + ch_idx * GDP_WY_CHUNK_T;

        /* 1. Publish FP32 register state S -> SMEM BF16 s_S[32 V][128 K] + load G & W */
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            s_S[lv_a][ks * 16u + gid]      = __float2bfloat16_rn(s0[ks]);
            s_S[lv_b][ks * 16u + gid]      = __float2bfloat16_rn(s1[ks]);
            s_S[lv_a][ks * 16u + gid + 8u] = __float2bfloat16_rn(s2[ks]);
            s_S[lv_b][ks * 16u + gid + 8u] = __float2bfloat16_rn(s3[ks]);
        }
        if (tid < GDP_WY_CHUNK_T) {
            const float g = G_in[tid];
            s_G[tid]                = g;
            s_G_step[tid * 3u + 0u] = g;
            s_G_step[tid * 3u + 1u] = g;
            s_G_step[tid * 3u + 2u] = g;
        }
        for (uint32_t idx = tid; idx < GDP_WY_CHUNK_L * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            reinterpret_cast<uint4*>(&u_buf.W[r][0])[k8] =
                *reinterpret_cast<const uint4*>(W_in + r * GDP_WY_DK + k8 * 8u);
        }
        __syncthreads();

        /* 2. Compute U = U0 - W @ S ([48,128] x [128,32] -> [48,32]), store transposed into s_U[32][56] */
        #pragma unroll
        for (uint32_t tm = 0u; tm < 3u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t k_lo = ks * 16u + tid4 * 2u;
                const uint32_t k_hi = k_lo + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&u_buf.W[r0][k_lo]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u_buf.W[r1][k_lo]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&u_buf.W[r0][k_hi]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u_buf.W[r1][k_hi]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S[warp * 8u + gid][k_lo]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S[warp * 8u + gid][k_hi]);
                mma_m16n8k16_bf16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
            }
            float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
            if (r0 < valid3) {
                const uint32_t u0_pair = *reinterpret_cast<const uint32_t*>(U0_in + r0 * GDP_WY_DV + dv_a);
                u00 = bf16x2_lo_f32(u0_pair) - p0;
                u01 = bf16x2_hi_f32(u0_pair) - p1;
            }
            if (r1 < valid3) {
                const uint32_t u1_pair = *reinterpret_cast<const uint32_t*>(U0_in + r1 * GDP_WY_DV + dv_a);
                u10 = bf16x2_lo_f32(u1_pair) - p2;
                u11 = bf16x2_hi_f32(u1_pair) - p3;
            }
            s_U[lv_a][r0] = __float2bfloat16_rn(u00);
            s_U[lv_b][r0] = __float2bfloat16_rn(u01);
            s_U[lv_a][r1] = __float2bfloat16_rn(u10);
            s_U[lv_b][r1] = __float2bfloat16_rn(u11);
        }
        __syncthreads();

        /* 3. Load Q -> u_buf.Q & M_QK -> s_M, compute O = exp(G) * (Q @ S) + M_QK @ U */
        for (uint32_t idx = tid; idx < GDP_WY_CHUNK_T * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            reinterpret_cast<uint4*>(&u_buf.Q[r][0])[k8] =
                *reinterpret_cast<const uint4*>(Q_in + r * GDP_WY_DK + k8 * 8u);
        }
        {
            const uint32_t r  = tid >> 3;
            const uint32_t c8 = tid & 7u;
            if (c8 < 6u) {
                reinterpret_cast<uint4*>(&s_M[r][0])[c8] =
                    *reinterpret_cast<const uint4*>(M_in + r * GDP_WY_CHUNK_L + c8 * 8u);
            }
        }
        const float g_end = s_G[valid - 1u];
        if (tid < GDP_WY_CHUNK_L) {
            s_exp_end[tid] = (tid < valid3) ? expf(g_end - s_G_step[tid]) : 0.0f;
        }
        __syncthreads();

        {
            const uint32_t r0 = gid;
            const uint32_t r1 = gid + 8u;
            float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t k_lo = ks * 16u + tid4 * 2u;
                const uint32_t k_hi = k_lo + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&u_buf.Q[r0][k_lo]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u_buf.Q[r1][k_lo]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&u_buf.Q[r0][k_hi]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u_buf.Q[r1][k_hi]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_S[warp * 8u + gid][k_lo]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_S[warp * 8u + gid][k_hi]);
                mma_m16n8k16_bf16_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
            }
            const float eg0 = expf(s_G[r0]);
            const float eg1 = expf(s_G[r1]);
            float o0 = inter0 * eg0, o1 = inter1 * eg0;
            float o2 = inter2 * eg1, o3 = inter3 * eg1;

            #pragma unroll
            for (uint32_t kt = 0u; kt < 3u; ++kt) {
                const uint32_t t_lo = kt * 16u + tid4 * 2u;
                const uint32_t t_hi = t_lo + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M[r0][t_lo]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M[r1][t_lo]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_M[r0][t_hi]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_M[r1][t_hi]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_U[warp * 8u + gid][t_lo]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_U[warp * 8u + gid][t_hi]);
                mma_m16n8k16_bf16_f32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }

            if (r0 < valid) {
                const uint64_t o_off = ((uint64_t)(t0 + r0) * n_heads + h) * GDP_WY_DV + dv_a;
                *reinterpret_cast<uint32_t*>(d_O + o_off) = pack_bf16x2_rn(o0, o1);
            }
            if (r1 < valid) {
                const uint64_t o_off = ((uint64_t)(t0 + r1) * n_heads + h) * GDP_WY_DV + dv_a;
                *reinterpret_cast<uint32_t*>(d_O + o_off) = pack_bf16x2_rn(o2, o3);
            }
        }
        __syncthreads();

        /* 4. Update FP32 State S = exp(G_end) * S + K^T @ (exp(G_end - G) * U) */
        const float c_dec = expf(g_end);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }

        const uint32_t lv_sc = tid >> 2; /* 0..31 */
        const uint32_t j_off = tid & 3u; /* 0..3  */
        #pragma unroll
        for (uint32_t j = j_off; j < GDP_WY_CHUNK_L; j += 4u) {
            const float u_sc = __bfloat162float(s_U[lv_sc][j]) * s_exp_end[j];
            s_U[lv_sc][j] = __float2bfloat16_rn(u_sc);
        }

        for (uint32_t idx = tid; idx < GDP_WY_CHUNK_L * 32u; idx += 128u) {
            const uint32_t j  = idx >> 5;
            const uint32_t d4 = idx & 31u;
            const uint2 kv    = *reinterpret_cast<const uint2*>(K_in + j * GDP_WY_DK + d4 * 4u);
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&kv);
            u_buf.KT[d4 * 4u + 0u][j] = kp[0];
            u_buf.KT[d4 * 4u + 1u][j] = kp[1];
            u_buf.KT[d4 * 4u + 2u][j] = kp[2];
            u_buf.KT[d4 * 4u + 3u][j] = kp[3];
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t kr0 = ks * 16u + gid;
            const uint32_t kr1 = kr0 + 8u;
            #pragma unroll
            for (uint32_t kt = 0u; kt < 3u; ++kt) {
                const uint32_t t_lo = kt * 16u + tid4 * 2u;
                const uint32_t t_hi = t_lo + 8u;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&u_buf.KT[kr0][t_lo]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u_buf.KT[kr1][t_lo]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&u_buf.KT[kr0][t_hi]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u_buf.KT[kr1][t_hi]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_U[warp * 8u + gid][t_lo]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_U[warp * 8u + gid][t_hi]);
                mma_m16n8k16_bf16_f32(s0[ks], s1[ks], s2[ks], s3[ks], a0, a1, a2, a3, b0, b1);
            }
        }
        if (c + 1u < num_chunks) __syncthreads();
    }

    /* Write final FP32 state S[h, 128, 64] back to DRAM ONCE (coalesced float2!) */
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        *reinterpret_cast<float2*>(s_head + (ks * 16u + gid) * GDP_WY_DV + dv_a) =
            make_float2(s0[ks], s1[ks]);
        *reinterpret_cast<float2*>(s_head + (ks * 16u + gid + 8u) * GDP_WY_DV + dv_a) =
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

/* Stage 3b: Parallel Mamba2-style RMSNormGated(O, gate, norm_w) -> out_normed.
 * Grid = (n_heads, ceil(T / 4)), Block = 256 (4 tokens x 64 v-channels/CTA). */
__global__ void __launch_bounds__(256) k_gdp_rms_norm_gated(
    const __nv_bfloat16* __restrict__ d_O,
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_normed,
    uint32_t T,
    uint32_t n_heads,
    uint32_t in_proj_dim,
    float norm_eps)
{
    const uint32_t h    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t sub  = tid >> 6;     /* 0..3 */
    const uint32_t v    = tid & 63u;    /* 0..63 */
    const uint32_t w_in = (tid >> 5) & 1u;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = blockIdx.y * 4u + sub;
    const uint32_t V_dim = n_heads * GDP_WY_DV;

    __shared__ float s_wsum[4][2];

    float zv = 0.0f;
    if (t < T) {
        const float o_bf16 = __bfloat162float(d_O[((uint64_t)t * n_heads + h) * GDP_WY_DV + v]);
        const float gate_v = __bfloat162float(proj_all[(uint64_t)t * in_proj_dim + h * GDP_WY_DV + v]);
        zv = o_bf16 * fast_silu_f32(gate_v);
    }
    const float wsq = warp_sum(zv * zv);
    if (lane == 0u) s_wsum[sub][w_in] = wsq;
    __syncthreads();

    if (t < T) {
        const float z_sq  = s_wsum[sub][0] + s_wsum[sub][1];
        const float z_inv = rsqrtf(z_sq * (1.0f / 64.0f) + norm_eps);
        const float nw    = __bfloat162float(norm_w[h * GDP_WY_DV + v]);
        out_normed[(uint64_t)t * V_dim + h * GDP_WY_DV + v] = __float2bfloat16_rn(zv * z_inv * nw);
    }
}

/* RAII process-global GPU scratch for Chunked WY GDP prefill (0 bytes leaked on exit). */
struct GdpWyScratchState {
    std::mutex mu;
    uint8_t*   d_buf     = nullptr;
    size_t     cap_bytes = 0u;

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
            d_buf     = nullptr;
            cap_bytes = 0u;
            return;
        }
        if (d_buf != nullptr) {
            cudaDeviceSynchronize();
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
};

GdpWyScratchState& get_gdp_wy_scratch() {
    static GdpWyScratchState s_scratch;
    return s_scratch;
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

    const uint32_t V_dim       = n_heads * GDP_WY_DV;
    const uint32_t K_dim       = n_heads * GDP_WY_DK;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;

    const uint32_t sub_T_max  = std::min(T, GDP_WY_MAX_SUB_T);
    const uint32_t max_chunks = (sub_T_max + GDP_WY_CHUNK_T - 1u) >> 4;
    const size_t   ch_h       = (size_t)max_chunks * (size_t)n_heads;

    const size_t sz_K    = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_L * GDP_WY_DK * sizeof(__nv_bfloat16));
    const size_t sz_Q    = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_T * GDP_WY_DK * sizeof(__nv_bfloat16));
    const size_t sz_W    = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_L * GDP_WY_DK * sizeof(__nv_bfloat16));
    const size_t sz_U0   = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_L * GDP_WY_DV * sizeof(__nv_bfloat16));
    const size_t sz_M_QK = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_T * GDP_WY_CHUNK_L * sizeof(__nv_bfloat16));
    const size_t sz_G    = GdpWyScratchState::align256(ch_h * GDP_WY_CHUNK_T * sizeof(float));
    const size_t sz_O    = GdpWyScratchState::align256((size_t)sub_T_max * n_heads * GDP_WY_DV * sizeof(__nv_bfloat16));
    const size_t total_bytes = sz_K + sz_Q + sz_W + sz_U0 + sz_M_QK + sz_G + sz_O;

    GdpWyScratchState& st = get_gdp_wy_scratch();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_locked(total_bytes, stream)) return false;

    uint8_t* base = st.d_buf;
    __nv_bfloat16* d_K    = reinterpret_cast<__nv_bfloat16*>(base); base += sz_K;
    __nv_bfloat16* d_Q    = reinterpret_cast<__nv_bfloat16*>(base); base += sz_Q;
    __nv_bfloat16* d_W    = reinterpret_cast<__nv_bfloat16*>(base); base += sz_W;
    __nv_bfloat16* d_U0   = reinterpret_cast<__nv_bfloat16*>(base); base += sz_U0;
    __nv_bfloat16* d_M_QK = reinterpret_cast<__nv_bfloat16*>(base); base += sz_M_QK;
    float*         d_G    = reinterpret_cast<float*>(base);         base += sz_G;
    __nv_bfloat16* d_O    = reinterpret_cast<__nv_bfloat16*>(base);

    for (uint32_t t_off = 0u; t_off < T; t_off += GDP_WY_MAX_SUB_T) {
        const uint32_t cur_T = std::min(T - t_off, GDP_WY_MAX_SUB_T);
        const __nv_bfloat16* cur_proj = proj_all   + (uint64_t)t_off * in_proj_dim;
        __nv_bfloat16*       cur_out  = out_normed + (uint64_t)t_off * V_dim;

        if (cur_T < GDP_WY_CHUNK_T) {
            const size_t smem_bytes =
                ((size_t)GDP_WY_DK * GDP_WY_DV + GDP_WY_DK + GDP_WY_DV + 32u) * sizeof(float);
            k_gdp_fused_recurrence<false><<<dim3(n_heads, 1u), dim3(64u), smem_bytes, stream>>>(
                cur_proj, conv_w, A_log, dt_bias, norm_w,
                conv_state, ssm_state, nullptr, cur_out,
                1u, cur_T, n_heads, GDP_WY_DK, GDP_WY_DV,
                4u, 3u, norm_eps, has_g_clamp, g_clamp_val,
                nullptr, nullptr, 0ull, 0ull, 0u);
            continue;
        }

        const uint32_t n_chunks = (cur_T + GDP_WY_CHUNK_T - 1u) >> 4;
        k_gdp_wy_prep_tc<<<dim3(n_chunks, n_heads), 128u, 0, stream>>>(
            cur_proj, conv_w, A_log, dt_bias, conv_state,
            d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
            cur_T, n_heads, has_g_clamp, g_clamp_val);

        k_gdp_update_conv_state<<<(conv_dim + 255u) / 256u, 256u, 0, stream>>>(
            cur_proj, conv_state, cur_T, V_dim, conv_dim, in_proj_dim);

        k_gdp_wy_recurrence_tc<<<dim3(2u, n_heads), 128u, 0, stream>>>(
            d_O, ssm_state, d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
            cur_T, n_heads);

        k_gdp_rms_norm_gated<<<dim3(n_heads, (cur_T + 3u) >> 2), 256u, 0, stream>>>(
            d_O, cur_proj, norm_w, cur_out,
            cur_T, n_heads, in_proj_dim, norm_eps);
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
        T >= GDP_WY_CHUNK_T &&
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
