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
