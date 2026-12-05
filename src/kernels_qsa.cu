/*
 * QSA (Qwen Sparse Attention) Kernels: Prep/RoPE, FP8/FP16 Indexer & Radix Top-K,
 * Decode Split-K Attention, Batched Decode Attention, and Zero-Barrier Warp-Parallel Flash-QSA Prefill.
 */
#include "qwen4_common.cuh"

namespace qwen4 {

static __device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

static __device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

static __device__ __forceinline__ uint32_t kv_phys_pos(
    const int32_t* __restrict__ page_table, uint32_t p)
{
    if (!page_table) return p;
    return ((uint32_t)page_table[p >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) | (p & KV_PAGE_MASK);
}

static __device__ __forceinline__ uint32_t bk_phys_idx(
    const int32_t* __restrict__ page_table, uint32_t b, uint32_t ratio)
{
    if (!page_table) return b;
    if (ratio == 4u) {
        return ((uint32_t)page_table[b >> 2] << 2) | (b & 3u);
    }
    const uint32_t bpp = KV_PAGE_TOKENS / ratio;
    return (uint32_t)page_table[b / bpp] * bpp + (b % bpp);
}

/* ============================================================================
 * 7. Qwen Sparse Attention (QSA) Kernels (CUDA-Graph-Ready Decode + Batch)
 * ============================================================================ */

template <bool KV_FP8 = false>
static __global__ void qsa_attn_prep_kernel(
    float* __restrict__ qout,
    float* __restrict__ gate,
    void* __restrict__ kc,
    void* __restrict__ vc,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    float* __restrict__ iqout,
    float* __restrict__ ikc,
    const float* __restrict__ qg,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    const uint32_t* __restrict__ d_valid_T = nullptr,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t slot = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    if (d_valid_T && t >= d_valid_T[0]) return;
    const uint32_t pos  = (ctrl ? ctrl->pos : pos0) + t;
    const uint32_t lane = threadIdx.x;
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    __shared__ float row[256];

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)t * iqk_stride + Hi * Di;
        const uint32_t ring_pos = pos & ik_ring_mask;
        for (uint32_t i = lane; i < Di; i += 32u) {
            ikc[(uint64_t)ring_pos * Di + i] = ik[i];
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h   = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));
    const uint32_t dim = (isq || isk) ? D : Di;
    const float* src = isq ? (qg + ((uint64_t)t * H + h) * 2u * D)
                     : isk ? (kp + ((uint64_t)t * Hkv + h) * D)
                           : (iqk + (uint64_t)t * iqk_stride + h * Di);
    const float* gamma = isq ? gq : (isk ? gk : giq);

    float ss = 0.0f;
    for (uint32_t i = lane; i < dim; i += 32u) {
        const float v = src[i];
        ss += v * v;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)dim + eps);
    for (uint32_t i = lane; i < dim; i += 32u) {
        row[i] = src[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, pos, rp);
    if (isk && KV_FP8) {
        const float* v_src = vp + ((uint64_t)t * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const uint32_t phys_pos = kv_phys_pos(page_table, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        if (lane == 0u) {
            k_scale[head_slot] = sc_k;
            v_scale[head_slot] = sc_v;
        }
        uint8_t* kc8 = (uint8_t*)kc + head_slot * D;
        uint8_t* vc8 = (uint8_t*)vc + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    const uint32_t phys_pos = isk ? kv_phys_pos(page_table, pos) : pos;
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isq) {
            qout[((uint64_t)t * H + h) * D + i] = row[i];
            gate[((uint64_t)t * H + h) * D + i] = src[D + i];
        } else if (isk) {
            ((__half*)kc)[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            ((__half*)vc)[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
        }
    }
}

/* Fused Prefill QSA Prep reading raw BF16/FP32 q_proj -> FP16 pre-scaled Q & FP16 Gate!
 * Eliminates cublaslt_scale_epilogue on q_proj (134 MB FP32!) + halves d_q & d_gate writes!
 * Grid = ((H + Hkv + Hi + 4) / 4, T), Block = 128 (4 warps/CTA). */
template <bool KV_FP8 = false, bool QG_IS_BF16 = true>
static __global__ void __launch_bounds__(128, 4) qsa_attn_prep_prefill_f16_kernel(
    __half* __restrict__ qout_f16,
    __half* __restrict__ gate_f16,
    void* __restrict__ kc,
    void* __restrict__ vc,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    float* __restrict__ iqout,
    float* __restrict__ ikc,
    const void* __restrict__ qg_raw,
    const float* __restrict__ q_w_scales,
    const float* __restrict__ q_x_scales,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, float eps, RopeArgs rp, float q_scale, uint32_t ik_ring_mask,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = blockIdx.x * 4u + warp;
    const uint32_t t    = blockIdx.y;
    const uint32_t total_slots = H + Hkv + Hi + 1u;
    if (slot >= total_slots) return;

    const uint32_t pos = pos0 + t;
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    __shared__ float s_row[4][256];
    float* row = s_row[warp];

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)t * iqk_stride + Hi * Di;
        const uint32_t ring_pos = pos & ik_ring_mask;
        for (uint32_t i = lane; i < Di; i += 32u) {
            ikc[(uint64_t)ring_pos * Di + i] = ik[i];
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));

    if (isq) {
        const bool has_sc = (q_w_scales != nullptr);
        const float xs = has_sc ? q_x_scales[t] : 1.0f;
        const uint64_t qg_base = ((uint64_t)t * H + h) * 2u * D;
        const uint32_t ws_base = h * 2u * D;
        float ss = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            float raw;
            if constexpr (QG_IS_BF16) {
                raw = __bfloat162float(((const __nv_bfloat16*)qg_raw)[qg_base + i]);
            } else {
                raw = ((const float*)qg_raw)[qg_base + i];
            }
            const float v = has_sc ? (raw * (q_w_scales[ws_base + i] * xs)) : raw;
            row[i] = v;
            ss = fmaf(v, v, ss);
        }
        const float inv = rsqrtf(warp_sum(ss) / (float)D + eps);
        for (uint32_t i = lane; i < D; i += 32u) {
            row[i] = row[i] * inv * gq[i];
        }
        __syncwarp();
        apply_rope_warp(row, pos, rp);
        const uint64_t out_base = ((uint64_t)t * H + h) * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            qout_f16[out_base + i] = __float2half_rn(fminf(fmaxf(row[i] * q_scale, -65500.0f), 65500.0f));
            float graw;
            if constexpr (QG_IS_BF16) {
                graw = __bfloat162float(((const __nv_bfloat16*)qg_raw)[qg_base + D + i]);
            } else {
                graw = ((const float*)qg_raw)[qg_base + D + i];
            }
            const float gv = has_sc ? (graw * (q_w_scales[ws_base + D + i] * xs)) : graw;
            gate_f16[out_base + i] = __float2half_rn(fminf(fmaxf(gv, -65500.0f), 65500.0f));
        }
        return;
    }

    const uint32_t dim = isk ? D : Di;
    const float* src   = isk ? (kp + ((uint64_t)t * Hkv + h) * D)
                             : (iqk + (uint64_t)t * iqk_stride + h * Di);
    const float* gamma = isk ? gk : giq;

    float ss = 0.0f;
    for (uint32_t i = lane; i < dim; i += 32u) {
        const float v = src[i];
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)dim + eps);
    for (uint32_t i = lane; i < dim; i += 32u) {
        row[i] = src[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, pos, rp);
    if (isk && KV_FP8) {
        const float* v_src = vp + ((uint64_t)t * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const uint32_t phys_pos = kv_phys_pos(page_table, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        if (lane == 0u) {
            k_scale[head_slot] = sc_k;
            v_scale[head_slot] = sc_v;
        }
        uint8_t* kc8 = (uint8_t*)kc + head_slot * D;
        uint8_t* vc8 = (uint8_t*)vc + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    const uint32_t phys_pos = isk ? kv_phys_pos(page_table, pos) : pos;
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isk) {
            ((__half*)kc)[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            ((__half*)vc)[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
        }
    }
}

template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_batch_kernel(
    void* __restrict__ out,
    float* __restrict__ out_scale,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    uint32_t block0, uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t b = block0 + blockIdx.x;
    const uint32_t phys_b = bk_phys_idx(page_table, b, ratio);
    const uint32_t lane = threadIdx.x;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, b * ratio, rp);
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale[phys_b] = sc;
        uint8_t* dst = (uint8_t*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Single-warp decode block-key updater (no-op unless (pos + 1) % ratio == 0; CUDA Graph safe!) */
template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_decode_kernel(
    void* __restrict__ out,
    float* __restrict__ out_scale,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t pos = ctrl->pos;
    if (((pos + 1u) % ratio) != 0u) return;
    const uint32_t b = (pos + 1u) / ratio - 1u;
    const uint32_t phys_b = bk_phys_idx(page_table, b, ratio);
    const uint32_t lane = threadIdx.x;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, b * ratio, rp);
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale[phys_b] = sc;
        uint8_t* dst = (uint8_t*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Multi-token CUDA-Graph-safe block-key updater (grid = T, block = 32; supports optional d_valid_T) */
template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_ctrl_batch_kernel(
    void* __restrict__ out,
    float* __restrict__ out_scale,
    const float* __restrict__ ik,
    const float* __restrict__ gamma,
    const DecodeControl* __restrict__ ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    const uint32_t* __restrict__ d_valid_T = nullptr,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t t = blockIdx.x;
    if (d_valid_T && t >= d_valid_T[0]) return;
    const uint32_t pos = ctrl->pos + t;
    if (((pos + 1u) % ratio) != 0u) return;
    const uint32_t b = (pos + 1u) / ratio - 1u;
    const uint32_t phys_b = bk_phys_idx(page_table, b, ratio);
    const uint32_t lane = threadIdx.x;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, b * ratio, rp);
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) out_scale[phys_b] = sc;
        uint8_t* dst = (uint8_t*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)out + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Multi-token CUDA-Graph-safe persistent-grid indexer scoring (grid = (score_blocks, T), block = 128)
 * Fast SMEM-cached + vectorized 4-elem/lane path for Di=128, Hi<=4 (Qwen4), plus generic fallback. */
template <bool IDX_FP8 = false>
static __global__ void qsa_idx_score_ctrl_batch_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key,
    const float* __restrict__ block_scale,
    const DecodeControl* __restrict__ ctrl,
    uint32_t score_stride, uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t t = blockIdx.y;
    const uint32_t n_blocks = (ctrl->pos + t + 1u) / ratio;
    if (n_blocks <= k_blocks) return;
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps = gridDim.x * (blockDim.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;

    if (Di == 128u && Hi == 4u) {
        __shared__ float4 s_iq[4][32];
        const float4* iq4 = (const float4*)(iq + (uint64_t)t * 512ull);
        s_iq[threadIdx.x >> 5][lane] = iq4[threadIdx.x];
        __syncthreads();
        const float4 q0 = s_iq[0][lane];
        const float4 q1 = s_iq[1][lane];
        const float4 q2 = s_iq[2][lane];
        const float4 q3 = s_iq[3][lane];
        for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
            const uint32_t pb = bk_phys_idx(page_table, b, ratio);
            float4 kv;
            float bk_sc = 1.0f;
            if constexpr (IDX_FP8) {
                const uint32_t raw4 = ((const uint32_t*)block_key)[(uint64_t)pb * 32ull + lane];
                kv = e4m3x4_to_f32x4(raw4);
                bk_sc = block_scale[pb];
            } else {
                const uint2 raw4 = ((const uint2*)block_key)[(uint64_t)pb * 32ull + lane];
                const float2 a = __half22float2(*(const __half2*)&raw4.x);
                const float2 c = __half22float2(*(const __half2*)&raw4.y);
                kv = make_float4(a.x, a.y, c.x, c.y);
            }
            const float d0 = warp_sum(fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)))) * bk_sc;
            const float d1 = warp_sum(fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w)))) * bk_sc;
            const float d2 = warp_sum(fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, q2.w * kv.w)))) * bk_sc;
            const float d3 = warp_sum(fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, q3.w * kv.w)))) * bk_sc;
            if (lane == 0u) {
                scores[(uint64_t)t * score_stride + b] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            }
        }
        return;
    }

    for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
        const uint32_t pb = bk_phys_idx(page_table, b, ratio);
        const float bk_sc = IDX_FP8 ? block_scale[pb] : 1.0f;
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pb * Di + i])
                                         : __half2float(((const __half*)block_key)[(uint64_t)pb * Di + i]);
                dot += iq[((uint64_t)t * Hi + h) * Di + i] * kv;
            }
            sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
        }
        if (lane == 0u) scores[(uint64_t)t * score_stride + b] = sc;
    }
}

/* Decode persistent-grid indexer scoring (no-op when n_blocks <= k_blocks) */
template <bool IDX_FP8 = false>
static __global__ void qsa_idx_score_decode_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key,
    const float* __restrict__ block_scale,
    const DecodeControl* __restrict__ ctrl,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t n_blocks = (ctrl->pos + 1u) / ratio;
    if (n_blocks <= k_blocks) return;
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps = gridDim.x * (blockDim.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;

    if (Di == 128u && Hi == 4u) {
        __shared__ float4 s_iq[4][32];
        const float4* iq4 = (const float4*)iq;
        s_iq[threadIdx.x >> 5][lane] = iq4[threadIdx.x];
        __syncthreads();
        const float4 q0 = s_iq[0][lane];
        const float4 q1 = s_iq[1][lane];
        const float4 q2 = s_iq[2][lane];
        const float4 q3 = s_iq[3][lane];
        for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
            const uint32_t pb = bk_phys_idx(page_table, b, ratio);
            float4 kv;
            float bk_sc = 1.0f;
            if constexpr (IDX_FP8) {
                const uint32_t raw4 = ((const uint32_t*)block_key)[(uint64_t)pb * 32ull + lane];
                kv = e4m3x4_to_f32x4(raw4);
                bk_sc = block_scale[pb];
            } else {
                const uint2 raw4 = ((const uint2*)block_key)[(uint64_t)pb * 32ull + lane];
                const float2 a = __half22float2(*(const __half2*)&raw4.x);
                const float2 c = __half22float2(*(const __half2*)&raw4.y);
                kv = make_float4(a.x, a.y, c.x, c.y);
            }
            const float d0 = warp_sum(fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)))) * bk_sc;
            const float d1 = warp_sum(fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w)))) * bk_sc;
            const float d2 = warp_sum(fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, q2.w * kv.w)))) * bk_sc;
            const float d3 = warp_sum(fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, q3.w * kv.w)))) * bk_sc;
            if (lane == 0u) {
                scores[b] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            }
        }
        return;
    }

    for (uint32_t b = warp_id; b < n_blocks; b += n_warps) {
        const uint32_t pb = bk_phys_idx(page_table, b, ratio);
        const float bk_sc = IDX_FP8 ? block_scale[pb] : 1.0f;
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pb * Di + i])
                                         : __half2float(((const __half*)block_key)[(uint64_t)pb * Di + i]);
                dot += iq[(uint64_t)h * Di + i] * kv;
            }
            sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
        }
        if (lane == 0u) scores[b] = sc;
    }
}

template <bool IDX_FP8 = false>
static __global__ void qsa_idx_score_batch_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key,
    const float* __restrict__ block_scale,
    uint32_t N_max, uint32_t Hi, uint32_t Di, uint32_t pos0, uint32_t ratio, uint32_t k_blocks,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t b = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blocks = (pos0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks || b >= N_max) return;

    const uint32_t pb = bk_phys_idx(page_table, b, ratio);
    const float bk_sc = IDX_FP8 ? block_scale[pb] : 1.0f;
    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        float dot = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) {
            const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pb * Di + i])
                                     : __half2float(((const __half*)block_key)[(uint64_t)pb * Di + i]);
            dot += iq[((uint64_t)t * Hi + h) * Di + i] * kv;
        }
        sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
    }
    if (lane == 0u) scores[(uint64_t)t * N_max + b] = sc;
}

/* Fast coalesced gather of paged block-keys -> contiguous buffer for cuBLASLt prefill TC indexer GEMM */
template <bool IDX_FP8 = false>
static __global__ void qsa_gather_paged_block_keys_kernel(
    void* __restrict__ dst_bk,
    float* __restrict__ dst_bks,
    const void* __restrict__ src_bk,
    const float* __restrict__ src_bks,
    const int32_t* __restrict__ page_table,
    uint32_t n_blocks, uint32_t ratio, uint32_t Di)
{
    const uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    const uint32_t pb = bk_phys_idx(page_table, b, ratio);
    if constexpr (IDX_FP8) {
        if (threadIdx.x == 0u && dst_bks && src_bks) dst_bks[b] = src_bks[pb];
        const uint32_t n4 = Di >> 2;
        const uint32_t* sp = (const uint32_t*)((const uint8_t*)src_bk + (uint64_t)pb * Di);
        uint32_t*       dp = (uint32_t*)((uint8_t*)dst_bk + (uint64_t)b * Di);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) dp[i] = sp[i];
    } else {
        const uint32_t n2 = Di >> 1;
        const uint32_t* sp = (const uint32_t*)((const __half*)src_bk + (uint64_t)pb * Di);
        uint32_t*       dp = (uint32_t*)((__half*)dst_bk + (uint64_t)b * Di);
        for (uint32_t i = threadIdx.x; i < n2; i += blockDim.x) dp[i] = sp[i];
    }
}

/* ReLU + head-sum epilogue after cuBLAS FP16 TC indexer GEMM [strip_T * Hi, max_blocks] */
static __global__ void qsa_idx_relu_sum_f16_kernel(
    float* __restrict__ scores,
    const __half* __restrict__ raw_f16,
    uint32_t score_stride, uint32_t max_blocks, uint32_t Hi,
    uint32_t pos_strip0, uint32_t strip_T, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= strip_T || b >= max_blocks) return;
    const uint32_t n_blocks = (pos_strip0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks) return;
    const uint64_t t_base = (uint64_t)t * Hi * max_blocks + b;
    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        sc += fmaxf(__half2float(raw_f16[t_base + (uint64_t)h * max_blocks]), 0.0f);
    }
    scores[(uint64_t)t * score_stride + b] = sc;
}

/* ReLU + head-sum epilogue after cuBLASLt FP8 TC indexer GEMM [strip_T * Hi, max_blocks_p] */
template <bool OUT_IS_BF16>
static __global__ void qsa_idx_relu_sum_fp8_kernel(
    float* __restrict__ scores,
    const void* __restrict__ raw_out,
    const float* __restrict__ bk_scale,
    const float* __restrict__ iq_scale,
    uint32_t score_stride, uint32_t max_blocks, uint32_t max_blocks_p, uint32_t Hi,
    uint32_t pos_strip0, uint32_t strip_T, uint32_t ratio, uint32_t k_blocks)
{
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= strip_T || b >= max_blocks) return;
    const uint32_t n_blocks = (pos_strip0 + t + 1u) / ratio;
    if (n_blocks <= k_blocks || b >= n_blocks) return;
    const float bsc = bk_scale[b];
    const uint64_t t_base = (uint64_t)t * Hi * max_blocks_p + b;
    float sc = 0.0f;
    for (uint32_t h = 0; h < Hi; ++h) {
        float rv;
        if constexpr (OUT_IS_BF16) {
            rv = __bfloat162float(((const __nv_bfloat16*)raw_out)[t_base + (uint64_t)h * max_blocks_p]);
        } else {
            rv = ((const float*)raw_out)[t_base + (uint64_t)h * max_blocks_p];
        }
        sc += fmaxf(rv * iq_scale[(uint64_t)t * Hi + h] * bsc, 0.0f);
    }
    scores[(uint64_t)t * score_stride + b] = sc;
}

/* Exact 4-pass 8-bit radix top-K block selection + expansion + tail append (1 block of 256 threads per token) */
static __global__ void qsa_idx_select_expand_kernel(
    int32_t* __restrict__ sel_tokens,
    uint32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    uint32_t sel_stride)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos = (ctrl ? ctrl->pos : pos0) + t;
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks) {
        if (tid == 0u) {
            n_sel_out[t] = pos + 1u;
            is_sparse_out[t] = 0u;
        }
        return;
    }

    __shared__ uint32_t hist[256], gt[256], eq[256], threshold, need;
    __shared__ int32_t chosen_blocks[1024]; /* Supports k_blocks up to 1024 (512 in Qwen4) */
    const float* row = scores + (uint64_t)t * score_stride;

    if (tid == 0u) {
        threshold = 0u;
        need = k_blocks;
    }
    __syncthreads();

    for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        const uint32_t mask = pass ? (0xffffffffu << (shift + 8u)) : 0u;
        hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_blocks; i += 256u) {
            const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
            if ((key & mask) == threshold) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            for (int d = 255; d >= 0; --d) {
                if (hist[d] >= need) {
                    threshold |= ((uint32_t)d << shift);
                    break;
                }
                need -= hist[d];
            }
        }
        __syncthreads();
    }

    const uint32_t chunk = (n_blocks + 255u) / 256u;
    const uint32_t begin = min(n_blocks, tid * chunk);
    const uint32_t end   = min(n_blocks, begin + chunk);
    uint32_t ng = 0u, ne = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
        ng += (key > threshold);
        ne += (key == threshold);
    }
    gt[tid] = ng;
    eq[tid] = ne;
    __syncthreads();
    if (tid == 0u) {
        uint32_t pg = 0u, pe = 0u;
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint32_t g = gt[i], e = eq[i];
            gt[i] = pg;
            eq[i] = pe;
            pg += g;
            pe += e;
        }
    }
    __syncthreads();
    uint32_t g = gt[tid];
    uint32_t e = eq[tid];
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
        if (key > threshold) {
            chosen_blocks[g++] = (int32_t)i;
        } else if (key == threshold) {
            if (e < need) chosen_blocks[k_blocks - need + e] = (int32_t)i;
            ++e;
        }
    }
    __syncthreads();

    const uint32_t n_blk_toks = k_blocks * ratio;
    for (uint32_t i = tid; i < n_blk_toks; i += 256u) {
        sel_tokens[(uint64_t)t * sel_stride + i] = chosen_blocks[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    const uint32_t tail0 = n_blocks * ratio;
    const uint32_t tail_len = (pos + 1u) - tail0;
    for (uint32_t i = tid; i < tail_len; i += 256u) {
        sel_tokens[(uint64_t)t * sel_stride + n_blk_toks + i] = (int32_t)(tail0 + i);
    }
    if (tid == 0u) {
        n_sel_out[t] = n_blk_toks + tail_len;
        is_sparse_out[t] = 1u;
    }
}

/* Prefill block-only radix top-K selector (emits k_blocks block IDs instead of expanding 4x tokens!) */
static __global__ void __launch_bounds__(256) qsa_idx_select_blocks_kernel(
    int32_t* __restrict__ sel_blocks,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    uint32_t pos0)
{
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos = pos0 + t;
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks) {
        if (tid == 0u) is_sparse_out[t] = 0u;
        return;
    }

    __shared__ uint32_t hist[256], gt[256], eq[256], threshold, need;
    const float* row = scores + (uint64_t)t * score_stride;

    if (tid == 0u) {
        threshold = 0u;
        need = k_blocks;
    }
    __syncthreads();

    for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        const uint32_t mask = pass ? (0xffffffffu << (shift + 8u)) : 0u;
        hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_blocks; i += 256u) {
            const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
            if ((key & mask) == threshold) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            for (int d = 255; d >= 0; --d) {
                if (hist[d] >= need) {
                    threshold |= ((uint32_t)d << shift);
                    break;
                }
                need -= hist[d];
            }
        }
        __syncthreads();
    }

    const uint32_t chunk = (n_blocks + 255u) / 256u;
    const uint32_t begin = min(n_blocks, tid * chunk);
    const uint32_t end   = min(n_blocks, begin + chunk);
    uint32_t ng = 0u, ne = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
        ng += (key > threshold);
        ne += (key == threshold);
    }
    gt[tid] = ng;
    eq[tid] = ne;
    __syncthreads();
    if (tid == 0u) {
        uint32_t pg = 0u, pe = 0u;
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint32_t g = gt[i], e = eq[i];
            gt[i] = pg;
            eq[i] = pe;
            pg += g;
            pe += e;
        }
    }
    __syncthreads();
    uint32_t g = gt[tid];
    uint32_t e = eq[tid];
    int32_t* dst = sel_blocks + (uint64_t)t * k_blocks;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
        if (key > threshold) {
            dst[g++] = (int32_t)i;
        } else if (key == threshold) {
            if (e < need) dst[k_blocks - need + e] = (int32_t)i;
            ++e;
        }
    }
    if (tid == 0u) is_sparse_out[t] = 1u;
}

/* Build exact ascending block union + 4-bit active mask for each 4-token query group g!
 * Supports arbitrary context length via 16384-block SMEM bitmask windows (16 KiB SMEM).
 * Emits union_cnt[g] = 0xFFFFFFFFu sentinel when all valid tokens in group g are dense.
 * Grid = (T + 3) / 4, Block = 256. */
static __global__ void __launch_bounds__(256) qsa_group_union_blocks_kernel(
    int32_t* __restrict__ union_blk,
    uint8_t* __restrict__ union_mask,
    uint32_t* __restrict__ union_cnt,
    const int32_t* __restrict__ sel_blocks,
    const uint32_t* __restrict__ is_sparse,
    uint32_t T, uint32_t pos0, uint32_t k_blocks, uint32_t union_stride)
{
    const uint32_t g   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t t0  = g * 4u;
    const uint32_t nq  = min(4u, T - t0);

    bool any_sparse = false;
    uint32_t sp_bits = 0u;
    for (uint32_t w = 0u; w < nq; ++w) {
        if (is_sparse[t0 + w] != 0u) {
            any_sparse = true;
            sp_bits |= (1u << w);
        }
    }
    if (!any_sparse) {
        if (tid == 0u) union_cnt[g] = 0xFFFFFFFFu;
        return;
    }

    __shared__ uint32_t s_mask[4096]; /* 16 KiB: 16384 packed 8-bit masks (4 per uint32_t) */
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_total;

    const uint32_t max_pos = pos0 + t0 + (nq - 1u);
    const uint32_t max_blk_excl = (max_pos >> 2) + 1u;
    int32_t* dst_blk = union_blk  + (uint64_t)g * union_stride;
    uint8_t* dst_msk = union_mask + (uint64_t)g * union_stride;
    uint32_t out_base = 0u;

    for (uint32_t b_base = 0u; b_base < max_blk_excl; b_base += 16384u) {
        const uint32_t win_blks = min(16384u, max_blk_excl - b_base);
        const uint32_t win_words = (win_blks + 3u) >> 2;
        for (uint32_t i = tid; i < win_words; i += 256u) s_mask[i] = 0u;
        __syncthreads();

        /* Scatter dense tokens (if mixed dense/sparse group) & sparse tokens' selected + tail blocks */
        for (uint32_t w = 0u; w < nq; ++w) {
            const uint32_t bit = 1u << w;
            const uint32_t pos_w = pos0 + t0 + w;
            if ((sp_bits & bit) == 0u) {
                const uint32_t dense_end = (pos_w >> 2) + 1u;
                if (dense_end > b_base) {
                    const uint32_t loc_end = min(win_blks, dense_end - b_base);
                    for (uint32_t lb = tid; lb < loc_end; lb += 256u) {
                        atomicOr(&s_mask[lb >> 2], bit << ((lb & 3u) * 8u));
                    }
                }
            } else {
                const int32_t* sb = sel_blocks + (uint64_t)(t0 + w) * k_blocks;
                for (uint32_t i = tid; i < k_blocks; i += 256u) {
                    const uint32_t b = (uint32_t)sb[i];
                    if (b >= b_base && b < b_base + win_blks) {
                        const uint32_t lb = b - b_base;
                        atomicOr(&s_mask[lb >> 2], bit << ((lb & 3u) * 8u));
                    }
                }
                if (tid == 0u && (((pos_w + 1u) & 3u) != 0u)) {
                    const uint32_t tb = pos_w >> 2;
                    if (tb >= b_base && tb < b_base + win_blks) {
                        const uint32_t lb = tb - b_base;
                        atomicOr(&s_mask[lb >> 2], bit << ((lb & 3u) * 8u));
                    }
                }
            }
        }
        __syncthreads();

        /* Count nonzero bytes in thread's contiguous slice of win_words */
        const uint32_t w_chunk = (win_words + 255u) / 256u;
        const uint32_t w_beg   = min(win_words, tid * w_chunk);
        const uint32_t w_end   = min(win_words, w_beg + w_chunk);
        uint32_t cnt = 0u;
        for (uint32_t wi = w_beg; wi < w_end; ++wi) {
            const uint32_t v = s_mask[wi];
            if (v != 0u) {
                cnt += ((v & 0x000000ffu) != 0u) + ((v & 0x0000ff00u) != 0u)
                     + ((v & 0x00ff0000u) != 0u) + ((v & 0xff000000u) != 0u);
            }
        }
        s_off[tid] = cnt;
        __syncthreads();

        if (tid == 0u) {
            uint32_t run = 0u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t c = s_off[i];
                s_off[i] = run;
                run += c;
            }
            s_total = run;
        }
        __syncthreads();

        uint32_t pos_out = out_base + s_off[tid];
        for (uint32_t wi = w_beg; wi < w_end; ++wi) {
            const uint32_t v = s_mask[wi];
            if (v != 0u) {
                const uint32_t blk0 = b_base + (wi << 2);
                const uint8_t m0 = (uint8_t)(v & 0xffu);
                const uint8_t m1 = (uint8_t)((v >> 8) & 0xffu);
                const uint8_t m2 = (uint8_t)((v >> 16) & 0xffu);
                const uint8_t m3 = (uint8_t)((v >> 24) & 0xffu);
                if (m0) { dst_blk[pos_out] = (int32_t)(blk0 + 0u); dst_msk[pos_out] = m0; ++pos_out; }
                if (m1) { dst_blk[pos_out] = (int32_t)(blk0 + 1u); dst_msk[pos_out] = m1; ++pos_out; }
                if (m2) { dst_blk[pos_out] = (int32_t)(blk0 + 2u); dst_msk[pos_out] = m2; ++pos_out; }
                if (m3) { dst_blk[pos_out] = (int32_t)(blk0 + 3u); dst_msk[pos_out] = m3; ++pos_out; }
            }
        }
        out_base += s_total;
        __syncthreads();
    }

    if (tid == 0u) union_cnt[g] = out_base;
}

/* ============================================================================
 * Multi-Query (BQ=4) Union-Block Flash-QSA Prefill Kernel (D=256, G=8, FP16 Q/Gate/Out!)
 * - 4 consecutive query tokens per CTA (1 warp per token -> 4x K/V reuse & 4x less FP8->FP16 dequant!)
 * - Hardware ldmatrix.x4 (QK^T) & ldmatrix.x4.trans (PV) on shared s_kv[16][264] (ZERO bank conflicts!)
 * - ZERO split-K merge! Coalesced 128-bit uint4 gate reads + uint4 FP16 output stores!
 * - Exact per-block 4-bit masking for sparse tokens + direct dense path for pos < 2048!
 * Grid = (Hkv, (T + 3) / 4), Block = 128 (4 warps), SMEM = 26.0 KiB, ZERO spills!
 * ============================================================================ */
template <bool KV_FP8 = false>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_mq4_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ union_blk,
    const uint8_t* __restrict__ union_mask,
    const uint32_t* __restrict__ union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t pos0, uint32_t T, uint32_t union_stride,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    const uint32_t kh   = blockIdx.x;
    const uint32_t g    = blockIdx.y;
    const uint32_t t0   = g * 4u;
    const uint32_t nq   = min(4u, T - t0);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    const bool q_valid = (warp < nq);
    const uint32_t q_t = t0 + warp;
    const uint32_t q_pos = pos0 + q_t;
    const uint32_t w_bit = 1u << warp;
    const uint32_t h_base = kh * G;

    __shared__ alignas(16) uint32_t s_q[4][G][132];   /* 16.50 KiB (also reused for coalesced output!) */
    __shared__ alignas(16) __half   s_kv[16][264];    /*  8.25 KiB (16B aligned, bank-conflict free!) */
    __shared__ alignas(16) __half   s_p[4][G][16];    /*  1.00 KiB */
    __shared__ uint32_t s_p_idx[16];
    __shared__ uint32_t s_p_phys[16];
    __shared__ uint8_t  s_kmask[16];
    __shared__ float    s_k_sc[16];
    __shared__ float    s_v_sc[16];

    /* 1. Cooperatively load 4 query tokens x 8 Q heads x 256 FP16s via 128-bit uint4 */
    for (uint32_t idx = tid; idx < nq * G * 32u; idx += 128u) {
        const uint32_t qt = idx >> 8;
        const uint32_t qh = (idx >> 5) & 7u;
        const uint32_t c8 = idx & 31u;
        const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)(t0 + qt) * H + h_base + qh) * D + c8 * 8u);
        uint32_t* dst = &s_q[qt][qh][c8 * 4u];
        dst[0] = qv.x; dst[1] = qv.y; dst[2] = qv.z; dst[3] = qv.w;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const bool is_dense = (union_cnt == nullptr) || (union_cnt[g] == 0xFFFFFFFFu);
    const uint32_t ucnt = is_dense ? 0u : union_cnt[g];
    const uint32_t max_pos = pos0 + t0 + (nq - 1u);
    const uint32_t n_iters = is_dense ? ((max_pos + 16u) >> 4) : ((ucnt + 3u) >> 2);
    const int32_t* g_blk = is_dense ? nullptr : (union_blk  + (uint64_t)g * union_stride);
    const uint8_t* g_msk = is_dense ? nullptr : (union_mask + (uint64_t)g * union_stride);

    const uint32_t ldm_k_row = lane & 15u;
    const uint32_t ldm_k_c8  = (lane >> 4) * 8u;
    const uint32_t ldm_v_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_v_c8  = ((lane >> 3) & 1u) * 8u;

    for (uint32_t it = 0u; it < n_iters; ++it) {
        /* 2a. Load 16 key positions, 4-bit masks, and FP8 scales */
        if (tid < 16u) {
            uint32_t p = 0u;
            uint8_t mk = 0u;
            if (is_dense) {
                p = it * 16u + tid;
                if (p <= max_pos) mk = 0x0Fu;
            } else {
                const uint32_t ub = it * 4u + (tid >> 2);
                if (ub < ucnt) {
                    p = (uint32_t)g_blk[ub] * 4u + (tid & 3u);
                    if (p <= max_pos) mk = g_msk[ub];
                }
            }
            s_p_idx[tid] = p;
            const uint32_t pp = (mk != 0u) ? kv_phys_pos(page_table, p) : 0u;
            s_p_phys[tid] = pp;
            s_kmask[tid] = mk;
            if constexpr (KV_FP8) {
                s_k_sc[tid] = (mk != 0u) ? k_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
                s_v_sc[tid] = (mk != 0u) ? v_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
            }
        }
        __syncthreads();

        /* 2b. Cooperatively load & dequant 16 x 256 K -> s_kv[16][264] (2 uint4 loads/thread!) */
        if constexpr (KV_FP8) {
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx = pass * 128u + tid; /* 0..255 -> 16 keys x 16 chunks of 16 bytes */
                const uint32_t k_loc = idx >> 4;
                const uint32_t c16   = idx & 15u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint32_t* dst = (uint32_t*)&s_kv[k_loc][c16 * 16u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    const uint4 kv = *(const uint4*)((const uint8_t*)kc + slot * D + c16 * 16u);
                    const __half2 sc = __float2half2_rn(s_k_sc[k_loc]);
                    auto cvt_store = [&](uint32_t w, uint32_t* d) {
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                        const __half2 m0 = __hmul2(*(__half2*)&h0, sc);
                        const __half2 m1 = __hmul2(*(__half2*)&h1, sc);
                        d[0] = *(const uint32_t*)&m0;
                        d[1] = *(const uint32_t*)&m1;
                    };
                    cvt_store(kv.x, dst + 0u); cvt_store(kv.y, dst + 2u);
                    cvt_store(kv.z, dst + 4u); cvt_store(kv.w, dst + 6u);
                } else {
                    *(uint4*)(dst + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(dst + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
                const uint32_t k_loc = idx >> 5;
                const uint32_t c8    = idx & 31u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint4* dst = (uint4*)&s_kv[k_loc][c8 * 8u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    *dst = *(const uint4*)((const __half*)kc + slot * D + c8 * 8u);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        /* 2c. Each warp computes QK^T + online softmax for its OWN query token q_t! */
        const bool ok0 = q_valid && ((s_kmask[gid]      & w_bit) != 0u) && (s_p_idx[gid]      <= q_pos);
        const bool ok1 = q_valid && ((s_kmask[gid + 8u] & w_bit) != 0u) && (s_p_idx[gid + 8u] <= q_pos);
        const bool warp_active = (__ballot_sync(0xffffffffu, ok0 || ok1) != 0u);

        if (warp_active) {
            float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 16u; ++ks) {
                uint32_t a0, a1, a2, a3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_kv[ldm_k_row][ks * 16u + ldm_k_c8]);
                ldmatrix_x4(a0, a1, a2, a3, addr);
                const uint32_t b0 = s_q[warp][gid][ks * 8u + tid4];
                const uint32_t b1 = s_q[warp][gid][ks * 8u + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            if (!ok0) { sd0 = -3e38f; sd1 = -3e38f; }
            if (!ok1) { sd2 = -3e38f; sd3 = -3e38f; }

            float ma = fmaxf(sd0, sd2);
            float mb = fmaxf(sd1, sd3);
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
                mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
            }
            const float ma_new = fmaxf(m_a, ma);
            const float mb_new = fmaxf(m_b, mb);
            const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
            const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
            const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
            const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
            const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
            const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
            float la_add = p0 + p2;
            float lb_add = p1 + p3;
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
                lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
            }
            m_a = ma_new; m_b = mb_new;
            l_a = l_a * corr_a + la_add;
            l_b = l_b * corr_b + lb_add;

            s_p[warp][tid4 * 2u + 0u][gid]      = __float2half_rn(p0);
            s_p[warp][tid4 * 2u + 1u][gid]      = __float2half_rn(p1);
            s_p[warp][tid4 * 2u + 0u][gid + 8u] = __float2half_rn(p2);
            s_p[warp][tid4 * 2u + 1u][gid + 8u] = __float2half_rn(p3);

            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
            }
        }
        __syncthreads();

        /* 2d. Cooperatively load & dequant 16 x 256 V -> s_kv[16][264] (2 uint4 loads/thread!) */
        if constexpr (KV_FP8) {
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t idx = pass * 128u + tid;
                const uint32_t k_loc = idx >> 4;
                const uint32_t c16   = idx & 15u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint32_t* dst = (uint32_t*)&s_kv[k_loc][c16 * 16u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    const uint4 vv = *(const uint4*)((const uint8_t*)vc + slot * D + c16 * 16u);
                    const __half2 sc = __float2half2_rn(s_v_sc[k_loc]);
                    auto cvt_store = [&](uint32_t w, uint32_t* d) {
                        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                        const __half2 m0 = __hmul2(*(__half2*)&h0, sc);
                        const __half2 m1 = __hmul2(*(__half2*)&h1, sc);
                        d[0] = *(const uint32_t*)&m0;
                        d[1] = *(const uint32_t*)&m1;
                    };
                    cvt_store(vv.x, dst + 0u); cvt_store(vv.y, dst + 2u);
                    cvt_store(vv.z, dst + 4u); cvt_store(vv.w, dst + 6u);
                } else {
                    *(uint4*)(dst + 0u) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(dst + 4u) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            for (uint32_t idx = tid; idx < 16u * 32u; idx += 128u) {
                const uint32_t k_loc = idx >> 5;
                const uint32_t c8    = idx & 31u;
                const uint8_t  mk    = s_kmask[k_loc];
                uint4* dst = (uint4*)&s_kv[k_loc][c8 * 8u];
                if (mk != 0u) {
                    const uint64_t slot = (uint64_t)s_p_phys[k_loc] * Hkv + kh;
                    *dst = *(const uint4*)((const __half*)vc + slot * D + c8 * 8u);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        /* 2e. Each warp computes PV across ALL D=256 via ldmatrix.x4.trans (ZERO bank conflicts!) */
        if (warp_active) {
            const uint32_t pb0 = ((const uint32_t*)s_p[warp][gid])[tid4];
            const uint32_t pb1 = ((const uint32_t*)s_p[warp][gid])[tid4 + 4u];
            #pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                uint32_t ha0, ha1, ha2, ha3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&s_kv[ldm_v_row][dt * 16u + ldm_v_c8]);
                ldmatrix_x4_trans(ha0, ha1, ha2, ha3, addr);
                mma_m16n8k16_f16_f32(o0[dt], o1[dt], o2[dt], o3[dt], ha0, ha1, ha2, ha3, pb0, pb1);
            }
        }
        if (it + 1u < n_iters) __syncthreads();
    }

    /* 3. ZERO split-K merge! Stage normalized FP16 output in s_q[warp], then coalesced uint4 gate+store! */
    if (!q_valid) return;
    const float inv_la = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
    const float inv_lb = (l_b > 0.0f) ? (1.0f / l_b) : 0.0f;
    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    __half* so_a = (__half*)s_q[warp][qha];
    __half* so_b = (__half*)s_q[warp][qhb];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        const uint32_t d0 = dt * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        so_a[d0] = __float2half_rn(fminf(fmaxf(o0[dt] * inv_la, -65500.0f), 65500.0f));
        so_b[d0] = __float2half_rn(fminf(fmaxf(o1[dt] * inv_lb, -65500.0f), 65500.0f));
        so_a[d1] = __float2half_rn(fminf(fmaxf(o2[dt] * inv_la, -65500.0f), 65500.0f));
        so_b[d1] = __float2half_rn(fminf(fmaxf(o3[dt] * inv_lb, -65500.0f), 65500.0f));
    }
    __syncwarp();

    /* Coalesced 128-bit uint4 gate read + sigmoid + uint4 FP16 output store (32 lanes x 8 halfs = 256!) */
    for (uint32_t qh = 0u; qh < G; ++qh) {
        const uint64_t base = ((uint64_t)q_t * H + h_base + qh) * D + lane * 8u;
        const uint4 ov = *(const uint4*)((const __half*)s_q[warp][qh] + lane * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * dev_sigmoid(gf.x), of.y * dev_sigmoid(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

/* ============================================================================
 * Zero-Barrier 4-Warp Split-K ldmatrix Sparse Flash-QSA Prefill Kernel (D=256, G=8, FP16 Q/Gate/Out!)
 * - Dedicated to sparse tokens (pos >= (k_blocks + 1) * 4 - 1): reads 4 block IDs directly from sel_blocks!
 * - ZERO __syncthreads() in key loop! 4 independent warps stride 16 blocks (64 keys) per iter!
 * - 128-bit uint4 K & V loads into s_kv[warp][16][72] (stride 72 halfs = 16B aligned, 0-way ldmatrix conflicts!)
 * - Hardware ldmatrix.x4 (QK^T, zero shuffles!) + ldmatrix.x4.trans (PV, replaces 128 scalar SMEM loads!)
 * - Coalesced 128-bit uint4 gate read + uint4 FP16 output store!
 * Grid = (Hkv, T_sparse), Block = 128 (4 warps), SMEM = 15.3 KiB, ZERO spills!
 * ============================================================================ */
template <bool KV_FP8 = false>
static __global__ void __launch_bounds__(128, 3) qsa_attention_prefill_sparse_f16_d256_g8_kernel(
    __half* __restrict__ out_f16,
    const __half* __restrict__ q_f16,
    const __half* __restrict__ gate_f16,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv,
    uint32_t pos0, uint32_t t_off,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    const uint32_t kh  = blockIdx.x;
    const uint32_t t   = t_off + blockIdx.y;
    const uint32_t pos = pos0 + t;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    __shared__ alignas(16) uint32_t s_q[G][132];        /* 4.22 KiB (also reused for coalesced output!) */
    __shared__ alignas(16) __half   s_p[4][G][16];      /* 1.02 KiB */
    __shared__ uint32_t s_p_idx[4][16];                 /* 0.26 KiB */
    __shared__ float    s_k_sc[4][16];                  /* 0.26 KiB */
    __shared__ float    s_v_sc[4][16];                  /* 0.26 KiB */
    __shared__ union {
        alignas(16) __half s_kv[4][16][72];             /* 9.22 KiB (16B aligned, 0-way ldmatrix conflicts!) */
        float              s_merge[4][4][32][4];        /* 8.19 KiB */
    } smem;
    __shared__ float s_wm[4][G], s_wl[4][G], s_wsc[4][G], s_invl[G];

    /* 1. Cooperatively load 8 pre-scaled FP16 Q heads via 128-bit uint4 (2 uint4/thread!) */
    const uint32_t h_base = kh * G;
    for (uint32_t idx = tid; idx < G * 32u; idx += 128u) {
        const uint32_t qh = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const uint4 qv = *(const uint4*)(q_f16 + ((uint64_t)t * H + h_base + qh) * D + c8 * 8u);
        uint32_t* dst = &s_q[qh][c8 * 4u];
        dst[0] = qv.x; dst[1] = qv.y; dst[2] = qv.z; dst[3] = qv.w;
    }
    __syncthreads();

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    const int32_t* my_blks = sel_blocks + (uint64_t)t * k_blocks;
    const uint32_t n_blk_total = k_blocks + ((((pos + 1u) & 3u) != 0u) ? 1u : 0u);
    const uint32_t tail_blk = pos >> 2;

    const uint32_t ldm_k_row = lane & 15u;
    const uint32_t ldm_k_c8  = (lane >> 4) * 8u;
    const uint32_t ldm_v_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_v_c8  = ((lane >> 3) & 1u) * 8u;

    /* 2. ZERO-__syncthreads() warp-independent sparse block loop (4 warps x 4 blocks = 64 keys/iter!) */
    for (uint32_t b0 = warp * 4u; b0 < n_blk_total; b0 += 16u) {
        uint32_t blk_id = 0u;
        if (lane < 4u) {
            const uint32_t bi = b0 + lane;
            if (bi < k_blocks)         blk_id = (uint32_t)my_blks[bi];
            else if (bi < n_blk_total) blk_id = tail_blk;
        }
        const uint32_t blk_bcast = __shfl_sync(0xffffffffu, blk_id, (int)(lane >> 2));
        if (lane < 16u) {
            const uint32_t bi = b0 + (lane >> 2);
            const uint32_t p  = (blk_bcast << 2) + (lane & 3u);
            const bool     ok = (bi < n_blk_total) && (p <= pos);
            const uint32_t pp = ok ? kv_phys_pos(page_table, p) : 0u;
            s_p_idx[warp][lane] = ok ? (pp | 0x80000000u) : 0u;
            if constexpr (KV_FP8) {
                s_k_sc[warp][lane] = ok ? k_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
                s_v_sc[warp][lane] = ok ? v_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
            }
        }
        __syncwarp();

        const uint32_t vp0 = s_p_idx[warp][gid];
        const uint32_t vp1 = s_p_idx[warp][gid + 8u];
        const bool ok0 = (vp0 & 0x80000000u) != 0u;
        const bool ok1 = (vp1 & 0x80000000u) != 0u;
        const uint64_t slot0 = (uint64_t)(vp0 & 0x7fffffffu) * Hkv + kh;
        const uint64_t slot1 = (uint64_t)(vp1 & 0x7fffffffu) * Hkv + kh;

        /* 2a. QK^T via 128-bit uint4 K loads -> s_kv[warp][16][72] -> ldmatrix.x4 (ZERO shuffles!) */
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        #pragma unroll
        for (uint32_t cg = 0u; cg < 4u; ++cg) {
            const uint32_t d_chunk = cg * 64u;
            uint32_t* d0p = (uint32_t*)&smem.s_kv[warp][gid][tid4 * 16u];
            uint32_t* d1p = (uint32_t*)&smem.s_kv[warp][gid + 8u][tid4 * 16u];
            if constexpr (KV_FP8) {
                const uint4 k0 = ok0 ? *(const uint4*)((const uint8_t*)kc + slot0 * D + d_chunk + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 k1 = ok1 ? *(const uint4*)((const uint8_t*)kc + slot1 * D + d_chunk + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                auto cvt_raw = [](uint32_t w, uint32_t* dst) {
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                    dst[0] = *(const uint32_t*)&h0;
                    dst[1] = *(const uint32_t*)&h1;
                };
                cvt_raw(k0.x, d0p + 0u); cvt_raw(k0.y, d0p + 2u);
                cvt_raw(k0.z, d0p + 4u); cvt_raw(k0.w, d0p + 6u);
                cvt_raw(k1.x, d1p + 0u); cvt_raw(k1.y, d1p + 2u);
                cvt_raw(k1.z, d1p + 4u); cvt_raw(k1.w, d1p + 6u);
            } else {
                const uint4* kp0 = (const uint4*)((const __half*)kc + slot0 * D + d_chunk + tid4 * 16u);
                const uint4* kp1 = (const uint4*)((const __half*)kc + slot1 * D + d_chunk + tid4 * 16u);
                *(uint4*)(d0p + 0u) = ok0 ? kp0[0] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d0p + 4u) = ok0 ? kp0[1] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d1p + 0u) = ok1 ? kp1[0] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d1p + 4u) = ok1 ? kp1[1] : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t kl = 0u; kl < 4u; ++kl) {
                uint32_t a0, a1, a2, a3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][ldm_k_row][kl * 16u + ldm_k_c8]);
                ldmatrix_x4(a0, a1, a2, a3, addr);
                const uint32_t qk = (cg * 4u + kl) * 8u;
                const uint32_t b0 = s_q[gid][qk + tid4];
                const uint32_t b1 = s_q[gid][qk + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            __syncwarp();
        }
        if constexpr (KV_FP8) {
            const float ksc0 = s_k_sc[warp][gid];
            const float ksc1 = s_k_sc[warp][gid + 8u];
            sd0 = ok0 ? (sd0 * ksc0) : -3e38f;
            sd1 = ok0 ? (sd1 * ksc0) : -3e38f;
            sd2 = ok1 ? (sd2 * ksc1) : -3e38f;
            sd3 = ok1 ? (sd3 * ksc1) : -3e38f;
        } else {
            if (!ok0) { sd0 = -3e38f; sd1 = -3e38f; }
            if (!ok1) { sd2 = -3e38f; sd3 = -3e38f; }
        }

        /* 2b. Warp-parallel online softmax across all 32 lanes */
        float ma = fmaxf(sd0, sd2);
        float mb = fmaxf(sd1, sd3);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
        const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
        const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
        const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
        const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
        float la_add = p0 + p2;
        float lb_add = p1 + p3;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        s_p[warp][tid4 * 2u + 0u][gid]      = __float2half_rn(p0);
        s_p[warp][tid4 * 2u + 1u][gid]      = __float2half_rn(p1);
        s_p[warp][tid4 * 2u + 0u][gid + 8u] = __float2half_rn(p2);
        s_p[warp][tid4 * 2u + 1u][gid + 8u] = __float2half_rn(p3);
        __syncwarp();

        const uint32_t pb0 = ((const uint32_t*)s_p[warp][gid])[tid4];
        const uint32_t pb1 = ((const uint32_t*)s_p[warp][gid])[tid4 + 4u];

        /* 2c. Tensor-Core PV via uint4 V loads -> s_kv[warp][16][72] -> ldmatrix.x4.trans! */
        const __half2 vsc0 = KV_FP8 ? __float2half2_rn(ok0 ? s_v_sc[warp][gid]      : 0.0f) : __float2half2_rn(1.0f);
        const __half2 vsc1 = KV_FP8 ? __float2half2_rn(ok1 ? s_v_sc[warp][gid + 8u] : 0.0f) : __float2half2_rn(1.0f);

        #pragma unroll
        for (uint32_t cg = 0u; cg < 4u; ++cg) {
            const uint32_t d_chunk = cg * 64u;
            uint32_t* d0p = (uint32_t*)&smem.s_kv[warp][gid][tid4 * 16u];
            uint32_t* d1p = (uint32_t*)&smem.s_kv[warp][gid + 8u][tid4 * 16u];
            if constexpr (KV_FP8) {
                const uint4 v0 = ok0 ? *(const uint4*)((const uint8_t*)vc + slot0 * D + d_chunk + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v1 = ok1 ? *(const uint4*)((const uint8_t*)vc + slot1 * D + d_chunk + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
                auto cvt_v = [](uint32_t w, __half2 sc, uint32_t* dst) {
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                    const __half2 m0 = __hmul2(*(__half2*)&h0, sc);
                    const __half2 m1 = __hmul2(*(__half2*)&h1, sc);
                    dst[0] = *(const uint32_t*)&m0;
                    dst[1] = *(const uint32_t*)&m1;
                };
                cvt_v(v0.x, vsc0, d0p + 0u); cvt_v(v0.y, vsc0, d0p + 2u);
                cvt_v(v0.z, vsc0, d0p + 4u); cvt_v(v0.w, vsc0, d0p + 6u);
                cvt_v(v1.x, vsc1, d1p + 0u); cvt_v(v1.y, vsc1, d1p + 2u);
                cvt_v(v1.z, vsc1, d1p + 4u); cvt_v(v1.w, vsc1, d1p + 6u);
            } else {
                const uint4* vp0 = (const uint4*)((const __half*)vc + slot0 * D + d_chunk + tid4 * 16u);
                const uint4* vp1 = (const uint4*)((const __half*)vc + slot1 * D + d_chunk + tid4 * 16u);
                *(uint4*)(d0p + 0u) = ok0 ? vp0[0] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d0p + 4u) = ok0 ? vp0[1] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d1p + 0u) = ok1 ? vp1[0] : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(d1p + 4u) = ok1 ? vp1[1] : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t dl = 0u; dl < 4u; ++dl) {
                const uint32_t dt = cg * 4u + dl;
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
                uint32_t ha0, ha1, ha2, ha3;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&smem.s_kv[warp][ldm_v_row][dl * 16u + ldm_v_c8]);
                ldmatrix_x4_trans(ha0, ha1, ha2, ha3, addr);
                mma_m16n8k16_f16_f32(o0[dt], o1[dt], o2[dt], o3[dt], ha0, ha1, ha2, ha3, pb0, pb1);
            }
            __syncwarp();
        }
    }

    /* 3. Final 4-warp FlashAttention split-K merge -> s_q[G] -> coalesced uint4 gate + FP16 store! */
    if (gid == 0u) {
        s_wm[warp][tid4 * 2u + 0u] = m_a;
        s_wm[warp][tid4 * 2u + 1u] = m_b;
        s_wl[warp][tid4 * 2u + 0u] = l_a;
        s_wl[warp][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < G) {
        const uint32_t qh = tid;
        float mg = -3e38f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_wl[w][qh] > 0.0f) mg = fmaxf(mg, s_wm[w][qh]);
        }
        float lg = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            const float sc = (s_wl[w][qh] > 0.0f) ? expf(s_wm[w][qh] - mg) : 0.0f;
            s_wsc[w][qh] = sc;
            lg += s_wl[w][qh] * sc;
        }
        s_invl[qh] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    const float wsca = s_wsc[warp][qha];
    const float wscb = s_wsc[warp][qhb];
    const float inv_la = s_invl[qha];
    const float inv_lb = s_invl[qhb];
    __half* so_a = (__half*)s_q[qha];
    __half* so_b = (__half*)s_q[qhb];

    #pragma unroll
    for (uint32_t cg = 0u; cg < 4u; ++cg) {
        #pragma unroll
        for (uint32_t dl = 0u; dl < 4u; ++dl) {
            const uint32_t dt = cg * 4u + dl;
            smem.s_merge[warp][dl][lane][0] = o0[dt] * wsca;
            smem.s_merge[warp][dl][lane][1] = o1[dt] * wscb;
            smem.s_merge[warp][dl][lane][2] = o2[dt] * wsca;
            smem.s_merge[warp][dl][lane][3] = o3[dt] * wscb;
        }
        __syncthreads();

        const uint32_t d0 = (cg * 4u + warp) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const float r0 = smem.s_merge[0][warp][lane][0] + smem.s_merge[1][warp][lane][0]
                       + smem.s_merge[2][warp][lane][0] + smem.s_merge[3][warp][lane][0];
        const float r1 = smem.s_merge[0][warp][lane][1] + smem.s_merge[1][warp][lane][1]
                       + smem.s_merge[2][warp][lane][1] + smem.s_merge[3][warp][lane][1];
        const float r2 = smem.s_merge[0][warp][lane][2] + smem.s_merge[1][warp][lane][2]
                       + smem.s_merge[2][warp][lane][2] + smem.s_merge[3][warp][lane][2];
        const float r3 = smem.s_merge[0][warp][lane][3] + smem.s_merge[1][warp][lane][3]
                       + smem.s_merge[2][warp][lane][3] + smem.s_merge[3][warp][lane][3];
        so_a[d0] = __float2half_rn(fminf(fmaxf(r0 * inv_la, -65500.0f), 65500.0f));
        so_b[d0] = __float2half_rn(fminf(fmaxf(r1 * inv_lb, -65500.0f), 65500.0f));
        so_a[d1] = __float2half_rn(fminf(fmaxf(r2 * inv_la, -65500.0f), 65500.0f));
        so_b[d1] = __float2half_rn(fminf(fmaxf(r3 * inv_lb, -65500.0f), 65500.0f));
        __syncthreads();
    }

    /* Coalesced 128-bit uint4 gate read + sigmoid + uint4 FP16 store (2 uint4/thread!) */
    for (uint32_t idx = tid; idx < G * 32u; idx += 128u) {
        const uint32_t qh = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const uint64_t base = ((uint64_t)t * H + h_base + qh) * D + c8 * 8u;
        const uint4 ov = *(const uint4*)((const __half*)s_q[qh] + c8 * 8u);
        const uint4 gv = *(const uint4*)(gate_f16 + base);
        auto gate_pair = [](uint32_t ou, uint32_t gu) -> uint32_t {
            const float2 of = __half22float2(*(const __half2*)&ou);
            const float2 gf = __half22float2(*(const __half2*)&gu);
            return pack_f16x2_clamped(of.x * dev_sigmoid(gf.x), of.y * dev_sigmoid(gf.y));
        };
        *(uint4*)(out_f16 + base) = make_uint4(
            gate_pair(ov.x, gv.x), gate_pair(ov.y, gv.y),
            gate_pair(ov.z, gv.z), gate_pair(ov.w, gv.w));
    }
}

/* ============================================================================
 * Zero-Barrier Warp-Parallel GQA-8 FP16 Tensor-Core Prefill Attention for QSA (D=256, G=8)
 * - 4 warps split keys in stride-64 (16 keys/warp/iter) -> ZERO __syncthreads() in key loop!
 * - Register-only K streaming via coalesced loads + warp shuffle (ZERO s_k SMEM!)
 * - All-32-lane warp-parallel online softmax in registers (4 expf/lane vs 16 serial!)
 * - Hardware __hmul2 FP8->FP16 V scaling + 128-bit uint4 V loads!
 * Grid = (Hkv, T), Block = 128 (4 warps), SMEM = 15.1 KiB.
 * ============================================================================ */
template <bool KV_FP8 = false>
static __global__ void __launch_bounds__(128) qsa_attention_prefill_tc_d256_g8_kernel(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t pos0,
    uint32_t sel_stride, float scale,
    const int32_t* __restrict__ page_table = nullptr)
{
    constexpr uint32_t D = 256u;
    constexpr uint32_t G = 8u;
    const uint32_t kh   = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t pos  = pos0 + t;
    const bool sparse   = (is_sparse[t] != 0u);
    const uint32_t n    = sparse ? n_sel[t] : (pos + 1u);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    __shared__ uint32_t s_q[G][132];          /* 4.22 KiB */
    __shared__ __half   s_p[4][G][16];        /* 1.02 KiB */
    __shared__ uint32_t s_p_idx[4][16];       /* 0.26 KiB */
    __shared__ float    s_k_sc[4][16];        /* 0.26 KiB */
    __shared__ float    s_v_sc[4][16];        /* 0.26 KiB */
    __shared__ union {
        uint32_t s_v[4][16][34];              /* 8.70 KiB: [warp][16 keys][32 half2 + 2 pad] */
        float    s_merge[4][4][32][4];        /* 8.19 KiB: [warp][4 dt_loc][32 lanes][4 outs] */
    } smem;
    __shared__ float    s_wm[4][G], s_wl[4][G], s_wsc[4][G], s_invl[G];

    /* 1. Cooperatively load 8 Q heads (scaled by 1/sqrt(256)) into s_q[0..7][0..127] as FP16x2 */
    const uint32_t h_base = kh * G;
    for (uint32_t idx = tid; idx < G * 64u; idx += 128u) {
        const uint32_t qh = idx >> 6;
        const uint32_t c4 = idx & 63u;
        const float4 qv = *(const float4*)(q + ((uint64_t)t * H + h_base + qh) * D + c4 * 4u);
        const __half2 h0 = __float22half2_rn(make_float2(qv.x * scale, qv.y * scale));
        const __half2 h1 = __float22half2_rn(make_float2(qv.z * scale, qv.w * scale));
        s_q[qh][c4 * 2u + 0u] = *(const uint32_t*)&h0;
        s_q[qh][c4 * 2u + 1u] = *(const uint32_t*)&h1;
    }
    __syncthreads();

    /* Each warp holds its OWN full D=256 accumulators (16 tiles x 4 floats) & online softmax (m, l) */
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
        o0[dt] = 0.0f; o1[dt] = 0.0f; o2[dt] = 0.0f; o3[dt] = 0.0f;
    }
    float m_a = -3e38f, m_b = -3e38f;
    float l_a = 0.0f,   l_b = 0.0f;

    /* 2. ZERO-__syncthreads() warp-independent key loop (stride 64 = 4 warps x 16 keys!) */
    for (uint32_t j0 = warp * 16u; j0 < n; j0 += 64u) {
        const uint32_t bk = min(16u, n - j0);
        if (lane < 16u) {
            uint32_t ok = 0u;
            uint32_t p  = 0u;
            if (lane < bk) {
                p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + j0 + lane] : (j0 + lane);
                ok = (p <= pos) ? 1u : 0u;
            }
            const uint32_t pp = ok ? kv_phys_pos(page_table, p) : 0u;
            s_p_idx[warp][lane] = ok ? (pp | 0x80000000u) : 0u;
            if constexpr (KV_FP8) {
                s_k_sc[warp][lane] = ok ? k_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
                s_v_sc[warp][lane] = ok ? v_scale[(uint64_t)pp * Hkv + kh] : 0.0f;
            }
        }
        __syncwarp();

        const uint32_t vp0 = s_p_idx[warp][gid];
        const uint32_t vp1 = s_p_idx[warp][gid + 8u];
        const bool ok0 = (vp0 & 0x80000000u) != 0u;
        const bool ok1 = (vp1 & 0x80000000u) != 0u;
        const uint64_t slot0 = (uint64_t)(vp0 & 0x7fffffffu) * Hkv + kh;
        const uint64_t slot1 = (uint64_t)(vp1 & 0x7fffffffu) * Hkv + kh;

        /* 2a. Register-only QK^T across ALL D=256 (ZERO s_k SMEM!) */
        float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
        if constexpr (KV_FP8) {
            const uint8_t* kp0 = (const uint8_t*)kc + slot0 * D;
            const uint8_t* kp1 = (const uint8_t*)kc + slot1 * D;
            const uint32_t src_lo = (gid << 2) | (tid4 >> 1);
            const uint32_t src_hi = (gid << 2) | ((tid4 >> 1) + 2u);
            #pragma unroll
            for (uint32_t ks = 0; ks < 16u; ++ks) {
                const uint32_t u0 = ok0 ? *(const uint32_t*)(kp0 + ks * 16u + tid4 * 4u) : 0u;
                const uint32_t u1 = ok1 ? *(const uint32_t*)(kp1 + ks * 16u + tid4 * 4u) : 0u;
                const uint32_t r0_lo = __shfl_sync(0xffffffffu, u0, src_lo);
                const uint32_t r0_hi = __shfl_sync(0xffffffffu, u0, src_hi);
                const uint32_t r1_lo = __shfl_sync(0xffffffffu, u1, src_lo);
                const uint32_t r1_hi = __shfl_sync(0xffffffffu, u1, src_hi);
                const uint16_t b0_lo = (tid4 & 1u) ? (uint16_t)(r0_lo >> 16) : (uint16_t)(r0_lo & 0xffffu);
                const uint16_t b0_hi = (tid4 & 1u) ? (uint16_t)(r0_hi >> 16) : (uint16_t)(r0_hi & 0xffffu);
                const uint16_t b1_lo = (tid4 & 1u) ? (uint16_t)(r1_lo >> 16) : (uint16_t)(r1_lo & 0xffffu);
                const uint16_t b1_hi = (tid4 & 1u) ? (uint16_t)(r1_hi >> 16) : (uint16_t)(r1_hi & 0xffffu);
                const __half2_raw ha0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b0_lo, __NV_E4M3);
                const __half2_raw ha1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b1_lo, __NV_E4M3);
                const __half2_raw ha2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b0_hi, __NV_E4M3);
                const __half2_raw ha3 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)b1_hi, __NV_E4M3);
                const uint32_t b0 = s_q[gid][ks * 8u + tid4];
                const uint32_t b1 = s_q[gid][ks * 8u + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3,
                                     *(const uint32_t*)&ha0, *(const uint32_t*)&ha1,
                                     *(const uint32_t*)&ha2, *(const uint32_t*)&ha3,
                                     b0, b1);
            }
            const float ksc0 = s_k_sc[warp][gid];
            const float ksc1 = s_k_sc[warp][gid + 8u];
            sd0 = ok0 ? (sd0 * ksc0) : -3e38f;
            sd1 = ok0 ? (sd1 * ksc0) : -3e38f;
            sd2 = ok1 ? (sd2 * ksc1) : -3e38f;
            sd3 = ok1 ? (sd3 * ksc1) : -3e38f;
        } else {
            const uint32_t* kp0 = (const uint32_t*)((const __half*)kc + slot0 * D);
            const uint32_t* kp1 = (const uint32_t*)((const __half*)kc + slot1 * D);
            const uint32_t src_lo = (gid << 2) | (tid4 >> 1);
            const uint32_t src_hi = (gid << 2) | ((tid4 >> 1) + 2u);
            #pragma unroll
            for (uint32_t ks = 0; ks < 16u; ++ks) {
                const uint2 u0 = ok0 ? *(const uint2*)(kp0 + ks * 8u + tid4 * 2u) : make_uint2(0u, 0u);
                const uint2 u1 = ok1 ? *(const uint2*)(kp1 + ks * 8u + tid4 * 2u) : make_uint2(0u, 0u);
                const uint32_t x0_lo = __shfl_sync(0xffffffffu, u0.x, src_lo);
                const uint32_t y0_lo = __shfl_sync(0xffffffffu, u0.y, src_lo);
                const uint32_t x0_hi = __shfl_sync(0xffffffffu, u0.x, src_hi);
                const uint32_t y0_hi = __shfl_sync(0xffffffffu, u0.y, src_hi);
                const uint32_t x1_lo = __shfl_sync(0xffffffffu, u1.x, src_lo);
                const uint32_t y1_lo = __shfl_sync(0xffffffffu, u1.y, src_lo);
                const uint32_t x1_hi = __shfl_sync(0xffffffffu, u1.x, src_hi);
                const uint32_t y1_hi = __shfl_sync(0xffffffffu, u1.y, src_hi);
                const uint32_t a0 = (tid4 & 1u) ? y0_lo : x0_lo;
                const uint32_t a1 = (tid4 & 1u) ? y1_lo : x1_lo;
                const uint32_t a2 = (tid4 & 1u) ? y0_hi : x0_hi;
                const uint32_t a3 = (tid4 & 1u) ? y1_hi : x1_hi;
                const uint32_t b0 = s_q[gid][ks * 8u + tid4];
                const uint32_t b1 = s_q[gid][ks * 8u + tid4 + 4u];
                mma_m16n8k16_f16_f32(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b0, b1);
            }
            if (!ok0) { sd0 = -3e38f; sd1 = -3e38f; }
            if (!ok1) { sd2 = -3e38f; sd3 = -3e38f; }
        }

        /* 2b. Warp-parallel online softmax across all 32 lanes (keeps tid4 fixed!) */
        float ma = fmaxf(sd0, sd2);
        float mb = fmaxf(sd1, sd3);
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, off));
            mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, off));
        }
        const float ma_new = fmaxf(m_a, ma);
        const float mb_new = fmaxf(m_b, mb);
        const float corr_a = (m_a > -2e38f) ? expf(m_a - ma_new) : 0.0f;
        const float corr_b = (m_b > -2e38f) ? expf(m_b - mb_new) : 0.0f;
        const float p0 = ok0 ? expf(sd0 - ma_new) : 0.0f;
        const float p1 = ok0 ? expf(sd1 - mb_new) : 0.0f;
        const float p2 = ok1 ? expf(sd2 - ma_new) : 0.0f;
        const float p3 = ok1 ? expf(sd3 - mb_new) : 0.0f;
        float la_add = p0 + p2;
        float lb_add = p1 + p3;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            la_add += __shfl_xor_sync(0xffffffffu, la_add, off);
            lb_add += __shfl_xor_sync(0xffffffffu, lb_add, off);
        }
        m_a = ma_new; m_b = mb_new;
        l_a = l_a * corr_a + la_add;
        l_b = l_b * corr_b + lb_add;

        s_p[warp][tid4 * 2u + 0u][gid]      = __float2half_rn(p0);
        s_p[warp][tid4 * 2u + 1u][gid]      = __float2half_rn(p1);
        s_p[warp][tid4 * 2u + 0u][gid + 8u] = __float2half_rn(p2);
        s_p[warp][tid4 * 2u + 1u][gid + 8u] = __float2half_rn(p3);
        __syncwarp();

        const uint32_t pb0 = ((const uint32_t*)s_p[warp][gid])[tid4];
        const uint32_t pb1 = ((const uint32_t*)s_p[warp][gid])[tid4 + 4u];

        /* 2c. Tensor-Core PV in 4 x 64-dim chunks (128-bit uint4 V loads + __hmul2 scaling!) */
        const __half2 vsc0 = KV_FP8 ? __float2half2_rn(ok0 ? s_v_sc[warp][gid] : 0.0f)      : __float2half2_rn(1.0f);
        const __half2 vsc1 = KV_FP8 ? __float2half2_rn(ok1 ? s_v_sc[warp][gid + 8u] : 0.0f) : __float2half2_rn(1.0f);
        const __half* sv_h = (const __half*)smem.s_v[warp];
        constexpr uint32_t sv_stride = 68u; /* 34 uint32_t = 68 halfs */

        #pragma unroll
        for (uint32_t cg = 0; cg < 4u; ++cg) {
            const uint32_t d_chunk = cg * 64u;
            if constexpr (KV_FP8) {
                const uint4 v0 = ok0 ? *(const uint4*)((const uint8_t*)vc + slot0 * D + d_chunk + tid4 * 16u) : make_uint4(0,0,0,0);
                const uint4 v1 = ok1 ? *(const uint4*)((const uint8_t*)vc + slot1 * D + d_chunk + tid4 * 16u) : make_uint4(0,0,0,0);
                auto cvt_v = [](uint32_t w, __half2 sc, uint32_t* dst) {
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16),      __NV_E4M3);
                    const __half2 m0 = __hmul2(*(__half2*)&h0, sc);
                    const __half2 m1 = __hmul2(*(__half2*)&h1, sc);
                    dst[0] = *(const uint32_t*)&m0;
                    dst[1] = *(const uint32_t*)&m1;
                };
                uint32_t* d0p = smem.s_v[warp][gid]      + tid4 * 8u;
                uint32_t* d1p = smem.s_v[warp][gid + 8u] + tid4 * 8u;
                cvt_v(v0.x, vsc0, d0p + 0u); cvt_v(v0.y, vsc0, d0p + 2u);
                cvt_v(v0.z, vsc0, d0p + 4u); cvt_v(v0.w, vsc0, d0p + 6u);
                cvt_v(v1.x, vsc1, d1p + 0u); cvt_v(v1.y, vsc1, d1p + 2u);
                cvt_v(v1.z, vsc1, d1p + 4u); cvt_v(v1.w, vsc1, d1p + 6u);
            } else {
                const uint4* vp0 = (const uint4*)((const __half*)vc + slot0 * D + d_chunk + tid4 * 16u);
                const uint4* vp1 = (const uint4*)((const __half*)vc + slot1 * D + d_chunk + tid4 * 16u);
                const uint4 a0v = ok0 ? vp0[0] : make_uint4(0,0,0,0);
                const uint4 a1v = ok0 ? vp0[1] : make_uint4(0,0,0,0);
                const uint4 b0v = ok1 ? vp1[0] : make_uint4(0,0,0,0);
                const uint4 b1v = ok1 ? vp1[1] : make_uint4(0,0,0,0);
                uint32_t* d0p = smem.s_v[warp][gid]      + tid4 * 8u;
                uint32_t* d1p = smem.s_v[warp][gid + 8u] + tid4 * 8u;
                d0p[0] = a0v.x; d0p[1] = a0v.y; d0p[2] = a0v.z; d0p[3] = a0v.w;
                d0p[4] = a1v.x; d0p[5] = a1v.y; d0p[6] = a1v.z; d0p[7] = a1v.w;
                d1p[0] = b0v.x; d1p[1] = b0v.y; d1p[2] = b0v.z; d1p[3] = b0v.w;
                d1p[4] = b1v.x; d1p[5] = b1v.y; d1p[6] = b1v.z; d1p[7] = b1v.w;
            }
            __syncwarp();

            #pragma unroll
            for (uint32_t dl = 0; dl < 4u; ++dl) {
                const uint32_t dt = cg * 4u + dl;
                o0[dt] *= corr_a; o1[dt] *= corr_b; o2[dt] *= corr_a; o3[dt] *= corr_b;
                const uint32_t d0 = dl * 16u + gid;
                const uint32_t d1 = d0 + 8u;
                const uint32_t k0 = tid4 * 2u;
                const uint32_t k8 = k0 + 8u;
                const __half2 ha0 = make_half2(sv_h[(k0 + 0u) * sv_stride + d0], sv_h[(k0 + 1u) * sv_stride + d0]);
                const __half2 ha1 = make_half2(sv_h[(k0 + 0u) * sv_stride + d1], sv_h[(k0 + 1u) * sv_stride + d1]);
                const __half2 ha2 = make_half2(sv_h[(k8 + 0u) * sv_stride + d0], sv_h[(k8 + 1u) * sv_stride + d0]);
                const __half2 ha3 = make_half2(sv_h[(k8 + 0u) * sv_stride + d1], sv_h[(k8 + 1u) * sv_stride + d1]);
                mma_m16n8k16_f16_f32(o0[dt], o1[dt], o2[dt], o3[dt],
                                     *(const uint32_t*)&ha0, *(const uint32_t*)&ha1,
                                     *(const uint32_t*)&ha2, *(const uint32_t*)&ha3,
                                     pb0, pb1);
            }
            __syncwarp();
        }
    }

    /* 3. Final 4-warp FlashAttention split-K merge + output sigmoid gate */
    if (gid == 0u) {
        s_wm[warp][tid4 * 2u + 0u] = m_a;
        s_wm[warp][tid4 * 2u + 1u] = m_b;
        s_wl[warp][tid4 * 2u + 0u] = l_a;
        s_wl[warp][tid4 * 2u + 1u] = l_b;
    }
    __syncthreads();

    if (tid < G) {
        const uint32_t qh = tid;
        float mg = -3e38f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            if (s_wl[w][qh] > 0.0f) mg = fmaxf(mg, s_wm[w][qh]);
        }
        float lg = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            const float sc = (s_wl[w][qh] > 0.0f) ? expf(s_wm[w][qh] - mg) : 0.0f;
            s_wsc[w][qh] = sc;
            lg += s_wl[w][qh] * sc;
        }
        s_invl[qh] = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();

    const uint32_t qha = tid4 * 2u + 0u;
    const uint32_t qhb = tid4 * 2u + 1u;
    const float wsca = s_wsc[warp][qha];
    const float wscb = s_wsc[warp][qhb];
    const float inv_la = s_invl[qha];
    const float inv_lb = s_invl[qhb];
    const uint64_t base_a = ((uint64_t)t * H + h_base + qha) * D;
    const uint64_t base_b = ((uint64_t)t * H + h_base + qhb) * D;

    #pragma unroll
    for (uint32_t cg = 0; cg < 4u; ++cg) {
        #pragma unroll
        for (uint32_t dl = 0; dl < 4u; ++dl) {
            const uint32_t dt = cg * 4u + dl;
            smem.s_merge[warp][dl][lane][0] = o0[dt] * wsca;
            smem.s_merge[warp][dl][lane][1] = o1[dt] * wscb;
            smem.s_merge[warp][dl][lane][2] = o2[dt] * wsca;
            smem.s_merge[warp][dl][lane][3] = o3[dt] * wscb;
        }
        __syncthreads();

        /* Warp `warp` reduces & writes `dl = warp` (all 4 warps active in parallel!) */
        const uint32_t d0 = (cg * 4u + warp) * 16u + gid;
        const uint32_t d1 = d0 + 8u;
        const float r0 = smem.s_merge[0][warp][lane][0] + smem.s_merge[1][warp][lane][0]
                       + smem.s_merge[2][warp][lane][0] + smem.s_merge[3][warp][lane][0];
        const float r1 = smem.s_merge[0][warp][lane][1] + smem.s_merge[1][warp][lane][1]
                       + smem.s_merge[2][warp][lane][1] + smem.s_merge[3][warp][lane][1];
        const float r2 = smem.s_merge[0][warp][lane][2] + smem.s_merge[1][warp][lane][2]
                       + smem.s_merge[2][warp][lane][2] + smem.s_merge[3][warp][lane][2];
        const float r3 = smem.s_merge[0][warp][lane][3] + smem.s_merge[1][warp][lane][3]
                       + smem.s_merge[2][warp][lane][3] + smem.s_merge[3][warp][lane][3];
        out[base_a + d0] = (r0 * inv_la) * dev_sigmoid(gate[base_a + d0]);
        out[base_b + d0] = (r1 * inv_lb) * dev_sigmoid(gate[base_b + d0]);
        out[base_a + d1] = (r2 * inv_la) * dev_sigmoid(gate[base_a + d1]);
        out[base_b + d1] = (r3 * inv_lb) * dev_sigmoid(gate[base_b + d1]);
        __syncthreads();
    }
}

template <uint32_t D, bool KV_FP8 = false>
__global__ void qsa_attention_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t pos0, const DecodeControl* __restrict__ ctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t h     = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t     = blockIdx.y;
    const uint32_t split = blockIdx.z;
    if (h >= H) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kh   = h / (H / Hkv);
    const uint32_t pos  = (ctrl ? ctrl->pos : pos0) + t;
    const bool sparse   = (is_sparse[t] != 0u);
    const uint32_t n    = sparse ? n_sel[t] : (pos + 1u);
    const uint32_t per  = (n + splits - 1u) / splits;
    const uint32_t j0   = split * per;
    const uint32_t j1   = min(n, j0 + per);

    if constexpr (KV_FP8 && D == 256u) {
        /* Vectorized 64-bit uint2 FP8 decode path: 8 contiguous dims/lane = 1 load/token for K and V! */
        const uint32_t d0 = lane * 8u;
        const float* q_ptr = q + ((uint64_t)t * H + h) * 256ull + d0;
        const float4 qa = *(const float4*)(q_ptr + 0u);
        const float4 qb = *(const float4*)(q_ptr + 4u);
        const float4 q0 = make_float4(qa.x * scale, qa.y * scale, qa.z * scale, qa.w * scale);
        const float4 q1 = make_float4(qb.x * scale, qb.y * scale, qb.z * scale, qb.w * scale);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float m = -3e38f;
        float denom = 0.0f;

        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + j] : j;
            if (p > pos) continue;
            const uint32_t pp = kv_phys_pos(page_table, p);
            const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
            const uint2 k8 = *(const uint2*)((const uint8_t*)kc + head_slot * 256ull + d0);
            const float sc = warp_sum(fp8_quad_dot(k8.x, q0) + fp8_quad_dot(k8.y, q1)) * k_scale[head_slot];
            const float nm = fmaxf(m, sc);
            const float corr = expf(m - nm);
            const float w = expf(sc - nm);
            denom = denom * corr + w;
            const uint2 v8 = *(const uint2*)((const uint8_t*)vc + head_slot * 256ull + d0);
            const float wv = w * v_scale[head_slot];
            const float4 va = e4m3x4_to_f32x4(v8.x);
            const float4 vb = e4m3x4_to_f32x4(v8.y);
            a0 = fmaf(a0, corr, wv * va.x); a1 = fmaf(a1, corr, wv * va.y);
            a2 = fmaf(a2, corr, wv * va.z); a3 = fmaf(a3, corr, wv * va.w);
            a4 = fmaf(a4, corr, wv * vb.x); a5 = fmaf(a5, corr, wv * vb.y);
            a6 = fmaf(a6, corr, wv * vb.z); a7 = fmaf(a7, corr, wv * vb.w);
            m = nm;
        }

        if (splits == 1u) {
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            const uint64_t base = ((uint64_t)t * H + h) * 256ull + d0;
            const float4 g0 = *(const float4*)(gate + base + 0u);
            const float4 g1 = *(const float4*)(gate + base + 4u);
            *(float4*)(out + base + 0u) = make_float4(a0 * inv_d * dev_sigmoid(g0.x), a1 * inv_d * dev_sigmoid(g0.y),
                                                      a2 * inv_d * dev_sigmoid(g0.z), a3 * inv_d * dev_sigmoid(g0.w));
            *(float4*)(out + base + 4u) = make_float4(a4 * inv_d * dev_sigmoid(g1.x), a5 * inv_d * dev_sigmoid(g1.y),
                                                      a6 * inv_d * dev_sigmoid(g1.z), a7 * inv_d * dev_sigmoid(g1.w));
        } else {
            float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (256u + 2u);
            if (lane == 0u) { dst[0] = m; dst[1] = denom; }
            dst[2u + d0 + 0u] = a0; dst[2u + d0 + 1u] = a1; dst[2u + d0 + 2u] = a2; dst[2u + d0 + 3u] = a3;
            dst[2u + d0 + 4u] = a4; dst[2u + d0 + 5u] = a5; dst[2u + d0 + 6u] = a6; dst[2u + d0 + 7u] = a7;
        }
        return;
    }

    constexpr uint32_t npt = D >> 5;
    float qv[npt];
    float acc[npt];
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        qv[i] = q[((uint64_t)t * H + h) * D + lane + 32u * i] * scale;
        acc[i] = 0.0f;
    }

    float m = -3e38f;
    float denom = 0.0f;
    for (uint32_t j = j0; j < j1; ++j) {
        const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + j] : j;
        if (p > pos) continue;
        const uint32_t pp = kv_phys_pos(page_table, p);
        const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
        float sc = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const float kv = KV_FP8 ? e4m3_to_f32(((const uint8_t*)kc)[head_slot * D + lane + 32u * i])
                                    : __half2float(((const __half*)kc)[head_slot * D + lane + 32u * i]);
            sc += qv[i] * kv;
        }
        sc = warp_sum(sc);
        if constexpr (KV_FP8) sc *= k_scale[head_slot];
        const float nm = fmaxf(m, sc);
        const float corr = expf(m - nm);
        const float w = expf(sc - nm);
        denom = denom * corr + w;
        const float wv = KV_FP8 ? (w * v_scale[head_slot]) : w;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const float vv = KV_FP8 ? e4m3_to_f32(((const uint8_t*)vc)[head_slot * D + lane + 32u * i])
                                    : __half2float(((const __half*)vc)[head_slot * D + lane + 32u * i]);
            acc[i] = acc[i] * corr + wv * vv;
        }
        m = nm;
    }

    if (splits == 1u) {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint64_t idx = ((uint64_t)t * H + h) * D + lane + 32u * i;
            out[idx] = (denom > 0.0f ? (acc[i] / denom) : 0.0f) * dev_sigmoid(gate[idx]);
        }
    } else {
        float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (D + 2u);
        if (lane == 0u) {
            dst[0] = m;
            dst[1] = denom;
        }
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            dst[2u + lane + 32u * i] = acc[i];
        }
    }
}

static __global__ void qsa_attn_merge_kernel(
    float* __restrict__ out,
    const float* __restrict__ partial,
    const float* __restrict__ gate,
    uint32_t H, uint32_t D, uint32_t splits)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (d >= D) return;
    const float* p = partial + ((uint64_t)t * H + h) * splits * (D + 2u);
    float m = -3e38f;
    for (uint32_t s = 0; s < splits; ++s) {
        if (p[s * (D + 2u) + 1u] > 0.0f) {
            m = fmaxf(m, p[s * (D + 2u)]);
        }
    }
    float denom = 0.0f, acc = 0.0f;
    for (uint32_t s = 0; s < splits; ++s) {
        const float* row = p + s * (D + 2u);
        const float w = row[1] > 0.0f ? expf(row[0] - m) : 0.0f;
        denom += row[1] * w;
        acc   += row[2u + d] * w;
    }
    const uint64_t idx = ((uint64_t)t * H + h) * D + d;
    out[idx] = (denom > 0.0f ? (acc / denom) : 0.0f) * dev_sigmoid(gate[idx]);
}

/* Multi-session QSA prep (independent pos[b] and per-session KV/ik cache slices!) */
template <bool KV_FP8 = false>
static __global__ void qsa_attn_prep_batch_decode_kernel(
    float* __restrict__ qout,
    float* __restrict__ gate,
    void* __restrict__ kc_all,
    void* __restrict__ vc_all,
    float* __restrict__ k_scale_all,
    float* __restrict__ v_scale_all,
    float* __restrict__ iqout,
    float* __restrict__ ikc_all,
    const float* __restrict__ qg,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    const BatchDecodeControl* __restrict__ bctrl,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems, uint64_t ik_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u)
{
    const uint32_t slot = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t sess = bctrl->slot_ids[b];
    const uint32_t pos  = bctrl->pos[b];
    const uint32_t lane = threadIdx.x;
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    __shared__ float row[256];

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)b * iqk_stride + Hi * Di;
        float* ikc = ikc_all + (uint64_t)sess * ik_stride_elems;
        const uint32_t ring_pos = pos & ik_ring_mask;
        for (uint32_t i = lane; i < Di; i += 32u) {
            ikc[(uint64_t)ring_pos * Di + i] = ik[i];
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h   = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));
    const uint32_t dim = (isq || isk) ? D : Di;
    const float* src = isq ? (qg + ((uint64_t)b * H + h) * 2u * D)
                     : isk ? (kp + ((uint64_t)b * Hkv + h) * D)
                           : (iqk + (uint64_t)b * iqk_stride + h * Di);
    const float* gamma = isq ? gq : (isk ? gk : giq);

    float ss = 0.0f;
    for (uint32_t i = lane; i < dim; i += 32u) {
        const float v = src[i];
        ss += v * v;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)dim + eps);
    for (uint32_t i = lane; i < dim; i += 32u) {
        row[i] = src[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, pos, rp);
    if (isk && KV_FP8) {
        const float* v_src = vp + ((uint64_t)b * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const int32_t* pt = page_tables ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
        const uint32_t phys_pos = kv_phys_pos(pt, pos);
        const uint64_t head_slot = (uint64_t)phys_pos * Hkv + h;
        float* k_scale = pt ? k_scale_all : (k_scale_all + (uint64_t)sess * kvs_stride_elems);
        float* v_scale = pt ? v_scale_all : (v_scale_all + (uint64_t)sess * kvs_stride_elems);
        if (lane == 0u) {
            k_scale[head_slot] = sc_k;
            v_scale[head_slot] = sc_v;
        }
        uint8_t* kc8 = (pt ? (uint8_t*)kc_all : ((uint8_t*)kc_all + (uint64_t)sess * kv_stride_bytes)) + head_slot * D;
        uint8_t* vc8 = (pt ? (uint8_t*)vc_all : ((uint8_t*)vc_all + (uint64_t)sess * kv_stride_bytes)) + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    const int32_t* pt = (isk && page_tables) ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
    const uint32_t phys_pos = isk ? kv_phys_pos(pt, pos) : pos;
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isq) {
            qout[((uint64_t)b * H + h) * D + i] = row[i];
            gate[((uint64_t)b * H + h) * D + i] = src[D + i];
        } else if (isk) {
            __half* kc16 = pt ? (__half*)kc_all : (__half*)((uint8_t*)kc_all + (uint64_t)sess * kv_stride_bytes);
            __half* vc16 = pt ? (__half*)vc_all : (__half*)((uint8_t*)vc_all + (uint64_t)sess * kv_stride_bytes);
            kc16[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            vc16[((uint64_t)phys_pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)b * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)b * Hi + h) * Di + i] = row[i];
        }
    }
}

/* Multi-session QSA block-key updater (1 warp per session b = blockIdx.x) */
template <bool IDX_FP8 = false>
static __global__ void qsa_block_key_batch_decode_kernel(
    void* __restrict__ out_all,
    float* __restrict__ out_scale_all,
    const float* __restrict__ ik_all,
    const float* __restrict__ gamma,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t bk_stride_bytes, uint64_t bk_scale_stride, uint64_t ik_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u)
{
    const uint32_t b_idx = blockIdx.x;
    const uint32_t sess  = bctrl->slot_ids[b_idx];
    const uint32_t pos   = bctrl->pos[b_idx];
    if (((pos + 1u) % ratio) != 0u) return;
    const uint32_t blk   = (pos + 1u) / ratio - 1u;
    const int32_t* pt    = page_tables ? (page_tables + (uint64_t)sess * page_table_stride) : nullptr;
    const uint32_t pblk  = bk_phys_idx(pt, blk, ratio);
    const uint32_t lane  = threadIdx.x;
    const float* ik      = ik_all + (uint64_t)sess * ik_stride_elems;
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float a = 0.0f;
        for (uint32_t tt = 0; tt < ratio; ++tt) {
            const uint32_t rp_idx = (blk * ratio + tt) & ik_ring_mask;
            a += ik[(uint64_t)rp_idx * Di + i];
        }
        const float m = a / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
    for (uint32_t i = lane; i < Di; i += 32u) {
        row[i] = row[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, blk * ratio, rp);
    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) {
            if (pt) out_scale_all[pblk] = sc;
            else    out_scale_all[(uint64_t)sess * bk_scale_stride + blk] = sc;
        }
        uint8_t* dst = pt ? ((uint8_t*)out_all + (uint64_t)pblk * Di)
                          : ((uint8_t*)out_all + (uint64_t)sess * bk_stride_bytes + (uint64_t)blk * Di);
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = pt ? ((__half*)out_all + (uint64_t)pblk * Di)
                         : ((__half*)((uint8_t*)out_all + (uint64_t)sess * bk_stride_bytes) + (uint64_t)blk * Di);
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

/* Multi-session QSA indexer scoring (Grid = (score_blocks, B), Block = 128) */
template <bool IDX_FP8 = false>
static __global__ void qsa_idx_score_batch_decode_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const void* __restrict__ block_key_all,
    const float* __restrict__ block_scale_all,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t score_stride, uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_bytes, uint64_t bk_scale_stride,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u)
{
    const uint32_t b_idx    = blockIdx.y;
    const uint32_t slot     = bctrl->slot_ids[b_idx];
    const uint32_t n_blocks = (bctrl->pos[b_idx] + 1u) / ratio;
    if (n_blocks <= k_blocks) return;

    const int32_t* pt        = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* block_key    = pt ? block_key_all : ((const uint8_t*)block_key_all + (uint64_t)slot * bk_stride_bytes);
    const float* block_scale = IDX_FP8 ? (pt ? block_scale_all : (block_scale_all + (uint64_t)slot * bk_scale_stride)) : nullptr;
    const uint32_t warp_id   = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t n_warps   = gridDim.x * (blockDim.x >> 5);
    const uint32_t lane      = threadIdx.x & 31u;

    if (Di == 128u && Hi == 4u) {
        __shared__ float4 s_iq[4][32];
        const float4* iq4 = (const float4*)(iq + (uint64_t)b_idx * 512ull);
        s_iq[threadIdx.x >> 5][lane] = iq4[threadIdx.x];
        __syncthreads();
        const float4 q0 = s_iq[0][lane];
        const float4 q1 = s_iq[1][lane];
        const float4 q2 = s_iq[2][lane];
        const float4 q3 = s_iq[3][lane];
        for (uint32_t blk = warp_id; blk < n_blocks; blk += n_warps) {
            const uint32_t pblk = bk_phys_idx(pt, blk, ratio);
            float4 kv;
            float bk_sc = 1.0f;
            if constexpr (IDX_FP8) {
                const uint32_t raw4 = ((const uint32_t*)block_key)[(uint64_t)pblk * 32ull + lane];
                kv = e4m3x4_to_f32x4(raw4);
                bk_sc = block_scale[pblk];
            } else {
                const uint2 raw4 = ((const uint2*)block_key)[(uint64_t)pblk * 32ull + lane];
                const float2 a = __half22float2(*(const __half2*)&raw4.x);
                const float2 c = __half22float2(*(const __half2*)&raw4.y);
                kv = make_float4(a.x, a.y, c.x, c.y);
            }
            const float d0 = warp_sum(fmaf(q0.x, kv.x, fmaf(q0.y, kv.y, fmaf(q0.z, kv.z, q0.w * kv.w)))) * bk_sc;
            const float d1 = warp_sum(fmaf(q1.x, kv.x, fmaf(q1.y, kv.y, fmaf(q1.z, kv.z, q1.w * kv.w)))) * bk_sc;
            const float d2 = warp_sum(fmaf(q2.x, kv.x, fmaf(q2.y, kv.y, fmaf(q2.z, kv.z, q2.w * kv.w)))) * bk_sc;
            const float d3 = warp_sum(fmaf(q3.x, kv.x, fmaf(q3.y, kv.y, fmaf(q3.z, kv.z, q3.w * kv.w)))) * bk_sc;
            if (lane == 0u) {
                scores[(uint64_t)b_idx * score_stride + blk] =
                    fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            }
        }
        return;
    }

    for (uint32_t blk = warp_id; blk < n_blocks; blk += n_warps) {
        const uint32_t pblk = bk_phys_idx(pt, blk, ratio);
        const float bk_sc = IDX_FP8 ? block_scale[pblk] : 1.0f;
        float sc = 0.0f;
        for (uint32_t h = 0; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                const float kv = IDX_FP8 ? e4m3_to_f32(((const uint8_t*)block_key)[(uint64_t)pblk * Di + i])
                                         : __half2float(((const __half*)block_key)[(uint64_t)pblk * Di + i]);
                dot += iq[((uint64_t)b_idx * Hi + h) * Di + i] * kv;
            }
            sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
        }
        if (lane == 0u) scores[(uint64_t)b_idx * score_stride + blk] = sc;
    }
}

/* Multi-session QSA exact top-K selection (Grid = B, Block = 256) */
static __global__ void qsa_idx_select_expand_batch_decode_kernel(
    int32_t* __restrict__ sel_tokens,
    uint32_t* __restrict__ n_sel_out,
    uint32_t* __restrict__ is_sparse_out,
    const float* __restrict__ scores,
    uint32_t score_stride,
    uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride)
{
    const uint32_t sess = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t pos  = bctrl->pos[sess];
    const uint32_t n_blocks = (pos + 1u) / ratio;

    if (n_blocks <= k_blocks) {
        if (tid == 0u) {
            n_sel_out[sess] = pos + 1u;
            is_sparse_out[sess] = 0u;
        }
        return;
    }

    __shared__ uint32_t hist[256], gt[256], eq[256], threshold, need;
    __shared__ int32_t chosen_blocks[1024];
    const float* row = scores + (uint64_t)sess * score_stride;

    if (tid == 0u) {
        threshold = 0u;
        need = k_blocks;
    }
    __syncthreads();

    for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        const uint32_t mask = pass ? (0xffffffffu << (shift + 8u)) : 0u;
        hist[tid] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n_blocks; i += 256u) {
            const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
            if ((key & mask) == threshold) {
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            for (int d = 255; d >= 0; --d) {
                if (hist[d] >= need) {
                    threshold |= ((uint32_t)d << shift);
                    break;
                }
                need -= hist[d];
            }
        }
        __syncthreads();
    }

    const uint32_t chunk = (n_blocks + 255u) / 256u;
    const uint32_t begin = min(n_blocks, tid * chunk);
    const uint32_t end   = min(n_blocks, begin + chunk);
    uint32_t ng = 0u, ne = 0u;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
        ng += (key > threshold);
        ne += (key == threshold);
    }
    gt[tid] = ng;
    eq[tid] = ne;
    __syncthreads();
    if (tid == 0u) {
        uint32_t pg = 0u, pe = 0u;
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint32_t g = gt[i], e = eq[i];
            gt[i] = pg;
            eq[i] = pe;
            pg += g;
            pe += e;
        }
    }
    __syncthreads();
    uint32_t g = gt[tid];
    uint32_t e = eq[tid];
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t key = __float_as_uint(fmaxf(row[i], 0.0f));
        if (key > threshold) {
            chosen_blocks[g++] = (int32_t)i;
        } else if (key == threshold) {
            if (e < need) chosen_blocks[k_blocks - need + e] = (int32_t)i;
            ++e;
        }
    }
    __syncthreads();

    const uint32_t n_blk_toks = k_blocks * ratio;
    for (uint32_t i = tid; i < n_blk_toks; i += 256u) {
        sel_tokens[(uint64_t)sess * sel_stride + i] = chosen_blocks[i / ratio] * (int32_t)ratio + (int32_t)(i % ratio);
    }
    const uint32_t tail0 = n_blocks * ratio;
    const uint32_t tail_len = (pos + 1u) - tail0;
    for (uint32_t i = tid; i < tail_len; i += 256u) {
        sel_tokens[(uint64_t)sess * sel_stride + n_blk_toks + i] = (int32_t)(tail0 + i);
    }
    if (tid == 0u) {
        n_sel_out[sess] = n_blk_toks + tail_len;
        is_sparse_out[sess] = 1u;
    }
}

/* Multi-session QSA Split-K Attention (Grid = ((H+3)/4, B, splits), Block = 128) */
template <uint32_t D, bool KV_FP8 = false>
static __global__ void qsa_attention_batch_decode_kernel(
    float* __restrict__ out,
    float* __restrict__ partial,
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const void* __restrict__ kc_all,
    const void* __restrict__ vc_all,
    const float* __restrict__ k_scale_all,
    const float* __restrict__ v_scale_all,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    uint32_t H, uint32_t Hkv, const BatchDecodeControl* __restrict__ bctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    uint64_t kv_stride_bytes, uint64_t kvs_stride_elems,
    const int32_t* __restrict__ page_tables = nullptr, uint32_t page_table_stride = 0u)
{
    const uint32_t h     = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t sess  = blockIdx.y;
    const uint32_t split = blockIdx.z;
    if (h >= H) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kh   = h / (H / Hkv);
    const uint32_t slot = bctrl->slot_ids[sess];
    const uint32_t pos  = bctrl->pos[sess];
    const bool sparse   = (is_sparse[sess] != 0u);
    const uint32_t n    = sparse ? n_sel[sess] : (pos + 1u);
    const uint32_t per  = (n + splits - 1u) / splits;
    const uint32_t j0   = split * per;
    const uint32_t j1   = min(n, j0 + per);

    const int32_t* pt    = page_tables ? (page_tables + (uint64_t)slot * page_table_stride) : nullptr;
    const void* kc       = pt ? kc_all : ((const uint8_t*)kc_all + (uint64_t)slot * kv_stride_bytes);
    const void* vc       = pt ? vc_all : ((const uint8_t*)vc_all + (uint64_t)slot * kv_stride_bytes);
    const float* k_scale = KV_FP8 ? (pt ? k_scale_all : (k_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;
    const float* v_scale = KV_FP8 ? (pt ? v_scale_all : (v_scale_all + (uint64_t)slot * kvs_stride_elems)) : nullptr;

    if constexpr (KV_FP8 && D == 256u) {
        const uint32_t d0 = lane * 8u;
        const float* q_ptr = q + ((uint64_t)sess * H + h) * 256ull + d0;
        const float4 qa = *(const float4*)(q_ptr + 0u);
        const float4 qb = *(const float4*)(q_ptr + 4u);
        const float4 q0 = make_float4(qa.x * scale, qa.y * scale, qa.z * scale, qa.w * scale);
        const float4 q1 = make_float4(qb.x * scale, qb.y * scale, qb.z * scale, qb.w * scale);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float m = -3e38f;
        float denom = 0.0f;

        for (uint32_t j = j0; j < j1; ++j) {
            const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)sess * sel_stride + j] : j;
            if (p > pos) continue;
            const uint32_t pp = kv_phys_pos(pt, p);
            const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
            const uint2 k8 = *(const uint2*)((const uint8_t*)kc + head_slot * 256ull + d0);
            const float sc = warp_sum(fp8_quad_dot(k8.x, q0) + fp8_quad_dot(k8.y, q1)) * k_scale[head_slot];
            const float nm = fmaxf(m, sc);
            const float corr = expf(m - nm);
            const float w = expf(sc - nm);
            denom = denom * corr + w;
            const uint2 v8 = *(const uint2*)((const uint8_t*)vc + head_slot * 256ull + d0);
            const float wv = w * v_scale[head_slot];
            const float4 va = e4m3x4_to_f32x4(v8.x);
            const float4 vb = e4m3x4_to_f32x4(v8.y);
            a0 = fmaf(a0, corr, wv * va.x); a1 = fmaf(a1, corr, wv * va.y);
            a2 = fmaf(a2, corr, wv * va.z); a3 = fmaf(a3, corr, wv * va.w);
            a4 = fmaf(a4, corr, wv * vb.x); a5 = fmaf(a5, corr, wv * vb.y);
            a6 = fmaf(a6, corr, wv * vb.z); a7 = fmaf(a7, corr, wv * vb.w);
            m = nm;
        }

        if (splits == 1u) {
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            const uint64_t base = ((uint64_t)sess * H + h) * 256ull + d0;
            const float4 g0 = *(const float4*)(gate + base + 0u);
            const float4 g1 = *(const float4*)(gate + base + 4u);
            *(float4*)(out + base + 0u) = make_float4(a0 * inv_d * dev_sigmoid(g0.x), a1 * inv_d * dev_sigmoid(g0.y),
                                                      a2 * inv_d * dev_sigmoid(g0.z), a3 * inv_d * dev_sigmoid(g0.w));
            *(float4*)(out + base + 4u) = make_float4(a4 * inv_d * dev_sigmoid(g1.x), a5 * inv_d * dev_sigmoid(g1.y),
                                                      a6 * inv_d * dev_sigmoid(g1.z), a7 * inv_d * dev_sigmoid(g1.w));
        } else {
            float* dst = partial + (((uint64_t)sess * H + h) * splits + split) * (256u + 2u);
            if (lane == 0u) { dst[0] = m; dst[1] = denom; }
            dst[2u + d0 + 0u] = a0; dst[2u + d0 + 1u] = a1; dst[2u + d0 + 2u] = a2; dst[2u + d0 + 3u] = a3;
            dst[2u + d0 + 4u] = a4; dst[2u + d0 + 5u] = a5; dst[2u + d0 + 6u] = a6; dst[2u + d0 + 7u] = a7;
        }
        return;
    }

    constexpr uint32_t npt = D >> 5;
    float qv[npt];
    float acc[npt];
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        qv[i] = q[((uint64_t)sess * H + h) * D + lane + 32u * i] * scale;
        acc[i] = 0.0f;
    }

    float m = -3e38f;
    float denom = 0.0f;
    for (uint32_t j = j0; j < j1; ++j) {
        const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)sess * sel_stride + j] : j;
        if (p > pos) continue;
        const uint32_t pp = kv_phys_pos(pt, p);
        const uint64_t head_slot = (uint64_t)pp * Hkv + kh;
        float sc = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const float kv = KV_FP8 ? e4m3_to_f32(((const uint8_t*)kc)[head_slot * D + lane + 32u * i])
                                    : __half2float(((const __half*)kc)[head_slot * D + lane + 32u * i]);
            sc += qv[i] * kv;
        }
        sc = warp_sum(sc);
        if constexpr (KV_FP8) sc *= k_scale[head_slot];
        const float nm = fmaxf(m, sc);
        const float corr = expf(m - nm);
        const float w = expf(sc - nm);
        denom = denom * corr + w;
        const float wv = KV_FP8 ? (w * v_scale[head_slot]) : w;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const float vv = KV_FP8 ? e4m3_to_f32(((const uint8_t*)vc)[head_slot * D + lane + 32u * i])
                                    : __half2float(((const __half*)vc)[head_slot * D + lane + 32u * i]);
            acc[i] = acc[i] * corr + wv * vv;
        }
        m = nm;
    }

    if (splits == 1u) {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            const uint64_t idx = ((uint64_t)sess * H + h) * D + lane + 32u * i;
            out[idx] = (denom > 0.0f ? (acc[i] / denom) : 0.0f) * dev_sigmoid(gate[idx]);
        }
    } else {
        float* dst = partial + (((uint64_t)sess * H + h) * splits + split) * (D + 2u);
        if (lane == 0u) {
            dst[0] = m;
            dst[1] = denom;
        }
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            dst[2u + lane + 32u * i] = acc[i];
        }
    }
}

/* ============================================================================
 * Host Launchers (kernels_qsa.cu)
 * ============================================================================ */

void launch_qsa_attn_prep(
    bool kv_fp8, float* d_q, float* d_gate, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const float* d_qg, const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, uint32_t T, const DecodeControl* ctrl, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, const uint32_t* d_valid_T, cudaStream_t stream,
    const int32_t* page_table)
{
    if (kv_fp8) {
        qsa_attn_prep_kernel<true><<<dim3(H + Hkv + Hi + 1u, T), 32, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, k_scale, v_scale, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, pos0, ctrl, eps, rp, ik_ring_mask, d_valid_T, page_table);
    } else {
        qsa_attn_prep_kernel<false><<<dim3(H + Hkv + Hi + 1u, T), 32, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, nullptr, nullptr, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, pos0, ctrl, eps, rp, ik_ring_mask, d_valid_T, page_table);
    }
}

void launch_qsa_attn_prep_prefill_f16(
    bool kv_fp8, bool qg_is_bf16,
    __half* d_q_f16, __half* d_gate_f16, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const void* d_qg_raw, const float* q_w_scales, const float* q_x_scales,
    const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, uint32_t T, float eps, RopeArgs rp, float q_scale,
    uint32_t ik_ring_mask, cudaStream_t stream, const int32_t* page_table)
{
    const dim3 grid((H + Hkv + Hi + 4u) / 4u, T);
#define LAUNCH_QSA_PREP_F16(K8, QB) \
    qsa_attn_prep_prefill_f16_kernel<K8, QB><<<grid, 128, 0, stream>>>( \
        d_q_f16, d_gate_f16, k_cache, v_cache, K8 ? k_scale : nullptr, K8 ? v_scale : nullptr, \
        d_iqn, ik_cache, d_qg_raw, q_w_scales, q_x_scales, d_kp, d_vp, d_iqk, \
        q_norm, k_norm, idx_q_norm, H, Hkv, D, Hi, Di, pos0, eps, rp, q_scale, ik_ring_mask, page_table)
    if (kv_fp8 && qg_is_bf16)       LAUNCH_QSA_PREP_F16(true, true);
    else if (kv_fp8 && !qg_is_bf16) LAUNCH_QSA_PREP_F16(true, false);
    else if (!kv_fp8 && qg_is_bf16) LAUNCH_QSA_PREP_F16(false, true);
    else                            LAUNCH_QSA_PREP_F16(false, false);
#undef LAUNCH_QSA_PREP_F16
}

void launch_qsa_block_key(
    bool idx_fp8, void* block_key, float* block_key_scale,
    const float* ik_cache, const float* idx_k_norm,
    uint32_t pos0, uint32_t T, const DecodeControl* ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, const uint32_t* d_valid_T, cudaStream_t stream,
    const int32_t* page_table)
{
    if (ctrl) {
        if (T == 1u && d_valid_T == nullptr) {
            if (idx_fp8) {
                qsa_block_key_decode_kernel<true><<<1, 32, 0, stream>>>(
                    block_key, block_key_scale, ik_cache, idx_k_norm, ctrl, ratio, Di, eps, rp, ik_ring_mask, page_table);
            } else {
                qsa_block_key_decode_kernel<false><<<1, 32, 0, stream>>>(
                    block_key, nullptr, ik_cache, idx_k_norm, ctrl, ratio, Di, eps, rp, ik_ring_mask, page_table);
            }
        } else {
            if (idx_fp8) {
                qsa_block_key_ctrl_batch_kernel<true><<<T, 32, 0, stream>>>(
                    block_key, block_key_scale, ik_cache, idx_k_norm, ctrl, ratio, Di, eps, rp, ik_ring_mask, d_valid_T, page_table);
            } else {
                qsa_block_key_ctrl_batch_kernel<false><<<T, 32, 0, stream>>>(
                    block_key, nullptr, ik_cache, idx_k_norm, ctrl, ratio, Di, eps, rp, ik_ring_mask, d_valid_T, page_table);
            }
        }
    } else {
        const uint32_t b0 = pos0 / ratio;
        const uint32_t b1 = (pos0 + T) / ratio;
        if (b1 > b0) {
            if (idx_fp8) {
                qsa_block_key_batch_kernel<true><<<b1 - b0, 32, 0, stream>>>(
                    block_key, block_key_scale, ik_cache, idx_k_norm, b0, ratio, Di, eps, rp, ik_ring_mask, page_table);
            } else {
                qsa_block_key_batch_kernel<false><<<b1 - b0, 32, 0, stream>>>(
                    block_key, nullptr, ik_cache, idx_k_norm, b0, ratio, Di, eps, rp, ik_ring_mask, page_table);
            }
        }
    }
}

void launch_qsa_gather_paged_block_keys(
    bool idx_fp8, void* dst_bk, float* dst_bks,
    const void* src_bk, const float* src_bks,
    const int32_t* page_table, uint32_t n_blocks, uint32_t ratio, uint32_t Di,
    cudaStream_t stream)
{
    if (n_blocks == 0u || !page_table) return;
    if (idx_fp8) {
        qsa_gather_paged_block_keys_kernel<true><<<n_blocks, 32, 0, stream>>>(
            dst_bk, dst_bks, src_bk, src_bks, page_table, n_blocks, ratio, Di);
    } else {
        qsa_gather_paged_block_keys_kernel<false><<<n_blocks, 64, 0, stream>>>(
            dst_bk, nullptr, src_bk, nullptr, page_table, n_blocks, ratio, Di);
    }
}

void launch_qsa_idx_score_ctrl(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale, const DecodeControl* ctrl,
    uint32_t score_blocks, uint32_t n_block_cap, uint32_t T,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks, cudaStream_t stream,
    const int32_t* page_table)
{
    if (T == 1u) {
        if (idx_fp8) {
            qsa_idx_score_decode_kernel<true><<<score_blocks, 128, 0, stream>>>(
                d_idx_scores, d_iqn, block_key, block_key_scale, ctrl, Hi, Di, ratio, k_blocks, page_table);
        } else {
            qsa_idx_score_decode_kernel<false><<<score_blocks, 128, 0, stream>>>(
                d_idx_scores, d_iqn, block_key, nullptr, ctrl, Hi, Di, ratio, k_blocks, page_table);
        }
    } else {
        if (idx_fp8) {
            qsa_idx_score_ctrl_batch_kernel<true><<<dim3(score_blocks, T), 128, 0, stream>>>(
                d_idx_scores, d_iqn, block_key, block_key_scale, ctrl, n_block_cap, Hi, Di, ratio, k_blocks, page_table);
        } else {
            qsa_idx_score_ctrl_batch_kernel<false><<<dim3(score_blocks, T), 128, 0, stream>>>(
                d_idx_scores, d_iqn, block_key, nullptr, ctrl, n_block_cap, Hi, Di, ratio, k_blocks, page_table);
        }
    }
}

void launch_qsa_idx_relu_sum_fp8(
    bool out_bf16, float* d_idx_scores, const void* d_lt_raw,
    const float* block_key_scale, const float* d_x_scale,
    uint32_t n_block_cap, uint32_t max_blocks, uint32_t max_blocks_p,
    uint32_t Hi, uint32_t pos_base, uint32_t st_T, uint32_t ratio, uint32_t k_blocks,
    cudaStream_t stream)
{
    if (out_bf16) {
        qsa_idx_relu_sum_fp8_kernel<true><<<dim3((max_blocks + 255u) / 256u, st_T), 256, 0, stream>>>(
            d_idx_scores, d_lt_raw, block_key_scale, d_x_scale,
            n_block_cap, max_blocks, max_blocks_p, Hi, pos_base, st_T, ratio, k_blocks);
    } else {
        qsa_idx_relu_sum_fp8_kernel<false><<<dim3((max_blocks + 255u) / 256u, st_T), 256, 0, stream>>>(
            d_idx_scores, d_lt_raw, block_key_scale, d_x_scale,
            n_block_cap, max_blocks, max_blocks_p, Hi, pos_base, st_T, ratio, k_blocks);
    }
}

void launch_qsa_idx_relu_sum_f16(
    float* d_idx_scores, const __half* d_lt_raw,
    uint32_t n_block_cap, uint32_t max_blocks, uint32_t Hi,
    uint32_t pos_base, uint32_t st_T, uint32_t ratio, uint32_t k_blocks, cudaStream_t stream)
{
    qsa_idx_relu_sum_f16_kernel<<<dim3((max_blocks + 255u) / 256u, st_T), 256, 0, stream>>>(
        d_idx_scores, d_lt_raw, n_block_cap, max_blocks, Hi, pos_base, st_T, ratio, k_blocks);
}

void launch_qsa_idx_score_batch(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn_off,
    const void* block_key, const float* block_key_scale,
    uint32_t n_block_cap, uint32_t max_blocks, uint32_t st_T,
    uint32_t Hi, uint32_t Di, uint32_t pos_base, uint32_t ratio, uint32_t k_blocks,
    cudaStream_t stream, const int32_t* page_table)
{
    if (idx_fp8) {
        qsa_idx_score_batch_kernel<true><<<dim3((max_blocks + 3u) / 4u, st_T), 128, 0, stream>>>(
            d_idx_scores, d_iqn_off, block_key, block_key_scale, n_block_cap, Hi, Di, pos_base, ratio, k_blocks, page_table);
    } else {
        qsa_idx_score_batch_kernel<false><<<dim3((max_blocks + 3u) / 4u, st_T), 128, 0, stream>>>(
            d_idx_scores, d_iqn_off, block_key, nullptr, n_block_cap, Hi, Di, pos_base, ratio, k_blocks, page_table);
    }
}

void launch_qsa_idx_select_expand(
    int32_t* d_sel_tokens, uint32_t* d_n_sel, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    uint32_t pos_base, const DecodeControl* ctrl, uint32_t sel_stride, uint32_t T,
    cudaStream_t stream)
{
    qsa_idx_select_expand_kernel<<<T, 256, 0, stream>>>(
        d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
        n_block_cap, k_blocks, ratio, pos_base, ctrl, sel_stride);
}

void launch_qsa_idx_select_blocks(
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    uint32_t pos_base, uint32_t T, cudaStream_t stream)
{
    qsa_idx_select_blocks_kernel<<<T, 256, 0, stream>>>(
        d_sel_blocks, d_is_sparse, d_idx_scores, n_block_cap, k_blocks, ratio, pos_base);
}

void launch_qsa_group_union_blocks(
    int32_t* d_union_blk, uint8_t* d_union_mask, uint32_t* d_union_cnt,
    const int32_t* d_sel_blocks, const uint32_t* d_is_sparse,
    uint32_t T, uint32_t pos0, uint32_t k_blocks, uint32_t union_stride,
    cudaStream_t stream)
{
    qsa_group_union_blocks_kernel<<<(T + 3u) / 4u, 256, 0, stream>>>(
        d_union_blk, d_union_mask, d_union_cnt, d_sel_blocks, d_is_sparse,
        T, pos0, k_blocks, union_stride);
}

bool launch_qsa_attention_prefill_mq4(
    bool kv_fp8, __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_union_blk, const uint8_t* d_union_mask, const uint32_t* d_union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t pos0, uint32_t T, uint32_t union_stride,
    cudaStream_t stream, const int32_t* page_table)
{
    const dim3 grid(Hkv, (T + 3u) / 4u);
    if (kv_fp8) {
        qsa_attention_prefill_mq4_d256_g8_kernel<true><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            d_union_blk, d_union_mask, d_union_cnt, H, Hkv, pos0, T, union_stride, page_table);
    } else {
        qsa_attention_prefill_mq4_d256_g8_kernel<false><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, nullptr, nullptr,
            d_union_blk, d_union_mask, d_union_cnt, H, Hkv, pos0, T, union_stride, page_table);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_qsa_attention_prefill_sparse_f16(
    bool kv_fp8, __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_sel_blocks, uint32_t k_blocks,
    uint32_t H, uint32_t Hkv, uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    cudaStream_t stream, const int32_t* page_table)
{
    if (T_sparse == 0u) return true;
    const dim3 grid(Hkv, T_sparse);
    if (kv_fp8) {
        qsa_attention_prefill_sparse_f16_d256_g8_kernel<true><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, k_scale, v_scale,
            d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, page_table);
    } else {
        qsa_attention_prefill_sparse_f16_d256_g8_kernel<false><<<grid, 128, 0, stream>>>(
            d_attn_o_f16, d_q_f16, d_gate_f16, k_cache, v_cache, nullptr, nullptr,
            d_sel_blocks, k_blocks, H, Hkv, pos0, t_off, page_table);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_qsa_attention(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_sel_tokens, const uint32_t* d_n_sel, const uint32_t* d_is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t pos0, uint32_t T,
    const DecodeControl* ctrl, uint32_t sel_stride, uint32_t splits, float scale,
    cudaStream_t stream, const int32_t* page_table)
{
    if (splits == 1u && ctrl == nullptr && D == 256u && H == 8u * Hkv) {
        if (kv_fp8) {
            qsa_attention_prefill_tc_d256_g8_kernel<true><<<dim3(Hkv, T), 128, 0, stream>>>(
                d_attn_o, d_q, d_gate, k_cache, v_cache, k_scale, v_scale,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, sel_stride, scale, page_table);
        } else {
            qsa_attention_prefill_tc_d256_g8_kernel<false><<<dim3(Hkv, T), 128, 0, stream>>>(
                d_attn_o, d_q, d_gate, k_cache, v_cache, nullptr, nullptr,
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, sel_stride, scale, page_table);
        }
    } else {
        const dim3 attn_grid((H + 3u) / 4u, T, splits);
#define DISPATCH_QSA(DIM) \
        if (kv_fp8) { \
            qsa_attention_kernel<DIM, true><<<attn_grid, 128, 0, stream>>>( \
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale, \
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, ctrl, sel_stride, splits, scale, page_table); \
        } else { \
            qsa_attention_kernel<DIM, false><<<attn_grid, 128, 0, stream>>>( \
                d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, nullptr, nullptr, \
                d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, pos0, ctrl, sel_stride, splits, scale, page_table); \
        }
        switch (D) {
            case 64:  DISPATCH_QSA(64);  break;
            case 128: DISPATCH_QSA(128); break;
            case 256: DISPATCH_QSA(256); break;
            default: return false;
        }
#undef DISPATCH_QSA
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (splits > 1u) {
        qsa_attn_merge_kernel<<<dim3(H, T), D, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, D, splits);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

void launch_qsa_attn_prep_batch_decode(
    bool kv_fp8, float* d_q, float* d_gate, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const float* d_qg, const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t B, const BatchDecodeControl* bctrl, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, uint64_t kv_stride_b, uint64_t kv_scale_stride, uint64_t ik_stride,
    cudaStream_t stream, const int32_t* page_tables, uint32_t page_table_stride)
{
    if (kv_fp8) {
        qsa_attn_prep_batch_decode_kernel<true><<<dim3(H + Hkv + Hi + 1u, B), 32, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, k_scale, v_scale, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, bctrl, eps, rp, ik_ring_mask, kv_stride_b, kv_scale_stride, ik_stride,
            page_tables, page_table_stride);
    } else {
        qsa_attn_prep_batch_decode_kernel<false><<<dim3(H + Hkv + Hi + 1u, B), 32, 0, stream>>>(
            d_q, d_gate, k_cache, v_cache, nullptr, nullptr, d_iqn, ik_cache,
            d_qg, d_kp, d_vp, d_iqk, q_norm, k_norm, idx_q_norm,
            H, Hkv, D, Hi, Di, bctrl, eps, rp, ik_ring_mask, kv_stride_b, kv_scale_stride, ik_stride,
            page_tables, page_table_stride);
    }
}

void launch_qsa_block_key_batch_decode(
    bool idx_fp8, void* block_key, float* block_key_scale,
    const float* ik_cache, const float* idx_k_norm,
    uint32_t B, const BatchDecodeControl* bctrl, uint32_t ratio, uint32_t Di,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, uint64_t ik_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride)
{
    if (idx_fp8) {
        qsa_block_key_batch_decode_kernel<true><<<B, 32, 0, stream>>>(
            block_key, block_key_scale, ik_cache, idx_k_norm, bctrl,
            ratio, Di, eps, rp, ik_ring_mask, bk_stride_b, bk_scale_stride, ik_stride,
            page_tables, page_table_stride);
    } else {
        qsa_block_key_batch_decode_kernel<false><<<B, 32, 0, stream>>>(
            block_key, nullptr, ik_cache, idx_k_norm, bctrl,
            ratio, Di, eps, rp, ik_ring_mask, bk_stride_b, bk_scale_stride, ik_stride,
            page_tables, page_table_stride);
    }
}

void launch_qsa_idx_score_batch_decode(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale, const BatchDecodeControl* bctrl,
    uint32_t score_blocks, uint32_t B, uint32_t n_block_cap,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride)
{
    if (idx_fp8) {
        qsa_idx_score_batch_decode_kernel<true><<<dim3(score_blocks, B), 128, 0, stream>>>(
            d_idx_scores, d_iqn, block_key, block_key_scale, bctrl,
            n_block_cap, Hi, Di, ratio, k_blocks, bk_stride_b, bk_scale_stride,
            page_tables, page_table_stride);
    } else {
        qsa_idx_score_batch_decode_kernel<false><<<dim3(score_blocks, B), 128, 0, stream>>>(
            d_idx_scores, d_iqn, block_key, nullptr, bctrl,
            n_block_cap, Hi, Di, ratio, k_blocks, bk_stride_b, bk_scale_stride,
            page_tables, page_table_stride);
    }
}

void launch_qsa_idx_select_expand_batch_decode(
    int32_t* d_sel_tokens, uint32_t* d_n_sel, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t B, uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* bctrl, uint32_t sel_stride, cudaStream_t stream)
{
    qsa_idx_select_expand_batch_decode_kernel<<<B, 256, 0, stream>>>(
        d_sel_tokens, d_n_sel, d_is_sparse, d_idx_scores,
        n_block_cap, k_blocks, ratio, bctrl, sel_stride);
}

bool launch_qsa_attention_batch_decode(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_sel_tokens, const uint32_t* d_n_sel, const uint32_t* d_is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t B, const BatchDecodeControl* bctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    uint64_t kv_stride_b, uint64_t kv_scale_stride, cudaStream_t stream,
    const int32_t* page_tables, uint32_t page_table_stride)
{
    const dim3 attn_grid((H + 3u) / 4u, B, splits);
#define DISPATCH_QSA_BATCH(DIM) \
    if (kv_fp8) { \
        qsa_attention_batch_decode_kernel<DIM, true><<<attn_grid, 128, 0, stream>>>( \
            d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, k_scale, v_scale, \
            d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, bctrl, sel_stride, splits, scale, \
            kv_stride_b, kv_scale_stride, page_tables, page_table_stride); \
    } else { \
        qsa_attention_batch_decode_kernel<DIM, false><<<attn_grid, 128, 0, stream>>>( \
            d_attn_o, d_attn_part, d_q, d_gate, k_cache, v_cache, nullptr, nullptr, \
            d_sel_tokens, d_n_sel, d_is_sparse, H, Hkv, bctrl, sel_stride, splits, scale, \
            kv_stride_b, kv_scale_stride, page_tables, page_table_stride); \
    }
    switch (D) {
        case 64:  DISPATCH_QSA_BATCH(64);  break;
        case 128: DISPATCH_QSA_BATCH(128); break;
        case 256: DISPATCH_QSA_BATCH(256); break;
        default: return false;
    }
#undef DISPATCH_QSA_BATCH
    if (cudaGetLastError() != cudaSuccess) return false;
    if (splits > 1u) {
        qsa_attn_merge_kernel<<<dim3(H, B), D, 0, stream>>>(d_attn_o, d_attn_part, d_gate, H, D, splits);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

} /* namespace qwen4 */
