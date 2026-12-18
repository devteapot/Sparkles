/*
 * Forward Execution Runtime for Mistral 5 (Nano & Flash — NemotronShortcut).
 *
 * Executes Wide Residual R=3, 3-Householder GDP, NoPE MQA + SDSA Top-K,
 * Shortcut Latent MoE, Dense MLP, Multimodal Vision Scatter (Wave 3),
 * and Transactional MTP Speculative Verification (Wave 2).
 */

#include "m5_common.cuh"
#include "m5_engine_internal.h"
#include "core/steering_svec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace sparkles::m5;

namespace {

std::atomic<bool> g_m5_debug_layers{false};

inline float m5_bf16_bits_to_f32(uint16_t u) {
    const uint32_t bits = ((uint32_t)u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

void debug_print_bf16_stats(cudaStream_t st, int layer_idx, const char* tag,
                            const __nv_bfloat16* d_buf, uint32_t T, uint32_t H) {
    if (!d_buf || T == 0u || H == 0u) return;
    std::vector<uint16_t> row(H, 0u);
    cudaStreamSynchronize(st);
    if (cudaMemcpy(row.data(), d_buf + (size_t)(T - 1u) * H,
                   (size_t)H * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    double sq = 0.0;
    double max_abs = 0.0;
    for (uint32_t i = 0u; i < H; ++i) {
        const double v = (double)m5_bf16_bits_to_f32(row[i]);
        sq += v * v;
        const double av = std::fabs(v);
        if (av > max_abs) max_abs = av;
    }
    const float h0 = (H > 0u) ? m5_bf16_bits_to_f32(row[0]) : 0.0f;
    const float h1 = (H > 1u) ? m5_bf16_bits_to_f32(row[1]) : 0.0f;
    const float h2 = (H > 2u) ? m5_bf16_bits_to_f32(row[2]) : 0.0f;
    const float h3 = (H > 3u) ? m5_bf16_bits_to_f32(row[3]) : 0.0f;
    std::fprintf(stderr,
                 "[M5 DBG L=%2d %-20s] l2=%.4f rms=%.5f max_abs=%.4f head4=[%.4f, %.4f, %.4f, %.4f]\n",
                 layer_idx, tag, std::sqrt(sq), std::sqrt(sq / (double)H), max_abs,
                 h0, h1, h2, h3);
}

void debug_print_streams_stats(cudaStream_t st, int layer_idx, const char* tag,
                               const void* d_streams, uint32_t T, uint32_t R, uint32_t H,
                               bool residual_fp32) {
    if (!d_streams || T == 0u || R == 0u || H == 0u) return;
    const size_t elems = (size_t)R * H;
    const size_t tok_off = (size_t)(T - 1u) * elems;
    cudaStreamSynchronize(st);
    double sq = 0.0;
    double max_abs = 0.0;
    float head4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (residual_fp32) {
        std::vector<float> buf(elems, 0.0f);
        if (cudaMemcpy(buf.data(), static_cast<const float*>(d_streams) + tok_off,
                       elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return;
        }
        for (size_t i = 0u; i < elems; ++i) {
            const double v = (double)buf[i];
            sq += v * v;
            const double av = std::fabs(v);
            if (av > max_abs) max_abs = av;
        }
        for (uint32_t j = 0u; j < 4u && j < elems; ++j) head4[j] = buf[j];
    } else {
        std::vector<uint16_t> buf(elems, 0u);
        if (cudaMemcpy(buf.data(), static_cast<const uint16_t*>(d_streams) + tok_off,
                       elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return;
        }
        for (size_t i = 0u; i < elems; ++i) {
            const double v = (double)m5_bf16_bits_to_f32(buf[i]);
            sq += v * v;
            const double av = std::fabs(v);
            if (av > max_abs) max_abs = av;
        }
        for (uint32_t j = 0u; j < 4u && j < elems; ++j) head4[j] = m5_bf16_bits_to_f32(buf[j]);
    }
    std::fprintf(stderr,
                 "[M5 DBG L=%2d %-20s] l2=%.4f rms=%.5f max_abs=%.4f s0_head4=[%.4f, %.4f, %.4f, %.4f]\n",
                 layer_idx, tag, std::sqrt(sq), std::sqrt(sq / (double)elems), max_abs,
                 head4[0], head4[1], head4[2], head4[3]);
}

void debug_print_moe_router(cudaStream_t st, int layer_idx,
                            const int32_t* d_topk_ids, const float* d_topk_w,
                            uint32_t T, uint32_t top_k) {
    if (!d_topk_ids || !d_topk_w || T == 0u || top_k == 0u) return;
    std::vector<int32_t> ids(top_k, 0);
    std::vector<float> ws(top_k, 0.0f);
    cudaStreamSynchronize(st);
    if (cudaMemcpy(ids.data(), d_topk_ids + (size_t)(T - 1u) * top_k,
                   (size_t)top_k * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    if (cudaMemcpy(ws.data(), d_topk_w + (size_t)(T - 1u) * top_k,
                   (size_t)top_k * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    std::fprintf(stderr, "[M5 DBG L=%2d moe_router          ] topk=[", layer_idx);
    for (uint32_t k = 0u; k < top_k; ++k) {
        std::fprintf(stderr, "%s%d:%.4f", k ? ", " : "", ids[k], ws[k]);
    }
    std::fprintf(stderr, "]\n");
}

__global__ void split_qkv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim)
{
    const uint32_t t = blockIdx.y;
    const uint32_t total = q_dim + 2u * kv_dim;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= total) return;
    const __nv_bfloat16 val = qkv[(size_t)t * total + idx];
    if (idx < q_dim)                 q_out[(size_t)t * q_dim + idx] = val;
    else if (idx < q_dim + kv_dim)   k_out[(size_t)t * kv_dim + (idx - q_dim)] = val;
    else                             v_out[(size_t)t * kv_dim + (idx - q_dim - kv_dim)] = val;
}

void launch_split_qkv(const __nv_bfloat16* qkv,
                      __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                      uint32_t T, uint32_t q_dim, uint32_t kv_dim, cudaStream_t stream) {
    const uint32_t total = q_dim + 2u * kv_dim;
    const dim3 grid((total + 255u) / 256u, T);
    split_qkv_kernel<<<grid, 256, 0, stream>>>(qkv, q_out, k_out, v_out, T, q_dim, kv_dim);
}

/* ============================================================================
 * Graph-Safe Batched Decode Helpers (Device-Resident Metadata, Zero Host Sync)
 * ============================================================================ */

__global__ void __launch_bounds__(256) scatter_slot_hidden_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t B, uint32_t H)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t slot = d_slot_ids[b];
    const __nv_bfloat16* s_row = src + (size_t)b * H;
    __nv_bfloat16*       d_row = dst + (size_t)slot * H;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (((H & 7u) == 0u) && ((((uintptr_t)s_row | (uintptr_t)d_row) & 15u) == 0u)) {
        const uint32_t vdim = H >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(s_row);
        uint4*       dv = reinterpret_cast<uint4*>(d_row);
        for (uint32_t i = tid; i < vdim; i += stride) dv[i] = sv[i];
    } else {
        for (uint32_t i = tid; i < H; i += stride) d_row[i] = s_row[i];
    }
}

void launch_scatter_slot_hidden(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    const uint32_t* d_slot_ids,
    uint32_t B, uint32_t H,
    cudaStream_t stream)
{
    if (B == 0u || H == 0u) return;
    const uint32_t vdim = (H + 7u) / 8u;
    const uint32_t gx   = std::max(1u, std::min<uint32_t>((vdim + 255u) / 256u, 32u));
    const dim3 grid(gx, B);
    scatter_slot_hidden_kernel<<<grid, 256u, 0, stream>>>(src, dst, d_slot_ids, B, H);
}

__global__ void __launch_bounds__(256) scatter_slot_logits_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t B, uint32_t V)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t slot = d_slot_ids[b];
    const float* s_row = src + (size_t)b * V;
    float*       d_row = dst + (size_t)slot * V;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (((V & 3u) == 0u) && ((((uintptr_t)s_row | (uintptr_t)d_row) & 15u) == 0u)) {
        const uint32_t vdim = V >> 2;
        const uint4* sv = reinterpret_cast<const uint4*>(s_row);
        uint4*       dv = reinterpret_cast<uint4*>(d_row);
        for (uint32_t i = tid; i < vdim; i += stride) dv[i] = sv[i];
    } else {
        const uint32_t* su = reinterpret_cast<const uint32_t*>(s_row);
        uint32_t*       du = reinterpret_cast<uint32_t*>(d_row);
        for (uint32_t i = tid; i < V; i += stride) du[i] = su[i];
    }
}

void launch_scatter_slot_logits(
    const float* src,
    float* dst,
    const uint32_t* d_slot_ids,
    uint32_t B, uint32_t V,
    cudaStream_t stream)
{
    if (B == 0u || V == 0u) return;
    const uint32_t vdim = (V + 3u) / 4u;
    const uint32_t gx   = std::max(1u, std::min<uint32_t>((vdim + 255u) / 256u, 256u));
    const dim3 grid(gx, B);
    scatter_slot_logits_kernel<<<grid, 256u, 0, stream>>>(src, dst, d_slot_ids, B, V);
}

/* ============================================================================
 * Runtime .svec Activation Steering on Wide Residual Streams (R=3, Zero CALL.REL)
 *
 * Computes the collapsed mean representation h_mean[t, :] = (1/R) * sum_r streams[t, r, :],
 * projects onto each rank component U_k in FP32:
 *   delta[i] = sum_{k=0}^{rank-1} (add_scale - proj_scale * <h_mean, U_k>) * U_k[i]
 * and adds delta equally to every wide residual stream r in [0..R-1].
 * Inactive / zero-scale / untargeted-layer blocks return immediately with zero writes.
 * ============================================================================ */

template <bool RESIDUAL_FP32>
__global__ void __launch_bounds__(256) k_m5_svec_steer(
    void* __restrict__ streams,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t fixed_slot,
    uint32_t slot_cap,
    const M5SlotSteeringDev* __restrict__ d_slot_cfg,
    const M5SteerBank* __restrict__ d_bank,
    uint32_t layer_idx,
    bool is_attn,
    uint32_t R,
    float inv_R,
    uint32_t H)
{
    const uint32_t t    = blockIdx.x;
    const uint32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[t] : fixed_slot;
    if (slot >= slot_cap) return;

    const M5SlotSteeringDev cfg = d_slot_cfg[slot];
    if (cfg.active == 0u || cfg.vector_id < 0 ||
        (cfg.proj_scale == 0.0f && cfg.add_scale == 0.0f)) {
        return;
    }

    const uint32_t vid = static_cast<uint32_t>(cfg.vector_id);
    if (vid >= d_bank->num_vecs || vid >= M5_STEER_MAX_VECS || layer_idx >= 64u) {
        return;
    }
    const M5SteerVecDesc& vd = d_bank->vecs[vid];
    if (vd.rank == 0u || vd.rank > sparkles::SVEC_MAX_RANK) return;

    const uint64_t lmask = is_attn ? vd.attn_layer_mask : vd.ffn_layer_mask;
    const uint64_t lbit  = 1ull << layer_idx;
    if ((lmask & lbit) == 0ull) return;

    const __nv_bfloat16* payload = is_attn ? vd.attn_data : vd.ffn_data;
    if (!payload) return;

    const uint32_t lidx = static_cast<uint32_t>(__popcll(lmask & (lbit - 1ull)));
    const uint32_t vec8 = H >> 3;
    const uint4* u4_base = reinterpret_cast<const uint4*>(
        payload + (uint64_t)lidx * (uint64_t)vd.rank * (uint64_t)H);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_dot[sparkles::SVEC_MAX_RANK][8];

    float c0 = cfg.add_scale;
    float c1 = cfg.add_scale;
    float c2 = cfg.add_scale;
    float c3 = cfg.add_scale;

    if (cfg.proj_scale != 0.0f) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        for (uint32_t vi = tid; vi < vec8; vi += 256u) {
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
            float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
            if constexpr (RESIDUAL_FP32) {
                const float4* sbase = reinterpret_cast<const float4*>(
                    static_cast<const float*>(streams) + (uint64_t)t * (uint64_t)R * (uint64_t)H);
                const uint32_t vec4 = vec8 << 1;
                for (uint32_t r = 0u; r < R; ++r) {
                    const float4 a = sbase[(uint64_t)r * vec4 + vi * 2u + 0u];
                    const float4 b = sbase[(uint64_t)r * vec4 + vi * 2u + 1u];
                    m0 += a.x; m1 += a.y; m2 += a.z; m3 += a.w;
                    m4 += b.x; m5 += b.y; m6 += b.z; m7 += b.w;
                }
            } else {
                const uint4* sbase = reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(streams) + (uint64_t)t * (uint64_t)R * (uint64_t)H);
                for (uint32_t r = 0u; r < R; ++r) {
                    const uint4 s = sbase[(uint64_t)r * vec8 + vi];
                    m0 += bf16x2_lo_f32(s.x); m1 += bf16x2_hi_f32(s.x);
                    m2 += bf16x2_lo_f32(s.y); m3 += bf16x2_hi_f32(s.y);
                    m4 += bf16x2_lo_f32(s.z); m5 += bf16x2_hi_f32(s.z);
                    m6 += bf16x2_lo_f32(s.w); m7 += bf16x2_hi_f32(s.w);
                }
            }
            m0 *= inv_R; m1 *= inv_R; m2 *= inv_R; m3 *= inv_R;
            m4 *= inv_R; m5 *= inv_R; m6 *= inv_R; m7 *= inv_R;

            auto dot8 = [&](const uint4& u4) -> float {
                float d = 0.0f;
                d = fmaf(m0, bf16x2_lo_f32(u4.x), d);
                d = fmaf(m1, bf16x2_hi_f32(u4.x), d);
                d = fmaf(m2, bf16x2_lo_f32(u4.y), d);
                d = fmaf(m3, bf16x2_hi_f32(u4.y), d);
                d = fmaf(m4, bf16x2_lo_f32(u4.z), d);
                d = fmaf(m5, bf16x2_hi_f32(u4.z), d);
                d = fmaf(m6, bf16x2_lo_f32(u4.w), d);
                d = fmaf(m7, bf16x2_hi_f32(u4.w), d);
                return d;
            };

            p0 += dot8(__ldg(u4_base + vi));
            if (vd.rank > 1u) p1 += dot8(__ldg(u4_base + (uint64_t)1u * vec8 + vi));
            if (vd.rank > 2u) p2 += dot8(__ldg(u4_base + (uint64_t)2u * vec8 + vi));
            if (vd.rank > 3u) p3 += dot8(__ldg(u4_base + (uint64_t)3u * vec8 + vi));
        }

        p0 = warp_sum(p0);
        if (vd.rank > 1u) p1 = warp_sum(p1);
        if (vd.rank > 2u) p2 = warp_sum(p2);
        if (vd.rank > 3u) p3 = warp_sum(p3);
        if (lane == 0u) {
            s_dot[0][warp] = p0;
            if (vd.rank > 1u) s_dot[1][warp] = p1;
            if (vd.rank > 2u) s_dot[2][warp] = p2;
            if (vd.rank > 3u) s_dot[3][warp] = p3;
        }
        __syncthreads();

        auto sum8 = [](const float* row) -> float {
            return (row[0] + row[1]) + (row[2] + row[3]) + (row[4] + row[5]) + (row[6] + row[7]);
        };
        c0 = fmaf(-cfg.proj_scale, sum8(s_dot[0]), cfg.add_scale);
        if (vd.rank > 1u) c1 = fmaf(-cfg.proj_scale, sum8(s_dot[1]), cfg.add_scale);
        if (vd.rank > 2u) c2 = fmaf(-cfg.proj_scale, sum8(s_dot[2]), cfg.add_scale);
        if (vd.rank > 3u) c3 = fmaf(-cfg.proj_scale, sum8(s_dot[3]), cfg.add_scale);
    }

    for (uint32_t vi = tid; vi < vec8; vi += 256u) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
        auto acc8 = [&](const uint4& u4, float c) {
            d0 = fmaf(c, bf16x2_lo_f32(u4.x), d0);
            d1 = fmaf(c, bf16x2_hi_f32(u4.x), d1);
            d2 = fmaf(c, bf16x2_lo_f32(u4.y), d2);
            d3 = fmaf(c, bf16x2_hi_f32(u4.y), d3);
            d4 = fmaf(c, bf16x2_lo_f32(u4.z), d4);
            d5 = fmaf(c, bf16x2_hi_f32(u4.z), d5);
            d6 = fmaf(c, bf16x2_lo_f32(u4.w), d6);
            d7 = fmaf(c, bf16x2_hi_f32(u4.w), d7);
        };
        acc8(__ldg(u4_base + vi), c0);
        if (vd.rank > 1u) acc8(__ldg(u4_base + (uint64_t)1u * vec8 + vi), c1);
        if (vd.rank > 2u) acc8(__ldg(u4_base + (uint64_t)2u * vec8 + vi), c2);
        if (vd.rank > 3u) acc8(__ldg(u4_base + (uint64_t)3u * vec8 + vi), c3);

        if constexpr (RESIDUAL_FP32) {
            float4* sbase = reinterpret_cast<float4*>(
                static_cast<float*>(streams) + (uint64_t)t * (uint64_t)R * (uint64_t)H);
            const uint32_t vec4 = vec8 << 1;
            for (uint32_t r = 0u; r < R; ++r) {
                float4 a = sbase[(uint64_t)r * vec4 + vi * 2u + 0u];
                float4 b = sbase[(uint64_t)r * vec4 + vi * 2u + 1u];
                a.x += d0; a.y += d1; a.z += d2; a.w += d3;
                b.x += d4; b.y += d5; b.z += d6; b.w += d7;
                sbase[(uint64_t)r * vec4 + vi * 2u + 0u] = a;
                sbase[(uint64_t)r * vec4 + vi * 2u + 1u] = b;
            }
        } else {
            uint4* sbase = reinterpret_cast<uint4*>(
                static_cast<__nv_bfloat16*>(streams) + (uint64_t)t * (uint64_t)R * (uint64_t)H);
            for (uint32_t r = 0u; r < R; ++r) {
                const uint4 s = sbase[(uint64_t)r * vec8 + vi];
                const uint2 lo = pack_bf16x4(make_float4(
                    bf16x2_lo_f32(s.x) + d0, bf16x2_hi_f32(s.x) + d1,
                    bf16x2_lo_f32(s.y) + d2, bf16x2_hi_f32(s.y) + d3));
                const uint2 hi = pack_bf16x4(make_float4(
                    bf16x2_lo_f32(s.z) + d4, bf16x2_hi_f32(s.z) + d5,
                    bf16x2_lo_f32(s.w) + d6, bf16x2_hi_f32(s.w) + d7));
                sbase[(uint64_t)r * vec8 + vi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
            }
        }
    }
}

void launch_m5_svec_steer(
    void* d_streams,
    const uint32_t* d_slot_ids,
    uint32_t fixed_slot,
    uint32_t slot_cap,
    const M5SlotSteeringDev* d_slot_cfg,
    const M5SteerBank* d_bank,
    uint32_t layer_idx,
    bool is_attn,
    uint32_t T,
    uint32_t R,
    uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (!d_streams || !d_slot_cfg || !d_bank || T == 0u || R == 0u ||
        H == 0u || (H & 7u) != 0u || layer_idx >= 64u) {
        return;
    }
    const float inv_R = 1.0f / static_cast<float>(R);
    if (residual_fp32) {
        k_m5_svec_steer<true><<<T, 256u, 0, stream>>>(
            d_streams, d_slot_ids, fixed_slot, slot_cap,
            d_slot_cfg, d_bank, layer_idx, is_attn, R, inv_R, H);
    } else {
        k_m5_svec_steer<false><<<T, 256u, 0, stream>>>(
            d_streams, d_slot_ids, fixed_slot, slot_cap,
            d_slot_cfg, d_bank, layer_idx, is_attn, R, inv_R, H);
    }
}

void run_attn_indexer_proj(M5Engine* eng, const M5LayerWeights& lw,
                           const __nv_bfloat16* x_norm, uint32_t T,
                           cudaStream_t st, bool k_only = false) {
    const M5ModelConfig& c = eng->cfg;
    if (lw.idx_multi_head) {
        /* Mistral 5 / DeepSeek-V3.2 multi-head DSA Lightning Indexer:
         *   q_in = LayerNorm(x_norm, q_input_norm) -> idx_q = wq_b(q_in) [T, H_idx * D_idx]
         *   idx_k = LayerNorm(wk(x_norm), k_norm)                        [T, D_idx]
         *   idx_w = weights_proj(x_norm)                                 [T, H_idx] */
        if (!k_only) {
            const __nv_bfloat16* q_in = x_norm;
            if (lw.idx_q_norm_w) {
                launch_layernorm_bf16(x_norm, lw.idx_q_norm_w, lw.idx_q_norm_b,
                                      eng->d_idx_q_in, T, c.hidden_size, c.index_norm_eps, st);
                q_in = eng->d_idx_q_in;
            }
            launch_linear_bf16(q_in,   lw.idx_q_proj, eng->d_idx_q, T, false, st);
        }
        launch_linear_bf16(x_norm, lw.idx_k_proj, eng->d_idx_k, T, false, st);
        if (lw.idx_k_norm_w) {
            launch_layernorm_bf16(eng->d_idx_k, lw.idx_k_norm_w, lw.idx_k_norm_b,
                                  eng->d_idx_k, T, c.index_head_dim, c.index_norm_eps, st);
        }
        if (!k_only) {
            launch_linear_bf16(x_norm, lw.idx_w_proj, eng->d_idx_w, T, false, st);
        }
    } else {
        if (!k_only) {
            launch_linear_bf16(x_norm, lw.idx_q_proj, eng->d_idx_q, T, false, st);
        }
        launch_linear_bf16(x_norm, lw.idx_k_proj, eng->d_idx_k, T, false, st);
    }
}

void run_shortcut_moe_routed(M5Engine* eng, const M5LayerWeights& lw, uint32_t T, cudaStream_t st) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;

    launch_m5_moe_router(
        eng->d_moe_routed_in, lw.gate_w_bf16, lw.gate_w_fp32, lw.e_score_bias,
        eng->d_topk_ids, eng->d_topk_w,
        T, H, c.n_routed_experts, c.num_experts_per_tok,
        c.routed_scaling_factor, c.router_bias_space, st);

    launch_linear_bf16(eng->d_moe_routed_in, lw.fc1_latent_proj, eng->d_moe_latent_in, T, false, st);

    launch_m5_routed_experts(
        eng->d_moe_latent_in, lw.experts, eng->d_topk_ids, eng->d_topk_w,
        eng->d_moe_latent_out, eng->d_moe_mid, eng->d_moe_acc,
        T, c.num_experts_per_tok, c.activation_clamp_value, st);

    if (c.moe_use_norm_before_up && lw.fc2_norm_w) {
        launch_rmsnorm_bf16(eng->d_moe_latent_out, lw.fc2_norm_w, eng->d_moe_latent_out,
                            T, c.moe_latent_size, c.rms_norm_eps, st);
    }
    launch_linear_bf16(eng->d_moe_latent_out, lw.fc2_latent_proj, eng->d_moe_out, T, false, st);
}

void run_shortcut_moe_shared_finish(M5Engine* eng, const M5LayerWeights& lw, uint32_t T, cudaStream_t st) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;

    launch_linear_bf16(eng->d_moe_shared_in, lw.shared_up_proj, eng->d_moe_mid, T, false, st);
    launch_clamped_relu2_inplace(eng->d_moe_mid, T * c.shared_intermediate_size, c.activation_clamp_value, st);
    launch_linear_bf16(eng->d_moe_mid, lw.shared_down_proj, eng->d_moe_out, T, /*accumulate=*/true, st);

    if (c.moe_shortcut_post_norm && lw.shortcut_post_norm_w) {
        launch_rmsnorm_bf16(eng->d_moe_out, lw.shortcut_post_norm_w, eng->d_moe_out,
                            T, H, c.rms_norm_eps, st);
    }
    launch_wide_write(eng->d_streams, eng->d_moe_out,
                      lw.moe_write_logit, lw.moe_retention_logit, c.wide_max_forget,
                      T, R, H, c.residual_in_fp32, st);
}

void run_shortcut_moe(M5Engine* eng, const M5LayerWeights& lw, uint32_t T, cudaStream_t st) {
    const M5ModelConfig& c = eng->cfg;
    run_shortcut_moe_routed(eng, lw, T, st);
    launch_wide_read_rmsnorm(eng->d_streams, lw.moe_read_logit, lw.pre_moe_ln_w,
                             eng->d_moe_shared_in, T, c.wide_streams, c.hidden_size,
                             c.rms_norm_eps, c.residual_in_fp32, st);
    run_shortcut_moe_shared_finish(eng, lw, T, st);
}

bool engine_has_sdsa_layers(const M5Engine* eng) {
    if (!eng || eng->cfg.index_topk == 0u) return false;
    for (const M5LayerWeights& lw : eng->layers) {
        if ((lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) && lw.has_indexer) {
            return true;
        }
    }
    return false;
}

bool ensure_decode_graph_resources(M5Engine* eng) {
    if (!eng) return false;
    M5DecodeGraphCache& gc = eng->decode_graphs;
    if (!gc.capture_stream) {
        if (cudaStreamCreateWithFlags(&gc.capture_stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            gc.capture_stream = nullptr;
            return false;
        }
    }
    if (!gc.moe_stream) {
        if (cudaStreamCreateWithFlags(&gc.moe_stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            gc.moe_stream = nullptr;
        }
    }
    if (!gc.ev_fork) {
        if (cudaEventCreateWithFlags(&gc.ev_fork, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            gc.ev_fork = nullptr;
        }
    }
    if (!gc.ev_join) {
        if (cudaEventCreateWithFlags(&gc.ev_join, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            gc.ev_join = nullptr;
        }
    }
    const uint32_t need = std::max(1u, eng->opts.max_batch);
    if (gc.pinned_cap < need) {
        if (gc.h_token_ids)  { cudaFreeHost(gc.h_token_ids);  gc.h_token_ids  = nullptr; }
        if (gc.h_slot_ids)   { cudaFreeHost(gc.h_slot_ids);   gc.h_slot_ids   = nullptr; }
        if (gc.h_positions)  { cudaFreeHost(gc.h_positions);  gc.h_positions  = nullptr; }
        if (gc.h_seq_lens)   { cudaFreeHost(gc.h_seq_lens);   gc.h_seq_lens   = nullptr; }
        if (gc.h_sampling)   { cudaFreeHost(gc.h_sampling);   gc.h_sampling   = nullptr; }
        if (gc.h_out_tokens) { cudaFreeHost(gc.h_out_tokens); gc.h_out_tokens = nullptr; }
        gc.pinned_cap = 0u;
        const bool ok =
            (cudaMallocHost(&gc.h_token_ids,  (size_t)need * sizeof(int32_t))          == cudaSuccess) &&
            (cudaMallocHost(&gc.h_slot_ids,   (size_t)need * sizeof(uint32_t))         == cudaSuccess) &&
            (cudaMallocHost(&gc.h_positions,  (size_t)need * sizeof(uint32_t))         == cudaSuccess) &&
            (cudaMallocHost(&gc.h_seq_lens,   (size_t)need * sizeof(uint32_t))         == cudaSuccess) &&
            (cudaMallocHost(&gc.h_sampling,   (size_t)need * sizeof(M5SamplingParams)) == cudaSuccess) &&
            (cudaMallocHost(&gc.h_out_tokens, (size_t)need * sizeof(int32_t))          == cudaSuccess);
        if (!ok) {
            cudaGetLastError();
            if (gc.h_token_ids)  { cudaFreeHost(gc.h_token_ids);  gc.h_token_ids  = nullptr; }
            if (gc.h_slot_ids)   { cudaFreeHost(gc.h_slot_ids);   gc.h_slot_ids   = nullptr; }
            if (gc.h_positions)  { cudaFreeHost(gc.h_positions);  gc.h_positions  = nullptr; }
            if (gc.h_seq_lens)   { cudaFreeHost(gc.h_seq_lens);   gc.h_seq_lens   = nullptr; }
            if (gc.h_sampling)   { cudaFreeHost(gc.h_sampling);   gc.h_sampling   = nullptr; }
            if (gc.h_out_tokens) { cudaFreeHost(gc.h_out_tokens); gc.h_out_tokens = nullptr; }
            return false;
        }
        gc.pinned_cap = need;
    }
    if (!gc.d_verify_meta) {
        if (cudaMalloc(&gc.d_verify_meta, 12u * sizeof(uint32_t)) != cudaSuccess) {
            cudaGetLastError();
            gc.d_verify_meta = nullptr;
        } else {
            cudaMemset(gc.d_verify_meta, 0, 12u * sizeof(uint32_t));
        }
    }
    if (!gc.h_verify_meta) {
        if (cudaMallocHost(&gc.h_verify_meta, 12u * sizeof(uint32_t)) != cudaSuccess) {
            cudaGetLastError();
            gc.h_verify_meta = nullptr;
        } else {
            std::memset(gc.h_verify_meta, 0, 12u * sizeof(uint32_t));
        }
    }
    if (!gc.h_verify_toks) {
        if (cudaMallocHost(&gc.h_verify_toks, M5DecodeGraphCache::MAX_VERIFY_K * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            gc.h_verify_toks = nullptr;
        } else {
            std::memset(gc.h_verify_toks, 0, M5DecodeGraphCache::MAX_VERIFY_K * sizeof(int32_t));
        }
    }
    return true;
}

/* Enqueue one complete B-slot decode step (embed -> all layers -> final norm -> slot_hidden ->
 * lm_head -> last_logits -> sampler) reading all dynamic inputs from device-resident buffers.
 * When moe_st/ev_fork/ev_join are provided, Shortcut MoE layers overlap the independent routed
 * MoE branch concurrently with the GDP/Attention mixer in a fork-join CUDA Graph DAG. */
void enqueue_decode_step(M5Engine* eng, uint32_t B, bool use_sparse_sdsa, cudaStream_t st,
                         cudaStream_t moe_st = nullptr,
                         cudaEvent_t ev_fork = nullptr,
                         cudaEvent_t ev_join = nullptr) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const bool allow_fork = (moe_st != nullptr && ev_fork != nullptr && ev_join != nullptr);
    const bool steer_ready = eng->steer_bank_ready && eng->d_steer_bank && eng->d_slot_steering;

    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 B, R, H, c.residual_in_fp32, st);

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);
        const bool forked = is_moe && allow_fork;

        if (is_moe) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                     eng->d_moe_routed_in, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            if (forked) {
                cudaEventRecord(ev_fork, st);
                cudaStreamWaitEvent(moe_st, ev_fork, 0);
                run_shortcut_moe_routed(eng, lw, B, moe_st);
            }
        }
        launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                 eng->d_x_norm, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, B, false, st);
            launch_gdp_decode_batch(
                eng->d_mixer_proj, lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                eng->gdp_conv_states[g], eng->gdp_ssm_states[g], eng->d_slot_ids,
                eng->d_mixer_tmp, B, 1u,
                c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                c.gdp_conv_kernel, c.gdp_num_householder,
                c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, B, false, st);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, B, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf, B, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, B, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, B, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, B, false, st);
            }
            const bool layer_has_sdsa = (c.index_topk > 0u && lw.has_indexer);
            const bool run_sparse     = layer_has_sdsa && use_sparse_sdsa;
            if (layer_has_sdsa) {
                /* When all slots have ctx <= index_topk, still populate idx_k cache for future
                 * sparse steps while skipping unused idx_q / idx_w projections and Top-K selection. */
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, B, st, /*k_only=*/!run_sparse);
            }
            launch_kv_write_decode_batch_ex(
                eng->d_k_buf, eng->d_v_buf, layer_has_sdsa ? eng->d_idx_k : nullptr,
                eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                layer_has_sdsa ? eng->idx_k_pools[a] : nullptr,
                (layer_has_sdsa && eng->idx_fp8) ? eng->idx_k_scale_pools[a] : nullptr,
                eng->d_page_tables, eng->d_slot_ids, eng->d_positions,
                B, eng->max_pages_per_seq, M5_KV_PAGE_TOKENS,
                c.head_dim, c.index_head_dim, eng->kv_fp8, eng->idx_fp8, st);
            if (run_sparse) {
                launch_sdsa_select_topk_decode_batch_ex(
                    eng->d_idx_q, eng->idx_k_pools[a],
                    eng->idx_fp8 ? eng->idx_k_scale_pools[a] : nullptr,
                    lw.idx_multi_head ? eng->d_idx_w : nullptr,
                    eng->d_page_tables, eng->d_slot_ids, eng->d_seq_lens,
                    B, eng->max_pages_per_seq, eng->opts.max_ctx,
                    M5_KV_PAGE_TOKENS, lw.idx_n_heads, c.index_head_dim, c.index_topk,
                    eng->d_sdsa_scores, eng->d_sdsa_topk, eng->d_sdsa_counts,
                    eng->idx_fp8, st);
            }
            launch_nope_mqa_decode_batch(
                eng->d_q_buf, eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                eng->d_page_tables, eng->d_slot_ids, eng->d_seq_lens,
                run_sparse ? eng->d_sdsa_topk : nullptr,
                run_sparse ? eng->d_sdsa_counts : nullptr,
                eng->d_mixer_tmp, B, eng->max_pages_per_seq,
                c.num_attention_heads, c.head_dim, M5_KV_PAGE_TOKENS, c.index_topk,
                1.0f / std::sqrt((float)c.head_dim), eng->kv_fp8, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, B, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            launch_linear_bf16(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid, B, false, st);
            launch_clamped_relu2_inplace(eng->d_moe_mid, B * c.intermediate_size, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, B, false, st);
        }

        launch_wide_write(eng->d_streams, eng->d_mixer_out,
                          lw.write_logit, lw.retention_logit, c.wide_max_forget,
                          B, R, H, c.residual_in_fp32, st);
        if (steer_ready && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL)) {
            launch_m5_svec_steer(eng->d_streams, eng->d_slot_ids, 0u, eng->steer_slot_cap,
                                 eng->d_slot_steering, eng->d_steer_bank,
                                 l, /*is_attn=*/true, B, R, H, c.residual_in_fp32, st);
        }
        if (is_moe) {
            if (forked) {
                launch_wide_read_rmsnorm(eng->d_streams, lw.moe_read_logit, lw.pre_moe_ln_w,
                                         eng->d_moe_shared_in, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
                cudaEventRecord(ev_join, moe_st);
                cudaStreamWaitEvent(st, ev_join, 0);
                run_shortcut_moe_shared_finish(eng, lw, B, st);
            } else {
                run_shortcut_moe(eng, lw, B, st);
            }
        }
        if (steer_ready && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL)) {
            launch_m5_svec_steer(eng->d_streams, eng->d_slot_ids, 0u, eng->steer_slot_cap,
                                 eng->d_slot_steering, eng->d_steer_bank,
                                 l, /*is_attn=*/false, B, R, H, c.residual_in_fp32, st);
        }
    }

    launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                             eng->d_final_hidden, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

    launch_scatter_slot_hidden(eng->d_final_hidden, eng->d_slot_hidden, eng->d_slot_ids, B, H, st);
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        if (__nv_bfloat16* mtp_sh = m5_mtp_slot_hidden_ptr(eng->mtp)) {
            launch_scatter_slot_hidden(eng->d_final_hidden, mtp_sh, eng->d_slot_ids, B, H, st);
        }
    }
    launch_lm_head_fp32(eng->d_final_hidden, eng->lm_head, eng->d_logits, B, st);
    launch_scatter_slot_logits(eng->d_logits, eng->d_last_logits, eng->d_slot_ids, B, c.vocab_size, st);
    launch_sample_tokens(eng->d_logits, B, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                         eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
}

bool ensure_decode_graph(M5Engine* eng, uint32_t B, bool use_sparse_sdsa) {
    if (!eng || !eng->opts.use_cuda_graph || B == 0u || B > M5DecodeGraphCache::MAX_GRAPH_B) return false;
    const int mode = use_sparse_sdsa ? 1 : 0;
    M5DecodeGraphSlot& slot = eng->decode_graphs.decode[mode][B];
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!ensure_decode_graph_resources(eng)) {
        slot.failed = true;
        return false;
    }

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    enqueue_decode_step(eng, B, use_sparse_sdsa, cap_st,
                        eng->decode_graphs.moe_stream,
                        eng->decode_graphs.ev_fork,
                        eng->decode_graphs.ev_join);

    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    if (ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_engine] Decode CUDA Graph capture failed for B=%u (%s); using eager fallback\n",
                     B, use_sparse_sdsa ? "sparse" : "dense");
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    if (ie != cudaSuccess || !slot.exec) {
        cudaGraphDestroy(slot.graph);
        slot.graph  = nullptr;
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_engine] Decode CUDA Graph instantiate failed for B=%u (%s); using eager fallback\n",
                     B, use_sparse_sdsa ? "sparse" : "dense");
        return false;
    }

    if (eng->stream) {
        (void)cudaGraphUpload(slot.exec, eng->stream);
    }
    if (!eng->decode_graphs.in_warmup) {
        eng->lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
    }
    return true;
}

/* Enqueue one complete slot-0 MTP verify pass for K in {2, 3, 4} tokens reading dynamic slot/pos/seq_len
 * metadata from eng->decode_graphs.d_verify_meta ([0..3]=slot_ids, [4..7]=positions, [8..11]=seq_lens).
 * Overlaps Routed MoE on moe_st concurrently with GDP/Attention mixer on st across all Shortcut MoE layers.
 * Caller MUST arm GDP verify checkpoints via m5_mtp_arm_verify_checkpoints before capturing so
 * k_gdp_fused_recurrence<true> bakes all per-token SSM/conv checkpoint writes into the graph! */
void enqueue_verify_step(M5Engine* eng, uint32_t K, bool use_sparse_sdsa, cudaStream_t st,
                         cudaStream_t moe_st = nullptr,
                         cudaEvent_t ev_fork = nullptr,
                         cudaEvent_t ev_join = nullptr) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const bool allow_fork = (moe_st != nullptr && ev_fork != nullptr && ev_join != nullptr);
    const bool steer_ready = eng->steer_bank_ready && eng->d_steer_bank && eng->d_slot_steering;
    const uint32_t* d_v_slots = eng->decode_graphs.d_verify_meta + 0u;
    const uint32_t* d_v_pos   = eng->decode_graphs.d_verify_meta + 4u;
    const uint32_t* d_v_seq   = eng->decode_graphs.d_verify_meta + 8u;

    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 K, R, H, c.residual_in_fp32, st);

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);
        const bool forked = is_moe && allow_fork;

        if (is_moe) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                     eng->d_moe_routed_in, K, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            if (forked) {
                cudaEventRecord(ev_fork, st);
                cudaStreamWaitEvent(moe_st, ev_fork, 0);
                run_shortcut_moe_routed(eng, lw, K, moe_st);
            }
        }
        launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                 eng->d_x_norm, K, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, K, false, st);
            launch_gdp_prefill(
                eng->d_mixer_proj, lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                eng->gdp_conv_states[g], eng->gdp_ssm_states[g],
                eng->d_mixer_tmp, K,
                c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                c.gdp_conv_kernel, c.gdp_num_householder,
                c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, K, false, st);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, K, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf, K, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, K, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, K, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, K, false, st);
            }
            const bool layer_has_sdsa = (c.index_topk > 0u && lw.has_indexer);
            const bool run_sparse     = layer_has_sdsa && use_sparse_sdsa;
            if (layer_has_sdsa) {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, K, st, /*k_only=*/!run_sparse);
            }
            launch_kv_write_decode_batch_ex(
                eng->d_k_buf, eng->d_v_buf, layer_has_sdsa ? eng->d_idx_k : nullptr,
                eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                layer_has_sdsa ? eng->idx_k_pools[a] : nullptr,
                (layer_has_sdsa && eng->idx_fp8) ? eng->idx_k_scale_pools[a] : nullptr,
                eng->d_page_tables, d_v_slots, d_v_pos,
                K, eng->max_pages_per_seq, M5_KV_PAGE_TOKENS,
                c.head_dim, c.index_head_dim, eng->kv_fp8, eng->idx_fp8, st);
            if (run_sparse) {
                launch_sdsa_select_topk_decode_batch_ex(
                    eng->d_idx_q, eng->idx_k_pools[a],
                    eng->idx_fp8 ? eng->idx_k_scale_pools[a] : nullptr,
                    lw.idx_multi_head ? eng->d_idx_w : nullptr,
                    eng->d_page_tables, d_v_slots, d_v_seq,
                    K, eng->max_pages_per_seq, eng->opts.max_ctx,
                    M5_KV_PAGE_TOKENS, lw.idx_n_heads, c.index_head_dim, c.index_topk,
                    eng->d_sdsa_scores, eng->d_sdsa_topk, eng->d_sdsa_counts,
                    eng->idx_fp8, st);
            }
            launch_nope_mqa_decode_batch(
                eng->d_q_buf, eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                eng->d_page_tables, d_v_slots, d_v_seq,
                run_sparse ? eng->d_sdsa_topk : nullptr,
                run_sparse ? eng->d_sdsa_counts : nullptr,
                eng->d_mixer_tmp, K, eng->max_pages_per_seq,
                c.num_attention_heads, c.head_dim, M5_KV_PAGE_TOKENS, c.index_topk,
                1.0f / std::sqrt((float)c.head_dim), eng->kv_fp8, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, K, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            launch_linear_bf16(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid, K, false, st);
            launch_clamped_relu2_inplace(eng->d_moe_mid, K * c.intermediate_size, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, K, false, st);
        }

        launch_wide_write(eng->d_streams, eng->d_mixer_out,
                          lw.write_logit, lw.retention_logit, c.wide_max_forget,
                          K, R, H, c.residual_in_fp32, st);
        if (steer_ready && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL)) {
            launch_m5_svec_steer(eng->d_streams, d_v_slots, 0u, eng->steer_slot_cap,
                                 eng->d_slot_steering, eng->d_steer_bank,
                                 l, /*is_attn=*/true, K, R, H, c.residual_in_fp32, st);
        }
        if (is_moe) {
            if (forked) {
                launch_wide_read_rmsnorm(eng->d_streams, lw.moe_read_logit, lw.pre_moe_ln_w,
                                         eng->d_moe_shared_in, K, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
                cudaEventRecord(ev_join, moe_st);
                cudaStreamWaitEvent(st, ev_join, 0);
                run_shortcut_moe_shared_finish(eng, lw, K, st);
            } else {
                run_shortcut_moe(eng, lw, K, st);
            }
        }
        if (steer_ready && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL)) {
            launch_m5_svec_steer(eng->d_streams, d_v_slots, 0u, eng->steer_slot_cap,
                                 eng->d_slot_steering, eng->d_steer_bank,
                                 l, /*is_attn=*/false, K, R, H, c.residual_in_fp32, st);
        }
    }

    launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                             eng->d_final_hidden, K, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
    launch_lm_head_fp32(eng->d_final_hidden, eng->lm_head, eng->d_logits, K, st);
}

bool ensure_verify_graph(M5Engine* eng, uint32_t K, bool use_sparse_sdsa) {
    if (!eng || !eng->opts.use_cuda_graph || K < 2u || K > M5DecodeGraphCache::MAX_VERIFY_K) return false;
    if (!eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;

    const int mode = use_sparse_sdsa ? 1 : 0;
    M5DecodeGraphSlot& slot = eng->decode_graphs.verify[mode][K];
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!ensure_decode_graph_resources(eng) ||
        !eng->decode_graphs.d_verify_meta ||
        !eng->decode_graphs.h_verify_meta) {
        slot.failed = true;
        return false;
    }

    if (!m5_mtp_arm_verify_checkpoints(eng->mtp, K)) {
        slot.failed = true;
        return false;
    }

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        m5_gdp_disarm_verify_checkpoints();
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    enqueue_verify_step(eng, K, use_sparse_sdsa, cap_st,
                        eng->decode_graphs.moe_stream,
                        eng->decode_graphs.ev_fork,
                        eng->decode_graphs.ev_join);

    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    m5_gdp_disarm_verify_checkpoints();
    if (ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_engine] Verify CUDA Graph capture failed for K=%u (%s); using eager fallback\n",
                     K, use_sparse_sdsa ? "sparse" : "dense");
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    if (ie != cudaSuccess || !slot.exec) {
        cudaGraphDestroy(slot.graph);
        slot.graph  = nullptr;
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_engine] Verify CUDA Graph instantiate failed for K=%u (%s); using eager fallback\n",
                     K, use_sparse_sdsa ? "sparse" : "dense");
        return false;
    }

    if (eng->stream) {
        (void)cudaGraphUpload(slot.exec, eng->stream);
    }
    if (!eng->decode_graphs.in_warmup) {
        eng->lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
    }
    return true;
}

void run_single_slot_layers(M5Engine* eng, uint32_t sess, uint32_t start_pos, uint32_t T,
                            bool dump_layer_debug = false, bool steer_active = false) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const size_t conv_stride = (size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel - 1u);
    const size_t ssm_stride  = (size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim;
    const int32_t* page_table = eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq;
    const bool steer_on = steer_active && eng->steer_bank_ready && eng->d_steer_bank && eng->d_slot_steering;
    cudaStream_t st = eng->stream;

    if (dump_layer_debug) {
        debug_print_streams_stats(st, -1, "embed_streams", eng->d_streams, T, R, H, c.residual_in_fp32);
    }

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);

        if (is_moe) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                     eng->d_moe_routed_in, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }

        launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                 eng->d_x_norm, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, T, false, st);
            launch_gdp_prefill(
                eng->d_mixer_proj, lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                eng->gdp_conv_states[g] + (size_t)sess * conv_stride,
                eng->gdp_ssm_states[g]  + (size_t)sess * ssm_stride,
                eng->d_mixer_tmp, T,
                c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                c.gdp_conv_kernel, c.gdp_num_householder,
                c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, T, false, st);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, T, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf,
                                 T, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, T, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, T, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, T, false, st);
            }

            const bool use_sdsa = (c.index_topk > 0u && lw.has_indexer);
            if (use_sdsa) {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, T, st);
            }

            launch_kv_write_prefill_ex(
                eng->d_k_buf, eng->d_v_buf, use_sdsa ? eng->d_idx_k : nullptr,
                eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                use_sdsa ? eng->idx_k_pools[a] : nullptr,
                (use_sdsa && eng->idx_fp8) ? eng->idx_k_scale_pools[a] : nullptr,
                page_table, start_pos, T,
                M5_KV_PAGE_TOKENS, c.head_dim, c.index_head_dim, eng->kv_fp8, eng->idx_fp8, st);

            if (use_sdsa) {
                launch_sdsa_select_topk_ex(
                    eng->d_idx_q, eng->idx_k_pools[a],
                    eng->idx_fp8 ? eng->idx_k_scale_pools[a] : nullptr,
                    page_table, start_pos, T,
                    M5_KV_PAGE_TOKENS, c.index_head_dim, c.index_topk,
                    eng->d_sdsa_scores, eng->d_sdsa_topk, eng->d_sdsa_counts,
                    eng->idx_fp8, st,
                    lw.idx_multi_head ? eng->d_idx_w : nullptr, lw.idx_n_heads);
            }

            launch_nope_mqa_prefill(
                eng->d_q_buf, eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                page_table,
                use_sdsa ? eng->d_sdsa_topk : nullptr,
                use_sdsa ? eng->d_sdsa_counts : nullptr,
                eng->d_mixer_tmp, start_pos, T,
                c.num_attention_heads, c.head_dim,
                M5_KV_PAGE_TOKENS, c.index_topk,
                1.0f / std::sqrt((float)c.head_dim), eng->kv_fp8, st);

            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, T, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            launch_linear_bf16(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid, T, false, st);
            launch_clamped_relu2_inplace(eng->d_moe_mid, T * c.intermediate_size, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, T, false, st);
        }

        launch_wide_write(eng->d_streams, eng->d_mixer_out,
                          lw.write_logit, lw.retention_logit, c.wide_max_forget,
                          T, R, H, c.residual_in_fp32, st);
        if (steer_on && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL)) {
            launch_m5_svec_steer(eng->d_streams, nullptr, sess, eng->steer_slot_cap,
                                 eng->d_slot_steering, eng->d_steer_bank,
                                 l, /*is_attn=*/true, T, R, H, c.residual_in_fp32, st);
        }

        if (dump_layer_debug) {
            debug_print_bf16_stats(st, (int)l, m5_layer_type_name(lw.type), eng->d_mixer_out, T, H);
        }

        if (is_moe) {
            run_shortcut_moe(eng, lw, T, st);
            if (dump_layer_debug) {
                debug_print_bf16_stats(st, (int)l, "shortcut_moe_out", eng->d_moe_out, T, H);
                debug_print_moe_router(st, (int)l, eng->d_topk_ids, eng->d_topk_w, T, c.num_experts_per_tok);
            }
        }
        if (steer_on && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL)) {
            launch_m5_svec_steer(eng->d_streams, nullptr, sess, eng->steer_slot_cap,
                                 eng->d_slot_steering, eng->d_steer_bank,
                                 l, /*is_attn=*/false, T, R, H, c.residual_in_fp32, st);
        }

        if (dump_layer_debug) {
            debug_print_streams_stats(st, (int)l, "post_layer_streams", eng->d_streams, T, R, H, c.residual_in_fp32);
        }
    }

    launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                             eng->d_final_hidden, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
    if (dump_layer_debug) {
        debug_print_bf16_stats(st, (int)c.num_hidden_layers, "final_norm", eng->d_final_hidden, T, H);
    }
}

size_t kv_pg_data_b(const M5ModelConfig& c, bool fp8) {
    return (size_t)M5_KV_PAGE_TOKENS * c.head_dim * (fp8 ? 1u : 2u);
}

} /* anonymous namespace */

/* ============================================================================
 * Queries, Stream & Slot / Page Management
 * ============================================================================ */

const M5ModelConfig* m5_engine_config(const M5Engine* eng) { return eng ? &eng->cfg : nullptr; }
double m5_engine_gpu_allocated_gb(const M5Engine* eng) {
    if (!eng) return 0.0;
    double gb = (double)eng->gpu_bytes / (1024.0 * 1024.0 * 1024.0);
    if (eng->mtp)    gb += m5_mtp_gpu_allocated_gb(eng->mtp);
    if (eng->vision) gb += m5_vision_gpu_allocated_gb(eng->vision);
    return gb;
}
uint32_t m5_engine_max_batch(const M5Engine* eng)         { return eng ? eng->opts.max_batch : 0u; }
uint32_t m5_engine_max_ctx(const M5Engine* eng)           { return eng ? eng->opts.max_ctx : 0u; }
uint32_t m5_engine_prefill_chunk_cap(const M5Engine* eng) { return eng ? eng->opts.prefill_chunk : 0u; }
bool     m5_engine_is_paged_kv(const M5Engine* eng)       { return eng && eng->opts.paged_kv; }
uint32_t m5_engine_kv_pool_pages(const M5Engine* eng)     { return eng ? eng->kv_pool_pages : 0u; }
uint32_t m5_engine_max_pages_per_seq(const M5Engine* eng) { return eng ? eng->max_pages_per_seq : 0u; }
bool     m5_engine_is_kv_fp8(const M5Engine* eng)         { return eng && eng->kv_fp8; }
M5DenseQuantMode m5_engine_dense_mode(const M5Engine* eng) { return eng ? eng->opts.dense_mode : M5_DENSE_AUTO; }
bool     m5_engine_has_sdsa(const M5Engine* eng)          { return eng && eng->cfg.index_topk > 0u; }
M5WeightFormat m5_engine_expert_format(const M5Engine* eng) { return eng ? eng->expert_format : M5_WEIGHT_BF16; }
bool     m5_engine_has_mtp(const M5Engine* eng)           { return eng && eng->mtp && m5_mtp_is_ready(eng->mtp); }
uint32_t m5_engine_mtp_depth(const M5Engine* eng)         { return m5_engine_has_mtp(eng) ? m5_mtp_depth(eng->mtp) : 0u; }
bool     m5_engine_mtp_adaptive(const M5Engine* eng)      { return m5_engine_has_mtp(eng) && m5_mtp_is_adaptive(eng->mtp); }
uint32_t m5_engine_mtp_slot_pos(const M5Engine* eng, uint32_t sess) {
    return m5_engine_has_mtp(eng) ? m5_mtp_slot_pos(eng->mtp, sess) : 0u;
}
bool     m5_engine_use_suffix(const M5Engine* eng)        { return eng && eng->opts.use_suffix; }
bool     m5_engine_has_vision(const M5Engine* eng)        { return eng && eng->vision && m5_vision_is_ready(eng->vision); }
bool     m5_engine_vision_is_fp8(const M5Engine* eng)     { return m5_engine_has_vision(eng) && m5_vision_is_fp8(eng->vision); }
bool m5_engine_ensure_graph_resources(M5Engine* eng) {
    return ensure_decode_graph_resources(eng);
}

bool m5_engine_warmup_serving_graphs(M5Engine* eng, double* out_warmup_ms) {
    if (out_warmup_ms) *out_warmup_ms = 0.0;
    if (!eng) return false;
    if (!eng->opts.use_cuda_graph) return true;

    const auto t0 = std::chrono::steady_clock::now();
    if (!ensure_decode_graph_resources(eng)) return false;

    /* Ensure dummy warmup KV page(s) are physically backed before graph capture/upload. */
    if (eng->kv_pool_pages > 0u) {
        if (!m5_vmm_ensure_kv_pages_mapped(eng, 1u, eng->stream)) return false;
        if (!m5_vmm_ensure_session_kv_mapped(eng, 0u, 1u, eng->stream)) return false;
    }

    /* Pre-zero transient per-step input buffers (never touches session KV/GDP state). */
    const uint32_t max_b = eng->opts.max_batch;
    if (eng->d_token_ids) cudaMemsetAsync(eng->d_token_ids, 0, (size_t)std::max(max_b, M5DecodeGraphCache::MAX_VERIFY_K) * sizeof(int32_t), eng->stream);
    if (eng->d_slot_ids)  cudaMemsetAsync(eng->d_slot_ids,  0, (size_t)max_b * sizeof(uint32_t), eng->stream);
    if (eng->d_positions) cudaMemsetAsync(eng->d_positions, 0, (size_t)max_b * sizeof(uint32_t), eng->stream);
    if (eng->d_seq_lens)  cudaMemsetAsync(eng->d_seq_lens,  0, (size_t)max_b * sizeof(uint32_t), eng->stream);
    if (eng->d_sampling)  cudaMemsetAsync(eng->d_sampling,  0, (size_t)max_b * sizeof(M5SamplingParams), eng->stream);
    if (eng->decode_graphs.d_verify_meta) {
        cudaMemsetAsync(eng->decode_graphs.d_verify_meta, 0, 12u * sizeof(uint32_t), eng->stream);
    }
    cudaStreamSynchronize(eng->stream);

    struct WarmupGuard {
        M5Engine* e;
        explicit WarmupGuard(M5Engine* eng_) : e(eng_) { e->decode_graphs.in_warmup = true; }
        ~WarmupGuard() { e->decode_graphs.in_warmup = false; }
    } guard(eng);

    const uint32_t cap_b = std::min(max_b, M5DecodeGraphCache::MAX_GRAPH_B);
    const uint32_t full_cap = std::min(cap_b, 32u);
    const bool capture_sparse = engine_has_sdsa_layers(eng) && (eng->opts.max_ctx > eng->cfg.index_topk);

    bool ok = true;
    /* Pre-capture every active batch size B = 1..min(max_batch, 32) so c1 AR and c1..c32
     * continuous-batching serving waves (including partial drain waves) incur 0 lazy captures. */
    for (uint32_t b = 1u; b <= full_cap; ++b) {
        if (!ensure_decode_graph(eng, b, false)) ok = false;
        if (capture_sparse && !ensure_decode_graph(eng, b, true)) ok = false;
    }
    if (cap_b > 32u) {
        if (cap_b >= 64u) {
            if (!ensure_decode_graph(eng, 64u, false)) ok = false;
            if (capture_sparse && !ensure_decode_graph(eng, 64u, true)) ok = false;
        }
        if (cap_b != 64u) {
            if (!ensure_decode_graph(eng, cap_b, false)) ok = false;
            if (capture_sparse && !ensure_decode_graph(eng, cap_b, true)) ok = false;
        }
    }

    /* Pre-capture Fork-Join K = 2..1+mtp_depth verify graphs AND greedy+stochastic kd = 1..mtp_depth
     * MTP draft graphs (never executes kernels, leaving KV/GDP/MTP state 100% pristine and
     * lazy_graph_captures == 0). */
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        const uint32_t max_vk = std::min(1u + m5_mtp_depth(eng->mtp), M5DecodeGraphCache::MAX_VERIFY_K);
        for (uint32_t k = 2u; k <= max_vk; ++k) {
            if (!ensure_verify_graph(eng, k, false)) ok = false;
            if (capture_sparse && !ensure_verify_graph(eng, k, true)) ok = false;
        }
        if (!m5_mtp_warmup_draft_graphs(eng, eng->mtp)) ok = false;
    }

    /* Warm cuBLASLt Tensor Core prefill handle, workspace, and dequant staging buffer on pure
     * scratch tensors (never touches session KV or GDP state) so the very first prefill chunk
     * pays 0 cold cuBLASLt init / kernel-load latency (~1.2s stall eliminated). */
    if (eng->max_work_tokens >= 16u && eng->d_x_norm && eng->d_mixer_proj && !eng->layers.empty()) {
        const M5ModelConfig& c = eng->cfg;
        const uint32_t warm_T = 16u;
        cudaMemsetAsync(eng->d_x_norm, 0, (size_t)warm_T * c.hidden_size * sizeof(__nv_bfloat16), eng->stream);
        bool warmed_linear = false;
        bool warmed_router = false;
        for (const M5LayerWeights& lw : eng->layers) {
            if (!warmed_linear) {
                const M5LinearWeight* w_ptr = nullptr;
                if ((lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) && lw.gdp_in_proj.data) {
                    w_ptr = &lw.gdp_in_proj;
                } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
                    if (lw.fused_qkv && lw.qkv_proj.data) w_ptr = &lw.qkv_proj;
                    else if (!lw.fused_qkv && lw.q_proj.data) w_ptr = &lw.q_proj;
                }
                if (w_ptr && w_ptr->cols == c.hidden_size && w_ptr->rows >= 16u) {
                    launch_linear_bf16(eng->d_x_norm, *w_ptr, eng->d_mixer_proj, warm_T, false, eng->stream);
                    warmed_linear = true;
                }
            }
            if (!warmed_router &&
                (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) &&
                (lw.gate_w_bf16 || lw.gate_w_fp32) &&
                eng->d_topk_ids && eng->d_topk_w) {
                launch_m5_moe_router(
                    eng->d_x_norm, lw.gate_w_bf16, lw.gate_w_fp32, lw.e_score_bias,
                    eng->d_topk_ids, eng->d_topk_w,
                    warm_T, c.hidden_size, c.n_routed_experts, c.num_experts_per_tok,
                    c.routed_scaling_factor, c.router_bias_space, eng->stream);
                warmed_router = true;
            }
            if (warmed_linear && warmed_router) break;
        }
    }

    cudaStreamSynchronize(eng->stream);
    eng->lazy_graph_captures.store(0ull, std::memory_order_relaxed);
    if (out_warmup_ms) {
        *out_warmup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

uint64_t m5_engine_lazy_graph_captures(const M5Engine* eng) {
    return eng ? eng->lazy_graph_captures.load(std::memory_order_relaxed) : 0ull;
}

void m5_engine_sync_stream(M5Engine* eng) {
    if (eng && eng->stream) cudaStreamSynchronize(eng->stream);
}

void m5_engine_reset_session(M5Engine* eng, uint32_t sess) {
    if (!eng || sess >= eng->opts.max_batch) return;
    eng->sess_pos[sess] = 0u;
    eng->suffix_indices[sess].reset();
    const size_t conv_b = (size_t)eng->cfg.gdp_conv_dim() * (eng->cfg.gdp_conv_kernel - 1u) * sizeof(__nv_bfloat16);
    const size_t ssm_b  = (size_t)eng->cfg.gdp_num_heads * eng->cfg.gdp_key_head_dim * eng->cfg.gdp_head_dim * sizeof(float);
    for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
        cudaMemsetAsync(reinterpret_cast<uint8_t*>(eng->gdp_conv_states[g]) + (size_t)sess * conv_b, 0, conv_b, eng->stream);
        cudaMemsetAsync(reinterpret_cast<uint8_t*>(eng->gdp_ssm_states[g])  + (size_t)sess * ssm_b,  0, ssm_b,  eng->stream);
    }
    if (eng->d_seen_mask && eng->seen_mask_words > 0u) {
        cudaMemsetAsync(eng->d_seen_mask + (size_t)sess * eng->seen_mask_words, 0,
                        eng->seen_mask_words * sizeof(uint32_t), eng->stream);
    }
    if (eng->mtp) m5_mtp_reset_slot(eng->mtp, sess);
}

uint32_t m5_engine_session_pos(const M5Engine* eng, uint32_t sess) {
    return (eng && sess < eng->opts.max_batch) ? eng->sess_pos[sess] : 0u;
}

bool m5_engine_set_session_pages(M5Engine* eng, uint32_t sess, const int32_t* pages, uint32_t num_pages) {
    if (!eng || sess >= eng->opts.max_batch || num_pages > eng->max_pages_per_seq) return false;
    uint32_t max_phys_plus_1 = 0u;
    int32_t* h_row = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
    for (uint32_t i = 0u; i < eng->max_pages_per_seq; ++i) {
        const int32_t pid = (i < num_pages && pages) ? pages[i] : -1;
        h_row[i] = pid;
        if (pid >= 0 && (uint32_t)pid < eng->kv_pool_pages) {
            const uint32_t end_p = (uint32_t)pid + 1u;
            if (end_p > max_phys_plus_1) max_phys_plus_1 = end_p;
        }
    }
    if (max_phys_plus_1 > 0u && !m5_vmm_ensure_kv_pages_mapped(eng, max_phys_plus_1, eng->stream)) {
        return false;
    }
    cudaMemcpyAsync(eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq,
                    h_row, eng->max_pages_per_seq * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream);
    return true;
}

bool m5_engine_copy_kv_page(M5Engine* eng, int32_t dst_page, int32_t src_page) {
    if (!eng || dst_page < 0 || src_page < 0 ||
        (uint32_t)dst_page >= eng->kv_pool_pages || (uint32_t)src_page >= eng->kv_pool_pages) {
        return false;
    }
    const uint32_t need_pages = (uint32_t)std::max(dst_page, src_page) + 1u;
    if (!m5_vmm_ensure_kv_pages_mapped(eng, need_pages, eng->stream)) {
        return false;
    }
    const size_t data_b      = kv_pg_data_b(eng->cfg, eng->kv_fp8);
    const size_t scale_b     = eng->kv_fp8 ? (size_t)M5_KV_PAGE_TOKENS * (eng->cfg.head_dim / 32u) * sizeof(float) : 0u;
    const size_t idx_b       = (eng->cfg.index_topk > 0u)
                                   ? (size_t)M5_KV_PAGE_TOKENS * eng->cfg.index_head_dim * (eng->idx_fp8 ? 1u : 2u)
                                   : 0u;
    const size_t idx_scale_b = (eng->cfg.index_topk > 0u && eng->idx_fp8)
                                   ? (size_t)M5_KV_PAGE_TOKENS * (eng->cfg.index_head_dim / 32u) * sizeof(float)
                                   : 0u;

    for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
        cudaMemcpyAsync(static_cast<uint8_t*>(eng->k_pools[a]) + (size_t)dst_page * data_b,
                        static_cast<const uint8_t*>(eng->k_pools[a]) + (size_t)src_page * data_b,
                        data_b, cudaMemcpyDeviceToDevice, eng->stream);
        cudaMemcpyAsync(static_cast<uint8_t*>(eng->v_pools[a]) + (size_t)dst_page * data_b,
                        static_cast<const uint8_t*>(eng->v_pools[a]) + (size_t)src_page * data_b,
                        data_b, cudaMemcpyDeviceToDevice, eng->stream);
        if (scale_b > 0u) {
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->k_scale_pools[a]) + (size_t)dst_page * scale_b,
                            reinterpret_cast<const uint8_t*>(eng->k_scale_pools[a]) + (size_t)src_page * scale_b,
                            scale_b, cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->v_scale_pools[a]) + (size_t)dst_page * scale_b,
                            reinterpret_cast<const uint8_t*>(eng->v_scale_pools[a]) + (size_t)src_page * scale_b,
                            scale_b, cudaMemcpyDeviceToDevice, eng->stream);
        }
        if (idx_b > 0u) {
            cudaMemcpyAsync(static_cast<uint8_t*>(eng->idx_k_pools[a]) + (size_t)dst_page * idx_b,
                            static_cast<const uint8_t*>(eng->idx_k_pools[a]) + (size_t)src_page * idx_b,
                            idx_b, cudaMemcpyDeviceToDevice, eng->stream);
        }
        if (idx_scale_b > 0u) {
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->idx_k_scale_pools[a]) + (size_t)dst_page * idx_scale_b,
                            reinterpret_cast<const uint8_t*>(eng->idx_k_scale_pools[a]) + (size_t)src_page * idx_scale_b,
                            idx_scale_b, cudaMemcpyDeviceToDevice, eng->stream);
        }
    }
    return true;
}

void m5_engine_suffix_reset_slot(M5Engine* eng, uint32_t sess) {
    if (eng && sess < eng->opts.max_batch) eng->suffix_indices[sess].reset();
}
void m5_engine_suffix_observe_slot(M5Engine* eng, uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n) {
    if (eng && sess < eng->opts.max_batch) eng->suffix_indices[sess].append(start_pos, tokens, n);
}
bool m5_engine_suffix_batch_has_match(const M5Engine* eng, uint32_t B, const uint32_t* slot_ids) {
    if (!eng || !eng->opts.use_suffix || !slot_ids) return false;
    for (uint32_t i = 0u; i < B; ++i) {
        if (slot_ids[i] < eng->opts.max_batch && eng->suffix_indices[slot_ids[i]].lookup(1).count > 0) return true;
    }
    return false;
}

/* ============================================================================
 * Prefill, Verify & Batched Decode Execution
 * ============================================================================ */

bool m5_engine_prefill_chunk_multimodal(M5Engine* eng,
                                        uint32_t sess,
                                        const int32_t* tokens,
                                        uint32_t T,
                                        const sparkles::ImageSpanPayload* images,
                                        uint32_t num_images,
                                        uint32_t prompt_tok_offset,
                                        bool compute_next_token,
                                        const M5SamplingParams* sampling,
                                        int32_t* next_token_out,
                                        bool init_spec_slot0) {
    (void)init_spec_slot0;
    if (!eng || sess >= eng->opts.max_batch || !tokens || T == 0u || T > eng->max_work_tokens) return false;
    const uint32_t start_pos = eng->sess_pos[sess];
    if (start_pos + T > eng->opts.max_ctx) return false;

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    if (!m5_vmm_ensure_session_kv_mapped(eng, sess, start_pos + T, st)) return false;

    cudaMemcpyAsync(eng->d_token_ids, tokens, T * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 T, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);

    if (num_images > 0u && images && eng->vision && m5_vision_is_ready(eng->vision)) {
        for (uint32_t im = 0u; im < num_images; ++im) {
            const uint32_t img_start = images[im].meta.tok_offset;
            const uint32_t img_len   = images[im].meta.tok_len;
            if (img_len == 0u) continue;
            const uint32_t gh = images[im].meta.grid_h;
            const uint32_t gw = images[im].meta.grid_w;
            /* Account for [IMG_BREAK] / [IMG_END] delimiters emitted after each row. */
            const uint32_t span_len = (gh > 0u && gw > 0u)
                ? std::max(img_len, gh * (gw + 1u))
                : img_len;
            const uint32_t img_end = img_start + span_len;
            const uint32_t chunk_end = prompt_tok_offset + T;
            if (img_end <= prompt_tok_offset || img_start >= chunk_end) continue;

            __nv_bfloat16* d_vis_buf = eng->d_x_norm;
            __nv_bfloat16* d_vis_tmp = nullptr;
            if (img_len > eng->max_work_tokens) {
                if (cudaMalloc(&d_vis_tmp, (size_t)img_len * c.hidden_size * sizeof(__nv_bfloat16)) != cudaSuccess) {
                    return false;
                }
                d_vis_buf = d_vis_tmp;
            }

            uint32_t encoded_toks = 0u;
            if (m5_vision_encode_to_gpu(eng->vision, images[im], d_vis_buf,
                                        &encoded_toks, st) && encoded_toks > 0u) {
                const uint32_t max_vis = std::min(encoded_toks, img_len);
                /* Compute starting vision-token index if this chunk starts mid-image. */
                uint32_t vis_idx = 0u;
                if (prompt_tok_offset > img_start && gw > 0u) {
                    const uint32_t rel = prompt_tok_offset - img_start;
                    const uint32_t row_stride = gw + 1u;
                    vis_idx = (rel / row_stride) * gw + std::min(rel % row_stride, gw);
                }
                const uint32_t t_begin = (img_start > prompt_tok_offset) ? (img_start - prompt_tok_offset) : 0u;
                const uint32_t t_end   = std::min(T, img_end - prompt_tok_offset);

                /* Scatter only into [IMG] token runs so [IMG_BREAK] / [IMG_END] stay intact. */
                uint32_t t = t_begin;
                while (t < t_end && vis_idx < max_vis) {
                    if (tokens[t] != c.image_token_id) {
                        ++t;
                        continue;
                    }
                    const uint32_t run_start = t;
                    uint32_t run_len = 0u;
                    while (t < t_end && vis_idx + run_len < max_vis && tokens[t] == c.image_token_id) {
                        ++t;
                        ++run_len;
                    }
                    launch_scatter_vision_to_streams(
                        d_vis_buf + (size_t)vis_idx * c.hidden_size,
                        eng->d_streams, run_start, run_len,
                        c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
                    vis_idx += run_len;
                }
            }
            if (d_vis_tmp) {
                cudaStreamSynchronize(st);
                cudaFree(d_vis_tmp);
            }
        }
    }

    const bool dbg_layers = g_m5_debug_layers.load(std::memory_order_relaxed) && compute_next_token;
    const bool steer_prefill = eng->sync_slot_steering_async(1u, &sess, /*for_prefill=*/true);
    run_single_slot_layers(eng, sess, start_pos, T, dbg_layers, steer_prefill);
    eng->sess_pos[sess] = start_pos + T;

    const __nv_bfloat16* d_last_h = eng->d_final_hidden + (size_t)(T - 1u) * c.hidden_size;
    cudaMemcpyAsync(eng->d_slot_hidden + (size_t)sess * c.hidden_size, d_last_h,
                    c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        if (!m5_mtp_ingest_prefill_chunk(eng, eng->mtp, sess, start_pos,
                                         eng->d_token_ids, eng->d_final_hidden, T)) {
            return false;
        }
    }

    if (compute_next_token) {
        launch_lm_head_fp32(d_last_h, eng->lm_head, eng->d_logits, 1u, st);
        cudaMemcpyAsync(eng->d_last_logits + (size_t)sess * c.vocab_size, eng->d_logits,
                        c.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
        M5SamplingParams sp = sampling ? *sampling : M5SamplingParams{};
        cudaMemcpyAsync(eng->d_sampling, &sp, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(eng->d_slot_ids, &sess, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
        launch_sample_tokens(eng->d_logits, 1u, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                             eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
        int32_t tok = 0;
        cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        if (next_token_out) *next_token_out = tok;
    }
    return true;
}

bool m5_engine_prefill_chunk(M5Engine* eng, uint32_t sess, const int32_t* tokens, uint32_t T,
                             bool compute_next_token, const M5SamplingParams* sampling,
                             int32_t* next_token_out, bool init_spec_slot0) {
    return m5_engine_prefill_chunk_multimodal(eng, sess, tokens, T, nullptr, 0u, 0u,
                                              compute_next_token, sampling, next_token_out, init_spec_slot0);
}

namespace {

/* True ragged super-batch prefill across `n_items >= 2` text-only distinct-slot items whose
 * total token count fits in `eng->max_work_tokens`. Streams all dense projections, Shortcut MoE
 * (512 MXFP4 experts), wide residual ops, and LM head ONCE per layer while preserving 100%
 * isolated per-slot GDP recurrent states and paged KV caches. */
bool run_ragged_prefill_superbatch(M5Engine* eng,
                                   uint32_t n_items,
                                   const M5RaggedChunkItem* items,
                                   int32_t* next_tokens_out) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const uint32_t gdp_in_dim  = c.gdp_in_proj_dim();
    const uint32_t gdp_val_dim = c.gdp_value_dim();
    const size_t conv_stride = (size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel - 1u);
    const size_t ssm_stride  = (size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim;
    cudaStream_t st = eng->stream;

    std::vector<uint32_t> offsets(n_items, 0u);
    std::vector<uint32_t> start_pos(n_items, 0u);
    uint32_t T_total = 0u;
    bool any_sparse = false;
    for (uint32_t i = 0u; i < n_items; ++i) {
        const uint32_t s = items[i].sess;
        const uint32_t L = items[i].tok_len;
        if (s >= eng->opts.max_batch || !items[i].tokens || L == 0u) return false;
        const uint32_t sp = eng->sess_pos[s];
        if (sp + L > eng->opts.max_ctx) return false;
        if (!m5_vmm_ensure_session_kv_mapped(eng, s, sp + L, st)) return false;
        offsets[i]   = T_total;
        start_pos[i] = sp;
        T_total     += L;
        if (c.index_topk > 0u && sp + L > c.index_topk) any_sparse = true;
    }
    if (T_total == 0u || T_total > eng->max_work_tokens) return false;

    std::vector<int32_t> h_toks(T_total, 0);
    std::vector<uint32_t> item_slots(n_items, 0u);
    for (uint32_t i = 0u; i < n_items; ++i) {
        item_slots[i] = items[i].sess;
        std::memcpy(h_toks.data() + offsets[i], items[i].tokens,
                    (size_t)items[i].tok_len * sizeof(int32_t));
    }
    const bool steer_prefill = eng->sync_slot_steering_async(n_items, item_slots.data(), /*for_prefill=*/true);
    const bool steer_on = steer_prefill && eng->d_ragged_tok_slots && eng->d_steer_bank && eng->d_slot_steering;
    if (steer_on) {
        std::vector<uint32_t> h_tok_slots(T_total, 0u);
        for (uint32_t i = 0u; i < n_items; ++i) {
            std::fill_n(h_tok_slots.data() + offsets[i], items[i].tok_len, items[i].sess);
        }
        cudaMemcpyAsync(eng->d_ragged_tok_slots, h_tok_slots.data(),
                        (size_t)T_total * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    }
    cudaMemcpyAsync(eng->d_token_ids, h_toks.data(), (size_t)T_total * sizeof(int32_t),
                    cudaMemcpyHostToDevice, st);
    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 T_total, R, H, c.residual_in_fp32, st);

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);

        if (is_moe) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                     eng->d_moe_routed_in, T_total, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }
        launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                 eng->d_x_norm, T_total, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, T_total, false, st);
            for (uint32_t i = 0u; i < n_items; ++i) {
                const uint32_t s = items[i].sess;
                const uint32_t L = items[i].tok_len;
                const uint32_t off = offsets[i];
                launch_gdp_prefill(
                    eng->d_mixer_proj + (size_t)off * gdp_in_dim,
                    lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                    eng->gdp_conv_states[g] + (size_t)s * conv_stride,
                    eng->gdp_ssm_states[g]  + (size_t)s * ssm_stride,
                    eng->d_mixer_tmp + (size_t)off * gdp_val_dim, L,
                    c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                    c.gdp_conv_kernel, c.gdp_num_householder,
                    c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
            }
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, T_total, false, st);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, T_total, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf,
                                 T_total, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, T_total, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, T_total, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, T_total, false, st);
            }

            const bool use_sdsa = (c.index_topk > 0u && lw.has_indexer);
            if (use_sdsa) {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, T_total, st, /*k_only=*/!any_sparse);
            }

            const uint32_t idx_q_stride = (lw.idx_multi_head ? lw.idx_n_heads : 1u) * c.index_head_dim;
            const float attn_scale = 1.0f / std::sqrt((float)c.head_dim);
            for (uint32_t i = 0u; i < n_items; ++i) {
                const uint32_t s = items[i].sess;
                const uint32_t L = items[i].tok_len;
                const uint32_t off = offsets[i];
                const uint32_t sp  = start_pos[i];
                const int32_t* page_table = eng->d_page_tables + (size_t)s * eng->max_pages_per_seq;

                launch_kv_write_prefill_ex(
                    eng->d_k_buf + (size_t)off * c.head_dim,
                    eng->d_v_buf + (size_t)off * c.head_dim,
                    use_sdsa ? (eng->d_idx_k + (size_t)off * c.index_head_dim) : nullptr,
                    eng->k_pools[a], eng->v_pools[a],
                    eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                    eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                    use_sdsa ? eng->idx_k_pools[a] : nullptr,
                    (use_sdsa && eng->idx_fp8) ? eng->idx_k_scale_pools[a] : nullptr,
                    page_table, sp, L,
                    M5_KV_PAGE_TOKENS, c.head_dim, c.index_head_dim, eng->kv_fp8, eng->idx_fp8, st);

                const bool item_sparse = use_sdsa && (sp + L > c.index_topk);
                if (item_sparse) {
                    launch_sdsa_select_topk_ex(
                        eng->d_idx_q + (size_t)off * idx_q_stride,
                        eng->idx_k_pools[a],
                        eng->idx_fp8 ? eng->idx_k_scale_pools[a] : nullptr,
                        page_table, sp, L,
                        M5_KV_PAGE_TOKENS, c.index_head_dim, c.index_topk,
                        eng->d_sdsa_scores, eng->d_sdsa_topk, eng->d_sdsa_counts,
                        eng->idx_fp8, st,
                        lw.idx_multi_head ? (eng->d_idx_w + (size_t)off * lw.idx_n_heads) : nullptr,
                        lw.idx_n_heads);
                }

                launch_nope_mqa_prefill(
                    eng->d_q_buf + (size_t)off * q_dim,
                    eng->k_pools[a], eng->v_pools[a],
                    eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                    eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                    page_table,
                    item_sparse ? eng->d_sdsa_topk : nullptr,
                    item_sparse ? eng->d_sdsa_counts : nullptr,
                    eng->d_mixer_tmp + (size_t)off * q_dim, sp, L,
                    c.num_attention_heads, c.head_dim,
                    M5_KV_PAGE_TOKENS, c.index_topk,
                    attn_scale, eng->kv_fp8, st);
            }
            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, T_total, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            launch_linear_bf16(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid, T_total, false, st);
            launch_clamped_relu2_inplace(eng->d_moe_mid, T_total * c.intermediate_size, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, T_total, false, st);
        }

        launch_wide_write(eng->d_streams, eng->d_mixer_out,
                          lw.write_logit, lw.retention_logit, c.wide_max_forget,
                          T_total, R, H, c.residual_in_fp32, st);
        if (steer_on && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL)) {
            launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                 eng->d_slot_steering, eng->d_steer_bank,
                                 l, /*is_attn=*/true, T_total, R, H, c.residual_in_fp32, st);
        }
        if (is_moe) {
            run_shortcut_moe(eng, lw, T_total, st);
        }
        if (steer_on && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL)) {
            launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                 eng->d_slot_steering, eng->d_steer_bank,
                                 l, /*is_attn=*/false, T_total, R, H, c.residual_in_fp32, st);
        }
    }

    launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                             eng->d_final_hidden, T_total, R, H, c.rms_norm_eps, c.residual_in_fp32, st);

    std::vector<uint32_t>         comp_slots;
    std::vector<M5SamplingParams> comp_sp;
    std::vector<uint32_t>         comp_item_idx;
    comp_slots.reserve(n_items);
    comp_sp.reserve(n_items);
    comp_item_idx.reserve(n_items);

    const bool has_mtp = (eng->mtp && m5_mtp_is_ready(eng->mtp));
    for (uint32_t i = 0u; i < n_items; ++i) {
        const uint32_t s = items[i].sess;
        const uint32_t L = items[i].tok_len;
        eng->sess_pos[s] = start_pos[i] + L;

        const __nv_bfloat16* d_last_h = eng->d_final_hidden + (size_t)(offsets[i] + L - 1u) * H;
        cudaMemcpyAsync(eng->d_slot_hidden + (size_t)s * H, d_last_h,
                        (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
        if (has_mtp) {
            if (!m5_mtp_ingest_prefill_chunk(eng, eng->mtp, s, start_pos[i],
                                             eng->d_token_ids + offsets[i],
                                             eng->d_final_hidden + (size_t)offsets[i] * H, L)) {
                return false;
            }
        }
        if (items[i].compute_next_token) {
            const uint32_t b = (uint32_t)comp_slots.size();
            cudaMemcpyAsync(eng->d_x_norm + (size_t)b * H, d_last_h,
                            (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
            comp_slots.push_back(s);
            comp_sp.push_back(items[i].sampling);
            comp_item_idx.push_back(i);
        } else if (next_tokens_out) {
            next_tokens_out[i] = 0;
        }
    }

    const uint32_t B_comp = (uint32_t)comp_slots.size();
    if (B_comp > 0u) {
        launch_lm_head_fp32(eng->d_x_norm, eng->lm_head, eng->d_logits, B_comp, st);
        cudaMemcpyAsync(eng->d_slot_ids, comp_slots.data(), B_comp * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(eng->d_sampling, comp_sp.data(), B_comp * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        launch_scatter_slot_logits(eng->d_logits, eng->d_last_logits, eng->d_slot_ids, B_comp, c.vocab_size, st);
        launch_sample_tokens(eng->d_logits, B_comp, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                             eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
        std::vector<int32_t> h_out(B_comp, 0);
        cudaMemcpyAsync(h_out.data(), eng->d_out_tokens, B_comp * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        if (next_tokens_out) {
            for (uint32_t b = 0u; b < B_comp; ++b) {
                next_tokens_out[comp_item_idx[b]] = h_out[b];
            }
        }
    }
    return true;
}

} /* anonymous namespace */

bool m5_engine_prefill_ragged(M5Engine* eng, uint32_t n_items, const M5RaggedChunkItem* items,
                              int32_t* next_tokens_out) {
    if (!eng || !items) return false;
    if (n_items == 0u) return true;

    const bool debug_on = g_m5_debug_layers.load(std::memory_order_relaxed);
    std::vector<uint8_t> slot_seen(eng->opts.max_batch, 0u);

    uint32_t i = 0u;
    while (i < n_items) {
        /* Pack the longest contiguous run of text-only distinct-slot items fitting in max_work_tokens. */
        const bool can_start = !debug_on && (items[i].num_images == 0u) &&
                               (items[i].sess < eng->opts.max_batch) &&
                               (items[i].tok_len > 0u) &&
                               (items[i].tok_len <= eng->max_work_tokens);
        if (can_start) {
            std::fill(slot_seen.begin(), slot_seen.end(), 0u);
            uint32_t run_end = i;
            uint32_t sum_tok = 0u;
            while (run_end < n_items) {
                const M5RaggedChunkItem& it = items[run_end];
                if (it.num_images != 0u || it.sess >= eng->opts.max_batch || it.tok_len == 0u) break;
                if (slot_seen[it.sess]) break;
                if (sum_tok + it.tok_len > eng->max_work_tokens) break;
                slot_seen[it.sess] = 1u;
                sum_tok += it.tok_len;
                ++run_end;
            }
            const uint32_t run_len = run_end - i;
            if (run_len >= 2u) {
                if (!run_ragged_prefill_superbatch(
                        eng, run_len, items + i,
                        next_tokens_out ? (next_tokens_out + i) : nullptr)) {
                    return false;
                }
                i = run_end;
                continue;
            }
        }

        int32_t tok = 0;
        if (!m5_engine_prefill_chunk_multimodal(
                eng, items[i].sess, items[i].tokens, items[i].tok_len,
                items[i].images, items[i].num_images, items[i].prompt_tok_offset,
                items[i].compute_next_token, &items[i].sampling,
                items[i].compute_next_token ? &tok : nullptr, items[i].init_spec)) {
            return false;
        }
        if (next_tokens_out) next_tokens_out[i] = tok;
        ++i;
    }
    return true;
}

bool m5_engine_forward_verify_slot(M5Engine* eng, uint32_t sess, const int32_t* tokens, uint32_t K,
                                   float* d_logits_out, __nv_bfloat16* d_hidden_out,
                                   const int32_t* d_tokens_in) {
    if (!eng || sess >= eng->opts.max_batch || (!tokens && !d_tokens_in) ||
        K == 0u || K > eng->max_work_tokens) {
        return false;
    }
    const uint32_t start_pos = eng->sess_pos[sess];
    if (start_pos + K > eng->opts.max_ctx) return false;

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    if (!m5_vmm_ensure_session_kv_mapped(eng, sess, start_pos + K, st)) return false;

    const bool need_sparse  = engine_has_sdsa_layers(eng) && (start_pos + K > c.index_topk);
    const bool debug_on     = g_m5_debug_layers.load(std::memory_order_relaxed);
    const bool steer_verify = eng->sync_slot_steering_async(1u, &sess, /*for_prefill=*/false);
    const bool can_graph    = eng->opts.use_cuda_graph && !debug_on && (sess == 0u) &&
                              (K >= 2u) && (K <= M5DecodeGraphCache::MAX_VERIFY_K) &&
                              eng->mtp && m5_mtp_is_ready(eng->mtp);

    if (can_graph && ensure_verify_graph(eng, K, need_sparse)) {
        M5DecodeGraphCache& gc = eng->decode_graphs;
        if (d_tokens_in) {
            cudaMemcpyAsync(eng->d_token_ids, d_tokens_in, K * sizeof(int32_t),
                            cudaMemcpyDeviceToDevice, st);
        } else if (gc.h_verify_toks) {
            std::memcpy(gc.h_verify_toks, tokens, K * sizeof(int32_t));
            cudaMemcpyAsync(eng->d_token_ids, gc.h_verify_toks, K * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
        } else {
            cudaMemcpyAsync(eng->d_token_ids, tokens, K * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
        }

        for (uint32_t i = 0u; i < K; ++i) {
            gc.h_verify_meta[i]      = sess;
            gc.h_verify_meta[4u + i] = start_pos + i;
            gc.h_verify_meta[8u + i] = start_pos + i + 1u;
        }
        cudaMemcpyAsync(gc.d_verify_meta, gc.h_verify_meta, 12u * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, st);

        const int mode = need_sparse ? 1 : 0;
        if (cudaGraphLaunch(gc.verify[mode][K].exec, st) != cudaSuccess) {
            return false;
        }
        eng->sess_pos[sess] = start_pos + K;

        if (d_hidden_out && d_hidden_out != eng->d_final_hidden) {
            cudaMemcpyAsync(d_hidden_out, eng->d_final_hidden,
                            (size_t)K * c.hidden_size * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, st);
        }
        if (d_logits_out && d_logits_out != eng->d_logits) {
            cudaMemcpyAsync(d_logits_out, eng->d_logits,
                            (size_t)K * c.vocab_size * sizeof(float),
                            cudaMemcpyDeviceToDevice, st);
        }
        return true;
    }

    /* Eager fallback (--no-cuda-graph, sess > 0, K > 4, or debug mode) */
    if (d_tokens_in) {
        cudaMemcpyAsync(eng->d_token_ids, d_tokens_in, K * sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
    } else {
        cudaMemcpyAsync(eng->d_token_ids, tokens, K * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    }
    const bool armed_ckpt = (eng->mtp && eng->num_gdp_layers > 0u)
                                ? m5_mtp_arm_verify_checkpoints(eng->mtp, K)
                                : false;
    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 K, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
    run_single_slot_layers(eng, sess, start_pos, K, false, steer_verify);
    if (armed_ckpt) {
        m5_gdp_disarm_verify_checkpoints();
    }
    eng->sess_pos[sess] = start_pos + K;

    if (d_hidden_out && d_hidden_out != eng->d_final_hidden) {
        cudaMemcpyAsync(d_hidden_out, eng->d_final_hidden,
                        (size_t)K * c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    }
    if (d_logits_out) {
        launch_lm_head_fp32(eng->d_final_hidden, eng->lm_head, d_logits_out, K, st);
    }
    return true;
}

bool m5_engine_decode_slots(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                            const int32_t* input_tokens, const M5SamplingParams* sampling_params,
                            int32_t* next_tokens_out) {
    if (!eng || B == 0u || B > eng->opts.max_batch || !slot_ids || !input_tokens || !next_tokens_out) return false;
    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;

    const bool has_pinned = ensure_decode_graph_resources(eng);
    std::vector<uint32_t>         fb_pos, fb_seqlen;
    std::vector<M5SamplingParams> fb_sp;
    int32_t*          h_tok  = nullptr;
    uint32_t*         h_slot = nullptr;
    uint32_t*         h_pos  = nullptr;
    uint32_t*         h_seq  = nullptr;
    M5SamplingParams* h_sp   = nullptr;
    int32_t*          h_out  = nullptr;

    if (has_pinned) {
        M5DecodeGraphCache& gc = eng->decode_graphs;
        h_tok  = gc.h_token_ids;
        h_slot = gc.h_slot_ids;
        h_pos  = gc.h_positions;
        h_seq  = gc.h_seq_lens;
        h_sp   = gc.h_sampling;
        h_out  = gc.h_out_tokens;
    } else {
        fb_pos.resize(B);
        fb_seqlen.resize(B);
        fb_sp.resize(B);
        h_pos = fb_pos.data();
        h_seq = fb_seqlen.data();
        h_sp  = fb_sp.data();
    }

    uint32_t max_seqlen = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch || eng->sess_pos[s] >= eng->opts.max_ctx) return false;
        const uint32_t pos = eng->sess_pos[s];
        const uint32_t seq = pos + 1u;
        if (!m5_vmm_ensure_session_kv_mapped(eng, s, seq, st)) return false;
        if (has_pinned) {
            h_tok[b]  = input_tokens[b];
            h_slot[b] = s;
        }
        h_pos[b] = pos;
        h_seq[b] = seq;
        h_sp[b]  = sampling_params ? sampling_params[b] : M5SamplingParams{};
        if (seq > max_seqlen) max_seqlen = seq;
    }

    cudaMemcpyAsync(eng->d_token_ids, has_pinned ? h_tok  : input_tokens, B * sizeof(int32_t),          cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_slot_ids,  has_pinned ? h_slot : slot_ids,     B * sizeof(uint32_t),         cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_positions, h_pos,                              B * sizeof(uint32_t),         cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_seq_lens,  h_seq,                              B * sizeof(uint32_t),         cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_sampling,  h_sp,                               B * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);

    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        if (!m5_mtp_ingest_ar_decode_slots(eng, eng->mtp, B, slot_ids, h_pos, input_tokens)) {
            return false;
        }
    }

    eng->sync_slot_steering_async(B, slot_ids, /*for_prefill=*/false);

    const bool need_sparse = engine_has_sdsa_layers(eng) && (max_seqlen > c.index_topk);
    const bool debug_on    = g_m5_debug_layers.load(std::memory_order_relaxed);
    const bool can_graph   = eng->opts.use_cuda_graph && !debug_on && (B <= M5DecodeGraphCache::MAX_GRAPH_B);

    if (can_graph && ensure_decode_graph(eng, B, need_sparse)) {
        const int mode = need_sparse ? 1 : 0;
        if (cudaGraphLaunch(eng->decode_graphs.decode[mode][B].exec, st) != cudaSuccess) {
            return false;
        }
    } else {
        enqueue_decode_step(eng, B, need_sparse, st);
    }

    for (uint32_t b = 0u; b < B; ++b) {
        eng->sess_pos[slot_ids[b]] = h_seq[b];
    }

    cudaMemcpyAsync(has_pinned ? h_out : next_tokens_out, eng->d_out_tokens, B * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    if (has_pinned) {
        std::memcpy(next_tokens_out, h_out, B * sizeof(int32_t));
    }

    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        m5_mtp_note_ar_decode_slots(eng->mtp, B, slot_ids, h_seq);
    }
    return true;
}

bool m5_engine_spec_step_slot0(M5Engine* eng, int32_t cur_tok, uint32_t max_emit, bool allow_mtp,
                               int32_t* out_tokens, uint32_t* out_count,
                               uint64_t* out_drafted, uint64_t* out_accepted,
                               const M5SamplingParams* sampling) {
    if (!eng || !eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;
    return m5_mtp_run_spec_step_slot0(eng, eng->mtp, cur_tok, max_emit, allow_mtp,
                                      out_tokens, out_count, out_drafted, out_accepted, sampling);
}

bool m5_engine_spec_step_batch(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                               const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                               uint32_t req_kd, int32_t* out_tokens_stride8, uint32_t* out_counts,
                               uint64_t* out_drafted, uint64_t* out_accepted, uint32_t* out_used_kd,
                               const M5SamplingParams* sampling_params) {
    if (!eng || !eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;
    return m5_mtp_run_spec_step_batch(eng, eng->mtp, B, slot_ids, input_tokens, max_emit_per_slot,
                                      req_kd, out_tokens_stride8, out_counts,
                                      out_drafted, out_accepted, out_used_kd, sampling_params);
}

bool m5_engine_get_last_logits(M5Engine* eng, uint32_t sess, float* host_out_vocab) {
    if (!eng || sess >= eng->opts.max_batch || !host_out_vocab) return false;
    cudaStreamSynchronize(eng->stream);
    return cudaMemcpy(host_out_vocab, eng->d_last_logits + (size_t)sess * eng->cfg.vocab_size,
                      eng->cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool m5_engine_get_logits_fp32(M5Engine* eng, uint32_t sess, float* host_out_vocab) {
    return m5_engine_get_last_logits(eng, sess, host_out_vocab);
}

void m5_engine_set_debug_layers(M5Engine* eng, bool enabled) {
    (void)eng;
    g_m5_debug_layers.store(enabled, std::memory_order_relaxed);
}

bool m5_engine_eval_logits(M5Engine* eng,
                           const int32_t* tokens,
                           uint32_t T,
                           const uint32_t* eval_positions,
                           uint32_t num_eval,
                           float* out_logits_host,
                           int32_t* out_next_token,
                           bool dump_layer_debug) {
    if (!eng || !tokens || T == 0u || T > eng->opts.max_ctx) return false;
    if (num_eval > 0u && (!eval_positions || !out_logits_host)) return false;
    for (uint32_t ei = 0u; ei < num_eval; ++ei) {
        if (eval_positions[ei] >= T) {
            std::fprintf(stderr, "[m5_engine] eval_position[%u]=%u out of range (T=%u)\n",
                         ei, eval_positions[ei], T);
            return false;
        }
    }

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    m5_engine_reset_session(eng, 0u);
    if (!m5_vmm_ensure_session_kv_mapped(eng, 0u, T, st)) return false;

    const uint32_t chunk_cap = std::min(eng->opts.prefill_chunk, eng->max_work_tokens);
    if (chunk_cap == 0u) return false;

    const uint32_t slot0 = 0u;
    const bool steer_prefill = eng->sync_slot_steering_async(1u, &slot0, /*for_prefill=*/true);

    uint32_t offset = 0u;
    while (offset < T) {
        const uint32_t chunk = std::min(T - offset, chunk_cap);
        if (cudaMemcpyAsync(eng->d_token_ids, tokens + offset,
                            chunk * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                     chunk, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);

        const bool is_last_chunk = (offset + chunk == T);
        const bool dbg_this = (dump_layer_debug || g_m5_debug_layers.load(std::memory_order_relaxed)) && is_last_chunk;
        run_single_slot_layers(eng, 0u, offset, chunk, dbg_this, steer_prefill);
        eng->sess_pos[0] = offset + chunk;
        if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
            if (!m5_mtp_ingest_prefill_chunk(eng, eng->mtp, 0u, offset,
                                             eng->d_token_ids, eng->d_final_hidden, chunk)) {
                return false;
            }
        }

        for (uint32_t ei = 0u; ei < num_eval; ++ei) {
            const uint32_t ep = eval_positions[ei];
            if (ep >= offset && ep < offset + chunk) {
                const __nv_bfloat16* hp = eng->d_final_hidden + (size_t)(ep - offset) * c.hidden_size;
                launch_lm_head_fp32(hp, eng->lm_head, eng->d_logits, 1u, st);
                if (cudaMemcpyAsync(out_logits_host + (size_t)ei * c.vocab_size,
                                    eng->d_logits,
                                    (size_t)c.vocab_size * sizeof(float),
                                    cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    return false;
                }
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            }
        }

        if (is_last_chunk) {
            const __nv_bfloat16* d_last_h = eng->d_final_hidden + (size_t)(chunk - 1u) * c.hidden_size;
            cudaMemcpyAsync(eng->d_slot_hidden, d_last_h,
                            (size_t)c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
            if (out_next_token) {
                launch_lm_head_fp32(d_last_h, eng->lm_head, eng->d_logits, 1u, st);
                cudaMemcpyAsync(eng->d_last_logits, eng->d_logits,
                                (size_t)c.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
                M5SamplingParams greedy_sp{};
                greedy_sp.temperature = 0.0f;
                greedy_sp.top_p = 1.0f;
                greedy_sp.min_p = 0.0f;
                greedy_sp.top_k = 0u;
                const uint32_t slot0 = 0u;
                cudaMemcpyAsync(eng->d_sampling, &greedy_sp, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(eng->d_slot_ids, &slot0, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
                launch_sample_tokens(eng->d_logits, 1u, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                                     eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
                int32_t tok = 0;
                if (cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    return false;
                }
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
                *out_next_token = tok;
            }
        }
        offset += chunk;
    }
    return true;
}

/* ============================================================================
 * Runtime .svec Activation Steering C API (Zero Overhead When Unloaded)
 * ============================================================================ */

bool m5_engine_has_steering(const M5Engine* eng) {
    return eng && eng->steer_bank_ready && eng->h_steer_bank.num_vecs > 0u;
}

uint32_t m5_engine_num_steering_vectors(const M5Engine* eng) {
    return (eng && eng->steer_bank_ready) ? eng->h_steer_bank.num_vecs : 0u;
}

const std::vector<sparkles::SteeringVectorInfo>& m5_engine_steering_vectors(const M5Engine* eng) {
    static const std::vector<sparkles::SteeringVectorInfo> empty;
    return eng ? eng->steer_vec_infos : empty;
}

bool m5_engine_load_steering_vec(M5Engine* eng, const char* svec_path, std::string* err) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (!eng || !svec_path || !svec_path[0]) return fail("Invalid engine or .svec path");
    if (eng->h_steer_bank.num_vecs >= M5_STEER_MAX_VECS) {
        return fail("Maximum preloaded .svec vectors reached (" + std::to_string(M5_STEER_MAX_VECS) + ")");
    }

    sparkles::SvecFile sf{};
    std::string lerr;
    if (!sparkles::load_svec_file(svec_path, sf, &lerr)) {
        return fail(lerr);
    }
    if (!m5_validate_svec_for_config(sf.header, eng->cfg, &lerr)) {
        return fail("Steering vector '" + sf.name + "': " + lerr);
    }
    for (const auto& ex : eng->steer_vec_infos) {
        if (ex.name == sf.name) {
            return fail("Duplicate steering vector name '" + sf.name + "'");
        }
    }

    if (eng->stream) {
        if (cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            return fail("cudaStreamSynchronize failed before loading .svec");
        }
    }

    if (eng->steer_slot_cap == 0u) {
        eng->steer_slot_cap = std::max<uint32_t>(eng->opts.max_batch, M5DecodeGraphCache::MAX_GRAPH_B);
        const M5SlotSteeringDev inactive{-1, 0.0f, 0.0f, 0u, {0u, 0u, 0u}};
        eng->h_slot_steer_decode.assign(eng->steer_slot_cap, inactive);
        eng->h_slot_steer_prefill.assign(eng->steer_slot_cap, inactive);
    }

    if (!eng->d_steer_bank) {
        eng->d_steer_bank = eng->alloc_gpu<M5SteerBank>(1u);
        if (!eng->d_steer_bank) return fail("OOM allocating M5SteerBank");
    }
    if (!eng->d_slot_steering) {
        eng->d_slot_steering = eng->alloc_gpu<M5SlotSteeringDev>(eng->steer_slot_cap);
        if (!eng->d_slot_steering) return fail("OOM allocating d_slot_steering");
    }
    if (!eng->d_ragged_tok_slots && eng->max_work_tokens > 0u) {
        eng->d_ragged_tok_slots = eng->alloc_gpu<uint32_t>(eng->max_work_tokens);
        if (!eng->d_ragged_tok_slots) return fail("OOM allocating d_ragged_tok_slots");
    }
    if (!eng->h_slot_steer_ring) {
        const size_t ring_bytes = (size_t)M5_STEER_PIN_RING * eng->steer_slot_cap * sizeof(M5SlotSteeringDev);
        if (cudaMallocHost(reinterpret_cast<void**>(&eng->h_slot_steer_ring), ring_bytes) != cudaSuccess) {
            return fail("OOM allocating pinned h_slot_steer_ring");
        }
        for (uint32_t r = 0u; r < M5_STEER_PIN_RING; ++r) {
            std::memcpy(eng->h_slot_steer_ring + (size_t)r * eng->steer_slot_cap,
                        eng->h_slot_steer_decode.data(),
                        (size_t)eng->steer_slot_cap * sizeof(M5SlotSteeringDev));
        }
        if (cudaMemcpy(eng->d_slot_steering, eng->h_slot_steer_ring,
                       (size_t)eng->steer_slot_cap * sizeof(M5SlotSteeringDev),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail("Failed to initialize d_slot_steering");
        }
    }

    __nv_bfloat16* d_ffn  = nullptr;
    __nv_bfloat16* d_attn = nullptr;
    if (!sf.ffn_bf16.empty()) {
        d_ffn = eng->alloc_gpu<__nv_bfloat16>(sf.ffn_bf16.size());
        if (!d_ffn) return fail("OOM allocating .svec FFN payload");
        if (cudaMemcpy(d_ffn, sf.ffn_bf16.data(),
                       sf.ffn_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail("Failed to upload .svec FFN payload");
        }
    }
    if (!sf.attn_bf16.empty()) {
        d_attn = eng->alloc_gpu<__nv_bfloat16>(sf.attn_bf16.size());
        if (!d_attn) return fail("OOM allocating .svec Attn payload");
        if (cudaMemcpy(d_attn, sf.attn_bf16.data(),
                       sf.attn_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail("Failed to upload .svec Attn payload");
        }
    }

    const bool     was_ready      = eng->steer_bank_ready;
    const uint64_t prev_ffn_mask  = eng->h_steer_bank.union_ffn_mask;
    const uint64_t prev_attn_mask = eng->h_steer_bank.union_attn_mask;

    const uint32_t vid = eng->h_steer_bank.num_vecs;
    M5SteerVecDesc& vd = eng->h_steer_bank.vecs[vid];
    vd.ffn_data        = d_ffn;
    vd.attn_data       = d_attn;
    vd.ffn_layer_mask  = sf.header.ffn_layer_mask;
    vd.attn_layer_mask = sf.header.attn_layer_mask;
    vd.rank            = sf.header.rank;
    vd.pad             = 0u;

    eng->h_steer_bank.union_ffn_mask  |= sf.header.ffn_layer_mask;
    eng->h_steer_bank.union_attn_mask |= sf.header.attn_layer_mask;
    eng->h_steer_bank.num_vecs         = vid + 1u;
    if (cudaMemcpy(eng->d_steer_bank, &eng->h_steer_bank, sizeof(M5SteerBank),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        return fail("Failed to upload M5SteerBank");
    }

    sparkles::SteeringVectorInfo info{};
    info.id              = static_cast<int32_t>(vid);
    info.name            = sf.name;
    info.num_layers      = sf.header.num_layers;
    info.hidden_size     = sf.header.hidden_size;
    info.rank            = sf.header.rank;
    info.ffn_layer_mask  = sf.header.ffn_layer_mask;
    info.attn_layer_mask = sf.header.attn_layer_mask;
    info.orthonormalized = (sf.header.flags & sparkles::SVEC_FLAG_ORTHONORMALIZED) != 0u;
    eng->steer_vec_infos.push_back(std::move(info));

    eng->steer_bank_ready = true;
    eng->slot_steer_dirty = true;
    if (!was_ready || eng->h_steer_bank.union_ffn_mask != prev_ffn_mask ||
        eng->h_steer_bank.union_attn_mask != prev_attn_mask) {
        eng->decode_graphs.invalidate_graphs();
    }

    std::fprintf(stderr,
                 "[m5_engine] Loaded .svec '%s' (id=%u, num_layers=%u, hidden_size=%u, rank=%u, ffn_mask=0x%llx, attn_mask=0x%llx)\n",
                 sf.name.c_str(), vid, sf.header.num_layers, sf.header.hidden_size, sf.header.rank,
                 (unsigned long long)sf.header.ffn_layer_mask,
                 (unsigned long long)sf.header.attn_layer_mask);
    return true;
}

void m5_engine_set_slot_steering(M5Engine* eng,
                                 uint32_t sess,
                                 int32_t vector_id,
                                 float proj_scale,
                                 float add_scale,
                                 bool active,
                                 bool prefill_active) {
    if (!eng || sess >= eng->steer_slot_cap) return;
    const M5SlotSteeringDev dec{vector_id, proj_scale, add_scale, static_cast<uint8_t>(active ? 1u : 0u), {0u, 0u, 0u}};
    const M5SlotSteeringDev pre{vector_id, proj_scale, add_scale, static_cast<uint8_t>((active && prefill_active) ? 1u : 0u), {0u, 0u, 0u}};
    const M5SlotSteeringDev& od = eng->h_slot_steer_decode[sess];
    const M5SlotSteeringDev& op = eng->h_slot_steer_prefill[sess];
    if (od.vector_id != dec.vector_id || od.proj_scale != dec.proj_scale ||
        od.add_scale != dec.add_scale || od.active != dec.active ||
        op.vector_id != pre.vector_id || op.proj_scale != pre.proj_scale ||
        op.add_scale != pre.add_scale || op.active != pre.active) {
        eng->h_slot_steer_decode[sess]  = dec;
        eng->h_slot_steer_prefill[sess] = pre;
        eng->slot_steer_dirty = true;
    }
}
