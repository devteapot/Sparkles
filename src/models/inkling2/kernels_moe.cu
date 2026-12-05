/*
 * Bespoke SM121 MoE Kernels for thinkingmachines/Inkling-2-Mini:
 *   - FP32 Sigmoid Top-8 Router (biased selection, unbiased normalized weights * 8.0):
 *       * M == 1  : Single-kernel 64-CTA fused scores + L2-coherent 1-warp register top-8
 *       * M >= 128: BF16 Tensor-Core tiled router GEMM + 1-warp register top-8
 *       * 2..127  : Multi-CTA vectorized 256-bit scores + 1-warp register top-8
 *   - Native NVFP4 (L0..19) & MXFP8 (L20..23) MoE Experts:
 *       * M < 8   : Tail-free 128-bit/256-bit L2::evict_first decode kernels
 *       * M >= 8  : Zero-host-sync, CUDA-Graph-safe GPU token-sorted BF16 Tensor-Core
 *                   grouped MoE (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
 *                   with overlapped weight prefetch, STS.128 activation staging,
 *                   register-fused lane^4 SoftcappedSwiGLU(4, 25), and deterministic
 *                   FP32 weighted scatter-reduce.
 */

#include "inkling2_common.cuh"
#include "inkling2_kernels.h"

#include <mutex>

namespace sparkles {
namespace ink2 {

namespace {

/* ============================================================================
 * 0. SM121 Device Helpers for Coherent Loads, MXFP8/NVFP4 BF16 TC Unpack, Subwarps
 * ============================================================================ */

__device__ __forceinline__ float ld_coherent_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ float subwarp_sum16(float v, uint32_t hmask) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(hmask, v, off);
    return v;
}

__device__ __forceinline__ float subwarp_sum8(float v, uint32_t qmask) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(qmask, v, off);
    return v;
}

/* Convert 2 packed E2M1 nibbles (in low byte of qbyte_u32) to BF16x2 and scale by E4M3-as-BF16x2.
 * Product of E2M1 (<=2 mantissa bits) x E4M3 (<=4 mantissa bits) has <=6 significant bits,
 * fitting BF16's 8-bit significand (1+7) with ZERO rounding error and ZERO overflow ([-2688, 2688]). */
__device__ __forceinline__ uint32_t e2m1x2_scaled_bf16x2_sm121(uint32_t qbyte_u32, uint32_t sc_bf16x2) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 b;\n\t"
        ".reg .b32 v;\n\t"
        "cvt.u8.u32 b, %1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v, b;\n\t"
        "mul.bf16x2 %0, v, %2;\n\t"
        "}"
        : "=r"(out) : "r"(qbyte_u32), "r"(sc_bf16x2));
    return out;
}

/* Convert MXFP8 UE8M0 scale byte 2^(s - 127) to packed BF16x2 (exact power of 2 in BF16). */
__device__ __forceinline__ uint32_t ue8m0_to_bf16x2(uint8_t s) {
    uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : ((uint32_t)s << 7));
    return h | (h << 16);
}

/* Convert 2 packed E4M3 bytes (uint16_t) to BF16x2 and multiply by UE8M0 power-of-2 BF16x2. */
__device__ __forceinline__ uint32_t e4m3x2_scaled_bf16x2_sm121(uint16_t q2, uint32_t sc_bf16x2) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b32 v;\n\t"
        "cvt.rn.bf16x2.e4m3x2 v, %1;\n\t"
        "mul.bf16x2 %0, v, %2;\n\t"
        "}"
        : "=r"(out) : "h"(q2), "r"(sc_bf16x2));
    return out;
}

/* 1-warp (32-thread) register-only exact top-8 selection over 128 experts (4 experts/lane).
 * Matches exact biased selection + unbiased normalized weights * 8.0 + smaller-ID tie break. */
__device__ __forceinline__ void router_warp_topk_128(
    const float (&bv_in)[4],
    const float (&sv_in)[4],
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_w)
{
    const uint32_t lane = threadIdx.x & 31u;
    float bv[4] = {bv_in[0], bv_in[1], bv_in[2], bv_in[3]};
    int32_t sel_i[INK2_TOP_K];
    float   sel_s[INK2_TOP_K];
    float   sum_w = 0.0f;

    #pragma unroll
    for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
        float best_v = bv[0];
        uint32_t best_id = lane;
        #pragma unroll
        for (uint32_t i = 1u; i < 4u; ++i) {
            const uint32_t eid = lane + i * 32u;
            if (bv[i] > best_v || (bv[i] == best_v && eid < best_id)) {
                best_v = bv[i];
                best_id = eid;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (ov > best_v || (ov == best_v && oi < best_id)) {
                best_v = ov;
                best_id = oi;
            }
        }
        float win_s = 0.0f;
        if ((best_id & 31u) == lane) {
            const uint32_t wi = best_id >> 5;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (i == wi) {
                    win_s = sv_in[i];
                    bv[i] = -FLT_MAX;
                }
            }
        }
        win_s = __shfl_sync(0xffffffffu, win_s, (int)(best_id & 31u));
        if (lane == 0u) {
            sel_i[k] = (int32_t)best_id;
            sel_s[k] = win_s;
            sum_w += win_s;
        }
    }

    if (lane == 0u) {
        const float scale = INK2_ROUTE_SCALE / (sum_w + 1.0e-20f);
        #pragma unroll
        for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
            out_idx[k] = sel_i[k];
            out_w[k]   = sel_s[k] * scale;
        }
    }
}

/* ============================================================================
 * 1. Lazy Zero-Sync GPU Scratch (Prefill Grouped MoE + M=1 Router Done Counter)
 *    Never calls cudaFree in static destructor (safe on CUDA runtime teardown).
 * ============================================================================ */

struct TileMeta {
    uint16_t expert;
    uint16_t tok_cnt;
    uint32_t tok_start;
};

struct MoeScratchState {
    std::mutex mu;
    uint32_t* d_router_done = nullptr;     /* [1] self-resetting atomic counter for M=1 fused router */

    uint32_t  cap_M = 0u;
    uint32_t* d_counts = nullptr;          /* [128] */
    uint32_t* d_offsets = nullptr;         /* [128] */
    uint32_t* d_write_pos = nullptr;       /* [128] */
    uint32_t* d_num_tiles = nullptr;       /* [1] */
    TileMeta* d_tiles = nullptr;           /* [max_tiles] */
    int32_t*  d_sorted_tok = nullptr;      /* [cap_M * 8] -> mk */
    int32_t*  d_tok_to_sorted = nullptr;   /* [cap_M * 8] -> sorted pos */
    __nv_bfloat16* d_sorted_out = nullptr; /* [cap_M * 8, INK2_H] BF16 (matches HF F.linear dtype) */

    uint32_t* ensure_router_done(cudaStream_t stream) {
        if (d_router_done != nullptr) return d_router_done;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (d_router_done == nullptr) {
            uint32_t* p = nullptr;
            if (cudaMalloc(&p, sizeof(uint32_t)) == cudaSuccess) {
                if (cudaMemsetAsync(p, 0, sizeof(uint32_t), stream) == cudaSuccess) {
                    d_router_done = p;
                } else {
                    cudaFree(p);
                }
            }
        }
        return d_router_done;
    }

    void release_prefill_locked() {
        if (d_counts)        { cudaFree(d_counts);        d_counts = nullptr; }
        if (d_offsets)       { cudaFree(d_offsets);       d_offsets = nullptr; }
        if (d_write_pos)     { cudaFree(d_write_pos);     d_write_pos = nullptr; }
        if (d_num_tiles)     { cudaFree(d_num_tiles);     d_num_tiles = nullptr; }
        if (d_tiles)         { cudaFree(d_tiles);         d_tiles = nullptr; }
        if (d_sorted_tok)    { cudaFree(d_sorted_tok);    d_sorted_tok = nullptr; }
        if (d_tok_to_sorted) { cudaFree(d_tok_to_sorted); d_tok_to_sorted = nullptr; }
        if (d_sorted_out)    { cudaFree(d_sorted_out);    d_sorted_out = nullptr; }
        cap_M = 0u;
    }

    bool ensure_prefill(uint32_t M, cudaStream_t stream) {
        if (M <= cap_M && d_tiles != nullptr) return true;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (M <= cap_M && d_tiles != nullptr) return true;
        release_prefill_locked();
        const uint32_t new_cap = (M > 1024u) ? M : 1024u;
        const size_t cap_P = (size_t)new_cap * INK2_TOP_K;
        const size_t max_tiles = (cap_P / 16u) + INK2_N_EXP + 16u;
        if (cudaMalloc(&d_counts,        INK2_N_EXP * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_offsets,       INK2_N_EXP * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_write_pos,     INK2_N_EXP * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_num_tiles,     sizeof(uint32_t))              != cudaSuccess ||
            cudaMalloc(&d_tiles,         max_tiles * sizeof(TileMeta))  != cudaSuccess ||
            cudaMalloc(&d_sorted_tok,    cap_P * sizeof(int32_t))       != cudaSuccess ||
            cudaMalloc(&d_tok_to_sorted, cap_P * sizeof(int32_t))       != cudaSuccess ||
            cudaMalloc(&d_sorted_out,    cap_P * INK2_H * sizeof(__nv_bfloat16)) != cudaSuccess) {
            release_prefill_locked();
            return false;
        }
        cap_M = new_cap;
        return true;
    }
};

static MoeScratchState g_moe_scratch;

} /* anonymous namespace */

/* ============================================================================
 * 2. MoE Router Kernels (M=1 Fused Single-Kernel, M>=128 BF16-TC, M=2..127 Vec)
 * ============================================================================ */

__global__ void __launch_bounds__(64) k_moe_router_fused_m1(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out_scores,
    float* __restrict__ out_biased,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    uint32_t* __restrict__ done_ctas)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e = blockIdx.x * 2u + warp;

    const __nv_bfloat16* wp = w + (size_t)e * INK2_H;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = lane * 16u; k < INK2_H; k += 512u) {
        const uint4 xv0 = *(const uint4*)(x + k);
        const uint4 xv1 = *(const uint4*)(x + k + 8u);
        uint4 wa, wb;
        ld_stream_256b_u8(wp + k, wa, wb);
        acc += bf16_oct_dot(wa,
                            make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)),
                            make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)));
        acc += bf16_oct_dot(wb,
                            make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)),
                            make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        const float sc = dev_sigmoid(acc);
        out_scores[e] = sc;
        out_biased[e] = sc + bias[e];
    }

    __syncthreads();
    __threadfence();
    __shared__ uint32_t s_is_last;
    if (tid == 0u) {
        s_is_last = (atomicAdd(done_ctas, 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (tid == 0u) done_ctas[0] = 0u;

    if (warp == 0u) {
        float bv[4], sv[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t idx = lane + i * 32u;
            bv[i] = ld_coherent_f32(out_biased + idx);
            sv[i] = ld_coherent_f32(out_scores + idx);
        }
        router_warp_topk_128(bv, sv, top_idx, top_w);
    }
}

__global__ void __launch_bounds__(128) k_moe_router_scores(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out_scores,
    float* __restrict__ out_biased,
    uint32_t M)
{
    const uint32_t m = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t e = blockIdx.x * 4u + warp;
    if (m >= M || e >= INK2_N_EXP) return;

    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const __nv_bfloat16* wp = w + (size_t)e * INK2_H;
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < INK2_H; k += 512u) {
        const uint4 xv0 = *(const uint4*)(xp + k);
        const uint4 xv1 = *(const uint4*)(xp + k + 8u);
        uint4 wa, wb;
        ld_stream_256b_u8(wp + k, wa, wb);
        acc += bf16_oct_dot(wa,
                            make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)),
                            make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)));
        acc += bf16_oct_dot(wb,
                            make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)),
                            make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        const float sc = dev_sigmoid(acc);
        out_scores[(size_t)m * INK2_N_EXP + e] = sc;
        out_biased[(size_t)m * INK2_N_EXP + e] = sc + bias[e];
    }
}

__global__ void __launch_bounds__(128) k_moe_router_scores_tc(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out_scores,
    float* __restrict__ out_biased,
    uint32_t M)
{
    const uint32_t e_base = blockIdx.x * 64u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (m_base >= M || e_base >= INK2_N_EXP) return;
    const uint32_t batch = (M - m_base < 32u) ? (M - m_base) : 32u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint32_t s_x[32][20];
    __shared__ uint32_t s_w[64][20];

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 32u) {
        {
            const uint32_t t_loc = tid >> 2;
            const uint32_t c8    = tid & 3u;
            const uint4 xv = (t_loc < batch)
                ? *(const uint4*)(x + (size_t)(m_base + t_loc) * INK2_H + k0 + c8 * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(&s_x[t_loc][c8 * 4u]) = xv;
        }
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t idx = tid + step * 128u;
            const uint32_t e_loc = idx >> 2;
            const uint32_t c8    = idx & 3u;
            const uint4 wv = *(const uint4*)(w + (size_t)(e_base + e_loc) * INK2_H + k0 + c8 * 8u);
            *(uint4*)(&s_w[e_loc][c8 * 4u]) = wv;
        }
        __syncthreads();

        const uint32_t wr0 = warp * 16u + gid;
        const uint32_t wr1 = wr0 + 8u;
        #pragma unroll
        for (uint32_t kb = 0u; kb < 2u; ++kb) {
            const uint32_t a0 = s_w[wr0][kb * 8u + tid4];
            const uint32_t a1 = s_w[wr1][kb * 8u + tid4];
            const uint32_t a2 = s_w[wr0][kb * 8u + tid4 + 4u];
            const uint32_t a3 = s_w[wr1][kb * 8u + tid4 + 4u];
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t b0 = s_x[ns * 8u + gid][kb * 8u + tid4];
                const uint32_t b1 = s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t e0 = e_base + warp * 16u + gid;
    const uint32_t e1 = e0 + 8u;
    const float b_e0 = bias[e0];
    const float b_e1 = bias[e1];

    #pragma unroll
    for (uint32_t ns = 0u; ns < 4u; ++ns) {
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            const size_t base_a = (size_t)(m_base + ta) * INK2_N_EXP;
            const float s0 = dev_sigmoid(d0[ns]);
            const float s2 = dev_sigmoid(d2[ns]);
            out_scores[base_a + e0] = s0;
            out_biased[base_a + e0] = s0 + b_e0;
            out_scores[base_a + e1] = s2;
            out_biased[base_a + e1] = s2 + b_e1;
        }
        if (tb < batch) {
            const size_t base_b = (size_t)(m_base + tb) * INK2_N_EXP;
            const float s1 = dev_sigmoid(d1[ns]);
            const float s3 = dev_sigmoid(d3[ns]);
            out_scores[base_b + e0] = s1;
            out_biased[base_b + e0] = s1 + b_e0;
            out_scores[base_b + e1] = s3;
            out_biased[base_b + e1] = s3 + b_e1;
        }
    }
}

__global__ void __launch_bounds__(32) k_moe_router_topk_warp(
    const float* __restrict__ in_scores,
    const float* __restrict__ in_biased,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    uint32_t M)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t lane = threadIdx.x;
    const size_t off = (size_t)m * INK2_N_EXP;
    float bv[4], sv[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t e = lane + i * 32u;
        bv[i] = in_biased[off + e];
        sv[i] = in_scores[off + e];
    }
    router_warp_topk_128(bv, sv,
                         top_idx + (size_t)m * INK2_TOP_K,
                         top_w   + (size_t)m * INK2_TOP_K);
}

void launch_moe_router(const __nv_bfloat16* d_x,
                       const __nv_bfloat16* d_w,
                       const float* d_bias,
                       float* d_router_scores,
                       float* d_router_biased,
                       int32_t* d_top_idx,
                       float* d_top_w,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    if (M == 1u) {
        uint32_t* d_done = g_moe_scratch.ensure_router_done(stream);
        if (d_done != nullptr) {
            k_moe_router_fused_m1<<<INK2_N_EXP / 2u, 64, 0, stream>>>(
                d_x, d_w, d_bias, d_router_scores, d_router_biased, d_top_idx, d_top_w, d_done);
            return;
        }
    }
    if (M >= 128u) {
        (void)g_moe_scratch.ensure_router_done(stream);
        dim3 g1(INK2_N_EXP / 64u, (M + 31u) / 32u);
        k_moe_router_scores_tc<<<g1, 128, 0, stream>>>(d_x, d_w, d_bias, d_router_scores, d_router_biased, M);
    } else {
        if (M >= 8u) (void)g_moe_scratch.ensure_router_done(stream);
        dim3 g1(INK2_N_EXP / 4u, M);
        k_moe_router_scores<<<g1, 128, 0, stream>>>(d_x, d_w, d_bias, d_router_scores, d_router_biased, M);
    }
    k_moe_router_topk_warp<<<M, 32, 0, stream>>>(d_router_scores, d_router_biased, d_top_idx, d_top_w, M);
}

/* ============================================================================
 * 3. Zero-Sync GPU Token-Sorting, Tile Builder & Deterministic Scatter-Reduce
 * ============================================================================ */

template <uint32_t BM>
__global__ void __launch_bounds__(256) k_moe_build_tiles(
    const int32_t* __restrict__ top_idx,
    uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_offsets,
    uint32_t* __restrict__ d_write_pos,
    TileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    uint32_t P)
{
    __shared__ uint32_t s_counts[INK2_N_EXP];
    __shared__ uint32_t s_sort[INK2_N_EXP];
    const uint32_t tid = threadIdx.x;

    if (tid < INK2_N_EXP) s_counts[tid] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < P; p += 256u) {
        const uint32_t e = (uint32_t)top_idx[p];
        if (e < INK2_N_EXP) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    if (tid < INK2_N_EXP) {
        s_sort[tid] = (s_counts[tid] << 7) | (127u - tid);
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= INK2_N_EXP; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < INK2_N_EXP) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a = s_sort[tid];
                    const uint32_t b = s_sort[ixj];
                    const bool desc = ((tid & k) == 0u);
                    if (desc ? (a < b) : (a > b)) {
                        s_sort[tid] = b;
                        s_sort[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t n_tiles = 0u;
        for (uint32_t i = 0u; i < INK2_N_EXP; ++i) {
            const uint32_t key = s_sort[i];
            const uint32_t c = key >> 7;
            const uint32_t e = 127u - (key & 127u);
            d_counts[e]    = c;
            d_offsets[e]   = acc;
            d_write_pos[e] = acc;
            for (uint32_t off = 0u; off < c; off += BM) {
                const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
                TileMeta tm;
                tm.expert    = (uint16_t)e;
                tm.tok_cnt   = (uint16_t)cnt;
                tm.tok_start = acc + off;
                d_tiles[n_tiles++] = tm;
            }
            acc += c;
        }
        d_num_tiles[0] = n_tiles;
    }
}

__global__ void __launch_bounds__(256) k_moe_scatter_tokens(
    const int32_t* __restrict__ top_idx,
    uint32_t* __restrict__ write_pos,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ tok_to_sorted,
    uint32_t P)
{
    const uint32_t mk = blockIdx.x * 256u + threadIdx.x;
    if (mk >= P) return;
    const uint32_t e = (uint32_t)top_idx[mk];
    if (e < INK2_N_EXP) {
        const uint32_t pos = atomicAdd(&write_pos[e], 1u);
        sorted_tok[pos] = (int32_t)mk;
        tok_to_sorted[mk] = (int32_t)pos;
    }
}

/* Deterministic FP32 weighted scatter-reduce:
 * Block = 288 threads (9 warps) = 1 thread per uint4 (8 BF16s) -> EXACTLY 2304 elems/token! */
__global__ void __launch_bounds__(288) k_moe_scatter_reduce(
    const __nv_bfloat16* __restrict__ sorted_out,
    const int32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ top_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x; /* 0..287 */

    __shared__ int32_t s_pos[INK2_TOP_K];
    __shared__ float   s_w[INK2_TOP_K];
    if (tid < INK2_TOP_K) {
        const size_t mk = (size_t)m * INK2_TOP_K + tid;
        s_pos[tid] = tok_to_sorted[mk];
        s_w[tid]   = top_w[mk];
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #pragma unroll
    for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
        const float w = s_w[k];
        const uint4 v = ((const uint4*)(sorted_out + (size_t)(uint32_t)s_pos[k] * INK2_H))[tid];
        a0 = fmaf(w, bf16x2_lo_f32(v.x), a0);
        a1 = fmaf(w, bf16x2_hi_f32(v.x), a1);
        a2 = fmaf(w, bf16x2_lo_f32(v.y), a2);
        a3 = fmaf(w, bf16x2_hi_f32(v.y), a3);
        a4 = fmaf(w, bf16x2_lo_f32(v.z), a4);
        a5 = fmaf(w, bf16x2_hi_f32(v.z), a5);
        a6 = fmaf(w, bf16x2_lo_f32(v.w), a6);
        a7 = fmaf(w, bf16x2_hi_f32(v.w), a7);
    }

    const uint2 lo = pack_bf16x4(make_float4(a0, a1, a2, a3));
    const uint2 hi = pack_bf16x4(make_float4(a4, a5, a6, a7));
    ((uint4*)(out + (size_t)m * INK2_H))[tid] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

/* Exact FP32 weighted scatter-reduce for small-batch grouped8 MoE (matches M=1 FP32 accumulation to 0 ULP!) */
__global__ void __launch_bounds__(288) k_moe_scatter_reduce_f32(
    const float* __restrict__ sorted_out_f32,
    const int32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ top_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x; /* 0..287 -> 8 elems/thread = 2304 elems */

    __shared__ int32_t s_pos[INK2_TOP_K];
    __shared__ float   s_w[INK2_TOP_K];
    if (tid < INK2_TOP_K) {
        const size_t mk = (size_t)m * INK2_TOP_K + tid;
        s_pos[tid] = tok_to_sorted[mk];
        s_w[tid]   = top_w[mk];
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #pragma unroll
    for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
        const float w = s_w[k];
        const float* sp = sorted_out_f32 + (size_t)(uint32_t)s_pos[k] * INK2_H + tid * 8u;
        const float4 v0 = *(const float4*)(sp + 0u);
        const float4 v1 = *(const float4*)(sp + 4u);
        a0 = fmaf(w, v0.x, a0); a1 = fmaf(w, v0.y, a1);
        a2 = fmaf(w, v0.z, a2); a3 = fmaf(w, v0.w, a3);
        a4 = fmaf(w, v1.x, a4); a5 = fmaf(w, v1.y, a5);
        a6 = fmaf(w, v1.z, a6); a7 = fmaf(w, v1.w, a7);
    }

    const uint2 lo = pack_bf16x4(make_float4(a0, a1, a2, a3));
    const uint2 hi = pack_bf16x4(make_float4(a4, a5, a6, a7));
    ((uint4*)(out + (size_t)m * INK2_H))[tid] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

/* ============================================================================
 * 4. Native NVFP4 Experts (L0..19)
 *    - Grouped BF16 Tensor-Core Prefill (M >= 8): BM in {16, 32, 64}, K_TILE=64
 *      * Weight LDGs issued BEFORE s_x STS.128 & __syncthreads() (zero extra regs!)
 *      * Register-fused lane^4 SoftcappedSwiGLU(4.0, 25.0) in w13!
 *    - Tail-Free 100%-Util 128-bit Decode (M < 8)
 * ============================================================================ */

template <uint32_t BM>
__global__ void __launch_bounds__(128) k_moe_nvfp4_w13_tc(
    const __nv_bfloat16* __restrict__ d_x,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w13,
    const uint8_t* __restrict__ d_w13_scale,
    const float* __restrict__ d_w13_factor,
    __nv_bfloat16* __restrict__ d_act_buf)
{
    constexpr uint32_t NS = BM / 8u;
    constexpr uint32_t LOAD_STEPS = (BM * 8u) / 128u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm = d_tiles[tile_id];
    const uint32_t e = tm.expert;
    const uint32_t batch = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + gid;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w13       + ((size_t)e * INK2_W13_ROWS + r0) * (INK2_H / 2u);
    const uint8_t* wr1 = d_w13       + ((size_t)e * INK2_W13_ROWS + r1) * (INK2_H / 2u);
    const uint8_t* sr0 = d_w13_scale + ((size_t)e * INK2_W13_ROWS + r0) * (INK2_H / 16u);
    const uint8_t* sr1 = d_w13_scale + ((size_t)e * INK2_W13_ROWS + r1) * (INK2_H / 16u);
    const float factor = d_w13_factor[e];

    __shared__ uint32_t s_toks[BM];
    __shared__ uint32_t s_x[BM][36];

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? ((uint32_t)d_sorted_tok[tok_start + tid] >> 3) : 0u;
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint32_t sh = tid4 * 8u;
    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 64u) {
        /* Issue weight & scale loads BEFORE s_x STS.128 & __syncthreads() to overlap DRAM latency! */
        const uint32_t j0 = k0 >> 4;
        const uint32_t qoff = (k0 >> 1) + tid4 * 8u;
        const uint2 q0 = ld_stream_256b_u2(wr0 + qoff);
        const uint2 q1 = ld_stream_256b_u2(wr1 + qoff);
        const uint32_t raw_sc0 = ld_nc_u32(sr0 + j0);
        const uint32_t raw_sc1 = ld_nc_u32(sr1 + j0);

        #pragma unroll
        for (uint32_t step = 0u; step < LOAD_STEPS; ++step) {
            const uint32_t idx = tid + step * 128u;
            const uint32_t t_loc = idx >> 3;
            const uint32_t c8    = idx & 7u;
            const uint4 xv = (t_loc < batch)
                ? *(const uint4*)(d_x + (size_t)s_toks[t_loc] * INK2_H + k0 + c8 * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(&s_x[t_loc][c8 * 4u]) = xv;
        }
        __syncthreads();

        uint32_t sc0[4], sc1[4];
        e4m3x4_to_bf16x2_quad_sm121(raw_sc0, sc0[0], sc0[1], sc0[2], sc0[3]);
        e4m3x4_to_bf16x2_quad_sm121(raw_sc1, sc1[0], sc1[1], sc1[2], sc1[3]);

        #pragma unroll
        for (uint32_t kb = 0u; kb < 4u; ++kb) {
            const uint32_t src_lane = (gid << 2) | kb;
            const uint32_t q0_lo = __shfl_sync(0xffffffffu, q0.x, src_lane);
            const uint32_t q0_hi = __shfl_sync(0xffffffffu, q0.y, src_lane);
            const uint32_t q1_lo = __shfl_sync(0xffffffffu, q1.x, src_lane);
            const uint32_t q1_hi = __shfl_sync(0xffffffffu, q1.y, src_lane);

            const uint32_t a0 = e2m1x2_scaled_bf16x2_sm121(q0_lo >> sh, sc0[kb]);
            const uint32_t a1 = e2m1x2_scaled_bf16x2_sm121(q1_lo >> sh, sc1[kb]);
            const uint32_t a2 = e2m1x2_scaled_bf16x2_sm121(q0_hi >> sh, sc0[kb]);
            const uint32_t a3 = e2m1x2_scaled_bf16x2_sm121(q1_hi >> sh, sc1[kb]);

            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint32_t b0 = s_x[ns * 8u + gid][kb * 8u + tid4];
                const uint32_t b1 = s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t i0 = r0 >> 1;
    const uint32_t i1 = r1 >> 1;
    const bool is_gate = ((gid & 1u) == 0u);

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const float v0 = d0[ns] * factor;
        const float v1 = d1[ns] * factor;
        const float v2 = d2[ns] * factor;
        const float v3 = d3[ns] * factor;
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
        if (is_gate) {
            const uint32_t ta = ns * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + ta) * INK2_I;
                dst[i0] = f32_to_bf16(dev_softcapped_swiglu(v0, p0));
                dst[i1] = f32_to_bf16(dev_softcapped_swiglu(v2, p2));
            }
            if (tb < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + tb) * INK2_I;
                dst[i0] = f32_to_bf16(dev_softcapped_swiglu(v1, p1));
                dst[i1] = f32_to_bf16(dev_softcapped_swiglu(v3, p3));
            }
        }
    }
}

template <uint32_t BM>
__global__ void __launch_bounds__(128) k_moe_nvfp4_w2_tc(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ d_w2,
    const uint8_t* __restrict__ d_w2_scale,
    const float* __restrict__ d_w2_factor,
    __nv_bfloat16* __restrict__ d_sorted_out)
{
    constexpr uint32_t NS = BM / 8u;
    constexpr uint32_t LOAD_STEPS = (BM * 8u) / 128u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm = d_tiles[tile_id];
    const uint32_t e = tm.expert;
    const uint32_t batch = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + gid;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w2       + ((size_t)e * INK2_H + r0) * (INK2_I / 2u);
    const uint8_t* wr1 = d_w2       + ((size_t)e * INK2_H + r1) * (INK2_I / 2u);
    const uint8_t* sr0 = d_w2_scale + ((size_t)e * INK2_H + r0) * (INK2_I / 16u);
    const uint8_t* sr1 = d_w2_scale + ((size_t)e * INK2_H + r1) * (INK2_I / 16u);
    const float factor = d_w2_factor[e];

    __shared__ uint32_t s_x[BM][36];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint32_t sh = tid4 * 8u;
    for (uint32_t k0 = 0u; k0 < INK2_I; k0 += 64u) {
        const uint32_t j0 = k0 >> 4;
        const uint32_t qoff = (k0 >> 1) + tid4 * 8u;
        const uint2 q0 = ld_stream_256b_u2(wr0 + qoff);
        const uint2 q1 = ld_stream_256b_u2(wr1 + qoff);
        const uint32_t raw_sc0 = ld_nc_u32(sr0 + j0);
        const uint32_t raw_sc1 = ld_nc_u32(sr1 + j0);

        #pragma unroll
        for (uint32_t step = 0u; step < LOAD_STEPS; ++step) {
            const uint32_t idx = tid + step * 128u;
            const uint32_t t_loc = idx >> 3;
            const uint32_t c8    = idx & 7u;
            const uint4 xv = (t_loc < batch)
                ? *(const uint4*)(d_act_buf + (size_t)(tok_start + t_loc) * INK2_I + k0 + c8 * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(&s_x[t_loc][c8 * 4u]) = xv;
        }
        __syncthreads();

        uint32_t sc0[4], sc1[4];
        e4m3x4_to_bf16x2_quad_sm121(raw_sc0, sc0[0], sc0[1], sc0[2], sc0[3]);
        e4m3x4_to_bf16x2_quad_sm121(raw_sc1, sc1[0], sc1[1], sc1[2], sc1[3]);

        #pragma unroll
        for (uint32_t kb = 0u; kb < 4u; ++kb) {
            const uint32_t src_lane = (gid << 2) | kb;
            const uint32_t q0_lo = __shfl_sync(0xffffffffu, q0.x, src_lane);
            const uint32_t q0_hi = __shfl_sync(0xffffffffu, q0.y, src_lane);
            const uint32_t q1_lo = __shfl_sync(0xffffffffu, q1.x, src_lane);
            const uint32_t q1_hi = __shfl_sync(0xffffffffu, q1.y, src_lane);

            const uint32_t a0 = e2m1x2_scaled_bf16x2_sm121(q0_lo >> sh, sc0[kb]);
            const uint32_t a1 = e2m1x2_scaled_bf16x2_sm121(q1_lo >> sh, sc1[kb]);
            const uint32_t a2 = e2m1x2_scaled_bf16x2_sm121(q0_hi >> sh, sc0[kb]);
            const uint32_t a3 = e2m1x2_scaled_bf16x2_sm121(q1_hi >> sh, sc1[kb]);

            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint32_t b0 = s_x[ns * 8u + gid][kb * 8u + tid4];
                const uint32_t b1 = s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            __nv_bfloat16* dst = d_sorted_out + (size_t)(tok_start + ta) * INK2_H;
            dst[r0] = f32_to_bf16(d0[ns] * factor);
            dst[r1] = f32_to_bf16(d2[ns] * factor);
        }
        if (tb < batch) {
            __nv_bfloat16* dst = d_sorted_out + (size_t)(tok_start + tb) * INK2_H;
            dst[r0] = f32_to_bf16(d1[ns] * factor);
            dst[r1] = f32_to_bf16(d3[ns] * factor);
        }
    }
}

/* Decode NVFP4 w13 (M < 8):
 * 16-thread half-warp (8 channels/CTA -> 1152 CTAs = 24 exact waves on 48 SMs):
 *   - Blocks 0..127: 4 x 128-bit ld_evict_first_u4 (256B coalesced!) + 16-bit uint16_t scales (32B full sector!)
 *   - Blocks 128..143: 1 x 64-bit ld_evict_first_u2 (128B coalesced!) + 8-bit scale
 *   - 100.0% lane utilization, REG=48, 0 spills! */
__global__ void __launch_bounds__(128) k_moe_nvfp4_w13(const __nv_bfloat16* __restrict__ x,
                                                       const int32_t* __restrict__ top_idx,
                                                       const uint8_t* __restrict__ w13,
                                                       const uint8_t* __restrict__ w13_scale,
                                                       const float* __restrict__ w13_factor,
                                                       __nv_bfloat16* __restrict__ act_buf,
                                                       uint32_t M) {
    const uint32_t mk = blockIdx.y;
    const uint32_t m  = mk / INK2_TOP_K;
    const uint32_t slot_k = mk % INK2_TOP_K;
    const uint32_t hw = threadIdx.x >> 4;   /* 0..7 */
    const uint32_t hl = threadIdx.x & 15u;  /* 0..15 */
    const uint32_t i = blockIdx.x * 8u + hw;
    if (m >= M || i >= INK2_I) return;

    const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
    const float factor = w13_factor[e];
    const uint64_t pol = l2_evict_first_policy();

    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = w13 + g_row * (INK2_H / 2u);
    const uint8_t* wu = w13 + u_row * (INK2_H / 2u);
    const uint8_t* sg = w13_scale + g_row * (INK2_H / 16u);
    const uint8_t* su = w13_scale + u_row * (INK2_H / 16u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    #pragma unroll 2
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t pblk = it * 16u + hl;
        const uint4 qg = ld_evict_first_u4(wg + pblk * 16u, pol);
        const uint4 qu = ld_evict_first_u4(wu + pblk * 16u, pol);
        const float2 sg2 = fp8x2_to_f32x2(ld_nc_u16(sg + pblk * 2u));
        const float2 su2 = fp8x2_to_f32x2(ld_nc_u16(su + pblk * 2u));

        const __nv_bfloat16* xb = xp + pblk * 32u;
        {
            const uint4 xv0 = *(const uint4*)(xb + 0u);
            const uint4 xv1 = *(const uint4*)(xb + 8u);
            const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
            acc_g = fmaf(fp4_block16_dot_reg(qg.x, qg.y, x0, x1, x2, x3), sg2.x, acc_g);
            acc_u = fmaf(fp4_block16_dot_reg(qu.x, qu.y, x0, x1, x2, x3), su2.x, acc_u);
        }
        {
            const uint4 xv2 = *(const uint4*)(xb + 16u);
            const uint4 xv3 = *(const uint4*)(xb + 24u);
            const float4 x0 = make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w));
            acc_g = fmaf(fp4_block16_dot_reg(qg.z, qg.w, x0, x1, x2, x3), sg2.y, acc_g);
            acc_u = fmaf(fp4_block16_dot_reg(qu.z, qu.w, x0, x1, x2, x3), su2.y, acc_u);
        }
    }

    {
        const uint32_t blk = 128u + hl;
        const uint2 qg = ld_evict_first_u2(wg + blk * 8u, pol);
        const uint2 qu = ld_evict_first_u2(wu + blk * 8u, pol);
        const __nv_bfloat16* xb = xp + blk * 16u;
        const uint4 xv0 = *(const uint4*)(xb + 0u);
        const uint4 xv1 = *(const uint4*)(xb + 8u);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
        acc_g = fmaf(fp4_block16_dot_reg(qg.x, qg.y, x0, x1, x2, x3), e4m3_to_f32(sg[blk]), acc_g);
        acc_u = fmaf(fp4_block16_dot_reg(qu.x, qu.y, x0, x1, x2, x3), e4m3_to_f32(su[blk]), acc_u);
    }

    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    acc_g = subwarp_sum16(acc_g, hmask) * factor;
    acc_u = subwarp_sum16(acc_u, hmask) * factor;
    if (hl == 0u) {
        act_buf[(size_t)mk * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(acc_g, acc_u));
    }
}

/* Decode NVFP4 w2 (M < 8):
 * 16 quarter-warps -> 144 CTAs = 3 waves. Full unroll 2-expert MLP 128-bit loads (59.2 us!). */
__global__ void __launch_bounds__(128) k_moe_nvfp4_w2(const __nv_bfloat16* __restrict__ act_buf,
                                                      const int32_t* __restrict__ top_idx,
                                                      const float* __restrict__ top_w,
                                                      const uint8_t* __restrict__ w2,
                                                      const uint8_t* __restrict__ w2_scale,
                                                      const float* __restrict__ w2_factor,
                                                      __nv_bfloat16* __restrict__ out,
                                                      uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t qw = threadIdx.x >> 3;   /* 0..15 */
    const uint32_t ql = threadIdx.x & 7u;   /* 0..7 */
    const uint32_t r = blockIdx.x * 16u + qw;
    if (m >= M || r >= INK2_H) return;

    __shared__ int32_t s_e[INK2_TOP_K];
    __shared__ float   s_sc[INK2_TOP_K];
    if (threadIdx.x < INK2_TOP_K) {
        const int32_t e = top_idx[(size_t)m * INK2_TOP_K + threadIdx.x];
        s_e[threadIdx.x]  = e;
        s_sc[threadIdx.x] = w2_factor[e] * top_w[(size_t)m * INK2_TOP_K + threadIdx.x];
    }
    __syncthreads();

    const uint64_t pol = l2_evict_first_policy();
    const uint32_t qmask = 0xffu << (threadIdx.x & 24u);

    float total = 0.0f;
    for (uint32_t sk = 0u; sk < INK2_TOP_K; sk += 2u) {
        const size_t w_row0 = (size_t)s_e[sk]      * INK2_H + r;
        const size_t w_row1 = (size_t)s_e[sk + 1u] * INK2_H + r;
        const uint8_t* wp0 = w2       + w_row0 * (INK2_I / 2u);
        const uint8_t* wp1 = w2       + w_row1 * (INK2_I / 2u);
        const uint8_t* sp0 = w2_scale + w_row0 * (INK2_I / 16u);
        const uint8_t* sp1 = w2_scale + w_row1 * (INK2_I / 16u);
        const __nv_bfloat16* ap0 = act_buf + ((size_t)m * INK2_TOP_K + sk)      * INK2_I;
        const __nv_bfloat16* ap1 = act_buf + ((size_t)m * INK2_TOP_K + sk + 1u) * INK2_I;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t pblk = p * 8u + ql;
            const uint4 q0 = ld_evict_first_u4(wp0 + pblk * 16u, pol);
            const uint4 q1 = ld_evict_first_u4(wp1 + pblk * 16u, pol);
            const float2 sc0 = fp8x2_to_f32x2(ld_nc_u16(sp0 + pblk * 2u));
            const float2 sc1 = fp8x2_to_f32x2(ld_nc_u16(sp1 + pblk * 2u));

            const __nv_bfloat16* ab0 = ap0 + pblk * 32u;
            {
                const uint4 av0 = *(const uint4*)(ab0 + 0u);
                const uint4 av1 = *(const uint4*)(ab0 + 8u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                acc0 = fmaf(fp4_block16_dot_reg(q0.x, q0.y, a0, a1, a2, a3), sc0.x, acc0);
            }
            {
                const uint4 av2 = *(const uint4*)(ab0 + 16u);
                const uint4 av3 = *(const uint4*)(ab0 + 24u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av2.x), bf16x2_hi_f32(av2.x), bf16x2_lo_f32(av2.y), bf16x2_hi_f32(av2.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av2.z), bf16x2_hi_f32(av2.z), bf16x2_lo_f32(av2.w), bf16x2_hi_f32(av2.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av3.x), bf16x2_hi_f32(av3.x), bf16x2_lo_f32(av3.y), bf16x2_hi_f32(av3.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av3.z), bf16x2_hi_f32(av3.z), bf16x2_lo_f32(av3.w), bf16x2_hi_f32(av3.w));
                acc0 = fmaf(fp4_block16_dot_reg(q0.z, q0.w, a0, a1, a2, a3), sc0.y, acc0);
            }

            const __nv_bfloat16* ab1 = ap1 + pblk * 32u;
            {
                const uint4 av0 = *(const uint4*)(ab1 + 0u);
                const uint4 av1 = *(const uint4*)(ab1 + 8u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                acc1 = fmaf(fp4_block16_dot_reg(q1.x, q1.y, a0, a1, a2, a3), sc1.x, acc1);
            }
            {
                const uint4 av2 = *(const uint4*)(ab1 + 16u);
                const uint4 av3 = *(const uint4*)(ab1 + 24u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av2.x), bf16x2_hi_f32(av2.x), bf16x2_lo_f32(av2.y), bf16x2_hi_f32(av2.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av2.z), bf16x2_hi_f32(av2.z), bf16x2_lo_f32(av2.w), bf16x2_hi_f32(av2.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av3.x), bf16x2_hi_f32(av3.x), bf16x2_lo_f32(av3.y), bf16x2_hi_f32(av3.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av3.z), bf16x2_hi_f32(av3.z), bf16x2_lo_f32(av3.w), bf16x2_hi_f32(av3.w));
                acc1 = fmaf(fp4_block16_dot_reg(q1.z, q1.w, a0, a1, a2, a3), sc1.y, acc1);
            }
        }

        {
            const uint32_t blk = 64u + ql;
            const uint2 q0 = ld_evict_first_u2(wp0 + blk * 8u, pol);
            const uint2 q1 = ld_evict_first_u2(wp1 + blk * 8u, pol);
            {
                const __nv_bfloat16* ab0 = ap0 + blk * 16u;
                const uint4 av0 = *(const uint4*)(ab0 + 0u);
                const uint4 av1 = *(const uint4*)(ab0 + 8u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                acc0 = fmaf(fp4_block16_dot_reg(q0.x, q0.y, a0, a1, a2, a3), e4m3_to_f32(sp0[blk]), acc0);
            }
            {
                const __nv_bfloat16* ab1 = ap1 + blk * 16u;
                const uint4 av0 = *(const uint4*)(ab1 + 0u);
                const uint4 av1 = *(const uint4*)(ab1 + 8u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                acc1 = fmaf(fp4_block16_dot_reg(q1.x, q1.y, a0, a1, a2, a3), e4m3_to_f32(sp1[blk]), acc1);
            }
        }

        total = fmaf(subwarp_sum8(acc0, qmask), s_sc[sk],      total);
        total = fmaf(subwarp_sum8(acc1, qmask), s_sc[sk + 1u], total);
    }

    if (ql == 0u) {
        out[(size_t)m * INK2_H + r] = f32_to_bf16(total);
    }
}

template <uint32_t BM>
static void dispatch_moe_nvfp4_tc(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const float* d_w13_factor,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    const float* d_w2_factor,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t max_tiles = (P / BM) + INK2_N_EXP;

    k_moe_build_tiles<BM><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_counts, g_moe_scratch.d_offsets,
        g_moe_scratch.d_write_pos, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, P);

    k_moe_scatter_tokens<<<(P + 255u) / 256u, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_write_pos, g_moe_scratch.d_sorted_tok,
        g_moe_scratch.d_tok_to_sorted, P);

    dim3 g_w13(INK2_W13_ROWS / 64u, max_tiles);
    k_moe_nvfp4_w13_tc<BM><<<g_w13, 128, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_w13_factor, d_act_buf);

    dim3 g_w2(INK2_H / 64u, max_tiles);
    k_moe_nvfp4_w2_tc<BM><<<g_w2, 128, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        d_w2, d_w2_scale, d_w2_factor, g_moe_scratch.d_sorted_out);

    k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
        g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
}

/* Grouped Coalesced 128-bit NVFP4 Experts for small batches (2 <= M <= 8, e.g. M=8 DSpark verify):
 * Reads each active expert's weights EXACTLY ONCE with 100%-coalesced 256B half-warp L2::evict_first
 * loads (zero L2::256B stride amplification, zero BM=16 padding waste, STACK:0 LOCAL:0). */
__global__ void __launch_bounds__(128) k_moe_nvfp4_w13_grouped8(
    const __nv_bfloat16* __restrict__ d_x,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w13,
    const uint8_t* __restrict__ d_w13_scale,
    const float* __restrict__ d_w13_factor,
    __nv_bfloat16* __restrict__ d_act_buf)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm = d_tiles[tile_id];
    const uint32_t e = tm.expert;
    const uint32_t batch = tm.tok_cnt; /* 1..8 */
    const uint32_t tok_start = tm.tok_start;

    const uint32_t hw = threadIdx.x >> 4;   /* 0..7 */
    const uint32_t hl = threadIdx.x & 15u;  /* 0..15 */
    const uint32_t i  = blockIdx.x * 8u + hw;
    if (i >= INK2_I) return;

    __shared__ uint32_t s_toks[8];
    if (threadIdx.x < 8u) {
        s_toks[threadIdx.x] = (threadIdx.x < batch) ? ((uint32_t)d_sorted_tok[tok_start + threadIdx.x] >> 3) : 0u;
    }
    __syncthreads();

    const float factor = d_w13_factor[e];
    const uint64_t pol = l2_evict_first_policy();
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = d_w13       + g_row * (INK2_H / 2u);
    const uint8_t* wu = d_w13       + u_row * (INK2_H / 2u);
    const uint8_t* sg = d_w13_scale + g_row * (INK2_H / 16u);
    const uint8_t* su = d_w13_scale + u_row * (INK2_H / 16u);

    float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t pblk = it * 16u + hl;
        const uint4 qg = ld_evict_first_u4(wg + pblk * 16u, pol);
        const uint4 qu = ld_evict_first_u4(wu + pblk * 16u, pol);
        const float2 sg2 = fp8x2_to_f32x2(ld_nc_u16(sg + pblk * 2u));
        const float2 su2 = fp8x2_to_f32x2(ld_nc_u16(su + pblk * 2u));
        const uint32_t xoff = pblk * 32u;

        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t >= batch) break;
            const __nv_bfloat16* xb = d_x + (size_t)s_toks[t] * INK2_H + xoff;
            {
                const uint4 xv0 = __ldg((const uint4*)(xb + 0u));
                const uint4 xv1 = __ldg((const uint4*)(xb + 8u));
                const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
                const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
                const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
                const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
                acc_g[t] = fmaf(fp4_block16_dot_reg(qg.x, qg.y, x0, x1, x2, x3), sg2.x, acc_g[t]);
                acc_u[t] = fmaf(fp4_block16_dot_reg(qu.x, qu.y, x0, x1, x2, x3), su2.x, acc_u[t]);
            }
            {
                const uint4 xv2 = __ldg((const uint4*)(xb + 16u));
                const uint4 xv3 = __ldg((const uint4*)(xb + 24u));
                const float4 x0 = make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y));
                const float4 x1 = make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w));
                const float4 x2 = make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y));
                const float4 x3 = make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w));
                acc_g[t] = fmaf(fp4_block16_dot_reg(qg.z, qg.w, x0, x1, x2, x3), sg2.y, acc_g[t]);
                acc_u[t] = fmaf(fp4_block16_dot_reg(qu.z, qu.w, x0, x1, x2, x3), su2.y, acc_u[t]);
            }
        }
    }

    {
        const uint32_t blk = 128u + hl;
        const uint2 qg = ld_evict_first_u2(wg + blk * 8u, pol);
        const uint2 qu = ld_evict_first_u2(wu + blk * 8u, pol);
        const float scg = e4m3_to_f32(sg[blk]);
        const float scu = e4m3_to_f32(su[blk]);
        const uint32_t xoff = blk * 16u;

        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t >= batch) break;
            const __nv_bfloat16* xb = d_x + (size_t)s_toks[t] * INK2_H + xoff;
            const uint4 xv0 = __ldg((const uint4*)(xb + 0u));
            const uint4 xv1 = __ldg((const uint4*)(xb + 8u));
            const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
            acc_g[t] = fmaf(fp4_block16_dot_reg(qg.x, qg.y, x0, x1, x2, x3), scg, acc_g[t]);
            acc_u[t] = fmaf(fp4_block16_dot_reg(qu.x, qu.y, x0, x1, x2, x3), scu, acc_u[t]);
        }
    }

    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
        if (t >= batch) break;
        const float vg = subwarp_sum16(acc_g[t], hmask) * factor;
        const float vu = subwarp_sum16(acc_u[t], hmask) * factor;
        if (hl == 0u) {
            d_act_buf[(size_t)(tok_start + t) * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(vg, vu));
        }
    }
}

__global__ void __launch_bounds__(128) k_moe_nvfp4_w2_grouped8(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ d_w2,
    const uint8_t* __restrict__ d_w2_scale,
    const float* __restrict__ d_w2_factor,
    float* __restrict__ d_sorted_out_f32)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm = d_tiles[tile_id];
    const uint32_t e = tm.expert;
    const uint32_t batch = tm.tok_cnt; /* 1..8 */
    const uint32_t tok_start = tm.tok_start;

    /* 16 quarter-warps (8 lanes/row, 16 rows/CTA) -> 9 EXACT iters (72 blocks), 0-ULP match to M=1 k_moe_nvfp4_w2! */
    const uint32_t qw = threadIdx.x >> 3;   /* 0..15 */
    const uint32_t ql = threadIdx.x & 7u;   /* 0..7 */
    const uint32_t r  = blockIdx.x * 16u + qw;
    if (r >= INK2_H) return;

    const float factor = d_w2_factor[e];
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* wr = d_w2       + ((size_t)e * INK2_H + r) * (INK2_I / 2u);
    const uint8_t* sr = d_w2_scale + ((size_t)e * INK2_H + r) * (INK2_I / 16u);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (uint32_t it = 0u; it < 9u; ++it) {
        const uint32_t blk = it * 8u + ql;
        const uint2 q = ld_evict_first_u2(wr + blk * 8u, pol);
        const float sc = e4m3_to_f32(sr[blk]);
        const uint32_t xoff = blk * 16u;

        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t >= batch) break;
            const __nv_bfloat16* xb = d_act_buf + (size_t)(tok_start + t) * INK2_I + xoff;
            const uint4 xv0 = __ldg((const uint4*)(xb + 0u));
            const uint4 xv1 = __ldg((const uint4*)(xb + 8u));
            const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
            acc[t] = fmaf(fp4_block16_dot_reg(q.x, q.y, x0, x1, x2, x3), sc, acc[t]);
        }
    }

    const uint32_t qmask = 0xffu << (threadIdx.x & 24u);
    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
        if (t >= batch) break;
        const float v = subwarp_sum8(acc[t], qmask) * factor;
        if (ql == 0u) {
            d_sorted_out_f32[(size_t)(tok_start + t) * INK2_H + r] = v;
        }
    }
}

static void dispatch_moe_nvfp4_grouped_small(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const float* d_w13_factor,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    const float* d_w2_factor,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t max_tiles = (P / 8u) + INK2_N_EXP;
    float* d_sorted_f32 = reinterpret_cast<float*>(g_moe_scratch.d_sorted_out);

    k_moe_build_tiles<8u><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_counts, g_moe_scratch.d_offsets,
        g_moe_scratch.d_write_pos, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, P);

    k_moe_scatter_tokens<<<(P + 255u) / 256u, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_write_pos, g_moe_scratch.d_sorted_tok,
        g_moe_scratch.d_tok_to_sorted, P);

    dim3 g_w13((INK2_I + 7u) / 8u, max_tiles);
    k_moe_nvfp4_w13_grouped8<<<g_w13, 128, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_w13_factor, d_act_buf);

    dim3 g_w2((INK2_H + 15u) / 16u, max_tiles);
    k_moe_nvfp4_w2_grouped8<<<g_w2, 128, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        d_w2, d_w2_scale, d_w2_factor, d_sorted_f32);

    k_moe_scatter_reduce_f32<<<M, 288, 0, stream>>>(
        d_sorted_f32, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
}

void launch_moe_nvfp4(const __nv_bfloat16* d_x,
                      const int32_t* d_top_idx,
                      const float* d_top_w,
                      const uint8_t* d_w13,
                      const uint8_t* d_w13_scale,
                      const float* d_w13_factor,
                      const uint8_t* d_w2,
                      const uint8_t* d_w2_scale,
                      const float* d_w2_factor,
                      __nv_bfloat16* d_act_buf,
                      __nv_bfloat16* d_out,
                      uint32_t M,
                      cudaStream_t stream) {
    if (M == 0u) return;
    if (M >= 2u && M <= 8u && g_moe_scratch.ensure_prefill(M, stream)) {
        dispatch_moe_nvfp4_grouped_small(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                                         d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        return;
    }
    if (M > 8u && g_moe_scratch.ensure_prefill(M, stream)) {
        if (M < 128u) {
            dispatch_moe_nvfp4_tc<16u>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                                       d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        } else if (M < 384u) {
            dispatch_moe_nvfp4_tc<32u>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                                       d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        } else {
            dispatch_moe_nvfp4_tc<64u>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                                       d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        }
        return;
    }
    dim3 g1((INK2_I + 7u) / 8u, M * INK2_TOP_K);
    k_moe_nvfp4_w13<<<g1, 128, 0, stream>>>(d_x, d_top_idx, d_w13, d_w13_scale, d_w13_factor, d_act_buf, M);
    dim3 g2((INK2_H + 15u) / 16u, M);
    k_moe_nvfp4_w2<<<g2, 128, 0, stream>>>(d_act_buf, d_top_idx, d_top_w, d_w2, d_w2_scale, d_w2_factor, d_out, M);
}

/* ============================================================================
 * 5. Native MXFP8 Experts (L20..23)
 *    - Grouped BF16 Tensor-Core Prefill (M >= 8): BM in {16, 32, 64}, K_TILE=64
 *    - 256-bit Full-Warp Low-Register Decode (M < 8)
 * ============================================================================ */

template <uint32_t BM>
__global__ void __launch_bounds__(128) k_moe_mxfp8_w13_tc(
    const __nv_bfloat16* __restrict__ d_x,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w13,
    const uint8_t* __restrict__ d_w13_scale,
    __nv_bfloat16* __restrict__ d_act_buf)
{
    constexpr uint32_t NS = BM / 8u;
    constexpr uint32_t LOAD_STEPS = (BM * 8u) / 128u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm = d_tiles[tile_id];
    const uint32_t e = tm.expert;
    const uint32_t batch = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + gid;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w13       + ((size_t)e * INK2_W13_ROWS + r0) * INK2_H;
    const uint8_t* wr1 = d_w13       + ((size_t)e * INK2_W13_ROWS + r1) * INK2_H;
    const uint8_t* sr0 = d_w13_scale + ((size_t)e * INK2_W13_ROWS + r0) * (INK2_H / 32u);
    const uint8_t* sr1 = d_w13_scale + ((size_t)e * INK2_W13_ROWS + r1) * (INK2_H / 32u);

    __shared__ uint32_t s_toks[BM];
    __shared__ uint32_t s_x[BM][36];

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? ((uint32_t)d_sorted_tok[tok_start + tid] >> 3) : 0u;
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 64u) {
        const uint32_t j0 = k0 >> 5;
        const uint32_t qoff = k0 + tid4 * 16u;
        const uint4 w0 = ld_cs_u4(wr0 + qoff);
        const uint4 w1 = ld_cs_u4(wr1 + qoff);
        const uint16_t s0_pair = ld_nc_u16(sr0 + j0);
        const uint16_t s1_pair = ld_nc_u16(sr1 + j0);

        #pragma unroll
        for (uint32_t step = 0u; step < LOAD_STEPS; ++step) {
            const uint32_t idx = tid + step * 128u;
            const uint32_t t_loc = idx >> 3;
            const uint32_t c8    = idx & 7u;
            const uint4 xv = (t_loc < batch)
                ? *(const uint4*)(d_x + (size_t)s_toks[t_loc] * INK2_H + k0 + c8 * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(&s_x[t_loc][c8 * 4u]) = xv;
        }
        __syncthreads();

        const uint32_t sc0_lo = ue8m0_to_bf16x2((uint8_t)(s0_pair & 0xffu));
        const uint32_t sc0_hi = ue8m0_to_bf16x2((uint8_t)(s0_pair >> 8));
        const uint32_t sc1_lo = ue8m0_to_bf16x2((uint8_t)(s1_pair & 0xffu));
        const uint32_t sc1_hi = ue8m0_to_bf16x2((uint8_t)(s1_pair >> 8));

        #pragma unroll
        for (uint32_t kb = 0u; kb < 4u; ++kb) {
            const uint32_t src_lane = (gid << 2) | kb;
            const uint32_t sc0 = (kb < 2u) ? sc0_lo : sc0_hi;
            const uint32_t sc1 = (kb < 2u) ? sc1_lo : sc1_hi;

            uint32_t a0, a2;
            {
                const uint32_t wx = __shfl_sync(0xffffffffu, w0.x, src_lane);
                const uint32_t wy = __shfl_sync(0xffffffffu, w0.y, src_lane);
                const uint32_t wz = __shfl_sync(0xffffffffu, w0.z, src_lane);
                const uint32_t ww = __shfl_sync(0xffffffffu, w0.w, src_lane);
                const uint32_t lo = (tid4 < 2u) ? wx : wy;
                const uint32_t hi = (tid4 < 2u) ? wz : ww;
                a0 = e4m3x2_scaled_bf16x2_sm121((uint16_t)((tid4 & 1u) ? (lo >> 16) : (lo & 0xffffu)), sc0);
                a2 = e4m3x2_scaled_bf16x2_sm121((uint16_t)((tid4 & 1u) ? (hi >> 16) : (hi & 0xffffu)), sc0);
            }
            uint32_t a1, a3;
            {
                const uint32_t wx = __shfl_sync(0xffffffffu, w1.x, src_lane);
                const uint32_t wy = __shfl_sync(0xffffffffu, w1.y, src_lane);
                const uint32_t wz = __shfl_sync(0xffffffffu, w1.z, src_lane);
                const uint32_t ww = __shfl_sync(0xffffffffu, w1.w, src_lane);
                const uint32_t lo = (tid4 < 2u) ? wx : wy;
                const uint32_t hi = (tid4 < 2u) ? wz : ww;
                a1 = e4m3x2_scaled_bf16x2_sm121((uint16_t)((tid4 & 1u) ? (lo >> 16) : (lo & 0xffffu)), sc1);
                a3 = e4m3x2_scaled_bf16x2_sm121((uint16_t)((tid4 & 1u) ? (hi >> 16) : (hi & 0xffffu)), sc1);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint32_t b0 = s_x[ns * 8u + gid][kb * 8u + tid4];
                const uint32_t b1 = s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t i0 = r0 >> 1;
    const uint32_t i1 = r1 >> 1;
    const bool is_gate = ((gid & 1u) == 0u);

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const float v0 = d0[ns];
        const float v1 = d1[ns];
        const float v2 = d2[ns];
        const float v3 = d3[ns];
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
        if (is_gate) {
            const uint32_t ta = ns * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + ta) * INK2_I;
                dst[i0] = f32_to_bf16(dev_softcapped_swiglu(v0, p0));
                dst[i1] = f32_to_bf16(dev_softcapped_swiglu(v2, p2));
            }
            if (tb < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + tb) * INK2_I;
                dst[i0] = f32_to_bf16(dev_softcapped_swiglu(v1, p1));
                dst[i1] = f32_to_bf16(dev_softcapped_swiglu(v3, p3));
            }
        }
    }
}

template <uint32_t BM>
__global__ void __launch_bounds__(128) k_moe_mxfp8_w2_tc(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ d_w2,
    const uint8_t* __restrict__ d_w2_scale,
    __nv_bfloat16* __restrict__ d_sorted_out)
{
    constexpr uint32_t NS = BM / 8u;
    constexpr uint32_t LOAD_STEPS = (BM * 8u) / 128u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm = d_tiles[tile_id];
    const uint32_t e = tm.expert;
    const uint32_t batch = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + gid;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w2       + ((size_t)e * INK2_H + r0) * INK2_I;
    const uint8_t* wr1 = d_w2       + ((size_t)e * INK2_H + r1) * INK2_I;
    const uint8_t* sr0 = d_w2_scale + ((size_t)e * INK2_H + r0) * (INK2_I / 32u);
    const uint8_t* sr1 = d_w2_scale + ((size_t)e * INK2_H + r1) * (INK2_I / 32u);

    __shared__ uint32_t s_x[BM][36];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < INK2_I; k0 += 64u) {
        const uint32_t j0 = k0 >> 5;
        const uint32_t qoff = k0 + tid4 * 16u;
        const uint4 w0 = ld_cs_u4(wr0 + qoff);
        const uint4 w1 = ld_cs_u4(wr1 + qoff);
        const uint16_t s0_pair = ld_nc_u16(sr0 + j0);
        const uint16_t s1_pair = ld_nc_u16(sr1 + j0);

        #pragma unroll
        for (uint32_t step = 0u; step < LOAD_STEPS; ++step) {
            const uint32_t idx = tid + step * 128u;
            const uint32_t t_loc = idx >> 3;
            const uint32_t c8    = idx & 7u;
            const uint4 xv = (t_loc < batch)
                ? *(const uint4*)(d_act_buf + (size_t)(tok_start + t_loc) * INK2_I + k0 + c8 * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(&s_x[t_loc][c8 * 4u]) = xv;
        }
        __syncthreads();

        const uint32_t sc0_lo = ue8m0_to_bf16x2((uint8_t)(s0_pair & 0xffu));
        const uint32_t sc0_hi = ue8m0_to_bf16x2((uint8_t)(s0_pair >> 8));
        const uint32_t sc1_lo = ue8m0_to_bf16x2((uint8_t)(s1_pair & 0xffu));
        const uint32_t sc1_hi = ue8m0_to_bf16x2((uint8_t)(s1_pair >> 8));

        #pragma unroll
        for (uint32_t kb = 0u; kb < 4u; ++kb) {
            const uint32_t src_lane = (gid << 2) | kb;
            const uint32_t sc0 = (kb < 2u) ? sc0_lo : sc0_hi;
            const uint32_t sc1 = (kb < 2u) ? sc1_lo : sc1_hi;

            uint32_t a0, a2;
            {
                const uint32_t wx = __shfl_sync(0xffffffffu, w0.x, src_lane);
                const uint32_t wy = __shfl_sync(0xffffffffu, w0.y, src_lane);
                const uint32_t wz = __shfl_sync(0xffffffffu, w0.z, src_lane);
                const uint32_t ww = __shfl_sync(0xffffffffu, w0.w, src_lane);
                const uint32_t lo = (tid4 < 2u) ? wx : wy;
                const uint32_t hi = (tid4 < 2u) ? wz : ww;
                a0 = e4m3x2_scaled_bf16x2_sm121((uint16_t)((tid4 & 1u) ? (lo >> 16) : (lo & 0xffffu)), sc0);
                a2 = e4m3x2_scaled_bf16x2_sm121((uint16_t)((tid4 & 1u) ? (hi >> 16) : (hi & 0xffffu)), sc0);
            }
            uint32_t a1, a3;
            {
                const uint32_t wx = __shfl_sync(0xffffffffu, w1.x, src_lane);
                const uint32_t wy = __shfl_sync(0xffffffffu, w1.y, src_lane);
                const uint32_t wz = __shfl_sync(0xffffffffu, w1.z, src_lane);
                const uint32_t ww = __shfl_sync(0xffffffffu, w1.w, src_lane);
                const uint32_t lo = (tid4 < 2u) ? wx : wy;
                const uint32_t hi = (tid4 < 2u) ? wz : ww;
                a1 = e4m3x2_scaled_bf16x2_sm121((uint16_t)((tid4 & 1u) ? (lo >> 16) : (lo & 0xffffu)), sc1);
                a3 = e4m3x2_scaled_bf16x2_sm121((uint16_t)((tid4 & 1u) ? (hi >> 16) : (hi & 0xffffu)), sc1);
            }

            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint32_t b0 = s_x[ns * 8u + gid][kb * 8u + tid4];
                const uint32_t b1 = s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            __nv_bfloat16* dst = d_sorted_out + (size_t)(tok_start + ta) * INK2_H;
            dst[r0] = f32_to_bf16(d0[ns]);
            dst[r1] = f32_to_bf16(d2[ns]);
        }
        if (tb < batch) {
            __nv_bfloat16* dst = d_sorted_out + (size_t)(tok_start + tb) * INK2_H;
            dst[r0] = f32_to_bf16(d1[ns]);
            dst[r1] = f32_to_bf16(d3[ns]);
        }
    }
}

__device__ __forceinline__ float fp8_block16_dot_reg(
    const uint4& wv,
    const float4& x0, const float4& x1, const float4& x2, const float4& x3) {
    return fp8_quad_dot(wv.x, x0) + fp8_quad_dot(wv.y, x1) +
           fp8_quad_dot(wv.z, x2) + fp8_quad_dot(wv.w, x3);
}

/* Decode MXFP8 w13 (M < 8):
 * Full warp (32 threads) x 256-bit L2::evict_first loads + split 16-elem reg reuse (REG=48!). */
__global__ void __launch_bounds__(128) k_moe_mxfp8_w13(const __nv_bfloat16* __restrict__ x,
                                                       const int32_t* __restrict__ top_idx,
                                                       const uint8_t* __restrict__ w13,
                                                       const uint8_t* __restrict__ w13_scale,
                                                       __nv_bfloat16* __restrict__ act_buf,
                                                       uint32_t M) {
    const uint32_t mk = blockIdx.y;
    const uint32_t m  = mk / INK2_TOP_K;
    const uint32_t slot_k = mk % INK2_TOP_K;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * 4u + warp;
    if (m >= M || i >= INK2_I) return;

    const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
    const uint64_t pol = l2_evict_first_policy();
    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = w13 + g_row * INK2_H;
    const uint8_t* wu = w13 + u_row * INK2_H;
    const uint8_t* sg = w13_scale + g_row * (INK2_H / 32u);
    const uint8_t* su = w13_scale + u_row * (INK2_H / 32u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t blk = lane; blk < (INK2_H / 32u); blk += 32u) {
        uint4 wg0, wg1, wu0, wu1;
        ld_evict_first_256b_u8(wg + blk * 32u, pol, wg0, wg1);
        ld_evict_first_256b_u8(wu + blk * 32u, pol, wu0, wu1);
        const float sc_g = ue8m0_to_f32(sg[blk]);
        const float sc_u = ue8m0_to_f32(su[blk]);

        const __nv_bfloat16* xb = xp + blk * 32u;
        float dg, du;
        {
            const uint4 xv0 = *(const uint4*)(xb + 0u);
            const uint4 xv1 = *(const uint4*)(xb + 8u);
            const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
            dg = fp8_block16_dot_reg(wg0, x0, x1, x2, x3);
            du = fp8_block16_dot_reg(wu0, x0, x1, x2, x3);
        }
        {
            const uint4 xv2 = *(const uint4*)(xb + 16u);
            const uint4 xv3 = *(const uint4*)(xb + 24u);
            const float4 x0 = make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w));
            dg += fp8_block16_dot_reg(wg1, x0, x1, x2, x3);
            du += fp8_block16_dot_reg(wu1, x0, x1, x2, x3);
        }
        acc_g = fmaf(dg, sc_g, acc_g);
        acc_u = fmaf(du, sc_u, acc_u);
    }

    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0u) {
        act_buf[(size_t)mk * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(acc_g, acc_u));
    }
}

/* Decode MXFP8 w2 (M < 8):
 * Full warp x 2 output rows (288 CTAs = 6 exact waves!) + 256-bit L2::evict_first loads + SMEM preload! */
__global__ void __launch_bounds__(128) k_moe_mxfp8_w2(const __nv_bfloat16* __restrict__ act_buf,
                                                      const int32_t* __restrict__ top_idx,
                                                      const float* __restrict__ top_w,
                                                      const uint8_t* __restrict__ w2,
                                                      const uint8_t* __restrict__ w2_scale,
                                                      __nv_bfloat16* __restrict__ out,
                                                      uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (m >= M || r0 >= INK2_H) return;

    __shared__ int32_t s_e[INK2_TOP_K];
    __shared__ float   s_w[INK2_TOP_K];
    if (threadIdx.x < INK2_TOP_K) {
        s_e[threadIdx.x] = top_idx[(size_t)m * INK2_TOP_K + threadIdx.x];
        s_w[threadIdx.x] = top_w[(size_t)m * INK2_TOP_K + threadIdx.x];
    }
    __syncthreads();

    const uint64_t pol = l2_evict_first_policy();

    float total0 = 0.0f, total1 = 0.0f;
    for (uint32_t slot_k = 0u; slot_k < INK2_TOP_K; ++slot_k) {
        const int32_t e = s_e[slot_k];
        const float rw = s_w[slot_k];
        const __nv_bfloat16* ap = act_buf + ((size_t)m * INK2_TOP_K + slot_k) * INK2_I;
        const size_t w_row0 = (size_t)e * INK2_H + r0;
        const uint8_t* wp0 = w2 + w_row0 * INK2_I;
        const uint8_t* wp1 = wp0 + INK2_I;
        const uint8_t* sp0 = w2_scale + w_row0 * (INK2_I / 32u);
        const uint8_t* sp1 = sp0 + (INK2_I / 32u);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t blk = lane; blk < (INK2_I / 32u); blk += 32u) {
            uint4 w0a, w0b, w1a, w1b;
            ld_evict_first_256b_u8(wp0 + blk * 32u, pol, w0a, w0b);
            ld_evict_first_256b_u8(wp1 + blk * 32u, pol, w1a, w1b);
            const float sc0 = ue8m0_to_f32(sp0[blk]);
            const float sc1 = ue8m0_to_f32(sp1[blk]);

            const __nv_bfloat16* ab = ap + blk * 32u;
            float d0, d1;
            {
                const uint4 av0 = *(const uint4*)(ab + 0u);
                const uint4 av1 = *(const uint4*)(ab + 8u);
                const float4 x0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 x1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 x2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 x3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                d0 = fp8_block16_dot_reg(w0a, x0, x1, x2, x3);
                d1 = fp8_block16_dot_reg(w1a, x0, x1, x2, x3);
            }
            {
                const uint4 av2 = *(const uint4*)(ab + 16u);
                const uint4 av3 = *(const uint4*)(ab + 24u);
                const float4 x0 = make_float4(bf16x2_lo_f32(av2.x), bf16x2_hi_f32(av2.x), bf16x2_lo_f32(av2.y), bf16x2_hi_f32(av2.y));
                const float4 x1 = make_float4(bf16x2_lo_f32(av2.z), bf16x2_hi_f32(av2.z), bf16x2_lo_f32(av2.w), bf16x2_hi_f32(av2.w));
                const float4 x2 = make_float4(bf16x2_lo_f32(av3.x), bf16x2_hi_f32(av3.x), bf16x2_lo_f32(av3.y), bf16x2_hi_f32(av3.y));
                const float4 x3 = make_float4(bf16x2_lo_f32(av3.z), bf16x2_hi_f32(av3.z), bf16x2_lo_f32(av3.w), bf16x2_hi_f32(av3.w));
                d0 += fp8_block16_dot_reg(w0b, x0, x1, x2, x3);
                d1 += fp8_block16_dot_reg(w1b, x0, x1, x2, x3);
            }
            acc0 = fmaf(d0, sc0, acc0);
            acc1 = fmaf(d1, sc1, acc1);
        }
        total0 = fmaf(warp_sum(acc0), rw, total0);
        total1 = fmaf(warp_sum(acc1), rw, total1);
    }

    if (lane == 0u) {
        out[(size_t)m * INK2_H + r0]      = f32_to_bf16(total0);
        out[(size_t)m * INK2_H + r0 + 1u] = f32_to_bf16(total1);
    }
}

template <uint32_t BM>
static void dispatch_moe_mxfp8_tc(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t max_tiles = (P / BM) + INK2_N_EXP;

    k_moe_build_tiles<BM><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_counts, g_moe_scratch.d_offsets,
        g_moe_scratch.d_write_pos, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, P);

    k_moe_scatter_tokens<<<(P + 255u) / 256u, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_write_pos, g_moe_scratch.d_sorted_tok,
        g_moe_scratch.d_tok_to_sorted, P);

    dim3 g_w13(INK2_W13_ROWS / 64u, max_tiles);
    k_moe_mxfp8_w13_tc<BM><<<g_w13, 128, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_act_buf);

    dim3 g_w2(INK2_H / 64u, max_tiles);
    k_moe_mxfp8_w2_tc<BM><<<g_w2, 128, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        d_w2, d_w2_scale, g_moe_scratch.d_sorted_out);

    k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
        g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
}

/* Grouped Coalesced 256-bit MXFP8 Experts for small batches (2 <= M <= 8):
 * Matches M=1 FP32 FMA reduction order + FP32 scatter-reduce (0-ULP match!) while reading each active expert ONCE. */
__global__ void __launch_bounds__(128) k_moe_mxfp8_w13_grouped8(
    const __nv_bfloat16* __restrict__ d_x,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w13,
    const uint8_t* __restrict__ d_w13_scale,
    __nv_bfloat16* __restrict__ d_act_buf)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm = d_tiles[tile_id];
    const uint32_t e = tm.expert;
    const uint32_t batch = tm.tok_cnt; /* 1..8 */
    const uint32_t tok_start = tm.tok_start;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i    = blockIdx.x * 4u + warp;
    if (i >= INK2_I) return;

    __shared__ uint32_t s_toks[8];
    if (threadIdx.x < 8u) {
        s_toks[threadIdx.x] = (threadIdx.x < batch) ? ((uint32_t)d_sorted_tok[tok_start + threadIdx.x] >> 3) : 0u;
    }
    __syncthreads();

    const uint64_t pol = l2_evict_first_policy();
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = d_w13       + g_row * INK2_H;
    const uint8_t* wu = d_w13       + u_row * INK2_H;
    const uint8_t* sg = d_w13_scale + g_row * (INK2_H / 32u);
    const uint8_t* su = d_w13_scale + u_row * (INK2_H / 32u);

    float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (uint32_t blk = lane; blk < (INK2_H / 32u); blk += 32u) {
        const uint32_t xoff = blk * 32u;
        {
            uint4 wg0, wg1;
            ld_evict_first_256b_u8(wg + xoff, pol, wg0, wg1);
            const float sc_g = ue8m0_to_f32(sg[blk]);
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t >= batch) break;
                const __nv_bfloat16* xb = d_x + (size_t)s_toks[t] * INK2_H + xoff;
                float dg;
                {
                    const uint4 xv0 = __ldg((const uint4*)(xb + 0u));
                    const uint4 xv1 = __ldg((const uint4*)(xb + 8u));
                    dg = fp8_block16_dot_reg(wg0,
                        make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)),
                        make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)),
                        make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)),
                        make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
                }
                {
                    const uint4 xv2 = __ldg((const uint4*)(xb + 16u));
                    const uint4 xv3 = __ldg((const uint4*)(xb + 24u));
                    dg += fp8_block16_dot_reg(wg1,
                        make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y)),
                        make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w)),
                        make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y)),
                        make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w)));
                }
                acc_g[t] = fmaf(dg, sc_g, acc_g[t]);
            }
        }
        {
            uint4 wu0, wu1;
            ld_evict_first_256b_u8(wu + xoff, pol, wu0, wu1);
            const float sc_u = ue8m0_to_f32(su[blk]);
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                if (t >= batch) break;
                const __nv_bfloat16* xb = d_x + (size_t)s_toks[t] * INK2_H + xoff;
                float du;
                {
                    const uint4 xv0 = __ldg((const uint4*)(xb + 0u));
                    const uint4 xv1 = __ldg((const uint4*)(xb + 8u));
                    du = fp8_block16_dot_reg(wu0,
                        make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)),
                        make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)),
                        make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)),
                        make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
                }
                {
                    const uint4 xv2 = __ldg((const uint4*)(xb + 16u));
                    const uint4 xv3 = __ldg((const uint4*)(xb + 24u));
                    du += fp8_block16_dot_reg(wu1,
                        make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y)),
                        make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w)),
                        make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y)),
                        make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w)));
                }
                acc_u[t] = fmaf(du, sc_u, acc_u[t]);
            }
        }
    }

    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
        if (t >= batch) break;
        const float vg = warp_sum(acc_g[t]);
        const float vu = warp_sum(acc_u[t]);
        if (lane == 0u) {
            d_act_buf[(size_t)(tok_start + t) * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(vg, vu));
        }
    }
}

__global__ void __launch_bounds__(128) k_moe_mxfp8_w2_grouped8(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ d_w2,
    const uint8_t* __restrict__ d_w2_scale,
    float* __restrict__ d_sorted_out_f32)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm = d_tiles[tile_id];
    const uint32_t e = tm.expert;
    const uint32_t batch = tm.tok_cnt; /* 1..8 */
    const uint32_t tok_start = tm.tok_start;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;
    if (r >= INK2_H) return;

    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* wp = d_w2       + ((size_t)e * INK2_H + r) * INK2_I;
    const uint8_t* sp = d_w2_scale + ((size_t)e * INK2_H + r) * (INK2_I / 32u);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (uint32_t blk = lane; blk < (INK2_I / 32u); blk += 32u) {
        const uint32_t xoff = blk * 32u;
        uint4 w0, w1;
        ld_evict_first_256b_u8(wp + xoff, pol, w0, w1);
        const float sc = ue8m0_to_f32(sp[blk]);

        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            if (t >= batch) break;
            const __nv_bfloat16* ab = d_act_buf + (size_t)(tok_start + t) * INK2_I + xoff;
            float d;
            {
                const uint4 av0 = __ldg((const uint4*)(ab + 0u));
                const uint4 av1 = __ldg((const uint4*)(ab + 8u));
                d = fp8_block16_dot_reg(w0,
                    make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y)),
                    make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w)),
                    make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y)),
                    make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w)));
            }
            {
                const uint4 av2 = __ldg((const uint4*)(ab + 16u));
                const uint4 av3 = __ldg((const uint4*)(ab + 24u));
                d += fp8_block16_dot_reg(w1,
                    make_float4(bf16x2_lo_f32(av2.x), bf16x2_hi_f32(av2.x), bf16x2_lo_f32(av2.y), bf16x2_hi_f32(av2.y)),
                    make_float4(bf16x2_lo_f32(av2.z), bf16x2_hi_f32(av2.z), bf16x2_lo_f32(av2.w), bf16x2_hi_f32(av2.w)),
                    make_float4(bf16x2_lo_f32(av3.x), bf16x2_hi_f32(av3.x), bf16x2_lo_f32(av3.y), bf16x2_hi_f32(av3.y)),
                    make_float4(bf16x2_lo_f32(av3.z), bf16x2_hi_f32(av3.z), bf16x2_lo_f32(av3.w), bf16x2_hi_f32(av3.w)));
            }
            acc[t] = fmaf(d, sc, acc[t]);
        }
    }

    #pragma unroll
    for (uint32_t t = 0u; t < 8u; ++t) {
        if (t >= batch) break;
        const float v = warp_sum(acc[t]);
        if (lane == 0u) {
            d_sorted_out_f32[(size_t)(tok_start + t) * INK2_H + r] = v;
        }
    }
}

static void dispatch_moe_mxfp8_grouped_small(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t max_tiles = (P / 8u) + INK2_N_EXP;
    float* d_sorted_f32 = reinterpret_cast<float*>(g_moe_scratch.d_sorted_out);

    k_moe_build_tiles<8u><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_counts, g_moe_scratch.d_offsets,
        g_moe_scratch.d_write_pos, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, P);

    k_moe_scatter_tokens<<<(P + 255u) / 256u, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_write_pos, g_moe_scratch.d_sorted_tok,
        g_moe_scratch.d_tok_to_sorted, P);

    dim3 g_w13((INK2_I + 3u) / 4u, max_tiles);
    k_moe_mxfp8_w13_grouped8<<<g_w13, 128, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_act_buf);

    dim3 g_w2((INK2_H + 3u) / 4u, max_tiles);
    k_moe_mxfp8_w2_grouped8<<<g_w2, 128, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        d_w2, d_w2_scale, d_sorted_f32);

    k_moe_scatter_reduce_f32<<<M, 288, 0, stream>>>(
        d_sorted_f32, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
}

void launch_moe_mxfp8(const __nv_bfloat16* d_x,
                      const int32_t* d_top_idx,
                      const float* d_top_w,
                      const uint8_t* d_w13,
                      const uint8_t* d_w13_scale,
                      const uint8_t* d_w2,
                      const uint8_t* d_w2_scale,
                      __nv_bfloat16* d_act_buf,
                      __nv_bfloat16* d_out,
                      uint32_t M,
                      cudaStream_t stream) {
    if (M == 0u) return;
    if (M >= 2u && M <= 8u && g_moe_scratch.ensure_prefill(M, stream)) {
        dispatch_moe_mxfp8_grouped_small(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                                         d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        return;
    }
    if (M > 8u && g_moe_scratch.ensure_prefill(M, stream)) {
        if (M < 128u) {
            dispatch_moe_mxfp8_tc<16u>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                                       d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        } else if (M < 384u) {
            dispatch_moe_mxfp8_tc<32u>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                                       d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        } else {
            dispatch_moe_mxfp8_tc<64u>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                                       d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        }
        return;
    }
    dim3 g1((INK2_I + 3u) / 4u, M * INK2_TOP_K);
    k_moe_mxfp8_w13<<<g1, 128, 0, stream>>>(d_x, d_top_idx, d_w13, d_w13_scale, d_act_buf, M);
    dim3 g2((INK2_H + 7u) / 8u, M);
    k_moe_mxfp8_w2<<<g2, 128, 0, stream>>>(d_act_buf, d_top_idx, d_top_w, d_w2, d_w2_scale, d_out, M);
}

} /* namespace ink2 */
} /* namespace sparkles */
