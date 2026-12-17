/*
 * SM121 CUDA Kernels for Mistral 5 NoPE MQA + SDSA Paged Attention:
 *   - Paged KV cache write (BF16 or Group-32 FP8-E4M3) for single-head K/V (D=256)
 *   - Paged 128-dim SDSA indexer key cache write
 *   - Exact SDSA 128-dim dot-product scoring & Top-K selection (K=2048/512)
 *   - Online-softmax NoPE MQA prefill & batched decode (dense & SDSA Top-K sparse)
 *
 * Zero register spills: 256 threads/CTA (1 thread per head_dim element when D=256),
 * warp-reduced dot products, shared-memory online softmax accumulator.
 */

#include "m5_common.cuh"
#include "m5_kernels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

namespace sparkles {
namespace m5 {
namespace {

/* ============================================================================
 * 1. Paged KV & SDSA Indexer Key Cache Writes
 * ============================================================================ */

__device__ __forceinline__ void copy_bf16_vec_u4(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t dim)
{
    if (((dim & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const uint32_t vdim = dim >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            dv[i] = sv[i];
        }
    } else {
        for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

__device__ __forceinline__ void write_kv_vec(
    const __nv_bfloat16* __restrict__ src,
    void* __restrict__ dst_pool,
    float* __restrict__ scale_pool,
    uint64_t slot_elem_offset,
    uint64_t slot_scale_offset,
    uint32_t head_dim,
    bool kv_fp8)
{
    if (!kv_fp8) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(dst_pool) + slot_elem_offset;
        copy_bf16_vec_u4(src, dst, head_dim);
    } else {
        /* Group-32 FP8 E4M3 quantization: 1 warp per 32 dims */
        uint8_t* dst = reinterpret_cast<uint8_t*>(dst_pool) + slot_elem_offset;
        float*   sc  = scale_pool + slot_scale_offset;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t n_groups = head_dim >> 5;
        const uint32_t n_warps  = blockDim.x >> 5;
        for (uint32_t g = warp; g < n_groups; g += n_warps) {
            const uint32_t d = (g << 5) + lane;
            const float v = __bfloat162float(src[d]);
            const float amax = warp_max(fabsf(v));
            const float s = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_s = (amax > 0.0f) ? (448.0f * fast_rcp_f32(amax)) : 1.0f;
            if (lane == 0u) sc[g] = s;
            dst[d] = dev_float_to_e4m3_rn(v * inv_s);
        }
    }
}

__global__ void k_kv_write_prefill(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ idx_k_in,
    void* __restrict__ k_cache_pool,
    void* __restrict__ v_cache_pool,
    float* __restrict__ k_scale_pool,
    float* __restrict__ v_scale_pool,
    void* __restrict__ idx_k_pool,
    float* __restrict__ idx_k_scale_pool,
    const int32_t* __restrict__ page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t pos = start_pos + t;
    const uint32_t lp  = pos / page_tokens;
    const uint32_t off = pos % page_tokens;
    const int32_t  pp  = page_table[lp];
    if (pp < 0) return;

    const uint64_t slot_idx  = (uint64_t)pp * page_tokens + off;
    const uint64_t elem_off  = slot_idx * head_dim;
    const uint64_t scale_off = slot_idx * (head_dim >> 5);

    write_kv_vec(k_in + (uint64_t)t * head_dim, k_cache_pool, k_scale_pool, elem_off, scale_off, head_dim, kv_fp8);
    write_kv_vec(v_in + (uint64_t)t * head_dim, v_cache_pool, v_scale_pool, elem_off, scale_off, head_dim, kv_fp8);

    if (idx_k_in && idx_k_pool) {
        const uint64_t idx_elem_off  = slot_idx * index_dim;
        const uint64_t idx_scale_off = slot_idx * (index_dim >> 5);
        write_kv_vec(idx_k_in + (uint64_t)t * index_dim, idx_k_pool, idx_k_scale_pool,
                     idx_elem_off, idx_scale_off, index_dim, idx_fp8);
    }
}

__global__ void k_kv_write_decode_batch(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ idx_k_in,
    void* __restrict__ k_cache_pool,
    void* __restrict__ v_cache_pool,
    float* __restrict__ k_scale_pool,
    float* __restrict__ v_scale_pool,
    void* __restrict__ idx_k_pool,
    float* __restrict__ idx_k_scale_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_positions,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t slot = d_slot_ids[b];
    const uint32_t pos  = d_positions[b];
    const uint32_t lp   = pos / page_tokens;
    const uint32_t off  = pos % page_tokens;
    const int32_t  pp   = page_tables[(uint64_t)slot * max_pages_per_seq + lp];
    if (pp < 0) return;

    const uint64_t slot_idx  = (uint64_t)pp * page_tokens + off;
    const uint64_t elem_off  = slot_idx * head_dim;
    const uint64_t scale_off = slot_idx * (head_dim >> 5);

    write_kv_vec(k_in + (uint64_t)b * head_dim, k_cache_pool, k_scale_pool, elem_off, scale_off, head_dim, kv_fp8);
    write_kv_vec(v_in + (uint64_t)b * head_dim, v_cache_pool, v_scale_pool, elem_off, scale_off, head_dim, kv_fp8);

    if (idx_k_in && idx_k_pool) {
        const uint64_t idx_elem_off  = slot_idx * index_dim;
        const uint64_t idx_scale_off = slot_idx * (index_dim >> 5);
        write_kv_vec(idx_k_in + (uint64_t)b * index_dim, idx_k_pool, idx_k_scale_pool,
                     idx_elem_off, idx_scale_off, index_dim, idx_fp8);
    }
}

/* ============================================================================
 * 2. SDSA / Multi-Head DSA Lightning Indexer Scoring (BF16 & Group-32 FP8)
 *    & Multi-CTA 3-Pass Exact Radix Top-K Selection (11+11+10 bits, 0 spills)
 * ============================================================================ */

__device__ __forceinline__ uint32_t sdsa_float_to_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

struct M5SdsaTopkMeta {
    uint32_t bin0;
    uint32_t bin1;
    uint32_t n_gt0;
    uint32_t rem0;
    uint32_t n_gt1;
    uint32_t rem1;
    uint32_t kth_key;
    uint32_t base_gt2;
    uint32_t base_eq;
    uint32_t out_cnt;
    uint32_t gt2_cnt;
    uint32_t eq_cnt;
};

static constexpr uint32_t M5_SDSA_MAX_B = 64u;
static __device__ uint32_t       g_sdsa_hist[M5_SDSA_MAX_B][2048];
static __device__ M5SdsaTopkMeta g_sdsa_meta[M5_SDSA_MAX_B];

/* Fast Prefill Group-32 FP8 DSA Indexer Scoring (D=128, H_idx<=8, page_tokens=16):
 *   - 4 query rows tiled per CTA (BLOCK_Q=4) -> 4x-32x reuse of every 128-bit FP8 key load
 *     and native SM121 cvt.rn.bf16x2.e4m3x2 unpack!
 *   - 128 threads/CTA = 4 warps, 8 lanes per key (1 uint4 = 16 E4M3 = half a group-32),
 *     4 contiguous keys per warp -> 1 full 16-key page per CTA iteration, 100% coalesced! */
__global__ void __launch_bounds__(128) k_sdsa_score_rows_fp8_d128(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t index_n_heads, uint32_t top_k,
    uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t t0 = blockIdx.y * 4u;
    if (t0 >= T) return;
    const uint32_t q_cnt       = (T - t0 < 4u) ? (T - t0) : 4u;
    const uint32_t max_ctx_blk = start_pos + t0 + q_cnt;
    const uint32_t tid         = threadIdx.x;

    if (max_ctx_blk <= top_k) {
        if (blockIdx.x == 0u && tid < q_cnt) {
            d_valid_counts[t0 + tid] = -1;
        }
        return;
    }
    if (blockIdx.x == 0u && tid < q_cnt) {
        if (start_pos + t0 + tid + 1u <= top_k) {
            d_valid_counts[t0 + tid] = -1;
        }
    }

    __shared__ __align__(16) uint4 s_q_lo[4][8][8];
    __shared__ __align__(16) uint4 s_q_hi[4][8][8];
    __shared__ float               s_w[4][8];

    const bool  has_w        = (idx_w != nullptr || index_n_heads > 1u);
    const float w_scale      = rsqrtf(128.0f * (float)index_n_heads);
    const uint32_t q_u4_row  = index_n_heads * 16u;

    for (uint32_t q = 0u; q < q_cnt; ++q) {
        if (tid < q_u4_row) {
            const uint32_t h    = tid >> 4;
            const uint32_t u    = tid & 15u;
            const uint32_t s    = u >> 1;
            const uint32_t half = u & 1u;
            const uint4* qv = reinterpret_cast<const uint4*>(
                idx_q + (uint64_t)(t0 + q) * index_n_heads * 128ull);
            if (half == 0u) s_q_lo[q][h][s] = qv[tid];
            else            s_q_hi[q][h][s] = qv[tid];
        }
        if (tid < index_n_heads) {
            s_w[q][tid] = (idx_w != nullptr)
                ? (__bfloat162float(idx_w[(uint64_t)(t0 + q) * index_n_heads + tid]) * w_scale)
                : 1.0f;
        }
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5;       /* 0..3 */
    const uint32_t lane    = tid & 31u;      /* 0..31 */
    const uint32_t off     = (warp_id << 2) + (lane >> 3); /* 0..15 within 16-key page */
    const uint32_t s       = lane & 7u;      /* 0..7 (16 dims = 1 uint4) */
    const uint32_t g32     = s >> 1;         /* 0..3 (group-32 scale index) */
    const uint32_t n_pages = (max_ctx_blk + 15u) >> 4;

    const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_pool);

    for (uint32_t lp = blockIdx.x; lp < n_pages; lp += gridDim.x) {
        const int32_t pp = page_table[lp];
        const uint32_t key_pos = (lp << 4) + off;
        const bool valid_key   = (pp >= 0) && (key_pos < max_ctx_blk);

        uint4 k16  = make_uint4(0u, 0u, 0u, 0u);
        float k_sc = 0.0f;
        if (valid_key) {
            const uint64_t slot_idx = ((uint64_t)pp << 4) + off;
            k16  = k_pool_u4[slot_idx * 8ull + s];
            k_sc = idx_k_scale_pool[slot_idx * 4ull + g32];
        }

        uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
        e4m3x4_to_bf16x2x2_sm121(k16.x, kb0, kb1);
        e4m3x4_to_bf16x2x2_sm121(k16.y, kb2, kb3);
        e4m3x4_to_bf16x2x2_sm121(k16.z, kb4, kb5);
        e4m3x4_to_bf16x2x2_sm121(k16.w, kb6, kb7);
        const uint4 k_lo4 = make_uint4(kb0, kb1, kb2, kb3);
        const uint4 k_hi4 = make_uint4(kb4, kb5, kb6, kb7);

        for (uint32_t q = 0u; q < q_cnt; ++q) {
            const uint32_t ctx_q = start_pos + t0 + q + 1u;
            if (ctx_q <= top_k) continue;

            float total = 0.0f;
            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                const uint4 ql = s_q_lo[q][h][s];
                const uint4 qh = s_q_hi[q][h][s];
                float dot = m5_bf16x8_fma_f32(0.0f, ql, k_lo4);
                dot       = m5_bf16x8_fma_f32(dot,  qh, k_hi4);
                dot      *= k_sc;
                dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (has_w) {
                    total = fmaf(fmaxf(dot, 0.0f), s_w[q][h], total);
                } else {
                    total = dot;
                }
            }
            if (key_pos < ctx_q && (lane & 7u) == 0u) {
                d_scores[(uint64_t)(t0 + q) * score_stride + key_pos] = (pp >= 0) ? total : -FLT_MAX;
            }
        }
    }
}

template <bool IDX_FP8>
__global__ void __launch_bounds__(128) k_sdsa_score_rows_general(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t ctx_len = start_pos + t + 1u;

    /* Fast path: when ctx_len <= top_k, all keys are attended; signal dense path (-1). */
    if (ctx_len <= top_k) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            d_valid_counts[t] = -1;
        }
        return;
    }

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t key_pos = blockIdx.x * 4u + warp_id;
    if (key_pos >= ctx_len) return;

    const uint32_t lp  = key_pos / page_tokens;
    const uint32_t off = key_pos % page_tokens;
    const int32_t  pp  = page_table[lp];
    if (pp < 0) {
        if (lane == 0u) d_scores[(uint64_t)t * score_stride + key_pos] = -FLT_MAX;
        return;
    }

    const uint64_t slot_idx = (uint64_t)pp * page_tokens + off;
    const float    w_scale  = rsqrtf((float)index_dim * (float)index_n_heads);

    if constexpr (!IDX_FP8) {
        const __nv_bfloat16* k_row = reinterpret_cast<const __nv_bfloat16*>(idx_k_pool) + slot_idx * index_dim;
        const bool vec4_ok = ((index_dim & 3u) == 0u) && ((((uintptr_t)idx_q | (uintptr_t)k_row) & 7u) == 0u);
        const uint32_t vdim = index_dim >> 2;

        if (idx_w == nullptr && index_n_heads <= 1u) {
            const __nv_bfloat16* q_row = idx_q + (uint64_t)t * index_dim;
            float dot = 0.0f;
            if (vec4_ok) {
                const uint2* qv = reinterpret_cast<const uint2*>(q_row);
                const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                for (uint32_t vi = lane; vi < vdim; vi += 32u) {
                    dot = m5_bf16x4_fma_f32(dot, qv[vi], kv[vi]);
                }
            } else {
                for (uint32_t d = lane; d < index_dim; d += 32u) {
                    dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(k_row[d]), dot);
                }
            }
            dot = warp_sum(dot);
            if (lane == 0u) {
                d_scores[(uint64_t)t * score_stride + key_pos] = dot;
            }
        } else {
            const __nv_bfloat16* q_base = idx_q + (uint64_t)t * index_n_heads * index_dim;
            const __nv_bfloat16* w_base = idx_w + (uint64_t)t * index_n_heads;
            float total = 0.0f;
            if (vec4_ok && vdim <= 32u) {
                const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                const uint2  k2 = (lane < vdim) ? kv[lane] : make_uint2(0u, 0u);
                for (uint32_t h = 0u; h < index_n_heads; ++h) {
                    const uint2* qv = reinterpret_cast<const uint2*>(q_base + (uint64_t)h * index_dim);
                    float dot = (lane < vdim) ? m5_bf16x4_fma_f32(0.0f, qv[lane], k2) : 0.0f;
                    dot = warp_sum(dot);
                    if (lane == 0u) {
                        const float gate = __bfloat162float(w_base[h]) * w_scale;
                        total = fmaf(fmaxf(dot, 0.0f), gate, total);
                    }
                }
            } else {
                for (uint32_t h = 0u; h < index_n_heads; ++h) {
                    const __nv_bfloat16* q_row = q_base + (uint64_t)h * index_dim;
                    float dot = 0.0f;
                    for (uint32_t d = lane; d < index_dim; d += 32u) {
                        dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(k_row[d]), dot);
                    }
                    dot = warp_sum(dot);
                    if (lane == 0u) {
                        const float gate = __bfloat162float(w_base[h]) * w_scale;
                        total = fmaf(fmaxf(dot, 0.0f), gate, total);
                    }
                }
            }
            if (lane == 0u) {
                d_scores[(uint64_t)t * score_stride + key_pos] = total;
            }
        }
    } else {
        const uint8_t* k_row = reinterpret_cast<const uint8_t*>(idx_k_pool) + slot_idx * index_dim;
        const float*   k_scp = idx_k_scale_pool + slot_idx * (index_dim >> 5);
        if (idx_w == nullptr && index_n_heads <= 1u) {
            const __nv_bfloat16* q_row = idx_q + (uint64_t)t * index_dim;
            float dot = 0.0f;
            for (uint32_t d = lane; d < index_dim; d += 32u) {
                const float kv = m5_e4m3_to_f32(k_row[d]) * k_scp[d >> 5];
                dot = fmaf(__bfloat162float(q_row[d]), kv, dot);
            }
            dot = warp_sum(dot);
            if (lane == 0u) {
                d_scores[(uint64_t)t * score_stride + key_pos] = dot;
            }
        } else {
            const __nv_bfloat16* q_base = idx_q + (uint64_t)t * index_n_heads * index_dim;
            const __nv_bfloat16* w_base = idx_w + (uint64_t)t * index_n_heads;
            float total = 0.0f;
            if (index_dim == 32u) {
                const float kv = m5_e4m3_to_f32(k_row[lane]) * k_scp[0];
                for (uint32_t h = 0u; h < index_n_heads; ++h) {
                    const __nv_bfloat16* q_row = q_base + (uint64_t)h * 32ull;
                    float dot = warp_sum(__bfloat162float(q_row[lane]) * kv);
                    if (lane == 0u) {
                        const float gate = __bfloat162float(w_base[h]) * w_scale;
                        total = fmaf(fmaxf(dot, 0.0f), gate, total);
                    }
                }
            } else {
                for (uint32_t h = 0u; h < index_n_heads; ++h) {
                    const __nv_bfloat16* q_row = q_base + (uint64_t)h * index_dim;
                    float dot = 0.0f;
                    for (uint32_t d = lane; d < index_dim; d += 32u) {
                        const float kv = m5_e4m3_to_f32(k_row[d]) * k_scp[d >> 5];
                        dot = fmaf(__bfloat162float(q_row[d]), kv, dot);
                    }
                    dot = warp_sum(dot);
                    if (lane == 0u) {
                        const float gate = __bfloat162float(w_base[h]) * w_scale;
                        total = fmaf(fmaxf(dot, 0.0f), gate, total);
                    }
                }
            }
            if (lane == 0u) {
                d_scores[(uint64_t)t * score_stride + key_pos] = total;
            }
        }
    }
}

/* Fast Graph-Safe Batched Decode/Verify Group-32 FP8 DSA Indexer Scoring (D=128, H_idx<=8, page=16):
 *   - 128-bit uint4 FP8 loads (16 E4M3 = half a group-32 per lane), 1 full 16-key page per CTA iter
 *   - Native SM121 cvt.rn.bf16x2.e4m3x2 unpack ONCE per key, reused across all 4/8 heads!
 *   - Zero bank-conflict SMEM query cache (s_q_lo/s_q_hi), zero integer div/mod!
 *   - Fused Pass-0 11-bit (2048-bin) histogram accumulation into g_sdsa_hist[b] when BUILD_HIST=true! */
template <bool BUILD_HIST>
__global__ void __launch_bounds__(128) k_sdsa_score_decode_fp8_d128(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t index_n_heads, uint32_t top_k,
    uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;

    const uint32_t ctx_len = d_seq_lens[b];
    if (ctx_len <= top_k) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            d_valid_counts[b] = -1;
        }
        return;
    }

    __shared__ __align__(16) uint4 s_q_lo[8][8];
    __shared__ __align__(16) uint4 s_q_hi[8][8];
    __shared__ float               s_w[8];
    __shared__ uint32_t            s_hist[BUILD_HIST ? 2048 : 1];

    const uint32_t tid      = threadIdx.x;
    const bool     has_w    = (idx_w != nullptr || index_n_heads > 1u);
    const float    w_scale  = rsqrtf(128.0f * (float)index_n_heads);
    const uint32_t q_u4_row = index_n_heads * 16u;

    if (tid < q_u4_row) {
        const uint32_t h    = tid >> 4;
        const uint32_t u    = tid & 15u;
        const uint32_t s    = u >> 1;
        const uint32_t half = u & 1u;
        const uint4* qv = reinterpret_cast<const uint4*>(
            idx_q + (uint64_t)b * index_n_heads * 128ull);
        if (half == 0u) s_q_lo[h][s] = qv[tid];
        else            s_q_hi[h][s] = qv[tid];
    }
    if (tid < index_n_heads) {
        s_w[tid] = (idx_w != nullptr)
            ? (__bfloat162float(idx_w[(uint64_t)b * index_n_heads + tid]) * w_scale)
            : 1.0f;
    }
    if constexpr (BUILD_HIST) {
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            s_hist[i] = 0u;
        }
    }
    __syncthreads();

    const uint32_t slot    = d_slot_ids[b];
    const int32_t* pt      = page_tables + (uint64_t)slot * max_pages_per_seq;
    const uint32_t warp_id = tid >> 5;       /* 0..3 */
    const uint32_t lane    = tid & 31u;      /* 0..31 */
    const uint32_t off     = (warp_id << 2) + (lane >> 3); /* 0..15 */
    const uint32_t s       = lane & 7u;      /* 0..7 */
    const uint32_t g32     = s >> 1;         /* 0..3 */
    const uint32_t n_pages = (ctx_len + 15u) >> 4;

    const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_pool);
    float*       out_row   = d_scores + (uint64_t)b * score_stride;

    for (uint32_t lp = blockIdx.x; lp < n_pages; lp += gridDim.x) {
        const int32_t  pp      = pt[lp];
        const uint32_t key_pos = (lp << 4) + off;
        const bool     valid   = (pp >= 0) && (key_pos < ctx_len);

        uint4 k16  = make_uint4(0u, 0u, 0u, 0u);
        float k_sc = 0.0f;
        if (valid) {
            const uint64_t slot_idx = ((uint64_t)pp << 4) + off;
            k16  = k_pool_u4[slot_idx * 8ull + s];
            k_sc = idx_k_scale_pool[slot_idx * 4ull + g32];
        }

        uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
        e4m3x4_to_bf16x2x2_sm121(k16.x, kb0, kb1);
        e4m3x4_to_bf16x2x2_sm121(k16.y, kb2, kb3);
        e4m3x4_to_bf16x2x2_sm121(k16.z, kb4, kb5);
        e4m3x4_to_bf16x2x2_sm121(k16.w, kb6, kb7);
        const uint4 k_lo4 = make_uint4(kb0, kb1, kb2, kb3);
        const uint4 k_hi4 = make_uint4(kb4, kb5, kb6, kb7);

        float total = 0.0f;
        for (uint32_t h = 0u; h < index_n_heads; ++h) {
            const uint4 ql = s_q_lo[h][s];
            const uint4 qh = s_q_hi[h][s];
            float dot = m5_bf16x8_fma_f32(0.0f, ql, k_lo4);
            dot       = m5_bf16x8_fma_f32(dot,  qh, k_hi4);
            dot      *= k_sc;
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (has_w) {
                total = fmaf(fmaxf(dot, 0.0f), s_w[h], total);
            } else {
                total = dot;
            }
        }

        if (key_pos < ctx_len && (lane & 7u) == 0u) {
            const float sc = (pp >= 0) ? total : -FLT_MAX;
            out_row[key_pos] = sc;
            if constexpr (BUILD_HIST) {
                const uint32_t bin = sdsa_float_to_key(sc) >> 21;
                atomicAdd(&s_hist[bin], 1u);
            }
        }
    }

    if constexpr (BUILD_HIST) {
        __syncthreads();
        uint32_t* gh = g_sdsa_hist[b];
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            const uint32_t c = s_hist[i];
            if (c != 0u) atomicAdd(&gh[i], c);
        }
    }
}

/* General Graph-Safe Batched Decode/Verify Indexer Scoring (BF16 or arbitrary-dim FP8):
 *   - Supports fused Pass-0 11-bit histogram accumulation when BUILD_HIST=true. */
template <bool IDX_FP8, bool BUILD_HIST>
__global__ void __launch_bounds__(128) k_sdsa_score_decode_general(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t ctx_len = d_seq_lens[b];

    if (ctx_len <= top_k) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            d_valid_counts[b] = -1;
        }
        return;
    }

    __shared__ uint32_t s_hist[BUILD_HIST ? 2048 : 1];
    if constexpr (BUILD_HIST) {
        for (uint32_t i = threadIdx.x; i < 2048u; i += 128u) {
            s_hist[i] = 0u;
        }
        __syncthreads();
    }

    const uint32_t slot       = d_slot_ids[b];
    const int32_t* pt         = page_tables + (uint64_t)slot * max_pages_per_seq;
    const uint32_t warp_id    = threadIdx.x >> 5;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t key_stride = gridDim.x * 4u;
    const uint32_t vdim       = index_dim >> 2;
    const float    w_scale    = rsqrtf((float)index_dim * (float)index_n_heads);
    float*         out_row    = d_scores + (uint64_t)b * score_stride;

    for (uint32_t key_base = blockIdx.x * 4u; key_base < ctx_len; key_base += key_stride) {
        const uint32_t key_pos = key_base + warp_id;
        if (key_pos < ctx_len) {
            const uint32_t lp  = key_pos / page_tokens;
            const uint32_t off = key_pos % page_tokens;
            const int32_t  pp  = pt[lp];

            float final_sc = -FLT_MAX;
            if (pp >= 0) {
                const uint64_t slot_idx = (uint64_t)pp * page_tokens + off;
                if constexpr (!IDX_FP8) {
                    const __nv_bfloat16* k_row = reinterpret_cast<const __nv_bfloat16*>(idx_k_pool) + slot_idx * index_dim;
                    const bool vec4_ok = ((index_dim & 3u) == 0u) && ((((uintptr_t)idx_q | (uintptr_t)k_row) & 7u) == 0u);
                    if (idx_w == nullptr && index_n_heads <= 1u) {
                        const __nv_bfloat16* q_row = idx_q + (uint64_t)b * index_dim;
                        float dot = 0.0f;
                        if (vec4_ok) {
                            const uint2* qv = reinterpret_cast<const uint2*>(q_row);
                            const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                            for (uint32_t vi = lane; vi < vdim; vi += 32u) {
                                dot = m5_bf16x4_fma_f32(dot, qv[vi], kv[vi]);
                            }
                        } else {
                            for (uint32_t d = lane; d < index_dim; d += 32u) {
                                dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(k_row[d]), dot);
                            }
                        }
                        final_sc = warp_sum(dot);
                    } else {
                        const __nv_bfloat16* q_base = idx_q + (uint64_t)b * index_n_heads * index_dim;
                        const __nv_bfloat16* w_base = idx_w + (uint64_t)b * index_n_heads;
                        float total = 0.0f;
                        if (vec4_ok && vdim <= 32u) {
                            const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                            const uint2  k2 = (lane < vdim) ? kv[lane] : make_uint2(0u, 0u);
                            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                                const uint2* qv = reinterpret_cast<const uint2*>(q_base + (uint64_t)h * index_dim);
                                float dot = (lane < vdim) ? m5_bf16x4_fma_f32(0.0f, qv[lane], k2) : 0.0f;
                                dot = warp_sum(dot);
                                if (lane == 0u) {
                                    const float gate = __bfloat162float(w_base[h]) * w_scale;
                                    total = fmaf(fmaxf(dot, 0.0f), gate, total);
                                }
                            }
                        } else {
                            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                                const __nv_bfloat16* q_row = q_base + (uint64_t)h * index_dim;
                                float dot = 0.0f;
                                for (uint32_t d = lane; d < index_dim; d += 32u) {
                                    dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(k_row[d]), dot);
                                }
                                dot = warp_sum(dot);
                                if (lane == 0u) {
                                    const float gate = __bfloat162float(w_base[h]) * w_scale;
                                    total = fmaf(fmaxf(dot, 0.0f), gate, total);
                                }
                            }
                        }
                        final_sc = total;
                    }
                } else {
                    const uint8_t* k_row = reinterpret_cast<const uint8_t*>(idx_k_pool) + slot_idx * index_dim;
                    const float*   k_scp = idx_k_scale_pool + slot_idx * (index_dim >> 5);
                    if (idx_w == nullptr && index_n_heads <= 1u) {
                        const __nv_bfloat16* q_row = idx_q + (uint64_t)b * index_dim;
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < index_dim; d += 32u) {
                            const float kv = m5_e4m3_to_f32(k_row[d]) * k_scp[d >> 5];
                            dot = fmaf(__bfloat162float(q_row[d]), kv, dot);
                        }
                        final_sc = warp_sum(dot);
                    } else {
                        const __nv_bfloat16* q_base = idx_q + (uint64_t)b * index_n_heads * index_dim;
                        const __nv_bfloat16* w_base = idx_w + (uint64_t)b * index_n_heads;
                        float total = 0.0f;
                        if (index_dim == 32u) {
                            const float kv = m5_e4m3_to_f32(k_row[lane]) * k_scp[0];
                            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                                const __nv_bfloat16* q_row = q_base + (uint64_t)h * 32ull;
                                float dot = warp_sum(__bfloat162float(q_row[lane]) * kv);
                                if (lane == 0u) {
                                    const float gate = __bfloat162float(w_base[h]) * w_scale;
                                    total = fmaf(fmaxf(dot, 0.0f), gate, total);
                                }
                            }
                        } else {
                            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                                const __nv_bfloat16* q_row = q_base + (uint64_t)h * index_dim;
                                float dot = 0.0f;
                                for (uint32_t d = lane; d < index_dim; d += 32u) {
                                    const float kv = m5_e4m3_to_f32(k_row[d]) * k_scp[d >> 5];
                                    dot = fmaf(__bfloat162float(q_row[d]), kv, dot);
                                }
                                dot = warp_sum(dot);
                                if (lane == 0u) {
                                    const float gate = __bfloat162float(w_base[h]) * w_scale;
                                    total = fmaf(fmaxf(dot, 0.0f), gate, total);
                                }
                            }
                        }
                        final_sc = total;
                    }
                }
            }
            if (lane == 0u) {
                out_row[key_pos] = final_sc;
                if constexpr (BUILD_HIST) {
                    const uint32_t bin = sdsa_float_to_key(final_sc) >> 21;
                    atomicAdd(&s_hist[bin], 1u);
                }
            }
        }
    }

    if constexpr (BUILD_HIST) {
        __syncthreads();
        uint32_t* gh = g_sdsa_hist[b];
        for (uint32_t i = threadIdx.x; i < 2048u; i += 128u) {
            const uint32_t c = s_hist[i];
            if (c != 0u) atomicAdd(&gh[i], c);
        }
    }
}

/* Multi-CTA Exact 3-Pass Radix Top-K (11-bit + 11-bit + 10-bit = 32-bit exact FP32 order):
 *   - 48 SMs scan L2-resident d_scores in parallel with 128-bit float4 loads (< 0.03 ms/layer @ 128K!)
 *   - Zero local memory, zero spills, zero race hazards, 100% CUDA Graph safe. */
template <int PASS>
__global__ void __launch_bounds__(256) k_sdsa_topk_find_bin(
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t top_k,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t ctx_len = d_seq_lens[b];
    if (ctx_len <= top_k) {
        if constexpr (PASS == 0) {
            if (threadIdx.x == 0u) d_valid_counts[b] = -1;
        }
        return;
    }

    constexpr uint32_t NBINS = (PASS < 2) ? 2048u : 1024u;
    constexpr uint32_t K_PER = NBINS >> 8; /* 8 for 2048, 4 for 1024 */

    __shared__ uint32_t s_hist[NBINS];
    __shared__ uint32_t s_gsum[256];

    const uint32_t tid = threadIdx.x;
    uint32_t* gh = g_sdsa_hist[b];
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        s_hist[i] = gh[i];
        gh[i]     = 0u;
    }
    __syncthreads();

    const uint32_t base = (255u - tid) * K_PER;
    uint32_t sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < K_PER; ++k) {
        sum += s_hist[base + k];
    }
    s_gsum[tid] = sum;
    __syncthreads();

    if (tid == 0u) {
        M5SdsaTopkMeta& meta = g_sdsa_meta[b];
        const uint32_t rem_in = (PASS == 0) ? top_k : ((PASS == 1) ? meta.rem0 : meta.rem1);
        uint32_t gt    = 0u;
        uint32_t win_t = 255u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint32_t c = s_gsum[i];
            if (gt + c >= rem_in) {
                win_t = i;
                break;
            }
            gt += c;
        }
        const uint32_t wbase = (255u - win_t) * K_PER;
        uint32_t win_bin = wbase;
        for (int k = (int)K_PER - 1; k >= 0; --k) {
            const uint32_t c = s_hist[wbase + (uint32_t)k];
            if (gt + c >= rem_in) {
                win_bin = wbase + (uint32_t)k;
                break;
            }
            gt += c;
        }
        if constexpr (PASS == 0) {
            meta.bin0    = win_bin;
            meta.n_gt0   = gt;
            meta.rem0    = rem_in - gt;
            meta.out_cnt = 0u;
        } else if constexpr (PASS == 1) {
            meta.bin1  = win_bin;
            meta.n_gt1 = gt;
            meta.rem1  = rem_in - gt;
        } else {
            meta.kth_key  = (meta.bin0 << 21) | (meta.bin1 << 10) | win_bin;
            meta.base_gt2 = meta.n_gt0 + meta.n_gt1;
            meta.base_eq  = meta.base_gt2 + gt;
            meta.gt2_cnt  = 0u;
            meta.eq_cnt   = 0u;
        }
    }
}

template <int PASS>
__global__ void __launch_bounds__(256) k_sdsa_topk_pass_emit(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t top_k, uint32_t score_stride,
    int32_t* __restrict__ d_topk_indices)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t ctx_len = d_seq_lens[b];
    if (ctx_len <= top_k) return;

    constexpr uint32_t NBINS = (PASS == 1) ? 2048u : 1024u;
    __shared__ uint32_t s_hist[NBINS];

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    const M5SdsaTopkMeta meta = g_sdsa_meta[b];
    const uint32_t bin0       = meta.bin0;
    const uint32_t bin1       = meta.bin1;
    const float*   scores     = d_scores + (uint64_t)b * score_stride;
    int32_t*       out_idx    = d_topk_indices + (uint64_t)b * top_k;
    uint32_t*      p_out_cnt  = &g_sdsa_meta[b].out_cnt;

    auto handle_elem = [&](uint32_t i, float val) {
        const uint32_t key = sdsa_float_to_key(val);
        const uint32_t b0  = key >> 21;
        if constexpr (PASS == 1) {
            if (b0 > bin0) {
                const uint32_t pos = atomicAdd(p_out_cnt, 1u);
                if (pos < top_k) out_idx[pos] = (int32_t)i;
            } else if (b0 == bin0) {
                const uint32_t b1 = (key >> 10) & 0x7FFu;
                atomicAdd(&s_hist[b1], 1u);
            }
        } else {
            if (b0 == bin0) {
                const uint32_t b1 = (key >> 10) & 0x7FFu;
                if (b1 > bin1) {
                    const uint32_t pos = atomicAdd(p_out_cnt, 1u);
                    if (pos < top_k) out_idx[pos] = (int32_t)i;
                } else if (b1 == bin1) {
                    const uint32_t b2 = key & 0x3FFu;
                    atomicAdd(&s_hist[b2], 1u);
                }
            }
        }
    };

    const uint32_t gtid   = blockIdx.x * 256u + tid;
    const uint32_t stride = gridDim.x * 256u;
    const bool vec4_ok    = ((((uintptr_t)scores) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t n4 = ctx_len >> 2;
        const float4*  sv = reinterpret_cast<const float4*>(scores);
        for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
            const float4   v    = sv[i4];
            const uint32_t base = i4 << 2;
            handle_elem(base + 0u, v.x);
            handle_elem(base + 1u, v.y);
            handle_elem(base + 2u, v.z);
            handle_elem(base + 3u, v.w);
        }
        const uint32_t tail_base = n4 << 2;
        if (gtid < (ctx_len - tail_base)) {
            const uint32_t idx = tail_base + gtid;
            handle_elem(idx, scores[idx]);
        }
    } else {
        for (uint32_t i = gtid; i < ctx_len; i += stride) {
            handle_elem(i, scores[i]);
        }
    }
    __syncthreads();

    uint32_t* gh = g_sdsa_hist[b];
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&gh[i], c);
    }
}

__global__ void __launch_bounds__(256) k_sdsa_topk_emit_final(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t top_k, uint32_t score_stride,
    int32_t* __restrict__ d_topk_indices,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t ctx_len = d_seq_lens[b];
    if (ctx_len <= top_k) return;

    const M5SdsaTopkMeta meta    = g_sdsa_meta[b];
    const uint32_t kth_key       = meta.kth_key;
    const uint32_t prefix22      = kth_key >> 10;
    const uint32_t base_gt2      = meta.base_gt2;
    const uint32_t base_eq       = meta.base_eq;
    const float*   scores        = d_scores + (uint64_t)b * score_stride;
    int32_t*       out_idx       = d_topk_indices + (uint64_t)b * top_k;
    uint32_t*      p_gt2_cnt     = &g_sdsa_meta[b].gt2_cnt;
    uint32_t*      p_eq_cnt      = &g_sdsa_meta[b].eq_cnt;

    auto handle_elem = [&](uint32_t i, float val) {
        const uint32_t key = sdsa_float_to_key(val);
        if ((key >> 10) == prefix22) {
            if (key > kth_key) {
                const uint32_t pos = base_gt2 + atomicAdd(p_gt2_cnt, 1u);
                if (pos < base_eq) out_idx[pos] = (int32_t)i;
            } else if (key == kth_key) {
                const uint32_t pos = base_eq + atomicAdd(p_eq_cnt, 1u);
                if (pos < top_k) out_idx[pos] = (int32_t)i;
            }
        }
    };

    const uint32_t gtid   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    const bool vec4_ok    = ((((uintptr_t)scores) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t n4 = ctx_len >> 2;
        const float4*  sv = reinterpret_cast<const float4*>(scores);
        for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
            const float4   v    = sv[i4];
            const uint32_t base = i4 << 2;
            handle_elem(base + 0u, v.x);
            handle_elem(base + 1u, v.y);
            handle_elem(base + 2u, v.z);
            handle_elem(base + 3u, v.w);
        }
        const uint32_t tail_base = n4 << 2;
        if (gtid < (ctx_len - tail_base)) {
            const uint32_t idx = tail_base + gtid;
            handle_elem(idx, scores[idx]);
        }
    } else {
        for (uint32_t i = gtid; i < ctx_len; i += stride) {
            handle_elem(i, scores[i]);
        }
    }

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_valid_counts[b] = (int32_t)top_k;
    }
}

/* Vectorized Single-CTA-per-Row Exact 3-Pass (11+11+10) Radix Top-K Selection:
 *   - Used for prefill (T rows, typically T=1024 -> full SM saturation) and B > 64 fallback.
 *   - 128-bit float4 loads, 2048-bin low-contention SMEM histogram, 4 passes total, ZERO spills! */
__global__ void __launch_bounds__(256) k_sdsa_select_topk_rows(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_seq_lens, /* nullptr in prefill -> start_pos + t + 1 */
    uint32_t start_pos, uint32_t N_rows,
    uint32_t top_k, uint32_t score_stride,
    int32_t* __restrict__ d_topk_indices,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t t = blockIdx.x;
    if (t >= N_rows) return;

    const uint32_t ctx_len = d_seq_lens ? d_seq_lens[t] : (start_pos + t + 1u);
    if (ctx_len <= top_k) {
        if (threadIdx.x == 0u) d_valid_counts[t] = -1;
        return;
    }

    const float* scores = d_scores + (uint64_t)t * score_stride;
    int32_t* out_idx    = d_topk_indices + (uint64_t)t * top_k;
    const uint32_t tid  = threadIdx.x;
    const bool vec4_ok  = ((((uintptr_t)scores) & 15u) == 0u);
    const uint32_t n4   = ctx_len >> 2;
    const uint32_t tail_base = n4 << 2;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_gsum[256];
    __shared__ uint32_t s_bin0;
    __shared__ uint32_t s_bin1;
    __shared__ uint32_t s_n_gt0;
    __shared__ uint32_t s_rem0;
    __shared__ uint32_t s_n_gt1;
    __shared__ uint32_t s_rem1;
    __shared__ uint32_t s_kth_key;
    __shared__ uint32_t s_base_gt2;
    __shared__ uint32_t s_base_eq;
    __shared__ uint32_t s_out_cnt;
    __shared__ uint32_t s_gt2_cnt;
    __shared__ uint32_t s_eq_cnt;

    auto find_in_shist = [&](uint32_t nbins, uint32_t rem_in, uint32_t& out_bin, uint32_t& out_gt) {
        const uint32_t k_per = nbins >> 8;
        const uint32_t base  = (255u - tid) * k_per;
        uint32_t sum = 0u;
        for (uint32_t k = 0u; k < k_per; ++k) sum += s_hist[base + k];
        s_gsum[tid] = sum;
        __syncthreads();
        if (tid == 0u) {
            uint32_t gt = 0u, win_t = 255u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t c = s_gsum[i];
                if (gt + c >= rem_in) { win_t = i; break; }
                gt += c;
            }
            const uint32_t wbase = (255u - win_t) * k_per;
            uint32_t win_bin = wbase;
            for (int k = (int)k_per - 1; k >= 0; --k) {
                const uint32_t c = s_hist[wbase + (uint32_t)k];
                if (gt + c >= rem_in) { win_bin = wbase + (uint32_t)k; break; }
                gt += c;
            }
            out_bin = win_bin;
            out_gt  = gt;
        }
        __syncthreads();
    };

    /* Pass 0: top 11 bits [31:21] (2048 bins) */
    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    if (tid == 0u) s_out_cnt = 0u;
    __syncthreads();

    if (vec4_ok) {
        const float4* sv = reinterpret_cast<const float4*>(scores);
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = sv[i4];
            atomicAdd(&s_hist[sdsa_float_to_key(v.x) >> 21], 1u);
            atomicAdd(&s_hist[sdsa_float_to_key(v.y) >> 21], 1u);
            atomicAdd(&s_hist[sdsa_float_to_key(v.z) >> 21], 1u);
            atomicAdd(&s_hist[sdsa_float_to_key(v.w) >> 21], 1u);
        }
        if (tid < (ctx_len - tail_base)) {
            atomicAdd(&s_hist[sdsa_float_to_key(scores[tail_base + tid]) >> 21], 1u);
        }
    } else {
        for (uint32_t i = tid; i < ctx_len; i += 256u) {
            atomicAdd(&s_hist[sdsa_float_to_key(scores[i]) >> 21], 1u);
        }
    }
    __syncthreads();
    find_in_shist(2048u, top_k, s_bin0, s_n_gt0);
    if (tid == 0u) s_rem0 = top_k - s_n_gt0;
    __syncthreads();

    /* Pass 1: emit > bin0 and histogram next 11 bits [20:10] (2048 bins) */
    const uint32_t bin0 = s_bin0;
    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    __syncthreads();

    auto pass1_elem = [&](uint32_t idx, float val) {
        const uint32_t key = sdsa_float_to_key(val);
        const uint32_t b0  = key >> 21;
        if (b0 > bin0) {
            const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < top_k) out_idx[pos] = (int32_t)idx;
        } else if (b0 == bin0) {
            atomicAdd(&s_hist[(key >> 10) & 0x7FFu], 1u);
        }
    };
    if (vec4_ok) {
        const float4* sv = reinterpret_cast<const float4*>(scores);
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = sv[i4];
            const uint32_t base = i4 << 2;
            pass1_elem(base + 0u, v.x);
            pass1_elem(base + 1u, v.y);
            pass1_elem(base + 2u, v.z);
            pass1_elem(base + 3u, v.w);
        }
        if (tid < (ctx_len - tail_base)) pass1_elem(tail_base + tid, scores[tail_base + tid]);
    } else {
        for (uint32_t i = tid; i < ctx_len; i += 256u) pass1_elem(i, scores[i]);
    }
    __syncthreads();
    find_in_shist(2048u, s_rem0, s_bin1, s_n_gt1);
    if (tid == 0u) s_rem1 = s_rem0 - s_n_gt1;
    __syncthreads();

    /* Pass 2: emit (== bin0 && > bin1) and histogram bottom 10 bits [9:0] (1024 bins) */
    const uint32_t bin1 = s_bin1;
    for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
    __syncthreads();

    auto pass2_elem = [&](uint32_t idx, float val) {
        const uint32_t key = sdsa_float_to_key(val);
        if ((key >> 21) == bin0) {
            const uint32_t b1 = (key >> 10) & 0x7FFu;
            if (b1 > bin1) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < top_k) out_idx[pos] = (int32_t)idx;
            } else if (b1 == bin1) {
                atomicAdd(&s_hist[key & 0x3FFu], 1u);
            }
        }
    };
    if (vec4_ok) {
        const float4* sv = reinterpret_cast<const float4*>(scores);
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = sv[i4];
            const uint32_t base = i4 << 2;
            pass2_elem(base + 0u, v.x);
            pass2_elem(base + 1u, v.y);
            pass2_elem(base + 2u, v.z);
            pass2_elem(base + 3u, v.w);
        }
        if (tid < (ctx_len - tail_base)) pass2_elem(tail_base + tid, scores[tail_base + tid]);
    } else {
        for (uint32_t i = tid; i < ctx_len; i += 256u) pass2_elem(i, scores[i]);
    }
    __syncthreads();

    uint32_t dummy_bin = 0u, dummy_gt = 0u;
    find_in_shist(1024u, s_rem1, dummy_bin, dummy_gt);
    if (tid == 0u) {
        s_kth_key  = (bin0 << 21) | (bin1 << 10) | dummy_bin;
        s_base_gt2 = s_n_gt0 + s_n_gt1;
        s_base_eq  = s_base_gt2 + dummy_gt;
        s_gt2_cnt  = 0u;
        s_eq_cnt   = 0u;
    }
    __syncthreads();

    /* Pass 3: emit final (> kth_key) and (== kth_key) into disjoint slots */
    const uint32_t kth_key  = s_kth_key;
    const uint32_t prefix22 = kth_key >> 10;
    const uint32_t base_gt2 = s_base_gt2;
    const uint32_t base_eq  = s_base_eq;

    auto pass3_elem = [&](uint32_t idx, float val) {
        const uint32_t key = sdsa_float_to_key(val);
        if ((key >> 10) == prefix22) {
            if (key > kth_key) {
                const uint32_t pos = base_gt2 + atomicAdd(&s_gt2_cnt, 1u);
                if (pos < base_eq) out_idx[pos] = (int32_t)idx;
            } else if (key == kth_key) {
                const uint32_t pos = base_eq + atomicAdd(&s_eq_cnt, 1u);
                if (pos < top_k) out_idx[pos] = (int32_t)idx;
            }
        }
    };
    if (vec4_ok) {
        const float4* sv = reinterpret_cast<const float4*>(scores);
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = sv[i4];
            const uint32_t base = i4 << 2;
            pass3_elem(base + 0u, v.x);
            pass3_elem(base + 1u, v.y);
            pass3_elem(base + 2u, v.z);
            pass3_elem(base + 3u, v.w);
        }
        if (tid < (ctx_len - tail_base)) pass3_elem(tail_base + tid, scores[tail_base + tid]);
    } else {
        for (uint32_t i = tid; i < ctx_len; i += 256u) pass3_elem(i, scores[i]);
    }
    __syncthreads();

    if (tid == 0u) {
        d_valid_counts[t] = (int32_t)top_k;
    }
}

/* ============================================================================
 * 3. NoPE MQA Online-Softmax Attention (Dense & SDSA Top-K Sparse)
 *    Grid:  (n_heads, T_or_B)
 *    Block: 256 threads (1 thread per head_dim=256 element -> ZERO spills!)
 * ============================================================================ */

__device__ __forceinline__ float load_kv_elem(
    const void* __restrict__ pool,
    const float* __restrict__ scale_pool,
    uint64_t slot_idx,
    uint32_t d,
    uint32_t head_dim,
    bool kv_fp8)
{
    if (!kv_fp8) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(pool);
        return __bfloat162float(p[slot_idx * head_dim + d]);
    } else {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(pool);
        const float sc = scale_pool[slot_idx * (head_dim >> 5) + (d >> 5)];
        return m5_e4m3_to_f32(p[slot_idx * head_dim + d]) * sc;
    }
}

__global__ void __launch_bounds__(256) k_nope_mqa_attn(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,   /* nullptr in prefill (slot 0) */
    const uint32_t* __restrict__ d_seq_lens,   /* nullptr in prefill (use start_pos + t + 1) */
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t N_rows,
    uint32_t max_pages_per_seq,
    uint32_t n_heads, uint32_t head_dim,
    uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8)
{
    const uint32_t h   = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (h >= n_heads || row >= N_rows) return;

    const uint32_t d = threadIdx.x;
    __shared__ float s_red[32];

    const uint32_t slot    = d_slot_ids ? d_slot_ids[row] : 0u;
    const uint32_t ctx_len = d_seq_lens ? d_seq_lens[row] : (start_pos + row + 1u);
    const int32_t* pt      = page_tables + (uint64_t)slot * max_pages_per_seq;

    const __nv_bfloat16* q_vec = q_in + ((uint64_t)row * n_heads + h) * head_dim;
    const float q_val = (d < head_dim) ? (__bfloat162float(q_vec[d]) * scale) : 0.0f;

    const bool use_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                             d_valid_counts[row] > 0 && ctx_len > top_k);
    const uint32_t n_keys = use_sparse ? (uint32_t)d_valid_counts[row] : ctx_len;
    const int32_t* topk_row = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float acc   = 0.0f;

    for (uint32_t j = 0u; j < n_keys; ++j) {
        const int32_t key_pos = use_sparse ? topk_row[j] : (int32_t)j;
        if (key_pos < 0 || (uint32_t)key_pos >= ctx_len) continue;

        const uint32_t lp  = (uint32_t)key_pos / page_tokens;
        const uint32_t off = (uint32_t)key_pos % page_tokens;
        const int32_t  pp  = pt[lp];
        const uint64_t slot_idx = (uint64_t)pp * page_tokens + off;

        const float kv_k = (d < head_dim)
            ? load_kv_elem(k_cache_pool, k_scale_pool, slot_idx, d, head_dim, kv_fp8)
            : 0.0f;
        const float score = block_sum(q_val * kv_k, s_red);

        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
        const float p     = expf(score - m_new);
        l_run = l_run * alpha + p;
        const float kv_v = (d < head_dim)
            ? load_kv_elem(v_cache_pool, v_scale_pool, slot_idx, d, head_dim, kv_fp8)
            : 0.0f;
        acc   = acc * alpha + p * kv_v;
        m_run = m_new;
    }

    if (d < head_dim) {
        const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
        out[((uint64_t)row * n_heads + h) * head_dim + d] = __float2bfloat16_rn(acc * inv_l);
    }
}

/* ============================================================================
 * 4. Tiled Shared-Memory Online-Softmax MQA Prefill (T >= 16)
 *    - 16 warps (512 threads) per CTA: 1 warp per query head -> ALL HQ=16 heads
 *      of Mistral-5-Nano share ONE cooperative SMEM KV tile (BLOCK_N=32)!
 *    - Each K/V row is read ONCE per CTA instead of 16x, with 8-key sub-block
 *      online-softmax rescaling, exact causal masking, and exact SDSA Top-K!
 *    - Supports both BF16 and Group-32 FP8 KV cache with 0 register spills.
 * ============================================================================ */

__device__ __forceinline__ void dequant_fp8_16_to_bf16_u4x2(
    const uint4& q16, float sc, uint4& out0, uint4& out1)
{
    const float4 f0 = e4m3x4_to_f32x4(q16.x);
    const float4 f1 = e4m3x4_to_f32x4(q16.y);
    const float4 f2 = e4m3x4_to_f32x4(q16.z);
    const float4 f3 = e4m3x4_to_f32x4(q16.w);
    const uint2 o0  = pack_bf16x4(make_float4(f0.x * sc, f0.y * sc, f0.z * sc, f0.w * sc));
    const uint2 o1  = pack_bf16x4(make_float4(f1.x * sc, f1.y * sc, f1.z * sc, f1.w * sc));
    const uint2 o2  = pack_bf16x4(make_float4(f2.x * sc, f2.y * sc, f2.z * sc, f2.w * sc));
    const uint2 o3  = pack_bf16x4(make_float4(f3.x * sc, f3.y * sc, f3.z * sc, f3.w * sc));
    out0 = make_uint4(o0.x, o0.y, o1.x, o1.y);
    out1 = make_uint4(o2.x, o2.y, o3.x, o3.y);
}

__global__ void __launch_bounds__(512) k_nope_mqa_prefill_tiled_d256(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8)
{
    constexpr uint32_t BLOCK_N = 32u;

    const uint32_t row = blockIdx.y;
    if (row >= T) return;

    const uint32_t tid     = threadIdx.x; /* 0..511 */
    const uint32_t warp_id = tid >> 5;    /* 0..15 */
    const uint32_t lane    = tid & 31u;   /* 0..31 */
    const uint32_t h       = blockIdx.x * 16u + warp_id;

    const uint32_t ctx_len    = start_pos + row + 1u;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                                 d_valid_counts[row] > 0 && ctx_len > top_k);
    const uint32_t n_keys     = use_sparse ? (uint32_t)d_valid_counts[row] : ctx_len;
    const int32_t* topk_row   = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;

    __shared__ uint4   s_k[BLOCK_N][32];
    __shared__ uint4   s_v[BLOCK_N][32];
    __shared__ uint8_t s_valid[BLOCK_N];

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = 0.0f;
        o_acc[i] = 0.0f;
    }

    if (h < n_heads) {
        const uint4 q4 = reinterpret_cast<const uint4*>(
            q_in + ((uint64_t)row * n_heads + h) * 256ull)[lane];
        q_reg[0] = bf16x2_lo_f32(q4.x) * scale;
        q_reg[1] = bf16x2_hi_f32(q4.x) * scale;
        q_reg[2] = bf16x2_lo_f32(q4.y) * scale;
        q_reg[3] = bf16x2_hi_f32(q4.y) * scale;
        q_reg[4] = bf16x2_lo_f32(q4.z) * scale;
        q_reg[5] = bf16x2_hi_f32(q4.z) * scale;
        q_reg[6] = bf16x2_lo_f32(q4.w) * scale;
        q_reg[7] = bf16x2_hi_f32(q4.w) * scale;
    }

    float m_run = -FLT_MAX;
    float l_run = 0.0f;

    const uint32_t load_r = tid >> 4;  /* 0..31 */
    const uint32_t load_c = tid & 15u; /* 0..15 (16 elems = 2x uint4 BF16 per thread) */

    for (uint32_t j0 = 0u; j0 < n_keys; j0 += BLOCK_N) {
        const uint32_t j = j0 + load_r;
        bool valid_row = false;
        uint64_t slot_idx = 0ull;
        if (j < n_keys) {
            const int32_t key_pos = use_sparse ? topk_row[j] : (int32_t)j;
            if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                const uint32_t lp  = (uint32_t)key_pos / page_tokens;
                const uint32_t off = (uint32_t)key_pos % page_tokens;
                const int32_t  pp  = page_table[lp];
                if (pp >= 0) {
                    valid_row = true;
                    slot_idx  = (uint64_t)pp * page_tokens + off;
                }
            }
        }
        if (load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

        if (valid_row) {
            if (!kv_fp8) {
                const uint4* k_src = reinterpret_cast<const uint4*>(k_cache_pool) + slot_idx * 32ull + (load_c << 1);
                const uint4* v_src = reinterpret_cast<const uint4*>(v_cache_pool) + slot_idx * 32ull + (load_c << 1);
                s_k[load_r][(load_c << 1) + 0u] = k_src[0];
                s_k[load_r][(load_c << 1) + 1u] = k_src[1];
                s_v[load_r][(load_c << 1) + 0u] = v_src[0];
                s_v[load_r][(load_c << 1) + 1u] = v_src[1];
            } else {
                const uint32_t g32  = load_c >> 1;
                const float    k_sc = k_scale_pool[slot_idx * 8ull + g32];
                const float    v_sc = v_scale_pool[slot_idx * 8ull + g32];
                const uint4    kq   = reinterpret_cast<const uint4*>(k_cache_pool)[slot_idx * 16ull + load_c];
                const uint4    vq   = reinterpret_cast<const uint4*>(v_cache_pool)[slot_idx * 16ull + load_c];
                uint4 k0, k1, v0, v1;
                dequant_fp8_16_to_bf16_u4x2(kq, k_sc, k0, k1);
                dequant_fp8_16_to_bf16_u4x2(vq, v_sc, v0, v1);
                s_k[load_r][(load_c << 1) + 0u] = k0;
                s_k[load_r][(load_c << 1) + 1u] = k1;
                s_v[load_r][(load_c << 1) + 0u] = v0;
                s_v[load_r][(load_c << 1) + 1u] = v1;
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            s_k[load_r][(load_c << 1) + 0u] = z;
            s_k[load_r][(load_c << 1) + 1u] = z;
            s_v[load_r][(load_c << 1) + 0u] = z;
            s_v[load_r][(load_c << 1) + 1u] = z;
        }
        __syncthreads();

        if (h < n_heads) {
            #pragma unroll
            for (uint32_t jb = 0u; jb < BLOCK_N; jb += 8u) {
                float sc[8];
                float sub_max = -FLT_MAX;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (s_valid[jb + k]) {
                        const uint4 k4 = s_k[jb + k][lane];
                        float dot = fmaf(q_reg[0], bf16x2_lo_f32(k4.x),
                                    fmaf(q_reg[1], bf16x2_hi_f32(k4.x),
                                    fmaf(q_reg[2], bf16x2_lo_f32(k4.y),
                                    fmaf(q_reg[3], bf16x2_hi_f32(k4.y),
                                    fmaf(q_reg[4], bf16x2_lo_f32(k4.z),
                                    fmaf(q_reg[5], bf16x2_hi_f32(k4.z),
                                    fmaf(q_reg[6], bf16x2_lo_f32(k4.w),
                                         q_reg[7] * bf16x2_hi_f32(k4.w))))))));
                        dot     = warp_sum(dot);
                        sc[k]   = dot;
                        sub_max = fmaxf(sub_max, dot);
                    } else {
                        sc[k] = -FLT_MAX;
                    }
                }
                if (sub_max > -FLT_MAX * 0.5f) {
                    const float m_new = fmaxf(m_run, sub_max);
                    const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                    l_run *= alpha;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_acc[i] *= alpha;

                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s_valid[jb + k]) {
                            const float p  = expf(sc[k] - m_new);
                            l_run         += p;
                            const uint4 v4 = s_v[jb + k][lane];
                            o_acc[0] = fmaf(p, bf16x2_lo_f32(v4.x), o_acc[0]);
                            o_acc[1] = fmaf(p, bf16x2_hi_f32(v4.x), o_acc[1]);
                            o_acc[2] = fmaf(p, bf16x2_lo_f32(v4.y), o_acc[2]);
                            o_acc[3] = fmaf(p, bf16x2_hi_f32(v4.y), o_acc[3]);
                            o_acc[4] = fmaf(p, bf16x2_lo_f32(v4.z), o_acc[4]);
                            o_acc[5] = fmaf(p, bf16x2_hi_f32(v4.z), o_acc[5]);
                            o_acc[6] = fmaf(p, bf16x2_lo_f32(v4.w), o_acc[6]);
                            o_acc[7] = fmaf(p, bf16x2_hi_f32(v4.w), o_acc[7]);
                        }
                    }
                    m_run = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (h < n_heads) {
        const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
        const uint2 lo = pack_bf16x4(make_float4(
            o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l));
        const uint2 hi = pack_bf16x4(make_float4(
            o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l));
        reinterpret_cast<uint4*>(out + ((uint64_t)row * n_heads + h) * 256ull)[lane] =
            make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

/* Tiled SMEM online-softmax MQA prefill for head_dim = 32 (synthetic checkpoints). */
__global__ void __launch_bounds__(256) k_nope_mqa_prefill_tiled_d32(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8)
{
    constexpr uint32_t BLOCK_N = 32u;

    const uint32_t row = blockIdx.y;
    if (row >= T) return;

    const uint32_t tid     = threadIdx.x; /* 0..255 */
    const uint32_t warp_id = tid >> 5;    /* 0..7 */
    const uint32_t lane    = tid & 31u;   /* 0..31 */
    const uint32_t h       = blockIdx.x * 8u + warp_id;

    const uint32_t ctx_len    = start_pos + row + 1u;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                                 d_valid_counts[row] > 0 && ctx_len > top_k);
    const uint32_t n_keys     = use_sparse ? (uint32_t)d_valid_counts[row] : ctx_len;
    const int32_t* topk_row   = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;

    __shared__ float   s_k[BLOCK_N][32];
    __shared__ float   s_v[BLOCK_N][32];
    __shared__ uint8_t s_valid[BLOCK_N];

    const float q_val = (h < n_heads)
        ? (__bfloat162float(q_in[((uint64_t)row * n_heads + h) * 32ull + lane]) * scale)
        : 0.0f;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    for (uint32_t j0 = 0u; j0 < n_keys; j0 += BLOCK_N) {
        for (uint32_t r = warp_id; r < BLOCK_N; r += 8u) {
            const uint32_t j = j0 + r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < n_keys) {
                const int32_t key_pos = use_sparse ? topk_row[j] : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    const uint32_t lp  = (uint32_t)key_pos / page_tokens;
                    const uint32_t off = (uint32_t)key_pos % page_tokens;
                    const int32_t  pp  = page_table[lp];
                    if (pp >= 0) {
                        valid_row = true;
                        slot_idx  = (uint64_t)pp * page_tokens + off;
                    }
                }
            }
            if (lane == 0u) s_valid[r] = valid_row ? 1u : 0u;
            if (valid_row) {
                s_k[r][lane] = load_kv_elem(k_cache_pool, k_scale_pool, slot_idx, lane, 32u, kv_fp8);
                s_v[r][lane] = load_kv_elem(v_cache_pool, v_scale_pool, slot_idx, lane, 32u, kv_fp8);
            } else {
                s_k[r][lane] = 0.0f;
                s_v[r][lane] = 0.0f;
            }
        }
        __syncthreads();

        if (h < n_heads) {
            #pragma unroll
            for (uint32_t jb = 0u; jb < BLOCK_N; jb += 8u) {
                float sc[8];
                float sub_max = -FLT_MAX;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (s_valid[jb + k]) {
                        const float dot = warp_sum(q_val * s_k[jb + k][lane]);
                        sc[k]   = dot;
                        sub_max = fmaxf(sub_max, dot);
                    } else {
                        sc[k] = -FLT_MAX;
                    }
                }
                if (sub_max > -FLT_MAX * 0.5f) {
                    const float m_new = fmaxf(m_run, sub_max);
                    const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                    l_run *= alpha;
                    o_acc *= alpha;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s_valid[jb + k]) {
                            const float p = expf(sc[k] - m_new);
                            l_run        += p;
                            o_acc         = fmaf(p, s_v[jb + k][lane], o_acc);
                        }
                    }
                    m_run = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (h < n_heads) {
        const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
        out[((uint64_t)row * n_heads + h) * 32ull + lane] = __float2bfloat16_rn(o_acc * inv_l);
    }
}

/* ============================================================================
 * 5. MQA 16-Head KV-Sharing Split-K Paged Decode Attention (D=256)
 *    - Mistral 5 is MQA (n_kv_heads=1, n_heads=16 Nano / 32 Flash).
 *    - Each CTA processes up to 16 query heads simultaneously (1 warp/head,
 *      512 threads), reading the single MQA K/V head ONCE into SMEM (16x less
 *      KV bandwidth!) with exact raw FP8+scale SMEM storage (9 KiB SMEM, 0
 *      BF16 dequant truncation, 0 bank conflicts).
 *    - Dynamic Graph-Safe Split-K:
 *      * Short ctx (n_keys <= 128): split 0 writes final BF16 directly to out;
 *        splits 1..S-1 and reduce kernel return immediately!
 *      * Long ctx (n_keys > 128, e.g. 2048..128K): partitions keys across up
 *        to 48 SMs (100% GB10 SM saturation), writes partials to 774 KiB
 *        L2-resident static BSS workspace (0 cudaMalloc, 100% CUDA Graph safe),
 *        and merges via online-softmax reduce kernel.
 * ============================================================================ */

static constexpr uint32_t M5_ATTN_MAX_HEADS          = 32u;
static constexpr uint32_t M5_ATTN_MAX_SLOTS          = 48u;
static constexpr uint32_t M5_ATTN_DIRECT_THRESH      = 128u;
static constexpr uint32_t M5_ATTN_MIN_KEYS_PER_SPLIT = 32u;

static __device__ float g_mqa_split_o[M5_ATTN_MAX_SLOTS * 16u * 256u];
static __device__ float g_mqa_split_m[M5_ATTN_MAX_SLOTS * 16u];
static __device__ float g_mqa_split_l[M5_ATTN_MAX_SLOTS * 16u];

template <bool KV_FP8>
__global__ void __launch_bounds__(512) k_nope_mqa_decode_splitk_d256(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_seq_lens,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t N_rows,
    uint32_t max_pages_per_seq,
    uint32_t n_heads, uint32_t page_tokens, uint32_t top_k,
    uint32_t num_splits,
    float scale)
{
    constexpr uint32_t BLOCK_N = 16u;

    const uint32_t split_id = blockIdx.x;
    const uint32_t row      = blockIdx.y;
    const uint32_t hg       = blockIdx.z;
    if (row >= N_rows) return;

    const uint32_t slot    = d_slot_ids ? d_slot_ids[row] : 0u;
    const uint32_t ctx_len = d_seq_lens ? d_seq_lens[row] : (start_pos + row + 1u);
    const bool use_sparse  = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                              d_valid_counts[row] > 0 && ctx_len > top_k);
    const uint32_t n_keys  = use_sparse ? (uint32_t)d_valid_counts[row] : ctx_len;

    const bool direct_mode = (num_splits <= 1u || n_keys <= M5_ATTN_DIRECT_THRESH);
    uint32_t k_beg = 0u;
    uint32_t k_end = n_keys;
    if (direct_mode) {
        if (split_id > 0u) return;
    } else {
        const uint32_t active_splits = min(
            num_splits,
            (n_keys + M5_ATTN_MIN_KEYS_PER_SPLIT - 1u) / M5_ATTN_MIN_KEYS_PER_SPLIT);
        if (split_id >= active_splits) return;
        const uint32_t chunk = (n_keys + active_splits - 1u) / active_splits;
        k_beg = split_id * chunk;
        k_end = (k_beg + chunk < n_keys) ? (k_beg + chunk) : n_keys;
    }

    const uint32_t tid     = threadIdx.x; /* 0..511 */
    const uint32_t warp_id = tid >> 5;    /* 0..15 (1 warp per query head) */
    const uint32_t lane    = tid & 31u;   /* 0..31 (8 dims per lane) */
    const uint32_t h       = hg * 16u + warp_id;

    const int32_t* pt       = page_tables + (uint64_t)slot * max_pages_per_seq;
    const int32_t* topk_row = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = 0.0f;
        o_acc[i] = 0.0f;
    }

    if (h < n_heads) {
        const uint4 q4 = reinterpret_cast<const uint4*>(
            q_in + ((uint64_t)row * n_heads + h) * 256ull)[lane];
        q_reg[0] = bf16x2_lo_f32(q4.x);
        q_reg[1] = bf16x2_hi_f32(q4.x);
        q_reg[2] = bf16x2_lo_f32(q4.y);
        q_reg[3] = bf16x2_hi_f32(q4.y);
        q_reg[4] = bf16x2_lo_f32(q4.z);
        q_reg[5] = bf16x2_hi_f32(q4.z);
        q_reg[6] = bf16x2_lo_f32(q4.w);
        q_reg[7] = bf16x2_hi_f32(q4.w);
    }

    float m_run = -FLT_MAX;
    float l_run = 0.0f;

    if constexpr (KV_FP8) {
        __shared__ __align__(16) uint4   s_k_q[BLOCK_N][16];
        __shared__ __align__(16) uint4   s_v_q[BLOCK_N][16];
        __shared__ float                 s_k_sc[BLOCK_N][8];
        __shared__ float                 s_v_sc[BLOCK_N][8];
        __shared__ uint8_t               s_valid[BLOCK_N];

        const bool     is_v   = (tid >= 256u);
        const uint32_t lt     = tid & 255u;
        const uint32_t load_r = lt >> 4;  /* 0..15 */
        const uint32_t load_c = lt & 15u; /* 0..15 (16 FP8 bytes = 1 uint4) */
        const uint32_t g32    = lane >> 2;

        const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache_pool);
        const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache_pool);

        for (uint32_t j0 = k_beg; j0 < k_end; j0 += BLOCK_N) {
            const uint32_t j = j0 + load_r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < k_end) {
                const int32_t key_pos = use_sparse ? topk_row[j] : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    const uint32_t lp  = (uint32_t)key_pos / page_tokens;
                    const uint32_t off = (uint32_t)key_pos % page_tokens;
                    const int32_t  pp  = pt[lp];
                    if (pp >= 0) {
                        valid_row = true;
                        slot_idx  = (uint64_t)pp * page_tokens + off;
                    }
                }
            }
            if (!is_v && load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

            if (valid_row) {
                if (!is_v) {
                    s_k_q[load_r][load_c] = k_pool_u4[slot_idx * 16ull + load_c];
                    if ((load_c & 1u) == 0u) {
                        s_k_sc[load_r][load_c >> 1] = k_scale_pool[slot_idx * 8ull + (load_c >> 1)];
                    }
                } else {
                    s_v_q[load_r][load_c] = v_pool_u4[slot_idx * 16ull + load_c];
                    if ((load_c & 1u) == 0u) {
                        s_v_sc[load_r][load_c >> 1] = v_scale_pool[slot_idx * 8ull + (load_c >> 1)];
                    }
                }
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                if (!is_v) {
                    s_k_q[load_r][load_c] = z;
                    if ((load_c & 1u) == 0u) s_k_sc[load_r][load_c >> 1] = 0.0f;
                } else {
                    s_v_q[load_r][load_c] = z;
                    if ((load_c & 1u) == 0u) s_v_sc[load_r][load_c >> 1] = 0.0f;
                }
            }
            __syncthreads();

            if (h < n_heads) {
                #pragma unroll 4
                for (uint32_t k = 0u; k < BLOCK_N; ++k) {
                    if (s_valid[k]) {
                        const float ksc = s_k_sc[k][g32];
                        const uint2 kq2 = reinterpret_cast<const uint2*>(s_k_q[k])[lane];
                        uint32_t k01, k23, k45, k67;
                        e4m3x4_to_bf16x2x2_sm121(kq2.x, k01, k23);
                        e4m3x4_to_bf16x2x2_sm121(kq2.y, k45, k67);
                        float d8 = q_reg[0] * (bf16x2_lo_f32(k01) * ksc);
                        d8 = fmaf(q_reg[1], bf16x2_hi_f32(k01) * ksc, d8);
                        d8 = fmaf(q_reg[2], bf16x2_lo_f32(k23) * ksc, d8);
                        d8 = fmaf(q_reg[3], bf16x2_hi_f32(k23) * ksc, d8);
                        d8 = fmaf(q_reg[4], bf16x2_lo_f32(k45) * ksc, d8);
                        d8 = fmaf(q_reg[5], bf16x2_hi_f32(k45) * ksc, d8);
                        d8 = fmaf(q_reg[6], bf16x2_lo_f32(k67) * ksc, d8);
                        d8 = fmaf(q_reg[7], bf16x2_hi_f32(k67) * ksc, d8);
                        const float score = warp_sum(d8) * scale;
                        const float m_new = fmaxf(m_run, score);
                        const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                        const float p     = expf(score - m_new);
                        l_run = l_run * alpha + p;
                        const float vsc = s_v_sc[k][g32];
                        const uint2 vq2 = reinterpret_cast<const uint2*>(s_v_q[k])[lane];
                        uint32_t v01, v23, v45, v67;
                        e4m3x4_to_bf16x2x2_sm121(vq2.x, v01, v23);
                        e4m3x4_to_bf16x2x2_sm121(vq2.y, v45, v67);
                        o_acc[0] = o_acc[0] * alpha + p * (bf16x2_lo_f32(v01) * vsc);
                        o_acc[1] = o_acc[1] * alpha + p * (bf16x2_hi_f32(v01) * vsc);
                        o_acc[2] = o_acc[2] * alpha + p * (bf16x2_lo_f32(v23) * vsc);
                        o_acc[3] = o_acc[3] * alpha + p * (bf16x2_hi_f32(v23) * vsc);
                        o_acc[4] = o_acc[4] * alpha + p * (bf16x2_lo_f32(v45) * vsc);
                        o_acc[5] = o_acc[5] * alpha + p * (bf16x2_hi_f32(v45) * vsc);
                        o_acc[6] = o_acc[6] * alpha + p * (bf16x2_lo_f32(v67) * vsc);
                        o_acc[7] = o_acc[7] * alpha + p * (bf16x2_hi_f32(v67) * vsc);
                        m_run = m_new;
                    }
                }
            }
            __syncthreads();
        }
    } else {
        __shared__ __align__(16) uint4 s_k[BLOCK_N][32];
        __shared__ __align__(16) uint4 s_v[BLOCK_N][32];
        __shared__ uint8_t             s_valid[BLOCK_N];

        const uint32_t load_r = tid >> 5;  /* 0..15 */
        const uint32_t load_c = tid & 31u; /* 0..31 (8 BF16 = 1 uint4) */

        const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache_pool);
        const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache_pool);

        for (uint32_t j0 = k_beg; j0 < k_end; j0 += BLOCK_N) {
            const uint32_t j = j0 + load_r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < k_end) {
                const int32_t key_pos = use_sparse ? topk_row[j] : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    const uint32_t lp  = (uint32_t)key_pos / page_tokens;
                    const uint32_t off = (uint32_t)key_pos % page_tokens;
                    const int32_t  pp  = pt[lp];
                    if (pp >= 0) {
                        valid_row = true;
                        slot_idx  = (uint64_t)pp * page_tokens + off;
                    }
                }
            }
            if (load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

            if (valid_row) {
                s_k[load_r][load_c] = k_pool_u4[slot_idx * 32ull + load_c];
                s_v[load_r][load_c] = v_pool_u4[slot_idx * 32ull + load_c];
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                s_k[load_r][load_c] = z;
                s_v[load_r][load_c] = z;
            }
            __syncthreads();

            if (h < n_heads) {
                #pragma unroll
                for (uint32_t jb = 0u; jb < BLOCK_N; jb += 8u) {
                    float sc[8];
                    float sub_max = -FLT_MAX;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s_valid[jb + k]) {
                            const uint4 k4 = s_k[jb + k][lane];
                            float dot = fmaf(q_reg[0], bf16x2_lo_f32(k4.x),
                                        fmaf(q_reg[1], bf16x2_hi_f32(k4.x),
                                        fmaf(q_reg[2], bf16x2_lo_f32(k4.y),
                                        fmaf(q_reg[3], bf16x2_hi_f32(k4.y),
                                        fmaf(q_reg[4], bf16x2_lo_f32(k4.z),
                                        fmaf(q_reg[5], bf16x2_hi_f32(k4.z),
                                        fmaf(q_reg[6], bf16x2_lo_f32(k4.w),
                                             q_reg[7] * bf16x2_hi_f32(k4.w))))))));
                            dot     = warp_sum(dot) * scale;
                            sc[k]   = dot;
                            sub_max = fmaxf(sub_max, dot);
                        } else {
                            sc[k] = -FLT_MAX;
                        }
                    }
                    if (sub_max > -FLT_MAX * 0.5f) {
                        const float m_new = fmaxf(m_run, sub_max);
                        const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                        l_run *= alpha;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o_acc[i] *= alpha;

                        #pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            if (s_valid[jb + k]) {
                                const float p  = expf(sc[k] - m_new);
                                l_run         += p;
                                const uint4 v4 = s_v[jb + k][lane];
                                o_acc[0] = fmaf(p, bf16x2_lo_f32(v4.x), o_acc[0]);
                                o_acc[1] = fmaf(p, bf16x2_hi_f32(v4.x), o_acc[1]);
                                o_acc[2] = fmaf(p, bf16x2_lo_f32(v4.y), o_acc[2]);
                                o_acc[3] = fmaf(p, bf16x2_hi_f32(v4.y), o_acc[3]);
                                o_acc[4] = fmaf(p, bf16x2_lo_f32(v4.z), o_acc[4]);
                                o_acc[5] = fmaf(p, bf16x2_hi_f32(v4.z), o_acc[5]);
                                o_acc[6] = fmaf(p, bf16x2_lo_f32(v4.w), o_acc[6]);
                                o_acc[7] = fmaf(p, bf16x2_hi_f32(v4.w), o_acc[7]);
                            }
                        }
                        m_run = m_new;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (h < n_heads) {
        if (direct_mode) {
            const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
            const uint2 lo = pack_bf16x4(make_float4(
                o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l));
            const uint2 hi = pack_bf16x4(make_float4(
                o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l));
            reinterpret_cast<uint4*>(out + ((uint64_t)row * n_heads + h) * 256ull)[lane] =
                make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            const uint32_t num_hgroups = gridDim.z;
            const uint64_t slot_base   = ((uint64_t)(row * num_hgroups + hg) * num_splits + split_id) * 16ull + warp_id;
            float4* o_dst = reinterpret_cast<float4*>(g_mqa_split_o + slot_base * 256ull);
            o_dst[lane * 2u + 0u] = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
            o_dst[lane * 2u + 1u] = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
            if (lane == 0u) {
                g_mqa_split_m[slot_base] = m_run;
                g_mqa_split_l[slot_base] = l_run;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_nope_mqa_decode_reduce_d256(
    const uint32_t* __restrict__ d_seq_lens,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t N_rows,
    uint32_t n_heads, uint32_t top_k,
    uint32_t num_splits)
{
    const uint32_t h   = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (h >= n_heads || row >= N_rows) return;

    const uint32_t ctx_len = d_seq_lens ? d_seq_lens[row] : (start_pos + row + 1u);
    const bool use_sparse  = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                              d_valid_counts[row] > 0 && ctx_len > top_k);
    const uint32_t n_keys  = use_sparse ? (uint32_t)d_valid_counts[row] : ctx_len;

    if (n_keys <= M5_ATTN_DIRECT_THRESH) return;

    const uint32_t active_splits = min(
        num_splits,
        (n_keys + M5_ATTN_MIN_KEYS_PER_SPLIT - 1u) / M5_ATTN_MIN_KEYS_PER_SPLIT);
    const uint32_t num_hgroups = (n_heads + 15u) >> 4;
    const uint32_t hg          = h >> 4;
    const uint32_t h_local     = h & 15u;
    const uint32_t base_slot   = (row * num_hgroups + hg) * num_splits;

    __shared__ float s_m[M5_ATTN_MAX_SLOTS];
    __shared__ float s_l[M5_ATTN_MAX_SLOTS];

    const uint32_t d = threadIdx.x;
    if (d < active_splits) {
        const uint64_t sb = (uint64_t)(base_slot + d) * 16ull + h_local;
        s_m[d] = g_mqa_split_m[sb];
        s_l[d] = g_mqa_split_l[sb];
    }
    __syncthreads();

    float m_max = -FLT_MAX;
    for (uint32_t s = 0u; s < active_splits; ++s) {
        m_max = fmaxf(m_max, s_m[s]);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max > -FLT_MAX * 0.5f) {
        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = s_m[s];
            const float ls = s_l[s];
            if (ms > -FLT_MAX * 0.5f && ls > 0.0f) {
                const float alpha = expf(ms - m_max);
                l_tot += ls * alpha;
                const uint64_t sb = (uint64_t)(base_slot + s) * 16ull + h_local;
                o_tot = fmaf(alpha, g_mqa_split_o[sb * 256ull + d], o_tot);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? fast_rcp_f32(l_tot) : 0.0f;
    out[((uint64_t)row * n_heads + h) * 256ull + d] = __float2bfloat16_rn(o_tot * inv_l);
}

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_kv_write_prefill_ex(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    void* idx_k_pool,
    float* idx_k_scale_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8,
    cudaStream_t stream)
{
    if (T == 0u) return;
    k_kv_write_prefill<<<T, 256u, 0, stream>>>(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, idx_k_scale_pool, page_table, start_pos, T, page_tokens,
        head_dim, index_dim, kv_fp8, idx_fp8);
}

void launch_kv_write_prefill(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    __nv_bfloat16* idx_k_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8,
    cudaStream_t stream)
{
    launch_kv_write_prefill_ex(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, nullptr, page_table, start_pos, T, page_tokens,
        head_dim, index_dim, kv_fp8, false, stream);
}

void launch_kv_write_decode_batch_ex(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    void* idx_k_pool,
    float* idx_k_scale_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8,
    cudaStream_t stream)
{
    if (B == 0u) return;
    k_kv_write_decode_batch<<<B, 256u, 0, stream>>>(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, idx_k_scale_pool, page_tables, d_slot_ids, d_positions, B,
        max_pages_per_seq, page_tokens, head_dim, index_dim, kv_fp8, idx_fp8);
}

void launch_kv_write_decode_batch(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    __nv_bfloat16* idx_k_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8,
    cudaStream_t stream)
{
    launch_kv_write_decode_batch_ex(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, nullptr, page_tables, d_slot_ids, d_positions, B,
        max_pages_per_seq, page_tokens, head_dim, index_dim, kv_fp8, false, stream);
}

void launch_sdsa_select_topk_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream,
    const __nv_bfloat16* idx_w,
    uint32_t index_n_heads)
{
    if (T == 0u || top_k == 0u) return;
    const uint32_t nh           = (index_n_heads > 0u) ? index_n_heads : 1u;
    const uint32_t max_ctx_len  = start_pos + T;
    const uint32_t score_stride = (max_ctx_len + 3u) & ~3u;
    const bool fast_fp8_d128 =
        idx_fp8 && (idx_k_scale_pool != nullptr) &&
        (index_dim == 128u) && (nh <= 8u) && (page_tokens == 16u) &&
        ((((uintptr_t)idx_q | (uintptr_t)idx_k_pool) & 15u) == 0u);

    if (fast_fp8_d128) {
        const uint32_t max_pages = (max_ctx_len + 15u) >> 4;
        const uint32_t gx        = (max_pages > 256u) ? 256u : ((max_pages > 0u) ? max_pages : 1u);
        const dim3 score_grid(gx, (T + 3u) >> 2);
        k_sdsa_score_rows_fp8_d128<<<score_grid, 128u, 0, stream>>>(
            idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_table,
            start_pos, T, nh, top_k, score_stride, d_score_scratch, d_valid_counts);
    } else {
        const dim3 score_grid((max_ctx_len + 3u) >> 2, T);
        if (idx_fp8 && idx_k_scale_pool != nullptr) {
            k_sdsa_score_rows_general<true><<<score_grid, 128u, 0, stream>>>(
                idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_table, start_pos, T, page_tokens,
                nh, index_dim, top_k, score_stride, d_score_scratch, d_valid_counts);
        } else {
            k_sdsa_score_rows_general<false><<<score_grid, 128u, 0, stream>>>(
                idx_q, idx_k_pool, nullptr, idx_w, page_table, start_pos, T, page_tokens,
                nh, index_dim, top_k, score_stride, d_score_scratch, d_valid_counts);
        }
    }
    k_sdsa_select_topk_rows<<<T, 256u, 0, stream>>>(
        d_score_scratch, nullptr, start_pos, T, top_k, score_stride, d_topk_indices, d_valid_counts);
}

void launch_sdsa_select_topk(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_k_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    cudaStream_t stream,
    const __nv_bfloat16* idx_w,
    uint32_t index_n_heads)
{
    launch_sdsa_select_topk_ex(
        idx_q, idx_k_pool, nullptr, page_table, start_pos, T, page_tokens,
        index_dim, top_k, d_score_scratch, d_topk_indices, d_valid_counts,
        false, stream, idx_w, index_n_heads);
}

void launch_sdsa_select_topk_decode_batch_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const __nv_bfloat16* idx_w,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_seq_lens,
    uint32_t B, uint32_t max_pages_per_seq, uint32_t max_ctx,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream)
{
    if (B == 0u || top_k == 0u || max_ctx == 0u) return;
    const uint32_t nh            = (index_n_heads > 0u) ? index_n_heads : 1u;
    const bool     use_multi_cta = (B <= M5_SDSA_MAX_B);
    const bool     fast_fp8_d128 =
        idx_fp8 && (idx_k_scale_pool != nullptr) &&
        (index_dim == 128u) && (nh <= 8u) && (page_tokens == 16u) &&
        ((((uintptr_t)idx_q | (uintptr_t)idx_k_pool) & 15u) == 0u);

    if (fast_fp8_d128) {
        const uint32_t max_pages   = (max_ctx + 15u) >> 4;
        const uint32_t target_ctas = (256u + B - 1u) / B;
        const uint32_t cap_ctas    = (target_ctas < 48u) ? 48u : target_ctas;
        const uint32_t score_gx    = (max_pages < cap_ctas) ? ((max_pages > 0u) ? max_pages : 1u) : cap_ctas;
        const dim3     score_grid(score_gx, B);
        if (use_multi_cta) {
            k_sdsa_score_decode_fp8_d128<true><<<score_grid, 128u, 0, stream>>>(
                idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                B, max_pages_per_seq, nh, top_k, max_ctx, d_score_scratch, d_valid_counts);
        } else {
            k_sdsa_score_decode_fp8_d128<false><<<score_grid, 128u, 0, stream>>>(
                idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                B, max_pages_per_seq, nh, top_k, max_ctx, d_score_scratch, d_valid_counts);
        }
    } else {
        const uint32_t max_tiles = (max_ctx + 3u) >> 2;
        const uint32_t score_gx  = (max_tiles > 256u) ? 256u : ((max_tiles > 0u) ? max_tiles : 1u);
        const dim3     score_grid(score_gx, B);
        if (idx_fp8 && idx_k_scale_pool != nullptr) {
            if (use_multi_cta) {
                k_sdsa_score_decode_general<true, true><<<score_grid, 128u, 0, stream>>>(
                    idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B, max_pages_per_seq, page_tokens, nh, index_dim, top_k,
                    max_ctx, d_score_scratch, d_valid_counts);
            } else {
                k_sdsa_score_decode_general<true, false><<<score_grid, 128u, 0, stream>>>(
                    idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B, max_pages_per_seq, page_tokens, nh, index_dim, top_k,
                    max_ctx, d_score_scratch, d_valid_counts);
            }
        } else {
            if (use_multi_cta) {
                k_sdsa_score_decode_general<false, true><<<score_grid, 128u, 0, stream>>>(
                    idx_q, idx_k_pool, nullptr, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B, max_pages_per_seq, page_tokens, nh, index_dim, top_k,
                    max_ctx, d_score_scratch, d_valid_counts);
            } else {
                k_sdsa_score_decode_general<false, false><<<score_grid, 128u, 0, stream>>>(
                    idx_q, idx_k_pool, nullptr, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B, max_pages_per_seq, page_tokens, nh, index_dim, top_k,
                    max_ctx, d_score_scratch, d_valid_counts);
            }
        }
    }

    if (use_multi_cta) {
        const uint32_t max_ctas_by_ctx = ((max_ctx + 1023u) >> 10) > 0u ? ((max_ctx + 1023u) >> 10) : 1u;
        const uint32_t target_per_row  = (48u + B - 1u) / B;
        const uint32_t topk_gx         = (max_ctas_by_ctx < target_per_row) ? max_ctas_by_ctx : target_per_row;
        const dim3     topk_grid(topk_gx, B);

        k_sdsa_topk_find_bin<0><<<B, 256u, 0, stream>>>(d_seq_lens, B, top_k, d_valid_counts);
        k_sdsa_topk_pass_emit<1><<<topk_grid, 256u, 0, stream>>>(
            d_score_scratch, d_seq_lens, B, top_k, max_ctx, d_topk_indices);
        k_sdsa_topk_find_bin<1><<<B, 256u, 0, stream>>>(d_seq_lens, B, top_k, d_valid_counts);
        k_sdsa_topk_pass_emit<2><<<topk_grid, 256u, 0, stream>>>(
            d_score_scratch, d_seq_lens, B, top_k, max_ctx, d_topk_indices);
        k_sdsa_topk_find_bin<2><<<B, 256u, 0, stream>>>(d_seq_lens, B, top_k, d_valid_counts);
        k_sdsa_topk_emit_final<<<topk_grid, 256u, 0, stream>>>(
            d_score_scratch, d_seq_lens, B, top_k, max_ctx, d_topk_indices, d_valid_counts);
    } else {
        k_sdsa_select_topk_rows<<<B, 256u, 0, stream>>>(
            d_score_scratch, d_seq_lens, 0u, B, top_k, max_ctx, d_topk_indices, d_valid_counts);
    }
}

void launch_nope_mqa_prefill(
    const __nv_bfloat16* q_in,
    const void* k_cache_pool,
    const void* v_cache_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* page_table,
    const int32_t* d_topk_indices,
    const int32_t* d_valid_counts,
    __nv_bfloat16* out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t head_dim,
    uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (head_dim == 256u && n_heads <= M5_ATTN_MAX_HEADS &&
        ((((uintptr_t)q_in | (uintptr_t)out | (uintptr_t)k_cache_pool | (uintptr_t)v_cache_pool) & 15u) == 0u)) {
        if (T >= 16u) {
            dim3 grid((n_heads + 15u) / 16u, T);
            k_nope_mqa_prefill_tiled_d256<<<grid, 512u, 0, stream>>>(
                q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                page_table, d_topk_indices, d_valid_counts,
                out, start_pos, T, n_heads, page_tokens, top_k, scale, kv_fp8);
            return;
        }
        const uint32_t num_hgroups = (n_heads + 15u) / 16u;
        const uint32_t base_ctas   = T * num_hgroups;
        const uint32_t num_splits  = (base_ctas < M5_ATTN_MAX_SLOTS) ? (M5_ATTN_MAX_SLOTS / base_ctas) : 1u;
        dim3 grid(num_splits, T, num_hgroups);
        if (kv_fp8) {
            k_nope_mqa_decode_splitk_d256<true><<<grid, 512u, 0, stream>>>(
                q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                page_table, nullptr, nullptr, d_topk_indices, d_valid_counts,
                out, start_pos, T, 0u, n_heads, page_tokens, top_k, num_splits, scale);
        } else {
            k_nope_mqa_decode_splitk_d256<false><<<grid, 512u, 0, stream>>>(
                q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                page_table, nullptr, nullptr, d_topk_indices, d_valid_counts,
                out, start_pos, T, 0u, n_heads, page_tokens, top_k, num_splits, scale);
        }
        if (num_splits > 1u) {
            k_nope_mqa_decode_reduce_d256<<<dim3(n_heads, T), 256u, 0, stream>>>(
                nullptr, d_topk_indices, d_valid_counts, out, start_pos, T, n_heads, top_k, num_splits);
        }
        return;
    }
    if (T >= 16u && head_dim == 32u) {
        dim3 grid((n_heads + 7u) / 8u, T);
        k_nope_mqa_prefill_tiled_d32<<<grid, 256u, 0, stream>>>(
            q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
            page_table, d_topk_indices, d_valid_counts,
            out, start_pos, T, n_heads, page_tokens, top_k, scale, kv_fp8);
        return;
    }
    dim3 grid(n_heads, T);
    k_nope_mqa_attn<<<grid, 256u, 0, stream>>>(
        q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        page_table, nullptr, nullptr, d_topk_indices, d_valid_counts,
        out, start_pos, T, 0u, n_heads, head_dim, page_tokens, top_k, scale, kv_fp8);
}

void launch_nope_mqa_decode_batch(
    const __nv_bfloat16* q_in,
    const void* k_cache_pool,
    const void* v_cache_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_seq_lens,
    const int32_t* d_topk_indices,
    const int32_t* d_valid_counts,
    __nv_bfloat16* out,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t n_heads, uint32_t head_dim,
    uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8,
    cudaStream_t stream)
{
    if (B == 0u) return;
    if (head_dim == 256u && n_heads <= M5_ATTN_MAX_HEADS &&
        ((((uintptr_t)q_in | (uintptr_t)out | (uintptr_t)k_cache_pool | (uintptr_t)v_cache_pool) & 15u) == 0u)) {
        const uint32_t num_hgroups = (n_heads + 15u) / 16u;
        const uint32_t base_ctas   = B * num_hgroups;
        const uint32_t num_splits  = (base_ctas < M5_ATTN_MAX_SLOTS) ? (M5_ATTN_MAX_SLOTS / base_ctas) : 1u;
        dim3 grid(num_splits, B, num_hgroups);
        if (kv_fp8) {
            k_nope_mqa_decode_splitk_d256<true><<<grid, 512u, 0, stream>>>(
                q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                page_tables, d_slot_ids, d_seq_lens, d_topk_indices, d_valid_counts,
                out, 0u, B, max_pages_per_seq, n_heads, page_tokens, top_k, num_splits, scale);
        } else {
            k_nope_mqa_decode_splitk_d256<false><<<grid, 512u, 0, stream>>>(
                q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                page_tables, d_slot_ids, d_seq_lens, d_topk_indices, d_valid_counts,
                out, 0u, B, max_pages_per_seq, n_heads, page_tokens, top_k, num_splits, scale);
        }
        if (num_splits > 1u) {
            k_nope_mqa_decode_reduce_d256<<<dim3(n_heads, B), 256u, 0, stream>>>(
                d_seq_lens, d_topk_indices, d_valid_counts, out, 0u, B, n_heads, top_k, num_splits);
        }
        return;
    }
    dim3 grid(n_heads, B);
    k_nope_mqa_attn<<<grid, 256u, 0, stream>>>(
        q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        page_tables, d_slot_ids, d_seq_lens, d_topk_indices, d_valid_counts,
        out, 0u, B, max_pages_per_seq, n_heads, head_dim, page_tokens, top_k, scale, kv_fp8);
}

} /* namespace m5 */
} /* namespace sparkles */
