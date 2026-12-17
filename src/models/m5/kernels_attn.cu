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
    __nv_bfloat16* __restrict__ idx_k_pool,
    const int32_t* __restrict__ page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8)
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
        copy_bf16_vec_u4(idx_k_in + (uint64_t)t * index_dim, idx_k_pool + slot_idx * index_dim, index_dim);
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
    __nv_bfloat16* __restrict__ idx_k_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_positions,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8)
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
        copy_bf16_vec_u4(idx_k_in + (uint64_t)b * index_dim, idx_k_pool + slot_idx * index_dim, index_dim);
    }
}

/* ============================================================================
 * 2. SDSA Single-Head 128-Dim Indexer Scoring & Exact Top-K Selection
 * ============================================================================ */

__global__ void __launch_bounds__(128) k_sdsa_score_rows(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ idx_k_pool,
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

    const __nv_bfloat16* k_row = idx_k_pool + ((uint64_t)pp * page_tokens + off) * index_dim;
    const bool vec4_ok = ((index_dim & 3u) == 0u) && ((((uintptr_t)idx_q | (uintptr_t)k_row) & 7u) == 0u);
    const uint32_t vdim = index_dim >> 2;

    if (idx_w == nullptr && index_n_heads <= 1u) {
        /* Single-head SDSA dot product */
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
        /* Multi-head DSA Lightning Indexer (Mistral 5 / DeepSeek-V3.2):
         *   score(t, s) = sum_{h=0..H_idx-1} max(q[t, h] . k[s], 0) * w[t, h] * (D * H_idx)^(-0.5)
         * For D <= 128 (4 BF16/lane), cache k[s] ONCE in registers across all H_idx heads! */
        const float w_scale = rsqrtf((float)index_dim * (float)index_n_heads);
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
}

/* Exact Top-K selection via iterative threshold / radix histogram on FP32 scores.
 * One CTA (256 threads) per query row t. Keeps zero local-memory spills! */
__global__ void k_sdsa_select_topk_rows(
    const float* __restrict__ d_scores,
    uint32_t start_pos, uint32_t T,
    uint32_t top_k, uint32_t score_stride,
    int32_t* __restrict__ d_topk_indices,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t ctx_len = start_pos + t + 1u;
    if (ctx_len <= top_k) {
        if (threadIdx.x == 0u) d_valid_counts[t] = -1;
        return;
    }

    const float* scores = d_scores + (uint64_t)t * score_stride;
    int32_t* out_idx    = d_topk_indices + (uint64_t)t * top_k;

    /* 32-bit order-preserving float->uint32 key for exact radix threshold search */
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;

    if (threadIdx.x == 0u) {
        s_prefix = 0u;
        s_rem    = top_k;
    }
    __syncthreads();

    /* 4 passes of 8-bit MSB radix select -> exact K-th largest FP32 score in O(4 * ctx_len). */
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = (uint32_t)(24 - pass * 8);
        const uint32_t mask  = (pass == 0) ? 0u : (~0u << (32u - (uint32_t)(pass * 8)));
        s_hist[threadIdx.x] = 0u;
        __syncthreads();

        const uint32_t cur_pref = s_prefix;
        for (uint32_t i = threadIdx.x; i < ctx_len; i += blockDim.x) {
            const uint32_t bits = __float_as_uint(scores[i]);
            const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if ((key & mask) == cur_pref) {
                const uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0u) {
            uint32_t rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                const uint32_t cnt = s_hist[b];
                if (rem <= cnt) {
                    s_prefix |= ((uint32_t)b << shift);
                    s_rem = rem;
                    break;
                }
                rem -= cnt;
            }
        }
        __syncthreads();
    }

    const uint32_t kth_key = s_prefix;
    if (threadIdx.x == 0u) s_write_cnt = 0u;
    __syncthreads();

    /* Pass A: collect all keys strictly greater than kth_key. */
    for (uint32_t i = threadIdx.x; i < ctx_len; i += blockDim.x) {
        const uint32_t bits = __float_as_uint(scores[i]);
        const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        if (key > kth_key) {
            const uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if (pos < top_k) out_idx[pos] = (int32_t)i;
        }
    }
    __syncthreads();

    /* Pass B: fill remaining slots with ties equal to kth_key. */
    const uint32_t base_cnt = s_write_cnt;
    __syncthreads();
    if (base_cnt < top_k) {
        for (uint32_t i = threadIdx.x; i < ctx_len; i += blockDim.x) {
            const uint32_t bits = __float_as_uint(scores[i]);
            const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
            if (key == kth_key) {
                const uint32_t pos = atomicAdd(&s_write_cnt, 1u);
                if (pos < top_k) out_idx[pos] = (int32_t)i;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        d_valid_counts[t] = (int32_t)(s_write_cnt < top_k ? s_write_cnt : top_k);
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

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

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
    if (T == 0u) return;
    k_kv_write_prefill<<<T, 256u, 0, stream>>>(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, page_table, start_pos, T, page_tokens, head_dim, index_dim, kv_fp8);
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
    if (B == 0u) return;
    k_kv_write_decode_batch<<<B, 256u, 0, stream>>>(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, page_tables, d_slot_ids, d_positions, B, max_pages_per_seq,
        page_tokens, head_dim, index_dim, kv_fp8);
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
    if (T == 0u || top_k == 0u) return;
    const uint32_t max_ctx_len = start_pos + T;
    const uint32_t score_stride = (max_ctx_len + 3u) & ~3u;
    dim3 score_grid((max_ctx_len + 3u) / 4u, T);
    k_sdsa_score_rows<<<score_grid, 128u, 0, stream>>>(
        idx_q, idx_k_pool, idx_w, page_table, start_pos, T, page_tokens,
        index_n_heads > 0u ? index_n_heads : 1u, index_dim,
        top_k, score_stride, d_score_scratch, d_valid_counts);
    k_sdsa_select_topk_rows<<<T, 256u, 0, stream>>>(
        d_score_scratch, start_pos, T, top_k, score_stride, d_topk_indices, d_valid_counts);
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
    dim3 grid(n_heads, B);
    k_nope_mqa_attn<<<grid, 256u, 0, stream>>>(
        q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        page_tables, d_slot_ids, d_seq_lens, d_topk_indices, d_valid_counts,
        out, 0u, B, max_pages_per_seq, n_heads, head_dim, page_tokens, top_k, scale, kv_fp8);
}

} /* namespace m5 */
} /* namespace sparkles */
