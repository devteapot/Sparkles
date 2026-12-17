/*
 * Wave 3: Native SM121 CUDA Pixtral Vision Encoder + Mistral3 Spatial Merger
 * for Mistral 5 Nano & Mistral 5 Flash (NemotronShortcutForConditionalGeneration).
 *
 * Implements:
 *   - Patch Conv2d (flattened GEMM) + ln_pre RMSNorm
 *   - N-layer Pixtral ViT with 2D Axial RoPE (theta=10000), full bidirectional
 *     online-softmax FlashAttention, and SwiGLU FFN
 *   - Mistral3 Spatial Merger (RMSNorm -> SxS spatial concat -> merging_layer ->
 *     linear_1 + GELU -> linear_2)
 *   - GPU LRU VisionEmbedCache keyed by content_hash
 */

#include "core/sm121_primitives.cuh"
#include "m5_vision.h"
#include "m5_kernels.h"
#include "m5_safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <list>
#include <unordered_map>
#include <vector>

using namespace sparkles::m5;

struct M5VisionLayer {
    const __nv_bfloat16* attn_norm_w = nullptr;
    bool                 fused_qkv   = false;
    M5LinearWeight       qkv_proj{};
    M5LinearWeight       q_proj{};
    M5LinearWeight       k_proj{};
    M5LinearWeight       v_proj{};
    M5LinearWeight       o_proj{};
    const __nv_bfloat16* ffn_norm_w  = nullptr;
    M5LinearWeight       gate_proj{};
    M5LinearWeight       up_proj{};
    M5LinearWeight       down_proj{};
};

struct VisionCacheEntry {
    uint64_t       hash       = 0ull;
    uint32_t       num_tokens = 0u;
    __nv_bfloat16* d_embeds   = nullptr; /* [num_tokens, text_H] */
};

struct M5VisionModule {
    bool     ready          = false;
    bool     vision_fp8     = false;
    uint32_t text_H         = 0u;
    uint32_t vis_H          = 1024u;
    uint32_t vis_I          = 4096u;
    uint32_t num_layers     = 24u;
    uint32_t num_heads      = 16u;
    uint32_t head_dim       = 64u;
    uint32_t patch_size     = 16u;
    uint32_t spatial_merge  = 2u;
    float    rope_theta     = 10000.0f;
    float    norm_eps       = 1.0e-5f;
    bool     gelu_tanh      = false;
    bool     interleaved_rope = false; /* Mistral-native wq/wk complex interleaved vs HF half-split */

    std::vector<void*> gpu_allocs;
    size_t             gpu_bytes = 0u;

    /* Weights */
    M5LinearWeight             patch_conv{};     /* [vis_H, 3*P*P] */
    const __nv_bfloat16*       ln_pre_w = nullptr;
    std::vector<M5VisionLayer> layers;

    /* Mistral3 spatial merger + projector */
    const __nv_bfloat16*       proj_norm_w   = nullptr;
    M5LinearWeight             merging_layer{};  /* [vis_H, S*S*vis_H] */
    M5LinearWeight             linear_1{};       /* [text_H, vis_H] */
    const __nv_bfloat16*       linear_1_bias = nullptr;
    M5LinearWeight             linear_2{};       /* [text_H, text_H] */
    const __nv_bfloat16*       linear_2_bias = nullptr;

    /* LRU VisionEmbedCache (up to 16 images) */
    static constexpr size_t kMaxCacheEntries = 16u;
    std::list<VisionCacheEntry>                                      lru_list;
    std::unordered_map<uint64_t, std::list<VisionCacheEntry>::iterator> lru_map;

    template <typename T>
    T* alloc_gpu(size_t count) {
        if (count == 0u) return nullptr;
        void* p = nullptr;
        const size_t bytes = count * sizeof(T);
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        gpu_allocs.push_back(p);
        gpu_bytes += bytes;
        return static_cast<T*>(p);
    }
};

namespace {

/* Convert host-uploaded float32 patches [N, D] -> BF16 [N, D]. */
__global__ void f32_to_bf16_kernel(const float* __restrict__ src,
                                   __nv_bfloat16* __restrict__ dst,
                                   size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void split_qkv_vision_kernel(const __nv_bfloat16* __restrict__ qkv,
                                        __nv_bfloat16* __restrict__ q,
                                        __nv_bfloat16* __restrict__ k,
                                        __nv_bfloat16* __restrict__ v,
                                        uint32_t N, uint32_t V) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t   = blockIdx.y;
    if (t >= N || idx >= 3u * V) return;
    const __nv_bfloat16 val = qkv[(size_t)t * (3u * V) + idx];
    if (idx < V)            q[(size_t)t * V + idx] = val;
    else if (idx < 2u * V)  k[(size_t)t * V + (idx - V)] = val;
    else                    v[(size_t)t * V + (idx - 2u * V)] = val;
}

/* Pixtral 2D Axial RoPE:
 * For head_dim D, freqs_h uses inv_freq[0, 2, 4, ...], freqs_w uses inv_freq[1, 3, 5, ...].
 * First D/4 pairs rotate by py * freqs_h, next D/4 pairs rotate by px * freqs_w.
 * Mistral-native wq/wk weights use interleaved complex pairs (2*j, 2*j+1);
 * HF-converted q_proj/k_proj weights use half-split pairs (j, j+D/2). */
__global__ void pixtral_2d_rope_kernel(
    __nv_bfloat16* __restrict__ q, /* [N, H, D] */
    __nv_bfloat16* __restrict__ k, /* [N, H, D] */
    uint32_t gh, uint32_t gw,
    uint32_t n_heads, uint32_t D, float theta, bool interleaved)
{
    const uint32_t p = blockIdx.y;
    const uint32_t h = blockIdx.x;
    const uint32_t N = gh * gw;
    const uint32_t half = D >> 1;
    const uint32_t j = threadIdx.x; /* 0..half-1 */
    if (p >= N || h >= n_heads || j >= half) return;

    const uint32_t py = p / gw;
    const uint32_t px = p % gw;
    const uint32_t qtr = half >> 1;

    const float log_theta = __logf(theta);
    const float inv_D = sparkles::sm121::fast_rcp_f32((float)D);
    float angle = 0.0f;
    if (j < qtr) {
        /* Height frequency: original even index 2 * (2 * j) = 4 * j */
        const float exp_arg = (float)(4u * j) * inv_D;
        angle = (float)py * __expf(-exp_arg * log_theta);
    } else {
        /* Width frequency: original odd index 2 * (2 * (j - qtr) + 1) = 4*(j-qtr) + 2 */
        const uint32_t jw = j - qtr;
        const float exp_arg = (float)(4u * jw + 2u) * inv_D;
        angle = (float)px * __expf(-exp_arg * log_theta);
    }
    float s = 0.0f, c = 1.0f;
    __sincosf(angle, &s, &c);

    const size_t base = ((size_t)p * n_heads + h) * D;
    const uint32_t i0 = interleaved ? (2u * j)      : j;
    const uint32_t i1 = interleaved ? (2u * j + 1u) : (j + half);

    const float q0 = __bfloat162float(q[base + i0]);
    const float q1 = __bfloat162float(q[base + i1]);
    q[base + i0] = __float2bfloat16(q0 * c - q1 * s);
    q[base + i1] = __float2bfloat16(q1 * c + q0 * s);

    const float k0 = __bfloat162float(k[base + i0]);
    const float k1 = __bfloat162float(k[base + i1]);
    k[base + i0] = __float2bfloat16(k0 * c - k1 * s);
    k[base + i1] = __float2bfloat16(k1 * c + k0 * s);
}

/* Full bidirectional online-softmax FlashAttention for Pixtral ViT.
 * Grid: (n_heads, N), Block: (64) — one thread per head_dim element (D=64 typical). */
__global__ void pixtral_bidir_attn_kernel(
    const __nv_bfloat16* __restrict__ q, /* [N, H, D] */
    const __nv_bfloat16* __restrict__ k, /* [N, H, D] */
    const __nv_bfloat16* __restrict__ v, /* [N, H, D] */
    __nv_bfloat16* __restrict__ out,     /* [N, H, D] */
    uint32_t N, uint32_t n_heads, uint32_t D, float scale)
{
    const uint32_t qi  = blockIdx.y;
    const uint32_t h   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (qi >= N || h >= n_heads) return;

    const __nv_bfloat16* q_row = q + ((size_t)qi * n_heads + h) * D;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t ept = (D + blockDim.x - 1u) / blockDim.x;
    for (uint32_t e = 0u; e < ept && e < 4u; ++e) {
        const uint32_t d = tid + e * blockDim.x;
        if (d < D) q_reg[e] = __bfloat162float(q_row[d]);
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ float smem[4];

    for (uint32_t ki = 0u; ki < N; ++ki) {
        const __nv_bfloat16* k_row = k + ((size_t)ki * n_heads + h) * D;
        const __nv_bfloat16* v_row = v + ((size_t)ki * n_heads + h) * D;

        float dot = 0.0f;
        for (uint32_t e = 0u; e < ept && e < 4u; ++e) {
            const uint32_t d = tid + e * blockDim.x;
            if (d < D) dot += q_reg[e] * __bfloat162float(k_row[d]);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if ((tid & 31u) == 0u) smem[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0u) {
            const uint32_t nwarps = (blockDim.x + 31u) >> 5;
            float s = 0.0f;
            for (uint32_t w = 0u; w < nwarps; ++w) s += smem[w];
            smem[0] = s * scale;
        }
        __syncthreads();
        const float score = smem[0];
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float alpha = expf(m_max - m_new);
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        for (uint32_t e = 0u; e < ept && e < 4u; ++e) {
            const uint32_t d = tid + e * blockDim.x;
            if (d < D) acc[e] = acc[e] * alpha + p * __bfloat162float(v_row[d]);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? sparkles::sm121::fast_rcp_f32(l_sum) : 0.0f;
    __nv_bfloat16* o_row = out + ((size_t)qi * n_heads + h) * D;
    for (uint32_t e = 0u; e < ept && e < 4u; ++e) {
        const uint32_t d = tid + e * blockDim.x;
        if (d < D) o_row[d] = __float2bfloat16(acc[e] * inv_l);
    }
}

/* SwiGLU in-place elementwise: gate[i] = silu(gate[i]) * up[i]. */
__global__ void swiglu_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = __bfloat162float(gate[i]);
    const float u = __bfloat162float(up[i]);
    const float silu = sparkles::sm121::fast_silu_f32(g);
    gate[i] = __float2bfloat16(silu * u);
}

/* Mistral3 2x2 (or SxS) Spatial Patch Concatenation (matching PyTorch F.unfold on [1, V, gh, gw]):
 *   src: [gh * gw, vis_H] -> dst: [(gh/S)*(gw/S), vis_H * S * S] with channel order (d, dy, dx). */
__global__ void spatial_merge_concat_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t gh, uint32_t gw, uint32_t S, uint32_t V)
{
    const uint32_t mgh = gh / S;
    const uint32_t mgw = gw / S;
    const uint32_t m_idx = blockIdx.y;
    const uint32_t c_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ss = S * S;
    const uint32_t merged_dim = ss * V;
    if (m_idx >= mgh * mgw || c_idx >= merged_dim) return;

    const uint32_t my  = m_idx / mgw;
    const uint32_t mx  = m_idx % mgw;
    const uint32_t d   = c_idx / ss;
    const uint32_t sub = c_idx % ss;
    const uint32_t dy  = sub / S;
    const uint32_t dx  = sub % S;
    const uint32_t py  = my * S + dy;
    const uint32_t px  = mx * S + dx;

    dst[(size_t)m_idx * merged_dim + c_idx] = src[((size_t)py * gw + px) * V + d];
}

/* Optional bias add + GELU (exact erf or tanh-approximate) in-place. */
__global__ void add_bias_gelu_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    uint32_t T, uint32_t D, bool apply_gelu, bool gelu_tanh)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    float v = __bfloat162float(x[(size_t)t * D + d]);
    if (bias) v += __bfloat162float(bias[d]);
    if (apply_gelu) {
        if (gelu_tanh) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            v = 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
        } else {
            v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        }
    }
    x[(size_t)t * D + d] = __float2bfloat16(v);
}

bool upload_vis_bf16(M5VisionModule* vis, const M5SafetensorsReader& r,
                     const StTensorInfo* info, const __nv_bfloat16*& dst) {
    if (!info) return false;
    std::vector<uint16_t> h;
    if (!r.read_as_bf16_u16(info, h)) return false;
    __nv_bfloat16* d = vis->alloc_gpu<__nv_bfloat16>(h.size());
    if (!d) return false;
    if (cudaMemcpy(d, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    dst = d;
    return true;
}

bool load_vis_linear(M5VisionModule* vis, const M5SafetensorsReader& r,
                     const std::string& suffix, uint32_t rows, uint32_t cols,
                     M5LinearWeight& out) {
    const StTensorInfo* info = r.find_vision(suffix + ".weight");
    if (!info) return false;
    out = M5LinearWeight{};
    out.rows = rows;
    out.cols = cols;

    /* Support FP8 / MXFP8 vision weights (per-tensor, per-channel, block-128, or MXFP8 block-32) */
    if (info->dtype == StDtype::F8_E4M3 && info->nbytes == (size_t)rows * cols) {
        uint8_t* d_w = vis->alloc_gpu<uint8_t>(info->nbytes);
        if (!d_w || cudaMemcpy(d_w, r.data_ptr(info), info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        out.data = d_w;
        const StTensorInfo* si = r.find_vision(suffix + ".weight_scale");
        if (!si) si = r.find_vision(suffix + ".qscale_weight");
        if (!si) si = r.find_vision(suffix + ".weight_scale_inv");
        if (!si) si = r.find_vision(suffix + "_scale");
        if (!si) {
            out.format = M5_WEIGHT_FP8_TENSOR;
            out.scale2 = 1.0f;
            return true;
        }
        if (si->dtype == StDtype::U8 && (cols % 32u == 0u) && si->numel() == (size_t)rows * (cols / 32u)) {
            uint8_t* d_s = vis->alloc_gpu<uint8_t>(si->nbytes);
            if (!d_s || cudaMemcpy(d_s, r.data_ptr(si), si->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
            out.format = M5_WEIGHT_MXFP8;
            out.scale  = d_s;
            return true;
        }
        std::vector<float> sf;
        if (!r.read_as_f32(si, sf) || sf.empty()) return false;
        if (sf.size() == 1u) {
            out.format = M5_WEIGHT_FP8_TENSOR;
            out.scale2 = sf[0];
            return true;
        }
        float* d_sf = vis->alloc_gpu<float>(sf.size());
        if (!d_sf || cudaMemcpy(d_sf, sf.data(), sf.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        out.scale_f32 = d_sf;
        out.format    = (sf.size() == (size_t)rows) ? M5_WEIGHT_FP8_CHANNEL : M5_WEIGHT_FP8_BLOCK128;
        return true;
    }

    std::vector<uint16_t> h;
    if (!r.read_as_bf16_u16(info, h) || h.size() != (size_t)rows * cols) return false;
    __nv_bfloat16* d = vis->alloc_gpu<__nv_bfloat16>(h.size());
    if (!d) return false;
    if (cudaMemcpy(d, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    out.format = M5_WEIGHT_BF16;
    out.data   = d;
    return true;
}

bool load_vis_linear_any(M5VisionModule* vis, const M5SafetensorsReader& r,
                         const std::string& p1, const std::string& p2,
                         uint32_t rows, uint32_t cols, M5LinearWeight& out) {
    return load_vis_linear(vis, r, p1, rows, cols, out) ||
           load_vis_linear(vis, r, p2, rows, cols, out);
}

} /* anonymous namespace */

M5VisionModule* m5_vision_create(const char* model_dir,
                                 const M5ModelConfig& cfg,
                                 bool vision_fp8) {
    if (!model_dir || !cfg.has_vision_config) return nullptr;

    M5SafetensorsReader reader;
    std::string err;
    if (!reader.open(model_dir, err)) return nullptr;

    if (!reader.find_vision("vision_tower.patch_conv.weight")) {
        return nullptr; /* No vision weights in this checkpoint */
    }

    M5VisionModule* vis = new M5VisionModule();
    vis->vision_fp8    = vision_fp8;
    vis->text_H        = cfg.hidden_size;
    vis->vis_H         = cfg.vision_hidden_size;
    vis->vis_I         = cfg.vision_intermediate_size;
    vis->num_layers    = cfg.vision_num_layers;
    vis->num_heads     = cfg.vision_num_heads;
    vis->head_dim      = cfg.vision_hidden_size / cfg.vision_num_heads;
    vis->patch_size    = cfg.vision_patch_size;
    vis->spatial_merge = cfg.vision_spatial_merge;
    vis->rope_theta    = cfg.vision_rope_theta;
    vis->norm_eps      = cfg.projector_norm_eps;
    vis->gelu_tanh     = cfg.projector_gelu_tanh;
    /* Mistral-native checkpoints store vision Q/K as .wq/.wk in complex interleaved RoPE order;
     * HF-converted checkpoints permute them into .q_proj/.k_proj half-split order. */
    vis->interleaved_rope = (reader.find_vision("vision_tower.transformer.layers.0.attention.wq.weight") != nullptr);

    const uint32_t patch_dim = 3u * vis->patch_size * vis->patch_size;
    bool ok = load_vis_linear(vis, reader, "vision_tower.patch_conv", vis->vis_H, patch_dim, vis->patch_conv) &&
              upload_vis_bf16(vis, reader, reader.find_vision("vision_tower.ln_pre.weight"), vis->ln_pre_w);

    vis->layers.resize(vis->num_layers);
    for (uint32_t l = 0u; l < vis->num_layers && ok; ++l) {
        M5VisionLayer& vl = vis->layers[l];
        const std::string lp = "vision_tower.transformer.layers." + std::to_string(l);
        ok = upload_vis_bf16(vis, reader, reader.find_vision(lp + ".attention_norm.weight"), vl.attn_norm_w);
        if (ok) {
            if (reader.find_vision(lp + ".attention.qkv_proj.weight")) {
                vl.fused_qkv = true;
                ok = load_vis_linear(vis, reader, lp + ".attention.qkv_proj", 3u * vis->vis_H, vis->vis_H, vl.qkv_proj);
            } else {
                vl.fused_qkv = false;
                ok = load_vis_linear_any(vis, reader, lp + ".attention.q_proj", lp + ".attention.wq", vis->vis_H, vis->vis_H, vl.q_proj) &&
                     load_vis_linear_any(vis, reader, lp + ".attention.k_proj", lp + ".attention.wk", vis->vis_H, vis->vis_H, vl.k_proj) &&
                     load_vis_linear_any(vis, reader, lp + ".attention.v_proj", lp + ".attention.wv", vis->vis_H, vis->vis_H, vl.v_proj);
            }
            ok = ok &&
                 load_vis_linear_any(vis, reader, lp + ".attention.o_proj", lp + ".attention.wo", vis->vis_H, vis->vis_H, vl.o_proj) &&
                 upload_vis_bf16(vis, reader, reader.find_vision(lp + ".ffn_norm.weight"), vl.ffn_norm_w) &&
                 load_vis_linear_any(vis, reader, lp + ".feed_forward.gate_proj", lp + ".feed_forward.w1", vis->vis_I, vis->vis_H, vl.gate_proj) &&
                 load_vis_linear_any(vis, reader, lp + ".feed_forward.up_proj",   lp + ".feed_forward.w3", vis->vis_I, vis->vis_H, vl.up_proj) &&
                 load_vis_linear_any(vis, reader, lp + ".feed_forward.down_proj", lp + ".feed_forward.w2", vis->vis_H, vis->vis_I, vl.down_proj);
        }
    }

    const uint32_t merged_in = vis->spatial_merge * vis->spatial_merge * vis->vis_H;
    const StTensorInfo* pn = reader.find_vision("multi_modal_projector.norm.weight");
    if (!pn) pn = reader.find_vision("multi_modal_projector.pre_mm_projector_norm.weight");
    ok = ok &&
         upload_vis_bf16(vis, reader, pn, vis->proj_norm_w) &&
         load_vis_linear_any(vis, reader,
                             "multi_modal_projector.patch_merger.merging_layer",
                             "vision_tower.patch_merger.merging_layer",
                             vis->vis_H, merged_in, vis->merging_layer) &&
         (load_vis_linear_any(vis, reader,
                              "multi_modal_projector.linear_1",
                              "multi_modal_projector.w_in",
                              vis->text_H, vis->vis_H, vis->linear_1) ||
          load_vis_linear(vis, reader, "multi_modal_projector.vision_language_projection.0",
                          vis->text_H, vis->vis_H, vis->linear_1)) &&
         (load_vis_linear_any(vis, reader,
                              "multi_modal_projector.linear_2",
                              "multi_modal_projector.w_out",
                              vis->text_H, vis->text_H, vis->linear_2) ||
          load_vis_linear(vis, reader, "multi_modal_projector.vision_language_projection.2",
                          vis->text_H, vis->text_H, vis->linear_2));

    if (const StTensorInfo* b1 = reader.find_vision("multi_modal_projector.linear_1.bias")) {
        upload_vis_bf16(vis, reader, b1, vis->linear_1_bias);
    }
    if (const StTensorInfo* b2 = reader.find_vision("multi_modal_projector.linear_2.bias")) {
        upload_vis_bf16(vis, reader, b2, vis->linear_2_bias);
    }

    if (!ok) {
        std::fprintf(stderr, "[m5_vision] warning: incomplete Pixtral vision weights in %s, disabling vision\n", model_dir);
        m5_vision_destroy(vis);
        return nullptr;
    }

    vis->ready = true;
    return vis;
}

void m5_vision_destroy(M5VisionModule* vis) {
    if (!vis) return;
    for (auto& e : vis->lru_list) {
        if (e.d_embeds) cudaFree(e.d_embeds);
    }
    vis->lru_list.clear();
    vis->lru_map.clear();
    for (void* p : vis->gpu_allocs) { if (p) cudaFree(p); }
    vis->gpu_allocs.clear();
    delete vis;
}

bool   m5_vision_is_ready(const M5VisionModule* vis) { return vis && vis->ready; }
bool   m5_vision_is_fp8(const M5VisionModule* vis)   { return vis && vis->ready && vis->vision_fp8; }
double m5_vision_gpu_allocated_gb(const M5VisionModule* vis) {
    return vis ? (double)vis->gpu_bytes / (1024.0 * 1024.0 * 1024.0) : 0.0;
}

bool m5_vision_encode_to_gpu(M5VisionModule* vis,
                             const sparkles::ImageSpanPayload& payload,
                             void* d_out_bf16,
                             uint32_t* out_num_tokens,
                             void* cuda_stream_ptr) {
    if (!vis || !vis->ready || !d_out_bf16 || !payload.backend_data) return false;
    const auto* prep = static_cast<const M5PreprocessedImage*>(payload.backend_data.get());
    if (!prep || prep->patches_f32.empty()) return false;

    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream_ptr);
    const uint32_t n_merged = prep->num_img_tokens;

    /* 1. LRU GPU Cache lookup */
    auto it = vis->lru_map.find(prep->content_hash);
    if (it != vis->lru_map.end()) {
        vis->lru_list.splice(vis->lru_list.begin(), vis->lru_list, it->second);
        cudaMemcpyAsync(d_out_bf16, it->second->d_embeds,
                        (size_t)it->second->num_tokens * vis->text_H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, st);
        if (out_num_tokens) *out_num_tokens = it->second->num_tokens;
        return true;
    }

    /* 2. Allocate per-image scratch buffers (freed on return) */
    const uint32_t gh = prep->patch_grid_h;
    const uint32_t gw = prep->patch_grid_w;
    const uint32_t N  = gh * gw;
    const uint32_t patch_dim = 3u * vis->patch_size * vis->patch_size;
    const uint32_t V  = vis->vis_H;
    const uint32_t I  = vis->vis_I;
    const uint32_t S  = vis->spatial_merge;

    float*         d_patches_f32 = nullptr;
    __nv_bfloat16* d_patches     = nullptr;
    __nv_bfloat16* d_x           = nullptr;
    __nv_bfloat16* d_norm        = nullptr;
    __nv_bfloat16* d_qkv         = nullptr;
    __nv_bfloat16* d_q           = nullptr;
    __nv_bfloat16* d_k           = nullptr;
    __nv_bfloat16* d_v           = nullptr;
    __nv_bfloat16* d_attn        = nullptr;
    __nv_bfloat16* d_proj        = nullptr;
    __nv_bfloat16* d_gate        = nullptr;
    __nv_bfloat16* d_up          = nullptr;
    __nv_bfloat16* d_merged_cat  = nullptr;
    __nv_bfloat16* d_merged      = nullptr;
    __nv_bfloat16* d_lin1        = nullptr;

    auto free_scratch = [&]() {
        cudaFree(d_patches_f32); cudaFree(d_patches); cudaFree(d_x); cudaFree(d_norm);
        cudaFree(d_qkv); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_attn); cudaFree(d_proj);
        cudaFree(d_gate); cudaFree(d_up); cudaFree(d_merged_cat); cudaFree(d_merged); cudaFree(d_lin1);
    };

    if (cudaMalloc(&d_patches_f32, prep->patches_f32.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_patches,     (size_t)N * patch_dim * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_x,           (size_t)N * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_norm,        (size_t)N * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_qkv,         (size_t)N * 3u * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_q,           (size_t)N * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_k,           (size_t)N * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_v,           (size_t)N * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_attn,        (size_t)N * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_proj,        (size_t)N * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_gate,        (size_t)N * I * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_up,          (size_t)N * I * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_merged_cat,  (size_t)n_merged * S * S * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_merged,      (size_t)n_merged * V * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_lin1,        (size_t)n_merged * vis->text_H * sizeof(__nv_bfloat16)) != cudaSuccess) {
        free_scratch();
        return false;
    }

    /* 3. Upload patches -> Patch Conv2d -> ln_pre */
    cudaMemcpyAsync(d_patches_f32, prep->patches_f32.data(),
                    prep->patches_f32.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    f32_to_bf16_kernel<<<(uint32_t)((prep->patches_f32.size() + 255u) / 256u), 256, 0, st>>>(
        d_patches_f32, d_patches, prep->patches_f32.size());

    launch_linear_bf16(d_patches, vis->patch_conv, d_norm, N, false, st);
    launch_rmsnorm_bf16(d_norm, vis->ln_pre_w, d_x, N, V, vis->norm_eps, st);

    /* 4. Pixtral Transformer Blocks */
    const float attn_scale = 1.0f / std::sqrt((float)vis->head_dim);
    const dim3 rope_grid(vis->num_heads, N);
    const dim3 attn_grid(vis->num_heads, N);
    const uint32_t attn_blk = std::min(vis->head_dim, 128u);

    for (uint32_t l = 0u; l < vis->num_layers; ++l) {
        const M5VisionLayer& vl = vis->layers[l];
        launch_rmsnorm_bf16(d_x, vl.attn_norm_w, d_norm, N, V, vis->norm_eps, st);
        if (vl.fused_qkv) {
            launch_linear_bf16(d_norm, vl.qkv_proj, d_qkv, N, false, st);
            split_qkv_vision_kernel<<<dim3((3u * V + 255u) / 256u, N), 256, 0, st>>>(d_qkv, d_q, d_k, d_v, N, V);
        } else {
            launch_linear_bf16(d_norm, vl.q_proj, d_q, N, false, st);
            launch_linear_bf16(d_norm, vl.k_proj, d_k, N, false, st);
            launch_linear_bf16(d_norm, vl.v_proj, d_v, N, false, st);
        }

        pixtral_2d_rope_kernel<<<rope_grid, vis->head_dim / 2u, 0, st>>>(
            d_q, d_k, gh, gw, vis->num_heads, vis->head_dim, vis->rope_theta, vis->interleaved_rope);

        pixtral_bidir_attn_kernel<<<attn_grid, attn_blk, 0, st>>>(
            d_q, d_k, d_v, d_attn, N, vis->num_heads, vis->head_dim, attn_scale);

        launch_linear_bf16(d_attn, vl.o_proj, d_proj, N, false, st);
        launch_add_bf16(d_x, d_proj, N * V, st);

        launch_rmsnorm_bf16(d_x, vl.ffn_norm_w, d_norm, N, V, vis->norm_eps, st);
        launch_linear_bf16(d_norm, vl.gate_proj, d_gate, N, false, st);
        launch_linear_bf16(d_norm, vl.up_proj,   d_up,   N, false, st);
        swiglu_bf16_inplace_kernel<<<(uint32_t)(((size_t)N * I + 255u) / 256u), 256, 0, st>>>(d_gate, d_up, (size_t)N * I);
        launch_linear_bf16(d_gate, vl.down_proj, d_proj, N, false, st);
        launch_add_bf16(d_x, d_proj, N * V, st);
    }

    /* 5. Mistral3 Spatial Merger + 2-layer GELU Projector */
    launch_rmsnorm_bf16(d_x, vis->proj_norm_w, d_norm, N, V, vis->norm_eps, st);
    {
        const dim3 mg_grid((S * S * V + 255u) / 256u, n_merged);
        spatial_merge_concat_kernel<<<mg_grid, 256, 0, st>>>(d_norm, d_merged_cat, gh, gw, S, V);
    }
    launch_linear_bf16(d_merged_cat, vis->merging_layer, d_merged, n_merged, false, st);
    launch_linear_bf16(d_merged, vis->linear_1, d_lin1, n_merged, false, st);
    {
        const dim3 g1((vis->text_H + 255u) / 256u, n_merged);
        add_bias_gelu_kernel<<<g1, 256, 0, st>>>(
            d_lin1, vis->linear_1_bias, n_merged, vis->text_H, /*apply_gelu=*/true, vis->gelu_tanh);
    }
    launch_linear_bf16(d_lin1, vis->linear_2, static_cast<__nv_bfloat16*>(d_out_bf16), n_merged, false, st);
    if (vis->linear_2_bias) {
        const dim3 g2((vis->text_H + 255u) / 256u, n_merged);
        add_bias_gelu_kernel<<<g2, 256, 0, st>>>(
            static_cast<__nv_bfloat16*>(d_out_bf16), vis->linear_2_bias, n_merged, vis->text_H,
            /*apply_gelu=*/false, false);
    }

    /* 6. Insert into LRU GPU Cache */
    __nv_bfloat16* d_cached = nullptr;
    if (cudaMalloc(&d_cached, (size_t)n_merged * vis->text_H * sizeof(__nv_bfloat16)) == cudaSuccess) {
        cudaMemcpyAsync(d_cached, d_out_bf16,
                        (size_t)n_merged * vis->text_H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, st);
        if (vis->lru_list.size() >= M5VisionModule::kMaxCacheEntries) {
            const auto& victim = vis->lru_list.back();
            vis->lru_map.erase(victim.hash);
            if (victim.d_embeds) cudaFree(victim.d_embeds);
            vis->lru_list.pop_back();
        }
        vis->lru_list.push_front(VisionCacheEntry{prep->content_hash, n_merged, d_cached});
        vis->lru_map[prep->content_hash] = vis->lru_list.begin();
    }

    cudaStreamSynchronize(st);
    free_scratch();
    if (out_num_tokens) *out_num_tokens = n_merged;
    return true;
}
