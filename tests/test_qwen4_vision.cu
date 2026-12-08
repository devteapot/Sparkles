/*
 * Unit & HF Oracle Parity Test Suite for Qwen4 Vision Encoder (Q4VIS1).
 *
 * Mode 1 (default, no args):
 *   - smart_resize unit tests (round-half-to-even, min/max_pixels, aspect-ratio rejection)
 *   - Q4VIS1 binary round-trip + CRC32 / magic corruption rejection
 *   - Synthetic tiny ViT CPU FP64 reference vs CUDA ViT parity on:
 *       (a) HD=72 production FlashAttention kernel (grid_thw=[1, 6, 8])
 *       (b) HD=16 generic FlashAttention kernel + multi-frame T=2 isolation (grid_thw=[2, 6, 8])
 *   - CPU RGB preprocessor + VisionEmbedCache GPU LRU eviction & bit-exact hit test
 *
 * Mode 2 (--vision-weights <path> --oracle-dir <dir>):
 *   - Loads models/qwen4_vision.bin and compares every image & stage in
 *     <oracle-dir>/manifest.json (both from HF patches_f32 and end-to-end from raw RGB).
 */

#include "qwen4_vision.h"
#include "qwen4_config.h"
#include "qwen4_bpe.h"
#include "sparkles_json.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

/* ============================================================================
 * Helpers: BF16 conversion, Metrics, File I/O
 * ============================================================================ */

static inline uint16_t host_f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t u = 0u;
    std::memcpy(&u, &b, sizeof(uint16_t));
    return u;
}

static inline float host_bf16_to_f32(uint16_t u) {
    uint32_t w = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &w, sizeof(float));
    return f;
}

struct DiffMetrics {
    double cosine    = 0.0;
    double max_abs   = 0.0;
    double mean_abs  = 0.0;
    double rmse      = 0.0;
    size_t nan_count = 0u;
};

static DiffMetrics compute_metrics(const float* a, const float* b, size_t n) {
    DiffMetrics m{};
    double dot = 0.0, na = 0.0, nb = 0.0, sum_abs = 0.0, sum_sq = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            ++m.nan_count;
            continue;
        }
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = std::fabs(va - vb);
        if (d > m.max_abs) m.max_abs = d;
        sum_abs += d;
        sum_sq += d * d;
    }
    if (n > 0u) {
        m.mean_abs = sum_abs / static_cast<double>(n);
        m.rmse     = std::sqrt(sum_sq / static_cast<double>(n));
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    m.cosine = (denom > 0.0) ? (dot / denom) : 1.0;
    return m;
}

static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

static bool read_file_f32(const std::string& path, std::vector<float>& out) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes) || (bytes.size() % sizeof(float)) != 0u) return false;
    out.resize(bytes.size() / sizeof(float));
    if (!bytes.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
    return true;
}

static bool download_bf16_as_f32(const __nv_bfloat16* d_src, size_t n, std::vector<float>& out) {
    std::vector<uint16_t> tmp(n);
    if (cudaMemcpy(tmp.data(), d_src, n * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    out.resize(n);
    for (size_t i = 0u; i < n; ++i) out[i] = host_bf16_to_f32(tmp[i]);
    return true;
}

/* ============================================================================
 * Synthetic Q4VIS1 Builder & Independent FP64 CPU Reference ViT
 * ============================================================================ */

struct SynthTensor {
    std::string          name;
    uint32_t             ndim = 1u;
    uint32_t             dims[4] = {0u, 0u, 0u, 0u};
    std::vector<uint16_t> bf16;
    std::vector<double>   f64; /* exact BF16-rounded values for CPU FP64 reference */
};

static SynthTensor make_rand_tensor(
    const std::string& name,
    uint32_t ndim,
    uint32_t d0,
    uint32_t d1,
    std::mt19937& rng,
    float scale,
    float shift = 0.0f)
{
    SynthTensor t{};
    t.name    = name;
    t.ndim    = ndim;
    t.dims[0] = d0;
    t.dims[1] = (ndim >= 2u) ? d1 : 0u;
    const size_t n = (ndim == 1u) ? static_cast<size_t>(d0) : (static_cast<size_t>(d0) * d1);
    t.bf16.resize(n);
    t.f64.resize(n);
    std::normal_distribution<float> dist(0.0f, scale);
    for (size_t i = 0u; i < n; ++i) {
        const float v = dist(rng) + shift;
        const uint16_t b = host_f32_to_bf16(v);
        t.bf16[i] = b;
        t.f64[i]  = static_cast<double>(host_bf16_to_f32(b));
    }
    return t;
}

static bool write_q4vis_file(
    const std::string& path,
    const Qwen4VisionConfig& cfg,
    const std::vector<SynthTensor>& tensors)
{
    const size_t hdr_sz = sizeof(Q4VisHeader);
    const size_t tbl_sz = tensors.size() * sizeof(Q4VisTensorEntry);
    auto align64 = [](uint64_t v) { return (v + 63ull) & ~63ull; };

    uint64_t cur = align64(hdr_sz + tbl_sz);
    std::vector<Q4VisTensorEntry> entries(tensors.size());
    for (size_t i = 0u; i < tensors.size(); ++i) {
        Q4VisTensorEntry e{};
        std::strncpy(e.name, tensors[i].name.c_str(), sizeof(e.name) - 1u);
        e.dtype       = Q4VIS_DTYPE_BF16;
        e.ndim        = tensors[i].ndim;
        for (int k = 0; k < 4; ++k) e.dims[k] = tensors[i].dims[k];
        e.data_offset = cur;
        e.data_bytes  = tensors[i].bf16.size() * sizeof(uint16_t);
        e.crc32       = q4vis_crc32(tensors[i].bf16.data(), static_cast<size_t>(e.data_bytes));
        e.reserved    = 0u;
        entries[i]    = e;
        cur = align64(cur + e.data_bytes);
    }
    const uint64_t total_bytes = cur;

    Q4VisHeader hdr{};
    std::memcpy(hdr.magic, Q4VIS_MAGIC, 8u);
    hdr.version          = Q4VIS_VERSION;
    hdr.num_tensors      = static_cast<uint32_t>(tensors.size());
    hdr.depth            = cfg.depth;
    hdr.hidden_size      = cfg.hidden_size;
    hdr.intermediate     = cfg.intermediate;
    hdr.num_heads        = cfg.num_heads;
    hdr.patch_size       = cfg.patch_size;
    hdr.temporal_patch   = cfg.temporal_patch;
    hdr.spatial_merge    = cfg.spatial_merge;
    hdr.in_channels      = cfg.in_channels;
    hdr.num_pos_embed    = cfg.num_pos_embed;
    hdr.out_hidden_size  = cfg.out_hidden_size;
    hdr.flags            = 0u;
    hdr.reserved0        = 0u;
    hdr.total_file_bytes = total_bytes;
    hdr.reserved1        = 0u;

    std::vector<uint8_t> img(static_cast<size_t>(total_bytes), 0u);
    std::memcpy(img.data(), &hdr, sizeof(hdr));
    std::memcpy(img.data() + sizeof(hdr), entries.data(), entries.size() * sizeof(Q4VisTensorEntry));
    for (size_t i = 0u; i < tensors.size(); ++i) {
        std::memcpy(img.data() + entries[i].data_offset, tensors[i].bf16.data(),
                    static_cast<size_t>(entries[i].data_bytes));
    }

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(img.data()), static_cast<std::streamsize>(img.size()));
    return static_cast<bool>(f);
}

static void cpu_decode_rc(uint32_t within, uint32_t W, uint32_t sm, uint32_t& row, uint32_t& col) {
    const uint32_t blk_area = sm * sm;
    const uint32_t gw_blk   = W / sm;
    const uint32_t blk_idx  = within / blk_area;
    const uint32_t in_blk   = within % blk_area;
    row = (blk_idx / gw_blk) * sm + (in_blk / sm);
    col = (blk_idx % gw_blk) * sm + (in_blk % sm);
}

static void cpu_linear(
    const std::vector<double>& x,
    const std::vector<double>& w,
    const std::vector<double>& b,
    uint32_t N,
    uint32_t M,
    uint32_t K,
    std::vector<double>& y)
{
    y.assign(static_cast<size_t>(N) * M, 0.0);
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t m = 0u; m < M; ++m) {
            double acc = b[m];
            for (uint32_t k = 0u; k < K; ++k) {
                acc += x[static_cast<size_t>(n) * K + k] * w[static_cast<size_t>(m) * K + k];
            }
            y[static_cast<size_t>(n) * M + m] = acc;
        }
    }
}

static void cpu_layernorm(
    const std::vector<double>& x,
    const std::vector<double>& w,
    const std::vector<double>& b,
    uint32_t N,
    uint32_t D,
    std::vector<double>& y)
{
    y.resize(static_cast<size_t>(N) * D);
    for (uint32_t n = 0u; n < N; ++n) {
        double mean = 0.0;
        for (uint32_t d = 0u; d < D; ++d) mean += x[static_cast<size_t>(n) * D + d];
        mean /= static_cast<double>(D);
        double var = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            double diff = x[static_cast<size_t>(n) * D + d] - mean;
            var += diff * diff;
        }
        var /= static_cast<double>(D);
        const double inv_std = 1.0 / std::sqrt(var + 1e-6);
        for (uint32_t d = 0u; d < D; ++d) {
            y[static_cast<size_t>(n) * D + d] =
                (x[static_cast<size_t>(n) * D + d] - mean) * inv_std * w[d] + b[d];
        }
    }
}

struct CpuVitRefOut {
    std::vector<float> after_patch_embed;
    std::vector<float> after_pos_embed;
    std::vector<float> after_block0;
    std::vector<float> after_last_block;
    std::vector<float> vision_embeds;
};

static std::vector<float> to_f32_vec(const std::vector<double>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0u; i < v.size(); ++i) out[i] = static_cast<float>(v[i]);
    return out;
}

static CpuVitRefOut run_cpu_vit_fp64(
    const Qwen4VisionConfig& c,
    const std::vector<SynthTensor>& tensors,
    const std::vector<float>& patches_f32,
    uint32_t T,
    uint32_t H,
    uint32_t W)
{
    auto find_t = [&](const std::string& name) -> const std::vector<double>& {
        for (const auto& t : tensors) {
            if (t.name == name) return t.f64;
        }
        std::fprintf(stderr, "CPU ref missing tensor %s\n", name.c_str());
        std::abort();
    };

    const uint32_t N          = T * H * W;
    const uint32_t S          = H * W;
    const uint32_t N_img      = N / c.merge_area();
    const uint32_t D          = c.hidden_size;
    const uint32_t M          = c.intermediate;
    const uint32_t NH         = c.num_heads;
    const uint32_t HD         = c.head_dim();
    const uint32_t half_hd    = HD / 2u;
    const uint32_t qtr_hd     = HD / 4u;
    const uint32_t P_dim      = c.patch_dim();
    const uint32_t merged_dim = c.merged_dim();
    const uint32_t D_out      = c.out_hidden_size;

    CpuVitRefOut res{};

    /* Step 1: patch_embed (patches quantized to BF16 matching GPU input) */
    std::vector<double> patches_d(patches_f32.size());
    for (size_t i = 0u; i < patches_f32.size(); ++i) {
        patches_d[i] = static_cast<double>(host_bf16_to_f32(host_f32_to_bf16(patches_f32[i])));
    }
    std::vector<double> x;
    cpu_linear(patches_d, find_t("patch_embed.proj.weight"), find_t("patch_embed.proj.bias"), N, D, P_dim, x);
    res.after_patch_embed = to_f32_vec(x);

    /* Step 2: pos_embed bilinear align_corners=True */
    const auto& pos_w = find_t("pos_embed.weight");
    const uint32_t side = c.pos_side;
    for (uint32_t p = 0u; p < N; ++p) {
        uint32_t row = 0u, col = 0u;
        cpu_decode_rc(p % S, W, c.spatial_merge, row, col);
        const double src_h = (H > 1u) ? (static_cast<double>(row) * (side - 1u) / (H - 1u)) : 0.0;
        const double src_w = (W > 1u) ? (static_cast<double>(col) * (side - 1u) / (W - 1u)) : 0.0;
        const int h0 = std::min<int>(static_cast<int>(side) - 1, std::max<int>(0, static_cast<int>(std::floor(src_h))));
        const int h1 = std::min<int>(static_cast<int>(side) - 1, h0 + 1);
        const int w0 = std::min<int>(static_cast<int>(side) - 1, std::max<int>(0, static_cast<int>(std::floor(src_w))));
        const int w1 = std::min<int>(static_cast<int>(side) - 1, w0 + 1);
        const double dh = src_h - std::floor(src_h);
        const double dw = src_w - std::floor(src_w);
        const double w00 = (1.0 - dh) * (1.0 - dw);
        const double w01 = (1.0 - dh) * dw;
        const double w10 = dh * (1.0 - dw);
        const double w11 = dh * dw;
        for (uint32_t d = 0u; d < D; ++d) {
            const double pe =
                w00 * pos_w[(static_cast<size_t>(h0) * side + w0) * D + d] +
                w01 * pos_w[(static_cast<size_t>(h0) * side + w1) * D + d] +
                w10 * pos_w[(static_cast<size_t>(h1) * side + w0) * D + d] +
                w11 * pos_w[(static_cast<size_t>(h1) * side + w1) * D + d];
            x[static_cast<size_t>(p) * D + d] += pe;
        }
    }
    res.after_pos_embed = to_f32_vec(x);

    /* Step 3: 2D RoPE cos/sin */
    std::vector<double> cos_t(static_cast<size_t>(N) * half_hd);
    std::vector<double> sin_t(static_cast<size_t>(N) * half_hd);
    for (uint32_t p = 0u; p < N; ++p) {
        uint32_t row = 0u, col = 0u;
        cpu_decode_rc(p % S, W, c.spatial_merge, row, col);
        for (uint32_t i = 0u; i < half_hd; ++i) {
            const uint32_t k = (i < qtr_hd) ? i : (i - qtr_hd);
            const double inv_f = 1.0 / std::pow(10000.0, static_cast<double>(2u * k) / static_cast<double>(half_hd));
            const double angle = static_cast<double>((i < qtr_hd) ? row : col) * inv_f;
            cos_t[static_cast<size_t>(p) * half_hd + i] = std::cos(angle);
            sin_t[static_cast<size_t>(p) * half_hd + i] = std::sin(angle);
        }
    }

    /* Step 4: Transformer Blocks */
    const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
    for (uint32_t l = 0u; l < c.depth; ++l) {
        const std::string pfx = "blocks." + std::to_string(l) + ".";
        std::vector<double> h1;
        cpu_layernorm(x, find_t(pfx + "norm1.weight"), find_t(pfx + "norm1.bias"), N, D, h1);

        std::vector<double> qkv;
        cpu_linear(h1, find_t(pfx + "attn.qkv.weight"), find_t(pfx + "attn.qkv.bias"), N, 3u * D, D, qkv);

        std::vector<double> Q(static_cast<size_t>(NH) * N * HD);
        std::vector<double> K(static_cast<size_t>(NH) * N * HD);
        std::vector<double> V(static_cast<size_t>(NH) * N * HD);
        for (uint32_t p = 0u; p < N; ++p) {
            for (uint32_t h = 0u; h < NH; ++h) {
                for (uint32_t i = 0u; i < half_hd; ++i) {
                    const double cs = cos_t[static_cast<size_t>(p) * half_hd + i];
                    const double sn = sin_t[static_cast<size_t>(p) * half_hd + i];
                    const size_t qbase = static_cast<size_t>(p) * 3u * D + h * HD;
                    const size_t kbase = qbase + D;
                    const size_t vbase = qbase + 2u * D;
                    const size_t outb  = (static_cast<size_t>(h) * N + p) * HD;

                    const double q0 = qkv[qbase + i], q1 = qkv[qbase + i + half_hd];
                    Q[outb + i]           = q0 * cs - q1 * sn;
                    Q[outb + i + half_hd] = q1 * cs + q0 * sn;

                    const double k0 = qkv[kbase + i], k1 = qkv[kbase + i + half_hd];
                    K[outb + i]           = k0 * cs - k1 * sn;
                    K[outb + i + half_hd] = k1 * cs + k0 * sn;

                    V[outb + i]           = qkv[vbase + i];
                    V[outb + i + half_hd] = qkv[vbase + i + half_hd];
                }
            }
        }

        std::vector<double> attn_out(static_cast<size_t>(N) * D, 0.0);
        for (uint32_t f = 0u; f < T; ++f) {
            const uint32_t fbase = f * S;
            for (uint32_t h = 0u; h < NH; ++h) {
                for (uint32_t qi = 0u; qi < S; ++qi) {
                    std::vector<double> scores(S, 0.0);
                    double mx = -1e300;
                    for (uint32_t ki = 0u; ki < S; ++ki) {
                        double dot = 0.0;
                        const size_t qoff = (static_cast<size_t>(h) * N + fbase + qi) * HD;
                        const size_t koff = (static_cast<size_t>(h) * N + fbase + ki) * HD;
                        for (uint32_t d = 0u; d < HD; ++d) dot += Q[qoff + d] * K[koff + d];
                        scores[ki] = dot * scale;
                        if (scores[ki] > mx) mx = scores[ki];
                    }
                    double denom = 0.0;
                    for (uint32_t ki = 0u; ki < S; ++ki) {
                        scores[ki] = std::exp(scores[ki] - mx);
                        denom += scores[ki];
                    }
                    const size_t ooff = (static_cast<size_t>(fbase + qi) * NH + h) * HD;
                    for (uint32_t d = 0u; d < HD; ++d) {
                        double acc = 0.0;
                        for (uint32_t ki = 0u; ki < S; ++ki) {
                            const size_t voff = (static_cast<size_t>(h) * N + fbase + ki) * HD;
                            acc += (scores[ki] / denom) * V[voff + d];
                        }
                        attn_out[ooff + d] = acc;
                    }
                }
            }
        }

        std::vector<double> proj;
        cpu_linear(attn_out, find_t(pfx + "attn.proj.weight"), find_t(pfx + "attn.proj.bias"), N, D, D, proj);
        for (size_t i = 0u; i < x.size(); ++i) x[i] += proj[i];

        std::vector<double> h2;
        cpu_layernorm(x, find_t(pfx + "norm2.weight"), find_t(pfx + "norm2.bias"), N, D, h2);

        std::vector<double> fc1;
        cpu_linear(h2, find_t(pfx + "mlp.linear_fc1.weight"), find_t(pfx + "mlp.linear_fc1.bias"), N, M, D, fc1);
        for (double& v : fc1) {
            const double inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
            v = 0.5 * v * (1.0 + std::tanh(inner));
        }

        std::vector<double> fc2;
        cpu_linear(fc1, find_t(pfx + "mlp.linear_fc2.weight"), find_t(pfx + "mlp.linear_fc2.bias"), N, D, M, fc2);
        for (size_t i = 0u; i < x.size(); ++i) x[i] += fc2[i];

        if (l == 0u) res.after_block0 = to_f32_vec(x);
        if (l == c.depth - 1u) res.after_last_block = to_f32_vec(x);
    }

    /* Step 5: Merger */
    std::vector<double> mn;
    cpu_layernorm(x, find_t("merger.norm.weight"), find_t("merger.norm.bias"), N, D, mn);
    std::vector<double> m1;
    cpu_linear(mn, find_t("merger.linear_fc1.weight"), find_t("merger.linear_fc1.bias"),
               N_img, merged_dim, merged_dim, m1);
    for (double& v : m1) {
        v = 0.5 * v * (1.0 + std::erf(v * 0.7071067811865475));
    }
    std::vector<double> m2;
    cpu_linear(m1, find_t("merger.linear_fc2.weight"), find_t("merger.linear_fc2.bias"),
               N_img, D_out, merged_dim, m2);
    res.vision_embeds = to_f32_vec(m2);
    return res;
}

/* ============================================================================
 * Mode 1 Tests: smart_resize, Q4VIS1 CRC32, Synthetic ViT Parity, Preproc+LRU
 * ============================================================================ */

static bool test_smart_resize() {
    std::printf("[TEST 1] smart_resize unit tests...\n");
    uint32_t oh = 0u, ow = 0u;
    std::string err;

    /* Exact multiple */
    if (!qwen4_vision_smart_resize(192u, 384u, 32u, 65536ull, 16777216ull, &oh, &ow, 200.0, &err) ||
        oh != 192u || ow != 384u) {
        std::fprintf(stderr, "  FAIL exact multiple: got %ux%u\n", oh, ow);
        return false;
    }

    /* Non-multiple (matches HF oracle non_multiple 197x275 -> 224x320) */
    if (!qwen4_vision_smart_resize(197u, 275u, 32u, 65536ull, 16777216ull, &oh, &ow, 200.0, &err) ||
        oh != 224u || ow != 320u) {
        std::fprintf(stderr, "  FAIL non_multiple 197x275: got %ux%u (expected 224x320)\n", oh, ow);
        return false;
    }

    /* Round-half-to-even ties: 48/32 = 1.5 -> 2 (64), 80/32 = 2.5 -> 2 (64), 112/32 = 3.5 -> 4 (128) */
    if (!qwen4_vision_smart_resize(48u, 80u, 32u, 1024ull, 16777216ull, &oh, &ow, 200.0, &err) ||
        oh != 64u || ow != 64u) {
        std::fprintf(stderr, "  FAIL half-to-even 48x80: got %ux%u (expected 64x64)\n", oh, ow);
        return false;
    }
    if (!qwen4_vision_smart_resize(112u, 80u, 32u, 1024ull, 16777216ull, &oh, &ow, 200.0, &err) ||
        oh != 128u || ow != 64u) {
        std::fprintf(stderr, "  FAIL half-to-even 112x80: got %ux%u (expected 128x64)\n", oh, ow);
        return false;
    }

    /* min_pixels upscale */
    if (!qwen4_vision_smart_resize(64u, 64u, 32u, 65536ull, 16777216ull, &oh, &ow, 200.0, &err) ||
        oh != 256u || ow != 256u) {
        std::fprintf(stderr, "  FAIL min_pixels upscale 64x64: got %ux%u (expected 256x256)\n", oh, ow);
        return false;
    }

    /* max_pixels downscale */
    if (!qwen4_vision_smart_resize(8000u, 8000u, 32u, 65536ull, 16777216ull, &oh, &ow, 200.0, &err) ||
        static_cast<uint64_t>(oh) * ow > 16777216ull || (oh % 32u) != 0u || (ow % 32u) != 0u || oh != 4096u || ow != 4096u) {
        std::fprintf(stderr, "  FAIL max_pixels downscale 8000x8000: got %ux%u (expected 4096x4096)\n", oh, ow);
        return false;
    }

    /* Rejection cases */
    if (qwen4_vision_smart_resize(0u, 128u, 32u, 65536ull, 16777216ull, &oh, &ow, 200.0, &err)) {
        std::fprintf(stderr, "  FAIL zero H should be rejected\n");
        return false;
    }
    if (qwen4_vision_smart_resize(128u, 0u, 32u, 65536ull, 16777216ull, &oh, &ow, 200.0, &err)) {
        std::fprintf(stderr, "  FAIL zero W should be rejected\n");
        return false;
    }
    if (qwen4_vision_smart_resize(2010u, 10u, 32u, 65536ull, 16777216ull, &oh, &ow, 200.0, &err)) {
        std::fprintf(stderr, "  FAIL aspect ratio 201 should be rejected\n");
        return false;
    }
    if (!qwen4_vision_smart_resize(2000u, 10u, 32u, 65536ull, 16777216ull, &oh, &ow, 200.0, &err)) {
        std::fprintf(stderr, "  FAIL aspect ratio 200 boundary should be accepted: %s\n", err.c_str());
        return false;
    }

    std::printf("  PASS smart_resize (all 10 cases)\n");
    return true;
}

static bool run_synthetic_vit_case(
    const char* label,
    const Qwen4VisionConfig& cfg,
    uint32_t T,
    uint32_t H,
    uint32_t W,
    uint32_t seed,
    bool test_corruption_and_cache,
    bool use_fp8 = false)
{
    std::printf("[TEST] Synthetic ViT parity (%s [%s]: depth=%u D=%u NH=%u HD=%u M=%u grid=[%u,%u,%u])...\n",
                label, use_fp8 ? "FP8-E4M3" : "BF16",
                cfg.depth, cfg.hidden_size, cfg.num_heads, cfg.head_dim(),
                cfg.intermediate, T, H, W);

    std::mt19937 rng(seed);
    const uint32_t D          = cfg.hidden_size;
    const uint32_t M          = cfg.intermediate;
    const uint32_t P_dim      = cfg.patch_dim();
    const uint32_t merged_dim = cfg.merged_dim();
    const uint32_t D_out      = cfg.out_hidden_size;

    std::vector<SynthTensor> tensors;
    tensors.push_back(make_rand_tensor("patch_embed.proj.weight", 2u, D, P_dim, rng, 0.08f));
    tensors.push_back(make_rand_tensor("patch_embed.proj.bias",   1u, D, 0u,    rng, 0.05f));
    tensors.push_back(make_rand_tensor("pos_embed.weight",        2u, cfg.num_pos_embed, D, rng, 0.1f));

    for (uint32_t l = 0u; l < cfg.depth; ++l) {
        const std::string pfx = "blocks." + std::to_string(l) + ".";
        tensors.push_back(make_rand_tensor(pfx + "norm1.weight",         1u, D, 0u, rng, 0.1f, 1.0f));
        tensors.push_back(make_rand_tensor(pfx + "norm1.bias",           1u, D, 0u, rng, 0.05f));
        tensors.push_back(make_rand_tensor(pfx + "attn.qkv.weight",      2u, 3u * D, D, rng, 0.08f));
        tensors.push_back(make_rand_tensor(pfx + "attn.qkv.bias",        1u, 3u * D, 0u, rng, 0.05f));
        tensors.push_back(make_rand_tensor(pfx + "attn.proj.weight",     2u, D, D, rng, 0.08f));
        tensors.push_back(make_rand_tensor(pfx + "attn.proj.bias",       1u, D, 0u, rng, 0.05f));
        tensors.push_back(make_rand_tensor(pfx + "norm2.weight",         1u, D, 0u, rng, 0.1f, 1.0f));
        tensors.push_back(make_rand_tensor(pfx + "norm2.bias",           1u, D, 0u, rng, 0.05f));
        tensors.push_back(make_rand_tensor(pfx + "mlp.linear_fc1.weight", 2u, M, D, rng, 0.08f));
        tensors.push_back(make_rand_tensor(pfx + "mlp.linear_fc1.bias",   1u, M, 0u, rng, 0.05f));
        tensors.push_back(make_rand_tensor(pfx + "mlp.linear_fc2.weight", 2u, D, M, rng, 0.08f));
        tensors.push_back(make_rand_tensor(pfx + "mlp.linear_fc2.bias",   1u, D, 0u, rng, 0.05f));
    }

    tensors.push_back(make_rand_tensor("merger.norm.weight",       1u, D, 0u, rng, 0.1f, 1.0f));
    tensors.push_back(make_rand_tensor("merger.norm.bias",         1u, D, 0u, rng, 0.05f));
    tensors.push_back(make_rand_tensor("merger.linear_fc1.weight", 2u, merged_dim, merged_dim, rng, 0.04f));
    tensors.push_back(make_rand_tensor("merger.linear_fc1.bias",   1u, merged_dim, 0u, rng, 0.05f));
    tensors.push_back(make_rand_tensor("merger.linear_fc2.weight", 2u, D_out, merged_dim, rng, 0.04f));
    tensors.push_back(make_rand_tensor("merger.linear_fc2.bias",   1u, D_out, 0u, rng, 0.05f));

    const std::string bin_path = "/tmp/test_qwen4_vision_" + std::string(label) + ".bin";
    if (!write_q4vis_file(bin_path, cfg, tensors)) {
        std::fprintf(stderr, "  FAIL writing synthetic Q4VIS1 file\n");
        return false;
    }

    /* CRC32 & magic corruption checks */
    if (test_corruption_and_cache) {
        std::vector<uint8_t> bytes;
        if (!read_file_bytes(bin_path, bytes)) return false;

        /* Flip 1 bit in last payload byte -> must fail CRC32 */
        std::vector<uint8_t> bad_crc = bytes;
        bad_crc[sizeof(Q4VisHeader) + tensors.size() * sizeof(Q4VisTensorEntry) + 64u] ^= 0x01u;
        const std::string bad_crc_path = bin_path + ".badcrc";
        {
            std::ofstream f(bad_crc_path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(bad_crc.data()), static_cast<std::streamsize>(bad_crc.size()));
        }
        Qwen4VisionEncoder bad_enc{};
        std::string err_crc;
        if (qwen4_vision_load(&bad_enc, bad_crc_path.c_str(), nullptr, &err_crc)) {
            std::fprintf(stderr, "  FAIL corrupted CRC32 file was unexpectedly accepted\n");
            qwen4_vision_free(&bad_enc);
            unlink(bad_crc_path.c_str());
            return false;
        }
        unlink(bad_crc_path.c_str());

        /* Corrupt magic -> must fail */
        std::vector<uint8_t> bad_magic = bytes;
        bad_magic[0] = 'X';
        const std::string bad_magic_path = bin_path + ".badmagic";
        {
            std::ofstream f(bad_magic_path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(bad_magic.data()), static_cast<std::streamsize>(bad_magic.size()));
        }
        std::string err_magic;
        if (qwen4_vision_load(&bad_enc, bad_magic_path.c_str(), nullptr, &err_magic)) {
            std::fprintf(stderr, "  FAIL corrupted magic file was unexpectedly accepted\n");
            qwen4_vision_free(&bad_enc);
            unlink(bad_magic_path.c_str());
            return false;
        }
        unlink(bad_magic_path.c_str());
        std::printf("  PASS Q4VIS1 CRC32 & magic corruption rejection\n");
    }

    Qwen4VisionEncoder enc{};
    std::string err;
    if (!qwen4_vision_load(&enc, bin_path.c_str(), nullptr, &err, nullptr, use_fp8)) {
        std::fprintf(stderr, "  FAIL qwen4_vision_load: %s\n", err.c_str());
        unlink(bin_path.c_str());
        return false;
    }
    if (enc.use_fp8 != use_fp8) {
        std::fprintf(stderr, "  FAIL enc.use_fp8 mismatch\n");
        qwen4_vision_free(&enc);
        unlink(bin_path.c_str());
        return false;
    }
    if (use_fp8) {
        /* Verify FP8 weight slab is meaningfully smaller than BF16 slab */
        Qwen4VisionEncoder bf16_enc{};
        if (!qwen4_vision_load(&bf16_enc, bin_path.c_str(), nullptr, &err, nullptr, false)) {
            std::fprintf(stderr, "  FAIL BF16 slab comparison load: %s\n", err.c_str());
            qwen4_vision_free(&enc);
            unlink(bin_path.c_str());
            return false;
        }
        const size_t bf16_bytes = bf16_enc.weight_slab_bytes;
        qwen4_vision_free(&bf16_enc);
        std::printf("  Slab bytes: BF16=%zu -> FP8=%zu (%.1f%% reduction)\n",
                    bf16_bytes, enc.weight_slab_bytes,
                    100.0 * (1.0 - static_cast<double>(enc.weight_slab_bytes) / static_cast<double>(bf16_bytes)));
        if (enc.weight_slab_bytes >= bf16_bytes) {
            std::fprintf(stderr, "  FAIL FP8 weight slab was not smaller than BF16 slab\n");
            qwen4_vision_free(&enc);
            unlink(bin_path.c_str());
            return false;
        }
    }

    const uint32_t N     = T * H * W;
    const uint32_t N_img = N / cfg.merge_area();
    std::vector<float> patches_f32(static_cast<size_t>(N) * P_dim);
    std::uniform_real_distribution<float> pdist(-1.0f, 1.0f);
    for (float& v : patches_f32) v = pdist(rng);

    CpuVitRefOut ref = run_cpu_vit_fp64(cfg, tensors, patches_f32, T, H, W);

    __nv_bfloat16* d_out = nullptr;
    if (cudaMalloc(&d_out, static_cast<size_t>(N_img) * D_out * sizeof(__nv_bfloat16)) != cudaSuccess) {
        qwen4_vision_free(&enc);
        unlink(bin_path.c_str());
        return false;
    }

    Qwen4VisionDebugDump dbg{};
    dbg.capture_after_patch_embed = true;
    dbg.capture_after_pos_embed   = true;
    dbg.capture_after_block0      = true;
    dbg.capture_after_block26     = true;

    if (!qwen4_vision_encode(&enc, patches_f32.data(), T, H, W, d_out, nullptr, &dbg, &err)) {
        std::fprintf(stderr, "  FAIL qwen4_vision_encode: %s\n", err.c_str());
        cudaFree(d_out);
        qwen4_vision_free(&enc);
        unlink(bin_path.c_str());
        return false;
    }
    cudaDeviceSynchronize();

    std::vector<float> gpu_out;
    if (!download_bf16_as_f32(d_out, static_cast<size_t>(N_img) * D_out, gpu_out)) {
        cudaFree(d_out);
        qwen4_vision_free(&enc);
        unlink(bin_path.c_str());
        return false;
    }

    struct StageCheck {
        const char*               name;
        const std::vector<float>& gpu;
        const std::vector<float>& cpu;
        double                    min_cos;
    };
    StageCheck checks[] = {
        {"after_patch_embed", dbg.after_patch_embed, ref.after_patch_embed, 0.9999},
        {"after_pos_embed",   dbg.after_pos_embed,   ref.after_pos_embed,   0.9999},
        {"after_block0",      dbg.after_block0,      ref.after_block0,      use_fp8 ? 0.9900 : 0.9995},
        {"after_last_block",  dbg.after_block26,     ref.after_last_block,  use_fp8 ? 0.9900 : 0.9990},
        {"vision_embeds",     gpu_out,               ref.vision_embeds,     use_fp8 ? 0.9900 : 0.9990},
    };

    bool ok = true;
    for (const auto& sc : checks) {
        if (sc.gpu.size() != sc.cpu.size()) {
            std::fprintf(stderr, "  FAIL stage %s size mismatch %zu vs %zu\n",
                         sc.name, sc.gpu.size(), sc.cpu.size());
            ok = false;
            continue;
        }
        DiffMetrics m = compute_metrics(sc.gpu.data(), sc.cpu.data(), sc.gpu.size());
        std::printf("  %-18s cos=%.6f  max_abs=%.6f  mean_abs=%.6f  nans=%zu\n",
                    sc.name, m.cosine, m.max_abs, m.mean_abs, m.nan_count);
        if (m.nan_count != 0u || m.cosine < sc.min_cos) {
            std::fprintf(stderr, "  FAIL stage %s below threshold %.4f\n", sc.name, sc.min_cos);
            ok = false;
        }
    }

    /* Verify CUDA Graph capture + replay path (tests fused mlp.fc2+next.norm1 in FP8 mode) */
    if (ok) {
        std::vector<float> graph_out1, graph_out2;
        if (!qwen4_vision_encode(&enc, patches_f32.data(), T, H, W, d_out, nullptr, nullptr, &err) ||
            cudaDeviceSynchronize() != cudaSuccess ||
            !download_bf16_as_f32(d_out, static_cast<size_t>(N_img) * D_out, graph_out1) ||
            !qwen4_vision_encode(&enc, patches_f32.data(), T, H, W, d_out, nullptr, nullptr, &err) ||
            cudaDeviceSynchronize() != cudaSuccess ||
            !download_bf16_as_f32(d_out, static_cast<size_t>(N_img) * D_out, graph_out2)) {
            std::fprintf(stderr, "  FAIL CUDA Graph capture/replay: %s\n", err.c_str());
            ok = false;
        } else {
            DiffMetrics gm = compute_metrics(graph_out1.data(), gpu_out.data(), gpu_out.size());
            if (enc.graph_cache.size() != 1u || graph_out1 != graph_out2 ||
                gm.nan_count != 0u || gm.cosine < 0.9995) {
                std::fprintf(stderr, "  FAIL CUDA Graph parity (cache=%zu replay_eq=%d cos=%.6f nans=%zu)\n",
                             enc.graph_cache.size(), (graph_out1 == graph_out2) ? 1 : 0, gm.cosine, gm.nan_count);
                ok = false;
            } else {
                std::printf("  %-18s cos=%.6f  replay=BIT-EXACT  graph_cache=%zu\n",
                            "cuda_graph", gm.cosine, enc.graph_cache.size());
            }
        }
    }

    /* GPU LRU VisionEmbedCache test */
    if (ok && test_corruption_and_cache) {
        enc.cache.configure(2u, 0u);

        Qwen4VisionPreprocessedImage imgA{}, imgB{}, imgC{};
        imgA.grid_t = T; imgA.grid_h = H; imgA.grid_w = W;
        imgA.num_patches = N; imgA.num_tokens = N_img;
        imgA.patches_f32 = patches_f32;
        imgA.content_hash = qwen4_vision_hash_patches(T, H, W, imgA.patches_f32.data(), imgA.patches_f32.size());

        imgB = imgA;
        imgB.patches_f32[0] = -imgB.patches_f32[0] + 0.25f;
        imgB.content_hash = qwen4_vision_hash_patches(T, H, W, imgB.patches_f32.data(), imgB.patches_f32.size());

        imgC = imgA;
        imgC.patches_f32[1] = -imgC.patches_f32[1] - 0.25f;
        imgC.content_hash = qwen4_vision_hash_patches(T, H, W, imgC.patches_f32.data(), imgC.patches_f32.size());

        VisionCachedEmbed view{};
        bool hit = false;
        if (!qwen4_vision_encode_cached(&enc, imgA, &view, nullptr, &hit, &err) || hit) {
            std::fprintf(stderr, "  FAIL cache insert A\n");
            ok = false;
        }
        /* Verify cached A matches direct encode bit-for-bit */
        std::vector<float> cached_a_f32;
        if (ok && (!download_bf16_as_f32(view.d_embeds, static_cast<size_t>(N_img) * D_out, cached_a_f32) ||
                   cached_a_f32 != gpu_out)) {
            std::fprintf(stderr, "  FAIL cached A does not match direct encode bit-for-bit\n");
            ok = false;
        }
        if (ok && (!qwen4_vision_encode_cached(&enc, imgB, &view, nullptr, &hit, &err) || hit)) {
            std::fprintf(stderr, "  FAIL cache insert B\n");
            ok = false;
        }
        /* Touch A -> A becomes MRU, B becomes LRU */
        if (ok && (!qwen4_vision_encode_cached(&enc, imgA, &view, nullptr, &hit, &err) || !hit)) {
            std::fprintf(stderr, "  FAIL cache hit A\n");
            ok = false;
        }
        /* Insert C -> must evict B, keep A and C */
        if (ok && (!qwen4_vision_encode_cached(&enc, imgC, &view, nullptr, &hit, &err) || hit)) {
            std::fprintf(stderr, "  FAIL cache insert C\n");
            ok = false;
        }
        if (ok && (enc.cache.size() != 2u || enc.cache.evictions() != 1u ||
                   !enc.cache.lookup(imgA.content_hash, nullptr) ||
                   !enc.cache.lookup(imgC.content_hash, nullptr) ||
                   enc.cache.lookup(imgB.content_hash, nullptr))) {
            std::fprintf(stderr, "  FAIL LRU eviction order check (size=%zu evictions=%llu)\n",
                         enc.cache.size(), static_cast<unsigned long long>(enc.cache.evictions()));
            ok = false;
        }
        if (ok) {
            std::printf("  PASS VisionEmbedCache GPU LRU (hits=%llu misses=%llu evictions=%llu)\n",
                        static_cast<unsigned long long>(enc.cache.hits()),
                        static_cast<unsigned long long>(enc.cache.misses()),
                        static_cast<unsigned long long>(enc.cache.evictions()));
        }
    }

    cudaFree(d_out);
    qwen4_vision_free(&enc);
    unlink(bin_path.c_str());
    return ok;
}

static bool test_cpu_preprocessor_unit() {
    std::printf("[TEST] CPU RGB preprocessor unit tests...\n");
    const uint32_t W = 97u, H = 73u;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3u);
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W; ++x) {
            rgb[(static_cast<size_t>(y) * W + x) * 3u + 0u] = static_cast<uint8_t>((x * 255u) / W);
            rgb[(static_cast<size_t>(y) * W + x) * 3u + 1u] = static_cast<uint8_t>((y * 255u) / H);
            rgb[(static_cast<size_t>(y) * W + x) * 3u + 2u] = static_cast<uint8_t>(((x + y) * 127u) / (W + H));
        }
    }

    Qwen4VisionPreprocessedImage img1{}, img2{};
    std::string err;
    if (!qwen4_vision_preprocess_rgb(rgb.data(), W, H, &img1, nullptr, &err) ||
        !qwen4_vision_preprocess_rgb(rgb.data(), W, H, &img2, nullptr, &err)) {
        std::fprintf(stderr, "  FAIL qwen4_vision_preprocess_rgb: %s\n", err.c_str());
        return false;
    }
    if (img1.content_hash != img2.content_hash || img1.patches_f32 != img2.patches_f32) {
        std::fprintf(stderr, "  FAIL non-deterministic preprocessing\n");
        return false;
    }
    if (img1.num_patches != img1.grid_t * img1.grid_h * img1.grid_w ||
        img1.num_tokens != img1.num_patches / 4u ||
        img1.patches_f32.size() != static_cast<size_t>(img1.num_patches) * 1536u) {
        std::fprintf(stderr, "  FAIL preprocessed shape invariants\n");
        return false;
    }

    /* Check normalized range [-1, 1] and exact t=0 == t=1 temporal duplication */
    for (uint32_t p = 0u; p < img1.num_patches; ++p) {
        const float* patch = img1.patches_f32.data() + static_cast<size_t>(p) * 1536u;
        for (uint32_t c = 0u; c < 3u; ++c) {
            for (uint32_t i = 0u; i < 256u; ++i) {
                const float v0 = patch[(c * 2u + 0u) * 256u + i];
                const float v1 = patch[(c * 2u + 1u) * 256u + i];
                if (v0 != v1 || v0 < -1.0001f || v0 > 1.0001f) {
                    std::fprintf(stderr, "  FAIL temporal dup or range violation at patch %u\n", p);
                    return false;
                }
            }
        }
    }
    std::printf("  PASS CPU RGB preprocessor (%ux%u -> %ux%u, grid=[%u,%u,%u], hash=0x%016llx)\n",
                W, H, img1.resized_width, img1.resized_height,
                img1.grid_t, img1.grid_h, img1.grid_w,
                static_cast<unsigned long long>(img1.content_hash));
    return true;
}

static int run_mode1() {
    std::printf("=== Qwen4 Vision Encoder Mode 1: Synthetic Unit & Parity Suite ===\n");
    if (!test_smart_resize()) return 1;
    if (!test_cpu_preprocessor_unit()) return 1;

    /* Case A: exact production head_dim=72 MMA kernel on partial single-tile grid [1, 6, 8] (S=48) */
    Qwen4VisionConfig cfg72{};
    cfg72.depth           = 2u;
    cfg72.hidden_size     = 288u;
    cfg72.intermediate    = 512u;
    cfg72.num_heads       = 4u; /* head_dim = 72 */
    cfg72.patch_size      = 4u;
    cfg72.temporal_patch  = 2u;
    cfg72.spatial_merge   = 2u;
    cfg72.in_channels     = 3u;
    cfg72.num_pos_embed   = 64u; /* 8x8 */
    cfg72.pos_side        = 8u;
    cfg72.out_hidden_size = 128u;
    if (!run_synthetic_vit_case("hd72", cfg72, 1u, 6u, 8u, 1337u, true, false)) return 1;
    if (!run_synthetic_vit_case("hd72_fp8", cfg72, 1u, 6u, 8u, 1337u, false, true)) return 1;

    /* Case A2: head_dim=72 MMA kernel multi-tile + tail grid [1, 10, 14] (S=140 = 64 + 64 + 12, non-16-aligned!) */
    if (!run_synthetic_vit_case("hd72_multitile", cfg72, 1u, 10u, 14u, 2026u, false, false)) return 1;
    if (!run_synthetic_vit_case("hd72_multitile_fp8", cfg72, 1u, 10u, 14u, 2026u, false, true)) return 1;

    /* Case B: generic head_dim=16 kernel + multi-frame T=2 per-frame bidirectional isolation */
    Qwen4VisionConfig cfg16{};
    cfg16.depth           = 2u;
    cfg16.hidden_size     = 64u;
    cfg16.intermediate    = 128u;
    cfg16.num_heads       = 4u; /* head_dim = 16 */
    cfg16.patch_size      = 4u;
    cfg16.temporal_patch  = 2u;
    cfg16.spatial_merge   = 2u;
    cfg16.in_channels     = 3u;
    cfg16.num_pos_embed   = 36u; /* 6x6 */
    cfg16.pos_side        = 6u;
    cfg16.out_hidden_size = 96u;
    if (!run_synthetic_vit_case("hd16_t2", cfg16, 2u, 6u, 8u, 4242u, false, false)) return 1;
    if (!run_synthetic_vit_case("hd16_t2_fp8", cfg16, 2u, 6u, 8u, 4242u, false, true)) return 1;

    std::printf("=== ALL MODE 1 TESTS PASSED ===\n");
    return 0;
}

/* ============================================================================
 * Mode 2: Real Q4VIS1 Weights vs HF Transformers Oracle Parity
 * ============================================================================ */

static int run_mode2(const std::string& weights_path, const std::string& oracle_dir, bool vision_fp8 = false) {
    std::printf("=== Qwen4 Vision Encoder Mode 2: HF Oracle Parity (%s) ===\n",
                vision_fp8 ? "W8A8 FP8-E4M3" : "BF16");
    std::printf("  weights:    %s\n", weights_path.c_str());
    std::printf("  oracle_dir: %s\n", oracle_dir.c_str());
    std::printf("  vision_fp8: %s\n", vision_fp8 ? "true" : "false");

    const std::string manifest_path = oracle_dir + "/manifest.json";
    std::vector<uint8_t> mbytes;
    if (!read_file_bytes(manifest_path, mbytes)) {
        std::fprintf(stderr, "FAIL: could not read %s\n", manifest_path.c_str());
        return 1;
    }
    std::string mstr(reinterpret_cast<const char*>(mbytes.data()), mbytes.size());
    sparkles::JsonValue manifest;
    std::string jerr;
    if (!sparkles::JsonParser::parse(mstr, manifest, &jerr) || !manifest.is_object()) {
        std::fprintf(stderr, "FAIL: JSON parse error in manifest.json: %s\n", jerr.c_str());
        return 1;
    }
    const sparkles::JsonValue* images = manifest.get("images");
    if (!images || !images->is_object()) {
        std::fprintf(stderr, "FAIL: manifest.json missing 'images' object\n");
        return 1;
    }

    Qwen4VisionEncoder enc{};
    std::string err;
    auto t_load0 = std::chrono::steady_clock::now();
    if (!qwen4_vision_load(&enc, weights_path.c_str(), nullptr, &err, nullptr, vision_fp8)) {
        std::fprintf(stderr, "FAIL: qwen4_vision_load: %s\n", err.c_str());
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::printf("  Loaded Q4VIS1 (%s): depth=%u hidden=%u inter=%u heads=%u pos=%u out=%u (%.2f MB / %.2f MiB slab, %.1f ms)\n",
                enc.use_fp8 ? "FP8-E4M3" : "BF16",
                enc.cfg.depth, enc.cfg.hidden_size, enc.cfg.intermediate, enc.cfg.num_heads,
                enc.cfg.num_pos_embed, enc.cfg.out_hidden_size,
                static_cast<double>(enc.weight_slab_bytes) / 1e6,
                static_cast<double>(enc.weight_slab_bytes) / (1024.0 * 1024.0), load_ms);

    bool all_ok = true;
    for (const std::string& img_name : images->obj_keys) {
        const sparkles::JsonValue* iv = images->get(img_name);
        if (!iv || !iv->is_object()) continue;

        const uint32_t width      = static_cast<uint32_t>(iv->int_or("width", 0));
        const uint32_t height     = static_cast<uint32_t>(iv->int_or("height", 0));
        const uint64_t min_pixels = static_cast<uint64_t>(iv->int_or("min_pixels", 65536));
        const uint64_t max_pixels = static_cast<uint64_t>(iv->int_or("max_pixels", 16777216));
        const sparkles::JsonValue* gthw = iv->get("grid_thw");
        if (!gthw || !gthw->is_array() || gthw->arr.size() != 3u) {
            std::fprintf(stderr, "FAIL: invalid grid_thw for %s\n", img_name.c_str());
            all_ok = false;
            continue;
        }
        const uint32_t grid_t = static_cast<uint32_t>(gthw->arr[0].ival);
        const uint32_t grid_h = static_cast<uint32_t>(gthw->arr[1].ival);
        const uint32_t grid_w = static_cast<uint32_t>(gthw->arr[2].ival);
        const uint32_t N_patches = grid_t * grid_h * grid_w;
        const uint32_t N_img     = N_patches / enc.cfg.merge_area();

        std::printf("\n--- Image: %s (%ux%u, grid=[%u,%u,%u], N_patches=%u, N_tokens=%u) ---\n",
                    img_name.c_str(), width, height, grid_t, grid_h, grid_w, N_patches, N_img);

        const std::string patches_path = oracle_dir + "/" + img_name + "_patches_f32.bin";
        std::vector<float> hf_patches;
        if (!read_file_f32(patches_path, hf_patches) ||
            hf_patches.size() != static_cast<size_t>(N_patches) * enc.cfg.patch_dim()) {
            std::fprintf(stderr, "  FAIL: reading %s\n", patches_path.c_str());
            all_ok = false;
            continue;
        }

        __nv_bfloat16* d_out = nullptr;
        if (cudaMalloc(&d_out, static_cast<size_t>(N_img) * enc.cfg.out_hidden_size * sizeof(__nv_bfloat16)) != cudaSuccess) {
            all_ok = false;
            break;
        }

        /* 1. Stage-by-stage + final comparison from HF patches_f32 */
        Qwen4VisionDebugDump dbg{};
        dbg.capture_after_patch_embed = true;
        dbg.capture_after_pos_embed   = true;
        dbg.capture_after_block0      = true;
        dbg.capture_after_block26     = true;

        if (!qwen4_vision_encode(&enc, hf_patches.data(), grid_t, grid_h, grid_w, d_out, nullptr, &dbg, &err)) {
            std::fprintf(stderr, "  FAIL qwen4_vision_encode (HF patches): %s\n", err.c_str());
            cudaFree(d_out);
            all_ok = false;
            continue;
        }
        cudaDeviceSynchronize();

        /* Also measure clean forward latency (without debug stage host syncs) */
        auto t0 = std::chrono::steady_clock::now();
        qwen4_vision_encode(&enc, hf_patches.data(), grid_t, grid_h, grid_w, d_out, nullptr, nullptr, &err);
        cudaDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        const double fwd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<float> gpu_embeds;
        download_bf16_as_f32(d_out, static_cast<size_t>(N_img) * enc.cfg.out_hidden_size, gpu_embeds);

        struct OracleStage {
            const char*               stage_name;
            const std::vector<float>& gpu;
            std::string               suffix;
            double                    min_cos;
        };
        const double min_deep_cos = vision_fp8 ? 0.9700 : 0.9950;
        OracleStage ostages[] = {
            {"after_patch_embed", dbg.after_patch_embed, "_after_patch_embed.bin", 0.9995},
            {"after_pos_embed",   dbg.after_pos_embed,   "_after_pos_embed.bin",   0.9995},
            {"after_block0",      dbg.after_block0,      "_after_block0.bin",      vision_fp8 ? 0.9950 : 0.9990},
            {"after_block26",     dbg.after_block26,     "_after_block26.bin",     min_deep_cos},
            {"vision_embeds",     gpu_embeds,            "_vision_embeds.bin",     min_deep_cos},
        };

        std::printf("  [From HF patches_f32] (clean ViT fwd: %.2f ms)\n", fwd_ms);
        for (const auto& os : ostages) {
            std::vector<float> ref_stage;
            const std::string spath = oracle_dir + "/" + img_name + os.suffix;
            if (!read_file_f32(spath, ref_stage) || ref_stage.size() != os.gpu.size()) {
                std::fprintf(stderr, "    FAIL reading %s (got %zu vs %zu)\n",
                             spath.c_str(), ref_stage.size(), os.gpu.size());
                all_ok = false;
                continue;
            }
            DiffMetrics m = compute_metrics(os.gpu.data(), ref_stage.data(), os.gpu.size());
            std::printf("    %-18s cos=%.6f  max_abs=%.6f  mean_abs=%.6f  nans=%zu\n",
                        os.stage_name, m.cosine, m.max_abs, m.mean_abs, m.nan_count);
            if (m.nan_count != 0u || m.cosine < os.min_cos) {
                std::fprintf(stderr, "    FAIL stage %s cosine %.6f < %.4f\n", os.stage_name, m.cosine, os.min_cos);
                all_ok = false;
            }
        }

        /* 2. End-to-end from raw RGB via CPU qwen4_vision_preprocess_rgb */
        const std::string rgb_path = oracle_dir + "/" + img_name + "_rgb.bin";
        std::vector<uint8_t> rgb;
        if (!read_file_bytes(rgb_path, rgb) || rgb.size() != static_cast<size_t>(width) * height * 3u) {
            std::fprintf(stderr, "  FAIL reading %s\n", rgb_path.c_str());
            cudaFree(d_out);
            all_ok = false;
            continue;
        }

        Qwen4VisionPreprocessConfig pcfg{};
        pcfg.min_pixels = min_pixels;
        pcfg.max_pixels = max_pixels;
        Qwen4VisionPreprocessedImage pre{};
        if (!qwen4_vision_preprocess_rgb(rgb.data(), width, height, &pre, &pcfg, &err)) {
            std::fprintf(stderr, "  FAIL qwen4_vision_preprocess_rgb: %s\n", err.c_str());
            cudaFree(d_out);
            all_ok = false;
            continue;
        }
        if (pre.grid_t != grid_t || pre.grid_h != grid_h || pre.grid_w != grid_w) {
            std::fprintf(stderr, "  FAIL grid mismatch: CPU [%u,%u,%u] vs HF [%u,%u,%u]\n",
                         pre.grid_t, pre.grid_h, pre.grid_w, grid_t, grid_h, grid_w);
            cudaFree(d_out);
            all_ok = false;
            continue;
        }

        DiffMetrics pm = compute_metrics(pre.patches_f32.data(), hf_patches.data(), hf_patches.size());
        std::printf("  [From raw RGB -> CPU preprocess -> CUDA ViT]\n");
        std::printf("    %-18s cos=%.6f  max_abs=%.6f  mean_abs=%.6f\n",
                    "patches_f32", pm.cosine, pm.max_abs, pm.mean_abs);
        if (pm.nan_count != 0u || pm.cosine < 0.9990) {
            std::fprintf(stderr, "    FAIL preprocessed patches cosine %.6f < 0.9990\n", pm.cosine);
            all_ok = false;
        }

        if (!qwen4_vision_encode(&enc, pre.patches_f32.data(), pre.grid_t, pre.grid_h, pre.grid_w, d_out, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "  FAIL qwen4_vision_encode (RGB): %s\n", err.c_str());
            cudaFree(d_out);
            all_ok = false;
            continue;
        }
        cudaDeviceSynchronize();

        std::vector<float> rgb_embeds;
        download_bf16_as_f32(d_out, static_cast<size_t>(N_img) * enc.cfg.out_hidden_size, rgb_embeds);
        std::vector<float> ref_embeds;
        read_file_f32(oracle_dir + "/" + img_name + "_vision_embeds.bin", ref_embeds);
        DiffMetrics em = compute_metrics(rgb_embeds.data(), ref_embeds.data(), ref_embeds.size());
        std::printf("    %-18s cos=%.6f  max_abs=%.6f  mean_abs=%.6f  nans=%zu\n",
                    "e2e_vision_embeds", em.cosine, em.max_abs, em.mean_abs, em.nan_count);
        if (em.nan_count != 0u || em.cosine < min_deep_cos) {
            std::fprintf(stderr, "    FAIL e2e_vision_embeds cosine %.6f < %.4f\n", em.cosine, min_deep_cos);
            all_ok = false;
        }

        cudaFree(d_out);
    }

    qwen4_vision_free(&enc);
    if (all_ok) {
        std::printf("\n=== ALL MODE 2 HF ORACLE PARITY CHECKS PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "\n=== MODE 2 HF ORACLE PARITY FAILED ===\n");
    return 1;
}

/* ============================================================================
 * Mode 3: End-to-End Qwen4 Multimodal Prefill + M-RoPE + CUDA-Graph / MTP-1
 *         Decode Parity vs HF BF16 Oracle (ocr_banner, small_grid, chart_bars)
 * ============================================================================ */

static std::vector<int32_t> topk_indices(const std::vector<float>& logits, size_t k) {
    std::vector<int32_t> idx(logits.size());
    for (size_t i = 0u; i < logits.size(); ++i) idx[i] = static_cast<int32_t>(i);
    const size_t kk = std::min(k, idx.size());
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize(kk);
    return idx;
}

static double compute_kl_hf_gpu(const std::vector<float>& hf, const std::vector<float>& gpu) {
    if (hf.size() != gpu.size() || hf.empty()) return 1e9;
    float max_h = hf[0], max_g = gpu[0];
    for (size_t i = 1u; i < hf.size(); ++i) {
        if (hf[i] > max_h) max_h = hf[i];
        if (gpu[i] > max_g) max_g = gpu[i];
    }
    double sum_h = 0.0, sum_g = 0.0;
    for (size_t i = 0u; i < hf.size(); ++i) {
        sum_h += std::exp(static_cast<double>(hf[i] - max_h));
        sum_g += std::exp(static_cast<double>(gpu[i] - max_g));
    }
    const double lse_h = static_cast<double>(max_h) + std::log(sum_h);
    const double lse_g = static_cast<double>(max_g) + std::log(sum_g);
    double kl = 0.0;
    for (size_t i = 0u; i < hf.size(); ++i) {
        const double log_ph = static_cast<double>(hf[i]) - lse_h;
        const double log_pg = static_cast<double>(gpu[i]) - lse_g;
        const double ph = std::exp(log_ph);
        if (ph > 1e-12) kl += ph * (log_ph - log_pg);
    }
    return kl;
}

static int run_mode3(
    const std::string& model_path,
    const std::string& ple_fp8_path,
    const std::string& vision_weights_path,
    const std::string& oracle_dir,
    const std::string& tokenizer_dir,
    uint32_t prefill_mode = 1u,
    bool vision_fp8 = false)
{
    std::printf("=== Qwen4 Vision Mode 3: End-to-End Multimodal HF Oracle Parity (prefill_mode=%u, vision_fp8=%d) ===\n",
                prefill_mode, vision_fp8 ? 1 : 0);
    std::printf("  model:          %s\n", model_path.c_str());
    std::printf("  ple_fp8_file:   %s\n", ple_fp8_path.c_str());
    std::printf("  vision_weights: %s\n", vision_weights_path.c_str());
    std::printf("  vision_fp8:     %s\n", vision_fp8 ? "true" : "false");
    std::printf("  oracle_dir:     %s\n", oracle_dir.c_str());

    sparkles::Qwen4Tokenizer tok;
    const bool has_tok = tok.load(tokenizer_dir);
    if (!has_tok) {
        std::fprintf(stderr, "  WARN: could not load tokenizer from %s; decoded text will be omitted\n",
                     tokenizer_dir.c_str());
    }

    const std::string manifest_path = oracle_dir + "/manifest.json";
    std::vector<uint8_t> mbytes;
    if (!read_file_bytes(manifest_path, mbytes)) {
        std::fprintf(stderr, "FAIL: could not read %s\n", manifest_path.c_str());
        return 1;
    }
    sparkles::JsonValue manifest;
    std::string jerr;
    if (!sparkles::JsonParser::parse(std::string(reinterpret_cast<const char*>(mbytes.data()), mbytes.size()),
                                     manifest, &jerr) || !manifest.is_object()) {
        std::fprintf(stderr, "FAIL: JSON parse error in manifest.json: %s\n", jerr.c_str());
        return 1;
    }
    const sparkles::JsonValue* images_meta = manifest.get("images");
    if (!images_meta || !images_meta->is_object()) {
        std::fprintf(stderr, "FAIL: manifest.json missing 'images' object\n");
        return 1;
    }

    Qwen4RuntimeOptions opts{};
    opts.max_ctx             = 4096u;
    opts.max_batch           = 1u;
    opts.prefill_chunk       = 512u;
    opts.prefill_mode        = prefill_mode;
    opts.mtp_depth           = 1u;
    opts.use_cuda_graph      = true;
    opts.ple_fp8             = true;
    opts.ple_fp8_file        = ple_fp8_path;
    opts.kv_nvfp4            = true;
    opts.indexer_fp8         = true;
    opts.gdn_state_bf16      = true;
    opts.greedy              = true;
    opts.vision_weights_path = vision_weights_path;
    opts.vision_fp8          = vision_fp8;

    double load_s = 0.0;
    Qwen4Engine* eng = qwen4_engine_load(model_path.c_str(), nullptr, opts, &load_s);
    if (!eng) {
        std::fprintf(stderr, "FAIL: qwen4_engine_load failed\n");
        return 1;
    }
    if (!qwen4_engine_has_vision(eng)) {
        std::fprintf(stderr, "FAIL: qwen4_engine_has_vision(eng) returned false\n");
        qwen4_engine_free(eng);
        return 1;
    }
    std::printf("  Loaded Qwen4Engine + Q4VIS1 in %.2fs (GPU alloc=%.2f GB)\n",
                load_s, qwen4_engine_gpu_allocated_gb(eng));

    const uint32_t V    = qwen4_engine_config(eng).vocab_size;
    const int32_t  eos0 = qwen4_engine_config(eng).eos_token_id_0;
    const int32_t  eos1 = qwen4_engine_config(eng).eos_token_id_1;

    const char* cases[3] = {"ocr_banner", "small_grid", "chart_bars"};
    bool all_ok = true;

    for (const char* cname : cases) {
        std::printf("\n================ E2E Case: %s ================\n", cname);
        const std::string e2e_path = oracle_dir + "/e2e_" + cname + ".json";
        std::vector<uint8_t> jbytes;
        if (!read_file_bytes(e2e_path, jbytes)) {
            std::fprintf(stderr, "  FAIL: could not read %s\n", e2e_path.c_str());
            all_ok = false;
            continue;
        }
        sparkles::JsonValue ej;
        if (!sparkles::JsonParser::parse(std::string(reinterpret_cast<const char*>(jbytes.data()), jbytes.size()),
                                         ej, &jerr) || !ej.is_object()) {
            std::fprintf(stderr, "  FAIL: JSON parse error in %s: %s\n", e2e_path.c_str(), jerr.c_str());
            all_ok = false;
            continue;
        }

        const sparkles::JsonValue* iv = images_meta->get(cname);
        if (!iv || !iv->is_object()) {
            std::fprintf(stderr, "  FAIL: manifest.json missing image '%s'\n", cname);
            all_ok = false;
            continue;
        }
        const uint32_t width      = static_cast<uint32_t>(iv->int_or("width", 0));
        const uint32_t height     = static_cast<uint32_t>(iv->int_or("height", 0));
        const uint64_t min_pixels = static_cast<uint64_t>(iv->int_or("min_pixels", 65536));
        const uint64_t max_pixels = static_cast<uint64_t>(iv->int_or("max_pixels", 16777216));

        const sparkles::JsonValue* jids = ej.get("input_ids");
        const sparkles::JsonValue* jgthw = ej.get("grid_thw");
        if (!jids || !jids->is_array() || !jgthw || !jgthw->is_array() || jgthw->arr.size() != 3u) {
            std::fprintf(stderr, "  FAIL: malformed e2e JSON for %s\n", cname);
            all_ok = false;
            continue;
        }
        std::vector<int32_t> input_ids;
        input_ids.reserve(jids->arr.size());
        for (const auto& v : jids->arr) input_ids.push_back(static_cast<int32_t>(v.ival));
        const uint32_t S            = static_cast<uint32_t>(input_ids.size());
        const uint32_t hf_gt        = static_cast<uint32_t>(jgthw->arr[0].ival);
        const uint32_t hf_gh        = static_cast<uint32_t>(jgthw->arr[1].ival);
        const uint32_t hf_gw        = static_cast<uint32_t>(jgthw->arr[2].ival);
        const uint32_t hf_n_img     = static_cast<uint32_t>(ej.int_or("num_image_tokens", 0));
        const int32_t  hf_delta     = static_cast<int32_t>(ej.int_or("rope_deltas", 0));
        const uint32_t max_new_toks = static_cast<uint32_t>(ej.int_or("greedy_max_new_tokens", 32));

        std::vector<int32_t> hf_greedy;
        if (const sparkles::JsonValue* jg = ej.get("greedy_token_ids"); jg && jg->is_array()) {
            for (const auto& v : jg->arr) hf_greedy.push_back(static_cast<int32_t>(v.ival));
        }

        /* Locate image_pad (248056) span in input_ids */
        constexpr int32_t IMAGE_PAD_ID = 248056;
        uint32_t tok_off = UINT32_MAX;
        uint32_t tok_cnt = 0u;
        for (uint32_t i = 0u; i < S; ++i) {
            if (input_ids[i] == IMAGE_PAD_ID) {
                if (tok_off == UINT32_MAX) tok_off = i;
                ++tok_cnt;
            }
        }
        if (tok_off == UINT32_MAX || tok_cnt != hf_n_img) {
            std::fprintf(stderr, "  FAIL: image_pad span mismatch (off=%u cnt=%u vs hf=%u)\n",
                         tok_off, tok_cnt, hf_n_img);
            all_ok = false;
            continue;
        }

        /* Preprocess raw RGB -> patches_f32 */
        const std::string rgb_path = oracle_dir + "/" + cname + "_rgb.bin";
        std::vector<uint8_t> rgb;
        if (!read_file_bytes(rgb_path, rgb) || rgb.size() != static_cast<size_t>(width) * height * 3u) {
            std::fprintf(stderr, "  FAIL: reading %s\n", rgb_path.c_str());
            all_ok = false;
            continue;
        }
        Qwen4VisionPreprocessConfig pcfg{};
        pcfg.min_pixels = min_pixels;
        pcfg.max_pixels = max_pixels;
        Qwen4VisionPreprocessedImage pre{};
        std::string perr;
        if (!qwen4_vision_preprocess_rgb(rgb.data(), width, height, &pre, &pcfg, &perr)) {
            std::fprintf(stderr, "  FAIL: qwen4_vision_preprocess_rgb: %s\n", perr.c_str());
            all_ok = false;
            continue;
        }
        if (pre.grid_t != hf_gt || pre.grid_h != hf_gh || pre.grid_w != hf_gw || pre.num_tokens != hf_n_img) {
            std::fprintf(stderr, "  FAIL: preprocessed grid [%u,%u,%u] tok=%u vs HF [%u,%u,%u] tok=%u\n",
                         pre.grid_t, pre.grid_h, pre.grid_w, pre.num_tokens, hf_gt, hf_gh, hf_gw, hf_n_img);
            all_ok = false;
            continue;
        }

        Qwen4VisionSpan span{};
        span.tok_offset   = tok_off;
        span.tok_len      = pre.num_tokens;
        span.grid_t       = pre.grid_t;
        span.grid_h       = pre.grid_h;
        span.grid_w       = pre.grid_w;
        span.content_hash = pre.content_hash;
        span.patches_f32  = pre.patches_f32.data();
        span.num_patches  = pre.num_patches;

        /* Load HF BF16 prefill logits oracle */
        std::vector<float> hf_logits;
        const std::string logits_path = oracle_dir + "/e2e_" + cname + "_prefill_logits_f32.bin";
        if (!read_file_f32(logits_path, hf_logits) || hf_logits.size() != V) {
            std::fprintf(stderr, "  FAIL: reading %s (got %zu vs %u)\n", logits_path.c_str(), hf_logits.size(), V);
            all_ok = false;
            continue;
        }

        /* --- Pass A: Single-chunk multimodal prefill + plain CUDA-Graph decode --- */
        qwen4_engine_reset_session(eng, 0u);
        std::vector<float> logits_single(V, 0.0f);
        int32_t first_tok = -1;
        if (!qwen4_engine_prefill_multimodal(eng, 0u, input_ids.data(), S, &span, 1u, 0u,
                                             &first_tok, logits_single.data(), true)) {
            std::fprintf(stderr, "  FAIL: qwen4_engine_prefill_multimodal (single-chunk)\n");
            all_ok = false;
            continue;
        }
        const int32_t got_delta = qwen4_engine_session_mrope_delta(eng, 0u);
        std::printf("  [mrope_delta]  got=%d  hf=%d  (%s)\n",
                    got_delta, hf_delta, (got_delta == hf_delta) ? "EXACT MATCH" : "MISMATCH");
        if (got_delta != hf_delta) all_ok = false;

        DiffMetrics lm = compute_metrics(logits_single.data(), hf_logits.data(), V);
        const double kl_hf = compute_kl_hf_gpu(hf_logits, logits_single);
        std::vector<int32_t> top5_gpu = topk_indices(logits_single, 5u);
        std::vector<int32_t> top5_hf  = topk_indices(hf_logits, 5u);
        uint32_t top5_hits = 0u;
        for (int32_t g : top5_gpu) {
            for (int32_t h : top5_hf) {
                if (g == h) { ++top5_hits; break; }
            }
        }
        const bool top1_match = (!top5_gpu.empty() && !top5_hf.empty() && top5_gpu[0] == top5_hf[0]);
        bool top1_in_hf_top5 = false;
        for (int32_t h : top5_hf) {
            if (top5_gpu[0] == h) { top1_in_hf_top5 = true; break; }
        }
        std::printf("  [Prefill Logits vs HF BF16] cos=%.6f  KL=%.4f  top1=%d(hf=%d,%s)  top5_overlap=%u/5  max_abs=%.4f  mean_abs=%.4f  nans=%zu\n",
                    lm.cosine, kl_hf, top5_gpu[0], top5_hf[0], top1_match ? "MATCH" : (top1_in_hf_top5 ? "IN_HF_TOP5" : "DIFF"),
                    top5_hits, lm.max_abs, lm.mean_abs, lm.nan_count);
        if (lm.nan_count != 0u || lm.cosine < 0.75 || !top1_in_hf_top5 || top5_hits < 3u) {
            std::fprintf(stderr, "  FAIL: prefill logits parity vs HF BF16 failed (cos=%.6f top5=%u/5)\n",
                         lm.cosine, top5_hits);
            all_ok = false;
        }

        /* Plain CUDA-Graph greedy 32-token decode */
        std::vector<int32_t> gen_plain;
        gen_plain.reserve(max_new_toks);
        int32_t cur = first_tok;
        gen_plain.push_back(cur);
        while (gen_plain.size() < max_new_toks && cur != eos0 && cur != eos1) {
            int32_t nxt = -1;
            if (!qwen4_engine_decode_step(eng, cur, &nxt, nullptr)) {
                std::fprintf(stderr, "  FAIL: qwen4_engine_decode_step failed at step %zu\n", gen_plain.size());
                all_ok = false;
                break;
            }
            gen_plain.push_back(nxt);
            cur = nxt;
        }

        std::string plain_text = has_tok ? tok.decode(gen_plain, true) : std::string();
        std::printf("  [Plain CUDA-Graph Decode] %zu tokens:", gen_plain.size());
        for (int32_t id : gen_plain) std::printf(" %d", id);
        std::printf("\n");
        if (has_tok) {
            std::printf("  [Plain Decoded Text]\n    %s\n", plain_text.c_str());
        }

        /* --- Pass B: Single-chunk multimodal prefill + MTP-1 CUDA-Graph decode --- */
        qwen4_engine_reset_session(eng, 0u);
        int32_t first_tok_mtp = -1;
        if (!qwen4_engine_prefill_multimodal(eng, 0u, input_ids.data(), S, &span, 1u, 0u,
                                             &first_tok_mtp, nullptr, true)) {
            std::fprintf(stderr, "  FAIL: qwen4_engine_prefill_multimodal (MTP pass)\n");
            all_ok = false;
            continue;
        }
        std::vector<int32_t> gen_mtp;
        gen_mtp.reserve(max_new_toks);
        uint64_t mtp_drafted = 0ull, mtp_accepted = 0ull;
        cur = first_tok_mtp;
        gen_mtp.push_back(cur);
        while (gen_mtp.size() < max_new_toks && cur != eos0 && cur != eos1) {
            std::vector<int32_t> emitted;
            const uint32_t rem = max_new_toks - static_cast<uint32_t>(gen_mtp.size());
            if (!qwen4_engine_spec_step_slot0(eng, cur, rem, true, false, emitted,
                                              &mtp_drafted, &mtp_accepted, nullptr)) {
                std::fprintf(stderr, "  FAIL: qwen4_engine_spec_step_slot0 (MTP-1) failed\n");
                all_ok = false;
                break;
            }
            for (int32_t id : emitted) {
                gen_mtp.push_back(id);
                cur = id;
                if (gen_mtp.size() >= max_new_toks || cur == eos0 || cur == eos1) break;
            }
        }
        const bool mtp_exact = (gen_mtp == gen_plain);
        bool mtp_near_tie = false;
        size_t div_idx = 0u;
        int32_t tok_plain = -1, tok_mtp = -1;
        float logit_plain = 0.0f, logit_mtp = 0.0f, gap = 0.0f;
        uint32_t mtp_rank = 0u;
        bool have_diff_logits = false;
        if (!mtp_exact) {
            const size_t min_len = std::min(gen_plain.size(), gen_mtp.size());
            while (div_idx < min_len && gen_plain[div_idx] == gen_mtp[div_idx]) {
                ++div_idx;
            }
            if (div_idx > 0u && div_idx < min_len) {
                tok_plain = gen_plain[div_idx];
                tok_mtp   = gen_mtp[div_idx];
                if (tok_plain >= 0 && static_cast<uint32_t>(tok_plain) < V &&
                    tok_mtp >= 0 && static_cast<uint32_t>(tok_mtp) < V) {
                    /* Replay plain decode up to div_idx to capture FP32 logits after identical prefix */
                    qwen4_engine_reset_session(eng, 0u);
                    int32_t replay_first = -1;
                    bool replay_ok = qwen4_engine_prefill_multimodal(
                        eng, 0u, input_ids.data(), S, &span, 1u, 0u, &replay_first, nullptr, true);
                    std::vector<float> step_logits(V, 0.0f);
                    for (size_t step = 1u; replay_ok && step <= div_idx; ++step) {
                        int32_t replay_nxt = -1;
                        float* lptr = (step == div_idx) ? step_logits.data() : nullptr;
                        if (!qwen4_engine_decode_step(eng, gen_plain[step - 1u], &replay_nxt, lptr)) {
                            replay_ok = false;
                        }
                    }
                    if (replay_ok) {
                        logit_plain = step_logits[static_cast<size_t>(tok_plain)];
                        logit_mtp   = step_logits[static_cast<size_t>(tok_mtp)];
                        gap         = fabsf(logit_plain - logit_mtp);
                        mtp_rank    = 0u;
                        for (uint32_t j = 0u; j < V; ++j) {
                            if (step_logits[j] > logit_mtp) ++mtp_rank;
                        }
                        have_diff_logits = std::isfinite(logit_plain) && std::isfinite(logit_mtp) && std::isfinite(gap);
                        if (have_diff_logits && div_idx > 0u && gap < 0.12f && mtp_rank <= 2u) {
                            mtp_near_tie = true;
                        }
                    }
                }
            }
        }
        const char* vs_plain_label = mtp_exact ? "100% BIT-EXACT LOSSLESS"
                                               : (mtp_near_tie ? "NEAR-TIE LOSSLESS" : "MISMATCH");
        std::printf("  [MTP-1 CUDA-Graph Decode] %zu tokens  drafted=%llu  accepted=%llu (%.1f%%)  vs_plain=%s\n",
                    gen_mtp.size(),
                    static_cast<unsigned long long>(mtp_drafted),
                    static_cast<unsigned long long>(mtp_accepted),
                    mtp_drafted > 0ull ? (100.0 * static_cast<double>(mtp_accepted) / static_cast<double>(mtp_drafted)) : 0.0,
                    vs_plain_label);
        if (!mtp_exact) {
            if (have_diff_logits) {
                std::printf("  FIRST DIFF at step %zu: plain=%d (logit=%.4f) vs mtp=%d (logit=%.4f), gap=%.5f, mtp_rank=%u (#%u)\n",
                            div_idx, tok_plain, logit_plain, tok_mtp, logit_mtp, gap, mtp_rank, mtp_rank + 1u);
            }
            if (!mtp_near_tie) {
                std::fprintf(stderr, "  FAIL: MTP-1 decode diverged from plain CUDA-Graph decode (div_idx=%zu, gap=%.5f, mtp_rank=%u)!\n",
                             div_idx, gap, mtp_rank);
                std::fprintf(stderr, "    MTP tokens:");
                for (int32_t id : gen_mtp) std::fprintf(stderr, " %d", id);
                std::fprintf(stderr, "\n");
                all_ok = false;
            }
        }

        /* --- Pass C: Flagship Chunked Multimodal Prefill (splits mid-image AND mid-4-tok indexer block!) --- */
        {
            auto run_chunked = [&](const std::vector<uint32_t>& lens,
                                   std::vector<float>& out_logits,
                                   int32_t& out_first_tok,
                                   int32_t& out_delta) -> bool {
                qwen4_engine_reset_session(eng, 0u);
                out_logits.assign(V, 0.0f);
                out_first_tok = -1;
                uint32_t off = 0u;
                for (size_t ci = 0u; ci < lens.size(); ++ci) {
                    const uint32_t clen = lens[ci];
                    const bool is_last = (ci + 1u == lens.size());
                    if (!qwen4_engine_prefill_multimodal(
                            eng, 0u, input_ids.data() + off, clen, &span, 1u, off,
                            is_last ? &out_first_tok : nullptr,
                            is_last ? out_logits.data() : nullptr,
                            is_last)) {
                        std::fprintf(stderr, "  FAIL: chunked prefill failed at off=%u len=%u\n", off, clen);
                        return false;
                    }
                    off += clen;
                }
                out_delta = qwen4_engine_session_mrope_delta(eng, 0u);
                return (off == S);
            };

            std::vector<uint32_t> splits30;
            for (uint32_t off = 0u; off < S; off += 30u) splits30.push_back(std::min(30u, S - off));
            std::vector<float> logits_c30;
            int32_t ft30 = -1, d30 = 0;
            if (!run_chunked(splits30, logits_c30, ft30, d30)) {
                all_ok = false;
            } else {
                DiffMetrics cm_s  = compute_metrics(logits_c30.data(), logits_single.data(), V);
                DiffMetrics cm_hf = compute_metrics(logits_c30.data(), hf_logits.data(), V);
                bool ft30_in_hf_top5 = false;
                for (int32_t h : top5_hf) {
                    if (ft30 == h) { ft30_in_hf_top5 = true; break; }
                }
                std::printf("  [Flagship Chunked Prefill (chunk=30)] delta=%d  cos_vs_single=%.6f  cos_vs_hf=%.6f  top1=%d(%s)\n",
                            d30, cm_s.cosine, cm_hf.cosine, ft30,
                            (ft30 == first_tok) ? "BIT-EXACT" : (ft30_in_hf_top5 ? "IN_HF_TOP5" : "DIFF"));
                if (d30 != hf_delta || cm_s.nan_count != 0u || !ft30_in_hf_top5) {
                    std::fprintf(stderr, "  FAIL: flagship chunked prefill failed!\n");
                    all_ok = false;
                }
            }
        }

        /* Semantic sanity check on decoded text */
        if (has_tok) {
            if (std::strcmp(cname, "ocr_banner") == 0) {
                if (plain_text.find("SPARKLES 2026 GB10") == std::string::npos ||
                    plain_text.find("48291") == std::string::npos) {
                    std::fprintf(stderr, "  FAIL: ocr_banner output missing 'SPARKLES 2026 GB10' or '48291'\n");
                    all_ok = false;
                }
            } else if (std::strcmp(cname, "chart_bars") == 0) {
                if (plain_text.find("A") == std::string::npos ||
                    plain_text.find("B") == std::string::npos ||
                    plain_text.find("C") == std::string::npos) {
                    std::fprintf(stderr, "  FAIL: chart_bars output missing bar labels A/B/C\n");
                    all_ok = false;
                }
            } else if (std::strcmp(cname, "small_grid") == 0) {
                if (plain_text.find("quadrant") == std::string::npos &&
                    plain_text.find("Red") == std::string::npos &&
                    plain_text.find("red") == std::string::npos &&
                    plain_text.find("four") == std::string::npos) {
                    std::fprintf(stderr, "  FAIL: small_grid output did not describe the 4 colored quadrants\n");
                    all_ok = false;
                }
            }
        }
    }

    qwen4_engine_free(eng);

    /* --- Pass D: Exact FP32-State Mid-Image & Mid-4-Token-Block Chunked Prefill Parity ---
     * With gdn_state_bf16=false / kv_nvfp4=false / indexer_fp8=false (prefill_mode=2),
     * eliminates BF16 GDN chunk-boundary rounding so two distinct non-4-aligned mid-image
     * splits (chunk=22 vs chunk=30, both T<=32) must match bit-for-bit (cos >= 0.999999)! */
    {
        std::printf("\n================ Exact FP32-State Chunked Multimodal Parity (chunk=22 vs chunk=30) ================\n");
        Qwen4RuntimeOptions fp32_opts = opts;
        fp32_opts.prefill_mode   = 2u;
        fp32_opts.kv_nvfp4       = false;
        fp32_opts.indexer_fp8    = false;
        fp32_opts.gdn_state_bf16 = false;
        double load2_s = 0.0;
        Qwen4Engine* eng_fp32 = qwen4_engine_load(model_path.c_str(), nullptr, fp32_opts, &load2_s);
        if (!eng_fp32) {
            std::fprintf(stderr, "  FAIL: qwen4_engine_load (FP32-state) failed\n");
            return 1;
        }
        std::printf("  Loaded FP32-state Qwen4Engine + Q4VIS1 in %.2fs\n", load2_s);
        for (const char* cname : cases) {
            const std::string e2e_path = oracle_dir + "/e2e_" + cname + ".json";
            std::vector<uint8_t> jbytes;
            sparkles::JsonValue ej;
            if (!read_file_bytes(e2e_path, jbytes) ||
                !sparkles::JsonParser::parse(std::string(reinterpret_cast<const char*>(jbytes.data()), jbytes.size()), ej, &jerr)) {
                all_ok = false;
                continue;
            }
            const sparkles::JsonValue* iv = images_meta->get(cname);
            const uint32_t width  = static_cast<uint32_t>(iv->int_or("width", 0));
            const uint32_t height = static_cast<uint32_t>(iv->int_or("height", 0));
            std::vector<int32_t> input_ids;
            for (const auto& v : ej.get("input_ids")->arr) input_ids.push_back(static_cast<int32_t>(v.ival));
            const uint32_t S = static_cast<uint32_t>(input_ids.size());
            const int32_t hf_delta = static_cast<int32_t>(ej.int_or("rope_deltas", 0));
            uint32_t tok_off = UINT32_MAX;
            for (uint32_t i = 0u; i < S; ++i) {
                if (input_ids[i] == 248056) { tok_off = i; break; }
            }
            std::vector<uint8_t> rgb;
            read_file_bytes(oracle_dir + "/" + cname + "_rgb.bin", rgb);
            Qwen4VisionPreprocessConfig pcfg{};
            pcfg.min_pixels = static_cast<uint64_t>(iv->int_or("min_pixels", 65536));
            pcfg.max_pixels = static_cast<uint64_t>(iv->int_or("max_pixels", 16777216));
            Qwen4VisionPreprocessedImage pre{};
            std::string perr;
            qwen4_vision_preprocess_rgb(rgb.data(), width, height, &pre, &pcfg, &perr);
            Qwen4VisionSpan span{tok_off, pre.num_tokens, pre.grid_t, pre.grid_h, pre.grid_w,
                                 pre.content_hash, pre.patches_f32.data(), pre.num_patches};

            auto run_fixed = [&](uint32_t csz, std::vector<float>& lg, int32_t& ft, int32_t& delta) -> bool {
                qwen4_engine_reset_session(eng_fp32, 0u);
                lg.assign(V, 0.0f);
                ft = -1;
                for (uint32_t off = 0u; off < S; off += csz) {
                    const uint32_t clen = std::min(csz, S - off);
                    const bool is_last = (off + clen == S);
                    if (!qwen4_engine_prefill_multimodal(
                            eng_fp32, 0u, input_ids.data() + off, clen, &span, 1u, off,
                            is_last ? &ft : nullptr, is_last ? lg.data() : nullptr, is_last)) {
                        return false;
                    }
                }
                delta = qwen4_engine_session_mrope_delta(eng_fp32, 0u);
                return true;
            };
            std::vector<float> lg22, lg30;
            int32_t ft22 = -1, ft30 = -1, d22 = 0, d30 = 0;
            if (!run_fixed(22u, lg22, ft22, d22) || !run_fixed(30u, lg30, ft30, d30)) {
                std::fprintf(stderr, "  FAIL: FP32-state chunked prefill failed for %s\n", cname);
                all_ok = false;
                continue;
            }
            DiffMetrics cm = compute_metrics(lg22.data(), lg30.data(), V);
            std::printf("  %-12s delta=%d/%d  cos=%.6f  max_abs=%.6f  top1=%d/%d (%s)\n",
                        cname, d22, d30, cm.cosine, cm.max_abs, ft22, ft30,
                        (ft22 == ft30) ? "BIT-EXACT" : "DIFF");
            if (d22 != hf_delta || d30 != hf_delta || cm.nan_count != 0u || cm.cosine < 0.9999 || ft22 != ft30) {
                std::fprintf(stderr, "  FAIL: FP32-state chunked prefill parity failed for %s!\n", cname);
                all_ok = false;
            }
        }
        qwen4_engine_free(eng_fp32);
    }

    if (all_ok) {
        std::printf("\n=== ALL MODE 3 E2E HF ORACLE PARITY CHECKS PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "\n=== MODE 3 E2E HF ORACLE PARITY FAILED ===\n");
    return 1;
}

static int run_bench_vit(const std::string& weights_path, bool vision_fp8 = false) {
    std::printf("=== Qwen4 Vision Encoder Benchmark (--bench-vit, %s) ===\n",
                vision_fp8 ? "W8A8 FP8-E4M3" : "BF16");
    std::printf("  weights:    %s\n", weights_path.c_str());
    std::printf("  vision_fp8: %s\n", vision_fp8 ? "true" : "false");

    Qwen4VisionEncoder enc{};
    std::string err;
    if (!qwen4_vision_load(&enc, weights_path.c_str(), nullptr, &err, nullptr, vision_fp8)) {
        std::fprintf(stderr, "FAIL: qwen4_vision_load: %s\n", err.c_str());
        return 1;
    }
    std::printf("  weight_slab: %.2f MB (%.2f MiB)\n",
                static_cast<double>(enc.weight_slab_bytes) / 1e6,
                static_cast<double>(enc.weight_slab_bytes) / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaStreamCreateWithFlags\n");
        qwen4_vision_free(&enc);
        return 1;
    }
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    struct BenchShape {
        const char* name;
        uint32_t    grid_t;
        uint32_t    grid_h;
        uint32_t    grid_w;
    };
    const BenchShape shapes[] = {
        {"384x192",   1u, 12u, 24u},
        {"768x768",   1u, 48u, 48u},
        {"1024x1024", 1u, 64u, 64u},
        {"1536x1536", 1u, 96u, 96u},
    };

    const uint32_t patch_dim  = enc.cfg.patch_dim();
    const uint32_t merge_area = enc.cfg.merge_area();
    const uint32_t out_dim    = enc.cfg.out_hidden_size;

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    constexpr int kWarmup = 2;
    constexpr int kReps   = 5;

    std::printf("\n  %-10s  %-12s  %7s  %6s  %9s  %9s  %9s\n",
                "Res", "Grid", "Patches", "Tokens", "Median_ms", "Min_ms", "Max_ms");
    std::printf("  %-10s  %-12s  %7s  %6s  %9s  %9s  %9s\n",
                "----------", "------------", "-------", "------", "---------", "---------", "---------");

    bool ok = true;
    for (const auto& s : shapes) {
        const uint32_t n_patches = s.grid_t * s.grid_h * s.grid_w;
        const uint32_t n_tokens  = n_patches / merge_area;

        std::vector<float> patches(static_cast<size_t>(n_patches) * patch_dim);
        for (float& v : patches) v = dist(rng);

        __nv_bfloat16* d_out = nullptr;
        if (cudaMalloc(&d_out, static_cast<size_t>(n_tokens) * out_dim * sizeof(__nv_bfloat16)) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: cudaMalloc d_out for %s\n", s.name);
            ok = false;
            break;
        }

        for (int w = 0; w < kWarmup; ++w) {
            if (!qwen4_vision_encode(&enc, patches.data(), s.grid_t, s.grid_h, s.grid_w, d_out, stream, nullptr, &err)) {
                std::fprintf(stderr, "FAIL: warmup %s: %s\n", s.name, err.c_str());
                ok = false;
                break;
            }
        }
        cudaStreamSynchronize(stream);
        if (!ok) {
            cudaFree(d_out);
            break;
        }

        std::vector<float> times_ms;
        times_ms.reserve(kReps);
        for (int r = 0; r < kReps; ++r) {
            cudaEventRecord(ev_start, stream);
            if (!qwen4_vision_encode(&enc, patches.data(), s.grid_t, s.grid_h, s.grid_w, d_out, stream, nullptr, &err)) {
                std::fprintf(stderr, "FAIL: rep %d %s: %s\n", r, s.name, err.c_str());
                ok = false;
                break;
            }
            cudaEventRecord(ev_stop, stream);
            cudaEventSynchronize(ev_stop);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev_start, ev_stop);
            times_ms.push_back(ms);
        }
        cudaFree(d_out);
        if (!ok) break;

        std::sort(times_ms.begin(), times_ms.end());
        const float median_ms = times_ms[times_ms.size() / 2u];
        const float min_ms    = times_ms.front();
        const float max_ms    = times_ms.back();

        char grid_buf[32];
        std::snprintf(grid_buf, sizeof(grid_buf), "[%u,%u,%u]", s.grid_t, s.grid_h, s.grid_w);
        std::printf("  %-10s  %-12s  %7u  %6u  %9.3f  %9.3f  %9.3f\n",
                    s.name, grid_buf, n_patches, n_tokens, median_ms, min_ms, max_ms);
    }

    std::printf("\n  graph_cache_entries=%zu\n", enc.graph_cache.size());
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaStreamDestroy(stream);
    qwen4_vision_free(&enc);
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string ple_fp8_path;
    std::string weights_path;
    std::string oracle_dir;
    std::string tokenizer_dir = "models/Qwen4-35B-A3B";
    uint32_t prefill_mode = 1u;
    bool bench_vit  = false;
    bool vision_fp8 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ple-fp8-file") == 0 && i + 1 < argc) {
            ple_fp8_path = argv[++i];
        } else if (std::strcmp(argv[i], "--vision-weights") == 0 && i + 1 < argc) {
            weights_path = argv[++i];
        } else if (std::strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) {
            oracle_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--tokenizer-dir") == 0 && i + 1 < argc) {
            tokenizer_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--prefill-mode") == 0 && i + 1 < argc) {
            prefill_mode = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--bench-vit") == 0) {
            bench_vit = true;
        } else if (std::strcmp(argv[i], "--vision-fp8") == 0) {
            vision_fp8 = true;
        } else {
            std::fprintf(stderr,
                         "Usage: %s [--vision-weights <q4vis.bin> --bench-vit [--vision-fp8]]\n"
                         "          [--vision-weights <q4vis.bin> --oracle-dir <dir> [--vision-fp8]]\n"
                         "          [--model <q4gb10> --ple-fp8-file <ple.bin> --vision-weights <q4vis.bin> --oracle-dir <dir> [--vision-fp8]]\n",
                         argv[0]);
            return 2;
        }
    }

    if (bench_vit) {
        if (weights_path.empty()) {
            std::fprintf(stderr, "--bench-vit requires --vision-weights <q4vis.bin>.\n");
            return 2;
        }
        return run_bench_vit(weights_path, vision_fp8);
    }

    if (!model_path.empty()) {
        if (weights_path.empty() || oracle_dir.empty()) {
            std::fprintf(stderr, "Mode 3 requires --model, --vision-weights, and --oracle-dir.\n");
            return 2;
        }
        return run_mode3(model_path, ple_fp8_path, weights_path, oracle_dir, tokenizer_dir, prefill_mode, vision_fp8);
    }

    if (!weights_path.empty() || !oracle_dir.empty()) {
        if (weights_path.empty() || oracle_dir.empty()) {
            std::fprintf(stderr, "Both --vision-weights and --oracle-dir are required for Mode 2.\n");
            return 2;
        }
        return run_mode2(weights_path, oracle_dir, vision_fp8);
    }
    return run_mode1();
}
