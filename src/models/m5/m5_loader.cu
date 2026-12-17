/*
 * Weight Loader, Lifecycle & Snapshot/Checkpoint Serialization for Mistral 5
 * (Nano & Flash — NemotronShortcut architecture).
 */

#include "m5_engine_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace sparkles::m5;

namespace {

constexpr uint32_t kCheckpointMagic   = 0x4D35434Bu; /* "M5CK" */
constexpr uint32_t kCheckpointVersion = 1u;

uint64_t fnv1a_update(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFull;
        h *= 1099511628211ull;
    }
    return h;
}

size_t kv_page_data_bytes(const M5ModelConfig& cfg, bool kv_fp8) {
    return (size_t)M5_KV_PAGE_TOKENS * cfg.head_dim * (kv_fp8 ? 1u : 2u);
}

size_t kv_page_scale_bytes(const M5ModelConfig& cfg, bool kv_fp8) {
    return kv_fp8 ? (size_t)M5_KV_PAGE_TOKENS * (cfg.head_dim / 32u) * sizeof(float) : 0u;
}

size_t kv_page_idx_bytes(const M5ModelConfig& cfg) {
    return (cfg.index_topk > 0u) ? (size_t)M5_KV_PAGE_TOKENS * cfg.index_head_dim * sizeof(__nv_bfloat16) : 0u;
}

/* Convert positive power-of-2 (or general positive) FP32 scale to OCP UE8M0 byte:
 *   ue8m0_to_f32(b) = 2^(b - 127) for b in [1..254], 2^-127 for b==0, 0.0f for b==255.
 * Exact bit-for-bit for Mistral-native `qscale_weight` (UE8M0 values stored as F32). */
uint8_t host_f32_to_ue8m0(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return 255u;
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t man = bits & 0x007FFFFFu;
    if (exp == 0u) return 0u;
    uint32_t e = exp + ((man >= 0x00400000u) ? 1u : 0u);
    if (e > 254u) e = 254u;
    return static_cast<uint8_t>(e);
}

bool read_mxfp8_scales_u8(const M5SafetensorsReader& r,
                          const StTensorInfo* s_info,
                          size_t elem_offset, size_t elem_count,
                          std::vector<uint8_t>& out) {
    if (!s_info || elem_offset + elem_count > s_info->numel()) return false;
    out.resize(elem_count);
    if (s_info->dtype == StDtype::U8) {
        std::memcpy(out.data(), r.data_ptr(s_info) + elem_offset, elem_count);
        return true;
    }
    std::vector<float> sf;
    if (!r.read_slice_as_f32(s_info, elem_offset, elem_count, sf)) return false;
    for (size_t i = 0u; i < elem_count; ++i) {
        out[i] = host_f32_to_ue8m0(sf[i]);
    }
    return true;
}

/* Classify an FP8 (F8_E4M3) scale tensor for a [rows, cols] matrix (or per-expert slice). */
bool classify_fp8_scale(const StTensorInfo* s_info, uint32_t rows, uint32_t cols,
                        uint32_t n_slices, M5WeightFormat& out_fmt) {
    if (!s_info || n_slices == 0u) return false;
    const size_t total = s_info->numel();
    if (total == 1u) {
        out_fmt = M5_WEIGHT_FP8_TENSOR;
        return true;
    }
    if (total % n_slices != 0u) return false;
    const size_t per = total / n_slices;
    const bool is_u8_mxfp8 = (s_info->dtype == StDtype::U8) &&
                             (cols % 32u == 0u) && per == (size_t)rows * (cols / 32u);
    const bool is_fp_mxfp8 = (cols >= 64u && (cols % 32u == 0u) &&
                              per == (size_t)rows * (cols / 32u));
    if (is_u8_mxfp8 || is_fp_mxfp8) {
        out_fmt = M5_WEIGHT_MXFP8;
        return true;
    }
    if (per == 1u) {
        out_fmt = M5_WEIGHT_FP8_TENSOR;
        return true;
    }
    if (per == (size_t)rows) {
        out_fmt = M5_WEIGHT_FP8_CHANNEL;
        return true;
    }
    const size_t b128 = (size_t)((rows + 127u) / 128u) * ((cols + 127u) / 128u);
    if (per == b128) {
        out_fmt = M5_WEIGHT_FP8_BLOCK128;
        return true;
    }
    return false;
}

const StTensorInfo* find_scale_tensor(const M5SafetensorsReader& r, const std::string& prefix) {
    static const char* kSuffixes[] = {
        ".weight_scale", ".qscale_weight", ".weight_scale_inv", "_scale", ".scale"
    };
    for (const char* suf : kSuffixes) {
        if (const StTensorInfo* t = r.find_lm(prefix + suf)) return t;
        if (const StTensorInfo* t = r.find_exact(prefix + suf)) return t;
    }
    return nullptr;
}

const StTensorInfo* find_scale2_tensor(const M5SafetensorsReader& r, const std::string& prefix) {
    static const char* kSuffixes[] = {
        ".weight_scale_2", "_scale_2", ".scale_2"
    };
    for (const char* suf : kSuffixes) {
        if (const StTensorInfo* t = r.find_lm(prefix + suf)) return t;
        if (const StTensorInfo* t = r.find_exact(prefix + suf)) return t;
    }
    return nullptr;
}

} /* anonymous namespace */

bool M5Engine::upload_f32(const M5SafetensorsReader& r,
                          const StTensorInfo* info,
                          const float*& dst_ptr) {
    if (!info) return false;
    std::vector<float> h;
    if (!r.read_as_f32(info, h)) return false;
    float* d = alloc_gpu<float>(h.size());
    if (!d) return false;
    if (cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    dst_ptr = d;
    return true;
}

bool M5Engine::upload_bf16(const M5SafetensorsReader& r,
                           const StTensorInfo* info,
                           const __nv_bfloat16*& dst_ptr) {
    if (!info) return false;
    std::vector<uint16_t> h;
    if (!r.read_as_bf16_u16(info, h)) return false;
    __nv_bfloat16* d = alloc_gpu<__nv_bfloat16>(h.size());
    if (!d) return false;
    if (cudaMemcpy(d, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    dst_ptr = d;
    return true;
}

bool M5Engine::load_linear(const M5SafetensorsReader& r,
                           const std::string& prefix,
                           uint32_t expected_rows, uint32_t expected_cols,
                           bool allow_nvfp4_quant,
                           M5LinearWeight& out) {
    const StTensorInfo* w_info = r.find_lm(prefix + ".weight");
    if (!w_info) w_info = r.find_exact(prefix + ".weight");
    if (!w_info) return false;

    const StTensorInfo* s_info  = find_scale_tensor(r, prefix);
    const StTensorInfo* s2_info = find_scale2_tensor(r, prefix);

    out = M5LinearWeight{};
    out.rows = expected_rows;
    out.cols = expected_cols;

    /* 1. Packed FP4 checkpoint (NVFP4 or MXFP4) */
    if (w_info->dtype == StDtype::U8 && s_info != nullptr &&
        w_info->nbytes == (size_t)expected_rows * (expected_cols / 2u)) {
        uint8_t* d_w = alloc_gpu<uint8_t>(w_info->nbytes);
        uint8_t* d_s = alloc_gpu<uint8_t>(s_info->nbytes);
        if (!d_w || !d_s) return false;
        if (cudaMemcpy(d_w, r.data_ptr(w_info), w_info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_s, r.data_ptr(s_info), s_info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        out.data  = d_w;
        out.scale = d_s;
        if (s2_info != nullptr || s_info->nbytes == (size_t)expected_rows * (expected_cols / 16u)) {
            out.format = M5_WEIGHT_NVFP4;
            if (s2_info != nullptr) {
                std::vector<float> s2;
                if (r.read_as_f32(s2_info, s2) && !s2.empty()) out.scale2 = s2[0];
            }
        } else {
            out.format = M5_WEIGHT_MXFP4;
        }
        return true;
    }

    /* 2. FP8 checkpoint: MXFP8 (UE8M0 block-32) or ModelOpt/vLLM FP8 (per-tensor / per-channel / block-128) */
    if (w_info->dtype == StDtype::F8_E4M3 &&
        w_info->nbytes == (size_t)expected_rows * expected_cols) {
        M5WeightFormat fp8_fmt = M5_WEIGHT_FP8_TENSOR;
        if (s_info != nullptr) {
            if (!classify_fp8_scale(s_info, expected_rows, expected_cols, 1u, fp8_fmt)) {
                return false;
            }
        }

        const bool want_nvfp4 = allow_nvfp4_quant && (expected_cols % 16u == 0u) &&
                                (opts.dense_mode == M5_DENSE_NVFP4);
        if (want_nvfp4) {
            uint8_t* d_e4 = nullptr;
            uint8_t* d_su = nullptr;
            float*   d_sf = nullptr;
            __nv_bfloat16* d_bf16 = nullptr;
            float*   d_s2 = nullptr;
            float s_tensor = 1.0f;
            bool ok = (cudaMalloc(&d_e4, w_info->nbytes) == cudaSuccess) &&
                      (cudaMalloc(&d_bf16, (size_t)expected_rows * expected_cols * sizeof(__nv_bfloat16)) == cudaSuccess) &&
                      (cudaMalloc(&d_s2, sizeof(float)) == cudaSuccess);
            if (ok) cudaMemcpy(d_e4, r.data_ptr(w_info), w_info->nbytes, cudaMemcpyHostToDevice);
            if (ok && fp8_fmt == M5_WEIGHT_MXFP8 && s_info) {
                std::vector<uint8_t> su_h;
                ok = read_mxfp8_scales_u8(r, s_info, 0u, s_info->numel(), su_h) &&
                     (cudaMalloc(&d_su, su_h.size()) == cudaSuccess);
                if (ok) cudaMemcpy(d_su, su_h.data(), su_h.size(), cudaMemcpyHostToDevice);
            } else if (ok && fp8_fmt == M5_WEIGHT_FP8_TENSOR && s_info) {
                std::vector<float> sf;
                if (r.read_as_f32(s_info, sf) && !sf.empty()) s_tensor = sf[0];
            } else if (ok && (fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128) && s_info) {
                std::vector<float> sf;
                ok = r.read_as_f32(s_info, sf) && (cudaMalloc(&d_sf, sf.size() * sizeof(float)) == cudaSuccess);
                if (ok) cudaMemcpy(d_sf, sf.data(), sf.size() * sizeof(float), cudaMemcpyHostToDevice);
            }

            uint8_t* d_pk = ok ? alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 2u)) : nullptr;
            uint8_t* d_sc = ok ? alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 16u)) : nullptr;
            ok = ok && d_pk && d_sc;
            float h_s2 = 1.0f;
            if (ok) {
                launch_dequant_fp8_to_bf16(d_e4, fp8_fmt, d_su, d_sf, s_tensor,
                                           d_bf16, expected_rows, expected_cols, false, stream);
                launch_quantize_bf16_to_nvfp4(d_bf16, d_pk, d_sc, d_s2, expected_rows, expected_cols, stream);
                cudaMemcpyAsync(&h_s2, d_s2, sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
            }
            if (d_e4) cudaFree(d_e4);
            if (d_su) cudaFree(d_su);
            if (d_sf) cudaFree(d_sf);
            if (d_bf16) cudaFree(d_bf16);
            if (d_s2) cudaFree(d_s2);
            if (!ok) return false;
            out.format = M5_WEIGHT_NVFP4;
            out.data   = d_pk;
            out.scale  = d_sc;
            out.scale2 = h_s2;
            return true;
        }

        uint8_t* d_w = alloc_gpu<uint8_t>(w_info->nbytes);
        if (!d_w) return false;
        if (cudaMemcpy(d_w, r.data_ptr(w_info), w_info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        out.format = fp8_fmt;
        out.data   = d_w;
        if (fp8_fmt == M5_WEIGHT_MXFP8 && s_info) {
            std::vector<uint8_t> su_h;
            if (!read_mxfp8_scales_u8(r, s_info, 0u, s_info->numel(), su_h)) return false;
            uint8_t* d_s = alloc_gpu<uint8_t>(su_h.size());
            if (!d_s) return false;
            if (cudaMemcpy(d_s, su_h.data(), su_h.size(), cudaMemcpyHostToDevice) != cudaSuccess) return false;
            out.scale = d_s;
        } else if (fp8_fmt == M5_WEIGHT_FP8_TENSOR) {
            out.scale2 = 1.0f;
            if (s_info) {
                std::vector<float> sf;
                if (r.read_as_f32(s_info, sf) && !sf.empty()) out.scale2 = sf[0];
            }
        } else if ((fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128) && s_info) {
            if (!upload_f32(r, s_info, out.scale_f32)) return false;
        }
        return true;
    }

    /* 3. BF16 / F32 / F16 checkpoint */
    std::vector<uint16_t> h_bf16;
    if (!r.read_as_bf16_u16(w_info, h_bf16) ||
        h_bf16.size() != (size_t)expected_rows * expected_cols) {
        return false;
    }

    if (allow_nvfp4_quant && (expected_cols % 16u == 0u) && opts.dense_mode == M5_DENSE_NVFP4) {
        __nv_bfloat16* d_tmp = nullptr;
        if (cudaMalloc(&d_tmp, h_bf16.size() * sizeof(uint16_t)) != cudaSuccess) return false;
        cudaMemcpy(d_tmp, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

        uint8_t* d_pk = alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 2u));
        uint8_t* d_sc = alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 16u));
        float*   d_s2 = nullptr;
        cudaMalloc(&d_s2, sizeof(float));
        if (!d_pk || !d_sc || !d_s2) {
            cudaFree(d_tmp);
            if (d_s2) cudaFree(d_s2);
            return false;
        }
        launch_quantize_bf16_to_nvfp4(d_tmp, d_pk, d_sc, d_s2, expected_rows, expected_cols, stream);
        float h_s2 = 1.0f;
        cudaMemcpyAsync(&h_s2, d_s2, sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        cudaFree(d_tmp);
        cudaFree(d_s2);

        out.format = M5_WEIGHT_NVFP4;
        out.data   = d_pk;
        out.scale  = d_sc;
        out.scale2 = h_s2;
        return true;
    }

    __nv_bfloat16* d_w = alloc_gpu<__nv_bfloat16>(h_bf16.size());
    if (!d_w) return false;
    if (cudaMemcpy(d_w, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    out.format = M5_WEIGHT_BF16;
    out.data   = d_w;
    return true;
}

bool M5Engine::load_experts(const M5SafetensorsReader& r,
                            const std::string& moe_prefix,
                            uint32_t n_exp, uint32_t latent_dim, uint32_t inter_dim,
                            M5ExpertWeights& out) {
    out = M5ExpertWeights{};
    out.n_experts  = n_exp;
    out.latent_dim = latent_dim;
    out.inter_dim  = inter_dim;

    const StTensorInfo* st_up   = r.find_lm(moe_prefix + ".experts.up_proj");
    if (!st_up) st_up = r.find_lm(moe_prefix + ".experts.up_proj.weight");
    const StTensorInfo* st_down = r.find_lm(moe_prefix + ".experts.down_proj");
    if (!st_down) st_down = r.find_lm(moe_prefix + ".experts.down_proj.weight");

    const StTensorInfo* pe0_hf  = (!st_up) ? r.find_lm(moe_prefix + ".experts.0.up_proj.weight") : nullptr;
    const StTensorInfo* pe0_mis = (!st_up && !pe0_hf) ? r.find_lm(moe_prefix + ".experts.0.w1.weight") : nullptr;
    const StTensorInfo* pe0_up  = pe0_hf ? pe0_hf : pe0_mis;
    const bool is_native_packed_fp4 =
        (st_up && st_down && st_up->dtype == StDtype::U8) ||
        (pe0_up && pe0_up->dtype == StDtype::U8 &&
         pe0_up->nbytes == (size_t)inter_dim * (latent_dim / 2u));

    const bool do_nvfp4_quant = !is_native_packed_fp4 && opts.quantize_experts_nvfp4 &&
                                (latent_dim % 16u == 0u) && (inter_dim % 16u == 0u);

    /* Reusable 1-expert GPU staging helper (< 16 MiB transient peak for Nano, < 42 MiB for Flash!) */
    const size_t exp_elems = (size_t)inter_dim * latent_dim;
    const size_t est_bytes = is_native_packed_fp4
        ? ((size_t)n_exp * (inter_dim * (latent_dim / 2u + latent_dim / 32u) +
                            latent_dim * (inter_dim / 2u + inter_dim / 32u)))
        : (do_nvfp4_quant
            ? ((size_t)n_exp * (inter_dim * (latent_dim / 2u + latent_dim / 16u) +
                                latent_dim * (inter_dim / 2u + inter_dim / 16u)) +
               2u * (size_t)n_exp * sizeof(float))
            : (2u * (size_t)n_exp * exp_elems * sizeof(__nv_bfloat16)));
    const int exp_dev = pick_expert_device(est_bytes);

    auto detect_transposed_3d = [](const StTensorInfo* info, uint32_t E, uint32_t out_d, uint32_t in_d) -> bool {
        if (!info || info->shape.size() != 3u || out_d == in_d) return false;
        return ((uint32_t)info->shape[0] == E &&
                (uint32_t)info->shape[1] == in_d &&
                (uint32_t)info->shape[2] == out_d);
    };
    auto detect_transposed_2d = [](const StTensorInfo* info, uint32_t out_d, uint32_t in_d) -> bool {
        if (!info || info->shape.size() != 2u || out_d == in_d) return false;
        return ((uint32_t)info->shape[0] == in_d && (uint32_t)info->shape[1] == out_d);
    };

    /* Stream ONE stacked projection [E, out_d, in_d] (or transposed [E, in_d, out_d]) into NVFP4
     * from BF16 / F16 / F32 / MXFP8 / FP8 (tensor/channel/block-128) with ~1-expert transient RAM! */
    auto stream_stacked_to_nvfp4 = [&](const StTensorInfo* w_info,
                                       const StTensorInfo* s_info,
                                       uint32_t E, uint32_t out_d, uint32_t in_d,
                                       bool transposed,
                                       const void*& dst_data,
                                       const uint8_t*& dst_scale,
                                       const float*& dst_scale2) -> bool {
        const uint32_t src_r = transposed ? in_d : out_d;
        const uint32_t src_c = transposed ? out_d : in_d;
        uint8_t* d_pk = alloc_gpu_on_device<uint8_t>((size_t)E * out_d * (in_d / 2u), exp_dev);
        uint8_t* d_sc = alloc_gpu_on_device<uint8_t>((size_t)E * out_d * (in_d / 16u), exp_dev);
        float*   d_s2 = alloc_gpu_on_device<float>(E, exp_dev);
        if (!d_pk || !d_sc || !d_s2) return false;

        __nv_bfloat16* d_bf16_a = nullptr;
        __nv_bfloat16* d_bf16_b = nullptr;
        uint8_t*       d_e4     = nullptr;
        uint8_t*       d_su     = nullptr;
        float*         d_sf     = nullptr;
        bool ok = (cudaMalloc(&d_bf16_a, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
        if (ok && transposed && w_info->dtype != StDtype::F8_E4M3) {
            ok = (cudaMalloc(&d_bf16_b, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
        }

        M5WeightFormat fp8_fmt = M5_WEIGHT_FP8_TENSOR;
        size_t s_per_exp = 0u;
        std::vector<float> all_sf;
        if (ok && w_info->dtype == StDtype::F8_E4M3) {
            ok = (cudaMalloc(&d_e4, exp_elems) == cudaSuccess);
            if (ok && s_info) {
                ok = classify_fp8_scale(s_info, src_r, src_c, E, fp8_fmt);
                if (ok && fp8_fmt == M5_WEIGHT_MXFP8) {
                    s_per_exp = (size_t)src_r * (src_c / 32u);
                    ok = (cudaMalloc(&d_su, s_per_exp) == cudaSuccess);
                } else if (ok) {
                    ok = r.read_as_f32(s_info, all_sf);
                    s_per_exp = (all_sf.size() == 1u) ? 1u : (all_sf.size() / E);
                    if (ok && (fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128)) {
                        ok = (cudaMalloc(&d_sf, s_per_exp * sizeof(float)) == cudaSuccess);
                    }
                }
            }
        }

        std::vector<uint16_t> h_slice;
        for (uint32_t e = 0u; e < E && ok; ++e) {
            if (w_info->dtype == StDtype::F8_E4M3) {
                cudaMemcpyAsync(d_e4, r.data_ptr(w_info) + (size_t)e * exp_elems, exp_elems,
                                cudaMemcpyHostToDevice, stream);
                float s_tensor = 1.0f;
                if (fp8_fmt == M5_WEIGHT_MXFP8 && s_info) {
                    std::vector<uint8_t> su_h;
                    if (!read_mxfp8_scales_u8(r, s_info, (size_t)e * s_per_exp, s_per_exp, su_h)) {
                        ok = false; break;
                    }
                    cudaMemcpy(d_su, su_h.data(), s_per_exp, cudaMemcpyHostToDevice);
                } else if (fp8_fmt == M5_WEIGHT_FP8_TENSOR && !all_sf.empty()) {
                    s_tensor = (all_sf.size() == 1u) ? all_sf[0] : all_sf[e];
                } else if ((fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128) && !all_sf.empty()) {
                    cudaMemcpyAsync(d_sf, all_sf.data() + (size_t)e * s_per_exp, s_per_exp * sizeof(float),
                                    cudaMemcpyHostToDevice, stream);
                }
                launch_dequant_fp8_to_bf16(d_e4, fp8_fmt, d_su, d_sf, s_tensor,
                                           d_bf16_a, src_r, src_c, transposed, stream);
            } else {
                if (!r.read_slice_as_bf16_u16(w_info, (size_t)e * exp_elems, exp_elems, h_slice)) {
                    ok = false; break;
                }
                if (transposed) {
                    cudaMemcpyAsync(d_bf16_b, h_slice.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                    launch_transpose_bf16(d_bf16_b, d_bf16_a, src_r, src_c, stream);
                } else {
                    cudaMemcpyAsync(d_bf16_a, h_slice.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                }
            }
            launch_quantize_bf16_to_nvfp4(
                d_bf16_a,
                d_pk + (size_t)e * out_d * (in_d / 2u),
                d_sc + (size_t)e * out_d * (in_d / 16u),
                d_s2 + e, out_d, in_d, stream);
            cudaStreamSynchronize(stream);
        }

        if (d_bf16_a) cudaFree(d_bf16_a);
        if (d_bf16_b) cudaFree(d_bf16_b);
        if (d_e4)     cudaFree(d_e4);
        if (d_su)     cudaFree(d_su);
        if (d_sf)     cudaFree(d_sf);
        if (!ok) return false;
        dst_data   = d_pk;
        dst_scale  = d_sc;
        dst_scale2 = d_s2;
        return true;
    };

    if (st_up && st_down) {
        const StTensorInfo* st_up_s    = find_scale_tensor(r, moe_prefix + ".experts.up_proj");
        const StTensorInfo* st_down_s  = find_scale_tensor(r, moe_prefix + ".experts.down_proj");
        const StTensorInfo* st_up_s2   = find_scale2_tensor(r, moe_prefix + ".experts.up_proj");
        const StTensorInfo* st_down_s2 = find_scale2_tensor(r, moe_prefix + ".experts.down_proj");

        const bool up_T   = detect_transposed_3d(st_up,   n_exp, inter_dim,  latent_dim);
        const bool down_T = detect_transposed_3d(st_down, n_exp, latent_dim, inter_dim);

        /* Case A: Pre-packed FP4 (NVFP4 / MXFP4) — keep native packed weights directly */
        if (st_up->dtype == StDtype::U8 && st_up_s && st_down_s) {
            uint8_t* d_u  = alloc_gpu_on_device<uint8_t>(st_up->nbytes, exp_dev);
            uint8_t* d_us = alloc_gpu_on_device<uint8_t>(st_up_s->nbytes, exp_dev);
            uint8_t* d_d  = alloc_gpu_on_device<uint8_t>(st_down->nbytes, exp_dev);
            uint8_t* d_ds = alloc_gpu_on_device<uint8_t>(st_down_s->nbytes, exp_dev);
            if (!d_u || !d_us || !d_d || !d_ds) return false;
            cudaMemcpy(d_u,  r.data_ptr(st_up),     st_up->nbytes,     cudaMemcpyDefault);
            cudaMemcpy(d_us, r.data_ptr(st_up_s),   st_up_s->nbytes,   cudaMemcpyDefault);
            cudaMemcpy(d_d,  r.data_ptr(st_down),   st_down->nbytes,   cudaMemcpyDefault);
            cudaMemcpy(d_ds, r.data_ptr(st_down_s), st_down_s->nbytes, cudaMemcpyDefault);

            out.up_data = d_u; out.up_scale = d_us;
            out.down_data = d_d; out.down_scale = d_ds;
            if (st_up_s2 || st_up_s->nbytes == (size_t)n_exp * inter_dim * (latent_dim / 16u)) {
                out.format = M5_WEIGHT_NVFP4;
                if (st_up_s2)   upload_f32(r, st_up_s2, out.up_scale2);
                if (st_down_s2) upload_f32(r, st_down_s2, out.down_scale2);
            } else {
                out.format = M5_WEIGHT_MXFP4;
            }
            expert_format = out.format;
            return true;
        }

        /* Case B: Streaming NVFP4 quantization from ANY BF16/F16/F32/MXFP8/FP8 (normal or transposed) */
        if (do_nvfp4_quant) {
            bool ok = stream_stacked_to_nvfp4(st_up, st_up_s, n_exp, inter_dim, latent_dim, up_T,
                                              out.up_data, out.up_scale, out.up_scale2) &&
                      stream_stacked_to_nvfp4(st_down, st_down_s, n_exp, latent_dim, inter_dim, down_T,
                                              out.down_data, out.down_scale, out.down_scale2);
            out.format = M5_WEIGHT_NVFP4;
            expert_format = M5_WEIGHT_NVFP4;
            return ok;
        }

        /* Case C: Native FP8 / MXFP8 stacked experts (when not transposed) */
        if (st_up->dtype == StDtype::F8_E4M3 && st_down->dtype == StDtype::F8_E4M3 && !up_T && !down_T) {
            M5WeightFormat u_fmt = M5_WEIGHT_FP8_TENSOR;
            M5WeightFormat d_fmt = M5_WEIGHT_FP8_TENSOR;
            if (st_up_s && !classify_fp8_scale(st_up_s, inter_dim, latent_dim, n_exp, u_fmt)) return false;
            if (st_down_s && !classify_fp8_scale(st_down_s, latent_dim, inter_dim, n_exp, d_fmt)) return false;
            if (u_fmt == d_fmt) {
                uint8_t* d_u = alloc_gpu<uint8_t>(st_up->nbytes);
                uint8_t* d_d = alloc_gpu<uint8_t>(st_down->nbytes);
                if (!d_u || !d_d) return false;
                cudaMemcpy(d_u, r.data_ptr(st_up),   st_up->nbytes,   cudaMemcpyHostToDevice);
                cudaMemcpy(d_d, r.data_ptr(st_down), st_down->nbytes, cudaMemcpyHostToDevice);
                out.format    = u_fmt;
                out.up_data   = d_u;
                out.down_data = d_d;
                if (u_fmt == M5_WEIGHT_MXFP8 && st_up_s && st_down_s) {
                    std::vector<uint8_t> us_h, ds_h;
                    if (!read_mxfp8_scales_u8(r, st_up_s, 0u, st_up_s->numel(), us_h) ||
                        !read_mxfp8_scales_u8(r, st_down_s, 0u, st_down_s->numel(), ds_h)) return false;
                    uint8_t* d_us = alloc_gpu_on_device<uint8_t>(us_h.size(), exp_dev);
                    uint8_t* d_ds = alloc_gpu_on_device<uint8_t>(ds_h.size(), exp_dev);
                    if (!d_us || !d_ds) return false;
                    cudaMemcpy(d_us, us_h.data(), us_h.size(), cudaMemcpyDefault);
                    cudaMemcpy(d_ds, ds_h.data(), ds_h.size(), cudaMemcpyDefault);
                    out.up_scale = d_us; out.down_scale = d_ds;
                } else if (u_fmt == M5_WEIGHT_FP8_TENSOR) {
                    auto upload_per_exp_scalar = [&](const StTensorInfo* si, const float*& dst) -> bool {
                        std::vector<float> v(n_exp, 1.0f);
                        if (si) {
                            std::vector<float> raw_s;
                            if (!r.read_as_f32(si, raw_s)) return false;
                            if (raw_s.size() == 1u) std::fill(v.begin(), v.end(), raw_s[0]);
                            else if (raw_s.size() == n_exp) v = std::move(raw_s);
                            else return false;
                        }
                        float* dp = alloc_gpu<float>(n_exp);
                        if (!dp) return false;
                        cudaMemcpy(dp, v.data(), n_exp * sizeof(float), cudaMemcpyHostToDevice);
                        dst = dp;
                        return true;
                    };
                    if (!upload_per_exp_scalar(st_up_s, out.up_scale2) ||
                        !upload_per_exp_scalar(st_down_s, out.down_scale2)) return false;
                } else if ((u_fmt == M5_WEIGHT_FP8_CHANNEL || u_fmt == M5_WEIGHT_FP8_BLOCK128) && st_up_s && st_down_s) {
                    if (!upload_f32(r, st_up_s, out.up_scale_f32) ||
                        !upload_f32(r, st_down_s, out.down_scale_f32)) return false;
                }
                expert_format = out.format;
                return true;
            }
        }

        /* Case D: Streaming BF16 upload (handles normal/transposed BF16/F16/F32 and transposed FP8 fallback) */
        auto stream_stacked_to_bf16 = [&](const StTensorInfo* w_info, const StTensorInfo* s_info,
                                          uint32_t E, uint32_t out_d, uint32_t in_d, bool transposed,
                                          const void*& dst_data) -> bool {
            const uint32_t src_r = transposed ? in_d : out_d;
            const uint32_t src_c = transposed ? out_d : in_d;
            __nv_bfloat16* d_all = alloc_gpu_on_device<__nv_bfloat16>((size_t)E * exp_elems, exp_dev);
            if (!d_all) return false;

            if (w_info->dtype == StDtype::BF16 && !transposed) {
                /* Zero-host-copy direct mmap -> GPU upload */
                cudaMemcpy(d_all, r.data_ptr(w_info), (size_t)E * exp_elems * 2u, cudaMemcpyDefault);
                dst_data = d_all;
                return true;
            }

            __nv_bfloat16* d_tmp = nullptr;
            uint8_t* d_e4 = nullptr;
            uint8_t* d_su = nullptr;
            float*   d_sf = nullptr;
            M5WeightFormat fp8_fmt = M5_WEIGHT_FP8_TENSOR;
            size_t s_per_exp = 0u;
            std::vector<float> all_sf;
            bool ok = true;
            if (w_info->dtype == StDtype::F8_E4M3) {
                ok = (cudaMalloc(&d_e4, exp_elems) == cudaSuccess);
                if (ok && s_info) {
                    ok = classify_fp8_scale(s_info, src_r, src_c, E, fp8_fmt);
                    if (ok && fp8_fmt == M5_WEIGHT_MXFP8) {
                        s_per_exp = (size_t)src_r * (src_c / 32u);
                        ok = (cudaMalloc(&d_su, s_per_exp) == cudaSuccess);
                    } else if (ok) {
                        ok = r.read_as_f32(s_info, all_sf);
                        s_per_exp = (all_sf.size() == 1u) ? 1u : (all_sf.size() / E);
                        if (ok && (fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128)) {
                            ok = (cudaMalloc(&d_sf, s_per_exp * sizeof(float)) == cudaSuccess);
                        }
                    }
                }
            } else if (transposed) {
                ok = (cudaMalloc(&d_tmp, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
            }

            std::vector<uint16_t> h_slice;
            for (uint32_t e = 0u; e < E && ok; ++e) {
                __nv_bfloat16* dst_e = d_all + (size_t)e * exp_elems;
                if (w_info->dtype == StDtype::F8_E4M3) {
                    cudaMemcpyAsync(d_e4, r.data_ptr(w_info) + (size_t)e * exp_elems, exp_elems,
                                    cudaMemcpyHostToDevice, stream);
                    float s_tensor = 1.0f;
                    if (fp8_fmt == M5_WEIGHT_MXFP8 && s_info) {
                        std::vector<uint8_t> su_h;
                        if (!read_mxfp8_scales_u8(r, s_info, (size_t)e * s_per_exp, s_per_exp, su_h)) {
                            ok = false; break;
                        }
                        cudaMemcpy(d_su, su_h.data(), s_per_exp, cudaMemcpyHostToDevice);
                    } else if (fp8_fmt == M5_WEIGHT_FP8_TENSOR && !all_sf.empty()) {
                        s_tensor = (all_sf.size() == 1u) ? all_sf[0] : all_sf[e];
                    } else if ((fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128) && !all_sf.empty()) {
                        cudaMemcpyAsync(d_sf, all_sf.data() + (size_t)e * s_per_exp, s_per_exp * sizeof(float),
                                        cudaMemcpyHostToDevice, stream);
                    }
                    launch_dequant_fp8_to_bf16(d_e4, fp8_fmt, d_su, d_sf, s_tensor,
                                               dst_e, src_r, src_c, transposed, stream);
                } else {
                    if (!r.read_slice_as_bf16_u16(w_info, (size_t)e * exp_elems, exp_elems, h_slice)) {
                        ok = false; break;
                    }
                    if (transposed) {
                        cudaMemcpyAsync(d_tmp, h_slice.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                        launch_transpose_bf16(d_tmp, dst_e, src_r, src_c, stream);
                    } else {
                        cudaMemcpyAsync(dst_e, h_slice.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                    }
                }
                cudaStreamSynchronize(stream);
            }
            if (d_tmp) cudaFree(d_tmp);
            if (d_e4)  cudaFree(d_e4);
            if (d_su)  cudaFree(d_su);
            if (d_sf)  cudaFree(d_sf);
            if (!ok) return false;
            dst_data = d_all;
            return true;
        };

        bool ok = stream_stacked_to_bf16(st_up, st_up_s, n_exp, inter_dim, latent_dim, up_T, out.up_data) &&
                  stream_stacked_to_bf16(st_down, st_down_s, n_exp, latent_dim, inter_dim, down_T, out.down_data);
        out.format = M5_WEIGHT_BF16;
        expert_format = M5_WEIGHT_BF16;
        return ok;
    }

    /* Per-expert layout fallback — streamed 1 expert at a time (< 16 MiB transient RAM!)
     * Supports BOTH HF (`experts.<e>.up_proj`/`down_proj`) AND Mistral-native (`experts.<e>.w1`/`w2`),
     * including native packed MXFP4/NVFP4 (`U8` weight + `U8` weight_scale). */
    const bool has_hf_exp  = (r.find_lm(moe_prefix + ".experts.0.up_proj.weight") != nullptr);
    const bool has_mis_exp = !has_hf_exp && (r.find_lm(moe_prefix + ".experts.0.w1.weight") != nullptr);
    if (!has_hf_exp && !has_mis_exp) return false;
    const char* up_sfx = has_mis_exp ? ".w1" : ".up_proj";
    const char* dn_sfx = has_mis_exp ? ".w2" : ".down_proj";

    /* Native zero-copy per-expert packed FP4 fast path (Mistral-native `PackMxfp4RoutedExperts`). */
    if (is_native_packed_fp4) {
        const std::string ep0 = moe_prefix + ".experts.0";
        const StTensorInfo* s0_up  = find_scale_tensor(r, ep0 + up_sfx);
        const StTensorInfo* s2_up0 = find_scale2_tensor(r, ep0 + up_sfx);
        if (!s0_up || s0_up->dtype != StDtype::U8) return false;
        const bool is_nvfp4 = (s2_up0 != nullptr) ||
                              (s0_up->nbytes == (size_t)inter_dim * (latent_dim / 16u));
        const uint32_t blk = is_nvfp4 ? 16u : 32u;
        const size_t up_w_bytes = (size_t)inter_dim  * (latent_dim / 2u);
        const size_t up_s_bytes = (size_t)inter_dim  * (latent_dim / blk);
        const size_t dn_w_bytes = (size_t)latent_dim * (inter_dim  / 2u);
        const size_t dn_s_bytes = (size_t)latent_dim * (inter_dim  / blk);

        uint8_t* d_up_pk = alloc_gpu_on_device<uint8_t>((size_t)n_exp * up_w_bytes, exp_dev);
        uint8_t* d_up_sc = alloc_gpu_on_device<uint8_t>((size_t)n_exp * up_s_bytes, exp_dev);
        uint8_t* d_dn_pk = alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_w_bytes, exp_dev);
        uint8_t* d_dn_sc = alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_s_bytes, exp_dev);
        if (!d_up_pk || !d_up_sc || !d_dn_pk || !d_dn_sc) return false;

        std::vector<float> h_up_s2, h_dn_s2;
        if (is_nvfp4) {
            h_up_s2.assign(n_exp, 1.0f);
            h_dn_s2.assign(n_exp, 1.0f);
        }

        for (uint32_t e = 0u; e < n_exp; ++e) {
            const std::string ep = moe_prefix + ".experts." + std::to_string(e);
            const StTensorInfo* uw = r.find_lm(ep + up_sfx + ".weight");
            const StTensorInfo* us = find_scale_tensor(r, ep + up_sfx);
            const StTensorInfo* dw = r.find_lm(ep + dn_sfx + ".weight");
            const StTensorInfo* ds = find_scale_tensor(r, ep + dn_sfx);
            if (!uw || !us || !dw || !ds ||
                uw->dtype != StDtype::U8 || us->dtype != StDtype::U8 ||
                dw->dtype != StDtype::U8 || ds->dtype != StDtype::U8 ||
                uw->nbytes != up_w_bytes || us->nbytes != up_s_bytes ||
                dw->nbytes != dn_w_bytes || ds->nbytes != dn_s_bytes) {
                cudaStreamSynchronize(stream);
                return false;
            }
            cudaMemcpyAsync(d_up_pk + (size_t)e * up_w_bytes, r.data_ptr(uw), up_w_bytes, cudaMemcpyDefault, stream);
            cudaMemcpyAsync(d_up_sc + (size_t)e * up_s_bytes, r.data_ptr(us), up_s_bytes, cudaMemcpyDefault, stream);
            cudaMemcpyAsync(d_dn_pk + (size_t)e * dn_w_bytes, r.data_ptr(dw), dn_w_bytes, cudaMemcpyDefault, stream);
            cudaMemcpyAsync(d_dn_sc + (size_t)e * dn_s_bytes, r.data_ptr(ds), dn_s_bytes, cudaMemcpyDefault, stream);
            if (is_nvfp4) {
                std::vector<float> tmp;
                if (const StTensorInfo* s2 = find_scale2_tensor(r, ep + up_sfx)) {
                    if (r.read_as_f32(s2, tmp) && !tmp.empty()) h_up_s2[e] = tmp[0];
                }
                if (const StTensorInfo* s2 = find_scale2_tensor(r, ep + dn_sfx)) {
                    if (r.read_as_f32(s2, tmp) && !tmp.empty()) h_dn_s2[e] = tmp[0];
                }
            }
            if ((e & 63u) == 63u || e + 1u == n_exp) {
                cudaStreamSynchronize(stream);
            }
        }

        out.format    = is_nvfp4 ? M5_WEIGHT_NVFP4 : M5_WEIGHT_MXFP4;
        out.up_data   = d_up_pk;
        out.up_scale  = d_up_sc;
        out.down_data = d_dn_pk;
        out.down_scale = d_dn_sc;
        if (is_nvfp4) {
            float* d_us2 = alloc_gpu_on_device<float>(n_exp, exp_dev);
            float* d_ds2 = alloc_gpu_on_device<float>(n_exp, exp_dev);
            if (!d_us2 || !d_ds2) return false;
            cudaMemcpy(d_us2, h_up_s2.data(), n_exp * sizeof(float), cudaMemcpyDefault);
            cudaMemcpy(d_ds2, h_dn_s2.data(), n_exp * sizeof(float), cudaMemcpyDefault);
            out.up_scale2   = d_us2;
            out.down_scale2 = d_ds2;
        }
        expert_format = out.format;
        return true;
    }

    uint8_t*       d_up_pk = nullptr;
    uint8_t*       d_up_sc = nullptr;
    float*         d_up_s2 = nullptr;
    uint8_t*       d_dn_pk = nullptr;
    uint8_t*       d_dn_sc = nullptr;
    float*         d_dn_s2 = nullptr;
    __nv_bfloat16* d_up_bf = nullptr;
    __nv_bfloat16* d_dn_bf = nullptr;

    if (do_nvfp4_quant) {
        d_up_pk = alloc_gpu_on_device<uint8_t>((size_t)n_exp * inter_dim * (latent_dim / 2u), exp_dev);
        d_up_sc = alloc_gpu_on_device<uint8_t>((size_t)n_exp * inter_dim * (latent_dim / 16u), exp_dev);
        d_up_s2 = alloc_gpu_on_device<float>(n_exp, exp_dev);
        d_dn_pk = alloc_gpu_on_device<uint8_t>((size_t)n_exp * latent_dim * (inter_dim / 2u), exp_dev);
        d_dn_sc = alloc_gpu_on_device<uint8_t>((size_t)n_exp * latent_dim * (inter_dim / 16u), exp_dev);
        d_dn_s2 = alloc_gpu_on_device<float>(n_exp, exp_dev);
        if (!d_up_pk || !d_up_sc || !d_up_s2 || !d_dn_pk || !d_dn_sc || !d_dn_s2) return false;
    } else {
        d_up_bf = alloc_gpu_on_device<__nv_bfloat16>((size_t)n_exp * exp_elems, exp_dev);
        d_dn_bf = alloc_gpu_on_device<__nv_bfloat16>((size_t)n_exp * exp_elems, exp_dev);
        if (!d_up_bf || !d_dn_bf) return false;
    }

    __nv_bfloat16* d_stage_a = nullptr;
    __nv_bfloat16* d_stage_b = nullptr;
    uint8_t*       d_e4      = nullptr;
    uint8_t*       d_su      = nullptr;
    float*         d_sf      = nullptr;
    size_t         d_su_cap  = 0u;
    size_t         d_sf_cap  = 0u;
    bool ok = (cudaMalloc(&d_stage_a, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess) &&
              (cudaMalloc(&d_stage_b, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess);

    auto load_one_expert_bf16 = [&](const std::string& pfx, uint32_t out_d, uint32_t in_d,
                                    __nv_bfloat16* dst_gpu) -> bool {
        const StTensorInfo* wi = r.find_lm(pfx + ".weight");
        if (!wi || wi->numel() != exp_elems) return false;
        const bool T = detect_transposed_2d(wi, out_d, in_d);
        const uint32_t src_r = T ? in_d : out_d;
        const uint32_t src_c = T ? out_d : in_d;
        if (wi->dtype == StDtype::F8_E4M3) {
            if (!d_e4 && cudaMalloc(&d_e4, exp_elems) != cudaSuccess) return false;
            cudaMemcpyAsync(d_e4, r.data_ptr(wi), exp_elems, cudaMemcpyHostToDevice, stream);
            const StTensorInfo* si = find_scale_tensor(r, pfx);
            M5WeightFormat fmt = M5_WEIGHT_FP8_TENSOR;
            float s_tensor = 1.0f;
            if (si) {
                if (!classify_fp8_scale(si, src_r, src_c, 1u, fmt)) return false;
                if (fmt == M5_WEIGHT_MXFP8) {
                    std::vector<uint8_t> su_h;
                    if (!read_mxfp8_scales_u8(r, si, 0u, si->numel(), su_h)) return false;
                    if (su_h.size() > d_su_cap) {
                        if (d_su) cudaFree(d_su);
                        if (cudaMalloc(&d_su, su_h.size()) != cudaSuccess) return false;
                        d_su_cap = su_h.size();
                    }
                    cudaMemcpy(d_su, su_h.data(), su_h.size(), cudaMemcpyHostToDevice);
                } else {
                    std::vector<float> sf;
                    if (!r.read_as_f32(si, sf) || sf.empty()) return false;
                    if (fmt == M5_WEIGHT_FP8_TENSOR) {
                        s_tensor = sf[0];
                    } else {
                        const size_t sb = sf.size() * sizeof(float);
                        if (sb > d_sf_cap) {
                            if (d_sf) cudaFree(d_sf);
                            if (cudaMalloc(&d_sf, sb) != cudaSuccess) return false;
                            d_sf_cap = sb;
                        }
                        cudaMemcpyAsync(d_sf, sf.data(), sb, cudaMemcpyHostToDevice, stream);
                    }
                }
            }
            launch_dequant_fp8_to_bf16(d_e4, fmt, d_su, d_sf, s_tensor, dst_gpu, src_r, src_c, T, stream);
            return true;
        }
        if (wi->dtype == StDtype::BF16) {
            /* Zero-host-copy direct mmap -> GPU staging */
            if (T) {
                cudaMemcpyAsync(d_stage_b, r.data_ptr(wi), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                launch_transpose_bf16(d_stage_b, dst_gpu, src_r, src_c, stream);
            } else {
                cudaMemcpyAsync(dst_gpu, r.data_ptr(wi), exp_elems * 2u, cudaMemcpyDefault, stream);
            }
            return true;
        }
        std::vector<uint16_t> h_bf;
        if (!r.read_as_bf16_u16(wi, h_bf) || h_bf.size() != exp_elems) return false;
        if (T) {
            cudaMemcpyAsync(d_stage_b, h_bf.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
            launch_transpose_bf16(d_stage_b, dst_gpu, src_r, src_c, stream);
        } else {
            cudaMemcpyAsync(dst_gpu, h_bf.data(), exp_elems * 2u, cudaMemcpyDefault, stream);
        }
        return true;
    };

    for (uint32_t e = 0u; e < n_exp && ok; ++e) {
        const std::string ep = moe_prefix + ".experts." + std::to_string(e);
        if (do_nvfp4_quant) {
            ok = load_one_expert_bf16(ep + up_sfx, inter_dim, latent_dim, d_stage_a);
            if (ok) {
                launch_quantize_bf16_to_nvfp4(
                    d_stage_a, d_up_pk + (size_t)e * inter_dim * (latent_dim / 2u),
                    d_up_sc + (size_t)e * inter_dim * (latent_dim / 16u), d_up_s2 + e,
                    inter_dim, latent_dim, stream);
                ok = load_one_expert_bf16(ep + dn_sfx, latent_dim, inter_dim, d_stage_a);
            }
            if (ok) {
                launch_quantize_bf16_to_nvfp4(
                    d_stage_a, d_dn_pk + (size_t)e * latent_dim * (inter_dim / 2u),
                    d_dn_sc + (size_t)e * latent_dim * (inter_dim / 16u), d_dn_s2 + e,
                    latent_dim, inter_dim, stream);
            }
        } else {
            ok = load_one_expert_bf16(ep + up_sfx, inter_dim,  latent_dim, d_up_bf + (size_t)e * exp_elems) &&
                 load_one_expert_bf16(ep + dn_sfx, latent_dim, inter_dim,  d_dn_bf + (size_t)e * exp_elems);
        }
        if ((e & 31u) == 31u || e + 1u == n_exp) {
            cudaStreamSynchronize(stream);
        }
    }

    if (d_stage_a) cudaFree(d_stage_a);
    if (d_stage_b) cudaFree(d_stage_b);
    if (d_e4)      cudaFree(d_e4);
    if (d_su)      cudaFree(d_su);
    if (d_sf)      cudaFree(d_sf);
    if (!ok) return false;

    if (do_nvfp4_quant) {
        out.format = M5_WEIGHT_NVFP4;
        out.up_data = d_up_pk; out.up_scale = d_up_sc; out.up_scale2 = d_up_s2;
        out.down_data = d_dn_pk; out.down_scale = d_dn_sc; out.down_scale2 = d_dn_s2;
        expert_format = M5_WEIGHT_NVFP4;
    } else {
        out.format = M5_WEIGHT_BF16;
        out.up_data = d_up_bf; out.down_data = d_dn_bf;
        expert_format = M5_WEIGHT_BF16;
    }
    return true;
}

M5Engine* m5_engine_create(const char* model_dir,
                           const M5RuntimeOptions* opts_in,
                           double* out_load_s) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!model_dir || !model_dir[0]) return nullptr;

    M5Engine* eng = new M5Engine();
    eng->model_dir = model_dir;
    if (opts_in) eng->opts = *opts_in;

    std::string err;
    if (!m5_load_config_json(eng->model_dir, eng->cfg, err)) {
        std::fprintf(stderr, "[m5_engine] config error: %s\n", err.c_str());
        delete eng;
        return nullptr;
    }
    if (eng->opts.disable_sdsa) eng->cfg.index_topk = 0u;
    eng->kv_fp8 = eng->opts.kv_fp8;

    const cudaError_t st_err = cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking);
    if (st_err != cudaSuccess) {
        std::fprintf(stderr, "[m5_engine] cudaStreamCreate failed: %s\n", cudaGetErrorString(st_err));
        delete eng;
        return nullptr;
    }

    /* Probe NVLink P2P peer GPUs (enables 2x B200 expert sharding for 422B M5 Flash). */
    eng->peer_gpus.push_back(0);
    int num_gpus = 0;
    if (cudaGetDeviceCount(&num_gpus) == cudaSuccess && num_gpus > 1) {
        for (int d = 1; d < num_gpus; ++d) {
            int can0d = 0, cand0 = 0;
            if (cudaDeviceCanAccessPeer(&can0d, 0, d) == cudaSuccess && can0d &&
                cudaDeviceCanAccessPeer(&cand0, d, 0) == cudaSuccess && cand0) {
                cudaSetDevice(0);
                const cudaError_t e0 = cudaDeviceEnablePeerAccess(d, 0);
                if (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                    cudaSetDevice(d);
                    const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                    if (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled) {
                        cudaGetLastError();
                        eng->peer_gpus.push_back(d);
                    }
                }
            }
        }
        cudaSetDevice(0);
    }

    M5SafetensorsReader reader;
    if (!reader.open(eng->model_dir, err)) {
        std::fprintf(stderr, "[m5_engine] safetensors error: %s\n", err.c_str());
        m5_engine_free(eng);
        return nullptr;
    }

    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;

    if (!eng->upload_bf16(reader, reader.find_lm("embed_tokens.weight"), eng->embed_tokens)) {
        std::fprintf(stderr, "[m5_engine] failed loading embed_tokens.weight (cuda=%s)\n", cudaGetErrorString(cudaGetLastError()));
        m5_engine_free(eng); return nullptr;
    }
    if (const StTensorInfo* ro = reader.find_lm("residual_readout.logit")) {
        eng->upload_f32(reader, ro, eng->residual_readout_logit);
    } else {
        std::vector<float> z(R, 0.0f);
        float* d = eng->alloc_gpu<float>(R);
        cudaMemcpy(d, z.data(), R * sizeof(float), cudaMemcpyHostToDevice);
        eng->residual_readout_logit = d;
    }
    if (!eng->upload_bf16(reader, reader.find_lm("norm.weight"), eng->final_norm_w)) {
        std::fprintf(stderr, "[m5_engine] failed loading norm.weight\n");
        m5_engine_free(eng); return nullptr;
    }
    if (c.tie_word_embeddings || !reader.find_lm("lm_head.weight")) {
        eng->lm_head.format = M5_WEIGHT_BF16;
        eng->lm_head.rows = c.vocab_size; eng->lm_head.cols = H;
        eng->lm_head.data = eng->embed_tokens;
    } else if (!eng->load_linear(reader, "lm_head", c.vocab_size, H, false, eng->lm_head)) {
        std::fprintf(stderr, "[m5_engine] failed loading lm_head.weight\n");
        m5_engine_free(eng); return nullptr;
    }

    /* Helper: upload a host BF16 matrix into M5LinearWeight (with optional NVFP4 quantization). */
    auto upload_packed_linear = [&](const std::vector<uint16_t>& h_bf16,
                                    uint32_t rows, uint32_t cols,
                                    bool allow_nvfp4, M5LinearWeight& out) -> bool {
        out = M5LinearWeight{};
        out.rows = rows; out.cols = cols;
        if (h_bf16.size() != (size_t)rows * cols) return false;
        if (allow_nvfp4 && (cols % 16u == 0u) && eng->opts.dense_mode == M5_DENSE_NVFP4) {
            __nv_bfloat16* d_tmp = nullptr;
            if (cudaMalloc(&d_tmp, h_bf16.size() * sizeof(uint16_t)) != cudaSuccess) return false;
            cudaMemcpy(d_tmp, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
            uint8_t* d_pk = eng->alloc_gpu<uint8_t>((size_t)rows * (cols / 2u));
            uint8_t* d_sc = eng->alloc_gpu<uint8_t>((size_t)rows * (cols / 16u));
            float*   d_s2 = nullptr;
            cudaMalloc(&d_s2, sizeof(float));
            if (!d_pk || !d_sc || !d_s2) {
                cudaFree(d_tmp);
                if (d_s2) cudaFree(d_s2);
                return false;
            }
            launch_quantize_bf16_to_nvfp4(d_tmp, d_pk, d_sc, d_s2, rows, cols, eng->stream);
            float h_s2 = 1.0f;
            cudaMemcpyAsync(&h_s2, d_s2, sizeof(float), cudaMemcpyDeviceToHost, eng->stream);
            cudaStreamSynchronize(eng->stream);
            cudaFree(d_tmp);
            cudaFree(d_s2);
            out.format = M5_WEIGHT_NVFP4;
            out.data   = d_pk;
            out.scale  = d_sc;
            out.scale2 = h_s2;
            return true;
        }
        __nv_bfloat16* d_w = eng->alloc_gpu<__nv_bfloat16>(h_bf16.size());
        if (!d_w) return false;
        if (cudaMemcpy(d_w, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        out.format = M5_WEIGHT_BF16;
        out.data   = d_w;
        return true;
    };

    eng->layers.resize(c.num_hidden_layers);
    uint32_t next_attn = 0u, next_gdp = 0u, next_moe = 0u;

    /* Detect Megatron unmerged layer numbering (layers.0..70 for 44 merged blocks) vs dense 0..N-1. */
    bool use_ckpt_ids = false;
    if (!c.layer_ckpt_ids.empty() && c.layer_ckpt_ids.back() >= c.num_hidden_layers) {
        const std::string last_lp = "layers." + std::to_string(c.layer_ckpt_ids.back());
        use_ckpt_ids = (reader.find_lm(last_lp + ".attention_norm.weight") != nullptr ||
                        reader.find_lm(last_lp + ".ffn_norm.weight") != nullptr ||
                        reader.find_lm(last_lp + ".input_layernorm.weight") != nullptr);
    }

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        M5LayerWeights& lw = eng->layers[l];
        lw.type = c.layer_types[l];
        const uint32_t ckpt_id = (use_ckpt_ids && l < c.layer_ckpt_ids.size()) ? c.layer_ckpt_ids[l] : l;
        const std::string lp = "layers." + std::to_string(ckpt_id);
        const bool is_mlp = (lw.type == M5_LAYER_MLP);

        auto upload_or_zero_r = [&](const char* sfx1, const char* sfx2, const float*& dst) {
            const StTensorInfo* t = reader.find_lm(lp + "." + sfx1);
            if (!t && sfx2) t = reader.find_lm(lp + "." + sfx2);
            if (t) {
                eng->upload_f32(reader, t, dst);
            } else {
                std::vector<float> z(R, 0.0f);
                float* d = eng->alloc_gpu<float>(R);
                cudaMemcpy(d, z.data(), R * sizeof(float), cudaMemcpyHostToDevice);
                dst = d;
            }
        };
        upload_or_zero_r("residual_connection.read_logit",
                         is_mlp ? "ffn_connection.reader.read_logit" : "attention_connection.reader.read_logit",
                         lw.read_logit);
        upload_or_zero_r("residual_connection.write_logit",
                         is_mlp ? "ffn_connection.writer.write_logit" : "attention_connection.writer.write_logit",
                         lw.write_logit);
        const StTensorInfo* rt = reader.find_lm(lp + ".residual_connection.retention_logit");
        if (!rt) rt = reader.find_lm(lp + (is_mlp ? ".ffn_connection.writer.discount.retention_logit"
                                                  : ".attention_connection.writer.discount.retention_logit"));
        if (rt) eng->upload_f32(reader, rt, lw.retention_logit);

        const StTensorInfo* ln_t = reader.find_lm(lp + ".input_layernorm.weight");
        if (!ln_t) ln_t = reader.find_lm(lp + (is_mlp ? ".ffn_norm.weight" : ".attention_norm.weight"));
        if (!ln_t) ln_t = reader.find_lm(lp + ".norm.weight");
        if (!eng->upload_bf16(reader, ln_t, lw.input_ln_w)) {
            std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) missing input_layernorm\n", l, ckpt_id);
            m5_engine_free(eng); return nullptr;
        }

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            lw.gdp_idx = next_gdp++;
            const std::string ap = lp + ".attention";
            if (reader.find_lm(ap + ".wo_gate.weight")) {
                /* Mistral-native separate GDP projections — pack into kernel householder-major layout:
                 *   [wo_gate, permute_hu(wv), permute_hu(wk), wq, permute_hu(w_beta), w_decay]
                 * where Mistral stores wv/wk/w_beta/v_conv1d/k_conv1d as head-major [h, u, d]. */
                const uint32_t n_h   = c.gdp_num_heads;
                const uint32_t n_hh  = c.gdp_num_householder;
                const uint32_t dv    = c.gdp_head_dim;
                const uint32_t dk    = c.gdp_key_head_dim;
                const uint32_t v_dim = c.gdp_value_dim();
                const uint32_t k_dim = c.gdp_key_dim();
                const uint32_t conv_k = c.gdp_conv_kernel;
                const uint32_t in_dim = c.gdp_in_proj_dim();
                const uint32_t c_dim  = c.gdp_conv_dim();

                std::vector<uint16_t> t_gate, t_v, t_k, t_q, t_beta, t_dec;
                std::vector<uint16_t> c_v, c_k, c_q;
                if (!reader.read_as_bf16_u16(reader.find_lm(ap + ".wo_gate.weight"), t_gate) ||
                    !reader.read_as_bf16_u16(reader.find_lm(ap + ".wv.weight"), t_v) ||
                    !reader.read_as_bf16_u16(reader.find_lm(ap + ".wk.weight"), t_k) ||
                    !reader.read_as_bf16_u16(reader.find_lm(ap + ".wq.weight"), t_q) ||
                    !reader.read_as_bf16_u16(reader.find_lm(ap + ".w_beta.weight"), t_beta) ||
                    !reader.read_as_bf16_u16(reader.find_lm(ap + ".w_decay.weight"), t_dec) ||
                    !reader.read_as_bf16_u16(reader.find_lm(ap + ".v_conv1d.weight"), c_v) ||
                    !reader.read_as_bf16_u16(reader.find_lm(ap + ".k_conv1d.weight"), c_k) ||
                    !reader.read_as_bf16_u16(reader.find_lm(ap + ".q_conv1d.weight"), c_q)) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed reading Mistral GDP weights\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }

                std::vector<uint16_t> packed_in((size_t)in_dim * H);
                size_t row_off = 0u;
                auto copy_rows = [&](const std::vector<uint16_t>& src, uint32_t nrows) {
                    std::memcpy(packed_in.data() + row_off * H, src.data(), (size_t)nrows * H * sizeof(uint16_t));
                    row_off += nrows;
                };
                auto permute_hu_rows = [&](const std::vector<uint16_t>& src, uint32_t d_per_hu) {
                    for (uint32_t u = 0u; u < n_hh; ++u) {
                        for (uint32_t h = 0u; h < n_h; ++h) {
                            const size_t src_row = (size_t)(h * n_hh + u) * d_per_hu;
                            const size_t dst_row = row_off + (size_t)(u * n_h + h) * d_per_hu;
                            std::memcpy(packed_in.data() + dst_row * H,
                                        src.data() + src_row * H,
                                        (size_t)d_per_hu * H * sizeof(uint16_t));
                        }
                    }
                    row_off += (size_t)n_hh * n_h * d_per_hu;
                };
                copy_rows(t_gate, v_dim);
                permute_hu_rows(t_v, dv);
                permute_hu_rows(t_k, dk);
                copy_rows(t_q, k_dim);
                permute_hu_rows(t_beta, 1u);
                copy_rows(t_dec, n_h);

                std::vector<uint16_t> packed_conv((size_t)c_dim * conv_k);
                size_t conv_off = 0u;
                auto permute_hu_conv = [&](const std::vector<uint16_t>& src, uint32_t d_per_hu) {
                    for (uint32_t u = 0u; u < n_hh; ++u) {
                        for (uint32_t h = 0u; h < n_h; ++h) {
                            const size_t src_ch = (size_t)(h * n_hh + u) * d_per_hu;
                            const size_t dst_ch = conv_off + (size_t)(u * n_h + h) * d_per_hu;
                            std::memcpy(packed_conv.data() + dst_ch * conv_k,
                                        src.data() + src_ch * conv_k,
                                        (size_t)d_per_hu * conv_k * sizeof(uint16_t));
                        }
                    }
                    conv_off += (size_t)n_hh * n_h * d_per_hu;
                };
                permute_hu_conv(c_v, dv);
                permute_hu_conv(c_k, dk);
                std::memcpy(packed_conv.data() + conv_off * conv_k, c_q.data(), (size_t)k_dim * conv_k * sizeof(uint16_t));

                __nv_bfloat16* d_cw = eng->alloc_gpu<__nv_bfloat16>(packed_conv.size());
                if (!d_cw ||
                    cudaMemcpy(d_cw, packed_conv.data(), packed_conv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
                    !upload_packed_linear(packed_in, in_dim, H, true, lw.gdp_in_proj) ||
                    !eng->upload_f32(reader, reader.find_lm(ap + ".decay.A_log"), lw.gdp_A_log) ||
                    !eng->upload_f32(reader, reader.find_lm(ap + ".decay.dt_bias"), lw.gdp_dt_bias) ||
                    !eng->upload_bf16(reader, reader.find_lm(ap + ".o_norm.weight"), lw.gdp_norm_w) ||
                    !eng->load_linear(reader, ap + ".wo", H, v_dim, true, lw.gdp_out_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed uploading Mistral GDP weights\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
                lw.gdp_conv_w = d_cw;
            } else {
                const std::string mp = lp + ".mixer";
                if (!eng->load_linear(reader, mp + ".in_proj", c.gdp_in_proj_dim(), H, true, lw.gdp_in_proj) ||
                    !eng->upload_bf16(reader, reader.find_lm(mp + ".conv1d.weight"), lw.gdp_conv_w) ||
                    !eng->upload_f32(reader, reader.find_lm(mp + ".A_log"), lw.gdp_A_log) ||
                    !eng->upload_f32(reader, reader.find_lm(mp + ".dt_bias"), lw.gdp_dt_bias) ||
                    !eng->upload_bf16(reader, reader.find_lm(mp + ".norm.weight"), lw.gdp_norm_w) ||
                    !eng->load_linear(reader, mp + ".out_proj", H, c.gdp_value_dim(), true, lw.gdp_out_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u failed loading GDP weights\n", l);
                    m5_engine_free(eng); return nullptr;
                }
            }
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            lw.attn_idx = next_attn++;
            const uint32_t q_dim  = c.num_attention_heads * c.head_dim;
            const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;
            const std::string ap = lp + ".attention";
            if (reader.find_lm(ap + ".wq.weight")) {
                /* Mistral-native DSA attention */
                lw.fused_qkv = false;
                if (!eng->load_linear(reader, ap + ".wq", q_dim, H, true, lw.q_proj) ||
                    !eng->load_linear(reader, ap + ".wk", kv_dim, H, true, lw.k_proj) ||
                    !eng->load_linear(reader, ap + ".wv", kv_dim, H, true, lw.v_proj) ||
                    !eng->load_linear(reader, ap + ".wo", H, q_dim, true, lw.o_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed loading Mistral attention\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
                const std::string ip = ap + ".indexer";
                if (c.index_topk > 0u && reader.find_lm(ip + ".wq_b.weight")) {
                    lw.has_indexer    = true;
                    lw.idx_multi_head = true;
                    lw.idx_n_heads    = c.index_num_heads;
                    if (!eng->upload_bf16(reader, reader.find_lm(ip + ".q_input_norm.weight"), lw.idx_q_norm_w) ||
                        !eng->upload_bf16(reader, reader.find_lm(ip + ".q_input_norm.bias"),   lw.idx_q_norm_b) ||
                        !eng->load_linear(reader, ip + ".wq_b", c.index_num_heads * c.index_head_dim, H, false, lw.idx_q_proj) ||
                        !eng->load_linear(reader, ip + ".wk", c.index_head_dim, H, false, lw.idx_k_proj) ||
                        !eng->upload_bf16(reader, reader.find_lm(ip + ".k_norm.weight"), lw.idx_k_norm_w) ||
                        !eng->upload_bf16(reader, reader.find_lm(ip + ".k_norm.bias"),   lw.idx_k_norm_b) ||
                        !eng->load_linear(reader, ip + ".weights_proj", c.index_num_heads, H, false, lw.idx_w_proj)) {
                        std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed loading Mistral DSA indexer\n", l, ckpt_id);
                        m5_engine_free(eng); return nullptr;
                    }
                }
            } else {
                const std::string mp = reader.find_lm(lp + ".mixer.o_proj.weight") ? (lp + ".mixer") : (lp + ".self_attn");
                if (reader.find_lm(mp + ".qkv_proj.weight")) {
                    lw.fused_qkv = true;
                    if (!eng->load_linear(reader, mp + ".qkv_proj", q_dim + 2u * kv_dim, H, true, lw.qkv_proj)) {
                        std::fprintf(stderr, "[m5_engine] layer %u failed loading qkv_proj\n", l);
                        m5_engine_free(eng); return nullptr;
                    }
                } else {
                    lw.fused_qkv = false;
                    if (!eng->load_linear(reader, mp + ".q_proj", q_dim, H, true, lw.q_proj) ||
                        !eng->load_linear(reader, mp + ".k_proj", kv_dim, H, true, lw.k_proj) ||
                        !eng->load_linear(reader, mp + ".v_proj", kv_dim, H, true, lw.v_proj)) {
                        std::fprintf(stderr, "[m5_engine] layer %u failed loading q/k/v_proj\n", l);
                        m5_engine_free(eng); return nullptr;
                    }
                }
                if (!eng->load_linear(reader, mp + ".o_proj", H, q_dim, true, lw.o_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u failed loading o_proj\n", l);
                    m5_engine_free(eng); return nullptr;
                }
                if (c.index_topk > 0u && reader.find_lm(mp + ".indexer.q_proj.weight")) {
                    lw.has_indexer    = true;
                    lw.idx_multi_head = false;
                    lw.idx_n_heads    = 1u;
                    if (!eng->load_linear(reader, mp + ".indexer.q_proj", c.index_head_dim, H, false, lw.idx_q_proj) ||
                        !eng->load_linear(reader, mp + ".indexer.k_proj", c.index_head_dim, H, false, lw.idx_k_proj)) {
                        std::fprintf(stderr, "[m5_engine] layer %u failed loading SDSA indexer\n", l);
                        m5_engine_free(eng); return nullptr;
                    }
                }
            }
        } else if (lw.type == M5_LAYER_MLP) {
            if (reader.find_lm(lp + ".ffn.ffn.w1.weight")) {
                if (!eng->load_linear(reader, lp + ".ffn.ffn.w1", c.intermediate_size, H, true, lw.mlp_up_proj) ||
                    !eng->load_linear(reader, lp + ".ffn.ffn.w2", H, c.intermediate_size, true, lw.mlp_down_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed loading Mistral MLP weights\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
            } else {
                const std::string mp = reader.find_lm(lp + ".mixer.up_proj.weight") ? (lp + ".mixer") : (lp + ".mlp");
                if (!eng->load_linear(reader, mp + ".up_proj", c.intermediate_size, H, true, lw.mlp_up_proj) ||
                    !eng->load_linear(reader, mp + ".down_proj", H, c.intermediate_size, true, lw.mlp_down_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u failed loading MLP weights\n", l);
                    m5_engine_free(eng); return nullptr;
                }
            }
        }

        if (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            lw.moe_idx = next_moe++;
            const bool is_mistral_moe = (reader.find_lm(lp + ".routed_expert_down_proj.weight") != nullptr);
            if (is_mistral_moe) {
                upload_or_zero_r("shortcut_moe_reader.read_logit", nullptr, lw.shortcut_read_logit);
                if (!eng->upload_bf16(reader, reader.find_lm(lp + ".shortcut_moe_pre_norm.weight"),
                                      lw.shortcut_input_ln_w)) {
                    lw.shortcut_input_ln_w = lw.input_ln_w;
                }
                upload_or_zero_r("ffn_connection.reader.read_logit", nullptr, lw.moe_read_logit);
                upload_or_zero_r("ffn_connection.writer.write_logit", nullptr, lw.moe_write_logit);
                if (const StTensorInfo* mrt = reader.find_lm(lp + ".ffn_connection.writer.discount.retention_logit")) {
                    eng->upload_f32(reader, mrt, lw.moe_retention_logit);
                }
                if (!eng->upload_bf16(reader, reader.find_lm(lp + ".ffn_norm.weight"), lw.pre_moe_ln_w)) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) missing ffn_norm.weight\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
                const StTensorInfo* gw = reader.find_lm(lp + ".gate.weight");
                if (!gw) { m5_engine_free(eng); return nullptr; }
                if (gw->dtype == StDtype::F32) eng->upload_f32(reader, gw, lw.gate_w_fp32);
                else                           eng->upload_bf16(reader, gw, lw.gate_w_bf16);
                if (const StTensorInfo* eb = reader.find_lm(lp + ".router_biases")) {
                    eng->upload_f32(reader, eb, lw.e_score_bias);
                }
                if (!eng->load_linear(reader, lp + ".routed_expert_down_proj", c.moe_latent_size, H, false, lw.fc1_latent_proj) ||
                    !eng->load_experts(reader, lp, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, lw.experts) ||
                    !eng->load_linear(reader, lp + ".routed_expert_up_proj", H, c.moe_latent_size, false, lw.fc2_latent_proj) ||
                    !eng->load_linear(reader, lp + ".shared_experts.w1", c.shared_intermediate_size, H, true, lw.shared_up_proj) ||
                    !eng->load_linear(reader, lp + ".shared_experts.w2", H, c.shared_intermediate_size, true, lw.shared_down_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed loading Mistral Shortcut MoE weights\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
                if (const StTensorInfo* f2n = reader.find_lm(lp + ".routed_expert_norm.weight")) {
                    eng->upload_bf16(reader, f2n, lw.fc2_norm_w);
                }
                if (const StTensorInfo* spn = reader.find_lm(lp + ".shortcut_post_norm.weight")) {
                    eng->upload_bf16(reader, spn, lw.shortcut_post_norm_w);
                }
            } else {
                const std::string mp = lp + ".moe";
                upload_or_zero_r("shortcut_read.logit", "shortcut_residual_connection.read_logit", lw.shortcut_read_logit);
                if (!eng->upload_bf16(reader, reader.find_lm(lp + ".shortcut_input_layernorm.weight"),
                                      lw.shortcut_input_ln_w)) {
                    lw.shortcut_input_ln_w = lw.input_ln_w;
                }
                upload_or_zero_r("moe_residual_connection.read_logit",  nullptr, lw.moe_read_logit);
                upload_or_zero_r("moe_residual_connection.write_logit", nullptr, lw.moe_write_logit);
                if (const StTensorInfo* mrt = reader.find_lm(lp + ".moe_residual_connection.retention_logit")) {
                    eng->upload_f32(reader, mrt, lw.moe_retention_logit);
                }
                const StTensorInfo* pmln = reader.find_lm(lp + ".pre_moe_layernorm.weight");
                if (!pmln) pmln = reader.find_lm(lp + ".post_attention_layernorm.weight");
                if (!eng->upload_bf16(reader, pmln, lw.pre_moe_ln_w)) { m5_engine_free(eng); return nullptr; }

                const StTensorInfo* gw = reader.find_lm(mp + ".gate.weight");
                if (!gw) { m5_engine_free(eng); return nullptr; }
                if (gw->dtype == StDtype::F32) eng->upload_f32(reader, gw, lw.gate_w_fp32);
                else                           eng->upload_bf16(reader, gw, lw.gate_w_bf16);
                if (const StTensorInfo* eb = reader.find_lm(mp + ".gate.e_score_correction_bias")) {
                    eng->upload_f32(reader, eb, lw.e_score_bias);
                }
                if (!eng->load_linear(reader, mp + ".fc1_latent_proj", c.moe_latent_size, H, false, lw.fc1_latent_proj) ||
                    !eng->load_experts(reader, mp, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, lw.experts) ||
                    !eng->load_linear(reader, mp + ".fc2_latent_proj", H, c.moe_latent_size, false, lw.fc2_latent_proj) ||
                    !eng->load_linear(reader, mp + ".shared_experts.up_proj", c.shared_intermediate_size, H, true, lw.shared_up_proj) ||
                    !eng->load_linear(reader, mp + ".shared_experts.down_proj", H, c.shared_intermediate_size, true, lw.shared_down_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u failed loading Shortcut Latent MoE weights\n", l);
                    m5_engine_free(eng); return nullptr;
                }
                if (const StTensorInfo* f2n = reader.find_lm(mp + ".fc2_norm.weight")) {
                    eng->upload_bf16(reader, f2n, lw.fc2_norm_w);
                }
                if (const StTensorInfo* spn = reader.find_lm(lp + ".shortcut_post_norm.weight")) {
                    eng->upload_bf16(reader, spn, lw.shortcut_post_norm_w);
                }
            }
        }
    }

    eng->num_attn_layers = next_attn;
    eng->num_gdp_layers  = next_gdp;
    eng->num_moe_layers  = next_moe;

    /* Paged KV pool */
    eng->max_pages_per_seq = (eng->opts.max_ctx + M5_KV_PAGE_TOKENS - 1u) / M5_KV_PAGE_TOKENS;
    eng->kv_pool_pages     = (eng->opts.kv_pool_pages > 0u)
                                 ? eng->opts.kv_pool_pages
                                 : (eng->opts.max_batch * eng->max_pages_per_seq);
    const size_t pg_data_b  = kv_page_data_bytes(c, eng->kv_fp8);
    const size_t pg_scale_b = kv_page_scale_bytes(c, eng->kv_fp8);
    const size_t pg_idx_b   = kv_page_idx_bytes(c);

    eng->k_pools.resize(eng->num_attn_layers, nullptr);
    eng->v_pools.resize(eng->num_attn_layers, nullptr);
    eng->k_scale_pools.resize(eng->num_attn_layers, nullptr);
    eng->v_scale_pools.resize(eng->num_attn_layers, nullptr);
    eng->idx_k_pools.resize(eng->num_attn_layers, nullptr);
    for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
        eng->k_pools[a] = eng->alloc_gpu<uint8_t>((size_t)eng->kv_pool_pages * pg_data_b);
        eng->v_pools[a] = eng->alloc_gpu<uint8_t>((size_t)eng->kv_pool_pages * pg_data_b);
        if (!eng->k_pools[a] || !eng->v_pools[a]) { m5_engine_free(eng); return nullptr; }
        if (eng->kv_fp8) {
            eng->k_scale_pools[a] = eng->alloc_gpu<float>((size_t)eng->kv_pool_pages * (pg_scale_b / sizeof(float)));
            eng->v_scale_pools[a] = eng->alloc_gpu<float>((size_t)eng->kv_pool_pages * (pg_scale_b / sizeof(float)));
        }
        if (c.index_topk > 0u) {
            eng->idx_k_pools[a] = eng->alloc_gpu<__nv_bfloat16>((size_t)eng->kv_pool_pages * (pg_idx_b / sizeof(__nv_bfloat16)));
        }
    }

    eng->d_page_tables = eng->alloc_gpu<int32_t>((size_t)eng->opts.max_batch * eng->max_pages_per_seq);
    eng->h_page_tables.assign((size_t)eng->opts.max_batch * eng->max_pages_per_seq, -1);
    for (uint32_t b = 0u; b < eng->opts.max_batch; ++b) {
        for (uint32_t p = 0u; p < eng->max_pages_per_seq; ++p) {
            const uint32_t pid = b * eng->max_pages_per_seq + p;
            if (pid < eng->kv_pool_pages) eng->h_page_tables[(size_t)b * eng->max_pages_per_seq + p] = (int32_t)pid;
        }
    }
    cudaMemcpy(eng->d_page_tables, eng->h_page_tables.data(),
               eng->h_page_tables.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    /* GDP recurrent state pools */
    const size_t conv_elems = (size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel - 1u);
    const size_t ssm_elems  = (size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim;
    eng->gdp_conv_states.resize(eng->num_gdp_layers, nullptr);
    eng->gdp_ssm_states.resize(eng->num_gdp_layers, nullptr);
    for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
        eng->gdp_conv_states[g] = eng->alloc_gpu<__nv_bfloat16>((size_t)eng->opts.max_batch * conv_elems);
        eng->gdp_ssm_states[g]  = eng->alloc_gpu<float>((size_t)eng->opts.max_batch * ssm_elems);
        if (!eng->gdp_conv_states[g] || !eng->gdp_ssm_states[g]) { m5_engine_free(eng); return nullptr; }
        cudaMemset(eng->gdp_conv_states[g], 0, (size_t)eng->opts.max_batch * conv_elems * sizeof(__nv_bfloat16));
        cudaMemset(eng->gdp_ssm_states[g],  0, (size_t)eng->opts.max_batch * ssm_elems * sizeof(float));
    }

    eng->sess_pos.assign(eng->opts.max_batch, 0u);
    eng->suffix_indices.resize(eng->opts.max_batch);

    /* Scratch buffers */
    const uint32_t max_T = std::max(eng->opts.prefill_chunk, eng->opts.max_batch * 8u);
    eng->max_work_tokens = max_T;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const uint32_t qkv_d = q_dim + 2u * c.num_key_value_heads * c.head_dim;
    const uint32_t max_proj = std::max(c.gdp_in_proj_dim(), qkv_d);
    const uint32_t max_tmp  = std::max(c.gdp_value_dim(), q_dim);
    const uint32_t max_mid  = std::max({c.intermediate_size, c.shared_intermediate_size,
                                        c.num_experts_per_tok * c.moe_intermediate_size});

    eng->d_streams        = eng->alloc_gpu<uint8_t>((size_t)max_T * R * H * (c.residual_in_fp32 ? 4u : 2u));
    eng->d_x_norm         = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * H);
    eng->d_mixer_proj     = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * max_proj);
    eng->d_mixer_tmp      = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * max_tmp);
    eng->d_mixer_out      = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * H);
    eng->d_q_buf          = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * q_dim);
    eng->d_k_buf          = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * c.head_dim);
    eng->d_v_buf          = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * c.head_dim);
    if (c.index_topk > 0u) {
        eng->d_idx_q_in    = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * H);
        eng->d_idx_q       = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * c.index_num_heads * c.index_head_dim);
        eng->d_idx_k       = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * c.index_head_dim);
        eng->d_idx_w       = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * c.index_num_heads);
        eng->d_sdsa_scores = eng->alloc_gpu<float>((size_t)max_T * eng->opts.max_ctx);
        eng->d_sdsa_topk   = eng->alloc_gpu<int32_t>((size_t)max_T * c.index_topk);
        eng->d_sdsa_counts = eng->alloc_gpu<int32_t>(max_T);
    }
    eng->d_moe_routed_in  = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * H);
    eng->d_moe_shared_in  = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * H);
    eng->d_moe_latent_in  = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * c.moe_latent_size);
    eng->d_moe_latent_out = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * c.moe_latent_size);
    eng->d_moe_mid        = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * max_mid);
    eng->d_moe_acc        = eng->alloc_gpu<float>((size_t)max_T * c.moe_latent_size);
    eng->d_moe_out        = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * H);
    eng->d_topk_ids       = eng->alloc_gpu<int32_t>((size_t)max_T * c.num_experts_per_tok);
    eng->d_topk_w         = eng->alloc_gpu<float>((size_t)max_T * c.num_experts_per_tok);
    eng->d_final_hidden   = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * H);
    eng->d_slot_hidden    = eng->alloc_gpu<__nv_bfloat16>((size_t)eng->opts.max_batch * H);
    eng->d_logits         = eng->alloc_gpu<float>((size_t)eng->opts.max_batch * 8u * c.vocab_size);
    eng->d_last_logits    = eng->alloc_gpu<float>((size_t)eng->opts.max_batch * c.vocab_size);
    eng->d_token_ids      = eng->alloc_gpu<int32_t>(max_T);
    eng->d_slot_ids       = eng->alloc_gpu<uint32_t>(eng->opts.max_batch);
    eng->d_positions      = eng->alloc_gpu<uint32_t>(eng->opts.max_batch);
    eng->d_seq_lens       = eng->alloc_gpu<uint32_t>(eng->opts.max_batch);
    eng->d_sampling       = eng->alloc_gpu<M5SamplingParams>((size_t)eng->opts.max_batch * 8u);
    eng->d_out_tokens     = eng->alloc_gpu<int32_t>(eng->opts.max_batch * 8u);
    eng->seen_mask_words  = (c.vocab_size + 31u) / 32u;
    eng->d_seen_mask      = eng->alloc_gpu<uint32_t>((size_t)eng->opts.max_batch * eng->seen_mask_words);
    if (eng->d_seen_mask) {
        cudaMemset(eng->d_seen_mask, 0, (size_t)eng->opts.max_batch * eng->seen_mask_words * sizeof(uint32_t));
    }

    /* Wave 2 MTP & Wave 3 Vision */
    if (eng->opts.use_mtp && c.num_nextn_predict_layers > 0u) {
        eng->mtp = m5_mtp_create_from_engine(eng, eng->model_dir.c_str(),
                                             eng->opts.mtp_depth, eng->opts.mtp_adaptive);
    }
    if (eng->opts.enable_vision && c.has_vision_config) {
        eng->vision = m5_vision_create(eng->model_dir.c_str(), c, eng->opts.vision_fp8);
    }

    if (out_load_s) {
        *out_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return eng;
}

void m5_engine_free(M5Engine* eng) {
    if (!eng) return;
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    if (eng->vision) { m5_vision_destroy(eng->vision); eng->vision = nullptr; }
    if (eng->mtp)    { m5_mtp_destroy(eng->mtp);       eng->mtp = nullptr; }
    for (const M5Engine::GpuAlloc& a : eng->gpu_allocs) {
        if (!a.ptr) continue;
        if (a.dev != 0) cudaSetDevice(a.dev);
        cudaFree(a.ptr);
    }
    cudaSetDevice(0);
    eng->gpu_allocs.clear();
    if (eng->stream) { cudaStreamDestroy(eng->stream); eng->stream = nullptr; }
    delete eng;
}

/* ============================================================================
 * Snapshots & Persistent Disk Checkpointing
 * ============================================================================ */

size_t m5_engine_snapshot_bytes(const M5Engine* eng) {
    if (!eng) return 0u;
    const size_t conv_b = (size_t)eng->cfg.gdp_conv_dim() * (eng->cfg.gdp_conv_kernel - 1u) * sizeof(__nv_bfloat16);
    const size_t ssm_b  = (size_t)eng->cfg.gdp_num_heads * eng->cfg.gdp_key_head_dim * eng->cfg.gdp_head_dim * sizeof(float);
    size_t total = (size_t)eng->num_gdp_layers * (conv_b + ssm_b);
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) total += m5_mtp_snapshot_bytes(eng->mtp);
    return total;
}

M5StateSnapshot* m5_engine_alloc_snapshot(M5Engine* eng) {
    if (!eng) return nullptr;
    M5StateSnapshot* snap = new M5StateSnapshot();
    snap->num_gdp_layers       = eng->num_gdp_layers;
    snap->conv_bytes_per_layer = (size_t)eng->cfg.gdp_conv_dim() * (eng->cfg.gdp_conv_kernel - 1u) * sizeof(__nv_bfloat16);
    snap->ssm_bytes_per_layer  = (size_t)eng->cfg.gdp_num_heads * eng->cfg.gdp_key_head_dim * eng->cfg.gdp_head_dim * sizeof(float);
    snap->gdp_bytes.resize((size_t)eng->num_gdp_layers * (snap->conv_bytes_per_layer + snap->ssm_bytes_per_layer));
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        snap->has_mtp = true;
        snap->mtp_bytes.resize(m5_mtp_snapshot_bytes(eng->mtp));
    }
    return snap;
}

void m5_engine_free_snapshot(M5StateSnapshot* snap) { delete snap; }
bool m5_snapshot_has_mtp(const M5StateSnapshot* snap) { return snap && snap->has_mtp; }

bool m5_engine_save_snapshot(M5Engine* eng, uint32_t sess, M5StateSnapshot* snap) {
    if (!eng || !snap || sess >= eng->opts.max_batch) return false;
    uint8_t* dst = snap->gdp_bytes.data();
    for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
        cudaMemcpyAsync(dst,
                        reinterpret_cast<const uint8_t*>(eng->gdp_conv_states[g]) + (size_t)sess * snap->conv_bytes_per_layer,
                        snap->conv_bytes_per_layer, cudaMemcpyDeviceToHost, eng->stream);
        dst += snap->conv_bytes_per_layer;
        cudaMemcpyAsync(dst,
                        reinterpret_cast<const uint8_t*>(eng->gdp_ssm_states[g]) + (size_t)sess * snap->ssm_bytes_per_layer,
                        snap->ssm_bytes_per_layer, cudaMemcpyDeviceToHost, eng->stream);
        dst += snap->ssm_bytes_per_layer;
    }
    cudaStreamSynchronize(eng->stream);
    if (snap->has_mtp && eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        m5_mtp_save_slot_state(eng->mtp, sess, snap->mtp_bytes.data());
    }
    return true;
}

bool m5_engine_restore_snapshot(M5Engine* eng, uint32_t sess,
                                const M5StateSnapshot* snap, uint32_t restored_pos) {
    if (!eng || !snap || sess >= eng->opts.max_batch) return false;
    const uint8_t* src = snap->gdp_bytes.data();
    for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->gdp_conv_states[g]) + (size_t)sess * snap->conv_bytes_per_layer,
                        src, snap->conv_bytes_per_layer, cudaMemcpyHostToDevice, eng->stream);
        src += snap->conv_bytes_per_layer;
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->gdp_ssm_states[g]) + (size_t)sess * snap->ssm_bytes_per_layer,
                        src, snap->ssm_bytes_per_layer, cudaMemcpyHostToDevice, eng->stream);
        src += snap->ssm_bytes_per_layer;
    }
    eng->sess_pos[sess] = restored_pos;
    if (snap->has_mtp && eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        m5_mtp_restore_slot_state(eng->mtp, sess, snap->mtp_bytes.data(), restored_pos);
    }
    cudaStreamSynchronize(eng->stream);
    return true;
}

uint64_t m5_engine_snapshot_fingerprint(const M5Engine* eng) {
    if (!eng) return 0ull;
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_update(h, eng->cfg.hidden_size);
    h = fnv1a_update(h, eng->cfg.num_hidden_layers);
    h = fnv1a_update(h, eng->cfg.gdp_num_heads);
    h = fnv1a_update(h, eng->cfg.num_attention_heads);
    h = fnv1a_update(h, eng->cfg.index_topk);
    h = fnv1a_update(h, eng->kv_fp8 ? 1ull : 0ull);
    h = fnv1a_update(h, m5_engine_has_mtp(eng) ? 1ull : 0ull);
    return h;
}

bool m5_engine_serialize_checkpoint(M5Engine* eng,
                                    const M5StateSnapshot* snap,
                                    const int32_t* pages,
                                    uint32_t num_pages,
                                    uint32_t token_len,
                                    std::vector<uint8_t>& out_payload) {
    if (!eng || !snap) return false;
    const size_t data_b  = kv_page_data_bytes(eng->cfg, eng->kv_fp8);
    const size_t scale_b = kv_page_scale_bytes(eng->cfg, eng->kv_fp8);
    const size_t idx_b   = kv_page_idx_bytes(eng->cfg);
    const size_t per_pg  = (2u * data_b + 2u * scale_b + idx_b) * eng->num_attn_layers;
    const size_t hdr_b   = 6u * sizeof(uint32_t);
    out_payload.resize(hdr_b + snap->gdp_bytes.size() + snap->mtp_bytes.size() + (size_t)num_pages * per_pg);

    uint32_t hdr[6] = {
        kCheckpointMagic, kCheckpointVersion, token_len, num_pages,
        (uint32_t)snap->gdp_bytes.size(), (uint32_t)snap->mtp_bytes.size()
    };
    uint8_t* p = out_payload.data();
    std::memcpy(p, hdr, sizeof(hdr)); p += sizeof(hdr);
    std::memcpy(p, snap->gdp_bytes.data(), snap->gdp_bytes.size()); p += snap->gdp_bytes.size();
    if (!snap->mtp_bytes.empty()) { std::memcpy(p, snap->mtp_bytes.data(), snap->mtp_bytes.size()); p += snap->mtp_bytes.size(); }

    for (uint32_t i = 0u; i < num_pages; ++i) {
        const int32_t pid = pages[i];
        if (pid < 0 || (uint32_t)pid >= eng->kv_pool_pages) return false;
        for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
            cudaMemcpy(p, static_cast<const uint8_t*>(eng->k_pools[a]) + (size_t)pid * data_b, data_b, cudaMemcpyDeviceToHost); p += data_b;
            cudaMemcpy(p, static_cast<const uint8_t*>(eng->v_pools[a]) + (size_t)pid * data_b, data_b, cudaMemcpyDeviceToHost); p += data_b;
            if (scale_b > 0u) {
                cudaMemcpy(p, reinterpret_cast<const uint8_t*>(eng->k_scale_pools[a]) + (size_t)pid * scale_b, scale_b, cudaMemcpyDeviceToHost); p += scale_b;
                cudaMemcpy(p, reinterpret_cast<const uint8_t*>(eng->v_scale_pools[a]) + (size_t)pid * scale_b, scale_b, cudaMemcpyDeviceToHost); p += scale_b;
            }
            if (idx_b > 0u) {
                cudaMemcpy(p, reinterpret_cast<const uint8_t*>(eng->idx_k_pools[a]) + (size_t)pid * idx_b, idx_b, cudaMemcpyDeviceToHost); p += idx_b;
            }
        }
    }
    return true;
}

bool m5_engine_deserialize_checkpoint(M5Engine* eng,
                                      const uint8_t* payload,
                                      size_t payload_bytes,
                                      M5StateSnapshot* dst_snap,
                                      const int32_t* dst_pages,
                                      uint32_t num_pages,
                                      uint32_t expected_token_len) {
    if (!eng || !payload || !dst_snap || payload_bytes < 6u * sizeof(uint32_t)) return false;
    uint32_t hdr[6]{};
    std::memcpy(hdr, payload, sizeof(hdr));
    if (hdr[0] != kCheckpointMagic || hdr[1] != kCheckpointVersion ||
        hdr[2] != expected_token_len || hdr[3] != num_pages ||
        hdr[4] != dst_snap->gdp_bytes.size() || hdr[5] != dst_snap->mtp_bytes.size()) {
        return false;
    }
    const size_t data_b  = kv_page_data_bytes(eng->cfg, eng->kv_fp8);
    const size_t scale_b = kv_page_scale_bytes(eng->cfg, eng->kv_fp8);
    const size_t idx_b   = kv_page_idx_bytes(eng->cfg);
    const size_t per_pg  = (2u * data_b + 2u * scale_b + idx_b) * eng->num_attn_layers;
    if (payload_bytes != sizeof(hdr) + hdr[4] + hdr[5] + (size_t)num_pages * per_pg) return false;

    const uint8_t* p = payload + sizeof(hdr);
    std::memcpy(dst_snap->gdp_bytes.data(), p, hdr[4]); p += hdr[4];
    if (hdr[5] > 0u) { std::memcpy(dst_snap->mtp_bytes.data(), p, hdr[5]); p += hdr[5]; }

    for (uint32_t i = 0u; i < num_pages; ++i) {
        const int32_t pid = dst_pages[i];
        if (pid < 0 || (uint32_t)pid >= eng->kv_pool_pages) return false;
        for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
            cudaMemcpy(static_cast<uint8_t*>(eng->k_pools[a]) + (size_t)pid * data_b, p, data_b, cudaMemcpyHostToDevice); p += data_b;
            cudaMemcpy(static_cast<uint8_t*>(eng->v_pools[a]) + (size_t)pid * data_b, p, data_b, cudaMemcpyHostToDevice); p += data_b;
            if (scale_b > 0u) {
                cudaMemcpy(reinterpret_cast<uint8_t*>(eng->k_scale_pools[a]) + (size_t)pid * scale_b, p, scale_b, cudaMemcpyHostToDevice); p += scale_b;
                cudaMemcpy(reinterpret_cast<uint8_t*>(eng->v_scale_pools[a]) + (size_t)pid * scale_b, p, scale_b, cudaMemcpyHostToDevice); p += scale_b;
            }
            if (idx_b > 0u) {
                cudaMemcpy(reinterpret_cast<uint8_t*>(eng->idx_k_pools[a]) + (size_t)pid * idx_b, p, idx_b, cudaMemcpyHostToDevice); p += idx_b;
            }
        }
    }
    return true;
}
