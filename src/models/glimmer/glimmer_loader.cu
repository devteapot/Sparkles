/*
 * Weight Loader, VmmSlab KV Allocation, and Engine Lifecycle for Muse-Glimmer-1.5-30B.
 *
 * GB10 UMA Hygiene:
 *   - Uses offset-sorted multi-threaded POSIX pread() + pinned staging ring (<= 128 MiB)
 *   - Evicts shard file pages via POSIX_FADV_DONTNEED / MADV_DONTNEED so 60 GiB
 *     checkpoints never double-reside in Linux page cache alongside GPU weights
 *   - Demand-pages KV pools via sparkles::VmmSlab (zero libcuda.so DT_NEEDED)
 */

#include "glimmer_engine.h"
#include "glimmer_safetensors.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace sparkles::glimmer;

namespace {

constexpr size_t kBulkMaxChunkBytes = 16u * 1024u * 1024u; /* 16 MiB sequential pread chunks */
constexpr size_t kBulkMaxGapBytes   = 256u * 1024u;        /* bridge <= 256 KiB gaps */
constexpr size_t kBulkRingSlots     = 8u;                  /* <= 128 MiB pinned staging */
constexpr size_t kBulkReaderThreads = 6u;

struct BulkCopyOp {
    uint32_t    shard_idx   = 0u;
    size_t      file_offset = 0u;
    size_t      nbytes      = 0u;
    uint8_t*    dst_gpu     = nullptr;
    const void* alloc_base  = nullptr;
};

class BulkCopyQueue {
public:
    void add(uint32_t shard_idx, size_t file_offset, size_t nbytes, void* dst_gpu,
             const void* alloc_base = nullptr) {
        if (!dst_gpu || nbytes == 0u) return;
        if (!alloc_base) alloc_base = dst_gpu;
        uint8_t* dst = static_cast<uint8_t*>(dst_gpu);
        size_t off = 0u;
        while (off < nbytes) {
            const size_t step = std::min(kBulkMaxChunkBytes, nbytes - off);
            ops_.push_back(BulkCopyOp{shard_idx, file_offset + off, step, dst + off, alloc_base});
            off += step;
        }
    }

    bool flush(const GlimmerSafetensorsReader& r, cudaStream_t stream) {
        if (ops_.empty()) return true;

        std::sort(ops_.begin(), ops_.end(), [](const BulkCopyOp& a, const BulkCopyOp& b) {
            if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
            return a.file_offset < b.file_offset;
        });

        /* Merge adjacent ops contiguous in both file and GPU allocation */
        std::vector<BulkCopyOp> merged;
        merged.reserve(ops_.size());
        for (const BulkCopyOp& op : ops_) {
            if (!merged.empty()) {
                BulkCopyOp& prev = merged.back();
                if (prev.shard_idx == op.shard_idx &&
                    prev.alloc_base == op.alloc_base &&
                    prev.file_offset + prev.nbytes == op.file_offset &&
                    prev.dst_gpu + prev.nbytes == op.dst_gpu &&
                    prev.nbytes + op.nbytes <= kBulkMaxChunkBytes) {
                    prev.nbytes += op.nbytes;
                    continue;
                }
            }
            merged.push_back(op);
        }

        struct ReadChunk {
            uint32_t shard_idx  = 0u;
            size_t   file_start = 0u;
            size_t   read_bytes = 0u;
            size_t   op_begin   = 0u;
            size_t   op_end     = 0u;
        };
        std::vector<ReadChunk> chunks;
        chunks.reserve(merged.size() / 4u + 1u);
        size_t max_chunk_bytes = 0u;
        for (size_t i = 0u; i < merged.size(); ) {
            ReadChunk ch{};
            ch.shard_idx  = merged[i].shard_idx;
            ch.file_start = merged[i].file_offset;
            size_t ch_end = merged[i].file_offset + merged[i].nbytes;
            ch.op_begin   = i;
            ++i;
            while (i < merged.size() && merged[i].shard_idx == ch.shard_idx) {
                const size_t op_start = merged[i].file_offset;
                const size_t op_end   = op_start + merged[i].nbytes;
                const size_t gap      = (op_start > ch_end) ? (op_start - ch_end) : 0u;
                const size_t new_end  = std::max(ch_end, op_end);
                if (gap > kBulkMaxGapBytes || (new_end - ch.file_start) > kBulkMaxChunkBytes) break;
                ch_end = new_end;
                ++i;
            }
            ch.read_bytes = ch_end - ch.file_start;
            ch.op_end     = i;
            max_chunk_bytes = std::max(max_chunk_bytes, ch.read_bytes);
            chunks.push_back(ch);
        }

        struct Slot {
            uint8_t*    buf = nullptr;
            cudaEvent_t ev  = nullptr;
        };
        const size_t slot_bytes  = std::min(kBulkMaxChunkBytes, std::max<size_t>(max_chunk_bytes, 64u * 1024u));
        const size_t num_slots   = std::min(kBulkRingSlots, chunks.size());
        const size_t num_threads = std::min(kBulkReaderThreads, chunks.size());

        std::vector<Slot> slots(num_slots);
        struct RingGuard {
            std::vector<Slot>& s;
            ~RingGuard() {
                for (Slot& sl : s) {
                    if (sl.ev)  cudaEventDestroy(sl.ev);
                    if (sl.buf) cudaFreeHost(sl.buf);
                }
            }
        } ring_guard{slots};

        for (size_t s = 0u; s < num_slots; ++s) {
            if (cudaHostAlloc(&slots[s].buf, slot_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&slots[s].ev, cudaEventDisableTiming) != cudaSuccess) {
                ops_.clear();
                return false;
            }
        }

        std::mutex              mu;
        std::condition_variable cv_free;
        std::condition_variable cv_ready;
        std::deque<size_t>      free_slots;
        struct ReadyItem {
            size_t chunk_idx;
            size_t slot_idx;
        };
        std::deque<ReadyItem>   ready_items;
        std::atomic<size_t>     next_chunk{0u};
        std::atomic<bool>       failed{false};

        for (size_t s = 0u; s < num_slots; ++s) free_slots.push_back(s);

        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (size_t t = 0u; t < num_threads; ++t) {
            workers.emplace_back([&]() {
                while (!failed.load(std::memory_order_acquire)) {
                    const size_t ci = next_chunk.fetch_add(1u, std::memory_order_relaxed);
                    if (ci >= chunks.size()) break;

                    size_t si = 0u;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_free.wait(lk, [&]() {
                            return !free_slots.empty() || failed.load(std::memory_order_acquire);
                        });
                        if (failed.load(std::memory_order_acquire)) break;
                        si = free_slots.front();
                        free_slots.pop_front();
                    }

                    const ReadChunk& ch = chunks[ci];
                    if (!r.pread_exact(ch.shard_idx, ch.file_start, slots[si].buf, ch.read_bytes)) {
                        failed.store(true, std::memory_order_release);
                        cv_ready.notify_all();
                        cv_free.notify_all();
                        break;
                    }

                    {
                        std::lock_guard<std::mutex> lk(mu);
                        ready_items.push_back(ReadyItem{ci, si});
                    }
                    cv_ready.notify_one();
                }
            });
        }

        size_t consumed = 0u;
        bool copy_ok = true;
        while (consumed < chunks.size()) {
            ReadyItem item{};
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_ready.wait(lk, [&]() {
                    return !ready_items.empty() || failed.load(std::memory_order_acquire);
                });
                if (failed.load(std::memory_order_acquire) && ready_items.empty()) {
                    copy_ok = false;
                    break;
                }
                item = ready_items.front();
                ready_items.pop_front();
            }

            const ReadChunk& ch = chunks[item.chunk_idx];
            for (size_t oi = ch.op_begin; oi < ch.op_end; ++oi) {
                const BulkCopyOp& op = merged[oi];
                const size_t off_in_buf = op.file_offset - ch.file_start;
                if (cudaMemcpyAsync(op.dst_gpu, slots[item.slot_idx].buf + off_in_buf,
                                    op.nbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    copy_ok = false;
                    failed.store(true, std::memory_order_release);
                    break;
                }
            }
            if (!copy_ok) break;
            if (cudaEventRecord(slots[item.slot_idx].ev, stream) != cudaSuccess ||
                cudaEventSynchronize(slots[item.slot_idx].ev) != cudaSuccess) {
                copy_ok = false;
                failed.store(true, std::memory_order_release);
                break;
            }
            ++consumed;
            {
                std::lock_guard<std::mutex> lk(mu);
                free_slots.push_back(item.slot_idx);
            }
            cv_free.notify_one();
        }

        cv_free.notify_all();
        for (auto& th : workers) th.join();
        ops_.clear();
        return copy_ok && !failed.load(std::memory_order_acquire);
    }

private:
    std::vector<BulkCopyOp> ops_;
};

template <typename T>
bool alloc_gpu(GlimmerEngine* eng, T*& ptr, size_t count, bool is_weight, bool zero_init = false) {
    ptr = nullptr;
    if (count == 0u) return true;
    const size_t bytes = count * sizeof(T);
    void* raw = nullptr;
    if (cudaMalloc(&raw, bytes) != cudaSuccess || !raw) {
        std::fprintf(stderr, "[glimmer_loader] cudaMalloc(%zu bytes) failed\n", bytes);
        return false;
    }
    if (zero_init) {
        if (cudaMemset(raw, 0, bytes) != cudaSuccess) {
            (void)cudaFree(raw);
            return false;
        }
    }
    eng->owned_gpu_allocs.push_back(raw);
    if (is_weight) eng->gpu_weight_bytes  += bytes;
    else           eng->gpu_scratch_bytes += bytes;
    ptr = static_cast<T*>(raw);
    return true;
}

bool queue_bf16_tensor(const GlimmerSafetensorsReader& r,
                       const StTensorInfo* info,
                       size_t expected_elems,
                       __nv_bfloat16* dst_gpu,
                       const void* alloc_base,
                       BulkCopyQueue& q,
                       cudaStream_t stream,
                       const char* label) {
    if (!info) {
        std::fprintf(stderr, "[glimmer_loader] missing tensor: %s\n", label);
        return false;
    }
    if (info->numel() != expected_elems) {
        std::fprintf(stderr, "[glimmer_loader] shape mismatch for %s: got %zu elems, expected %zu\n",
                     label, info->numel(), expected_elems);
        return false;
    }
    if (info->dtype == StDtype::BF16) {
        q.add(info->shard_idx, info->data_off, info->nbytes, dst_gpu, alloc_base);
        return true;
    }
    /* Non-BF16 fallback (e.g. F32/F16 synthetic weights): convert on host and upload */
    std::vector<uint16_t> tmp;
    if (!r.read_as_bf16_u16(info, tmp)) {
        std::fprintf(stderr, "[glimmer_loader] failed converting %s to BF16\n", label);
        return false;
    }
    if (cudaMemcpyAsync(dst_gpu, tmp.data(), tmp.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

const double* get_or_create_rope_inv_freq(GlimmerEngine* eng, float theta, uint32_t head_dim) {
    if (!(theta > 0.0f)) return nullptr;
    uint32_t key = 0u;
    std::memcpy(&key, &theta, sizeof(float));
    auto it = eng->rope_inv_freq_tables.find(key);
    if (it != eng->rope_inv_freq_tables.end()) return it->second;

    const uint32_t half = head_dim >> 1;
    std::vector<double> h_inv(half);
    for (uint32_t j = 0u; j < half; ++j) {
        h_inv[j] = 1.0 / std::pow((double)theta, (double)(2u * j) / (double)head_dim);
    }
    double* d_inv = nullptr;
    if (!alloc_gpu(eng, d_inv, half, /*is_weight=*/true, /*zero_init=*/false)) {
        return nullptr;
    }
    if (cudaMemcpy(d_inv, h_inv.data(), (size_t)half * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
        return nullptr;
    }
    eng->rope_inv_freq_tables[key] = d_inv;
    return d_inv;
}

const StTensorInfo* find_glimmer_tensor(const GlimmerSafetensorsReader& r,
                                        const std::string& name,
                                        bool prefer_exact) {
    if (prefer_exact) {
        if (const StTensorInfo* t = r.find_exact(name)) return t;
    }
    return r.find_lm(name);
}

bool is_nvfp4_prefix(const GlimmerSafetensorsReader& r,
                     const std::string& prefix,
                     bool prefer_exact) {
    const StTensorInfo* w  = find_glimmer_tensor(r, prefix + ".weight", prefer_exact);
    const StTensorInfo* s  = find_glimmer_tensor(r, prefix + ".weight_scale", prefer_exact);
    const StTensorInfo* s2 = find_glimmer_tensor(r, prefix + ".weight_scale_2", prefer_exact);
    return w != nullptr && w->dtype == StDtype::U8 &&
           s != nullptr && s->dtype == StDtype::F8_E4M3 &&
           s2 != nullptr && s2->dtype == StDtype::F32 && s2->numel() == 1u;
}

bool scale2_matches(float a, float b) {
    return std::fabs(a - b) <= 1.0e-7f * std::max(1.0f, std::fabs(a));
}

struct LinearSegSpec {
    std::string prefix;
    uint32_t    rows = 0u;
};

bool load_linear_group(GlimmerEngine* eng,
                       const GlimmerSafetensorsReader& reader,
                       BulkCopyQueue& queue,
                       const std::vector<LinearSegSpec>& segs,
                       uint32_t cols,
                       bool prefer_exact,
                       GlimmerLinearWeight& out,
                       uint32_t& n_nvfp4,
                       uint32_t& n_bf16) {
    if (segs.empty() || cols == 0u) return false;
    uint32_t total_rows = 0u;
    for (const auto& sg : segs) total_rows += sg.rows;

    const StTensorInfo* w0 = find_glimmer_tensor(reader, segs[0].prefix + ".weight", prefer_exact);
    if (!w0) {
        std::fprintf(stderr, "[glimmer_loader] missing tensor: %s.weight\n", segs[0].prefix.c_str());
        return false;
    }
    const bool use_nvfp4 = is_nvfp4_prefix(reader, segs[0].prefix, prefer_exact);
    if (w0->dtype == StDtype::U8 && !use_nvfp4) {
        std::fprintf(stderr,
                     "[glimmer_loader] %s.weight is U8 but missing valid F8_E4M3 weight_scale or scalar F32 weight_scale_2\n",
                     segs[0].prefix.c_str());
        return false;
    }

    if (use_nvfp4) {
        if ((cols & 15u) != 0u) {
            std::fprintf(stderr, "[glimmer_loader] NVFP4 weight %s requires cols (%u) divisible by 16\n",
                         segs[0].prefix.c_str(), cols);
            return false;
        }
        const size_t half_cols = (size_t)(cols >> 1);
        const size_t n_blk16   = (size_t)(cols >> 4);

        std::vector<const StTensorInfo*> w_infos(segs.size(), nullptr);
        std::vector<const StTensorInfo*> s_infos(segs.size(), nullptr);
        std::vector<float> seg_s2(segs.size(), 1.0f);
        float chosen_in_scale = 0.0f;

        for (size_t i = 0u; i < segs.size(); ++i) {
            const std::string& pfx = segs[i].prefix;
            if (!is_nvfp4_prefix(reader, pfx, prefer_exact)) {
                std::fprintf(stderr, "[glimmer_loader] mixed NVFP4/non-NVFP4 fused segment: %s\n", pfx.c_str());
                return false;
            }
            const StTensorInfo* wi  = find_glimmer_tensor(reader, pfx + ".weight", prefer_exact);
            const StTensorInfo* si  = find_glimmer_tensor(reader, pfx + ".weight_scale", prefer_exact);
            const StTensorInfo* s2i = find_glimmer_tensor(reader, pfx + ".weight_scale_2", prefer_exact);
            const size_t exp_w_bytes = (size_t)segs[i].rows * half_cols;
            const size_t exp_s_bytes = (size_t)segs[i].rows * n_blk16;
            if (wi->nbytes != exp_w_bytes || si->nbytes != exp_s_bytes) {
                std::fprintf(stderr,
                             "[glimmer_loader] NVFP4 byte-size mismatch for %s: weight=%zu (exp %zu), scale=%zu (exp %zu)\n",
                             pfx.c_str(), wi->nbytes, exp_w_bytes, si->nbytes, exp_s_bytes);
                return false;
            }
            float s2_val = 1.0f;
            if (!reader.read_scalar_f32(s2i, s2_val) || !std::isfinite(s2_val)) {
                std::fprintf(stderr, "[glimmer_loader] invalid scalar weight_scale_2 for %s\n", pfx.c_str());
                return false;
            }
            w_infos[i] = wi;
            s_infos[i] = si;
            seg_s2[i]  = s2_val;

            if (const StTensorInfo* ins = find_glimmer_tensor(reader, pfx + ".input_scale", prefer_exact)) {
                float in_val = 0.0f;
                if (reader.read_scalar_f32(ins, in_val) && std::isfinite(in_val)) {
                    if (i == 0u || in_val > chosen_in_scale) chosen_in_scale = in_val;
                }
            }
        }

        uint8_t* d_w = nullptr;
        uint8_t* d_s = nullptr;
        if (!alloc_gpu(eng, d_w, (size_t)total_rows * half_cols, /*is_weight=*/true) ||
            !alloc_gpu(eng, d_s, (size_t)total_rows * n_blk16,   /*is_weight=*/true)) {
            return false;
        }

        size_t row_off = 0u;
        for (size_t i = 0u; i < segs.size(); ++i) {
            queue.add(w_infos[i]->shard_idx, w_infos[i]->data_off, w_infos[i]->nbytes,
                      d_w + row_off * half_cols, d_w);
            queue.add(s_infos[i]->shard_idx, s_infos[i]->data_off, s_infos[i]->nbytes,
                      d_s + row_off * n_blk16, d_s);
            row_off += segs[i].rows;
        }

        bool shared_s2 = true;
        for (size_t i = 1u; i < segs.size(); ++i) {
            if (!scale2_matches(seg_s2[0], seg_s2[i])) {
                shared_s2 = false;
                break;
            }
        }

        float* d_row_s2 = nullptr;
        float  scalar_s2 = seg_s2[0];
        if (!shared_s2) {
            std::vector<float> h_row_s2(total_rows, 1.0f);
            size_t r0 = 0u;
            for (size_t i = 0u; i < segs.size(); ++i) {
                std::fill(h_row_s2.begin() + (ptrdiff_t)r0,
                          h_row_s2.begin() + (ptrdiff_t)(r0 + segs[i].rows),
                          seg_s2[i]);
                r0 += segs[i].rows;
            }
            if (!alloc_gpu(eng, d_row_s2, (size_t)total_rows, /*is_weight=*/true) ||
                cudaMemcpy(d_row_s2, h_row_s2.data(), (size_t)total_rows * sizeof(float),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
            scalar_s2 = 1.0f;
        }

        out.format      = GLIMMER_WEIGHT_NVFP4;
        out.rows        = total_rows;
        out.cols        = cols;
        out.data        = d_w;
        out.scale       = d_s;
        out.scale_f32   = d_row_s2;
        out.scale2      = scalar_s2;
        out.input_scale = chosen_in_scale;
        ++n_nvfp4;
        return true;
    }

    /* Native BF16 / F32 / F16 path */
    __nv_bfloat16* d_bf16 = nullptr;
    if (!alloc_gpu(eng, d_bf16, (size_t)total_rows * cols, /*is_weight=*/true)) {
        return false;
    }
    size_t row_off = 0u;
    for (const auto& sg : segs) {
        const std::string wname = sg.prefix + ".weight";
        const StTensorInfo* wi = find_glimmer_tensor(reader, wname, prefer_exact);
        if (!queue_bf16_tensor(reader, wi, (size_t)sg.rows * cols,
                               d_bf16 + row_off * cols, d_bf16, queue, eng->stream, wname.c_str())) {
            return false;
        }
        row_off += sg.rows;
    }

    out.format      = GLIMMER_WEIGHT_BF16;
    out.rows        = total_rows;
    out.cols        = cols;
    out.data        = d_bf16;
    out.scale       = nullptr;
    out.scale_f32   = nullptr;
    out.scale2      = 1.0f;
    out.input_scale = 0.0f;
    ++n_bf16;
    return true;
}

} /* anonymous namespace */

void glimmer_engine_free(GlimmerEngine* eng) {
    if (!eng) return;
    if (eng->stream) {
        (void)cudaStreamSynchronize(eng->stream);
    }
    if (eng->cublas) {
        (void)cublasDestroy(eng->cublas);
        eng->cublas = nullptr;
    }
    if (eng->d_cublas_ws) {
        (void)cudaFree(eng->d_cublas_ws);
        eng->d_cublas_ws = nullptr;
    }
    eng->full_k_slab.release();
    eng->full_v_slab.release();
    eng->swa_k_slab.release();
    eng->swa_v_slab.release();

    for (void* p : eng->owned_gpu_allocs) {
        if (p) (void)cudaFree(p);
    }
    eng->owned_gpu_allocs.clear();

    if (eng->stream) {
        (void)cudaStreamDestroy(eng->stream);
        eng->stream = nullptr;
    }
    delete eng;
}

GlimmerEngine* glimmer_engine_create(const char* model_dir,
                                     const GlimmerRuntimeOptions* opts_in,
                                     double* out_load_s) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!model_dir || model_dir[0] == '\0') {
        std::fprintf(stderr, "[glimmer_loader] empty model_dir\n");
        return nullptr;
    }

    auto* eng = new GlimmerEngine();
    if (opts_in) eng->opts = *opts_in;
    if (eng->opts.max_batch == 0u)     eng->opts.max_batch = 1u;
    if (eng->opts.max_ctx == 0u)       eng->opts.max_ctx = 4096u;
    if (eng->opts.prefill_chunk == 0u) eng->opts.prefill_chunk = 1024u;

    std::string err;
    if (!glimmer_load_config_json(model_dir, eng->cfg, err)) {
        std::fprintf(stderr, "[glimmer_loader] config load failed: %s\n", err.c_str());
        glimmer_engine_free(eng);
        return nullptr;
    }

    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "[glimmer_loader] cudaStreamCreate failed\n");
        glimmer_engine_free(eng);
        return nullptr;
    }
    if (cublasCreate(&eng->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(eng->cublas, eng->stream) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[glimmer_loader] cublasCreate failed\n");
        glimmer_engine_free(eng);
        return nullptr;
    }
    {
        constexpr size_t kCublasWs = 32u * 1024u * 1024u;
        if (cudaMalloc(&eng->d_cublas_ws, kCublasWs) == cudaSuccess) {
            eng->cublas_ws_bytes = kCublasWs;
            (void)cublasSetWorkspace(eng->cublas, eng->d_cublas_ws, kCublasWs);
        }
    }

    GlimmerSafetensorsReader reader;
    if (!reader.open(model_dir, err)) {
        std::fprintf(stderr, "[glimmer_loader] safetensors open failed: %s\n", err.c_str());
        glimmer_engine_free(eng);
        return nullptr;
    }

    const GlimmerModelConfig& cfg = eng->cfg;
    const uint32_t H      = cfg.hidden_size;
    const uint32_t I      = cfg.intermediate_size;
    const uint32_t L      = cfg.num_hidden_layers;
    const uint32_t Q_dim  = cfg.q_dim();
    const uint32_t KV_dim = cfg.kv_dim();
    const uint32_t V      = cfg.vocab_size;

    BulkCopyQueue queue;
    uint32_t n_nvfp4_weights = 0u;
    uint32_t n_bf16_weights  = 0u;

    /* 1. Embed tokens, final norm, and LM head (auto-detect NVFP4 vs BF16) */
    if (!alloc_gpu(eng, eng->d_final_norm, (size_t)H, /*is_weight=*/true) ||
        !queue_bf16_tensor(reader, reader.find_lm("norm.weight"), (size_t)H,
                           eng->d_final_norm, eng->d_final_norm, queue, eng->stream, "norm.weight")) {
        glimmer_engine_free(eng);
        return nullptr;
    }

    if (is_nvfp4_prefix(reader, "embed_tokens", /*prefer_exact=*/false)) {
        if ((H & 15u) != 0u) {
            std::fprintf(stderr, "[glimmer_loader] NVFP4 embed_tokens requires hidden_size (%u) divisible by 16\n", H);
            glimmer_engine_free(eng);
            return nullptr;
        }
        const StTensorInfo* ew  = reader.find_lm("embed_tokens.weight");
        const StTensorInfo* es  = reader.find_lm("embed_tokens.weight_scale");
        const StTensorInfo* es2 = reader.find_lm("embed_tokens.weight_scale_2");
        const size_t exp_w = (size_t)V * (H >> 1);
        const size_t exp_s = (size_t)V * (H >> 4);
        if (!ew || !es || !es2 || ew->nbytes != exp_w || es->nbytes != exp_s ||
            !reader.read_scalar_f32(es2, eng->embed_nvfp4_s2) || !std::isfinite(eng->embed_nvfp4_s2)) {
            std::fprintf(stderr, "[glimmer_loader] invalid NVFP4 embed_tokens metadata\n");
            glimmer_engine_free(eng);
            return nullptr;
        }
        if (!alloc_gpu(eng, eng->d_embed_nvfp4_w, exp_w, /*is_weight=*/true) ||
            !alloc_gpu(eng, eng->d_embed_nvfp4_s, exp_s, /*is_weight=*/true)) {
            glimmer_engine_free(eng);
            return nullptr;
        }
        queue.add(ew->shard_idx, ew->data_off, ew->nbytes, eng->d_embed_nvfp4_w, eng->d_embed_nvfp4_w);
        queue.add(es->shard_idx, es->data_off, es->nbytes, eng->d_embed_nvfp4_s, eng->d_embed_nvfp4_s);
        eng->embed_format = GLIMMER_WEIGHT_NVFP4;
        ++n_nvfp4_weights;
    } else {
        if (!alloc_gpu(eng, eng->d_embed_tokens, (size_t)V * H, /*is_weight=*/true) ||
            !queue_bf16_tensor(reader, reader.find_lm("embed_tokens.weight"), (size_t)V * H,
                               eng->d_embed_tokens, eng->d_embed_tokens, queue, eng->stream, "embed_tokens.weight")) {
            glimmer_engine_free(eng);
            return nullptr;
        }
        eng->embed_format = GLIMMER_WEIGHT_BF16;
        ++n_bf16_weights;
    }

    const StTensorInfo* lm_info = find_glimmer_tensor(reader, "lm_head.weight", /*prefer_exact=*/true);
    if (lm_info) {
        if (!load_linear_group(eng, reader, queue, {{"lm_head", V}}, H, /*prefer_exact=*/true,
                               eng->lm_head, n_nvfp4_weights, n_bf16_weights)) {
            glimmer_engine_free(eng);
            return nullptr;
        }
    } else if (cfg.tie_word_embeddings) {
        eng->lm_head.format      = eng->embed_format;
        eng->lm_head.rows        = V;
        eng->lm_head.cols        = H;
        eng->lm_head.scale_f32   = nullptr;
        eng->lm_head.input_scale = 0.0f;
        if (eng->embed_format == GLIMMER_WEIGHT_NVFP4) {
            eng->lm_head.data   = eng->d_embed_nvfp4_w;
            eng->lm_head.scale  = eng->d_embed_nvfp4_s;
            eng->lm_head.scale2 = eng->embed_nvfp4_s2;
        } else {
            eng->lm_head.data   = eng->d_embed_tokens;
            eng->lm_head.scale  = nullptr;
            eng->lm_head.scale2 = 1.0f;
        }
    } else {
        std::fprintf(stderr, "[glimmer_loader] missing lm_head.weight and tie_word_embeddings=false\n");
        glimmer_engine_free(eng);
        return nullptr;
    }

    /* 2. Per-layer weights */
    eng->layers.resize(L);
    uint32_t full_idx = 0u;
    uint32_t swa_idx  = 0u;
    const uint32_t qkvg_rows    = 2u * Q_dim + 2u * KV_dim;
    const uint32_t gate_up_rows = 2u * I;

    for (uint32_t l = 0u; l < L; ++l) {
        GlimmerLayerWeights& lw = eng->layers[l];
        lw.layer_type = cfg.layer_types[l];
        lw.rope_theta = cfg.layer_rope_theta[l];
        if (lw.layer_type == GLIMMER_LAYER_FULL_ATTN) {
            lw.kind_layer_idx = full_idx++;
        } else {
            lw.kind_layer_idx = swa_idx++;
        }
        if (lw.rope_theta > 0.0f) {
            lw.d_inv_freq_f64 = get_or_create_rope_inv_freq(eng, lw.rope_theta, cfg.head_dim);
            if (!lw.d_inv_freq_f64) {
                glimmer_engine_free(eng);
                return nullptr;
            }
        }

        const std::string pfx = "layers." + std::to_string(l) + ".";
        if (!alloc_gpu(eng, lw.input_layernorm,            (size_t)H, true) ||
            !alloc_gpu(eng, lw.post_attention_layernorm,   (size_t)H, true) ||
            !alloc_gpu(eng, lw.pre_feedforward_layernorm,  (size_t)H, true) ||
            !alloc_gpu(eng, lw.post_feedforward_layernorm, (size_t)H, true)) {
            glimmer_engine_free(eng);
            return nullptr;
        }

        const bool ok =
            queue_bf16_tensor(reader, reader.find_lm(pfx + "input_layernorm.weight"), (size_t)H,
                              lw.input_layernorm, lw.input_layernorm, queue, eng->stream,
                              (pfx + "input_layernorm.weight").c_str()) &&
            queue_bf16_tensor(reader, reader.find_lm(pfx + "post_attention_layernorm.weight"), (size_t)H,
                              lw.post_attention_layernorm, lw.post_attention_layernorm, queue, eng->stream,
                              (pfx + "post_attention_layernorm.weight").c_str()) &&
            queue_bf16_tensor(reader, reader.find_lm(pfx + "pre_feedforward_layernorm.weight"), (size_t)H,
                              lw.pre_feedforward_layernorm, lw.pre_feedforward_layernorm, queue, eng->stream,
                              (pfx + "pre_feedforward_layernorm.weight").c_str()) &&
            queue_bf16_tensor(reader, reader.find_lm(pfx + "post_feedforward_layernorm.weight"), (size_t)H,
                              lw.post_feedforward_layernorm, lw.post_feedforward_layernorm, queue, eng->stream,
                              (pfx + "post_feedforward_layernorm.weight").c_str()) &&
            load_linear_group(eng, reader, queue,
                              {{pfx + "self_attn.q_proj",    Q_dim},
                               {pfx + "self_attn.k_proj",    KV_dim},
                               {pfx + "self_attn.v_proj",    KV_dim},
                               {pfx + "self_attn.gate_proj", Q_dim}},
                              H, /*prefer_exact=*/false, lw.qkvg_proj, n_nvfp4_weights, n_bf16_weights) &&
            load_linear_group(eng, reader, queue,
                              {{pfx + "self_attn.o_proj", H}},
                              Q_dim, /*prefer_exact=*/false, lw.o_proj, n_nvfp4_weights, n_bf16_weights) &&
            load_linear_group(eng, reader, queue,
                              {{pfx + "mlp.gate_proj", I},
                               {pfx + "mlp.up_proj",   I}},
                              H, /*prefer_exact=*/false, lw.gate_up_proj, n_nvfp4_weights, n_bf16_weights) &&
            load_linear_group(eng, reader, queue,
                              {{pfx + "mlp.down_proj", H}},
                              I, /*prefer_exact=*/false, lw.down_proj, n_nvfp4_weights, n_bf16_weights);
        if (!ok) {
            glimmer_engine_free(eng);
            return nullptr;
        }
    }

    if (!queue.flush(reader, eng->stream)) {
        std::fprintf(stderr, "[glimmer_loader] bulk H2D weight upload failed\n");
        glimmer_engine_free(eng);
        return nullptr;
    }
    reader.close();

    eng->opts.weight_format = (n_nvfp4_weights > 0u) ? GLIMMER_WEIGHT_NVFP4 : GLIMMER_WEIGHT_BF16;
    (void)n_bf16_weights;

    /* 3. Reserve demand-paged KV VmmSlabs (Full Paged + SWA Ring) */
    eng->num_full_layers   = full_idx;
    eng->num_swa_layers    = swa_idx;
    eng->max_pages_per_seq = (eng->opts.max_ctx + GLIMMER_KV_PAGE_TOKENS - 1u) / GLIMMER_KV_PAGE_TOKENS;
    if (eng->max_pages_per_seq == 0u) eng->max_pages_per_seq = 1u;

    const uint32_t default_pages = eng->opts.max_batch * eng->max_pages_per_seq;
    eng->kv_pool_pages = (eng->opts.kv_pool_pages > 0u) ? eng->opts.kv_pool_pages : default_pages;
    if (eng->kv_pool_pages < eng->max_pages_per_seq) {
        eng->kv_pool_pages = eng->max_pages_per_seq;
    }

    if (eng->num_full_layers > 0u) {
        const size_t full_bytes = (size_t)eng->kv_pool_pages * eng->full_kv_bytes_per_page();
        const size_t chunk = (full_bytes >= (64ULL << 20)) ? (64ULL << 20) : (4ULL << 20);
        if (!eng->full_k_slab.reserve(full_bytes, chunk, 0u, 0) ||
            !eng->full_v_slab.reserve(full_bytes, chunk, 0u, 0)) {
            std::fprintf(stderr, "[glimmer_loader] VmmSlab reserve failed for full KV (%zu bytes)\n", full_bytes);
            glimmer_engine_free(eng);
            return nullptr;
        }
    }
    if (eng->num_swa_layers > 0u && cfg.sliding_window > 0u) {
        const size_t swa_bytes = (size_t)eng->opts.max_batch * eng->swa_kv_bytes_per_slot();
        const size_t chunk = (swa_bytes >= (64ULL << 20)) ? (64ULL << 20) : (4ULL << 20);
        if (!eng->swa_k_slab.reserve(swa_bytes, chunk, 0u, 0) ||
            !eng->swa_v_slab.reserve(swa_bytes, chunk, 0u, 0)) {
            std::fprintf(stderr, "[glimmer_loader] VmmSlab reserve failed for SWA KV (%zu bytes)\n", swa_bytes);
            glimmer_engine_free(eng);
            return nullptr;
        }
    }

    /* 4. Session metadata & identity default page table */
    eng->h_session_pos.assign(eng->opts.max_batch, 0u);
    eng->h_page_tables.assign((size_t)eng->opts.max_batch * eng->max_pages_per_seq, -1);
    for (uint32_t s = 0u; s < eng->opts.max_batch; ++s) {
        for (uint32_t p = 0u; p < eng->max_pages_per_seq; ++p) {
            const uint32_t pp = s * eng->max_pages_per_seq + p;
            eng->h_page_tables[(size_t)s * eng->max_pages_per_seq + p] =
                (pp < eng->kv_pool_pages) ? (int32_t)pp : -1;
        }
    }
    if (!alloc_gpu(eng, eng->d_page_tables, eng->h_page_tables.size(), false)) {
        glimmer_engine_free(eng);
        return nullptr;
    }
    if (cudaMemcpy(eng->d_page_tables, eng->h_page_tables.data(),
                   eng->h_page_tables.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        glimmer_engine_free(eng);
        return nullptr;
    }

    /* 5. Allocate activation, split-KV, logits, and sampler scratch */
    eng->max_M = std::max(eng->opts.prefill_chunk, eng->opts.max_batch);
    const uint32_t M = eng->max_M;
    const uint32_t B = eng->opts.max_batch;
    eng->mask_words  = (V + 31u) / 32u;

    const bool scratch_ok =
        alloc_gpu(eng, eng->d_tok_in,        (size_t)M,                         false) &&
        alloc_gpu(eng, eng->d_slot_in,       (size_t)B,                         false) &&
        alloc_gpu(eng, eng->d_pos_in,        (size_t)M,                         false) &&
        alloc_gpu(eng, eng->d_x,             (size_t)M * H,                     false) &&
        alloc_gpu(eng, eng->d_x_norm,        (size_t)M * H,                     false) &&
        alloc_gpu(eng, eng->d_sub_out,       (size_t)M * H,                     false) &&
        alloc_gpu(eng, eng->d_qkvg,          (size_t)M * qkvg_rows,             false) &&
        alloc_gpu(eng, eng->d_q,             (size_t)M * Q_dim,                 false) &&
        alloc_gpu(eng, eng->d_k,             (size_t)M * KV_dim,                false) &&
        alloc_gpu(eng, eng->d_v,             (size_t)M * KV_dim,                false) &&
        alloc_gpu(eng, eng->d_g,             (size_t)M * Q_dim,                 false) &&
        alloc_gpu(eng, eng->d_attn_out,      (size_t)M * Q_dim,                 false) &&
        alloc_gpu(eng, eng->d_mlp_gate_up,   (size_t)M * gate_up_rows,          false) &&
        alloc_gpu(eng, eng->d_mlp_act,       (size_t)M * I,                     false) &&
        alloc_gpu(eng, eng->d_logits,        (size_t)B * V,                     false, true) &&
        alloc_gpu(eng, eng->d_logits_tmp,    (size_t)B * V,                     false) &&
        alloc_gpu(eng, eng->d_sample_params, (size_t)B,                         false) &&
        alloc_gpu(eng, eng->d_sample_out,    (size_t)B,                         false) &&
        alloc_gpu(eng, eng->d_seen_masks,    (size_t)B * eng->mask_words,       false, true) &&
        alloc_gpu(eng, eng->d_lp_targets,    (size_t)B,                         false) &&
        alloc_gpu(eng, eng->d_lp_out,        (size_t)B,                         false);
    if (!scratch_ok) {
        glimmer_engine_free(eng);
        return nullptr;
    }

    if (cfg.head_dim == 128u) {
        const size_t split_meta = (size_t)B * cfg.num_attention_heads * GLIMMER_ATTN_MAX_SPLITS;
        if (!alloc_gpu(eng, eng->d_split_o, split_meta * cfg.head_dim, false) ||
            !alloc_gpu(eng, eng->d_split_m, split_meta,                false) ||
            !alloc_gpu(eng, eng->d_split_l, split_meta,                false)) {
            glimmer_engine_free(eng);
            return nullptr;
        }
    }

    /* 6. Allocate bounded NVFP4 -> BF16 prefill tile dequant scratch (<= 256 MiB) only if needed */
    if (n_nvfp4_weights > 0u) {
        size_t max_proj_elems = 0u;
        uint32_t max_nvfp4_k  = 0u;
        auto track_nvfp4 = [&](const GlimmerLinearWeight& w) {
            if (w.format != GLIMMER_WEIGHT_NVFP4) return;
            max_proj_elems = std::max(max_proj_elems, (size_t)w.rows * (size_t)w.cols);
            max_nvfp4_k    = std::max(max_nvfp4_k, w.cols);
        };
        track_nvfp4(eng->lm_head);
        for (const auto& lw : eng->layers) {
            track_nvfp4(lw.qkvg_proj);
            track_nvfp4(lw.o_proj);
            track_nvfp4(lw.gate_up_proj);
            track_nvfp4(lw.down_proj);
        }
        if (max_proj_elems > 0u) {
            constexpr size_t kMaxDequantScratchElems = 128u * 1024u * 1024u; /* 256 MiB in BF16 */
            size_t scratch_elems = std::min(max_proj_elems, kMaxDequantScratchElems);
            if (scratch_elems < (size_t)max_nvfp4_k) scratch_elems = (size_t)max_nvfp4_k;
            if (!alloc_gpu(eng, eng->d_dequant_scratch, scratch_elems, /*is_weight=*/false)) {
                glimmer_engine_free(eng);
                return nullptr;
            }
            eng->dequant_scratch_elems = scratch_elems;
        }
    }

    if (cudaStreamSynchronize(eng->stream) != cudaSuccess) {
        glimmer_engine_free(eng);
        return nullptr;
    }

    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_load_s) *out_load_s = load_s;
    return eng;
}

/* ============================================================================
 * Queries, Telemetry, Session & SWA Snapshot Management
 * ============================================================================ */

const GlimmerModelConfig* glimmer_engine_config(const GlimmerEngine* eng) {
    return eng ? &eng->cfg : nullptr;
}
double glimmer_engine_gpu_allocated_gb(const GlimmerEngine* eng) {
    return eng ? eng->total_gpu_gb() : 0.0;
}
uint32_t glimmer_engine_max_batch(const GlimmerEngine* eng) {
    return eng ? eng->opts.max_batch : 0u;
}
uint32_t glimmer_engine_max_ctx(const GlimmerEngine* eng) {
    return eng ? eng->opts.max_ctx : 0u;
}
uint32_t glimmer_engine_prefill_chunk_cap(const GlimmerEngine* eng) {
    return eng ? eng->opts.prefill_chunk : 0u;
}
bool glimmer_engine_is_paged_kv(const GlimmerEngine* eng) {
    return eng ? eng->opts.paged_kv : false;
}
uint32_t glimmer_engine_kv_pool_pages(const GlimmerEngine* eng) {
    return eng ? eng->kv_pool_pages : 0u;
}
uint32_t glimmer_engine_max_pages_per_seq(const GlimmerEngine* eng) {
    return eng ? eng->max_pages_per_seq : 0u;
}
bool glimmer_engine_vmm_active(const GlimmerEngine* eng) {
    return eng ? eng->vmm_active() : false;
}
size_t glimmer_engine_vmm_reserved_bytes(const GlimmerEngine* eng) {
    return eng ? eng->vmm_reserved_bytes() : 0u;
}
size_t glimmer_engine_vmm_mapped_bytes(const GlimmerEngine* eng) {
    return eng ? eng->vmm_mapped_bytes() : 0u;
}
GlimmerWeightFormat glimmer_engine_weight_format(const GlimmerEngine* eng) {
    return eng ? eng->opts.weight_format : GLIMMER_WEIGHT_BF16;
}
bool glimmer_engine_warmup_serving_graphs(GlimmerEngine* eng, double* out_warmup_ms) {
    if (out_warmup_ms) *out_warmup_ms = 0.0;
    return eng != nullptr;
}
uint64_t glimmer_engine_lazy_graph_captures(const GlimmerEngine* eng) {
    (void)eng;
    return 0ull;
}

void glimmer_engine_sync_stream(GlimmerEngine* eng) {
    if (eng && eng->stream) (void)cudaStreamSynchronize(eng->stream);
}

void glimmer_engine_reset_session(GlimmerEngine* eng, uint32_t sess) {
    if (!eng || sess >= eng->opts.max_batch) return;
    eng->h_session_pos[sess] = 0u;
    if (eng->d_seen_masks && eng->mask_words > 0u) {
        (void)cudaMemsetAsync(eng->d_seen_masks + (size_t)sess * eng->mask_words,
                              0, (size_t)eng->mask_words * sizeof(uint32_t), eng->stream);
    }
}

uint32_t glimmer_engine_session_pos(const GlimmerEngine* eng, uint32_t sess) {
    if (!eng || sess >= eng->opts.max_batch) return 0u;
    return eng->h_session_pos[sess];
}

bool glimmer_engine_set_session_pages(GlimmerEngine* eng, uint32_t sess,
                                      const int32_t* pages, uint32_t num_pages) {
    if (!eng || sess >= eng->opts.max_batch || num_pages > eng->max_pages_per_seq) return false;
    if (num_pages > 0u && !pages) return false;
    if (num_pages > 0u) {
        uint32_t max_page = 0u;
        for (uint32_t i = 0u; i < num_pages; ++i) {
            if (pages[i] < 0 || (uint32_t)pages[i] >= eng->kv_pool_pages) return false;
            if ((uint32_t)pages[i] > max_page) max_page = (uint32_t)pages[i];
        }
        if (!eng->ensure_full_pages_mapped(max_page + 1u, eng->stream)) return false;
        int32_t* dst_h = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
        std::memcpy(dst_h, pages, (size_t)num_pages * sizeof(int32_t));
        int32_t* dst_d = eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq;
        if (cudaMemcpyAsync(dst_d, pages, (size_t)num_pages * sizeof(int32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool glimmer_engine_copy_kv_page(GlimmerEngine* eng, int32_t dst_page, int32_t src_page) {
    if (!eng || dst_page < 0 || src_page < 0 ||
        (uint32_t)dst_page >= eng->kv_pool_pages || (uint32_t)src_page >= eng->kv_pool_pages) {
        return false;
    }
    if (eng->num_full_layers == 0u || dst_page == src_page) return true;
    const uint32_t need_pages = (uint32_t)std::max(dst_page, src_page) + 1u;
    if (!eng->ensure_full_pages_mapped(need_pages, eng->stream)) return false;
    const size_t bpp = eng->full_kv_bytes_per_page();
    uint8_t* k_base = static_cast<uint8_t*>(eng->full_k_slab.data());
    uint8_t* v_base = static_cast<uint8_t*>(eng->full_v_slab.data());
    return cudaMemcpyAsync(k_base + (size_t)dst_page * bpp, k_base + (size_t)src_page * bpp,
                           bpp, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess &&
           cudaMemcpyAsync(v_base + (size_t)dst_page * bpp, v_base + (size_t)src_page * bpp,
                           bpp, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
}

size_t glimmer_engine_snapshot_bytes(const GlimmerEngine* eng) {
    if (!eng) return 0u;
    return 2u * eng->swa_kv_bytes_per_slot();
}

GlimmerStateSnapshot* glimmer_engine_alloc_snapshot(GlimmerEngine* eng) {
    if (!eng) return nullptr;
    auto* snap = new GlimmerStateSnapshot();
    snap->num_swa_layers = eng->num_swa_layers;
    snap->sliding_window = eng->cfg.sliding_window;
    snap->kv_dim         = eng->cfg.kv_dim();
    const size_t bytes   = eng->swa_kv_bytes_per_slot();
    if (bytes > 0u) {
        if (cudaMalloc(&snap->d_swa_k, bytes) != cudaSuccess ||
            cudaMalloc(&snap->d_swa_v, bytes) != cudaSuccess) {
            glimmer_engine_free_snapshot(snap);
            return nullptr;
        }
    }
    return snap;
}

void glimmer_engine_free_snapshot(GlimmerStateSnapshot* snap) {
    if (!snap) return;
    if (snap->d_swa_k) (void)cudaFree(snap->d_swa_k);
    if (snap->d_swa_v) (void)cudaFree(snap->d_swa_v);
    delete snap;
}

bool glimmer_engine_save_snapshot(GlimmerEngine* eng, uint32_t sess, GlimmerStateSnapshot* snap) {
    if (!eng || !snap || sess >= eng->opts.max_batch) return false;
    const uint32_t pos = eng->h_session_pos[sess];
    snap->saved_pos = pos;
    if (eng->num_swa_layers == 0u || eng->cfg.sliding_window == 0u || pos == 0u) return true;
    if (!eng->ensure_swa_slot_mapped(sess, eng->stream)) return false;

    const uint32_t valid_rows = std::min(pos, eng->cfg.sliding_window);
    const size_t slot_elems   = (size_t)eng->num_swa_layers * eng->cfg.sliding_window * eng->cfg.kv_dim();
    const __nv_bfloat16* src_k = static_cast<const __nv_bfloat16*>(eng->swa_k_slab.data()) + (size_t)sess * slot_elems;
    const __nv_bfloat16* src_v = static_cast<const __nv_bfloat16*>(eng->swa_v_slab.data()) + (size_t)sess * slot_elems;

    if (valid_rows == eng->cfg.sliding_window) {
        const size_t bytes = slot_elems * sizeof(__nv_bfloat16);
        return cudaMemcpyAsync(snap->d_swa_k, src_k, bytes, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess &&
               cudaMemcpyAsync(snap->d_swa_v, src_v, bytes, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
    }
    const size_t pitch = (size_t)eng->cfg.sliding_window * eng->cfg.kv_dim() * sizeof(__nv_bfloat16);
    const size_t width = (size_t)valid_rows * eng->cfg.kv_dim() * sizeof(__nv_bfloat16);
    return cudaMemcpy2DAsync(snap->d_swa_k, pitch, src_k, pitch, width,
                             eng->num_swa_layers, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess &&
           cudaMemcpy2DAsync(snap->d_swa_v, pitch, src_v, pitch, width,
                             eng->num_swa_layers, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
}

bool glimmer_engine_restore_snapshot(GlimmerEngine* eng, uint32_t sess,
                                     const GlimmerStateSnapshot* snap,
                                     uint32_t restored_pos) {
    if (!eng || sess >= eng->opts.max_batch) return false;
    eng->h_session_pos[sess] = restored_pos;
    if (!snap || eng->num_swa_layers == 0u || eng->cfg.sliding_window == 0u || restored_pos == 0u) {
        return true;
    }
    if (!eng->ensure_swa_slot_mapped(sess, eng->stream)) return false;

    const uint32_t valid_rows = std::min(restored_pos, eng->cfg.sliding_window);
    const size_t slot_elems   = (size_t)eng->num_swa_layers * eng->cfg.sliding_window * eng->cfg.kv_dim();
    __nv_bfloat16* dst_k = static_cast<__nv_bfloat16*>(eng->swa_k_slab.data()) + (size_t)sess * slot_elems;
    __nv_bfloat16* dst_v = static_cast<__nv_bfloat16*>(eng->swa_v_slab.data()) + (size_t)sess * slot_elems;

    if (valid_rows == eng->cfg.sliding_window) {
        const size_t bytes = slot_elems * sizeof(__nv_bfloat16);
        return cudaMemcpyAsync(dst_k, snap->d_swa_k, bytes, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess &&
               cudaMemcpyAsync(dst_v, snap->d_swa_v, bytes, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
    }
    const size_t pitch = (size_t)eng->cfg.sliding_window * eng->cfg.kv_dim() * sizeof(__nv_bfloat16);
    const size_t width = (size_t)valid_rows * eng->cfg.kv_dim() * sizeof(__nv_bfloat16);
    return cudaMemcpy2DAsync(dst_k, pitch, snap->d_swa_k, pitch, width,
                             eng->num_swa_layers, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess &&
           cudaMemcpy2DAsync(dst_v, pitch, snap->d_swa_v, pitch, width,
                             eng->num_swa_layers, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
}
