/*
 * Bespoke SM121 CUDA Inference Engine for thinkingmachines/Inkling-2-Mini.
 *
 * Key architectural invariants:
 *   - 100% compile-time-specialized for Inkling-2-Mini (24 phys -> 48 logical layers,
 *     3x looped middle core L6..17 with MessageAttentionResidual & MessageGate,
 *     BlockAttentionResidual with normalized values, 40 sliding W=1024 + 8 full layers,
 *     static & dynamic k=4 short convolutions, zero RoPE + relative position bias + sinks,
 *     native NVFP4 L0..19 & MXFP8 L20..23 routed MoE 8/128, unpadded 200058 LM head).
 *   - 100% of hot weights, KV cache, and sconv states allocated via cudaMalloc (255 GB/s GB10).
 *   - Direct streaming load from model-00001-of-00001.safetensors (zero offline conversion).
 */

#include "dspark.h"
#include "inkling2_config.h"
#include "inkling2_dense_quant.h"
#include "inkling2_kernels.h"
#include "sparkles_json.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace sparkles::ink2;

namespace {

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "Inkling2 CUDA error %s:%d: %s\n",                    \
                         __FILE__, __LINE__, cudaGetErrorString(err__));               \
            return false;                                                              \
        }                                                                              \
    } while (0)

struct TensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0ull;
    uint64_t off_end   = 0ull;
};

struct SafetensorsReader {
    int fd = -1;
    uint64_t data_base = 0ull;
    std::unordered_map<std::string, TensorMeta> index;

    ~SafetensorsReader() {
        if (fd >= 0) ::close(fd);
    }

    bool open_file(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "Inkling2: cannot open %s\n", path.c_str());
            return false;
        }
        uint64_t hdr_len = 0ull;
        if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0ull || hdr_len > (128ull << 20)) {
            std::fprintf(stderr, "Inkling2: invalid safetensors header length\n");
            return false;
        }
        std::string hdr_json(hdr_len, '\0');
        size_t got = 0u;
        while (got < hdr_len) {
            ssize_t r = ::pread(fd, hdr_json.data() + got, hdr_len - got, (off_t)(8ull + got));
            if (r <= 0) return false;
            got += (size_t)r;
        }
        data_base = 8ull + hdr_len;

        sparkles::JsonValue root;
        std::string err;
        if (!sparkles::JsonParser::parse(hdr_json, root, &err) || !root.is_object()) {
            std::fprintf(stderr, "Inkling2: failed parsing safetensors JSON header: %s\n", err.c_str());
            return false;
        }
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            if (!kv.second.is_object()) continue;
            TensorMeta m;
            const auto* dt = kv.second.get("dtype");
            const auto* sh = kv.second.get("shape");
            const auto* of = kv.second.get("data_offsets");
            if (!dt || dt->type != sparkles::JsonValue::STRING || !of || of->type != sparkles::JsonValue::ARRAY || of->arr.size() != 2u) {
                continue;
            }
            m.dtype = dt->sval;
            if (sh && sh->type == sparkles::JsonValue::ARRAY) {
                for (const auto& sv : sh->arr) m.shape.push_back(sv.has_int64 ? sv.ival : (int64_t)sv.nval);
            }
            m.off_begin = of->arr[0].has_uint64 ? of->arr[0].uval : (uint64_t)of->arr[0].ival;
            m.off_end   = of->arr[1].has_uint64 ? of->arr[1].uval : (uint64_t)of->arr[1].ival;
            index.emplace(kv.first, std::move(m));
        }
        return true;
    }

    bool read_exact(uint64_t offset, void* dst, size_t nbytes) const {
        uint8_t* p = (uint8_t*)dst;
        size_t done = 0u;
        while (done < nbytes) {
            ssize_t r = ::pread(fd, p + done, nbytes - done, (off_t)(data_base + offset + done));
            if (r <= 0) return false;
            done += (size_t)r;
        }
        return true;
    }

    bool read_tensor_host(const std::string& name, std::vector<uint8_t>& buf, size_t max_bytes = 0u) const {
        auto it = index.find(name);
        if (it == index.end()) {
            std::fprintf(stderr, "Inkling2: missing tensor '%s'\n", name.c_str());
            return false;
        }
        size_t sz = (size_t)(it->second.off_end - it->second.off_begin);
        if (max_bytes > 0u && max_bytes < sz) sz = max_bytes;
        buf.resize(sz);
        return read_exact(it->second.off_begin, buf.data(), sz);
    }
};

struct CtrlWeights {
    __nv_bfloat16* down   = nullptr; /* [64, 4608] */
    __nv_bfloat16* forget = nullptr; /* [2304, 64] */
    __nv_bfloat16* gain   = nullptr; /* [2304, 64] */
};

struct PhysLayerWeights {
    bool is_full   = false;
    bool is_loop   = false;
    bool is_mxfp8  = false;
    Inkling2DenseMode dense_mode = INK2_DENSE_BF16;

    /* Attention projections (BF16 when dense_mode == INK2_DENSE_BF16) */
    __nv_bfloat16* wq_du          = nullptr; /* [3072, 2304] */
    __nv_bfloat16* wk_dv          = nullptr; /* [1024, 2304] */
    __nv_bfloat16* wv_dv          = nullptr; /* [1024, 2304] */
    __nv_bfloat16* wr_du          = nullptr; /* [384, 2304] */
    __nv_bfloat16* gate_attn      = nullptr; /* [3072, 2304] */
    __nv_bfloat16* wo_ud          = nullptr; /* [2304, 3072] */

    /* On-load quantized attention projections (FP8, NVFP4, or symmetric blk-128 INT8) */
    DenseFp8Weight   wq_fp8{}, wk_fp8{}, wv_fp8{}, wr_fp8{}, wgate_fp8{}, wo_fp8{};
    DenseNvfp4Weight wq_nvfp4{}, wk_nvfp4{}, wv_nvfp4{}, wr_nvfp4{}, wgate_nvfp4{}, wo_nvfp4{};
    DenseInt8Weight  wq_int8{}, wk_int8{}, wv_int8{}, wr_int8{}, wgate_int8{}, wo_int8{};

    __nv_bfloat16* attn_sink_proj = nullptr; /* [24, 2304] */
    __nv_bfloat16* rel_proj       = nullptr; /* [16, 1024] */
    __nv_bfloat16* q_clip_scale   = nullptr; /* [24, 128] */
    __nv_bfloat16* rel_clip_scale = nullptr; /* [24, 16] */

    /* Input & MLP norms (BF16) */
    __nv_bfloat16* attn_norm    = nullptr; /* sliding only */
    __nv_bfloat16* q_input_norm = nullptr; /* full only */
    __nv_bfloat16* k_input_norm = nullptr; /* full only */
    __nv_bfloat16* v_input_norm = nullptr; /* full only */
    __nv_bfloat16* mlp_norm     = nullptr; /* [2304] */

    /* Short convolutions */
    float*         attn_sconv   = nullptr; /* [2304, 4] FP32 */
    float*         mlp_sconv    = nullptr; /* [2304, 4] FP32 */
    float*         k_sconv_stat = nullptr; /* sliding: [1024, 4] FP32 */
    float*         v_sconv_stat = nullptr; /* sliding: [1024, 4] FP32 */
    __nv_bfloat16* k_sconv_sw   = nullptr; /* full: [4, 1024] BF16 */
    __nv_bfloat16* k_sconv_wp   = nullptr; /* full: [32, 2304] BF16 */
    __nv_bfloat16* v_sconv_sw   = nullptr; /* full: [4, 1024] BF16 */
    __nv_bfloat16* v_sconv_wp   = nullptr; /* full: [32, 2304] BF16 */

    /* AttnRes queries (FP32) */
    float* attn_res_q = nullptr; /* L>0: [2304] sliding or [3, 2304] full */
    float* mlp_res_q  = nullptr; /* [2304] */

    /* Loop controllers (L6..17 only): 0=q(attn), 1=k, 2=v, 3=mlp */
    CtrlWeights ctrl[4];

    /* MoE Router */
    __nv_bfloat16* router_w    = nullptr; /* [128, 2304] */
    float*         router_bias = nullptr; /* [128] FP32 */

    /* MoE Experts (NVFP4 if !is_mxfp8, MXFP8 if is_mxfp8) */
    uint8_t* w13        = nullptr;
    uint8_t* w13_scale  = nullptr;
    float*   w13_factor = nullptr; /* NVFP4 only: [128] */
    uint8_t* w2         = nullptr;
    uint8_t* w2_scale   = nullptr;
    float*   w2_factor  = nullptr; /* NVFP4 only: [128] */
};

struct LogicalLayerMap {
    uint32_t phys_idx = 0u;
    bool     is_full  = false;
    uint32_t sub_idx  = 0u; /* 0..7 if full, 0..39 if sliding */
};

/* Per-logical-layer sconv state offsets (in floats):
 *   k: 3*1024 = 3072, v: 3*1024 = 3072, attn: 3*2304 = 6912, mlp: 3*2304 = 6912 -> total 19968 floats */
static constexpr uint32_t SCONV_K_OFF      = 0u;
static constexpr uint32_t SCONV_V_OFF      = 3072u;
static constexpr uint32_t SCONV_ATTN_OFF   = 6144u;
static constexpr uint32_t SCONV_MLP_OFF    = 13056u;
static constexpr uint32_t SCONV_LAYER_FLOATS = 19968u;
static constexpr uint32_t SCONV_SLOT_FLOATS  = INK2_N_LOGICAL * SCONV_LAYER_FLOATS;

/* Per-logical-layer verify_in layout (BF16) for transactional M=8 sconv rollback:
 *   K[8,1024] @ 0, V[8,1024] @ 8192, ATTN[8,2304] @ 16384, MLP[8,2304] @ 34816 -> 53248 elems */
static constexpr uint32_t SCONV_VIN_K_OFF      = 0u;
static constexpr uint32_t SCONV_VIN_V_OFF      = 8192u;
static constexpr uint32_t SCONV_VIN_ATTN_OFF   = 16384u;
static constexpr uint32_t SCONV_VIN_MLP_OFF    = 34816u;
static constexpr uint32_t SCONV_VIN_LAYER_ELEMS = 53248u;

static inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

} /* anonymous namespace */

struct Inkling2StateSnapshot {
    float*         d_sconv_state = nullptr; /* [SCONV_SLOT_FLOATS] FP32 */
    __nv_bfloat16* d_swa_k       = nullptr; /* [40 * 1024 * 8 * 128] BF16 */
    __nv_bfloat16* d_swa_v       = nullptr; /* [40 * 1024 * 8 * 128] BF16 */
};

struct Inkling2Engine {
    Inkling2RuntimeOptions opts{};
    cudaStream_t           stream = nullptr;
    cublasHandle_t         cublas = nullptr;
    size_t                 gpu_alloc_bytes = 0u;
    std::vector<void*>     gpu_allocs;

    LogicalLayerMap log_map[INK2_N_LOGICAL];

    /* Global weights (cudaMalloc) */
    __nv_bfloat16* d_embed       = nullptr; /* [201024, 2304] */
    __nv_bfloat16* d_embed_norm  = nullptr; /* [2304] */
    __nv_bfloat16* d_final_norm  = nullptr; /* [2304] */
    __nv_bfloat16*  d_unembed      = nullptr; /* [200058, 2304] BF16 (when BF16 unembed or DSpark BF16 borrow) */
    DenseFp8Weight  d_unembed_fp8{};          /* [200058, 2304] FP8  (when unembed_is_fp8) */
    DenseInt8Weight d_unembed_int8{};         /* [200058, 2304] INT8 (when unembed_is_int8) */
    bool            unembed_is_fp8  = false;
    bool            unembed_is_int8 = false;
    __nv_bfloat16*  d_deq_scratch   = nullptr; /* [3072 * 2304] L2-hot BF16 dequant scratch (when dense_mode != BF16) */
    float*         d_output_res_q = nullptr; /* [2304] FP32 */
    float*         d_msg_queries  = nullptr; /* [12, 4, 2304] FP32 */
    PhysLayerWeights layers[INK2_N_PHYS];

    /* KV Cache & Recurrent sconv States */
    uint32_t kv_pool_pages     = 0u;
    uint32_t max_pages_per_seq = 0u;
    __nv_bfloat16* d_full_k    = nullptr; /* [kv_pool_pages, 8, 16, 8, 128] */
    __nv_bfloat16* d_full_v    = nullptr;
    __nv_bfloat16* d_swa_k     = nullptr; /* [max_batch, 40, 1024, 8, 128] */
    __nv_bfloat16* d_swa_v     = nullptr;
    float*         d_sconv     = nullptr; /* [max_batch, SCONV_SLOT_FLOATS] */

    int32_t* d_page_tables = nullptr; /* [max_batch, max_pages_per_seq] */
    std::vector<uint32_t> h_session_pos;
    std::vector<int32_t>  h_page_tables;

    /* Scratch buffers sized for max_M = max(prefill_chunk, max_batch) */
    uint32_t max_M = 1u;
    int32_t*       d_tok_in     = nullptr; /* [max_M] */
    uint32_t*      d_pos_in     = nullptr; /* [max_M] */
    uint32_t*      d_slot_in    = nullptr; /* [max_M] */
    int32_t*       d_tok_out    = nullptr; /* [max_M] */

    /* Block residual state slots [max_M, H] BF16:
     *   b0 (pre-L0), b1 (pre-L6), b2 (pre-L12), b3 (pre-L18), plus prev_b2 & prev_h18 & pre_loop_h */
    __nv_bfloat16* d_h_cur      = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_h_next     = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_b0         = nullptr;
    __nv_bfloat16* d_b1         = nullptr;
    __nv_bfloat16* d_b2         = nullptr;
    __nv_bfloat16* d_b3         = nullptr;
    __nv_bfloat16* d_pre_loop_h = nullptr;
    __nv_bfloat16* d_prev_b2    = nullptr;
    __nv_bfloat16* d_prev_h18   = nullptr;

    float*         d_res_f32    = nullptr; /* [max_M, H] */
    float*         d_attn_in    = nullptr; /* [3, max_M, H] FP32 */
    float*         d_mlp_in     = nullptr; /* [max_M, H] FP32 */
    float*         d_msgs       = nullptr; /* [4, max_M, H] FP32 */
    float*         d_gate_out   = nullptr; /* [max_M, H] FP32 */
    __nv_bfloat16* d_cat_normed = nullptr; /* [max_M, 2*H] BF16 */
    float*         d_gate_z     = nullptr; /* [max_M, 64] FP32 */

    __nv_bfloat16* d_q_normed   = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_k_normed   = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_v_normed   = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_q_proj     = nullptr; /* [max_M, 3072] */
    __nv_bfloat16* d_q_ready    = nullptr; /* [max_M, 3072] */
    __nv_bfloat16* d_k_proj     = nullptr; /* [max_M, 1024] */
    __nv_bfloat16* d_k_conv     = nullptr; /* [max_M, 1024] */
    __nv_bfloat16* d_v_proj     = nullptr; /* [max_M, 1024] */
    __nv_bfloat16* d_v_conv     = nullptr; /* [max_M, 1024] */
    float*         d_dyn_w      = nullptr; /* [max_M, 32] */
    __nv_bfloat16* d_r_proj     = nullptr; /* [max_M, 384] */
    __nv_bfloat16* d_r_ready    = nullptr; /* [max_M, 384] */
    __nv_bfloat16* d_rel_logits = nullptr; /* [max_M, 24, 1024] */
    float*         d_sinks      = nullptr; /* [max_M, 24] */
    __nv_bfloat16* d_attn_gate  = nullptr; /* [max_M, 3072] */
    __nv_bfloat16* d_attn_out   = nullptr; /* [max_M, 3072] */
    __nv_bfloat16* d_wo_out     = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_attn_conv  = nullptr; /* [max_M, H] */

    __nv_bfloat16* d_mlp_normed = nullptr; /* [max_M, H] */
    float*         d_r_scores   = nullptr; /* [max_M, 128] */
    float*         d_r_biased   = nullptr; /* [max_M, 128] */
    int32_t*       d_top_idx    = nullptr; /* [max_M, 8] */
    float*         d_top_w      = nullptr; /* [max_M, 8] */
    __nv_bfloat16* d_moe_act    = nullptr; /* [max_M, 8, 1152] */
    __nv_bfloat16* d_moe_out    = nullptr; /* [max_M, H] */
    __nv_bfloat16* d_mlp_conv   = nullptr; /* [max_M, H] */

    float*         d_logits     = nullptr; /* [max_batch_logits, 200058] */
    float*         d_argmax_v   = nullptr; /* [max_batch_logits, 64] */
    int32_t*       d_argmax_i   = nullptr; /* [max_batch_logits, 64] */
    uint32_t       max_logits_M = 0u;

    /* Captured CUDA Graphs for decode (B=1 greedy and B=1 logits) */
    cudaGraph_t     c1_greedy_graph = nullptr;
    cudaGraphExec_t c1_greedy_exec  = nullptr;
    cudaGraph_t     c1_logits_graph = nullptr;
    cudaGraphExec_t c1_logits_exec  = nullptr;

    /* DSpark Block-8 RNN speculative drafter & transactional M=8 rollback buffers (slot 0) */
    inkling2::DSparkState* dspark = nullptr;
    bool                   dspark_slot0_valid = false;
    uint32_t               dspark_slot0_pos   = 0u;
    __nv_bfloat16*         d_dspark_taps[4]   = {nullptr, nullptr, nullptr, nullptr}; /* [4, max_M, H] */
    __nv_bfloat16*         d_sconv_verify_in  = nullptr; /* [48, 53248] BF16 (5.11 MB) */
    __nv_bfloat16*         d_swa_verify_k     = nullptr; /* [40, 8, 1024] BF16 (0.655 MB) */
    __nv_bfloat16*         d_swa_verify_v     = nullptr; /* [40, 8, 1024] BF16 (0.655 MB) */
    float*                 d_dspark_draft_logits = nullptr; /* [7, V] FP32 lazy (stochastic only) */
    float*                 d_dspark_draft_probs  = nullptr; /* [7] FP32 lazy (stochastic only) */
    cudaEvent_t            ev_spec_t0         = nullptr;
    cudaEvent_t            ev_spec_t1         = nullptr;
    cudaEvent_t            ev_spec_t2         = nullptr;
    uint64_t               dspark_rng_counter = 0ull;

    void* alloc_gpu(size_t bytes) {
        if (bytes == 0u) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            std::fprintf(stderr, "Inkling2: cudaMalloc(%zu B) failed\n", bytes);
            return nullptr;
        }
        gpu_alloc_bytes += bytes;
        gpu_allocs.push_back(p);
        return p;
    }

    template <typename T>
    T* upload_tensor(const SafetensorsReader& st, const std::string& name,
                     std::vector<uint8_t>& host_buf, size_t max_bytes = 0u) {
        if (!st.read_tensor_host(name, host_buf, max_bytes)) return nullptr;
        T* dp = (T*)alloc_gpu(host_buf.size());
        if (!dp) return nullptr;
        if (cudaMemcpy(dp, host_buf.data(), host_buf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            return nullptr;
        }
        return dp;
    }

    float* upload_bf16_as_f32(const SafetensorsReader& st, const std::string& name,
                              std::vector<uint8_t>& host_buf) {
        if (!st.read_tensor_host(name, host_buf)) return nullptr;
        size_t n = host_buf.size() / 2u;
        std::vector<float> f32(n);
        const uint16_t* src = (const uint16_t*)host_buf.data();
        for (size_t i = 0u; i < n; ++i) f32[i] = bf16_bits_to_f32(src[i]);
        float* dp = (float*)alloc_gpu(n * sizeof(float));
        if (!dp) return nullptr;
        if (cudaMemcpy(dp, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            return nullptr;
        }
        return dp;
    }

    bool upload_dense_fp8(const SafetensorsReader& st, const std::string& name,
                          uint32_t N, uint32_t K,
                          std::vector<uint8_t>& host_buf,
                          __nv_bfloat16* d_stage, size_t stage_bytes,
                          DenseFp8Weight& out) {
        auto it = st.index.find(name);
        if (it == st.index.end()) {
            std::fprintf(stderr, "Inkling2: missing tensor '%s'\n", name.c_str());
            return false;
        }
        const size_t row_bytes = (size_t)K * sizeof(__nv_bfloat16);
        const size_t total_need = (size_t)N * row_bytes;
        const size_t avail = (size_t)(it->second.off_end - it->second.off_begin);
        if (avail < total_need) {
            std::fprintf(stderr, "Inkling2: tensor '%s' too small (%zu < %zu)\n", name.c_str(), avail, total_need);
            return false;
        }
        out.data  = (uint8_t*)alloc_gpu((size_t)N * K);
        out.scale = (float*)alloc_gpu((size_t)N * sizeof(float));
        out.N = N;
        out.K = K;
        if (!out.data || !out.scale) return false;

        const uint32_t max_rows = std::max(1u, (uint32_t)(stage_bytes / row_bytes));
        for (uint32_t r0 = 0u; r0 < N; r0 += max_rows) {
            const uint32_t rc = std::min(max_rows, N - r0);
            const size_t cbytes = (size_t)rc * row_bytes;
            host_buf.resize(cbytes);
            if (!st.read_exact(it->second.off_begin + (uint64_t)r0 * row_bytes, host_buf.data(), cbytes)) {
                return false;
            }
            if (cudaMemcpyAsync(d_stage, host_buf.data(), cbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return false;
            }
            launch_quantize_bf16_to_fp8(d_stage, out.data + (size_t)r0 * K, out.scale + r0, rc, K, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }
        return true;
    }

    bool upload_dense_nvfp4(const SafetensorsReader& st, const std::string& name,
                            uint32_t N, uint32_t K,
                            std::vector<uint8_t>& host_buf,
                            __nv_bfloat16* d_stage, size_t stage_bytes,
                            DenseNvfp4Weight& out) {
        auto it = st.index.find(name);
        if (it == st.index.end()) {
            std::fprintf(stderr, "Inkling2: missing tensor '%s'\n", name.c_str());
            return false;
        }
        const size_t row_bytes = (size_t)K * sizeof(__nv_bfloat16);
        const size_t total_need = (size_t)N * row_bytes;
        const size_t avail = (size_t)(it->second.off_end - it->second.off_begin);
        if (avail < total_need) {
            std::fprintf(stderr, "Inkling2: tensor '%s' too small (%zu < %zu)\n", name.c_str(), avail, total_need);
            return false;
        }
        out.data        = (uint8_t*)alloc_gpu((size_t)N * (K / 2u));
        out.scale       = (uint8_t*)alloc_gpu((size_t)N * (K / 16u));
        out.outer_scale = (float*)alloc_gpu((size_t)N * sizeof(float));
        out.N = N;
        out.K = K;
        if (!out.data || !out.scale || !out.outer_scale) return false;

        const uint32_t max_rows = std::max(1u, (uint32_t)(stage_bytes / row_bytes));
        for (uint32_t r0 = 0u; r0 < N; r0 += max_rows) {
            const uint32_t rc = std::min(max_rows, N - r0);
            const size_t cbytes = (size_t)rc * row_bytes;
            host_buf.resize(cbytes);
            if (!st.read_exact(it->second.off_begin + (uint64_t)r0 * row_bytes, host_buf.data(), cbytes)) {
                return false;
            }
            if (cudaMemcpyAsync(d_stage, host_buf.data(), cbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return false;
            }
            launch_quantize_bf16_to_nvfp4(d_stage,
                                          out.data + (size_t)r0 * (K / 2u),
                                          out.scale + (size_t)r0 * (K / 16u),
                                          out.outer_scale + r0,
                                          rc, K, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }
        return true;
    }

    bool upload_dense_int8(const SafetensorsReader& st, const std::string& name,
                           uint32_t N, uint32_t K,
                           std::vector<uint8_t>& host_buf,
                           __nv_bfloat16* d_stage, size_t stage_bytes,
                           DenseInt8Weight& out) {
        auto it = st.index.find(name);
        if (it == st.index.end()) {
            std::fprintf(stderr, "Inkling2: missing tensor '%s'\n", name.c_str());
            return false;
        }
        const size_t row_bytes = (size_t)K * sizeof(__nv_bfloat16);
        const size_t total_need = (size_t)N * row_bytes;
        const size_t avail = (size_t)(it->second.off_end - it->second.off_begin);
        if (avail < total_need) {
            std::fprintf(stderr, "Inkling2: tensor '%s' too small (%zu < %zu)\n", name.c_str(), avail, total_need);
            return false;
        }
        const uint32_t nblks = K / 128u;
        out.data  = (int8_t*)alloc_gpu((size_t)N * K);
        out.scale = (float*)alloc_gpu((size_t)N * nblks * sizeof(float));
        out.N = N;
        out.K = K;
        if (!out.data || !out.scale) return false;

        const uint32_t max_rows = std::max(1u, (uint32_t)(stage_bytes / row_bytes));
        for (uint32_t r0 = 0u; r0 < N; r0 += max_rows) {
            const uint32_t rc = std::min(max_rows, N - r0);
            const size_t cbytes = (size_t)rc * row_bytes;
            host_buf.resize(cbytes);
            if (!st.read_exact(it->second.off_begin + (uint64_t)r0 * row_bytes, host_buf.data(), cbytes)) {
                return false;
            }
            if (cudaMemcpyAsync(d_stage, host_buf.data(), cbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return false;
            }
            launch_quantize_bf16_to_int8(d_stage,
                                         out.data + (size_t)r0 * K,
                                         out.scale + (size_t)r0 * nblks,
                                         rc, K, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }
        return true;
    }

    bool gemm_bf16_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y,
                        uint32_t M, uint32_t N, uint32_t K) {
        if (M == 1u) {
            launch_bf16_gemv_bf16(x, w, y, 1u, N, K, stream);
            return true;
        }
        if (M <= 8u && (K == 2304u || K == 3072u || K == 4608u)) {
            launch_bf16_gemm_small_bf16(x, w, y, M, N, K, stream);
            return true;
        }
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)N, (int)M, (int)K,
            &alpha,
            w, CUDA_R_16BF, (int)K,
            x, CUDA_R_16BF, (int)K,
            &beta,
            y, CUDA_R_16BF, (int)N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool gemm_bf16_f32(const __nv_bfloat16* x, const __nv_bfloat16* w, float* y,
                       uint32_t M, uint32_t N, uint32_t K) {
        if (M == 1u) {
            launch_bf16_gemv_f32(x, w, y, 1u, N, K, stream);
            return true;
        }
        if (M <= 8u && (K == 2304u || K == 3072u || K == 4608u)) {
            launch_bf16_gemm_small_f32(x, w, y, M, N, K, stream);
            return true;
        }
        const float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)N, (int)M, (int)K,
            &alpha,
            w, CUDA_R_16BF, (int)K,
            x, CUDA_R_16BF, (int)K,
            &beta,
            y, CUDA_R_32F, (int)N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool gemm_fp8_bf16(const __nv_bfloat16* x, const DenseFp8Weight& w, __nv_bfloat16* y, uint32_t M) {
        if (M == 1u) {
            launch_fp8_gemv_bf16(x, w.data, w.scale, y, 1u, w.N, w.K, stream);
            return true;
        }
        if (M <= 8u && (w.K == 2304u || w.K == 3072u)) {
            launch_fp8_gemm_small_bf16(x, w.data, w.scale, y, M, w.N, w.K, stream);
            return true;
        }
        launch_dequant_fp8_to_bf16(w.data, w.scale, d_deq_scratch, w.N, w.K, stream);
        return gemm_bf16_bf16(x, d_deq_scratch, y, M, w.N, w.K);
    }

    bool gemm_nvfp4_bf16(const __nv_bfloat16* x, const DenseNvfp4Weight& w, __nv_bfloat16* y, uint32_t M) {
        if (M == 1u) {
            launch_nvfp4_gemv_bf16(x, w.data, w.scale, w.outer_scale, y, 1u, w.N, w.K, stream);
            return true;
        }
        launch_dequant_nvfp4_to_bf16(w.data, w.scale, w.outer_scale, d_deq_scratch, w.N, w.K, stream);
        return gemm_bf16_bf16(x, d_deq_scratch, y, M, w.N, w.K);
    }

    bool gemm_int8_bf16(const __nv_bfloat16* x, const DenseInt8Weight& w, __nv_bfloat16* y, uint32_t M) {
        if (M == 1u) {
            launch_int8_gemv_bf16(x, w.data, w.scale, y, 1u, w.N, w.K, stream);
            return true;
        }
        if (M <= 8u && (w.K == 2304u || w.K == 3072u)) {
            launch_int8_gemm_small_bf16(x, w.data, w.scale, y, M, w.N, w.K, stream);
            return true;
        }
        launch_dequant_int8_to_bf16(w.data, w.scale, d_deq_scratch, w.N, w.K, stream);
        return gemm_bf16_bf16(x, d_deq_scratch, y, M, w.N, w.K);
    }

    bool gemm_unembed_f32(const __nv_bfloat16* x, float* y, uint32_t M) {
        if (!unembed_is_fp8 && !unembed_is_int8) {
            return gemm_bf16_f32(x, d_unembed, y, M, INK2_VOCAB_UNPADDED, INK2_H);
        }
        if (unembed_is_int8) {
            if (M == 1u) {
                launch_int8_gemv_f32(x, d_unembed_int8.data, d_unembed_int8.scale,
                                     y, 1u, INK2_VOCAB_UNPADDED, INK2_H, stream);
                return true;
            }
            if (M <= 8u) {
                launch_int8_gemm_small_f32(x, d_unembed_int8.data, d_unembed_int8.scale,
                                           y, M, INK2_VOCAB_UNPADDED, INK2_H, stream);
                return true;
            }
            const float alpha = 1.0f, beta = 0.0f;
            constexpr uint32_t N_TILE = 3072u;
            constexpr uint32_t NBLKS  = INK2_H / 128u;
            for (uint32_t n0 = 0u; n0 < INK2_VOCAB_UNPADDED; n0 += N_TILE) {
                const uint32_t nc = std::min(N_TILE, INK2_VOCAB_UNPADDED - n0);
                launch_dequant_int8_to_bf16(d_unembed_int8.data + (size_t)n0 * INK2_H,
                                            d_unembed_int8.scale + (size_t)n0 * NBLKS,
                                            d_deq_scratch, nc, INK2_H, stream);
                cublasStatus_t st = cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    (int)nc, (int)M, (int)INK2_H,
                    &alpha,
                    d_deq_scratch, CUDA_R_16BF, (int)INK2_H,
                    x, CUDA_R_16BF, (int)INK2_H,
                    &beta,
                    y + n0, CUDA_R_32F, (int)INK2_VOCAB_UNPADDED,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) return false;
            }
            return true;
        }
        if (M == 1u) {
            launch_fp8_gemv_f32(x, d_unembed_fp8.data, d_unembed_fp8.scale,
                                y, 1u, INK2_VOCAB_UNPADDED, INK2_H, stream);
            return true;
        }
        if (M <= 8u) {
            launch_fp8_gemm_small_f32(x, d_unembed_fp8.data, d_unembed_fp8.scale,
                                      y, M, INK2_VOCAB_UNPADDED, INK2_H, stream);
            return true;
        }
        /* Tiled L2-hot dequant (3072 rows = 14.16 MB) + cuBLAS Tensor Core GEMM for batched M > 1 */
        const float alpha = 1.0f, beta = 0.0f;
        constexpr uint32_t N_TILE = 3072u;
        for (uint32_t n0 = 0u; n0 < INK2_VOCAB_UNPADDED; n0 += N_TILE) {
            const uint32_t nc = std::min(N_TILE, INK2_VOCAB_UNPADDED - n0);
            launch_dequant_fp8_to_bf16(d_unembed_fp8.data + (size_t)n0 * INK2_H,
                                       d_unembed_fp8.scale + n0,
                                       d_deq_scratch, nc, INK2_H, stream);
            cublasStatus_t st = cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)nc, (int)M, (int)INK2_H,
                &alpha,
                d_deq_scratch, CUDA_R_16BF, (int)INK2_H,
                x, CUDA_R_16BF, (int)INK2_H,
                &beta,
                y + n0, CUDA_R_32F, (int)INK2_VOCAB_UNPADDED,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) return false;
        }
        return true;
    }

    bool run_message_gate(const CtrlWeights& c, const float* h, const float* m_vec,
                          float* out, uint32_t M) {
        launch_message_gate_prep(h, m_vec, d_cat_normed, M, stream);
        if (!gemm_bf16_f32(d_cat_normed, c.down, d_gate_z, M, INK2_GATE_RANK, 2u * INK2_H)) return false;
        launch_message_gate_apply(h, m_vec, d_gate_z, c.forget, c.gain, out, M, stream);
        return true;
    }

    bool run_single_logical_layer(uint32_t log_idx,
                                  uint32_t M,
                                  bool is_prefill,
                                  uint32_t prefill_sess,
                                  uint32_t prefill_start_pos,
                                  const uint32_t* d_slot_ids,
                                  const uint32_t* d_pos,
                                  const __nv_bfloat16** block_ptrs,
                                  uint32_t& num_blocks,
                                  bool has_messages,
                                  bool is_verify_m8 = false) {
        const LogicalLayerMap& lm = log_map[log_idx];
        const uint32_t L = lm.phys_idx;
        const PhysLayerWeights& lw = layers[L];
        const bool is_boundary = (L % 6u == 0u);
        const uint32_t sconv_base = log_idx * SCONV_LAYER_FLOATS;
        const size_t n_h = (size_t)M * INK2_H;
        __nv_bfloat16* vin_base = is_verify_m8
            ? (d_sconv_verify_in + (size_t)log_idx * SCONV_VIN_LAYER_ELEMS)
            : nullptr;

        /* 1. BlockAttentionResidual (+ MessageGate if pass 1/2) + RMSNorm */
        if (L == 0u) {
            launch_rmsnorm_bf16_to_bf16(d_h_cur, lw.attn_norm, d_q_normed, M, stream);
        } else if (!has_messages) {
            if (lw.is_full) {
                launch_block_attn_res_3q_rmsnorm(block_ptrs, num_blocks, d_h_cur, lw.attn_res_q,
                                                 lw.q_input_norm, lw.k_input_norm, lw.v_input_norm,
                                                 d_q_normed, d_k_normed, d_v_normed, M, stream);
            } else {
                launch_block_attn_res_rmsnorm(block_ptrs, num_blocks, nullptr, d_h_cur,
                                              lw.attn_res_q, lw.attn_norm, d_q_normed, M, stream);
            }
        } else {
            const uint32_t nq = lw.is_full ? 3u : 1u;
            launch_block_attn_res(block_ptrs, num_blocks, nullptr, d_h_cur,
                                  lw.attn_res_q, nq, d_attn_in, M, stream);
            const float* q_msg = d_msgs + 0u * n_h;
            const float* k_msg = d_msgs + 1u * n_h;
            const float* v_msg = d_msgs + 2u * n_h;
            const float* q_h = d_attn_in + 0u * n_h;
            const float* k_h = lw.is_full ? (d_attn_in + 1u * n_h) : q_h;
            const float* v_h = lw.is_full ? (d_attn_in + 2u * n_h) : q_h;

            if (!run_message_gate(lw.ctrl[0], q_h, q_msg, d_gate_out, M)) return false;
            launch_rmsnorm_f32_to_bf16(d_gate_out, lw.is_full ? lw.q_input_norm : lw.attn_norm,
                                       d_q_normed, M, stream);

            if (!run_message_gate(lw.ctrl[1], k_h, k_msg, d_gate_out, M)) return false;
            launch_rmsnorm_f32_to_bf16(d_gate_out, lw.is_full ? lw.k_input_norm : lw.attn_norm,
                                       d_k_normed, M, stream);

            if (!run_message_gate(lw.ctrl[2], v_h, v_msg, d_gate_out, M)) return false;
            launch_rmsnorm_f32_to_bf16(d_gate_out, lw.is_full ? lw.v_input_norm : lw.attn_norm,
                                       d_v_normed, M, stream);
        }

        const __nv_bfloat16* k_in_ptr = (lw.is_full || has_messages) ? d_k_normed : d_q_normed;
        const __nv_bfloat16* v_in_ptr = (lw.is_full || has_messages) ? d_v_normed : d_q_normed;

        /* 2. Q / K / V / Rel / Sink / Gate projections + K & V short convolutions */
        if (M == 1u && !is_prefill) {
            if (!lw.is_full && !has_messages) {
                /* 6-way fused GEMV on shared d_q_normed -> 1 launch instead of 6! */
                if (lw.dense_mode == INK2_DENSE_BF16) {
                    launch_bf16_gemv_attn_fused(d_q_normed, lw.wq_du, lw.wr_du, lw.gate_attn, lw.attn_sink_proj,
                                                lw.wk_dv, lw.wv_dv,
                                                d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, stream);
                } else if (lw.dense_mode == INK2_DENSE_FP8) {
                    launch_fp8_gemv_attn_fused(d_q_normed, lw.wq_fp8, lw.wr_fp8, lw.wgate_fp8, lw.attn_sink_proj,
                                               &lw.wk_fp8, &lw.wv_fp8,
                                               d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, stream);
                } else if (lw.dense_mode == INK2_DENSE_INT8) {
                    launch_int8_gemv_attn_fused(d_q_normed, lw.wq_int8, lw.wr_int8, lw.wgate_int8, lw.attn_sink_proj,
                                                &lw.wk_int8, &lw.wv_int8,
                                                d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, stream);
                } else {
                    launch_nvfp4_gemv_attn_fused(d_q_normed, lw.wq_nvfp4,
                                                 lw.wr_nvfp4.data ? &lw.wr_nvfp4 : nullptr,
                                                 lw.wr_fp8.data   ? &lw.wr_fp8   : nullptr,
                                                 lw.wgate_nvfp4, lw.attn_sink_proj,
                                                 &lw.wk_nvfp4, &lw.wv_nvfp4,
                                                 d_q_proj, d_r_proj, d_attn_gate, d_sinks, d_k_proj, d_v_proj, stream);
                }
                launch_static_sconv_decode(d_k_proj, lw.k_sconv_stat,
                                           d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_K_OFF,
                                           d_slot_ids, d_k_conv, 1u, INK2_KV_DIM, stream);
                launch_static_sconv_decode(d_v_proj, lw.v_sconv_stat,
                                           d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_V_OFF,
                                           d_slot_ids, d_v_conv, 1u, INK2_KV_DIM, stream);
            } else {
                /* 4-way fused Q+R+Gate+Sink on d_q_normed */
                if (lw.dense_mode == INK2_DENSE_BF16) {
                    launch_bf16_gemv_attn_fused(d_q_normed, lw.wq_du, lw.wr_du, lw.gate_attn, lw.attn_sink_proj,
                                                nullptr, nullptr,
                                                d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, stream);
                } else if (lw.dense_mode == INK2_DENSE_FP8) {
                    launch_fp8_gemv_attn_fused(d_q_normed, lw.wq_fp8, lw.wr_fp8, lw.wgate_fp8, lw.attn_sink_proj,
                                               nullptr, nullptr,
                                               d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, stream);
                } else if (lw.dense_mode == INK2_DENSE_INT8) {
                    launch_int8_gemv_attn_fused(d_q_normed, lw.wq_int8, lw.wr_int8, lw.wgate_int8, lw.attn_sink_proj,
                                                nullptr, nullptr,
                                                d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, stream);
                } else {
                    launch_nvfp4_gemv_attn_fused(d_q_normed, lw.wq_nvfp4,
                                                 lw.wr_nvfp4.data ? &lw.wr_nvfp4 : nullptr,
                                                 lw.wr_fp8.data   ? &lw.wr_fp8   : nullptr,
                                                 lw.wgate_nvfp4, lw.attn_sink_proj,
                                                 nullptr, nullptr,
                                                 d_q_proj, d_r_proj, d_attn_gate, d_sinks, nullptr, nullptr, stream);
                }
                if (lw.is_full) {
                    if (lw.dense_mode == INK2_DENSE_BF16) {
                        launch_bf16_gemv_kv_dynw_fused(k_in_ptr, lw.wk_dv, lw.k_sconv_wp, d_k_proj, d_dyn_w, stream);
                    } else if (lw.dense_mode == INK2_DENSE_FP8) {
                        launch_fp8_gemv_kv_dynw_fused(k_in_ptr, lw.wk_fp8, lw.k_sconv_wp, d_k_proj, d_dyn_w, stream);
                    } else if (lw.dense_mode == INK2_DENSE_INT8) {
                        launch_int8_gemv_kv_dynw_fused(k_in_ptr, lw.wk_int8, lw.k_sconv_wp, d_k_proj, d_dyn_w, stream);
                    } else {
                        launch_nvfp4_gemv_kv_dynw_fused(k_in_ptr, lw.wk_nvfp4, lw.k_sconv_wp, d_k_proj, d_dyn_w, stream);
                    }
                    launch_dynamic_sconv_decode(d_k_proj, d_dyn_w, lw.k_sconv_sw,
                                                d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_K_OFF,
                                                d_slot_ids, d_k_conv, 1u, stream);
                    if (lw.dense_mode == INK2_DENSE_BF16) {
                        launch_bf16_gemv_kv_dynw_fused(v_in_ptr, lw.wv_dv, lw.v_sconv_wp, d_v_proj, d_dyn_w, stream);
                    } else if (lw.dense_mode == INK2_DENSE_FP8) {
                        launch_fp8_gemv_kv_dynw_fused(v_in_ptr, lw.wv_fp8, lw.v_sconv_wp, d_v_proj, d_dyn_w, stream);
                    } else if (lw.dense_mode == INK2_DENSE_INT8) {
                        launch_int8_gemv_kv_dynw_fused(v_in_ptr, lw.wv_int8, lw.v_sconv_wp, d_v_proj, d_dyn_w, stream);
                    } else {
                        launch_nvfp4_gemv_kv_dynw_fused(v_in_ptr, lw.wv_nvfp4, lw.v_sconv_wp, d_v_proj, d_dyn_w, stream);
                    }
                    launch_dynamic_sconv_decode(d_v_proj, d_dyn_w, lw.v_sconv_sw,
                                                d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_V_OFF,
                                                d_slot_ids, d_v_conv, 1u, stream);
                } else {
                    if (lw.dense_mode == INK2_DENSE_BF16) {
                        if (!gemm_bf16_bf16(k_in_ptr, lw.wk_dv, d_k_proj, 1u, INK2_KV_DIM, INK2_H)) return false;
                        if (!gemm_bf16_bf16(v_in_ptr, lw.wv_dv, d_v_proj, 1u, INK2_KV_DIM, INK2_H)) return false;
                    } else if (lw.dense_mode == INK2_DENSE_FP8) {
                        if (!gemm_fp8_bf16(k_in_ptr, lw.wk_fp8, d_k_proj, 1u)) return false;
                        if (!gemm_fp8_bf16(v_in_ptr, lw.wv_fp8, d_v_proj, 1u)) return false;
                    } else if (lw.dense_mode == INK2_DENSE_INT8) {
                        if (!gemm_int8_bf16(k_in_ptr, lw.wk_int8, d_k_proj, 1u)) return false;
                        if (!gemm_int8_bf16(v_in_ptr, lw.wv_int8, d_v_proj, 1u)) return false;
                    } else {
                        if (!gemm_nvfp4_bf16(k_in_ptr, lw.wk_nvfp4, d_k_proj, 1u)) return false;
                        if (!gemm_nvfp4_bf16(v_in_ptr, lw.wv_nvfp4, d_v_proj, 1u)) return false;
                    }
                    launch_static_sconv_decode(d_k_proj, lw.k_sconv_stat,
                                               d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_K_OFF,
                                               d_slot_ids, d_k_conv, 1u, INK2_KV_DIM, stream);
                    launch_static_sconv_decode(d_v_proj, lw.v_sconv_stat,
                                               d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_V_OFF,
                                               d_slot_ids, d_v_conv, 1u, INK2_KV_DIM, stream);
                }
            }
        } else {
            if (lw.dense_mode == INK2_DENSE_BF16) {
                if (!gemm_bf16_bf16(d_q_normed, lw.wq_du, d_q_proj, M, INK2_Q_DIM, INK2_H)) return false;
                if (!gemm_bf16_bf16(k_in_ptr,   lw.wk_dv, d_k_proj, M, INK2_KV_DIM, INK2_H)) return false;
                if (!gemm_bf16_bf16(v_in_ptr,   lw.wv_dv, d_v_proj, M, INK2_KV_DIM, INK2_H)) return false;
                if (!gemm_bf16_bf16(d_q_normed, lw.wr_du, d_r_proj, M, INK2_REL_DIM, INK2_H)) return false;
                if (!gemm_bf16_f32 (d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (!gemm_bf16_bf16(d_q_normed, lw.gate_attn, d_attn_gate, M, INK2_Q_DIM, INK2_H)) return false;
            } else if (lw.dense_mode == INK2_DENSE_FP8) {
                if (!gemm_fp8_bf16(d_q_normed, lw.wq_fp8, d_q_proj, M)) return false;
                if (!gemm_fp8_bf16(k_in_ptr,   lw.wk_fp8, d_k_proj, M)) return false;
                if (!gemm_fp8_bf16(v_in_ptr,   lw.wv_fp8, d_v_proj, M)) return false;
                if (!gemm_fp8_bf16(d_q_normed, lw.wr_fp8, d_r_proj, M)) return false;
                if (!gemm_bf16_f32(d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (!gemm_fp8_bf16(d_q_normed, lw.wgate_fp8, d_attn_gate, M)) return false;
            } else if (lw.dense_mode == INK2_DENSE_INT8) {
                if (!gemm_int8_bf16(d_q_normed, lw.wq_int8, d_q_proj, M)) return false;
                if (!gemm_int8_bf16(k_in_ptr,   lw.wk_int8, d_k_proj, M)) return false;
                if (!gemm_int8_bf16(v_in_ptr,   lw.wv_int8, d_v_proj, M)) return false;
                if (!gemm_int8_bf16(d_q_normed, lw.wr_int8, d_r_proj, M)) return false;
                if (!gemm_bf16_f32 (d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (!gemm_int8_bf16(d_q_normed, lw.wgate_int8, d_attn_gate, M)) return false;
            } else {
                if (!gemm_nvfp4_bf16(d_q_normed, lw.wq_nvfp4, d_q_proj, M)) return false;
                if (!gemm_nvfp4_bf16(k_in_ptr,   lw.wk_nvfp4, d_k_proj, M)) return false;
                if (!gemm_nvfp4_bf16(v_in_ptr,   lw.wv_nvfp4, d_v_proj, M)) return false;
                if (lw.wr_fp8.data) {
                    if (!gemm_fp8_bf16(d_q_normed, lw.wr_fp8, d_r_proj, M)) return false;
                } else {
                    if (!gemm_nvfp4_bf16(d_q_normed, lw.wr_nvfp4, d_r_proj, M)) return false;
                }
                if (!gemm_bf16_f32(d_q_normed, lw.attn_sink_proj, d_sinks, M, INK2_HQ, INK2_H)) return false;
                if (!gemm_nvfp4_bf16(d_q_normed, lw.wgate_nvfp4, d_attn_gate, M)) return false;
            }

            if (lw.is_full) {
                if (!gemm_bf16_f32(k_in_ptr, lw.k_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                if (is_prefill) {
                    float* st = d_sconv + (size_t)prefill_sess * SCONV_SLOT_FLOATS + sconv_base + SCONV_K_OFF;
                    launch_dynamic_sconv_prefill(d_k_proj, d_dyn_w, lw.k_sconv_sw, st, d_k_conv, M, stream,
                                                 !is_verify_m8, vin_base ? (vin_base + SCONV_VIN_K_OFF) : nullptr);
                } else {
                    launch_dynamic_sconv_decode(d_k_proj, d_dyn_w, lw.k_sconv_sw,
                                                d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_K_OFF,
                                                d_slot_ids, d_k_conv, M, stream);
                }

                if (!gemm_bf16_f32(v_in_ptr, lw.v_sconv_wp, d_dyn_w, M, INK2_HKV * INK2_CONV_K, INK2_H)) return false;
                if (is_prefill) {
                    float* st = d_sconv + (size_t)prefill_sess * SCONV_SLOT_FLOATS + sconv_base + SCONV_V_OFF;
                    launch_dynamic_sconv_prefill(d_v_proj, d_dyn_w, lw.v_sconv_sw, st, d_v_conv, M, stream,
                                                 !is_verify_m8, vin_base ? (vin_base + SCONV_VIN_V_OFF) : nullptr);
                } else {
                    launch_dynamic_sconv_decode(d_v_proj, d_dyn_w, lw.v_sconv_sw,
                                                d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_V_OFF,
                                                d_slot_ids, d_v_conv, M, stream);
                }
            } else {
                if (is_prefill) {
                    float* sk = d_sconv + (size_t)prefill_sess * SCONV_SLOT_FLOATS + sconv_base + SCONV_K_OFF;
                    float* sv = d_sconv + (size_t)prefill_sess * SCONV_SLOT_FLOATS + sconv_base + SCONV_V_OFF;
                    launch_static_sconv_prefill(d_k_proj, lw.k_sconv_stat, sk, d_k_conv, M, INK2_KV_DIM, stream,
                                                !is_verify_m8, vin_base ? (vin_base + SCONV_VIN_K_OFF) : nullptr);
                    launch_static_sconv_prefill(d_v_proj, lw.v_sconv_stat, sv, d_v_conv, M, INK2_KV_DIM, stream,
                                                !is_verify_m8, vin_base ? (vin_base + SCONV_VIN_V_OFF) : nullptr);
                } else {
                    launch_static_sconv_decode(d_k_proj, lw.k_sconv_stat,
                                               d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_K_OFF,
                                               d_slot_ids, d_k_conv, M, INK2_KV_DIM, stream);
                    launch_static_sconv_decode(d_v_proj, lw.v_sconv_stat,
                                               d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_V_OFF,
                                               d_slot_ids, d_v_conv, M, INK2_KV_DIM, stream);
                }
            }
        }

        /* 4. Q/Rel L2Clip + LogScale, RelLogits, K/V Norm + KV Cache Store */
        launch_q_rel_norm(d_q_proj, lw.q_clip_scale, d_q_ready,
                          d_r_proj, lw.rel_clip_scale, d_r_ready,
                          d_pos, lw.is_full, M, stream);
        launch_rel_logits(d_r_ready, lw.rel_proj, d_rel_logits, M, stream);

        if (lw.is_full) {
            launch_kv_norm_store_full(d_k_conv, d_v_conv, d_full_k, d_full_v, lm.sub_idx,
                                      d_page_tables, max_pages_per_seq, d_slot_ids, d_pos, M, stream);
            launch_attn_full(d_q_ready, d_full_k, d_full_v, lm.sub_idx,
                             d_page_tables, max_pages_per_seq,
                             d_rel_logits, d_sinks, d_attn_gate, d_slot_ids, d_pos, d_attn_out, M, stream);
        } else if (is_verify_m8) {
            /* Transactional M=8 verify: normalize into d_swa_verify_k/v[sub_idx] and attend without
             * mutating d_swa_k/v; accepted prefix 0..acc-1 is committed in 1 launch after verify! */
            __nv_bfloat16* vk = d_swa_verify_k + (size_t)lm.sub_idx * 8u * INK2_KV_DIM;
            __nv_bfloat16* vv = d_swa_verify_v + (size_t)lm.sub_idx * 8u * INK2_KV_DIM;
            launch_kv_norm_only(d_k_conv, d_v_conv, vk, vv, M, stream);
            launch_attn_sliding_prefill(d_q_ready, d_swa_k, d_swa_v, vk, vv,
                                        lm.sub_idx, prefill_sess, prefill_start_pos,
                                        d_rel_logits, d_sinks, d_attn_gate, d_attn_out, M, stream);
        } else if (is_prefill) {
            /* Race-free chunked SWA prefill: normalize into scratch d_k_proj/d_v_proj,
             * attend over [ring (kp < start_pos) + chunk (kp >= start_pos)], then commit ring! */
            launch_kv_norm_only(d_k_conv, d_v_conv, d_k_proj, d_v_proj, M, stream);
            launch_attn_sliding_prefill(d_q_ready, d_swa_k, d_swa_v, d_k_proj, d_v_proj,
                                        lm.sub_idx, prefill_sess, prefill_start_pos,
                                        d_rel_logits, d_sinks, d_attn_gate, d_attn_out, M, stream);
            launch_kv_ring_commit_sliding(d_k_proj, d_v_proj, d_swa_k, d_swa_v,
                                          lm.sub_idx, prefill_sess, prefill_start_pos, M, stream);
        } else {
            launch_kv_norm_store_sliding(d_k_conv, d_v_conv, d_swa_k, d_swa_v, lm.sub_idx,
                                         d_slot_ids, d_pos, M, stream);
            launch_attn_sliding(d_q_ready, d_swa_k, d_swa_v, lm.sub_idx,
                                d_rel_logits, d_sinks, d_attn_gate, d_slot_ids, d_pos, d_attn_out, M, stream);
        }

        /* 5. Output projection + post-attention sconv */
        if (lw.dense_mode == INK2_DENSE_BF16) {
            if (!gemm_bf16_bf16(d_attn_out, lw.wo_ud, d_wo_out, M, INK2_H, INK2_Q_DIM)) return false;
        } else if (lw.dense_mode == INK2_DENSE_FP8) {
            if (!gemm_fp8_bf16(d_attn_out, lw.wo_fp8, d_wo_out, M)) return false;
        } else if (lw.dense_mode == INK2_DENSE_INT8) {
            if (!gemm_int8_bf16(d_attn_out, lw.wo_int8, d_wo_out, M)) return false;
        } else {
            if (!gemm_nvfp4_bf16(d_attn_out, lw.wo_nvfp4, d_wo_out, M)) return false;
        }
        if (is_prefill) {
            float* sa = d_sconv + (size_t)prefill_sess * SCONV_SLOT_FLOATS + sconv_base + SCONV_ATTN_OFF;
            launch_static_sconv_prefill(d_wo_out, lw.attn_sconv, sa, d_attn_conv, M, INK2_H, stream,
                                        !is_verify_m8, vin_base ? (vin_base + SCONV_VIN_ATTN_OFF) : nullptr);
        } else {
            launch_static_sconv_decode(d_wo_out, lw.attn_sconv,
                                       d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_ATTN_OFF,
                                       d_slot_ids, d_attn_conv, M, INK2_H, stream);
        }

        /* 6. Block boundary update & residual */
        if (is_boundary) {
            __nv_bfloat16* dst_b = (num_blocks == 0u) ? d_b0 :
                                   (num_blocks == 1u) ? d_b1 :
                                   (num_blocks == 2u) ? d_b2 : d_b3;
            CUDA_CHECK(cudaMemcpyAsync(dst_b, d_h_cur, n_h * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
            block_ptrs[num_blocks++] = dst_b;
            launch_bf16_to_f32(d_attn_conv, d_res_f32, (uint32_t)n_h, stream);
        } else {
            launch_residual_add_bf16_to_f32(d_h_cur, d_attn_conv, d_res_f32, (uint32_t)n_h, stream);
        }

        /* 7. MLP BlockAttentionResidual (+ MessageGate if pass 1/2) + RMSNorm */
        if (has_messages) {
            launch_block_attn_res(block_ptrs, num_blocks, d_res_f32, nullptr,
                                  lw.mlp_res_q, 1u, d_mlp_in, M, stream);
            const float* mlp_msg = d_msgs + 3u * n_h;
            if (!run_message_gate(lw.ctrl[3], d_mlp_in, mlp_msg, d_gate_out, M)) return false;
            launch_rmsnorm_f32_to_bf16(d_gate_out, lw.mlp_norm, d_mlp_normed, M, stream);
        } else {
            launch_block_attn_res_rmsnorm(block_ptrs, num_blocks, d_res_f32, nullptr,
                                          lw.mlp_res_q, lw.mlp_norm, d_mlp_normed, M, stream);
        }

        /* 8. MoE Router + Native NVFP4 / MXFP8 Experts */
        launch_moe_router(d_mlp_normed, lw.router_w, lw.router_bias,
                          d_r_scores, d_r_biased, d_top_idx, d_top_w, M, stream);
        if (!lw.is_mxfp8) {
            launch_moe_nvfp4(d_mlp_normed, d_top_idx, d_top_w,
                             lw.w13, lw.w13_scale, lw.w13_factor,
                             lw.w2, lw.w2_scale, lw.w2_factor,
                             d_moe_act, d_moe_out, M, stream);
        } else {
            launch_moe_mxfp8(d_mlp_normed, d_top_idx, d_top_w,
                             lw.w13, lw.w13_scale,
                             lw.w2, lw.w2_scale,
                             d_moe_act, d_moe_out, M, stream);
        }

        /* 9. Post-MLP sconv + final layer residual -> d_h_cur */
        if (is_prefill) {
            float* sm = d_sconv + (size_t)prefill_sess * SCONV_SLOT_FLOATS + sconv_base + SCONV_MLP_OFF;
            launch_static_sconv_prefill(d_moe_out, lw.mlp_sconv, sm, d_mlp_conv, M, INK2_H, stream,
                                        !is_verify_m8, vin_base ? (vin_base + SCONV_VIN_MLP_OFF) : nullptr);
        } else {
            launch_static_sconv_decode(d_moe_out, lw.mlp_sconv,
                                       d_sconv, SCONV_SLOT_FLOATS, sconv_base + SCONV_MLP_OFF,
                                       d_slot_ids, d_mlp_conv, M, INK2_H, stream);
        }
        launch_residual_add_f32_bf16_to_bf16(d_res_f32, d_mlp_conv, d_h_cur, (uint32_t)n_h, stream);
        return true;
    }

    void debug_print_hidden(int visit, const char* tag, const __nv_bfloat16* d_h, uint32_t M) {
        std::vector<uint16_t> row(INK2_H);
        cudaStreamSynchronize(stream);
        cudaMemcpy(row.data(), d_h + (size_t)(M - 1u) * INK2_H, INK2_H * 2u, cudaMemcpyDeviceToHost);
        double sq = 0.0;
        for (uint32_t i = 0u; i < INK2_H; ++i) {
            double v = bf16_bits_to_f32(row[i]);
            sq += v * v;
        }
        std::fprintf(stderr, "[DBG visit=%2d %-12s] l2=%.4f rms=%.5f head4=[%.4f, %.4f, %.4f, %.4f]\n",
                     visit, tag, std::sqrt(sq), std::sqrt(sq / INK2_H),
                     bf16_bits_to_f32(row[0]), bf16_bits_to_f32(row[1]),
                     bf16_bits_to_f32(row[2]), bf16_bits_to_f32(row[3]));
    }

    bool forward_trunk(uint32_t M,
                       bool is_prefill,
                       uint32_t prefill_sess,
                       uint32_t prefill_start_pos,
                       const uint32_t* d_slot_ids,
                       const uint32_t* d_pos,
                       bool dump_debug = false,
                       bool is_verify_m8 = false,
                       bool record_taps = false) {
        const size_t n_h = (size_t)M * INK2_H;
        const size_t h_bytes = n_h * sizeof(__nv_bfloat16);

        launch_embed_norm(d_tok_in, d_embed, d_embed_norm, d_h_cur, M, stream);
        if (dump_debug) debug_print_hidden(0, "embed", d_h_cur, M);

        const __nv_bfloat16* block_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        uint32_t num_blocks = 0u;
        uint32_t log_idx = 0u;

        /* Pre-loop: L = 0..5 */
        for (uint32_t L = 0u; L < INK2_LOOP_START; ++L, ++log_idx) {
            if (record_taps && log_idx == 5u) {
                CUDA_CHECK(cudaMemcpyAsync(d_dspark_taps[0], d_h_cur, h_bytes, cudaMemcpyDeviceToDevice, stream));
            }
            if (!run_single_logical_layer(log_idx, M, is_prefill, prefill_sess, prefill_start_pos, d_slot_ids, d_pos,
                                          block_ptrs, num_blocks, false, is_verify_m8)) return false;
            if (dump_debug) {
                char tag[32]; std::snprintf(tag, sizeof(tag), "L%u", L);
                debug_print_hidden((int)log_idx + 1, tag, d_h_cur, M);
            }
        }

        /* Save pre_loop_hidden_states (pre_loop_block_states is [b0], num_blocks == 1) */
        CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_h, d_h_cur, h_bytes, cudaMemcpyDeviceToDevice, stream));

        /* Loop Pass 0: L = 6..17 (no messages) */
        for (uint32_t i = 0u; i < INK2_LOOP_LEN; ++i, ++log_idx) {
            if (!run_single_logical_layer(log_idx, M, is_prefill, prefill_sess, prefill_start_pos, d_slot_ids, d_pos,
                                          block_ptrs, num_blocks, false, is_verify_m8)) return false;
            if (dump_debug) {
                char tag[32]; std::snprintf(tag, sizeof(tag), "P0_L%u", INK2_LOOP_START + i);
                debug_print_hidden((int)log_idx + 1, tag, d_h_cur, M);
            }
        }

        /* Loop Passes 1 and 2: reset to pre_loop, pass messages from [prev_b2, prev_h18] */
        for (uint32_t pass = 1u; pass < INK2_LOOP_PASSES; ++pass) {
            CUDA_CHECK(cudaMemcpyAsync(d_prev_b2,  d_b2,    h_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_prev_h18, d_h_cur, h_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_h_cur, d_pre_loop_h, h_bytes, cudaMemcpyDeviceToDevice, stream));
            num_blocks = 1u; /* back to [b0] */
            block_ptrs[0] = d_b0;

            const __nv_bfloat16* prev_b_list[1] = {d_prev_b2};
            for (uint32_t i = 0u; i < INK2_LOOP_LEN; ++i, ++log_idx) {
                if (record_taps && log_idx == 23u) {
                    CUDA_CHECK(cudaMemcpyAsync(d_dspark_taps[1], d_h_cur, h_bytes, cudaMemcpyDeviceToDevice, stream));
                } else if (record_taps && log_idx == 41u) {
                    CUDA_CHECK(cudaMemcpyAsync(d_dspark_taps[2], d_h_cur, h_bytes, cudaMemcpyDeviceToDevice, stream));
                }
                const float* mq = d_msg_queries + (size_t)i * 4u * INK2_H;
                launch_block_attn_res(prev_b_list, 1u, nullptr, d_prev_h18, mq, 4u, d_msgs, M, stream);
                if (!run_single_logical_layer(log_idx, M, is_prefill, prefill_sess, prefill_start_pos, d_slot_ids, d_pos,
                                              block_ptrs, num_blocks, true, is_verify_m8)) return false;
                if (dump_debug) {
                    char tag[32]; std::snprintf(tag, sizeof(tag), "P%u_L%u", pass, INK2_LOOP_START + i);
                    debug_print_hidden((int)log_idx + 1, tag, d_h_cur, M);
                }
            }
        }

        /* Post-loop: L = 18..23 */
        for (uint32_t L = INK2_LOOP_END; L < INK2_N_PHYS; ++L, ++log_idx) {
            if (!run_single_logical_layer(log_idx, M, is_prefill, prefill_sess, prefill_start_pos, d_slot_ids, d_pos,
                                          block_ptrs, num_blocks, false, is_verify_m8)) return false;
            if (dump_debug) {
                char tag[32]; std::snprintf(tag, sizeof(tag), "L%u", L);
                debug_print_hidden((int)log_idx + 1, tag, d_h_cur, M);
            }
        }

        /* Final BlockAttentionResidual + final RMSNorm -> d_h_next (fused!) */
        launch_block_attn_res_rmsnorm(block_ptrs, num_blocks, nullptr, d_h_cur,
                                      d_output_res_q, d_final_norm, d_h_next, M, stream);
        if (record_taps) {
            CUDA_CHECK(cudaMemcpyAsync(d_dspark_taps[3], d_h_next, h_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        if (dump_debug) debug_print_hidden(49, "final_norm", d_h_next, M);
        return true;
    }

    int32_t sample_from_logits_host(const float* logits, const Inkling2SamplingParams* sp) {
        if (!sp || sp->temperature <= 0.0f || sp->top_k == 1u) {
            int32_t best_i = 0;
            float best_v = logits[0];
            for (uint32_t i = 1u; i < INK2_VOCAB_UNPADDED; ++i) {
                if (logits[i] > best_v) { best_v = logits[i]; best_i = (int32_t)i; }
            }
            return best_i;
        }
        const float inv_t = 1.0f / sp->temperature;
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(256u);
        float mx = -1e30f;
        for (uint32_t i = 0u; i < INK2_VOCAB_UNPADDED; ++i) {
            float v = logits[i] * inv_t;
            if (v > mx) mx = v;
        }
        uint32_t top_k = (sp->top_k > 0u) ? sp->top_k : 256u;
        if (top_k > 256u) top_k = 256u;
        const float cutoff = mx - 20.0f;
        for (uint32_t i = 0u; i < INK2_VOCAB_UNPADDED; ++i) {
            float v = logits[i] * inv_t;
            if (v >= cutoff) top.emplace_back(v, (int32_t)i);
        }
        if (top.empty()) return 0;
        if ((uint32_t)top.size() > top_k) {
            std::partial_sort(top.begin(), top.begin() + top_k, top.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            top.resize((size_t)top_k);
        } else {
            std::sort(top.begin(), top.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        double sum = 0.0;
        std::vector<double> probs(top.size());
        for (size_t i = 0u; i < top.size(); ++i) {
            probs[i] = std::exp((double)(top[i].first - top[0].first));
            sum += probs[i];
        }
        for (double& p : probs) p /= sum;
        size_t keep = top.size();
        if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
            double cum = 0.0;
            for (size_t i = 0u; i < probs.size(); ++i) {
                cum += probs[i];
                if (cum >= (double)sp->top_p) { keep = i + 1u; break; }
            }
        }
        double total = 0.0;
        for (size_t i = 0u; i < keep; ++i) total += probs[i];
        static thread_local std::mt19937_64 rng(42ull);
        if (sp->seed != 0ull) rng.seed(sp->seed);
        std::uniform_real_distribution<double> dist(0.0, total);
        double r = dist(rng);
        double acc = 0.0;
        for (size_t i = 0u; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return top[i].second;
        }
        return top[keep - 1u].second;
    }
};

Inkling2Engine* inkling2_engine_create(const char* model_dir,
                                       const Inkling2RuntimeOptions* opts_in,
                                       double* out_load_s) {
    auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<Inkling2Engine> eng(new Inkling2Engine());
    if (opts_in) eng->opts = *opts_in;
    if (eng->opts.max_batch == 0u) eng->opts.max_batch = 1u;
    if (eng->opts.max_batch > 32u) eng->opts.max_batch = 32u;
    if (eng->opts.max_ctx < 1024u) eng->opts.max_ctx = 1024u;
    if (eng->opts.prefill_chunk == 0u) eng->opts.prefill_chunk = 1024u;
    if (eng->opts.prefill_chunk > 2048u) eng->opts.prefill_chunk = 2048u;

    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
    if (cublasCreate(&eng->cublas) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetStream(eng->cublas, eng->stream);

    /* Build logical -> physical layer map (48 logical layers) */
    uint32_t full_cnt = 0u, swa_cnt = 0u;
    uint32_t log_i = 0u;
    auto push_log = [&](uint32_t phys) {
        bool is_full = ((phys + 1u) % 6u == 0u);
        eng->log_map[log_i++] = LogicalLayerMap{phys, is_full, is_full ? full_cnt++ : swa_cnt++};
    };
    for (uint32_t L = 0u; L < INK2_LOOP_START; ++L) push_log(L);
    for (uint32_t p = 0u; p < INK2_LOOP_PASSES; ++p)
        for (uint32_t L = INK2_LOOP_START; L < INK2_LOOP_END; ++L) push_log(L);
    for (uint32_t L = INK2_LOOP_END; L < INK2_N_PHYS; ++L) push_log(L);

    /* Open safetensors checkpoint */
    std::string st_path = std::string(model_dir) + "/model-00001-of-00001.safetensors";
    SafetensorsReader st;
    if (!st.open_file(st_path)) return nullptr;

    /* Temporary GPU staging buffer for on-load dense quantization (freed right after load!) */
    __nv_bfloat16* d_quant_stage = nullptr;
    constexpr size_t QUANT_STAGE_BYTES = (size_t)8192u * INK2_H * sizeof(__nv_bfloat16); /* 37.75 MB */
    auto free_quant_stage = [&]() {
        if (d_quant_stage) {
            cudaFree(d_quant_stage);
            d_quant_stage = nullptr;
        }
    };
    if (eng->opts.dense_mode != INK2_DENSE_BF16) {
        if (cudaMalloc(&d_quant_stage, QUANT_STAGE_BYTES) != cudaSuccess) {
            std::fprintf(stderr, "Inkling2: failed allocating %zu B quant staging buffer\n", QUANT_STAGE_BYTES);
            inkling2_engine_free(eng.release());
            return nullptr;
        }
    }

    std::vector<uint8_t> hbuf;
    /* Global tensors */
    eng->unembed_is_int8 = (eng->opts.dense_mode == INK2_DENSE_INT8);
    eng->unembed_is_fp8  = (eng->opts.dense_mode == INK2_DENSE_FP8 ||
                            eng->opts.dense_mode == INK2_DENSE_NVFP4_ATTN);

    eng->d_embed = eng->upload_tensor<__nv_bfloat16>(st, "model.llm.embed.weight", hbuf);
    eng->d_embed_norm = eng->upload_tensor<__nv_bfloat16>(st, "model.llm.embed_norm.weight", hbuf);
    eng->d_final_norm = eng->upload_tensor<__nv_bfloat16>(st, "model.llm.norm.weight", hbuf);
    bool unembed_ok = false;
    __nv_bfloat16* d_unembed_bf16_for_dspark = nullptr;
    bool d_unembed_bf16_is_tmp = false;
    const size_t unembed_bf16_bytes = (size_t)INK2_VOCAB_UNPADDED * INK2_H * sizeof(__nv_bfloat16);

    if (!eng->unembed_is_fp8 && !eng->unembed_is_int8) {
        eng->d_unembed = eng->upload_tensor<__nv_bfloat16>(
            st, "model.llm.unembed.weight", hbuf, unembed_bf16_bytes);
        unembed_ok = (eng->d_unembed != nullptr);
        d_unembed_bf16_for_dspark = eng->d_unembed;
    } else if (eng->opts.use_dspark) {
        /* Upload BF16 unembed once so both target quantization and DSpark FP64 folding use exact BF16 U! */
        if (st.read_tensor_host("model.llm.unembed.weight", hbuf, unembed_bf16_bytes) &&
            hbuf.size() == unembed_bf16_bytes &&
            cudaMalloc(&d_unembed_bf16_for_dspark, unembed_bf16_bytes) == cudaSuccess &&
            cudaMemcpy(d_unembed_bf16_for_dspark, hbuf.data(), unembed_bf16_bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
            d_unembed_bf16_is_tmp = true;
            if (eng->unembed_is_int8) {
                constexpr uint32_t NBLKS = INK2_H / 128u;
                eng->d_unembed_int8.data  = (int8_t*)eng->alloc_gpu((size_t)INK2_VOCAB_UNPADDED * INK2_H);
                eng->d_unembed_int8.scale = (float*)eng->alloc_gpu((size_t)INK2_VOCAB_UNPADDED * NBLKS * sizeof(float));
                eng->d_unembed_int8.N = INK2_VOCAB_UNPADDED;
                eng->d_unembed_int8.K = INK2_H;
                if (eng->d_unembed_int8.data && eng->d_unembed_int8.scale) {
                    launch_quantize_bf16_to_int8(d_unembed_bf16_for_dspark,
                                                 eng->d_unembed_int8.data, eng->d_unembed_int8.scale,
                                                 INK2_VOCAB_UNPADDED, INK2_H, eng->stream);
                    unembed_ok = (cudaStreamSynchronize(eng->stream) == cudaSuccess);
                }
            } else {
                eng->d_unembed_fp8.data  = (uint8_t*)eng->alloc_gpu((size_t)INK2_VOCAB_UNPADDED * INK2_H);
                eng->d_unembed_fp8.scale = (float*)eng->alloc_gpu((size_t)INK2_VOCAB_UNPADDED * sizeof(float));
                eng->d_unembed_fp8.N = INK2_VOCAB_UNPADDED;
                eng->d_unembed_fp8.K = INK2_H;
                if (eng->d_unembed_fp8.data && eng->d_unembed_fp8.scale) {
                    launch_quantize_bf16_to_fp8(d_unembed_bf16_for_dspark,
                                                eng->d_unembed_fp8.data, eng->d_unembed_fp8.scale,
                                                INK2_VOCAB_UNPADDED, INK2_H, eng->stream);
                    unembed_ok = (cudaStreamSynchronize(eng->stream) == cudaSuccess);
                }
            }
        }
    } else if (eng->unembed_is_int8) {
        unembed_ok = eng->upload_dense_int8(
            st, "model.llm.unembed.weight", INK2_VOCAB_UNPADDED, INK2_H,
            hbuf, d_quant_stage, QUANT_STAGE_BYTES, eng->d_unembed_int8);
    } else {
        unembed_ok = eng->upload_dense_fp8(
            st, "model.llm.unembed.weight", INK2_VOCAB_UNPADDED, INK2_H,
            hbuf, d_quant_stage, QUANT_STAGE_BYTES, eng->d_unembed_fp8);
    }
    eng->d_output_res_q = eng->upload_tensor<float>(st, "model.llm.attn_res.output_query", hbuf);
    if (!eng->d_embed || !eng->d_embed_norm || !eng->d_final_norm || !unembed_ok || !eng->d_output_res_q) {
        if (d_unembed_bf16_is_tmp && d_unembed_bf16_for_dspark) cudaFree(d_unembed_bf16_for_dspark);
        free_quant_stage();
        inkling2_engine_free(eng.release());
        return nullptr;
    }

    /* Load DSpark speculative drafter BEFORE freeing temporary BF16 unembed! */
    if (eng->opts.use_dspark) {
        const inkling2::DSparkQuantMode dq =
            (eng->opts.dspark_quant == INK2_DSPARK_BF16)  ? inkling2::DSPARK_QUANT_BF16 :
            (eng->opts.dspark_quant == INK2_DSPARK_NVFP4) ? inkling2::DSPARK_QUANT_NVFP4 :
                                                            inkling2::DSPARK_QUANT_FP8;
        uint64_t dspark_bytes = 0ull;
        eng->dspark = inkling2::dspark_load(
            model_dir, dq, eng->opts.use_cuda_graph, eng->opts.max_ctx,
            eng->d_embed, eng->d_embed_norm, d_unembed_bf16_for_dspark,
            eng->cublas, eng->stream, &dspark_bytes);
        if (!eng->dspark) {
            std::fprintf(stderr, "Inkling2: dspark_load failed for %s\n", model_dir);
            if (d_unembed_bf16_is_tmp && d_unembed_bf16_for_dspark) cudaFree(d_unembed_bf16_for_dspark);
            free_quant_stage();
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        eng->gpu_alloc_bytes += (size_t)dspark_bytes;
        if (d_unembed_bf16_is_tmp && d_unembed_bf16_for_dspark) {
            if (dq == inkling2::DSPARK_QUANT_BF16) {
                /* DSpark BF16 borrows U_draft directly; keep alive until engine_free */
                eng->d_unembed = d_unembed_bf16_for_dspark;
                eng->gpu_allocs.push_back(d_unembed_bf16_for_dspark);
                eng->gpu_alloc_bytes += unembed_bf16_bytes;
            } else {
                cudaFree(d_unembed_bf16_for_dspark);
            }
            d_unembed_bf16_for_dspark = nullptr;
            d_unembed_bf16_is_tmp = false;
        }
    }

    /* Merge middle_cycle_cross_pass_queries & middle_cycle_cross_pass_kv_queries -> [12, 4, 2304] */
    {
        std::vector<uint8_t> b_q, b_kv;
        if (!st.read_tensor_host("model.llm.middle_cycle_cross_pass_queries", b_q) ||
            !st.read_tensor_host("model.llm.middle_cycle_cross_pass_kv_queries", b_kv)) {
            free_quant_stage();
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        const float* fq = (const float*)b_q.data();
        const float* fkv = (const float*)b_kv.data();
        std::vector<float> merged((size_t)INK2_LOOP_LEN * 4u * INK2_H);
        for (uint32_t i = 0u; i < INK2_LOOP_LEN; ++i) {
            std::memcpy(&merged[(i * 4u + 0u) * INK2_H], &fq [(i * 2u + 0u) * INK2_H], INK2_H * sizeof(float));
            std::memcpy(&merged[(i * 4u + 1u) * INK2_H], &fkv[(i * 2u + 0u) * INK2_H], INK2_H * sizeof(float));
            std::memcpy(&merged[(i * 4u + 2u) * INK2_H], &fkv[(i * 2u + 1u) * INK2_H], INK2_H * sizeof(float));
            std::memcpy(&merged[(i * 4u + 3u) * INK2_H], &fq [(i * 2u + 1u) * INK2_H], INK2_H * sizeof(float));
        }
        eng->d_msg_queries = (float*)eng->alloc_gpu(merged.size() * sizeof(float));
        if (!eng->d_msg_queries ||
            cudaMemcpy(eng->d_msg_queries, merged.data(), merged.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            free_quant_stage();
            inkling2_engine_free(eng.release());
            return nullptr;
        }
    }

    /* Per-physical-layer weights (L = 0..23) */
    for (uint32_t L = 0u; L < INK2_N_PHYS; ++L) {
        PhysLayerWeights& lw = eng->layers[L];
        lw.is_full  = ((L + 1u) % 6u == 0u);
        lw.is_loop  = (L >= INK2_LOOP_START && L < INK2_LOOP_END);
        lw.is_mxfp8 = (L >= INK2_MXFP8_START);
        const std::string p = "model.llm.layers." + std::to_string(L) + ".";

        lw.dense_mode = eng->opts.dense_mode;

        bool dense_ok = false;
        if (lw.dense_mode == INK2_DENSE_BF16) {
            lw.wq_du     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wq_du.weight", hbuf);
            lw.wk_dv     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wk_dv.weight", hbuf);
            lw.wv_dv     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wv_dv.weight", hbuf);
            lw.wr_du     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wr_du.weight", hbuf);
            lw.gate_attn = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.gate_attn.weight", hbuf);
            lw.wo_ud     = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.wo_ud.weight", hbuf);
            dense_ok = (lw.wq_du && lw.wk_dv && lw.wv_dv && lw.wr_du && lw.gate_attn && lw.wo_ud);
        } else if (lw.dense_mode == INK2_DENSE_FP8) {
            dense_ok =
                eng->upload_dense_fp8(st, p + "attn.wq_du.weight",     INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wq_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.wk_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wk_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.wv_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wv_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.wr_du.weight",     INK2_REL_DIM, INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wr_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.gate_attn.weight", INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wgate_fp8) &&
                eng->upload_dense_fp8(st, p + "attn.wo_ud.weight",     INK2_H,       INK2_Q_DIM, hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wo_fp8);
        } else if (lw.dense_mode == INK2_DENSE_INT8) {
            dense_ok =
                eng->upload_dense_int8(st, p + "attn.wq_du.weight",     INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wq_int8) &&
                eng->upload_dense_int8(st, p + "attn.wk_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wk_int8) &&
                eng->upload_dense_int8(st, p + "attn.wv_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wv_int8) &&
                eng->upload_dense_int8(st, p + "attn.wr_du.weight",     INK2_REL_DIM, INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wr_int8) &&
                eng->upload_dense_int8(st, p + "attn.gate_attn.weight", INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wgate_int8) &&
                eng->upload_dense_int8(st, p + "attn.wo_ud.weight",     INK2_H,       INK2_Q_DIM, hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wo_int8);
        } else {
            dense_ok =
                eng->upload_dense_nvfp4(st, p + "attn.wq_du.weight",     INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wq_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.wk_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wk_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.wv_dv.weight",     INK2_KV_DIM,  INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wv_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.wr_du.weight",     INK2_REL_DIM, INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wr_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.gate_attn.weight", INK2_Q_DIM,   INK2_H,     hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wgate_nvfp4) &&
                eng->upload_dense_nvfp4(st, p + "attn.wo_ud.weight",     INK2_H,       INK2_Q_DIM, hbuf, d_quant_stage, QUANT_STAGE_BYTES, lw.wo_nvfp4);
        }
        lw.attn_sink_proj = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.attn_sink_proj.weight", hbuf);
        lw.rel_proj       = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.rel_logits_proj.proj", hbuf);
        lw.q_clip_scale   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.q_l2_clip.scale", hbuf);
        lw.rel_clip_scale = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.rel_l2_clip.scale", hbuf);

        if (lw.is_full) {
            lw.q_input_norm = eng->upload_tensor<__nv_bfloat16>(st, p + "q_input_norm.weight", hbuf);
            lw.k_input_norm = eng->upload_tensor<__nv_bfloat16>(st, p + "k_input_norm.weight", hbuf);
            lw.v_input_norm = eng->upload_tensor<__nv_bfloat16>(st, p + "v_input_norm.weight", hbuf);
            lw.k_sconv_sw   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.k_sconv.static_w", hbuf);
            lw.k_sconv_wp   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.k_sconv.weight_proj", hbuf);
            lw.v_sconv_sw   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.v_sconv.static_w", hbuf);
            lw.v_sconv_wp   = eng->upload_tensor<__nv_bfloat16>(st, p + "attn.v_sconv.weight_proj", hbuf);
        } else {
            lw.attn_norm    = eng->upload_tensor<__nv_bfloat16>(st, p + "attn_norm.weight", hbuf);
            lw.k_sconv_stat = eng->upload_bf16_as_f32(st, p + "attn.k_sconv.weight", hbuf);
            lw.v_sconv_stat = eng->upload_bf16_as_f32(st, p + "attn.v_sconv.weight", hbuf);
        }
        lw.mlp_norm   = eng->upload_tensor<__nv_bfloat16>(st, p + "mlp_norm.weight", hbuf);
        lw.attn_sconv = eng->upload_bf16_as_f32(st, p + "attn_sconv.weight", hbuf);
        lw.mlp_sconv  = eng->upload_bf16_as_f32(st, p + "mlp_sconv.weight", hbuf);

        if (L > 0u) {
            lw.attn_res_q = eng->upload_tensor<float>(st, "model.llm.attn_res.attn_queries." + std::to_string(L - 1u), hbuf);
        }
        lw.mlp_res_q = eng->upload_tensor<float>(st, "model.llm.attn_res.mlp_queries." + std::to_string(L), hbuf);

        if (lw.is_loop) {
            const char* cnames[4] = {"attn", "k", "v", "mlp"};
            for (int ci = 0; ci < 4; ++ci) {
                std::string cp = p + "controllers." + cnames[ci] + ".";
                lw.ctrl[ci].down   = eng->upload_tensor<__nv_bfloat16>(st, cp + "down_weight", hbuf);
                lw.ctrl[ci].forget = eng->upload_tensor<__nv_bfloat16>(st, cp + "forget_weight", hbuf);
                lw.ctrl[ci].gain   = eng->upload_tensor<__nv_bfloat16>(st, cp + "gain_weight", hbuf);
            }
        }

        lw.router_w    = eng->upload_tensor<__nv_bfloat16>(st, p + "mlp.gate.weight", hbuf);
        lw.router_bias = eng->upload_tensor<float>(st, p + "mlp.gate.bias", hbuf);

        lw.w13       = eng->upload_tensor<uint8_t>(st, p + "mlp.experts.w13_weight", hbuf);
        lw.w13_scale = eng->upload_tensor<uint8_t>(st, p + "mlp.experts.w13_weight_scale", hbuf);
        lw.w2        = eng->upload_tensor<uint8_t>(st, p + "mlp.experts.w2_weight", hbuf);
        lw.w2_scale  = eng->upload_tensor<uint8_t>(st, p + "mlp.experts.w2_weight_scale", hbuf);

        if (!lw.is_mxfp8) {
            auto upload_factor = [&](const std::string& amax_k, const std::string& den_k) -> float* {
                std::vector<uint8_t> ba, bd;
                if (!st.read_tensor_host(amax_k, ba) || !st.read_tensor_host(den_k, bd)) return nullptr;
                float denom = 1.0f;
                std::memcpy(&denom, bd.data(), 4);
                std::vector<float> fac(INK2_N_EXP);
                const float* am = (const float*)ba.data();
                for (uint32_t e = 0u; e < INK2_N_EXP; ++e) fac[e] = am[e] / denom;
                float* dp = (float*)eng->alloc_gpu(INK2_N_EXP * sizeof(float));
                if (!dp || cudaMemcpy(dp, fac.data(), INK2_N_EXP * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                    return nullptr;
                }
                return dp;
            };
            lw.w13_factor = upload_factor(p + "mlp.experts.w13_weight_amax", p + "mlp.experts.w13_weight_outer_scale_denominator");
            lw.w2_factor  = upload_factor(p + "mlp.experts.w2_weight_amax",  p + "mlp.experts.w2_weight_outer_scale_denominator");
            if (!lw.w13_factor || !lw.w2_factor) { free_quant_stage(); inkling2_engine_free(eng.release()); return nullptr; }
        }
        if (!dense_ok || !lw.w13 || !lw.w2 || !lw.router_w) {
            free_quant_stage();
            inkling2_engine_free(eng.release());
            return nullptr;
        }
    }
    free_quant_stage();

    /* KV Cache Pool (8 full layers paged) & Sliding-Window Rings (40 sliding layers) */
    eng->max_pages_per_seq = (eng->opts.max_ctx + INK2_KV_PAGE_TOKENS - 1u) / INK2_KV_PAGE_TOKENS;
    if (eng->opts.kv_pool_pages > 0u) {
        eng->kv_pool_pages = eng->opts.kv_pool_pages;
    } else {
        eng->kv_pool_pages = eng->opts.max_batch * eng->max_pages_per_seq;
    }

    const size_t full_kv_elems = (size_t)eng->kv_pool_pages * INK2_N_FULL_LOGICAL * INK2_KV_PAGE_TOKENS * INK2_HKV * INK2_D;
    const size_t swa_kv_elems  = (size_t)eng->opts.max_batch * INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV * INK2_D;
    const size_t sconv_elems   = (size_t)eng->opts.max_batch * SCONV_SLOT_FLOATS;

    eng->d_full_k = (__nv_bfloat16*)eng->alloc_gpu(full_kv_elems * sizeof(__nv_bfloat16));
    eng->d_full_v = (__nv_bfloat16*)eng->alloc_gpu(full_kv_elems * sizeof(__nv_bfloat16));
    eng->d_swa_k  = (__nv_bfloat16*)eng->alloc_gpu(swa_kv_elems * sizeof(__nv_bfloat16));
    eng->d_swa_v  = (__nv_bfloat16*)eng->alloc_gpu(swa_kv_elems * sizeof(__nv_bfloat16));
    eng->d_sconv  = (float*)eng->alloc_gpu(sconv_elems * sizeof(float));
    eng->d_page_tables = (int32_t*)eng->alloc_gpu((size_t)eng->opts.max_batch * eng->max_pages_per_seq * sizeof(int32_t));
    if (!eng->d_full_k || !eng->d_full_v || !eng->d_swa_k || !eng->d_swa_v || !eng->d_sconv || !eng->d_page_tables) {
        inkling2_engine_free(eng.release());
        return nullptr;
    }
    cudaMemsetAsync(eng->d_sconv, 0, sconv_elems * sizeof(float), eng->stream);

    eng->h_session_pos.assign(eng->opts.max_batch, 0u);
    eng->h_page_tables.assign((size_t)eng->opts.max_batch * eng->max_pages_per_seq, 0);
    /* Default 1:1 identity page table for standalone / non-paged mode */
    for (uint32_t s = 0u; s < eng->opts.max_batch; ++s) {
        for (uint32_t p = 0u; p < eng->max_pages_per_seq; ++p) {
            uint32_t pp = s * eng->max_pages_per_seq + p;
            eng->h_page_tables[(size_t)s * eng->max_pages_per_seq + p] = (int32_t)(pp < eng->kv_pool_pages ? pp : 0u);
        }
    }
    cudaMemcpyAsync(eng->d_page_tables, eng->h_page_tables.data(),
                    eng->h_page_tables.size() * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream);

    /* Scratch allocations */
    const uint32_t M = std::max(eng->opts.prefill_chunk, eng->opts.max_batch);
    eng->max_M = M;
    eng->max_logits_M = std::max(eng->opts.max_batch, 32u);

    eng->d_tok_in     = (int32_t*)eng->alloc_gpu(M * sizeof(int32_t));
    eng->d_pos_in     = (uint32_t*)eng->alloc_gpu(M * sizeof(uint32_t));
    eng->d_slot_in    = (uint32_t*)eng->alloc_gpu(M * sizeof(uint32_t));
    eng->d_tok_out    = (int32_t*)eng->alloc_gpu(M * sizeof(int32_t));
    eng->d_h_cur      = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_h_next     = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_b0         = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_b1         = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_b2         = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_b3         = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_pre_loop_h = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_prev_b2    = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_prev_h18   = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_res_f32    = (float*)eng->alloc_gpu((size_t)M * INK2_H * 4u);
    eng->d_attn_in    = (float*)eng->alloc_gpu(3u * (size_t)M * INK2_H * 4u);
    eng->d_mlp_in     = (float*)eng->alloc_gpu((size_t)M * INK2_H * 4u);
    eng->d_msgs       = (float*)eng->alloc_gpu(4u * (size_t)M * INK2_H * 4u);
    eng->d_gate_out   = (float*)eng->alloc_gpu((size_t)M * INK2_H * 4u);
    eng->d_cat_normed = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * 2u * INK2_H * 2u);
    eng->d_gate_z     = (float*)eng->alloc_gpu((size_t)M * INK2_GATE_RANK * 4u);
    eng->d_q_normed   = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_k_normed   = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_v_normed   = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_q_proj     = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_Q_DIM * 2u);
    eng->d_q_ready    = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_Q_DIM * 2u);
    eng->d_k_proj     = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_KV_DIM * 2u);
    eng->d_k_conv     = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_KV_DIM * 2u);
    eng->d_v_proj     = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_KV_DIM * 2u);
    eng->d_v_conv     = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_KV_DIM * 2u);
    eng->d_dyn_w      = (float*)eng->alloc_gpu((size_t)M * INK2_HKV * INK2_CONV_K * 4u);
    eng->d_r_proj     = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_REL_DIM * 2u);
    eng->d_r_ready    = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_REL_DIM * 2u);
    eng->d_rel_logits = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_HQ * INK2_REL_EXTENT * 2u);
    eng->d_sinks      = (float*)eng->alloc_gpu((size_t)M * INK2_HQ * 4u);
    eng->d_attn_gate  = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_Q_DIM * 2u);
    eng->d_attn_out   = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_Q_DIM * 2u);
    eng->d_wo_out     = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_attn_conv  = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_mlp_normed = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_r_scores   = (float*)eng->alloc_gpu((size_t)M * INK2_N_EXP * 4u);
    eng->d_r_biased   = (float*)eng->alloc_gpu((size_t)M * INK2_N_EXP * 4u);
    eng->d_top_idx    = (int32_t*)eng->alloc_gpu((size_t)M * INK2_TOP_K * 4u);
    eng->d_top_w      = (float*)eng->alloc_gpu((size_t)M * INK2_TOP_K * 4u);
    eng->d_moe_act    = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_TOP_K * INK2_I * 2u);
    eng->d_moe_out    = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_mlp_conv   = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * 2u);
    eng->d_logits     = (float*)eng->alloc_gpu((size_t)eng->max_logits_M * INK2_VOCAB_UNPADDED * 4u);
    eng->d_argmax_v   = (float*)eng->alloc_gpu((size_t)eng->max_logits_M * 64u * 4u);
    eng->d_argmax_i   = (int32_t*)eng->alloc_gpu((size_t)eng->max_logits_M * 64u * 4u);
    if (eng->opts.dense_mode != INK2_DENSE_BF16) {
        eng->d_deq_scratch = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_Q_DIM * INK2_H * sizeof(__nv_bfloat16));
    }

    if (eng->dspark) {
        for (int ti = 0; ti < 4; ++ti) {
            eng->d_dspark_taps[ti] = (__nv_bfloat16*)eng->alloc_gpu((size_t)M * INK2_H * sizeof(__nv_bfloat16));
        }
        eng->d_sconv_verify_in = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_N_LOGICAL * SCONV_VIN_LAYER_ELEMS * sizeof(__nv_bfloat16));
        eng->d_swa_verify_k    = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_N_SWA_LOGICAL * 8u * INK2_KV_DIM * sizeof(__nv_bfloat16));
        eng->d_swa_verify_v    = (__nv_bfloat16*)eng->alloc_gpu((size_t)INK2_N_SWA_LOGICAL * 8u * INK2_KV_DIM * sizeof(__nv_bfloat16));
        if (!eng->d_dspark_taps[0] || !eng->d_dspark_taps[1] || !eng->d_dspark_taps[2] || !eng->d_dspark_taps[3] ||
            !eng->d_sconv_verify_in || !eng->d_swa_verify_k || !eng->d_swa_verify_v ||
            cudaEventCreate(&eng->ev_spec_t0) != cudaSuccess ||
            cudaEventCreate(&eng->ev_spec_t1) != cudaSuccess ||
            cudaEventCreate(&eng->ev_spec_t2) != cudaSuccess) {
            inkling2_engine_free(eng.release());
            return nullptr;
        }
        inkling2::dspark_reset(eng->dspark, eng->stream);
        eng->dspark_slot0_valid = true;
        eng->dspark_slot0_pos   = 0u;
    }

    if (!eng->d_logits || !eng->d_rel_logits || !eng->d_moe_act ||
        (eng->opts.dense_mode != INK2_DENSE_BF16 && !eng->d_deq_scratch)) {
        inkling2_engine_free(eng.release());
        return nullptr;
    }

    cudaStreamSynchronize(eng->stream);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_load_s) *out_load_s = load_s;
    std::fprintf(stderr, "[Inkling2Engine] Loaded %s weights%s%s in %.2fs (GPU=%.2f GB, max_batch=%u, max_ctx=%u, pages=%u)\n",
                 inkling2_dense_mode_name(eng->opts.dense_mode),
                 eng->dspark ? " + DSpark-" : "",
                 eng->dspark ? inkling2_dspark_quant_name(eng->opts.dspark_quant) : "",
                 load_s, (double)eng->gpu_alloc_bytes / 1e9,
                 eng->opts.max_batch, eng->opts.max_ctx, eng->kv_pool_pages);
    return eng.release();
}

void inkling2_engine_free(Inkling2Engine* eng) {
    if (!eng) return;
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    if (eng->ev_spec_t0) cudaEventDestroy(eng->ev_spec_t0);
    if (eng->ev_spec_t1) cudaEventDestroy(eng->ev_spec_t1);
    if (eng->ev_spec_t2) cudaEventDestroy(eng->ev_spec_t2);
    if (eng->dspark) {
        inkling2::dspark_free(eng->dspark);
        eng->dspark = nullptr;
    }
    if (eng->c1_greedy_exec)  cudaGraphExecDestroy(eng->c1_greedy_exec);
    if (eng->c1_greedy_graph) cudaGraphDestroy(eng->c1_greedy_graph);
    if (eng->c1_logits_exec)  cudaGraphExecDestroy(eng->c1_logits_exec);
    if (eng->c1_logits_graph) cudaGraphDestroy(eng->c1_logits_graph);
    for (void* p : eng->gpu_allocs) cudaFree(p);
    if (eng->cublas) cublasDestroy(eng->cublas);
    if (eng->stream) cudaStreamDestroy(eng->stream);
    delete eng;
}

double   inkling2_engine_gpu_allocated_gb(const Inkling2Engine* eng) { return eng ? (double)eng->gpu_alloc_bytes / 1e9 : 0.0; }
uint32_t inkling2_engine_max_batch(const Inkling2Engine* eng)        { return eng ? eng->opts.max_batch : 0u; }
uint32_t inkling2_engine_max_ctx(const Inkling2Engine* eng)          { return eng ? eng->opts.max_ctx : 0u; }
uint32_t inkling2_engine_prefill_chunk_cap(const Inkling2Engine* eng){ return eng ? eng->opts.prefill_chunk : 0u; }
bool     inkling2_engine_is_paged_kv(const Inkling2Engine* eng)      { return eng ? eng->opts.paged_kv : false; }
uint32_t inkling2_engine_kv_pool_pages(const Inkling2Engine* eng)    { return eng ? eng->kv_pool_pages : 0u; }
uint32_t inkling2_engine_max_pages_per_seq(const Inkling2Engine* eng){ return eng ? eng->max_pages_per_seq : 0u; }
bool     inkling2_engine_is_kv_fp8(const Inkling2Engine* eng)        { return eng ? eng->opts.kv_fp8 : false; }
Inkling2DenseMode inkling2_engine_dense_mode(const Inkling2Engine* eng) {
    return eng ? eng->opts.dense_mode : INK2_DENSE_BF16;
}
const char* inkling2_dense_mode_name(Inkling2DenseMode mode) {
    switch (mode) {
        case INK2_DENSE_FP8:        return "fp8";
        case INK2_DENSE_NVFP4_ATTN: return "nvfp4_attn";
        case INK2_DENSE_INT8:       return "int8";
        case INK2_DENSE_BF16:
        default:                    return "bf16";
    }
}
bool inkling2_engine_has_dspark(const Inkling2Engine* eng) {
    return eng && eng->dspark != nullptr;
}
Inkling2DSparkQuant inkling2_engine_dspark_quant(const Inkling2Engine* eng) {
    return eng ? eng->opts.dspark_quant : INK2_DSPARK_FP8;
}
const char* inkling2_dspark_quant_name(Inkling2DSparkQuant q) {
    switch (q) {
        case INK2_DSPARK_BF16:  return "bf16";
        case INK2_DSPARK_NVFP4: return "nvfp4";
        case INK2_DSPARK_FP8:
        default:                return "fp8";
    }
}
bool inkling2_engine_dspark_slot0_valid(const Inkling2Engine* eng) {
    return eng && eng->dspark != nullptr && eng->dspark_slot0_valid &&
           eng->dspark_slot0_pos == eng->h_session_pos[0];
}

void inkling2_engine_sync_stream(Inkling2Engine* eng) {
    if (eng && eng->stream) cudaStreamSynchronize(eng->stream);
}

void inkling2_engine_reset_session(Inkling2Engine* eng, uint32_t sess) {
    if (!eng || sess >= eng->opts.max_batch) return;
    eng->h_session_pos[sess] = 0u;
    cudaMemsetAsync(eng->d_sconv + (size_t)sess * SCONV_SLOT_FLOATS, 0,
                    SCONV_SLOT_FLOATS * sizeof(float), eng->stream);
    if (sess == 0u && eng->dspark) {
        inkling2::dspark_reset(eng->dspark, eng->stream);
        eng->dspark_slot0_pos   = 0u;
        eng->dspark_slot0_valid = true;
    }
}

uint32_t inkling2_engine_session_pos(const Inkling2Engine* eng, uint32_t sess) {
    if (!eng || sess >= eng->opts.max_batch) return 0u;
    return eng->h_session_pos[sess];
}

bool inkling2_engine_set_session_pages(Inkling2Engine* eng, uint32_t sess,
                                       const int32_t* pages, uint32_t num_pages) {
    if (!eng || sess >= eng->opts.max_batch || num_pages > eng->max_pages_per_seq) return false;
    int32_t* dst_h = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
    if (num_pages > 0u) std::memcpy(dst_h, pages, num_pages * sizeof(int32_t));
    int32_t* dst_d = eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq;
    if (num_pages > 0u) {
        CUDA_CHECK(cudaMemcpyAsync(dst_d, pages, num_pages * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    }
    return true;
}

bool inkling2_engine_copy_kv_page(Inkling2Engine* eng, int32_t dst_page, int32_t src_page) {
    if (!eng || dst_page < 0 || src_page < 0 ||
        (uint32_t)dst_page >= eng->kv_pool_pages || (uint32_t)src_page >= eng->kv_pool_pages) return false;
    launch_copy_kv_page(eng->d_full_k, eng->d_full_v, dst_page, src_page, eng->stream);
    return true;
}

size_t inkling2_engine_snapshot_bytes(const Inkling2Engine* /*eng*/) {
    const size_t swa_bytes = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV * INK2_D * sizeof(__nv_bfloat16);
    return SCONV_SLOT_FLOATS * sizeof(float) + 2u * swa_bytes;
}

Inkling2StateSnapshot* inkling2_engine_alloc_snapshot(Inkling2Engine* /*eng*/) {
    const size_t swa_bytes = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV * INK2_D * sizeof(__nv_bfloat16);
    auto* snap = new Inkling2StateSnapshot();
    if (cudaMalloc(&snap->d_sconv_state, SCONV_SLOT_FLOATS * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&snap->d_swa_k, swa_bytes) != cudaSuccess ||
        cudaMalloc(&snap->d_swa_v, swa_bytes) != cudaSuccess) {
        inkling2_engine_free_snapshot(snap);
        return nullptr;
    }
    return snap;
}

void inkling2_engine_free_snapshot(Inkling2StateSnapshot* snap) {
    if (!snap) return;
    if (snap->d_sconv_state) cudaFree(snap->d_sconv_state);
    if (snap->d_swa_k) cudaFree(snap->d_swa_k);
    if (snap->d_swa_v) cudaFree(snap->d_swa_v);
    delete snap;
}

bool inkling2_engine_save_snapshot(Inkling2Engine* eng, uint32_t sess, Inkling2StateSnapshot* snap) {
    if (!eng || !snap || sess >= eng->opts.max_batch) return false;
    const size_t swa_elems = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV * INK2_D;
    CUDA_CHECK(cudaMemcpyAsync(snap->d_sconv_state, eng->d_sconv + (size_t)sess * SCONV_SLOT_FLOATS,
                               SCONV_SLOT_FLOATS * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(snap->d_swa_k, eng->d_swa_k + (size_t)sess * swa_elems,
                               swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(snap->d_swa_v, eng->d_swa_v + (size_t)sess * swa_elems,
                               swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, eng->stream));
    return true;
}

bool inkling2_engine_restore_snapshot(Inkling2Engine* eng, uint32_t sess,
                                      const Inkling2StateSnapshot* snap, uint32_t restored_pos) {
    if (!eng || sess >= eng->opts.max_batch) return false;
    eng->h_session_pos[sess] = restored_pos;
    if (sess == 0u && eng->dspark) {
        if (restored_pos == 0u) {
            inkling2::dspark_reset(eng->dspark, eng->stream);
            eng->dspark_slot0_pos   = 0u;
            eng->dspark_slot0_valid = true;
        } else {
            eng->dspark_slot0_valid = false;
        }
    }
    if (!snap) return true;
    const size_t swa_elems = (size_t)INK2_N_SWA_LOGICAL * INK2_SWA_WINDOW * INK2_HKV * INK2_D;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_sconv + (size_t)sess * SCONV_SLOT_FLOATS, snap->d_sconv_state,
                               SCONV_SLOT_FLOATS * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_swa_k + (size_t)sess * swa_elems, snap->d_swa_k,
                               swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_swa_v + (size_t)sess * swa_elems, snap->d_swa_v,
                               swa_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, eng->stream));
    return true;
}

bool inkling2_engine_prefill_chunk(Inkling2Engine* eng,
                                   uint32_t sess,
                                   const int32_t* tokens,
                                   uint32_t T,
                                   bool compute_next_token,
                                   const Inkling2SamplingParams* sampling,
                                   int32_t* next_token_out) {
    return inkling2_engine_prefill_chunk_ex(
        eng, sess, tokens, T, compute_next_token, sampling, next_token_out, true);
}

bool inkling2_engine_prefill_chunk_ex(Inkling2Engine* eng,
                                      uint32_t sess,
                                      const int32_t* tokens,
                                      uint32_t T,
                                      bool compute_next_token,
                                      const Inkling2SamplingParams* sampling,
                                      int32_t* next_token_out,
                                      bool init_spec_slot0) {
    if (!eng || sess >= eng->opts.max_batch || T == 0u || !tokens) return false;
    uint32_t offset = 0u;
    while (offset < T) {
        const uint32_t chunk = std::min(T - offset, eng->max_M);
        const uint32_t start_pos = eng->h_session_pos[sess];
        if (start_pos + chunk > eng->opts.max_ctx) return false;

        std::vector<uint32_t> h_pos(chunk);
        std::vector<uint32_t> h_slots(chunk, sess);
        for (uint32_t i = 0u; i < chunk; ++i) h_pos[i] = start_pos + i;

        CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in, tokens + offset, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in, h_pos.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in, h_slots.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

        const bool do_taps = (eng->dspark != nullptr && sess == 0u && init_spec_slot0 &&
                              eng->dspark_slot0_valid && start_pos == eng->dspark_slot0_pos);
        if (!eng->forward_trunk(chunk, /*is_prefill=*/true, sess, start_pos, eng->d_slot_in, eng->d_pos_in,
                                false, /*is_verify_m8=*/false, /*record_taps=*/do_taps)) {
            return false;
        }
        eng->h_session_pos[sess] = start_pos + chunk;
        if (do_taps) {
            const __nv_bfloat16* taps4[4] = {
                eng->d_dspark_taps[0], eng->d_dspark_taps[1],
                eng->d_dspark_taps[2], eng->d_dspark_taps[3]
            };
            if (!inkling2::dspark_commit_context_tokens(eng->dspark, taps4, chunk, (int32_t)start_pos, eng->stream)) {
                return false;
            }
            eng->dspark_slot0_pos = start_pos + chunk;
        } else if (eng->dspark && sess == 0u) {
            eng->dspark_slot0_valid = false;
        }
        offset += chunk;

        if (offset == T && compute_next_token && next_token_out) {
            const __nv_bfloat16* last_h = eng->d_h_next + (size_t)(chunk - 1u) * INK2_H;
            if (!eng->gemm_unembed_f32(last_h, eng->d_logits, 1u)) return false;
            launch_logit_softcap(eng->d_logits, 1u, INK2_VOCAB_UNPADDED, eng->stream);
            if (!sampling || sampling->temperature <= 0.0f || sampling->top_k == 1u) {
                launch_argmax_f32(eng->d_logits, eng->d_argmax_v, eng->d_argmax_i,
                                  eng->d_tok_out, 1u, INK2_VOCAB_UNPADDED, eng->stream);
                CUDA_CHECK(cudaMemcpyAsync(next_token_out, eng->d_tok_out, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            } else {
                std::vector<float> h_logits(INK2_VOCAB_UNPADDED);
                CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), eng->d_logits, INK2_VOCAB_UNPADDED * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                *next_token_out = eng->sample_from_logits_host(h_logits.data(), sampling);
            }
        }
    }
    return true;
}

bool inkling2_engine_decode_slots(Inkling2Engine* eng,
                                  uint32_t B,
                                  const uint32_t* slot_ids,
                                  const int32_t* input_tokens,
                                  const Inkling2SamplingParams* sampling_params,
                                  int32_t* next_tokens_out) {
    if (!eng || B == 0u || B > eng->opts.max_batch || !slot_ids || !input_tokens || !next_tokens_out) return false;
    std::vector<uint32_t> h_pos(B);
    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        if (s == 0u && eng->dspark) eng->dspark_slot0_valid = false;
        h_pos[b] = eng->h_session_pos[s];
        if (h_pos[b] >= eng->opts.max_ctx) return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in,  input_tokens, B * sizeof(int32_t),  cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in, slot_ids,     B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in,  h_pos.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

    bool all_greedy = true;
    if (sampling_params) {
        for (uint32_t b = 0u; b < B; ++b) {
            if (sampling_params[b].temperature > 0.0f && sampling_params[b].top_k != 1u) {
                all_greedy = false;
                break;
            }
        }
    }

    if (B == 1u && eng->opts.use_cuda_graph) {
        if (all_greedy) {
            if (!eng->c1_greedy_exec) {
                CUDA_CHECK(cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeRelaxed));
                bool ok = eng->forward_trunk(1u, /*is_prefill=*/false, 0u, 0u, eng->d_slot_in, eng->d_pos_in, false) &&
                          eng->gemm_unembed_f32(eng->d_h_next, eng->d_logits, 1u);
                if (ok) {
                    /* Softcap 30*tanh(x/30) is strictly monotonic, so greedy argmax skips it! */
                    launch_argmax_f32(eng->d_logits, eng->d_argmax_v, eng->d_argmax_i,
                                      eng->d_tok_out, 1u, INK2_VOCAB_UNPADDED, eng->stream);
                }
                cudaError_t ce = cudaStreamEndCapture(eng->stream, &eng->c1_greedy_graph);
                if (!ok || ce != cudaSuccess) return false;
                CUDA_CHECK(cudaGraphInstantiate(&eng->c1_greedy_exec, eng->c1_greedy_graph, 0));
            }
            CUDA_CHECK(cudaGraphLaunch(eng->c1_greedy_exec, eng->stream));
            eng->h_session_pos[slot_ids[0]] = h_pos[0] + 1u;
            CUDA_CHECK(cudaMemcpyAsync(next_tokens_out, eng->d_tok_out, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            return true;
        } else {
            if (!eng->c1_logits_exec) {
                CUDA_CHECK(cudaStreamBeginCapture(eng->stream, cudaStreamCaptureModeRelaxed));
                bool ok = eng->forward_trunk(1u, /*is_prefill=*/false, 0u, 0u, eng->d_slot_in, eng->d_pos_in, false) &&
                          eng->gemm_unembed_f32(eng->d_h_next, eng->d_logits, 1u);
                if (ok) {
                    launch_logit_softcap(eng->d_logits, 1u, INK2_VOCAB_UNPADDED, eng->stream);
                }
                cudaError_t ce = cudaStreamEndCapture(eng->stream, &eng->c1_logits_graph);
                if (!ok || ce != cudaSuccess) return false;
                CUDA_CHECK(cudaGraphInstantiate(&eng->c1_logits_exec, eng->c1_logits_graph, 0));
            }
            CUDA_CHECK(cudaGraphLaunch(eng->c1_logits_exec, eng->stream));
            eng->h_session_pos[slot_ids[0]] = h_pos[0] + 1u;
            std::vector<float> h_logits(INK2_VOCAB_UNPADDED);
            CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), eng->d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            next_tokens_out[0] = eng->sample_from_logits_host(h_logits.data(), &sampling_params[0]);
            return true;
        }
    }

    if (!eng->forward_trunk(B, /*is_prefill=*/false, 0u, 0u, eng->d_slot_in, eng->d_pos_in, false)) {
        return false;
    }

    for (uint32_t b = 0u; b < B; ++b) {
        eng->h_session_pos[slot_ids[b]] = h_pos[b] + 1u;
    }

    if (!eng->gemm_unembed_f32(eng->d_h_next, eng->d_logits, B)) return false;
    launch_logit_softcap(eng->d_logits, B, INK2_VOCAB_UNPADDED, eng->stream);

    if (all_greedy) {
        launch_argmax_f32(eng->d_logits, eng->d_argmax_v, eng->d_argmax_i,
                          eng->d_tok_out, B, INK2_VOCAB_UNPADDED, eng->stream);
        CUDA_CHECK(cudaMemcpyAsync(next_tokens_out, eng->d_tok_out, B * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    } else {
        std::vector<float> h_logits((size_t)B * INK2_VOCAB_UNPADDED);
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), eng->d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        for (uint32_t b = 0u; b < B; ++b) {
            next_tokens_out[b] = eng->sample_from_logits_host(
                h_logits.data() + (size_t)b * INK2_VOCAB_UNPADDED, &sampling_params[b]);
        }
    }
    return true;
}

bool inkling2_engine_eval_logits(Inkling2Engine* eng,
                                 const int32_t* tokens,
                                 uint32_t T,
                                 const uint32_t* eval_positions,
                                 uint32_t num_eval,
                                 float* out_logits_host,
                                 int32_t* out_next_token,
                                 bool dump_layer_debug) {
    if (!eng || T == 0u || !tokens) return false;
    inkling2_engine_reset_session(eng, 0u);

    uint32_t offset = 0u;
    while (offset < T) {
        const uint32_t chunk = std::min(T - offset, eng->max_M);
        std::vector<uint32_t> h_pos(chunk);
        std::vector<uint32_t> h_slots(chunk, 0u);
        for (uint32_t i = 0u; i < chunk; ++i) h_pos[i] = offset + i;

        CUDA_CHECK(cudaMemcpyAsync(eng->d_tok_in, tokens + offset, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_pos_in, h_pos.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_in, h_slots.data(), chunk * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream));

        const bool do_taps = (eng->dspark != nullptr && eng->dspark_slot0_valid && offset == eng->dspark_slot0_pos);
        if (!eng->forward_trunk(chunk, /*is_prefill=*/true, 0u, offset, eng->d_slot_in, eng->d_pos_in,
                                dump_layer_debug && (offset + chunk == T), /*is_verify_m8=*/false, /*record_taps=*/do_taps)) {
            return false;
        }
        eng->h_session_pos[0] = offset + chunk;
        if (do_taps) {
            const __nv_bfloat16* taps4[4] = {
                eng->d_dspark_taps[0], eng->d_dspark_taps[1],
                eng->d_dspark_taps[2], eng->d_dspark_taps[3]
            };
            if (!inkling2::dspark_commit_context_tokens(eng->dspark, taps4, chunk, (int32_t)offset, eng->stream)) {
                return false;
            }
            eng->dspark_slot0_pos = offset + chunk;
        }

        /* Compute logits for any eval_positions falling inside [offset, offset + chunk) */
        for (uint32_t ei = 0u; ei < num_eval; ++ei) {
            uint32_t ep = eval_positions[ei];
            if (ep >= offset && ep < offset + chunk) {
                const __nv_bfloat16* hp = eng->d_h_next + (size_t)(ep - offset) * INK2_H;
                if (!eng->gemm_unembed_f32(hp, eng->d_logits, 1u)) return false;
                launch_logit_softcap(eng->d_logits, 1u, INK2_VOCAB_UNPADDED, eng->stream);
                CUDA_CHECK(cudaMemcpyAsync(out_logits_host + (size_t)ei * INK2_VOCAB_UNPADDED,
                                           eng->d_logits, INK2_VOCAB_UNPADDED * sizeof(float),
                                           cudaMemcpyDeviceToHost, eng->stream));
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
            }
        }

        if (offset + chunk == T && out_next_token) {
            const __nv_bfloat16* hp = eng->d_h_next + (size_t)(chunk - 1u) * INK2_H;
            if (!eng->gemm_unembed_f32(hp, eng->d_logits, 1u)) return false;
            launch_logit_softcap(eng->d_logits, 1u, INK2_VOCAB_UNPADDED, eng->stream);
            launch_argmax_f32(eng->d_logits, eng->d_argmax_v, eng->d_argmax_i,
                              eng->d_tok_out, 1u, INK2_VOCAB_UNPADDED, eng->stream);
            CUDA_CHECK(cudaMemcpyAsync(out_next_token, eng->d_tok_out, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        }

        offset += chunk;
    }
    return true;
}

namespace {

static void build_softmax_probs_f64(const float* logits, float temperature,
                                    uint32_t top_k, float top_p,
                                    std::vector<double>& probs_out) {
    constexpr uint32_t V = INK2_VOCAB_UNPADDED;
    probs_out.assign(V, 0.0);
    const double inv_t = 1.0 / (double)std::max(temperature, 1e-6f);
    double mx = -1e300;
    for (uint32_t v = 0u; v < V; ++v) {
        const double z = (double)logits[v] * inv_t;
        if (z > mx) mx = z;
    }

    const bool use_filter = (top_k > 0u && top_k < V) || (top_p > 0.0f && top_p < 1.0f);
    if (!use_filter) {
        double sum = 0.0;
        for (uint32_t v = 0u; v < V; ++v) {
            const double w = std::exp((double)logits[v] * inv_t - mx);
            probs_out[v] = w;
            sum += w;
        }
        const double inv_s = (sum > 0.0) ? (1.0 / sum) : 0.0;
        for (uint32_t v = 0u; v < V; ++v) probs_out[v] *= inv_s;
        return;
    }

    /* Exact top-k / top-p filtered target distribution over full vocab */
    std::vector<std::pair<double, uint32_t>> cand;
    cand.reserve(512u);
    const double cutoff = mx - 30.0;
    for (uint32_t v = 0u; v < V; ++v) {
        const double z = (double)logits[v] * inv_t;
        if (z >= cutoff) cand.emplace_back(z, v);
    }
    if (cand.empty()) {
        probs_out[0] = 1.0;
        return;
    }
    uint32_t keep_k = (top_k > 0u && top_k < (uint32_t)cand.size()) ? top_k : (uint32_t)cand.size();
    if (keep_k < (uint32_t)cand.size()) {
        std::partial_sort(cand.begin(), cand.begin() + keep_k, cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(keep_k);
    } else {
        std::sort(cand.begin(), cand.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    double sum = 0.0;
    std::vector<double> w(cand.size());
    for (size_t i = 0u; i < cand.size(); ++i) {
        w[i] = std::exp(cand[i].first - cand[0].first);
        sum += w[i];
    }
    const double inv_s = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (double& x : w) x *= inv_s;

    size_t keep = cand.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0u; i < w.size(); ++i) {
            cum += w[i];
            if (cum >= (double)top_p) { keep = i + 1u; break; }
        }
    }
    double norm = 0.0;
    for (size_t i = 0u; i < keep; ++i) norm += w[i];
    const double inv_n = (norm > 0.0) ? (1.0 / norm) : 0.0;
    for (size_t i = 0u; i < keep; ++i) {
        probs_out[cand[i].second] = w[i] * inv_n;
    }
}

static int32_t sample_categorical_f64(const std::vector<double>& p, double u01) {
    double acc = 0.0;
    int32_t last_nz = 0;
    for (uint32_t v = 0u; v < (uint32_t)p.size(); ++v) {
        if (p[v] > 0.0) {
            last_nz = (int32_t)v;
            acc += p[v];
            if (u01 <= acc) return (int32_t)v;
        }
    }
    return last_nz;
}

} /* anonymous namespace */

bool inkling2_engine_spec_step_slot0(Inkling2Engine* eng,
                                     int32_t cur_tok,
                                     uint32_t max_emit,
                                     int32_t* out_tokens_8,
                                     uint32_t* out_count,
                                     uint64_t* out_drafted,
                                     uint64_t* out_accepted,
                                     const Inkling2SamplingParams* sampling,
                                     double* out_draft_ms,
                                     double* out_verify_ms) {
    if (!eng || !out_tokens_8 || !out_count || max_emit == 0u) return false;
    if (out_drafted)   *out_drafted   = 0ull;
    if (out_accepted)  *out_accepted  = 0ull;
    if (out_draft_ms)  *out_draft_ms  = 0.0;
    if (out_verify_ms) *out_verify_ms = 0.0;

    const uint32_t pos0 = eng->h_session_pos[0];
    if (pos0 >= eng->opts.max_ctx) return false;

    /* Safe single-token fallback if DSpark is disabled, desynced, near max_ctx, or only 1 token left */
    if (!eng->dspark || !eng->dspark_slot0_valid || eng->dspark_slot0_pos != pos0 ||
        pos0 + 8u > eng->opts.max_ctx || max_emit == 1u) {
        const uint32_t slot0 = 0u;
        int32_t next_tok = 0;
        if (!inkling2_engine_decode_slots(eng, 1u, &slot0, &cur_tok, sampling, &next_tok)) {
            return false;
        }
        out_tokens_8[0] = next_tok;
        *out_count = 1u;
        return true;
    }

    const bool is_greedy = (!sampling || sampling->temperature <= 0.0f || sampling->top_k == 1u);
    const bool want_timing = (out_draft_ms != nullptr || out_verify_ms != nullptr);
    const uint32_t limit = std::min(8u, max_emit);

    uint64_t rng_seed = 0ull;
    if (!is_greedy) {
        if (!eng->d_dspark_draft_logits) {
            eng->d_dspark_draft_logits = (float*)eng->alloc_gpu(
                (size_t)inkling2::DSPARK_NUM_DRAFT * INK2_VOCAB_UNPADDED * sizeof(float));
            eng->d_dspark_draft_probs  = (float*)eng->alloc_gpu(
                (size_t)inkling2::DSPARK_NUM_DRAFT * sizeof(float));
            if (!eng->d_dspark_draft_logits || !eng->d_dspark_draft_probs) return false;
        }
        const uint64_t base_seed = (sampling->seed != 0ull) ? sampling->seed : 0x9e3779b97f4a7c15ull;
        rng_seed = base_seed ^ (sampling->counter * 0xbf58476d1ce4e5b9ull) ^
                   (++eng->dspark_rng_counter * 0x94d049bb133111ebull);
    }

    /* 1. DSpark Block-8 draft (7 tokens) */
    if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t0, eng->stream));
    if (is_greedy) {
        if (!inkling2::dspark_draft_block(eng->dspark, cur_tok, (int32_t)pos0, eng->stream)) return false;
    } else {
        if (!inkling2::dspark_draft_block_stochastic(
                eng->dspark, cur_tok, (int32_t)pos0,
                sampling->temperature, sampling->top_p, (int32_t)sampling->top_k,
                rng_seed, eng->d_dspark_draft_probs, eng->stream, eng->d_dspark_draft_logits)) {
            return false;
        }
    }
    if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t1, eng->stream));

    /* 2. Zero-sync GPU input prep & Transactional M=8 Target Causal Verify */
    launch_prep_verify_m8_inputs(cur_tok, inkling2::dspark_draft_out_dev(eng->dspark), pos0,
                                 eng->d_tok_in, eng->d_pos_in, eng->d_slot_in, eng->stream);

    if (!eng->forward_trunk(8u, /*is_prefill=*/true, /*prefill_sess=*/0u, /*prefill_start_pos=*/pos0,
                            eng->d_slot_in, eng->d_pos_in, false, /*is_verify_m8=*/true, /*record_taps=*/true)) {
        return false;
    }
    if (!eng->gemm_unembed_f32(eng->d_h_next, eng->d_logits, 8u)) return false;

    uint32_t acc = 0u;
    uint64_t n_accepted_drafts = 0ull;

    if (is_greedy) {
        /* Strictly monotonic softcap: greedy argmax skips logit softcap! */
        launch_argmax_f32(eng->d_logits, eng->d_argmax_v, eng->d_argmax_i,
                          eng->d_tok_out, 8u, INK2_VOCAB_UNPADDED, eng->stream);
        if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t2, eng->stream));

        int32_t h_target[8] = {};
        int32_t h_draft[7]  = {};
        CUDA_CHECK(cudaMemcpyAsync(h_target, eng->d_tok_out, 8u * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, eng->stream));
        if (!inkling2::dspark_copy_drafts_to_host(eng->dspark, h_draft, eng->stream)) return false;
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));

        for (uint32_t i = 0u; i < 7u; ++i) {
            const int32_t t_tok = h_target[i];
            out_tokens_8[acc++] = t_tok;
            if (t_tok == INK2_EOS_ID || acc >= limit) {
                if (t_tok == h_draft[i]) ++n_accepted_drafts;
                break;
            }
            if (t_tok == h_draft[i]) {
                ++n_accepted_drafts;
            } else {
                break;
            }
        }
        if (n_accepted_drafts == 7ull && acc == 7u && acc < limit &&
            out_tokens_8[acc - 1u] != INK2_EOS_ID) {
            out_tokens_8[acc++] = h_target[7];
        }
    } else {
        /* Exact Leviathan et al. stochastic rejection sampling over full 200,058 vocab */
        launch_logit_softcap(eng->d_logits, 8u, INK2_VOCAB_UNPADDED, eng->stream);
        if (want_timing) CUDA_CHECK(cudaEventRecord(eng->ev_spec_t2, eng->stream));

        std::vector<float> h_t_logits((size_t)8u * INK2_VOCAB_UNPADDED);
        std::vector<float> h_d_logits((size_t)7u * INK2_VOCAB_UNPADDED);
        int32_t h_draft[7] = {};
        CUDA_CHECK(cudaMemcpyAsync(h_t_logits.data(), eng->d_logits,
                                   h_t_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(h_d_logits.data(), eng->d_dspark_draft_logits,
                                   h_d_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
        if (!inkling2::dspark_copy_drafts_to_host(eng->dspark, h_draft, eng->stream)) return false;
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));

        std::mt19937_64 rng(rng_seed ^ 0xd1b54a32d192ed03ull);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<double> p_vec, q_vec, res_vec;

        for (uint32_t i = 0u; i < 7u; ++i) {
            build_softmax_probs_f64(h_t_logits.data() + (size_t)i * INK2_VOCAB_UNPADDED,
                                    sampling->temperature, sampling->top_k, sampling->top_p, p_vec);
            build_softmax_probs_f64(h_d_logits.data() + (size_t)i * INK2_VOCAB_UNPADDED,
                                    sampling->temperature, 0u, 1.0f, q_vec);
            const int32_t x = h_draft[i];
            const double px = (x >= 0 && (uint32_t)x < INK2_VOCAB_UNPADDED) ? p_vec[(uint32_t)x] : 0.0;
            const double qx = (x >= 0 && (uint32_t)x < INK2_VOCAB_UNPADDED) ? q_vec[(uint32_t)x] : 0.0;
            const double r = u01(rng);
            const bool accepted = (qx > 0.0) ? (r * qx <= px) : (px > 0.0);
            if (accepted) {
                out_tokens_8[acc++] = x;
                ++n_accepted_drafts;
                if (x == INK2_EOS_ID || acc >= limit) break;
            } else {
                res_vec.resize(INK2_VOCAB_UNPADDED);
                double rsum = 0.0;
                for (uint32_t v = 0u; v < INK2_VOCAB_UNPADDED; ++v) {
                    const double diff = p_vec[v] - q_vec[v];
                    res_vec[v] = (diff > 0.0) ? diff : 0.0;
                    rsum += res_vec[v];
                }
                int32_t tok = 0;
                if (rsum > 1e-15) {
                    const double inv_r = 1.0 / rsum;
                    for (uint32_t v = 0u; v < INK2_VOCAB_UNPADDED; ++v) res_vec[v] *= inv_r;
                    tok = sample_categorical_f64(res_vec, u01(rng));
                } else {
                    tok = sample_categorical_f64(p_vec, u01(rng));
                }
                out_tokens_8[acc++] = tok;
                break;
            }
        }
        if (n_accepted_drafts == 7ull && acc == 7u && acc < limit &&
            out_tokens_8[acc - 1u] != INK2_EOS_ID) {
            build_softmax_probs_f64(h_t_logits.data() + (size_t)7u * INK2_VOCAB_UNPADDED,
                                    sampling->temperature, sampling->top_k, sampling->top_p, p_vec);
            out_tokens_8[acc++] = sample_categorical_f64(p_vec, u01(rng));
        }
    }

    if (want_timing) {
        float d_ms = 0.0f, v_ms = 0.0f;
        cudaEventElapsedTime(&d_ms, eng->ev_spec_t0, eng->ev_spec_t1);
        cudaEventElapsedTime(&v_ms, eng->ev_spec_t1, eng->ev_spec_t2);
        if (out_draft_ms)  *out_draft_ms  = (double)d_ms;
        if (out_verify_ms) *out_verify_ms = (double)v_ms;
    }

    /* 3. Exact 1-launch transactional commits for accepted prefix 0..acc-1 (sconv + SWA + DSpark) */
    launch_sconv_commit_prefix(eng->d_sconv, eng->d_sconv_verify_in, acc, eng->stream);
    launch_swa_verify_commit_all(eng->d_swa_verify_k, eng->d_swa_verify_v,
                                 eng->d_swa_k, eng->d_swa_v, pos0, acc, eng->stream);
    const __nv_bfloat16* taps4[4] = {
        eng->d_dspark_taps[0], eng->d_dspark_taps[1],
        eng->d_dspark_taps[2], eng->d_dspark_taps[3]
    };
    if (!inkling2::dspark_commit_context_tokens(eng->dspark, taps4, acc, (int32_t)pos0, eng->stream)) {
        return false;
    }

    eng->h_session_pos[0] = pos0 + acc;
    eng->dspark_slot0_pos = pos0 + acc;
    *out_count = acc;
    if (out_drafted)  *out_drafted  = 7ull;
    if (out_accepted) *out_accepted = n_accepted_drafts;
    return true;
}
