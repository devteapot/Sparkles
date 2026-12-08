#pragma once
/*
 * Zero-dependency CUDA Qwen4 27-layer ViT + 2x2 Spatial Merger, CPU RGB
 * preprocessor (smart_resize + antialiased Catmull-Rom bicubic + patchify),
 * Q4VIS1 binary sidecar loader, and GPU LRU embedding cache for NVIDIA GB10
 * (sm_121a).
 *
 * Pure host header (ZERO __device__ / __global__ code) so qwen4_engine.cu
 * and C++ callers can include it without ptxas overhead.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stddef.h>

#include <string>
#include <unordered_map>
#include <vector>

/* ============================================================================
 * Q4VIS1 Binary Sidecar Container Format (byte-exact with tools/pack_qwen4_vision.py)
 * ============================================================================ */

#define Q4VIS_MAGIC        "Q4VIS1\0\0"
#define Q4VIS_VERSION      1u
#define Q4VIS_ALIGN        64u
#define Q4VIS_MAX_PATCHES  65536u /* 4096x4096 -> 256x256 patches -> 16384 visual tokens */

enum Q4VisDtype : uint32_t {
    Q4VIS_DTYPE_BF16     = 0u,
    Q4VIS_DTYPE_FP32     = 1u,
    Q4VIS_DTYPE_FP8_E4M3 = 2u,
};

struct __attribute__((packed)) Q4VisHeader {
    char     magic[8];          // "Q4VIS1\0\0"
    uint32_t version;           // 1
    uint32_t num_tensors;       // 333
    uint32_t depth;             // 27
    uint32_t hidden_size;       // 1152
    uint32_t intermediate;      // 4304
    uint32_t num_heads;         // 16
    uint32_t patch_size;        // 16
    uint32_t temporal_patch;    // 2
    uint32_t spatial_merge;     // 2
    uint32_t in_channels;       // 3
    uint32_t num_pos_embed;     // 2304
    uint32_t out_hidden_size;   // 2048
    uint32_t flags;             // 0 = BF16
    uint32_t reserved0;         // 0
    uint64_t total_file_bytes;  // exact file size
    uint64_t reserved1;         // 0
};
static_assert(sizeof(Q4VisHeader) == 80, "Q4VisHeader must be 80 bytes");

struct __attribute__((packed)) Q4VisTensorEntry {
    char     name[80];          // NUL-terminated key without "model.visual." prefix
    uint32_t dtype;             // 0=BF16, 1=FP32, 2=FP8_E4M3
    uint32_t ndim;
    uint32_t dims[4];           // patch_embed.proj.weight stored as ndim=2, dims={1152, 1536, 0, 0}
    uint64_t data_offset;       // 64-byte aligned offset from start of file
    uint64_t data_bytes;
    uint32_t crc32;             // IEEE CRC32 of raw payload
    uint32_t reserved;          // 0
};
static_assert(sizeof(Q4VisTensorEntry) == 128, "Q4VisTensorEntry must be 128 bytes");

/* Standard IEEE 802.3 CRC32 (matches Python zlib.crc32(raw) & 0xFFFFFFFF). */
uint32_t q4vis_crc32(const void* data, size_t len);

/* ============================================================================
 * Model Configuration & CPU Image Preprocessor
 * ============================================================================ */

struct Qwen4VisionConfig {
    uint32_t depth           = 27u;
    uint32_t hidden_size     = 1152u;
    uint32_t intermediate    = 4304u;
    uint32_t num_heads       = 16u;
    uint32_t patch_size      = 16u;
    uint32_t temporal_patch  = 2u;
    uint32_t spatial_merge   = 2u;
    uint32_t in_channels     = 3u;
    uint32_t num_pos_embed   = 2304u;
    uint32_t out_hidden_size = 2048u;
    uint32_t pos_side        = 48u;

    uint32_t head_dim() const {
        return num_heads > 0u ? (hidden_size / num_heads) : 0u;
    }
    uint32_t patch_dim() const {
        return in_channels * temporal_patch * patch_size * patch_size;
    }
    uint32_t merged_dim() const {
        return hidden_size * spatial_merge * spatial_merge;
    }
    uint32_t merge_area() const {
        return spatial_merge * spatial_merge;
    }
    uint32_t factor() const {
        return patch_size * spatial_merge;
    }
};

struct Qwen4VisionPreprocessConfig {
    uint64_t min_pixels       = 65536ull;
    uint64_t max_pixels       = 16777216ull;
    uint32_t patch_size       = 16u;
    uint32_t temporal_patch   = 2u;
    uint32_t spatial_merge    = 2u;
    uint32_t in_channels      = 3u;
    double   max_aspect_ratio = 200.0;
};

struct Qwen4VisionPreprocessedImage {
    uint32_t src_width      = 0u;
    uint32_t src_height     = 0u;
    uint32_t resized_width  = 0u;
    uint32_t resized_height = 0u;
    uint32_t grid_t         = 0u;
    uint32_t grid_h         = 0u;
    uint32_t grid_w         = 0u;
    uint32_t num_patches    = 0u; /* grid_t * grid_h * grid_w */
    uint32_t num_tokens     = 0u; /* num_patches / (spatial_merge * spatial_merge) */
    uint64_t content_hash   = 0ull;
    std::vector<float> patches_f32; /* [num_patches, patch_dim] row-major */
};

/* Exact HF Qwen2VL/Qwen4 smart_resize with round-half-to-even. */
bool qwen4_vision_smart_resize(
    uint32_t src_h,
    uint32_t src_w,
    uint32_t factor,
    uint64_t min_pixels,
    uint64_t max_pixels,
    uint32_t* out_h,
    uint32_t* out_w,
    double max_aspect_ratio = 200.0,
    std::string* err = nullptr);

/* Deterministic 64-bit content hash over grid_thw + patch float buffer. */
uint64_t qwen4_vision_hash_patches(
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    const float* patches_f32,
    size_t num_floats);

/* CPU RGB uint8 [H, W, 3] -> smart_resize -> antialiased Catmull-Rom bicubic
 * -> uint8 clamp/round -> normalize (x - 127.5)/127.5 -> merge-block patchify. */
bool qwen4_vision_preprocess_rgb(
    const uint8_t* rgb,
    uint32_t width,
    uint32_t height,
    Qwen4VisionPreprocessedImage* out,
    const Qwen4VisionPreprocessConfig* cfg = nullptr,
    std::string* err = nullptr);

/* ============================================================================
 * Optional Debug Stage Dump Hook (for HF Oracle Verification)
 * ============================================================================ */

struct Qwen4VisionDebugDump {
    bool capture_after_patch_embed = false;
    bool capture_after_pos_embed   = false;
    bool capture_after_block0      = false;
    bool capture_after_block26     = false; /* Captures after last block (depth - 1) */

    std::vector<float> after_patch_embed; /* [N_patches, hidden_size] */
    std::vector<float> after_pos_embed;   /* [N_patches, hidden_size] */
    std::vector<float> after_block0;      /* [N_patches, hidden_size] */
    std::vector<float> after_block26;     /* [N_patches, hidden_size] */
};

/* ============================================================================
 * GPU LRU Visual Embedding Cache (keyed by 64-bit content_hash)
 * ============================================================================ */

struct VisionCachedEmbed {
    uint64_t             content_hash    = 0ull;
    uint32_t             grid_t          = 0u;
    uint32_t             grid_h          = 0u;
    uint32_t             grid_w          = 0u;
    uint32_t             num_tokens      = 0u;
    uint32_t             out_hidden_size = 0u;
    const __nv_bfloat16* d_embeds        = nullptr; /* Non-owning GPU pointer */
};

class VisionEmbedCache {
public:
    VisionEmbedCache() = default;
    explicit VisionEmbedCache(size_t max_entries, size_t max_bytes = 0u);
    ~VisionEmbedCache();

    VisionEmbedCache(const VisionEmbedCache&) = delete;
    VisionEmbedCache& operator=(const VisionEmbedCache&) = delete;

    void configure(size_t max_entries, size_t max_bytes = 0u);
    void clear();

    bool lookup(uint64_t content_hash, VisionCachedEmbed* out);

    /* Copies d_src [num_tokens, out_hidden_size] BF16 into a newly owned GPU slot
     * (evicting LRU entries as needed). Returns true on success. */
    bool insert_copy(
        uint64_t content_hash,
        uint32_t grid_t,
        uint32_t grid_h,
        uint32_t grid_w,
        uint32_t num_tokens,
        uint32_t out_hidden_size,
        const __nv_bfloat16* d_src,
        cudaStream_t stream,
        VisionCachedEmbed* out_view = nullptr);

    /* Zero-extra-alloc slot reservation: allocates (or reuses) a GPU cache slot so
     * callers can write embeddings directly into the cache buffer without an
     * intermediate cudaMalloc + D2D copy + sync + cudaFree. Returns nullptr on failure. */
    __nv_bfloat16* alloc_slot(
        uint64_t content_hash,
        uint32_t grid_t,
        uint32_t grid_h,
        uint32_t grid_w,
        uint32_t num_tokens,
        uint32_t out_hidden_size,
        VisionCachedEmbed* out_view = nullptr);

    /* Removes an entry by content_hash (used to roll back on encode failure). */
    void erase(uint64_t content_hash);

    size_t   size() const { return entries_.size(); }
    size_t   max_entries() const { return max_entries_; }
    size_t   total_bytes() const { return total_bytes_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t evictions() const { return evictions_; }

private:
    struct Entry {
        uint64_t       content_hash    = 0ull;
        uint32_t       grid_t          = 0u;
        uint32_t       grid_h          = 0u;
        uint32_t       grid_w          = 0u;
        uint32_t       num_tokens      = 0u;
        uint32_t       out_hidden_size = 0u;
        __nv_bfloat16* d_embeds        = nullptr;
        size_t         bytes           = 0u;
        uint64_t       last_use_tick   = 0ull;
    };

    void evict_one_lru();

    size_t             max_entries_ = 16u;
    size_t             max_bytes_   = 0u;
    size_t             total_bytes_ = 0u;
    uint64_t           tick_        = 0ull;
    uint64_t           hits_        = 0ull;
    uint64_t           misses_      = 0ull;
    uint64_t           evictions_   = 0ull;
    std::vector<Entry> entries_;
};

/* ============================================================================
 * CUDA ViT Encoder State & API
 * ============================================================================ */

struct Qwen4VisionBlockWeights {
    const float*         norm1_w       = nullptr; /* [hidden_size] FP32 (exact from BF16) */
    const float*         norm1_b       = nullptr; /* [hidden_size] FP32 */
    const __nv_bfloat16* qkv_w         = nullptr; /* [3*hidden_size, hidden_size] BF16 (null when use_fp8) */
    const uint8_t*       qkv_w_fp8     = nullptr; /* [3*hidden_size, hidden_size] FP8 E4M3 */
    const float*         qkv_w_sc      = nullptr; /* [3*hidden_size] FP32 per-row scale */
    const __nv_bfloat16* qkv_b         = nullptr; /* [3*hidden_size] BF16 */
    const __nv_bfloat16* proj_w        = nullptr; /* [hidden_size, hidden_size] BF16 (null when use_fp8) */
    const uint8_t*       proj_w_fp8    = nullptr; /* [hidden_size, hidden_size] FP8 E4M3 */
    const float*         proj_w_sc     = nullptr; /* [hidden_size] FP32 per-row scale */
    const __nv_bfloat16* proj_b        = nullptr; /* [hidden_size] BF16 */
    const float*         norm2_w       = nullptr; /* [hidden_size] FP32 */
    const float*         norm2_b       = nullptr; /* [hidden_size] FP32 */
    const __nv_bfloat16* mlp_fc1_w     = nullptr; /* [intermediate, hidden_size] BF16 (null when use_fp8) */
    const uint8_t*       mlp_fc1_w_fp8 = nullptr; /* [intermediate, hidden_size] FP8 E4M3 */
    const float*         mlp_fc1_w_sc  = nullptr; /* [intermediate] FP32 per-row scale */
    const __nv_bfloat16* mlp_fc1_b     = nullptr; /* [intermediate] BF16 */
    const __nv_bfloat16* mlp_fc2_w     = nullptr; /* [hidden_size, intermediate] BF16 (null when use_fp8) */
    const uint8_t*       mlp_fc2_w_fp8 = nullptr; /* [hidden_size, intermediate] FP8 E4M3 */
    const float*         mlp_fc2_w_sc  = nullptr; /* [hidden_size] FP32 per-row scale */
    const __nv_bfloat16* mlp_fc2_b     = nullptr; /* [hidden_size] BF16 */
};

struct Q4VisLtAlgoKey {
    uint32_t op_kind = 0u; /* 0=BIAS(beta=0), 1=GELU_BIAS(beta=0), 2=BIAS(beta=1), 3=FP8_RAW */
    uint32_t m_out   = 0u;
    uint32_t n_rows  = 0u;
    uint32_t k_in    = 0u;

    bool operator==(const Q4VisLtAlgoKey& o) const {
        return op_kind == o.op_kind && m_out == o.m_out && n_rows == o.n_rows && k_in == o.k_in;
    }
};

struct Q4VisLtAlgoKeyHash {
    size_t operator()(const Q4VisLtAlgoKey& k) const {
        uint64_t h = (static_cast<uint64_t>(k.op_kind) << 48) ^
                     (static_cast<uint64_t>(k.m_out) << 32) ^
                     (static_cast<uint64_t>(k.n_rows) << 16) ^
                     static_cast<uint64_t>(k.k_in);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

struct Q4VisLtAlgoEntry {
    bool                 has_algo    = false;
    bool                 gelu_fused  = false;
    bool                 bias_fused  = true;
    bool                 out_is_bf16 = true;
    cublasLtMatmulAlgo_t algo{};
};

struct Q4VisGraphEntry {
    uint32_t        grid_t        = 0u;
    uint32_t        grid_h        = 0u;
    uint32_t        grid_w        = 0u;
    cudaGraphExec_t exec          = nullptr;
    uint64_t        last_use_tick = 0ull;
};

struct Qwen4VisionEncoder {
    Qwen4VisionConfig cfg{};
    bool              loaded  = false;
    bool              use_fp8 = false;

    /* Single contiguous cudaMalloc slab holding all weights (256-byte aligned per tensor) */
    void*  d_weight_slab     = nullptr;
    size_t weight_slab_bytes = 0u;

    const __nv_bfloat16* d_patch_embed_w = nullptr; /* [hidden_size, patch_dim] BF16 */
    const __nv_bfloat16* d_patch_embed_b = nullptr; /* [hidden_size] BF16 */
    const __nv_bfloat16* d_pos_embed_w   = nullptr; /* [num_pos_embed, hidden_size] BF16 */

    std::vector<Qwen4VisionBlockWeights> blocks;

    const float*         d_merger_norm_w    = nullptr; /* [hidden_size] FP32 */
    const float*         d_merger_norm_b    = nullptr; /* [hidden_size] FP32 */
    const __nv_bfloat16* d_merger_fc1_w     = nullptr; /* [merged_dim, merged_dim] BF16 (null when use_fp8) */
    const uint8_t*       d_merger_fc1_w_fp8 = nullptr; /* [merged_dim, merged_dim] FP8 E4M3 */
    const float*         d_merger_fc1_w_sc  = nullptr; /* [merged_dim] FP32 per-row scale */
    const __nv_bfloat16* d_merger_fc1_b     = nullptr; /* [merged_dim] BF16 */
    const __nv_bfloat16* d_merger_fc2_w     = nullptr; /* [out_hidden_size, merged_dim] BF16 */
    const __nv_bfloat16* d_merger_fc2_b     = nullptr; /* [out_hidden_size] BF16 */
    const float*         d_lt_one_f32       = nullptr; /* Device scalar 1.0f inside d_weight_slab (when use_fp8) */

    /* Lazy dynamic scratch buffers (grown on demand up to Q4VIS_MAX_PATCHES; zero FP32 GEMM buf!) */
    uint32_t       scratch_cap_patches = 0u;
    __nv_bfloat16* d_work_bf16         = nullptr;
    __nv_bfloat16* d_x_bf16            = nullptr;
    __nv_bfloat16* d_norm_bf16         = nullptr;
    __nv_bfloat16* d_qkv_bf16          = nullptr;
    float*         d_rope_cos_f32      = nullptr;
    float*         d_rope_sin_f32      = nullptr;
    void*          d_lt_workspace      = nullptr;
    size_t         lt_workspace_bytes  = 0u;
    /* FP8 dynamic scratch (allocated only when use_fp8 == true) */
    uint8_t*       d_act_fp8           = nullptr;
    float*         d_act_sc_f32        = nullptr; /* Two ping-pong buffers of act_sc_stride floats each */
    size_t         act_sc_stride       = 0u;
    float*         d_fp8_raw_f32       = nullptr; /* Lazy fallback only if cuBLASLt FP8 selects FP32 output */
    size_t         fp8_raw_f32_bytes   = 0u;

    cublasHandle_t   cublas         = nullptr;
    bool             owns_cublas    = false;
    cublasLtHandle_t cublas_lt      = nullptr;
    bool             owns_cublas_lt = false;

    std::unordered_map<Q4VisLtAlgoKey, Q4VisLtAlgoEntry, Q4VisLtAlgoKeyHash> lt_algo_cache;

    /* Shape-keyed CUDA Graph LRU cache (8 entries) */
    static constexpr size_t      kMaxGraphCache   = 8u;
    std::vector<Q4VisGraphEntry> graph_cache;
    uint64_t                     graph_tick       = 0ull;
    cudaStream_t                 graph_cap_stream = nullptr;

    VisionEmbedCache cache;
};

/* Load Q4VIS1 binary sidecar, verify magic/size/alignment/CRC32, and upload to GPU.
 * When use_fp8 == true, applies on-GPU per-row FP8 E4M3 quantization to the 108 block GEMMs and merger.fc1. */
bool qwen4_vision_load(
    Qwen4VisionEncoder* enc,
    const char* q4vis_path,
    cublasHandle_t shared_cublas = nullptr,
    std::string* err = nullptr,
    cublasLtHandle_t shared_cublas_lt = nullptr,
    bool use_fp8 = false);

/* Release all GPU weights, scratch, cache, and owned cuBLAS handle. */
void qwen4_vision_free(Qwen4VisionEncoder* enc);

/* Release only dynamic activation scratch (keeps weights & cache resident). */
void qwen4_vision_release_scratch(Qwen4VisionEncoder* enc);

/* Run full ViT + 2x2 Spatial Merger from host FP32 patches [N_patches, patch_dim].
 * Writes [N_patches / (merge^2), out_hidden_size] BF16 to device pointer d_out_bf16. */
bool qwen4_vision_encode(
    Qwen4VisionEncoder* enc,
    const float* h_patches_f32,
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    __nv_bfloat16* d_out_bf16,
    cudaStream_t stream = nullptr,
    Qwen4VisionDebugDump* debug_dump = nullptr,
    std::string* err = nullptr);

/* Run full ViT + 2x2 Spatial Merger from device BF16 patches [N_patches, patch_dim]. */
bool qwen4_vision_encode_device_bf16(
    Qwen4VisionEncoder* enc,
    const __nv_bfloat16* d_patches_bf16,
    uint32_t grid_t,
    uint32_t grid_h,
    uint32_t grid_w,
    __nv_bfloat16* d_out_bf16,
    cudaStream_t stream = nullptr,
    Qwen4VisionDebugDump* debug_dump = nullptr,
    std::string* err = nullptr);

/* Cache-backed encode from Qwen4VisionPreprocessedImage.
 * On hit, returns cached GPU embedding view with zero GPU compute. */
bool qwen4_vision_encode_cached(
    Qwen4VisionEncoder* enc,
    const Qwen4VisionPreprocessedImage& img,
    VisionCachedEmbed* out_embed,
    cudaStream_t stream = nullptr,
    bool* out_cache_hit = nullptr,
    std::string* err = nullptr);
