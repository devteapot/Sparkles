#pragma once
/*
 * Q4GB10 v1 binary container & NVFP4/FP8 layout contract for Qwen4-35B-A3B on NVIDIA GB10 (sm_121a).
 * Single-copy weight storage shared between custom W4A16/FP32 decode GEMV and cuBLASLt/SM12x NVFP4 prefill GEMM.
 * See docs/quantization_research.md §5.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4GB10_MAGIC        "Q4GB10\0\0"
#define Q4GB10_VERSION      1u
#define Q4GB10_HEADER_SIZE  256u
#define Q4GB10_RECORD_SIZE  256u
#define Q4GB10_ALIGN        256u

enum q4gb10_recipe_id {
    Q4GB10_RECIPE_A           = 1u, /* NVFP4 all large linears + experts; BF16 controls */
    Q4GB10_RECIPE_B           = 2u, /* NVFP4 experts/GDN/QSA/shared; FP8 LM head & HC; BF16 controls */
    Q4GB10_RECIPE_C           = 3u, /* NVFP4 experts; FP8 all dense & LM head; BF16 controls */
    Q4GB10_RECIPE_BF16        = 4u, /* Full BF16 reference */
    Q4GB10_RECIPE_B_PLUS      = 5u, /* FP8 H/L/S/G_qkv/Q_kv + boundary L0/1/39; NVFP4 R, G_z/out(2..38), Q_q/o(3..35) */
    Q4GB10_RECIPE_B_PLUS_SAFE = 6u, /* Same as B+ but also protects G_z in FP8_ROW */
};

enum q4gb10_dtype {
    Q4GB10_DTYPE_BF16    = 1u, /* Raw bfloat16 */
    Q4GB10_DTYPE_NVFP4   = 2u, /* Adjacent-nibble E2M1 + swizzled 128x4 UE4M3 block-16 scales + FP32 global scale(s) */
    Q4GB10_DTYPE_FP8_ROW = 3u, /* Row-major FP8 E4M3 + FP32 per-output-row multiplier */
    Q4GB10_DTYPE_I64     = 4u, /* Int64 metadata (e.g. PLE hash arrays) */
    Q4GB10_DTYPE_F32     = 5u, /* FP32 precomputed vectors (e.g. -exp(A_log), dt_bias) */
};

/* Header flags */
#define Q4GB10_HFLAG_PLE_EMBEDDED    (1u << 0) /* PLE 160M x 128 BF16 table stored in this file */
#define Q4GB10_HFLAG_PLE_EXTERNAL    (1u << 1) /* Load PLE directly from HF safetensors shards (--ple-dir) */
#define Q4GB10_HFLAG_HAS_MTP         (1u << 2) /* MTP layer tensors included */

/* Record flags */
#define Q4GB10_RFLAG_NORM_FOLDED_1P  (1u << 0) /* Norm weight already has (1.0f + w) applied */
#define Q4GB10_RFLAG_GDN_VHEAD_TILED (1u << 1) /* GDN V-heads tiled (j % Hk) vs HF grouped (j / v_per_k) */
#define Q4GB10_RFLAG_HAS_DIAG_SCALE  (1u << 2) /* Transform region holds input diagonal scaling D^-1 */
#define Q4GB10_RFLAG_HAS_WHT_ROT     (1u << 3) /* Transform region holds branch-local WHT metadata */
#define Q4GB10_RFLAG_A_LOG_NEG_EXP   (1u << 4) /* A_log precomputed as -exp(A_log) in F32 */

typedef struct __attribute__((packed)) {
    char     magic[8];                  /*   0: "Q4GB10\0\0" */
    uint32_t version;                   /*   8: 1 */
    uint32_t header_size;               /*  12: 256 */
    uint32_t record_size;               /*  16: 256 */
    uint32_t record_count;              /*  20: number of tensor records */
    uint64_t file_size;                 /*  24: exact file size in bytes */
    uint64_t record_table_offset;       /*  32: 256 */
    uint64_t data_offset;               /*  40: 256-aligned start of payload */
    uint8_t  model_revision_sha256[32]; /*  48 */
    uint8_t  tokenizer_sha256[32];      /*  80 */
    uint8_t  record_table_sha256[32];   /* 112 */
    uint32_t recipe_id;                 /* 144 */
    uint32_t flags;                     /* 148 */
    uint8_t  calibration_sha256[32];    /* 152 */
    uint8_t  reserved[72];              /* 184..255 */
} q4gb10_header_t;

typedef struct __attribute__((packed)) {
    char     name[96];                    /*   0: NUL-terminated UTF-8 canonical name */
    uint32_t dtype;                       /*  96: enum q4gb10_dtype */
    uint32_t rank;                        /* 100: 1..4 */
    uint64_t logical_dims[4];             /* 104 */
    uint64_t stored_dims[4];              /* 136 */
    uint64_t data_offset;                 /* 168: absolute byte offset */
    uint64_t data_length;                 /* 176 */
    uint64_t block_scale_offset;          /* 184: swizzled UE4M3 scales (NVFP4 only) */
    uint64_t block_scale_length;          /* 192 */
    uint64_t global_or_row_scale_offset;  /* 200: FP32 global scalar(s) for NVFP4, or per-row FP32 for FP8_ROW */
    uint64_t global_or_row_scale_length;  /* 208 */
    uint64_t transform_offset;            /* 216: optional transform metadata */
    uint64_t transform_length;            /* 224 */
    uint32_t flags;                       /* 232: Q4GB10_RFLAG_* */
    uint32_t crc32;                       /* 236: CRC32 over data + block_scale + global_or_row_scale */
    uint8_t  reserved[16];                /* 240..255 */
} q4gb10_record_t;

#ifdef __cplusplus
static_assert(sizeof(q4gb10_header_t) == 256, "q4gb10_header_t must be 256 bytes");
static_assert(sizeof(q4gb10_record_t) == 256, "q4gb10_record_t must be 256 bytes");
#endif

/*
 * Pre-baked FP8 E4M3 PLE binary container ("PLEFP8\0\0", v1).
 * Stores row-major FP8 E4M3 embeddings [total_rows, row_dim] followed by
 * FP16 (__half) per-row scales [total_rows], both 4096-byte aligned.
 */
#define PLEFP8_MAGIC          "PLEFP8\0\0"
#define PLEFP8_VERSION        1u
#define PLEFP8_HEADER_SIZE    256u
#define PLEFP8_ALIGN          4096u
#define PLEFP8_DATA_FP8_E4M3  1u
#define PLEFP8_SCALE_FP16     1u

typedef struct __attribute__((packed)) {
    char     magic[8];          /*   0: "PLEFP8\0\0" */
    uint32_t version;           /*   8: 1 */
    uint32_t header_size;       /*  12: 256 */
    uint32_t row_dim;           /*  16: 128 */
    uint32_t data_dtype;        /*  20: PLEFP8_DATA_FP8_E4M3 (1) */
    uint32_t scale_dtype;       /*  24: PLEFP8_SCALE_FP16 (1) */
    uint32_t num_shards;        /*  28: source shard count (128) */
    uint64_t total_rows;        /*  32: 160003584 */
    uint64_t data_offset;       /*  40: 4096-aligned offset of FP8 data */
    uint64_t data_length;       /*  48: total_rows * row_dim */
    uint64_t scales_offset;     /*  56: 4096-aligned offset of FP16 scales */
    uint64_t scales_length;     /*  64: total_rows * 2 */
    uint64_t file_size;         /*  72: exact total file size in bytes */
    uint32_t data_sample_crc32; /*  80: IEEE CRC32 of first 1 MiB data + first 1 MiB scales */
    uint32_t header_crc32;      /*  84: IEEE CRC32 of header bytes [0..83] */
    uint8_t  reserved[168];     /*  88..255 */
} ple_fp8_header_t;

#ifdef __cplusplus
static_assert(sizeof(ple_fp8_header_t) == 256, "ple_fp8_header_t must be 256 bytes");
#endif

static inline uint32_t q4gb10_crc32_update(uint32_t crc, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
        }
    }
    return ~crc;
}

static inline uint32_t q4gb10_crc32(const void* buf, size_t len) {
    return q4gb10_crc32_update(0u, buf, len);
}

/*
 * Exact cuBLASLt 128x4 NVFP4 scale swizzle offset (docs/quantization_research.md §5.2).
 * r: output row [0, Np), where Np = align(N, 128)
 * j: K-block index [0, J), where Kp = align(K, 64), J = Kp / 16 (multiple of 4)
 * Returns byte offset inside the swizzled E4M3 block-scale array of size Np * J.
 */
#ifdef __CUDACC__
__host__ __device__
#endif
static inline uint64_t q4gb10_nvfp4_scale_offset(uint64_t r, uint64_t j, uint64_t J) {
    uint64_t tile = ((r >> 7) * (J >> 2) + (j >> 2)) << 9; /* * 512 */
    uint64_t in_tile = ((r & 31ull) << 4) | (((r & 127ull) >> 5) << 2) | (j & 3ull);
    return tile + in_tile;
}

static inline uint64_t q4gb10_align_up(uint64_t x, uint64_t a) {
    return (x + a - 1ull) & ~(a - 1ull);
}

#ifdef __cplusplus
}
#endif
