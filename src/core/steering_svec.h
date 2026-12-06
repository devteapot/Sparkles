#pragma once
/*
 * Sparkles-Native Compact Binary Activation Steering Vector Format (.svec)
 *
 * Pure C++17 host header (zero CUDA / model-specific dependencies) shared by
 * the model-agnostic serving shell and bespoke model backends.
 *
 * Binary layout (little-endian):
 *   - SvecHeader (128 bytes, exact packed layout, CRC32 over [header(crc32=0) || payload])
 *   - Optional FFN BF16 payload:  [popcount(ffn_layer_mask),  rank, hidden_size] uint16_t (BF16)
 *   - Optional Attn BF16 payload: [popcount(attn_layer_mask), rank, hidden_size] uint16_t (BF16)
 * Layers within each payload are stored in ascending layer-index order (0 .. num_layers - 1).
 */

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace sparkles {

static constexpr char     SVEC_MAGIC[8]        = {'S','V','E','C','0','0','0','1'};
static constexpr uint32_t SVEC_VERSION         = 1u;
static constexpr uint32_t SVEC_DTYPE_BF16      = 1u;
static constexpr uint32_t SVEC_MAX_VECTORS     = 8u;
static constexpr uint32_t SVEC_MAX_RANK        = 4u;
static constexpr uint32_t SVEC_MAX_LAYERS      = 64u;
static constexpr size_t   SVEC_NAME_BYTES      = 64u;

static constexpr uint32_t SVEC_FLAG_ORTHONORMALIZED = 1u << 0;
static constexpr uint32_t SVEC_FLAG_HAS_ATTN        = 1u << 1;
static constexpr uint32_t SVEC_FLAG_HAS_FFN         = 1u << 2;

struct SvecHeader {
    char     magic[8];
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t rank;
    uint32_t dtype;
    uint32_t flags;
    uint64_t ffn_layer_mask;
    uint64_t attn_layer_mask;
    char     name[SVEC_NAME_BYTES];
    uint32_t crc32;
    uint32_t reserved[3];
};

static_assert(sizeof(SvecHeader) == 128u, "SvecHeader must be exactly 128 bytes");

struct SvecFile {
    SvecHeader            header{};
    std::string           name;
    std::string           source_path;
    std::vector<uint16_t> ffn_bf16;   /* [popcount(ffn_layer_mask)  * rank * hidden_size] */
    std::vector<uint16_t> attn_bf16;  /* [popcount(attn_layer_mask) * rank * hidden_size] */
};

static inline uint32_t svec_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    uint32_t c = 0u;
    while (x) {
        x &= (x - 1ull);
        ++c;
    }
    return c;
#endif
}

static inline uint32_t svec_crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
    crc = ~crc;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static inline uint32_t svec_compute_crc32(const SvecHeader& hdr_in,
                                          const uint16_t* ffn_data, size_t ffn_elems,
                                          const uint16_t* attn_data, size_t attn_elems) {
    SvecHeader h = hdr_in;
    h.crc32 = 0u;
    uint32_t crc = 0u;
    crc = svec_crc32_update(crc, reinterpret_cast<const uint8_t*>(&h), sizeof(h));
    if (ffn_data && ffn_elems > 0u) {
        crc = svec_crc32_update(crc, reinterpret_cast<const uint8_t*>(ffn_data), ffn_elems * sizeof(uint16_t));
    }
    if (attn_data && attn_elems > 0u) {
        crc = svec_crc32_update(crc, reinterpret_cast<const uint8_t*>(attn_data), attn_elems * sizeof(uint16_t));
    }
    return crc;
}

static inline uint16_t svec_f32_to_bf16_rn(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        /* Canonical quiet NaN */
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float svec_bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline bool svec_valid_layer_mask(uint64_t mask, uint32_t num_layers) {
    if (num_layers == 0u || num_layers > SVEC_MAX_LAYERS) return false;
    if (num_layers == 64u) return true;
    const uint64_t allowed = (1ull << num_layers) - 1ull;
    return (mask & ~allowed) == 0ull;
}

static inline bool svec_validate_header(const SvecHeader& h, std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (std::memcmp(h.magic, SVEC_MAGIC, sizeof(SVEC_MAGIC)) != 0) {
        return fail("Invalid .svec magic (expected SVEC0001)");
    }
    if (h.version != SVEC_VERSION) {
        return fail("Unsupported .svec version " + std::to_string(h.version));
    }
    if (h.num_layers == 0u || h.num_layers > SVEC_MAX_LAYERS) {
        return fail("Invalid .svec num_layers " + std::to_string(h.num_layers));
    }
    if (h.hidden_size == 0u || (h.hidden_size & 7u) != 0u) {
        return fail("Invalid .svec hidden_size " + std::to_string(h.hidden_size) + " (must be positive multiple of 8)");
    }
    if (h.rank == 0u || h.rank > SVEC_MAX_RANK) {
        return fail("Invalid .svec rank " + std::to_string(h.rank) + " (expected 1..4)");
    }
    if (h.dtype != SVEC_DTYPE_BF16) {
        return fail("Unsupported .svec dtype " + std::to_string(h.dtype) + " (expected BF16=1)");
    }
    if (!svec_valid_layer_mask(h.ffn_layer_mask, h.num_layers)) {
        return fail(".svec ffn_layer_mask has bits outside [0, num_layers)");
    }
    if (!svec_valid_layer_mask(h.attn_layer_mask, h.num_layers)) {
        return fail(".svec attn_layer_mask has bits outside [0, num_layers)");
    }
    const bool has_ffn_flag  = (h.flags & SVEC_FLAG_HAS_FFN) != 0u;
    const bool has_attn_flag = (h.flags & SVEC_FLAG_HAS_ATTN) != 0u;
    if (has_ffn_flag != (h.ffn_layer_mask != 0ull)) {
        return fail(".svec SVEC_FLAG_HAS_FFN disagrees with ffn_layer_mask");
    }
    if (has_attn_flag != (h.attn_layer_mask != 0ull)) {
        return fail(".svec SVEC_FLAG_HAS_ATTN disagrees with attn_layer_mask");
    }
    if (h.reserved[0] != 0u || h.reserved[1] != 0u || h.reserved[2] != 0u) {
        return fail(".svec reserved header bytes must be zero");
    }
    return true;
}

static inline std::string svec_extract_name(const SvecHeader& h, const std::string& fallback_path = {}) {
    size_t len = 0u;
    while (len < SVEC_NAME_BYTES && h.name[len] != '\0') ++len;
    if (len > 0u) return std::string(h.name, len);
    if (fallback_path.empty()) return "svec";
    const size_t slash = fallback_path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? fallback_path : fallback_path.substr(slash + 1u);
    const size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0u) base.resize(dot);
    return base.empty() ? "svec" : base;
}

static inline bool load_svec_file(const std::string& path, SvecFile& out, std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    out = SvecFile{};
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        return fail("Failed to open .svec file: " + path);
    }
    const std::streamoff fsize_off = f.tellg();
    if (fsize_off < (std::streamoff)sizeof(SvecHeader)) {
        return fail(".svec file truncated (smaller than 128-byte header): " + path);
    }
    const size_t file_bytes = (size_t)fsize_off;
    f.seekg(0, std::ios::beg);

    SvecHeader hdr{};
    if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        return fail("Failed to read .svec header: " + path);
    }
    if (!svec_validate_header(hdr, err)) {
        if (err) *err = path + ": " + *err;
        return false;
    }

    const size_t n_ffn  = (size_t)svec_popcount64(hdr.ffn_layer_mask);
    const size_t n_attn = (size_t)svec_popcount64(hdr.attn_layer_mask);
    const size_t per_layer_elems = (size_t)hdr.rank * (size_t)hdr.hidden_size;
    const size_t ffn_elems  = n_ffn  * per_layer_elems;
    const size_t attn_elems = n_attn * per_layer_elems;
    const size_t expected_bytes = sizeof(SvecHeader) + (ffn_elems + attn_elems) * sizeof(uint16_t);
    if (file_bytes != expected_bytes) {
        return fail(path + ": unexpected .svec file size " + std::to_string(file_bytes) +
                    " (expected " + std::to_string(expected_bytes) + ")");
    }

    out.ffn_bf16.resize(ffn_elems);
    out.attn_bf16.resize(attn_elems);
    if (ffn_elems > 0u) {
        if (!f.read(reinterpret_cast<char*>(out.ffn_bf16.data()), (std::streamsize)(ffn_elems * sizeof(uint16_t)))) {
            return fail("Failed to read .svec FFN payload: " + path);
        }
    }
    if (attn_elems > 0u) {
        if (!f.read(reinterpret_cast<char*>(out.attn_bf16.data()), (std::streamsize)(attn_elems * sizeof(uint16_t)))) {
            return fail("Failed to read .svec Attn payload: " + path);
        }
    }

    const uint32_t calc_crc = svec_compute_crc32(
        hdr,
        out.ffn_bf16.empty()  ? nullptr : out.ffn_bf16.data(),  out.ffn_bf16.size(),
        out.attn_bf16.empty() ? nullptr : out.attn_bf16.data(), out.attn_bf16.size());
    if (calc_crc != hdr.crc32) {
        return fail(path + ": .svec CRC32 mismatch (expected 0x" + std::to_string(hdr.crc32) +
                    ", got 0x" + std::to_string(calc_crc) + ")");
    }

    /* Reject NaN / Inf BF16 values to protect GPU activations */
    auto check_finite = [](const std::vector<uint16_t>& v) -> bool {
        for (uint16_t b : v) {
            if ((b & 0x7F80u) == 0x7F80u) return false;
        }
        return true;
    };
    if (!check_finite(out.ffn_bf16) || !check_finite(out.attn_bf16)) {
        return fail(path + ": .svec payload contains NaN or Inf BF16 values");
    }

    out.header      = hdr;
    out.name        = svec_extract_name(hdr, path);
    out.source_path = path;
    return true;
}

static inline bool save_svec_file(const std::string& path,
                                  uint32_t num_layers,
                                  uint32_t hidden_size,
                                  uint32_t rank,
                                  uint64_t ffn_layer_mask,
                                  uint64_t attn_layer_mask,
                                  const std::string& name,
                                  bool orthonormalized,
                                  const std::vector<uint16_t>& ffn_bf16,
                                  const std::vector<uint16_t>& attn_bf16,
                                  std::string* err = nullptr) {
    SvecHeader hdr{};
    std::memcpy(hdr.magic, SVEC_MAGIC, sizeof(SVEC_MAGIC));
    hdr.version         = SVEC_VERSION;
    hdr.num_layers      = num_layers;
    hdr.hidden_size     = hidden_size;
    hdr.rank            = rank;
    hdr.dtype           = SVEC_DTYPE_BF16;
    hdr.flags           = (orthonormalized ? SVEC_FLAG_ORTHONORMALIZED : 0u) |
                          (ffn_layer_mask  != 0ull ? SVEC_FLAG_HAS_FFN  : 0u) |
                          (attn_layer_mask != 0ull ? SVEC_FLAG_HAS_ATTN : 0u);
    hdr.ffn_layer_mask  = ffn_layer_mask;
    hdr.attn_layer_mask = attn_layer_mask;
    const size_t ncopy  = name.size() < (SVEC_NAME_BYTES - 1u) ? name.size() : (SVEC_NAME_BYTES - 1u);
    if (ncopy > 0u) std::memcpy(hdr.name, name.data(), ncopy);
    hdr.name[ncopy]     = '\0';

    if (!svec_validate_header(hdr, err)) return false;

    const size_t expected_ffn  = (size_t)svec_popcount64(ffn_layer_mask)  * rank * hidden_size;
    const size_t expected_attn = (size_t)svec_popcount64(attn_layer_mask) * rank * hidden_size;
    if (ffn_bf16.size() != expected_ffn || attn_bf16.size() != expected_attn) {
        if (err) *err = "Payload size mismatch when saving .svec";
        return false;
    }

    hdr.crc32 = svec_compute_crc32(
        hdr,
        ffn_bf16.empty()  ? nullptr : ffn_bf16.data(),  ffn_bf16.size(),
        attn_bf16.empty() ? nullptr : attn_bf16.data(), attn_bf16.size());

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) {
        if (err) *err = "Failed to create .svec file: " + path;
        return false;
    }
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!ffn_bf16.empty()) {
        f.write(reinterpret_cast<const char*>(ffn_bf16.data()), (std::streamsize)(ffn_bf16.size() * sizeof(uint16_t)));
    }
    if (!attn_bf16.empty()) {
        f.write(reinterpret_cast<const char*>(attn_bf16.data()), (std::streamsize)(attn_bf16.size() * sizeof(uint16_t)));
    }
    if (!f.good()) {
        if (err) *err = "Write error while saving .svec file: " + path;
        return false;
    }
    return true;
}

} /* namespace sparkles */
