/*
 * Standalone host unit tests for:
 *   - src/core/sparkles_image.h (Base64, Data URI, PNG, JPEG, BMP, PPM decoders)
 *   - src/core/sparkles_types.h / sparkles_tokenizer.h / sparkles_backend.h
 *     multimodal extensions & strict source backward-compatibility.
 */

#include "core/sparkles_image.h"
#include "core/sparkles_types.h"
#include "core/sparkles_tokenizer.h"
#include "core/sparkles_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
    } \
} while (0)

static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0) {
        f.read(reinterpret_cast<char*>(out.data()), sz);
    }
    return f.good() || f.eof();
}

static std::string encode_base64_std(const std::vector<uint8_t>& in, bool url_safe = false) {
    const char* alpha = url_safe
        ? "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
        : "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2u) / 3u) * 4u);
    size_t i = 0u;
    while (i + 3u <= in.size()) {
        const uint32_t v = (static_cast<uint32_t>(in[i]) << 16u) |
                           (static_cast<uint32_t>(in[i + 1u]) << 8u) |
                           static_cast<uint32_t>(in[i + 2u]);
        out.push_back(alpha[(v >> 18u) & 63u]);
        out.push_back(alpha[(v >> 12u) & 63u]);
        out.push_back(alpha[(v >> 6u) & 63u]);
        out.push_back(alpha[v & 63u]);
        i += 3u;
    }
    const size_t rem = in.size() - i;
    if (rem == 1u) {
        const uint32_t v = static_cast<uint32_t>(in[i]) << 16u;
        out.push_back(alpha[(v >> 18u) & 63u]);
        out.push_back(alpha[(v >> 12u) & 63u]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2u) {
        const uint32_t v = (static_cast<uint32_t>(in[i]) << 16u) |
                           (static_cast<uint32_t>(in[i + 1u]) << 8u);
        out.push_back(alpha[(v >> 18u) & 63u]);
        out.push_back(alpha[(v >> 12u) & 63u]);
        out.push_back(alpha[(v >> 6u) & 63u]);
        out.push_back('=');
    }
    return out;
}

/* Minimal legacy backend implementing ONLY pre-multimodal pure virtuals.
 * Verifies 100% source backward-compatibility for Qwen4 / Inkling-2. */
class LegacyTextOnlyBackend final : public sparkles::SparklesBackend {
public:
    int prefill_calls = 0;

    const sparkles::BackendCapabilities& caps() const override { return caps_; }
    double gpu_allocated_gb() const override { return 0.0; }
    void sync_stream() override {}
    void reset_session(uint32_t) override {}
    uint32_t session_pos(uint32_t) const override { return 0u; }
    bool set_session_pages(uint32_t, const int32_t*, uint32_t) override { return true; }
    bool copy_kv_page(int32_t, int32_t) override { return true; }
    bool prefill_chunk(uint32_t, const int32_t*, uint32_t, bool,
                       const sparkles::SamplingParams*, int32_t* next_tok, bool) override {
        ++prefill_calls;
        if (next_tok) *next_tok = 42;
        return true;
    }
    bool decode_batch(uint32_t, const uint32_t*, const int32_t*,
                      const sparkles::SamplingParams*, int32_t*) override { return true; }
private:
    sparkles::BackendCapabilities caps_{};
};

static void test_core_multimodal_compat() {
    LegacyTextOnlyBackend backend;
    CHECK(!backend.caps().has_vision, "default has_vision should be false");
    CHECK(backend.caps().image_token_id == -1, "default image_token_id should be -1");
    CHECK(backend.caps().vision_spatial_merge == 2u, "default vision_spatial_merge should be 2");

    sparkles::ImageSpanPayload payload{};
    std::string err;
    const uint8_t dummy[4] = {1, 2, 3, 4};
    CHECK(!backend.prepare_image(dummy, 4u, payload, err), "default prepare_image must fail");
    CHECK(!err.empty(), "default prepare_image must set err");

    int32_t toks[2] = {10, 20};
    int32_t next_tok = 0;
    sparkles::SamplingParams sp{};
    CHECK(backend.prefill_chunk_multimodal(0u, toks, 2u, nullptr, 0u, 0u, true, &sp, &next_tok),
          "prefill_chunk_multimodal with 0 images should delegate to prefill_chunk");
    CHECK(backend.prefill_calls == 1 && next_tok == 42, "delegated prefill_chunk should execute");

    CHECK(!backend.prefill_chunk_multimodal(0u, toks, 2u, &payload, 1u, 0u, true, &sp, &next_tok),
          "prefill_chunk_multimodal with images on text-only backend should fail");

    sparkles::RaggedChunkItem item{};
    CHECK(item.images == nullptr && item.num_images == 0u && item.prompt_tok_offset == 0u,
          "RaggedChunkItem defaults");
    sparkles::ChatMessage msg{};
    CHECK(msg.parts.empty(), "ChatMessage parts default empty");
    sparkles::RenderedChat rc{};
    CHECK(rc.images.empty(), "RenderedChat images default empty");

    std::printf("[PASS] core multimodal types & backward-compatibility\n");
}

static void test_base64_and_data_uri() {
    std::vector<uint8_t> out;
    std::string err;

    /* Round-trip lengths 0..260 (including all 256 byte values) */
    std::vector<uint8_t> full_bytes(256u);
    for (size_t i = 0u; i < 256u; ++i) full_bytes[i] = static_cast<uint8_t>(i);
    for (size_t n : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(4), size_t(17), size_t(256)}) {
        std::vector<uint8_t> sub(full_bytes.begin(), full_bytes.begin() + static_cast<std::ptrdiff_t>(n));
        for (bool url_safe : {false, true}) {
            std::string b64 = encode_base64_std(sub, url_safe);
            /* Inject ASCII whitespace (\r, \n, space, tab) */
            std::string spaced = " \t" + b64.substr(0, b64.size() / 2) + "\r\n  " + b64.substr(b64.size() / 2) + "\n";
            CHECK(sparkles::decode_base64(spaced, out, 1024u, err), "valid base64 round-trip failed");
            CHECK(out == sub, "base64 decoded bytes mismatch");
        }
    }

    /* max_bytes limit */
    const std::string b64_full = encode_base64_std(full_bytes);
    CHECK(!sparkles::decode_base64(b64_full, out, 100u, err), "base64 max_bytes should reject overflow");
    CHECK(out.empty() && !err.empty(), "base64 overflow should clear out and set err");

    /* Malformed inputs */
    const char* bad_b64[] = {
        "A", "AB", "ABC", "A===", "AB=C", "=AAA", "AA=A", "AAAA=", "QQ==QQ==", "QQ$="
    };
    for (const char* s : bad_b64) {
        CHECK(!sparkles::decode_base64(s, out, 1024u, err), "malformed base64 should fail");
    }

    /* Data URI tests */
    std::string mime;
    const std::string uri_ok = "  DATA:IMAGE/PNG;CHARSET=UTF-8;BASE64," + b64_full + "  ";
    CHECK(sparkles::parse_image_data_uri(uri_ok, out, mime, 1024u, err), "valid data URI failed");
    CHECK(mime == "image/png" && out == full_bytes, "data URI mime or payload mismatch");

    /* Remote HTTP / HTTPS URL rejection with exact message */
    const std::string expected_remote_err = "remote image URLs are disabled; pass a base64 data URI";
    CHECK(!sparkles::parse_image_data_uri("https://example.com/cat.png", out, mime, 1024u, err),
          "https URL must be rejected");
    CHECK(err == expected_remote_err, "https URL error message mismatch");

    CHECK(!sparkles::parse_image_data_uri("http://127.0.0.1/img.jpg", out, mime, 1024u, err),
          "http URL must be rejected");
    CHECK(err == expected_remote_err, "http URL error message mismatch");

    /* Invalid data URIs */
    CHECK(!sparkles::parse_image_data_uri("data:text/plain;base64,SGVsbG8=", out, mime, 1024u, err),
          "non-image data URI must fail");
    CHECK(!sparkles::parse_image_data_uri("data:image/png,rawdata", out, mime, 1024u, err),
          "non-base64 data URI must fail");
    CHECK(!sparkles::parse_image_data_uri("data:image/png;base64", out, mime, 1024u, err),
          "missing comma data URI must fail");
    CHECK(!sparkles::parse_image_data_uri("data:image/png;base64,", out, mime, 1024u, err),
          "empty payload data URI must fail");

    std::printf("[PASS] base64 & data URI parser\n");
}

static void test_qwen4_oracle_pngs() {
    struct OracleCase {
        const char* name;
        uint32_t    w;
        uint32_t    h;
    };
    const OracleCase cases[] = {
        {"small_grid",   128u, 128u},
        {"ocr_banner",   384u, 192u},
        {"non_multiple", 275u, 197u},
        {"chart_bars",   320u, 256u},
    };
    for (const auto& c : cases) {
        const std::string png_path = std::string("/tmp/qwen4_vision_oracle/") + c.name + ".png";
        const std::string bin_path = std::string("/tmp/qwen4_vision_oracle/") + c.name + "_rgb.bin";
        std::vector<uint8_t> png_bytes, ref_rgb, dec_rgb;
        CHECK(read_file_bytes(png_path, png_bytes), ("failed to read " + png_path).c_str());
        CHECK(read_file_bytes(bin_path, ref_rgb), ("failed to read " + bin_path).c_str());

        uint32_t w = 0u, h = 0u;
        std::string err;
        const bool ok = sparkles::decode_image_rgb(png_bytes.data(), png_bytes.size(), w, h, dec_rgb, err);
        CHECK(ok, ("decode failed for oracle " + std::string(c.name) + ": " + err).c_str());
        CHECK(w == c.w && h == c.h, ("dim mismatch for oracle " + std::string(c.name)).c_str());
        CHECK(dec_rgb.size() == ref_rgb.size(), ("byte size mismatch for oracle " + std::string(c.name)).c_str());

        size_t diffs = 0u;
        for (size_t i = 0u; i < std::min(dec_rgb.size(), ref_rgb.size()); ++i) {
            if (dec_rgb[i] != ref_rgb[i]) ++diffs;
        }
        CHECK(diffs == 0u, ("pixel diff in oracle " + std::string(c.name)).c_str());
        std::printf("[PASS] oracle %-14s %ux%u exact_diffs=%zu\n", c.name, w, h, diffs);
    }
}

static void check_pil_fixture(const std::string& stem, const std::string& ext,
                              int max_allowed_err, double max_allowed_mean) {
    const std::string img_path = "/tmp/test_sparkles_img/" + stem + "." + ext;
    const std::string ref_path = "/tmp/test_sparkles_img/" + stem + ".rgb";

    std::vector<uint8_t> img_bytes, ref_blob, dec_rgb;
    CHECK(read_file_bytes(img_path, img_bytes), ("failed to read " + img_path).c_str());
    CHECK(read_file_bytes(ref_path, ref_blob), ("failed to read " + ref_path).c_str());
    CHECK(ref_blob.size() >= 8u, "ref blob too short");
    if (ref_blob.size() < 8u) return;

    const uint32_t ref_w = sparkles::detail::read_le32(ref_blob.data());
    const uint32_t ref_h = sparkles::detail::read_le32(ref_blob.data() + 4u);
    const size_t expected_sz = static_cast<size_t>(ref_w) * static_cast<size_t>(ref_h) * 3u;
    CHECK(ref_blob.size() == 8u + expected_sz, "ref blob size mismatch");

    uint32_t w = 0u, h = 0u;
    std::string err;
    const bool ok = sparkles::decode_image_rgb(img_bytes.data(), img_bytes.size(), w, h, dec_rgb, err);
    CHECK(ok, ("decode failed for " + stem + ": " + err).c_str());
    if (!ok) return;

    CHECK(w == ref_w && h == ref_h, ("dimension mismatch for " + stem).c_str());
    CHECK(dec_rgb.size() == expected_sz, ("decoded buffer size mismatch for " + stem).c_str());
    if (dec_rgb.size() != expected_sz) return;

    int max_err = 0;
    uint64_t sum_err = 0ull;
    const uint8_t* ref_px = ref_blob.data() + 8u;
    for (size_t i = 0u; i < expected_sz; ++i) {
        const int d = std::abs(static_cast<int>(dec_rgb[i]) - static_cast<int>(ref_px[i]));
        if (d > max_err) max_err = d;
        sum_err += static_cast<uint64_t>(d);
    }
    const double mean_err = static_cast<double>(sum_err) / static_cast<double>(expected_sz);
    CHECK(max_err <= max_allowed_err, ("max_err exceeded for " + stem).c_str());
    CHECK(mean_err <= max_allowed_mean, ("mean_err exceeded for " + stem).c_str());
    std::printf("[PASS] fixture %-16s (%s) %ux%u max_err=%d mean_abs=%.4f\n",
                stem.c_str(), ext.c_str(), w, h, max_err, mean_err);
}

static void test_synthetic_bmp32_and_ppm_comments() {
    /* Top-down 32-bit BGRA BMP (3x2) */
    const uint32_t w = 3u, h = 2u;
    std::vector<uint8_t> bmp(54u + w * h * 4u, 0u);
    bmp[0] = 'B'; bmp[1] = 'M';
    bmp[10] = 54u; /* pixel offset */
    bmp[14] = 40u; /* DIB header size */
    bmp[18] = static_cast<uint8_t>(w);
    const int32_t neg_h = -static_cast<int32_t>(h);
    std::memcpy(bmp.data() + 22u, &neg_h, 4u);
    bmp[26] = 1u;  /* planes */
    bmp[28] = 32u; /* bpp */
    std::vector<uint8_t> expected;
    for (uint32_t i = 0u; i < w * h; ++i) {
        const uint8_t r = static_cast<uint8_t>(10u + i * 30u);
        const uint8_t g = static_cast<uint8_t>(20u + i * 25u);
        const uint8_t b = static_cast<uint8_t>(200u - i * 20u);
        bmp[54u + i * 4u + 0u] = b;
        bmp[54u + i * 4u + 1u] = g;
        bmp[54u + i * 4u + 2u] = r;
        bmp[54u + i * 4u + 3u] = 0u; /* alpha dropped */
        expected.push_back(r); expected.push_back(g); expected.push_back(b);
    }
    uint32_t dw = 0u, dh = 0u;
    std::vector<uint8_t> dec;
    std::string err;
    CHECK(sparkles::decode_image_rgb(bmp.data(), bmp.size(), dw, dh, dec, err), "32-bit top-down BMP failed");
    CHECK(dw == w && dh == h && dec == expected, "32-bit top-down BMP pixel mismatch");

    /* PPM P6 with embedded comments */
    std::string ppm = "P6\n# leading comment\n3 # inline width\n2\n# maxval comment\n255\n";
    for (uint8_t v : expected) ppm.push_back(static_cast<char>(v));
    CHECK(sparkles::decode_image_rgb(reinterpret_cast<const uint8_t*>(ppm.data()), ppm.size(), dw, dh, dec, err),
          "PPM with comments failed");
    CHECK(dw == w && dh == h && dec == expected, "PPM with comments pixel mismatch");

    /* PPM P6 sample > maxval clamping (8-bit and 16-bit) */
    {
        std::string ppm8 = "P6\n1 1\n15\n";
        ppm8.push_back(static_cast<char>(255u)); /* > maxval=15 -> must clamp to 255 */
        ppm8.push_back(static_cast<char>(15u));  /* == maxval=15 -> 255 */
        ppm8.push_back(static_cast<char>(0u));   /* 0 -> 0 */
        CHECK(sparkles::decode_image_rgb(reinterpret_cast<const uint8_t*>(ppm8.data()), ppm8.size(), dw, dh, dec, err),
              "PPM 8-bit out-of-range sample failed");
        CHECK(dw == 1u && dh == 1u && dec.size() == 3u && dec[0] == 255u && dec[1] == 255u && dec[2] == 0u,
              "PPM 8-bit sample > maxval must clamp to 255");

        std::string ppm16 = "P6\n1 1\n1000\n";
        /* R = 65535 (>1000 -> 255), G = 500 (-> 128), B = 0 (-> 0) */
        const uint8_t s16[6] = {0xFF, 0xFF, 0x01, 0xF4, 0x00, 0x00};
        ppm16.append(reinterpret_cast<const char*>(s16), 6u);
        CHECK(sparkles::decode_image_rgb(reinterpret_cast<const uint8_t*>(ppm16.data()), ppm16.size(), dw, dh, dec, err),
              "PPM 16-bit out-of-range sample failed");
        CHECK(dw == 1u && dh == 1u && dec.size() == 3u && dec[0] == 255u && dec[1] == 128u && dec[2] == 0u,
              "PPM 16-bit sample > maxval must clamp to 255");
    }

    std::printf("[PASS] synthetic 32-bit top-down BMP & commented/clamped PPM P6\n");
}

static void test_corrupt_and_dos_payloads() {
    uint32_t w = 0u, h = 0u;
    std::vector<uint8_t> rgb, buf;
    std::string err;

    /* 1. Oversized PNG IHDR (65536x65536) */
    CHECK(read_file_bytes("/tmp/test_sparkles_img/dos_png_dims.png", buf), "read dos_png_dims");
    CHECK(!sparkles::decode_image_rgb(buf.data(), buf.size(), w, h, rgb, err),
          "oversized PNG dimensions must fail before allocation");
    CHECK(rgb.empty() && !err.empty(), "oversized PNG must leave rgb empty");

    /* 2. Zlib zip-bomb PNG */
    CHECK(read_file_bytes("/tmp/test_sparkles_img/dos_png_zipbomb.png", buf), "read dos_png_zipbomb");
    CHECK(!sparkles::decode_image_rgb(buf.data(), buf.size(), w, h, rgb, err),
          "zip-bomb PNG must fail cleanly");
    CHECK(rgb.empty() && !err.empty(), "zip-bomb PNG must leave rgb empty");

    /* 3. Tight max_pixels rejection on valid image */
    CHECK(read_file_bytes("/tmp/test_sparkles_img/png_rgb.png", buf), "read png_rgb");
    CHECK(!sparkles::decode_image_rgb(buf.data(), buf.size(), w, h, rgb, err, 16384u, 100ull),
          "tight max_pixels must reject larger PNG");

    /* 4. Oversized PPM & BMP headers */
    const std::string dos_ppm = "P6 50000 50000 255\nABC";
    CHECK(!sparkles::decode_image_rgb(reinterpret_cast<const uint8_t*>(dos_ppm.data()),
                                     dos_ppm.size(), w, h, rgb, err),
          "oversized PPM must fail cleanly");

    std::vector<uint8_t> dos_bmp(60u, 0u);
    dos_bmp[0] = 'B'; dos_bmp[1] = 'M'; dos_bmp[10] = 54u; dos_bmp[14] = 40u;
    const uint32_t big = 50000u;
    std::memcpy(dos_bmp.data() + 18u, &big, 4u);
    std::memcpy(dos_bmp.data() + 22u, &big, 4u);
    dos_bmp[26] = 1u; dos_bmp[28] = 24u;
    CHECK(!sparkles::decode_image_rgb(dos_bmp.data(), dos_bmp.size(), w, h, rgb, err),
          "oversized BMP must fail cleanly");

    /* 5. Truncated prefixes of PNG, JPEG, progressive JPEG, BMP, PPM */
    const char* files[] = {
        "/tmp/test_sparkles_img/png_rgb.png",
        "/tmp/test_sparkles_img/png_adam7.png",
        "/tmp/test_sparkles_img/jpg_420.jpg",
        "/tmp/test_sparkles_img/jpg_prog_420.jpg",
        "/tmp/test_sparkles_img/bmp_24.bmp",
        "/tmp/test_sparkles_img/ppm_p6.ppm",
    };
    for (const char* path : files) {
        CHECK(read_file_bytes(path, buf), "read fixture for truncation test");
        for (size_t cut : {size_t(0), size_t(1), size_t(2), size_t(8), size_t(16), size_t(32),
                           buf.size() / 4u, buf.size() / 2u, buf.size() - 1u}) {
            if (cut >= buf.size()) continue;
            uint32_t tw = 0u, th = 0u;
            std::vector<uint8_t> trgb;
            std::string terr;
            /* Must never crash/OOM; PNG/BMP/PPM and early JPEG cuts must fail cleanly */
            const bool ok = sparkles::decode_image_rgb(buf.data(), cut, tw, th, trgb, terr);
            if (std::strstr(path, ".jpg") == nullptr || cut < 64u) {
                CHECK(!ok, ("truncated file unexpectedly succeeded: " + std::string(path)).c_str());
            }
        }
    }

    /* 6. Progressive JPEG SOS scan bombs, mixed DC/AC bands, and unexpected mid-scan markers */
    {
        auto build_prog_jpeg = [](uint16_t jw, uint16_t jh, uint32_t num_sos,
                                  uint8_t ss, uint8_t se, uint8_t ahal,
                                  const std::vector<uint8_t>& entropy_payload) {
            std::vector<uint8_t> j;
            /* SOI */
            j.push_back(0xFF); j.push_back(0xD8);
            /* DQT table 0 (64 bytes of 1s) */
            j.push_back(0xFF); j.push_back(0xDB);
            j.push_back(0x00); j.push_back(0x43); /* len = 67 */
            j.push_back(0x00); /* 8-bit, id 0 */
            for (int k = 0; k < 64; ++k) j.push_back(0x01);
            /* DHT DC table 0: single 1-bit symbol 0x00 */
            j.push_back(0xFF); j.push_back(0xC4);
            j.push_back(0x00); j.push_back(0x14); /* len = 20 */
            j.push_back(0x00); /* DC class 0, id 0 */
            j.push_back(0x01); /* 1 code of len 1 */
            for (int k = 1; k < 16; ++k) j.push_back(0x00);
            j.push_back(0x00); /* symbol 0x00 */
            /* DHT AC table 0: single 1-bit symbol 0x00 (EOB) */
            j.push_back(0xFF); j.push_back(0xC4);
            j.push_back(0x00); j.push_back(0x14); /* len = 20 */
            j.push_back(0x10); /* AC class 1, id 0 */
            j.push_back(0x01); /* 1 code of len 1 */
            for (int k = 1; k < 16; ++k) j.push_back(0x00);
            j.push_back(0x00); /* symbol 0x00 */
            /* SOF2 (Progressive, 1-component grayscale, 1x1 sampling) */
            j.push_back(0xFF); j.push_back(0xC2);
            j.push_back(0x00); j.push_back(0x0B); /* len = 11 */
            j.push_back(0x08); /* 8-bit */
            j.push_back(static_cast<uint8_t>(jh >> 8));
            j.push_back(static_cast<uint8_t>(jh & 0xFF));
            j.push_back(static_cast<uint8_t>(jw >> 8));
            j.push_back(static_cast<uint8_t>(jw & 0xFF));
            j.push_back(0x01); /* nf = 1 */
            j.push_back(0x01); j.push_back(0x11); j.push_back(0x00);
            /* Repeated SOS scans */
            for (uint32_t s = 0u; s < num_sos; ++s) {
                j.push_back(0xFF); j.push_back(0xDA);
                j.push_back(0x00); j.push_back(0x08); /* len = 8 */
                j.push_back(0x01); /* ns = 1 */
                j.push_back(0x01); j.push_back(0x00); /* comp 1, td=0, ta=0 */
                j.push_back(ss);
                j.push_back(se);
                j.push_back(ahal);
                j.insert(j.end(), entropy_payload.begin(), entropy_payload.end());
            }
            /* EOI */
            j.push_back(0xFF); j.push_back(0xD9);
            return j;
        };

        /* 6a. Crafted 8192x8192 multi-SOS progressive bomb (128 SOS scans) must reject in < 5 ms */
        const auto bomb_8k = build_prog_jpeg(8192u, 8192u, 128u, 1u, 63u, 0x00u, {0x00u, 0x00u});
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok_bomb = sparkles::decode_image_rgb(bomb_8k.data(), bomb_8k.size(), w, h, rgb, err);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms_bomb = std::chrono::duration<double, std::milli>(t1 - t0).count();
        CHECK(!ok_bomb, "8192x8192 multi-SOS progressive bomb must be rejected");
        CHECK(rgb.empty() && !err.empty(), "progressive bomb rejection must leave rgb empty and set err");
        CHECK(ms_bomb < 5.0, "8192x8192 multi-SOS progressive bomb took >= 5 ms");
        std::printf("[PASS] 8192x8192 progressive multi-SOS bomb rejected in %.3f ms (%s)\n",
                    ms_bomb, err.c_str());

        /* 6a2. Crafted 8192x8192 8-SOS progressive truncated-entropy bomb must also reject in < 5 ms */
        const auto bomb_8k_trunc = build_prog_jpeg(8192u, 8192u, 8u, 1u, 63u, 0x00u, {0x00u, 0x00u});
        const auto t2 = std::chrono::steady_clock::now();
        const bool ok_trunc = sparkles::decode_image_rgb(bomb_8k_trunc.data(), bomb_8k_trunc.size(), w, h, rgb, err);
        const auto t3 = std::chrono::steady_clock::now();
        const double ms_trunc = std::chrono::duration<double, std::milli>(t3 - t2).count();
        CHECK(!ok_trunc, "8192x8192 truncated-SOS progressive bomb must be rejected");
        CHECK(rgb.empty() && !err.empty(), "truncated progressive bomb must leave rgb empty and set err");
        CHECK(ms_trunc < 5.0, "8192x8192 truncated-SOS progressive bomb took >= 5 ms");
        std::printf("[PASS] 8192x8192 progressive truncated-SOS bomb rejected in %.3f ms (%s)\n",
                    ms_trunc, err.c_str());

        /* 6b. 8x8 progressive JPEG exceeding max_scans (>64 valid scans) */
        const auto too_many_sos = build_prog_jpeg(8u, 8u, 65u, 0u, 0u, 0x00u, {0x00u});
        CHECK(!sparkles::decode_image_rgb(too_many_sos.data(), too_many_sos.size(), w, h, rgb, err),
              "progressive JPEG with >64 SOS scans must be rejected");

        /* 6c. Progressive JPEG mixing DC and AC spectral bands (ss==0, se==63) */
        const auto mixed_band = build_prog_jpeg(8u, 8u, 1u, 0u, 63u, 0x00u, {0x00u, 0x00u});
        CHECK(!sparkles::decode_image_rgb(mixed_band.data(), mixed_band.size(), w, h, rgb, err),
              "progressive JPEG with ss==0 && se>0 must be rejected");

        /* 6d. Progressive JPEG truncated by unexpected non-RST marker mid-scan */
        const auto mid_marker = build_prog_jpeg(128u, 128u, 1u, 0u, 0u, 0x00u,
                                                {0x00u, 0xFFu, 0xFEu, 0x00u, 0x02u});
        CHECK(!sparkles::decode_image_rgb(mid_marker.data(), mid_marker.size(), w, h, rgb, err),
              "progressive JPEG interrupted by non-RST marker mid-scan must be rejected");
    }

    /* 7. Garbage / unrecognized bytes */
    const uint8_t garbage[16] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};
    CHECK(!sparkles::decode_image_rgb(garbage, sizeof(garbage), w, h, rgb, err),
          "garbage payload must fail");

    std::printf("[PASS] corrupt, truncated & DoS payloads\n");
}

} /* namespace */

int main() {
    test_core_multimodal_compat();
    test_base64_and_data_uri();
    test_qwen4_oracle_pngs();

    /* Exact bit-for-bit PNG / BMP / PPM vs PIL .convert("RGB") */
    check_pil_fixture("png_rgb",     "png", 0, 0.0);
    check_pil_fixture("png_rgba",    "png", 0, 0.0);
    check_pil_fixture("png_gray",    "png", 0, 0.0);
    check_pil_fixture("png_la",      "png", 0, 0.0);
    check_pil_fixture("png_palette", "png", 0, 0.0);
    check_pil_fixture("png_adam7",   "png", 0, 0.0);
    check_pil_fixture("png_16bit",   "png", 0, 0.0);
    check_pil_fixture("png_stored",  "png", 0, 0.0);
    check_pil_fixture("bmp_24",      "bmp", 0, 0.0);
    check_pil_fixture("ppm_p6",      "ppm", 0, 0.0);

    /* JPEG vs PIL (libjpeg): max pixel error <= 2, mean abs < 0.5 */
    check_pil_fixture("jpg_444",          "jpg", 2, 0.5);
    check_pil_fixture("jpg_422",          "jpg", 2, 0.5);
    check_pil_fixture("jpg_420",          "jpg", 2, 0.5);
    check_pil_fixture("jpg_gray",         "jpg", 2, 0.5);
    check_pil_fixture("jpg_prog_420",     "jpg", 2, 0.5);
    check_pil_fixture("jpg_prog_444",     "jpg", 2, 0.5);
    check_pil_fixture("jpg_restart",      "jpg", 2, 0.5);
    check_pil_fixture("jpg_prog_restart", "jpg", 2, 0.5);

    test_synthetic_bmp32_and_ppm_comments();
    test_corrupt_and_dos_payloads();

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d errors!\n", g_failures);
        return 1;
    }
    std::printf("ALL SPARKLES IMAGE & MULTIMODAL CORE TESTS PASSED (0 failures)!\n");
    return 0;
}
