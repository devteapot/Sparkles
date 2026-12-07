#pragma once
/*
 * Model-Agnostic Disk-Persisted Hybrid Prefix / KV Checkpoint Store (.skv).
 *
 * Pure C++17 / POSIX (-Isrc only; ZERO model-specific or CUDA includes):
 *   - Stores durable `<32-hex>.skv` files in `--kv-disk-dir <dir>` with an
 *     in-memory metadata index rebuilt cleanly on startup by scanning headers.
 *   - Fixed 128-byte binary header (`SKV00001` magic, format version, 64-bit
 *     `model_fingerprint`, `token_count`, prefix/rendered/visible hashes,
 *     `payload_bytes`, `payload_crc32`, `meta_crc32`, timestamps, hit count,
 *     speculative flags, steering cache key) + exact tokens[] + rendered_text
 *     + visible_text so Radix, byte-prefix, and visible-transcript matching
 *     work identically across server restarts.
 *   - Atomic temp+rename writes on a dedicated background async spill worker
 *     thread with a bounded queue so GPU decode never blocks on disk I/O.
 *   - Time-decayed hit-density eviction (6h half-life, inspired by ds4_kvstore)
 *     enforcing `--kv-disk-max-gb`.
 *   - Full IEEE CRC32 integrity verification on load; corrupt/truncated files
 *     are safely unlinked and skipped, falling back seamlessly to prefill.
 */

#include "core/sparkles_types.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace sparkles {

static constexpr char     SKV_MAGIC[8]         = {'S', 'K', 'V', '0', '0', '0', '0', '1'};
static constexpr uint32_t SKV_FORMAT_VERSION   = 1u;
static constexpr uint32_t SKV_FLAG_HAS_MTP     = 1u << 0;
static constexpr uint32_t SKV_FLAG_HAS_BLOCK   = 1u << 1;
static constexpr uint32_t SKV_FLAG_IS_PERIODIC = 1u << 2;
static constexpr uint32_t SKV_FLAG_HAS_MEDIA   = 1u << 3;

static constexpr double   SKV_HIT_HALF_LIFE_SEC      = 6.0 * 3600.0; /* 6 hours */
static constexpr double   SKV_MIN_EFFECTIVE_HITS     = 0.01;
static constexpr double   SKV_ANCHOR_SCORE_FACTOR    = 2.0;
static constexpr size_t   SKV_MAX_PENDING_SPILLS     = 4u;
static constexpr uint64_t SKV_MAX_PENDING_BYTES      = 2ull * 1024ull * 1024ull * 1024ull; /* 2 GiB */

struct __attribute__((packed)) SkvFileHeader {
    char     magic[8];            /*   0: "SKV00001" */
    uint32_t version;             /*   8: 1 */
    uint32_t header_bytes;        /*  12: 128 */
    uint64_t model_fingerprint;   /*  16: 64-bit model + checkpoint + KV/idx/GDN dtype + page_tokens hash */
    uint32_t token_count;         /*  24: number of cached tokens */
    uint32_t flags;               /*  28: SKV_FLAG_* */
    uint64_t prefix_hash;         /*  32: 64-bit hash of tokens[0..token_count-1] */
    uint64_t rendered_hash;       /*  40: 64-bit hash of rendered_text (0 if empty) */
    uint64_t visible_hash;        /*  48: 64-bit hash of visible_text (0 if empty) */
    uint32_t rendered_bytes_len;  /*  56: byte length of rendered_text */
    uint32_t visible_bytes_len;   /*  60: byte length of visible_text */
    uint64_t payload_bytes;       /*  64: byte length of backend payload */
    uint32_t payload_crc32;       /*  72: IEEE CRC32 over payload bytes */
    uint32_t meta_crc32;          /*  76: IEEE CRC32 over tokens[] || rendered_text || visible_text */
    uint64_t created_ts;          /*  80: Unix epoch seconds */
    uint64_t last_hit_ts;         /*  88: Unix epoch seconds */
    uint32_t hit_count;           /*  96: reuse count */
    int32_t  steer_vector_id;     /* 100: -1 if unsteered */
    int32_t  steer_q_proj;        /* 104: quantized proj scale */
    int32_t  steer_q_add;         /* 108: quantized add scale */
    uint32_t reserved[4];         /* 112..127: [0..1]=media_hash (u64 LE), [2]=image_count (u32), [3]=0 */

    uint64_t get_media_hash() const {
        return (uint64_t)reserved[0] | ((uint64_t)reserved[1] << 32u);
    }
    void set_media_hash(uint64_t h) {
        reserved[0] = (uint32_t)(h & 0xFFFFFFFFull);
        reserved[1] = (uint32_t)(h >> 32u);
    }
    uint32_t get_image_count() const { return reserved[2]; }
    void set_image_count(uint32_t n) { reserved[2] = n; }
};
static_assert(sizeof(SkvFileHeader) == 128u, "SkvFileHeader must be 128 bytes");

/* Fast slicing-by-8 IEEE 802.3 CRC32 (>3 GB/s on single CPU core) */
class SkvCrc32 {
public:
    static uint32_t update(uint32_t crc, const void* data, size_t len) {
        const auto& tbl = tables();
        const uint8_t* p = static_cast<const uint8_t*>(data);
        uint32_t c = ~crc;
        while (len >= 8u) {
            uint32_t lo = 0u, hi = 0u;
            std::memcpy(&lo, p, 4u);
            std::memcpy(&hi, p + 4u, 4u);
            lo ^= c;
            c = tbl[7][(lo      ) & 0xFFu] ^
                tbl[6][(lo >>  8) & 0xFFu] ^
                tbl[5][(lo >> 16) & 0xFFu] ^
                tbl[4][(lo >> 24) & 0xFFu] ^
                tbl[3][(hi      ) & 0xFFu] ^
                tbl[2][(hi >>  8) & 0xFFu] ^
                tbl[1][(hi >> 16) & 0xFFu] ^
                tbl[0][(hi >> 24) & 0xFFu];
            p += 8u;
            len -= 8u;
        }
        while (len > 0u) {
            c = tbl[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
            --len;
        }
        return ~c;
    }

    static uint32_t compute(const void* data, size_t len) {
        return update(0u, data, len);
    }

private:
    struct Tables {
        uint32_t t[8][256];
        Tables() {
            for (uint32_t i = 0u; i < 256u; ++i) {
                uint32_t c = i;
                for (int b = 0; b < 8; ++b) {
                    c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
                }
                t[0][i] = c;
            }
            for (int s = 1; s < 8; ++s) {
                for (uint32_t i = 0u; i < 256u; ++i) {
                    const uint32_t prev = t[s - 1][i];
                    t[s][i] = (prev >> 8) ^ t[0][prev & 0xFFu];
                }
            }
        }
    };

    static const uint32_t (&tables())[8][256] {
        static const Tables inst{};
        return inst.t;
    }
};

inline uint64_t skv_hash_bytes(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
    if (!data || len == 0u) return 0ull;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return (h == 0ull) ? 1ull : h;
}

inline uint64_t skv_hash_tokens(const std::vector<int32_t>& tokens) {
    if (tokens.empty()) return 0ull;
    return skv_hash_bytes(tokens.data(), tokens.size() * sizeof(int32_t), 0xcbf29ce484222325ULL);
}

/* Produce a padding-zeroed copy of ImageSpanMeta[] for deterministic hashing & CRC32 serialization. */
inline std::vector<ImageSpanMeta> skv_normalize_images(const std::vector<ImageSpanMeta>& imgs) {
    std::vector<ImageSpanMeta> out(imgs.size());
    if (!out.empty()) {
        std::memset(static_cast<void*>(out.data()), 0, out.size() * sizeof(ImageSpanMeta));
        for (size_t i = 0u; i < imgs.size(); ++i) {
            out[i].tok_offset   = imgs[i].tok_offset;
            out[i].tok_len      = imgs[i].tok_len;
            out[i].grid_t       = imgs[i].grid_t;
            out[i].grid_h       = imgs[i].grid_h;
            out[i].grid_w       = imgs[i].grid_w;
            out[i].content_hash = imgs[i].content_hash;
        }
    }
    return out;
}

inline uint64_t skv_hash_images(const std::vector<ImageSpanMeta>& imgs) {
    if (imgs.empty()) return 0ull;
    const auto norm = skv_normalize_images(imgs);
    return skv_hash_bytes(norm.data(), norm.size() * sizeof(ImageSpanMeta), 0x517cc1b727220a95ULL);
}

inline std::string skv_make_hex_key(uint64_t model_fingerprint,
                                    const SteeringParams::PrefillCacheKey& steer_key,
                                    uint32_t token_count,
                                    uint64_t prefix_hash,
                                    uint64_t rendered_hash,
                                    uint64_t visible_hash,
                                    uint64_t media_hash = 0ull) {
    struct KeyInput {
        uint64_t fp;
        uint64_t ph;
        uint64_t rh;
        uint64_t vh;
        uint32_t ntok;
        int32_t  vid;
        int32_t  qproj;
        int32_t  qadd;
    } ki{
        model_fingerprint, prefix_hash, rendered_hash, visible_hash,
        token_count, steer_key.vector_id, steer_key.q_proj, steer_key.q_add
    };
    uint64_t hi = 0ull;
    uint64_t lo = 0ull;
    if (media_hash == 0ull) {
        hi = skv_hash_bytes(&ki, sizeof(ki), 0x9e3779b97f4a7c15ULL);
        lo = skv_hash_bytes(&ki, sizeof(ki), 0xbf58476d1ce4e5b9ULL);
    } else {
        struct KeyInputMedia {
            KeyInput base;
            uint64_t mh;
        } kim{ki, media_hash};
        hi = skv_hash_bytes(&kim, sizeof(kim), 0x9e3779b97f4a7c15ULL);
        lo = skv_hash_bytes(&kim, sizeof(kim), 0xbf58476d1ce4e5b9ULL);
    }
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  (unsigned long long)hi, (unsigned long long)lo);
    return std::string(buf);
}

struct KvDiskEntryMeta {
    std::string                      hex_key;
    std::string                      path;
    uint64_t                         model_fingerprint = 0ull;
    bool                             fingerprint_match = false;
    uint32_t                         token_count       = 0u;
    uint32_t                         flags             = 0u;
    uint64_t                         prefix_hash       = 0ull;
    uint64_t                         rendered_hash     = 0ull;
    uint64_t                         visible_hash      = 0ull;
    uint64_t                         media_hash        = 0ull;
    uint64_t                         payload_bytes     = 0ull;
    uint32_t                         payload_crc32     = 0u;
    uint32_t                         meta_crc32        = 0u;
    uint64_t                         file_size         = 0ull;
    uint64_t                         created_ts        = 0ull;
    uint64_t                         last_hit_ts       = 0ull;
    uint32_t                         hit_count         = 0u;
    SteeringParams::PrefillCacheKey  steer_key{};

    /* Loaded into RAM for fingerprint-matching entries to enable exact Radix/byte/visible matching */
    std::vector<int32_t>             tokens;
    std::string                      rendered_bytes;
    std::string                      visible_bytes;
    std::vector<ImageSpanMeta>       images;

    bool has_mtp() const { return (flags & SKV_FLAG_HAS_MTP) != 0u; }
    bool has_block_spec() const { return (flags & SKV_FLAG_HAS_BLOCK) != 0u; }
    bool is_periodic() const { return (flags & SKV_FLAG_IS_PERIODIC) != 0u; }
    bool has_media() const { return (flags & SKV_FLAG_HAS_MEDIA) != 0u || !images.empty(); }
};

struct KvDiskSpillJob {
    std::string                     hex_key;
    std::vector<int32_t>            tokens;
    std::string                     rendered_bytes;
    std::string                     visible_bytes;
    std::vector<ImageSpanMeta>      images;
    SteeringParams::PrefillCacheKey steer_key{};
    uint32_t                        flags      = 0u;
    uint32_t                        hit_count  = 0u;
    std::vector<uint8_t>            payload;
};

struct KvDiskStats {
    bool     enabled         = false;
    uint32_t entries         = 0u;
    uint64_t used_bytes      = 0ull;
    uint64_t hits            = 0ull;
    uint64_t spills          = 0ull;
    double   restore_ms_last = 0.0;
};

class KvDiskStore {
public:
    KvDiskStore() = default;
    ~KvDiskStore() {
        flush_and_stop();
    }

    KvDiskStore(const KvDiskStore&) = delete;
    KvDiskStore& operator=(const KvDiskStore&) = delete;

    bool open(const std::string& dir, uint64_t max_bytes, uint64_t model_fingerprint) {
        flush_and_stop();
        if (dir.empty() || max_bytes == 0ull || model_fingerprint == 0ull) return false;
        if (!mkdir_p(dir)) {
            std::fprintf(stderr, "[kv_disk_store] Failed to create directory '%s': %s\n",
                         dir.c_str(), std::strerror(errno));
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            dir_               = dir;
            max_bytes_         = max_bytes;
            model_fingerprint_ = model_fingerprint;
            entries_.clear();
            used_bytes_        = 0ull;
            hits_              = 0ull;
            spills_            = 0ull;
            restore_ms_last_   = 0.0;
            scan_dir_locked();
            evict_for_space_locked(0ull);
        }
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            spill_queue_.clear();
            pending_bytes_  = 0ull;
            worker_stop_    = false;
            worker_active_  = false;
        }
        enabled_.store(true, std::memory_order_release);
        spill_worker_ = std::thread([this]() { spill_worker_loop(); });
        return true;
    }

    bool enabled() const { return enabled_.load(std::memory_order_acquire); }
    uint64_t max_bytes() const { return max_bytes_; }
    uint64_t model_fingerprint() const { return model_fingerprint_; }
    const std::string& dir() const { return dir_; }

    /* Non-blocking check used before GPU D2H serialization to avoid wasting bandwidth when queue is full. */
    bool can_accept_spill(uint64_t estimated_payload_bytes = 0ull) const {
        if (!enabled()) return false;
        if (estimated_payload_bytes > max_bytes_) return false;
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (spill_queue_.size() >= SKV_MAX_PENDING_SPILLS) return false;
        if (pending_bytes_ + estimated_payload_bytes > SKV_MAX_PENDING_BYTES && !spill_queue_.empty()) {
            return false;
        }
        return true;
    }

    /* Check if an identical key is already indexed on disk or currently queued for spill. */
    bool has_entry_or_pending(const std::string& hex_key) const {
        if (!enabled()) return false;
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            auto it = entries_.find(hex_key);
            if (it != entries_.end() && it->second.fingerprint_match) return true;
        }
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            for (const auto& j : spill_queue_) {
                if (j.hex_key == hex_key) return true;
            }
            if (in_flight_key_ == hex_key) return true;
        }
        return false;
    }

    /* Enqueue an already-serialized host checkpoint buffer onto the background spill worker.
     * When blocking == false, drops immediately if the bounded queue is full (never stalls GPU!). */
    bool enqueue_spill(KvDiskSpillJob job, bool blocking = false) {
        if (!enabled() || job.tokens.empty() || job.payload.empty()) return false;
        if (job.images.size() > 1024u) return false;
        const uint64_t meta_bytes = (uint64_t)job.tokens.size() * sizeof(int32_t) +
                                    job.rendered_bytes.size() + job.visible_bytes.size() +
                                    (uint64_t)job.images.size() * sizeof(ImageSpanMeta);
        const uint64_t est_file_bytes = sizeof(SkvFileHeader) + meta_bytes + job.payload.size();
        if (est_file_bytes > max_bytes_) return false;

        if (job.hex_key.empty()) {
            const uint64_t ph = skv_hash_tokens(job.tokens);
            const uint64_t rh = skv_hash_bytes(job.rendered_bytes.data(), job.rendered_bytes.size());
            const uint64_t vh = skv_hash_bytes(job.visible_bytes.data(), job.visible_bytes.size());
            const uint64_t mh = skv_hash_images(job.images);
            job.hex_key = skv_make_hex_key(
                model_fingerprint_, job.steer_key, (uint32_t)job.tokens.size(), ph, rh, vh, mh);
        }

        const uint64_t job_bytes = job.payload.size();
        std::unique_lock<std::mutex> lk(queue_mu_);
        if (worker_stop_) return false;
        if (blocking) {
            queue_cv_.wait(lk, [&]() {
                return worker_stop_ ||
                       (spill_queue_.size() < SKV_MAX_PENDING_SPILLS &&
                        (pending_bytes_ + job_bytes <= SKV_MAX_PENDING_BYTES || spill_queue_.empty()));
            });
            if (worker_stop_) return false;
        } else {
            if (spill_queue_.size() >= SKV_MAX_PENDING_SPILLS) return false;
            if (pending_bytes_ + job_bytes > SKV_MAX_PENDING_BYTES && !spill_queue_.empty()) return false;
        }
        for (const auto& q : spill_queue_) {
            if (q.hex_key == job.hex_key) return true;
        }
        pending_bytes_ += job_bytes;
        spill_queue_.push_back(std::move(job));
        lk.unlock();
        queue_cv_.notify_all();
        return true;
    }

    /* Block until all currently queued async spill jobs finish writing to disk. */
    void flush_pending() {
        if (!enabled()) return;
        std::unique_lock<std::mutex> lk(queue_mu_);
        done_cv_.wait(lk, [&]() {
            return spill_queue_.empty() && !worker_active_;
        });
    }

    /* Flush all queued spill jobs and cleanly shut down the background worker thread. */
    void flush_and_stop() {
        if (spill_worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                worker_stop_ = true;
            }
            queue_cv_.notify_all();
            spill_worker_.join();
        }
        enabled_.store(false, std::memory_order_release);
    }

    /* Visit all fingerprint-matching indexed entries under index_mu_ (pure RAM lookup, zero disk I/O). */
    template <typename Fn>
    void for_each_matching(Fn&& fn) const {
        if (!enabled()) return;
        std::lock_guard<std::mutex> lk(index_mu_);
        for (const auto& kv : entries_) {
            if (kv.second.fingerprint_match) {
                fn(kv.second);
            }
        }
    }

    /* Load and fully verify (magic, version, model_fingerprint, exact file size, meta CRC32,
     * payload CRC32) a checkpoint's backend payload from disk. On corruption/truncation, unlinks
     * the corrupt file, removes it from the index, and returns false cleanly. */
    bool load_verified_payload(const std::string& hex_key,
                               std::vector<uint8_t>& out_payload,
                               KvDiskEntryMeta& out_meta) {
        out_payload.clear();
        if (!enabled()) return false;

        std::string path;
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            auto it = entries_.find(hex_key);
            if (it == entries_.end() || !it->second.fingerprint_match) return false;
            out_meta = it->second;
            path     = it->second.path;
        }

        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            remove_index_entry(hex_key, false);
            return false;
        }

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(SkvFileHeader)) {
            ::close(fd);
            remove_index_entry(hex_key, true);
            return false;
        }
        const uint64_t actual_size = (uint64_t)st.st_size;

        SkvFileHeader hdr{};
        if (!read_exact(fd, &hdr, sizeof(hdr))) {
            ::close(fd);
            remove_index_entry(hex_key, true);
            return false;
        }

        if (!validate_header_basic(hdr)) {
            ::close(fd);
            remove_index_entry(hex_key, true);
            return false;
        }
        if (hdr.model_fingerprint != model_fingerprint_) {
            /* Valid header for a different model/config: NEVER load, do NOT unlink! */
            ::close(fd);
            return false;
        }

        uint64_t meta_bytes = 0ull;
        uint64_t expected_size = 0ull;
        if (!compute_file_sizes(hdr, meta_bytes, expected_size) || actual_size != expected_size) {
            ::close(fd);
            remove_index_entry(hex_key, true);
            return false;
        }

        /* Re-read and verify metadata CRC32 */
        const uint32_t img_cnt = hdr.get_image_count();
        std::vector<int32_t> toks(hdr.token_count);
        std::string rbytes(hdr.rendered_bytes_len, '\0');
        std::string vbytes(hdr.visible_bytes_len, '\0');
        std::vector<ImageSpanMeta> imgs(img_cnt);
        if ((hdr.token_count > 0u && !read_exact(fd, toks.data(), (size_t)hdr.token_count * sizeof(int32_t))) ||
            (hdr.rendered_bytes_len > 0u && !read_exact(fd, &rbytes[0], hdr.rendered_bytes_len)) ||
            (hdr.visible_bytes_len > 0u && !read_exact(fd, &vbytes[0], hdr.visible_bytes_len)) ||
            (img_cnt > 0u && !read_exact(fd, imgs.data(), (size_t)img_cnt * sizeof(ImageSpanMeta)))) {
            ::close(fd);
            remove_index_entry(hex_key, true);
            return false;
        }
        uint32_t mcrc = 0u;
        if (!toks.empty())   mcrc = SkvCrc32::update(mcrc, toks.data(), toks.size() * sizeof(int32_t));
        if (!rbytes.empty()) mcrc = SkvCrc32::update(mcrc, rbytes.data(), rbytes.size());
        if (!vbytes.empty()) mcrc = SkvCrc32::update(mcrc, vbytes.data(), vbytes.size());
        if (!imgs.empty())   mcrc = SkvCrc32::update(mcrc, imgs.data(), imgs.size() * sizeof(ImageSpanMeta));
        if (mcrc != hdr.meta_crc32) {
            std::fprintf(stderr, "[kv_disk_store] Corrupt metadata CRC32 in %s (got=0x%08x exp=0x%08x); unlinking\n",
                         path.c_str(), mcrc, hdr.meta_crc32);
            ::close(fd);
            remove_index_entry(hex_key, true);
            return false;
        }

        /* Read payload and verify full IEEE CRC32 */
        try {
            out_payload.resize((size_t)hdr.payload_bytes);
        } catch (...) {
            ::close(fd);
            return false;
        }
        if (hdr.payload_bytes > 0u && !read_exact(fd, out_payload.data(), (size_t)hdr.payload_bytes)) {
            ::close(fd);
            out_payload.clear();
            remove_index_entry(hex_key, true);
            return false;
        }
        ::close(fd);

        const uint32_t pcrc = SkvCrc32::compute(out_payload.data(), out_payload.size());
        if (pcrc != hdr.payload_crc32) {
            std::fprintf(stderr, "[kv_disk_store] Corrupt payload CRC32 in %s (got=0x%08x exp=0x%08x); unlinking\n",
                         path.c_str(), pcrc, hdr.payload_crc32);
            out_payload.clear();
            remove_index_entry(hex_key, true);
            return false;
        }

        out_meta.tokens         = std::move(toks);
        out_meta.rendered_bytes = std::move(rbytes);
        out_meta.visible_bytes  = std::move(vbytes);
        out_meta.images         = std::move(imgs);
        out_meta.media_hash     = hdr.get_media_hash();
        out_meta.token_count    = hdr.token_count;
        out_meta.flags          = hdr.flags;
        out_meta.payload_bytes  = hdr.payload_bytes;
        out_meta.payload_crc32  = hdr.payload_crc32;
        out_meta.meta_crc32     = hdr.meta_crc32;
        return true;
    }

    /* Record a successful disk restore hit: update telemetry and touch header hit_count/last_hit_ts on disk. */
    void record_restore_hit(const std::string& hex_key, double restore_ms) {
        if (!enabled()) return;
        std::string path;
        uint32_t new_hits = 0u;
        uint64_t now_ts   = (uint64_t)::time(nullptr);
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            hits_ += 1ull;
            restore_ms_last_ = restore_ms;
            auto it = entries_.find(hex_key);
            if (it != entries_.end()) {
                it->second.hit_count  += 1u;
                it->second.last_hit_ts = now_ts;
                new_hits = it->second.hit_count;
                path     = it->second.path;
            }
        }
        if (!path.empty()) {
            touch_header_on_disk(path, now_ts, new_hits);
        }
    }

    /* Purge a corrupt or incompatible entry from disk & index (called if backend deserialization rejects payload). */
    void purge_corrupt_entry(const std::string& hex_key) {
        remove_index_entry(hex_key, true);
    }

    KvDiskStats stats() const {
        KvDiskStats s{};
        s.enabled = enabled();
        std::lock_guard<std::mutex> lk(index_mu_);
        if (dir_.empty()) return s;
        uint32_t matching = 0u;
        for (const auto& kv : entries_) {
            if (kv.second.fingerprint_match) ++matching;
        }
        s.entries         = matching;
        s.used_bytes      = used_bytes_;
        s.hits            = hits_;
        s.spills          = spills_;
        s.restore_ms_last = restore_ms_last_;
        return s;
    }

private:
    static bool mkdir_p(const std::string& path) {
        if (path.empty()) return false;
        std::string tmp = path;
        for (size_t i = 1u; i < tmp.size(); ++i) {
            if (tmp[i] != '/') continue;
            tmp[i] = '\0';
            if (::mkdir(tmp.c_str(), 0700) != 0 && errno != EEXIST) {
                return false;
            }
            tmp[i] = '/';
        }
        if (::mkdir(tmp.c_str(), 0700) != 0 && errno != EEXIST) {
            return false;
        }
        struct stat st{};
        return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
    }

    static bool is_skv_filename(const char* name, std::string& out_hex_key) {
        if (!name) return false;
        const size_t len = std::strlen(name);
        if (len != 36u || std::memcmp(name + 32, ".skv", 4u) != 0) return false;
        for (size_t i = 0u; i < 32u; ++i) {
            const unsigned char c = (unsigned char)name[i];
            const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            if (!is_hex) return false;
        }
        out_hex_key.assign(name, 32u);
        for (char& ch : out_hex_key) {
            if (ch >= 'A' && ch <= 'F') ch = (char)(ch - 'A' + 'a');
        }
        return true;
    }

    static bool read_exact(int fd, void* dst, size_t len) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = len;
        while (rem > 0u) {
            const ssize_t r = ::read(fd, p, rem);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            p += (size_t)r;
            rem -= (size_t)r;
        }
        return true;
    }

    static bool write_exact(int fd, const void* src, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        size_t rem = len;
        while (rem > 0u) {
            const ssize_t w = ::write(fd, p, rem);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            p += (size_t)w;
            rem -= (size_t)w;
        }
        return true;
    }

    static bool validate_header_basic(const SkvFileHeader& hdr) {
        if (std::memcmp(hdr.magic, SKV_MAGIC, 8u) != 0) return false;
        if (hdr.version != SKV_FORMAT_VERSION) return false;
        if (hdr.header_bytes != sizeof(SkvFileHeader)) return false;
        if (hdr.token_count == 0u || hdr.payload_bytes == 0ull) return false;
        /* Sanity cap on metadata sizes (prevents OOM on malformed headers) */
        if (hdr.token_count > 4u * 1024u * 1024u) return false;
        if (hdr.rendered_bytes_len > 64u * 1024u * 1024u) return false;
        if (hdr.visible_bytes_len > 64u * 1024u * 1024u) return false;
        const uint32_t img_cnt = hdr.get_image_count();
        if (img_cnt > 1024u) return false;
        if (((hdr.flags & SKV_FLAG_HAS_MEDIA) != 0u) != (img_cnt > 0u)) return false;
        return true;
    }

    static bool compute_file_sizes(const SkvFileHeader& hdr,
                                   uint64_t& out_meta_bytes,
                                   uint64_t& out_total_bytes) {
        const uint64_t tok_b = (uint64_t)hdr.token_count * sizeof(int32_t);
        const uint64_t r_b   = (uint64_t)hdr.rendered_bytes_len;
        const uint64_t v_b   = (uint64_t)hdr.visible_bytes_len;
        const uint64_t img_b = (uint64_t)hdr.get_image_count() * sizeof(ImageSpanMeta);
        if (UINT64_MAX - tok_b < r_b ||
            UINT64_MAX - tok_b - r_b < v_b ||
            UINT64_MAX - tok_b - r_b - v_b < img_b) return false;
        out_meta_bytes = tok_b + r_b + v_b + img_b;
        const uint64_t fixed = sizeof(SkvFileHeader);
        if (UINT64_MAX - fixed < out_meta_bytes ||
            UINT64_MAX - fixed - out_meta_bytes < hdr.payload_bytes) {
            return false;
        }
        out_total_bytes = fixed + out_meta_bytes + hdr.payload_bytes;
        return true;
    }

    static void touch_header_on_disk(const std::string& path, uint64_t last_hit_ts, uint32_t hit_count) {
        int fd = ::open(path.c_str(), O_RDWR);
        if (fd < 0) return;
        /* Update last_hit_ts (offset 88, 8B) and hit_count (offset 96, 4B) atomically in-place */
        uint8_t buf[12];
        std::memcpy(buf, &last_hit_ts, 8u);
        std::memcpy(buf + 8u, &hit_count, 4u);
        const off_t off = (off_t)offsetof(SkvFileHeader, last_hit_ts);
        ssize_t r;
        do {
            r = ::pwrite(fd, buf, sizeof(buf), off);
        } while (r < 0 && errno == EINTR);
        ::close(fd);
    }

    /* Time-decayed hit-density eviction score (higher = keep, lower = evict first).
     * Mirrors ds4_kvstore's 6h half-life + token/byte density + anchor prior. */
    static double eviction_score(const KvDiskEntryMeta& e, uint64_t now_ts) {
        if (e.file_size == 0ull) return 0.0;
        double eff_hits = (double)e.hit_count;
        const uint64_t used_at = (e.last_hit_ts != 0ull) ? e.last_hit_ts : e.created_ts;
        if (used_at == 0ull) {
            eff_hits = 0.0;
        } else if (now_ts > used_at) {
            const double elapsed = (double)(now_ts - used_at);
            eff_hits *= std::exp2(-elapsed / SKV_HIT_HALF_LIFE_SEC);
            if (eff_hits < SKV_MIN_EFFECTIVE_HITS) eff_hits = 0.0;
        }
        double score = (eff_hits + 1.0) * (double)e.token_count / (double)e.file_size;
        if (!e.is_periodic()) {
            score *= SKV_ANCHOR_SCORE_FACTOR;
        }
        if (!e.fingerprint_match) {
            /* Prefer keeping current model's checkpoints over foreign-model leftovers when space is tight */
            score *= 0.25;
        }
        return score;
    }

    void scan_dir_locked() {
        DIR* d = ::opendir(dir_.c_str());
        if (!d) return;
        struct dirent* de = nullptr;
        while ((de = ::readdir(d)) != nullptr) {
            std::string hex_key;
            if (!is_skv_filename(de->d_name, hex_key)) continue;
            std::string full_path = dir_;
            if (!full_path.empty() && full_path.back() != '/') full_path.push_back('/');
            full_path += de->d_name;

            struct stat st{};
            if (::stat(full_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                st.st_size < (off_t)sizeof(SkvFileHeader)) {
                continue;
            }
            const uint64_t actual_size = (uint64_t)st.st_size;

            int fd = ::open(full_path.c_str(), O_RDONLY);
            if (fd < 0) continue;
            SkvFileHeader hdr{};
            const bool hdr_ok = read_exact(fd, &hdr, sizeof(hdr));
            if (!hdr_ok || !validate_header_basic(hdr)) {
                ::close(fd);
                ::unlink(full_path.c_str());
                continue;
            }
            uint64_t meta_bytes = 0ull, expected_size = 0ull;
            if (!compute_file_sizes(hdr, meta_bytes, expected_size) || actual_size != expected_size) {
                ::close(fd);
                ::unlink(full_path.c_str());
                continue;
            }

            KvDiskEntryMeta e{};
            e.hex_key              = hex_key;
            e.path                 = full_path;
            e.model_fingerprint    = hdr.model_fingerprint;
            e.fingerprint_match    = (hdr.model_fingerprint == model_fingerprint_);
            e.token_count          = hdr.token_count;
            e.flags                = hdr.flags;
            e.prefix_hash          = hdr.prefix_hash;
            e.rendered_hash        = hdr.rendered_hash;
            e.visible_hash         = hdr.visible_hash;
            e.media_hash           = hdr.get_media_hash();
            e.payload_bytes        = hdr.payload_bytes;
            e.payload_crc32        = hdr.payload_crc32;
            e.meta_crc32           = hdr.meta_crc32;
            e.file_size            = actual_size;
            e.created_ts           = hdr.created_ts;
            e.last_hit_ts          = hdr.last_hit_ts;
            e.hit_count            = hdr.hit_count;
            e.steer_key.vector_id  = hdr.steer_vector_id;
            e.steer_key.q_proj     = hdr.steer_q_proj;
            e.steer_key.q_add      = hdr.steer_q_add;

            if (e.fingerprint_match) {
                const uint32_t img_cnt = hdr.get_image_count();
                e.tokens.resize(hdr.token_count);
                e.rendered_bytes.resize(hdr.rendered_bytes_len);
                e.visible_bytes.resize(hdr.visible_bytes_len);
                e.images.resize(img_cnt);
                const bool meta_ok =
                    (hdr.token_count == 0u || read_exact(fd, e.tokens.data(), (size_t)hdr.token_count * sizeof(int32_t))) &&
                    (hdr.rendered_bytes_len == 0u || read_exact(fd, &e.rendered_bytes[0], hdr.rendered_bytes_len)) &&
                    (hdr.visible_bytes_len == 0u || read_exact(fd, &e.visible_bytes[0], hdr.visible_bytes_len)) &&
                    (img_cnt == 0u || read_exact(fd, e.images.data(), (size_t)img_cnt * sizeof(ImageSpanMeta)));
                ::close(fd);
                if (!meta_ok) {
                    ::unlink(full_path.c_str());
                    continue;
                }
                uint32_t mcrc = 0u;
                if (!e.tokens.empty())         mcrc = SkvCrc32::update(mcrc, e.tokens.data(), e.tokens.size() * sizeof(int32_t));
                if (!e.rendered_bytes.empty()) mcrc = SkvCrc32::update(mcrc, e.rendered_bytes.data(), e.rendered_bytes.size());
                if (!e.visible_bytes.empty())  mcrc = SkvCrc32::update(mcrc, e.visible_bytes.data(), e.visible_bytes.size());
                if (!e.images.empty())         mcrc = SkvCrc32::update(mcrc, e.images.data(), e.images.size() * sizeof(ImageSpanMeta));
                if (mcrc != hdr.meta_crc32) {
                    ::unlink(full_path.c_str());
                    continue;
                }
            } else {
                ::close(fd);
            }

            used_bytes_ += e.file_size;
            entries_.emplace(e.hex_key, std::move(e));
        }
        ::closedir(d);
    }

    void remove_index_entry(const std::string& hex_key, bool unlink_file) {
        std::string path;
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            auto it = entries_.find(hex_key);
            if (it == entries_.end()) return;
            path = it->second.path;
            if (used_bytes_ >= it->second.file_size) used_bytes_ -= it->second.file_size;
            else used_bytes_ = 0ull;
            entries_.erase(it);
        }
        if (unlink_file && !path.empty()) {
            ::unlink(path.c_str());
        }
    }

    /* Evict lowest time-decayed hit-density entries until used_bytes_ + extra_bytes <= max_bytes_. */
    void evict_for_space_locked(uint64_t extra_bytes, const std::string& exclude_key = "") {
        if (extra_bytes > max_bytes_) return;
        const uint64_t target = max_bytes_ - extra_bytes;
        const uint64_t now_ts = (uint64_t)::time(nullptr);

        while (used_bytes_ > target && !entries_.empty()) {
            auto victim_it = entries_.end();
            double victim_score = 0.0;
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (!exclude_key.empty() && it->first == exclude_key) continue;
                const double sc = eviction_score(it->second, now_ts);
                if (victim_it == entries_.end() ||
                    sc < victim_score ||
                    (sc == victim_score && it->second.last_hit_ts < victim_it->second.last_hit_ts)) {
                    victim_it = it;
                    victim_score = sc;
                }
            }
            if (victim_it == entries_.end()) break;
            const uint64_t fsz = victim_it->second.file_size;
            const std::string fpath = victim_it->second.path;
            entries_.erase(victim_it);
            if (used_bytes_ >= fsz) used_bytes_ -= fsz;
            else used_bytes_ = 0ull;
            if (!fpath.empty()) {
                ::unlink(fpath.c_str());
            }
        }
    }

    void write_spill_job(KvDiskSpillJob&& job) {
        if (job.tokens.empty() || job.payload.empty() || job.images.size() > 1024u) return;

        const uint64_t now_ts = (uint64_t)::time(nullptr);
        const std::vector<ImageSpanMeta> norm_imgs = skv_normalize_images(job.images);
        const uint64_t ph = skv_hash_tokens(job.tokens);
        const uint64_t rh = skv_hash_bytes(job.rendered_bytes.data(), job.rendered_bytes.size());
        const uint64_t vh = skv_hash_bytes(job.visible_bytes.data(), job.visible_bytes.size());
        const uint64_t mh = norm_imgs.empty()
            ? 0ull
            : skv_hash_bytes(norm_imgs.data(), norm_imgs.size() * sizeof(ImageSpanMeta), 0x517cc1b727220a95ULL);
        if (!norm_imgs.empty()) job.flags |= SKV_FLAG_HAS_MEDIA;
        else                    job.flags &= ~SKV_FLAG_HAS_MEDIA;
        if (job.hex_key.empty()) {
            job.hex_key = skv_make_hex_key(
                model_fingerprint_, job.steer_key, (uint32_t)job.tokens.size(), ph, rh, vh, mh);
        }

        uint32_t mcrc = 0u;
        mcrc = SkvCrc32::update(mcrc, job.tokens.data(), job.tokens.size() * sizeof(int32_t));
        if (!job.rendered_bytes.empty()) {
            mcrc = SkvCrc32::update(mcrc, job.rendered_bytes.data(), job.rendered_bytes.size());
        }
        if (!job.visible_bytes.empty()) {
            mcrc = SkvCrc32::update(mcrc, job.visible_bytes.data(), job.visible_bytes.size());
        }
        if (!norm_imgs.empty()) {
            mcrc = SkvCrc32::update(mcrc, norm_imgs.data(), norm_imgs.size() * sizeof(ImageSpanMeta));
        }
        const uint32_t pcrc = SkvCrc32::compute(job.payload.data(), job.payload.size());

        SkvFileHeader hdr{};
        std::memcpy(hdr.magic, SKV_MAGIC, 8u);
        hdr.version            = SKV_FORMAT_VERSION;
        hdr.header_bytes       = sizeof(SkvFileHeader);
        hdr.model_fingerprint  = model_fingerprint_;
        hdr.token_count        = (uint32_t)job.tokens.size();
        hdr.flags              = job.flags;
        hdr.prefix_hash        = ph;
        hdr.rendered_hash      = rh;
        hdr.visible_hash       = vh;
        hdr.rendered_bytes_len = (uint32_t)job.rendered_bytes.size();
        hdr.visible_bytes_len  = (uint32_t)job.visible_bytes.size();
        hdr.payload_bytes      = (uint64_t)job.payload.size();
        hdr.payload_crc32      = pcrc;
        hdr.meta_crc32         = mcrc;
        hdr.created_ts         = now_ts;
        hdr.last_hit_ts        = now_ts;
        hdr.hit_count          = job.hit_count;
        hdr.steer_vector_id    = job.steer_key.vector_id;
        hdr.steer_q_proj       = job.steer_key.q_proj;
        hdr.steer_q_add        = job.steer_key.q_add;
        hdr.set_media_hash(mh);
        hdr.set_image_count((uint32_t)norm_imgs.size());

        uint64_t meta_bytes = 0ull, file_size = 0ull;
        if (!compute_file_sizes(hdr, meta_bytes, file_size) || file_size > max_bytes_) return;

        /* Pre-evict under index_mu_ so disk usage never exceeds budget after rename */
        {
            std::lock_guard<std::mutex> lk(index_mu_);
            uint64_t existing_sz = 0ull;
            auto it = entries_.find(job.hex_key);
            if (it != entries_.end()) existing_sz = it->second.file_size;
            const uint64_t net_extra = (file_size > existing_sz) ? (file_size - existing_sz) : 0ull;
            evict_for_space_locked(net_extra, job.hex_key);
        }

        std::string base = dir_;
        if (!base.empty() && base.back() != '/') base.push_back('/');
        const std::string final_path = base + job.hex_key + ".skv";
        const uint64_t seq = tmp_seq_.fetch_add(1ull, std::memory_order_relaxed);
        char tmp_suf[64];
        std::snprintf(tmp_suf, sizeof(tmp_suf), ".tmp.%ld.%llu",
                      (long)::getpid(), (unsigned long long)seq);
        const std::string tmp_path = final_path + tmp_suf;

        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return;

        bool ok = write_exact(fd, &hdr, sizeof(hdr)) &&
                  write_exact(fd, job.tokens.data(), job.tokens.size() * sizeof(int32_t)) &&
                  (job.rendered_bytes.empty() || write_exact(fd, job.rendered_bytes.data(), job.rendered_bytes.size())) &&
                  (job.visible_bytes.empty() || write_exact(fd, job.visible_bytes.data(), job.visible_bytes.size())) &&
                  (norm_imgs.empty() || write_exact(fd, norm_imgs.data(), norm_imgs.size() * sizeof(ImageSpanMeta))) &&
                  write_exact(fd, job.payload.data(), job.payload.size());
        if (::close(fd) != 0) ok = false;
        if (!ok || ::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return;
        }

        KvDiskEntryMeta e{};
        e.hex_key           = job.hex_key;
        e.path              = final_path;
        e.model_fingerprint = model_fingerprint_;
        e.fingerprint_match = true;
        e.token_count       = hdr.token_count;
        e.flags             = hdr.flags;
        e.prefix_hash       = ph;
        e.rendered_hash     = rh;
        e.visible_hash      = vh;
        e.media_hash        = mh;
        e.payload_bytes     = hdr.payload_bytes;
        e.payload_crc32     = pcrc;
        e.meta_crc32        = mcrc;
        e.file_size         = file_size;
        e.created_ts        = now_ts;
        e.last_hit_ts       = now_ts;
        e.hit_count         = hdr.hit_count;
        e.steer_key         = job.steer_key;
        e.tokens            = std::move(job.tokens);
        e.rendered_bytes    = std::move(job.rendered_bytes);
        e.visible_bytes     = std::move(job.visible_bytes);
        e.images            = norm_imgs;

        std::lock_guard<std::mutex> lk(index_mu_);
        auto it = entries_.find(e.hex_key);
        if (it != entries_.end()) {
            if (used_bytes_ >= it->second.file_size) used_bytes_ -= it->second.file_size;
            else used_bytes_ = 0ull;
            it->second = std::move(e);
        } else {
            entries_.emplace(e.hex_key, std::move(e));
        }
        used_bytes_ += file_size;
        spills_     += 1ull;
        /* Final safety enforcement in case concurrent stats drifted */
        evict_for_space_locked(0ull, job.hex_key);
    }

    void spill_worker_loop() {
        while (true) {
            KvDiskSpillJob job{};
            uint64_t job_bytes = 0ull;
            {
                std::unique_lock<std::mutex> lk(queue_mu_);
                queue_cv_.wait(lk, [&]() { return worker_stop_ || !spill_queue_.empty(); });
                if (spill_queue_.empty()) {
                    if (worker_stop_) break;
                    continue;
                }
                job = std::move(spill_queue_.front());
                spill_queue_.pop_front();
                job_bytes = job.payload.size();
                if (pending_bytes_ >= job_bytes) pending_bytes_ -= job_bytes;
                else pending_bytes_ = 0ull;
                in_flight_key_ = job.hex_key;
                worker_active_ = true;
            }
            /* Notify any blocking enqueuer now that queue space opened up */
            queue_cv_.notify_all();

            write_spill_job(std::move(job));

            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                in_flight_key_.clear();
                worker_active_ = false;
            }
            done_cv_.notify_all();
        }
    }

    std::atomic<bool>     enabled_{false};
    std::string           dir_;
    uint64_t              max_bytes_         = 0ull;
    uint64_t              model_fingerprint_ = 0ull;
    std::atomic<uint64_t> tmp_seq_{1ull};

    mutable std::mutex                               index_mu_;
    std::unordered_map<std::string, KvDiskEntryMeta> entries_;
    uint64_t                                         used_bytes_      = 0ull;
    uint64_t                                         hits_            = 0ull;
    uint64_t                                         spills_          = 0ull;
    double                                           restore_ms_last_ = 0.0;

    mutable std::mutex         queue_mu_;
    std::condition_variable    queue_cv_;
    std::condition_variable    done_cv_;
    std::deque<KvDiskSpillJob> spill_queue_;
    uint64_t                   pending_bytes_ = 0ull;
    std::string                in_flight_key_;
    bool                       worker_active_ = false;
    bool                       worker_stop_   = false;
    std::thread                spill_worker_;
};

} /* namespace sparkles */
