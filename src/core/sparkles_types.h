#pragma once
/*
 * Model-agnostic core value types shared across Sparkles serving shell
 * (sparkles_scheduler, sparkles_server) and every bespoke model backend.
 */

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>

namespace sparkles {

struct SamplingParams {
    float    temperature      = 0.0f; /* <= 0 => greedy argmax */
    float    top_p            = 1.0f; /* (0, 1], >= 1.0 disables */
    float    min_p            = 0.0f; /* [0, 1), <= 0.0 disables */
    uint32_t top_k            = 0u;   /* 0 disables, 1 => greedy */
    uint64_t seed             = 42ull;
    uint64_t counter          = 0ull;
    float    presence_penalty = 0.0f; /* [-2.0, 2.0], 0.0 disables (zero overhead) */
    bool     presence_reset   = false;/* true on first sample of a new assistant reply */
};

/* Per-request runtime activation steering control (.svec). */
struct SteeringParams {
    int32_t vector_id   = -1;    /* -1 = unsteered, 0..7 = preloaded .svec index */
    float   proj_scale  = 0.0f;  /* directional projection scale (0 disables) */
    float   add_scale   = 0.0f;  /* additive steering scale (0 disables) */
    bool    tool_safe   = true;  /* auto-pause steering inside <tool_call>...</tool_call> */
    bool    think_safe  = false; /* auto-pause steering inside <think>...</think> */
    bool    decode_only = true;  /* true: keep prompt prefill unsteered for 100% Radix cache sharing */

    bool is_enabled() const {
        return vector_id >= 0 && (proj_scale != 0.0f || add_scale != 0.0f);
    }

    /* Compact key isolating Radix prefix-cache entries when decode_only == false.
     * Unsteered and decode_only==true requests all map to SteeringPrefillKey{}. */
    struct PrefillCacheKey {
        int32_t vector_id = -1;
        int32_t q_proj    = 0; /* round(proj_scale * 10000) */
        int32_t q_add     = 0; /* round(add_scale  * 10000) */

        bool operator==(const PrefillCacheKey& o) const {
            return vector_id == o.vector_id && q_proj == o.q_proj && q_add == o.q_add;
        }
        bool operator!=(const PrefillCacheKey& o) const { return !(*this == o); }
        bool is_steered() const { return vector_id >= 0 && (q_proj != 0 || q_add != 0); }
    };

    PrefillCacheKey prefill_cache_key() const {
        if (!is_enabled() || decode_only) return PrefillCacheKey{};
        PrefillCacheKey k{};
        k.vector_id = vector_id;
        k.q_proj    = (int32_t)std::llround((double)proj_scale * 10000.0);
        k.q_add     = (int32_t)std::llround((double)add_scale  * 10000.0);
        if (k.q_proj == 0 && k.q_add == 0) return PrefillCacheKey{};
        return k;
    }
};

struct SteeringVectorInfo {
    int32_t     id              = -1;
    std::string name;
    uint32_t    num_layers      = 0u;
    uint32_t    hidden_size     = 0u;
    uint32_t    rank            = 0u;
    uint64_t    ffn_layer_mask  = 0ull;
    uint64_t    attn_layer_mask = 0ull;
    bool        orthonormalized = false;
};

struct ImageSpanMeta {
    uint32_t tok_offset   = 0u;
    uint32_t tok_len      = 0u;
    uint32_t grid_t       = 1u;
    uint32_t grid_h       = 0u;
    uint32_t grid_w       = 0u;
    uint64_t content_hash = 0ull;
};

struct ImageSpanPayload {
    ImageSpanMeta               meta{};
    std::shared_ptr<const void> backend_data;
};

struct RaggedChunkItem {
    uint32_t                sess               = 0u;
    const int32_t*          tokens             = nullptr;
    uint32_t                tok_len            = 0u;
    bool                    compute_next_token = false;
    SamplingParams          sampling{};
    bool                    init_spec          = false;
    const ImageSpanPayload* images             = nullptr;
    uint32_t                num_images         = 0u;
    uint32_t                prompt_tok_offset  = 0u;
};

/* Backend-specific telemetry/capability field emitted into GET /health JSON. */
struct HealthField {
    enum class Kind : uint8_t {
        BOOL = 0,
        UINT64,
        DOUBLE,
        STRING
    };

    std::string key;
    Kind        kind = Kind::BOOL;
    bool        bval = false;
    uint64_t    uval = 0ull;
    double      dval = 0.0;
    std::string sval;

    static HealthField make_bool(std::string k, bool v) {
        HealthField f{};
        f.key  = std::move(k);
        f.kind = Kind::BOOL;
        f.bval = v;
        return f;
    }

    static HealthField make_u64(std::string k, uint64_t v) {
        HealthField f{};
        f.key  = std::move(k);
        f.kind = Kind::UINT64;
        f.uval = v;
        return f;
    }

    static HealthField make_double(std::string k, double v) {
        HealthField f{};
        f.key  = std::move(k);
        f.kind = Kind::DOUBLE;
        f.dval = v;
        return f;
    }

    static HealthField make_string(std::string k, std::string v) {
        HealthField f{};
        f.key  = std::move(k);
        f.kind = Kind::STRING;
        f.sval = std::move(v);
        return f;
    }
};

} /* namespace sparkles */
