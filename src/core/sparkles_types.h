#pragma once
/*
 * Model-agnostic core value types shared across Sparkles serving shell
 * (sparkles_scheduler, sparkles_server) and every bespoke model backend.
 */

#include <cstdint>
#include <string>

namespace sparkles {

struct SamplingParams {
    float    temperature = 0.0f; /* <= 0 => greedy argmax */
    float    top_p       = 1.0f; /* (0, 1], >= 1.0 disables */
    float    min_p       = 0.0f; /* [0, 1), <= 0.0 disables */
    uint32_t top_k       = 0u;   /* 0 disables, 1 => greedy */
    uint64_t seed        = 42ull;
    uint64_t counter     = 0ull;
};

struct RaggedChunkItem {
    uint32_t       sess               = 0u;
    const int32_t* tokens             = nullptr;
    uint32_t       tok_len            = 0u;
    bool           compute_next_token = false;
    SamplingParams sampling{};
    bool           init_spec          = false;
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
