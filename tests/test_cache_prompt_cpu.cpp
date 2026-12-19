/*
 * Pure-CPU unit test for per-request cache_prompt=false support in SparklesScheduler
 * and JSON parsing (llama-benchy cold-prefill compatibility).
 *
 * ZERO GPU / CUDA dependencies: links only build/sparkles_scheduler.o against a
 * lightweight in-memory mock SparklesBackend.
 */

#include "sparkles_json.h"
#include "sparkles_scheduler.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

using namespace sparkles;

namespace {

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

class MockCpuBackend final : public SparklesBackend {
public:
    MockCpuBackend(uint32_t max_batch, uint32_t max_ctx, uint32_t kv_pages, bool has_spec = false) {
        caps_.model_arch           = "mock_cpu";
        caps_.default_model_name   = "mock-cpu";
        caps_.max_batch            = max_batch;
        caps_.max_ctx              = max_ctx;
        caps_.vocab_size           = 1000u;
        caps_.paged_kv             = true;
        caps_.kv_page_tokens       = 16u;
        caps_.kv_pool_pages        = kv_pages;
        caps_.max_pages_per_seq    = max_ctx / 16u;
        caps_.uses_state_snapshots = false;
        caps_.eos_token_ids        = {2};
        caps_.has_speculation      = has_spec;
        slot_pos_.assign(max_batch, 0u);
    }

    const BackendCapabilities& caps() const override { return caps_; }
    double gpu_allocated_gb() const override { return 0.0; }
    void sync_stream() override {}

    void reset_session(uint32_t sess) override {
        if (sess < slot_pos_.size()) slot_pos_[sess] = 0u;
        ++reset_calls;
    }

    uint32_t session_pos(uint32_t sess) const override {
        return (sess < slot_pos_.size()) ? slot_pos_[sess] : 0u;
    }

    bool set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) override {
        (void)sess;
        (void)pages;
        (void)num_pages;
        return true;
    }

    bool copy_kv_page(int32_t dst_page, int32_t src_page) override {
        (void)dst_page;
        (void)src_page;
        return true;
    }

    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        (void)snap;
        if (sess >= slot_pos_.size()) return false;
        slot_pos_[sess] = restored_pos;
        ++restore_calls;
        return true;
    }

    uint64_t snapshot_fingerprint() const override { return 0x51A2B3C4D5E6F701ULL; }

    bool serialize_checkpoint(BackendSnapshot snap,
                              const int32_t* pages,
                              uint32_t num_pages,
                              uint32_t token_len,
                              std::vector<uint8_t>& out_payload) override {
        (void)snap;
        (void)pages;
        (void)num_pages;
        out_payload.resize(sizeof(uint32_t));
        memcpy(out_payload.data(), &token_len, sizeof(uint32_t));
        return true;
    }

    bool deserialize_checkpoint(const uint8_t* payload,
                                size_t payload_bytes,
                                BackendSnapshot dst_snap,
                                const int32_t* dst_pages,
                                uint32_t num_pages,
                                uint32_t expected_token_len) override {
        (void)dst_snap;
        (void)dst_pages;
        (void)num_pages;
        if (!payload || payload_bytes != sizeof(uint32_t)) return false;
        uint32_t stored = 0u;
        memcpy(&stored, payload, sizeof(uint32_t));
        return stored == expected_token_len;
    }

    bool prefill_chunk(uint32_t sess,
                       const int32_t* tokens,
                       uint32_t T,
                       bool compute_next_token,
                       const SamplingParams* sampling,
                       int32_t* next_token_out,
                       bool init_spec_slot0) override {
        (void)tokens;
        (void)sampling;
        (void)init_spec_slot0;
        if (sess >= slot_pos_.size()) return false;
        if (slot_pos_[sess] == 0u) {
            ++cold_prefill_starts;
            last_cold_prefill_slot = sess;
        }
        slot_pos_[sess] += T;
        prefilled_tokens_total += T;
        if (compute_next_token && next_token_out) {
            *next_token_out = 42;
        }
        return true;
    }

    bool decode_batch(uint32_t B,
                      const uint32_t* slot_ids,
                      const int32_t* input_tokens,
                      const SamplingParams* sampling_params,
                      int32_t* next_tokens_out) override {
        (void)input_tokens;
        (void)sampling_params;
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t s = slot_ids[i];
            if (s >= slot_pos_.size()) return false;
            slot_pos_[s] += 1u;
            next_tokens_out[i] = 43;
        }
        return true;
    }

    uint64_t prefilled_tokens_total = 0ull;
    uint64_t cold_prefill_starts    = 0ull;
    uint32_t last_cold_prefill_slot = 999u;
    uint64_t reset_calls            = 0ull;
    uint64_t restore_calls          = 0ull;

private:
    BackendCapabilities   caps_{};
    std::vector<uint32_t> slot_pos_;
};

static std::vector<int32_t> make_tokens(int32_t base, uint32_t count) {
    std::vector<int32_t> out;
    out.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        out.push_back(base + (int32_t)(i % 500u));
    }
    return out;
}

static TokenEvent run_sync(SparklesScheduler& sched, RequestSpec spec) {
    auto handle = sched.submit(std::move(spec));
    CHECK(handle != nullptr);
    CHECK(!handle->rejected.load());
    while (sched.has_pending_work()) {
        sched.step_once();
    }
    TokenEvent last{};
    TokenEvent ev{};
    while (handle->pop_event(ev)) {
        last = ev;
    }
    CHECK(last.finished);
    CHECK(!last.error);
    return last;
}

static void test_json_cache_prompt_parsing() {
    JsonValue obj;
    std::string err;
    CHECK(JsonParser::parse("{\"prompt\":\"hi\"}", obj, &err));
    CHECK(obj.bool_or("cache_prompt", true) == true);

    CHECK(JsonParser::parse("{\"prompt\":\"hi\",\"cache_prompt\":false}", obj, &err));
    CHECK(obj.bool_or("cache_prompt", true) == false);

    CHECK(JsonParser::parse("{\"prompt\":\"hi\",\"cache_prompt\":true}", obj, &err));
    CHECK(obj.bool_or("cache_prompt", true) == true);

    CHECK(JsonParser::parse("{\"prompt\":\"hi\",\"cache_prompt\":\"false\"}", obj, &err));
    CHECK(obj.bool_or("cache_prompt", true) == true);
}

static void test_ram_and_slot_bypass_and_no_pollution() {
    MockCpuBackend backend(/*max_batch=*/4u, /*max_ctx=*/4096u, /*kv_pages=*/256u);
    SchedulerConfig cfg{};
    cfg.max_prefix_checkpoints     = 8u;
    cfg.periodic_checkpoint_stride = 64u;
    cfg.pin_pcores                 = false;

    SparklesScheduler sched(&backend, cfg);

    /* 1. Warm up prefix cache & IDLE slot with a normal cache_prompt=true request. */
    const std::vector<int32_t> shared_prefix = make_tokens(100, 128u);
    {
        RequestSpec req{};
        req.prompt_tokens = shared_prefix;
        req.prompt_tokens.push_back(701);
        req.max_tokens = 2u;
        CHECK(req.cache_prompt == true);
        TokenEvent fin = run_sync(sched, std::move(req));
        CHECK(fin.cached_tokens == 0u);
    }
    const SchedulerStats st_after_warm = sched.stats();
    CHECK(st_after_warm.prefix_checkpoints >= 1u);
    CHECK(st_after_warm.idle_warm_slots == 1u);

    /* 2. Follow-up with cache_prompt=true hits the cached prefix. */
    {
        RequestSpec req{};
        req.prompt_tokens = shared_prefix;
        req.prompt_tokens.push_back(702);
        req.max_tokens = 2u;
        TokenEvent fin = run_sync(sched, std::move(req));
        CHECK(fin.cached_tokens >= 64u);
    }
    const SchedulerStats st_after_hit = sched.stats();
    CHECK(st_after_hit.prefix_cache_hits >= 1u);

    /* 3. Identical prefix with cache_prompt=false MUST bypass both IDLE slot and RAM cache. */
    const uint64_t prefill_before = backend.prefilled_tokens_total;
    const uint64_t hits_before    = st_after_hit.prefix_cache_hits;
    const uint32_t ckpts_before   = st_after_hit.prefix_checkpoints;
    {
        RequestSpec req{};
        req.prompt_tokens = shared_prefix;
        req.prompt_tokens.push_back(703);
        req.max_tokens    = 2u;
        req.cache_prompt  = false;
        TokenEvent fin = run_sync(sched, std::move(req));
        CHECK(fin.cached_tokens == 0u);
        CHECK(fin.prompt_tokens == shared_prefix.size() + 1u);
    }
    CHECK(backend.prefilled_tokens_total - prefill_before == shared_prefix.size() + 1u);
    const SchedulerStats st_after_cold = sched.stats();
    CHECK(st_after_cold.prefix_cache_hits == hits_before);
    CHECK(st_after_cold.prefix_checkpoints == ckpts_before);

    /* 4. Cold probe with a brand-new long prompt (crossing periodic & pre-tail boundaries)
     *    must NOT insert checkpoints or retain a warm IDLE slot. */
    const std::vector<int32_t> probe_prompt = make_tokens(300, 192u);
    const uint32_t idle_before_probe  = st_after_cold.idle_warm_slots;
    const uint32_t pages_before_probe = st_after_cold.kv_pages_used;
    {
        RequestSpec req{};
        req.prompt_tokens    = probe_prompt;
        req.turn_checkpoints = {64u, 128u};
        req.max_tokens       = 2u;
        req.cache_prompt     = false;
        TokenEvent fin = run_sync(sched, std::move(req));
        CHECK(fin.cached_tokens == 0u);
    }
    const SchedulerStats st_after_probe = sched.stats();
    CHECK(st_after_probe.prefix_checkpoints == ckpts_before);
    CHECK(st_after_probe.idle_warm_slots == idle_before_probe);
    CHECK(st_after_probe.kv_pages_used == pages_before_probe);

    /* 5. Subsequent cache_prompt=true request on probe_prompt gets 0 cached tokens
     *    (proving the cache_prompt=false probe left nothing in slots or checkpoints). */
    {
        RequestSpec req{};
        req.prompt_tokens = probe_prompt;
        req.prompt_tokens.push_back(704);
        req.max_tokens   = 2u;
        req.cache_prompt = true;
        TokenEvent fin = run_sync(sched, std::move(req));
        CHECK(fin.cached_tokens == 0u);
    }
}

static void test_disk_cache_bypass_and_preservation() {
    const std::string tmp_dir =
        "/tmp/sparkles_test_cache_prompt_" + std::to_string((long)getpid());
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    MockCpuBackend backend(/*max_batch=*/4u, /*max_ctx=*/4096u, /*kv_pages=*/256u);
    SchedulerConfig cfg{};
    cfg.max_prefix_checkpoints     = 1u; /* Force spill to disk when a 2nd checkpoint is saved */
    cfg.periodic_checkpoint_stride = 0u;
    cfg.kv_disk_dir                = tmp_dir;
    cfg.kv_disk_max_bytes          = 64ull * 1024ull * 1024ull;
    cfg.kv_disk_min_tokens         = 64u;
    cfg.pin_pcores                 = false;

    {
        SparklesScheduler sched(&backend, cfg);

        const std::vector<int32_t> prompt_a = make_tokens(50, 96u);
        const std::vector<int32_t> prompt_b = make_tokens(400, 96u);

        /* Populate prompt_a checkpoint (max_tokens=1 so checkpoint holds exact prompt_a),
         * then evict it to disk via prompt_b. */
        {
            RequestSpec req{};
            req.prompt_tokens = prompt_a;
            req.max_tokens    = 1u;
            run_sync(sched, std::move(req));
        }
        {
            RequestSpec req{};
            req.prompt_tokens = prompt_b;
            req.max_tokens    = 1u;
            run_sync(sched, std::move(req));
        }
        sched.flush_disk_cache();
        sched.clear_caches();

        const SchedulerStats st_disk = sched.stats();
        CHECK(st_disk.kv_disk_enabled);
        CHECK(st_disk.kv_disk_entries >= 1u);
        CHECK(st_disk.prefix_checkpoints == 0u);
        CHECK(st_disk.idle_warm_slots == 0u);

        /* cache_prompt=false MUST skip disk cache restore and leave kv_disk_hits == 0. */
        {
            RequestSpec req{};
            req.prompt_tokens = prompt_a;
            req.prompt_tokens.push_back(888);
            req.max_tokens    = 2u;
            req.cache_prompt  = false;
            TokenEvent fin = run_sync(sched, std::move(req));
            CHECK(fin.cached_tokens == 0u);
        }
        const SchedulerStats st_after_cold = sched.stats();
        CHECK(st_after_cold.kv_disk_hits == 0u);
        CHECK(st_after_cold.prefix_checkpoints == 0u);

        /* Follow-up cache_prompt=true restores prompt_a from disk cleanly. */
        {
            RequestSpec req{};
            req.prompt_tokens = prompt_a;
            req.prompt_tokens.push_back(889);
            req.max_tokens    = 2u;
            req.cache_prompt  = true;
            TokenEvent fin = run_sync(sched, std::move(req));
            CHECK(fin.cached_tokens >= 64u);
        }
        const SchedulerStats st_after_hit = sched.stats();
        CHECK(st_after_hit.kv_disk_hits == 1u);
    }

    std::filesystem::remove_all(tmp_dir);
}

static void test_slot0_spec_affinity_with_cache_prompt_false() {
    MockCpuBackend backend(/*max_batch=*/4u, /*max_ctx=*/4096u, /*kv_pages=*/256u, /*has_spec=*/true);
    SchedulerConfig cfg{};
    cfg.max_prefix_checkpoints = 8u;
    cfg.pin_pcores             = false;

    SparklesScheduler sched(&backend, cfg);

    /* Leave slot 0 warm IDLE with a cached prompt. */
    const std::vector<int32_t> warm_prompt = make_tokens(10, 64u);
    {
        RequestSpec req{};
        req.prompt_tokens = warm_prompt;
        req.max_tokens    = 1u;
        run_sync(sched, std::move(req));
    }
    CHECK(sched.stats().idle_warm_slots == 1u);

    /* Solo cache_prompt=false probe should still claim slot 0 for speculative affinity,
     * prefill 100% cold (cached_tokens == 0), and release slot 0 cleanly on completion. */
    {
        RequestSpec req{};
        req.prompt_tokens = warm_prompt;
        req.prompt_tokens.push_back(999);
        req.max_tokens    = 1u;
        req.cache_prompt  = false;
        TokenEvent fin = run_sync(sched, std::move(req));
        CHECK(fin.cached_tokens == 0u);
    }
    CHECK(backend.last_cold_prefill_slot == 0u);
    CHECK(sched.stats().idle_warm_slots == 0u);
}

} /* namespace */

int main() {
    test_json_cache_prompt_parsing();
    test_ram_and_slot_bypass_and_no_pollution();
    test_disk_cache_bypass_and_preservation();
    test_slot0_spec_affinity_with_cache_prompt_false();
    printf("PASS: test_cache_prompt_cpu (RAM, warm-slot, disk-cache bypass, slot-0 affinity & zero pollution)\n");
    return 0;
}
