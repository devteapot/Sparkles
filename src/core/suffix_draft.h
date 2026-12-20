#pragma once
/*
 * Zero-VRAM CPU SuffixIndex n-gram speculative drafter (model-agnostic core).
 * Modeled directly on seppia's Tier-1 rolling 3-gram hash chain + majority-vote
 * continuation across up to 16 longest-match ties (< 0.02 ms/lookup, 0 GPU bytes).
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sparkles {

struct SuffixMatch {
    static constexpr int MAX_TOKENS = 23;
    int32_t tokens[MAX_TOKENS] = {};
    int count = 0;
    int match_len = 0;
};

class SuffixIndex {
public:
    static constexpr int MAX_MATCH = 64;
    static constexpr int BUCKETS   = 65536;
    static constexpr int MAX_PROBE = 64;
    static constexpr int MAX_TIES  = 16;
    static constexpr int DEFAULT_CAP = 524288;

    explicit SuffixIndex(int cap_tokens = DEFAULT_CAP)
        : cap_tokens_(std::max(cap_tokens, 64)),
          head_(static_cast<size_t>(BUCKETS), -1),
          head_gen_(static_cast<size_t>(BUCKETS), 0u) {}

    void reset() noexcept {
        hist_.clear();
        prev_.clear();
        origin_pos_ = 0;
        bump_gen();
    }

    void append(int start_pos, const int32_t* tokens, size_t n) {
        if (n == 0 || tokens == nullptr) return;
        if (hist_.empty()) {
            origin_pos_ = start_pos;
        }
        const int rel = start_pos - origin_pos_;
        if (rel < 0 || rel > static_cast<int>(hist_.size())) {
            hist_.clear();
            prev_.clear();
            origin_pos_ = start_pos;
            bump_gen();
        } else if (rel < static_cast<int>(hist_.size())) {
            hist_.resize(static_cast<size_t>(rel));
            rebuild_index();
        }

        const size_t old_n = hist_.size();
        hist_.reserve(old_n + n);
        prev_.reserve(old_n + n);
        for (size_t i = 0; i < n; ++i) {
            const int idx = static_cast<int>(hist_.size());
            hist_.push_back(tokens[i]);
            prev_.push_back(-1);
            index_pos(idx);
        }

        if (static_cast<int>(hist_.size()) > cap_tokens_) {
            const int keep = cap_tokens_ / 2;
            const int drop = static_cast<int>(hist_.size()) - keep;
            hist_.erase(hist_.begin(), hist_.begin() + drop);
            origin_pos_ += drop;
            rebuild_index();
        }
    }

    void append_one(int pos, int32_t tok) {
        append(pos, &tok, 1u);
    }

    SuffixMatch lookup(int max_tokens = SuffixMatch::MAX_TOKENS) const noexcept {
        SuffixMatch empty{};
        if (hist_.size() < 4u || max_tokens <= 0) return empty;

        const size_t qlen = hist_.size();
        const int32_t t0 = hist_[qlen - 1u];
        const int32_t t1 = hist_[qlen - 2u];
        const int32_t t2 = hist_[qlen - 3u];
        const uint32_t h = hash3(t2, t1, t0) & static_cast<uint32_t>(BUCKETS - 1);
        if (head_gen_[h] != gen_) return empty;

        const int max_p = static_cast<int>(hist_.size()) - 2;
        if (max_p < 2) return empty;

        std::array<size_t, MAX_TIES> ties{};
        int n_ties = 0;
        int best_ml = 0;
        int probed = 0;

        for (int p = head_[h]; p >= 2 && probed < MAX_PROBE;
             p = prev_[static_cast<size_t>(p)], ++probed) {
            if (p > max_p) continue;
            if (hist_[static_cast<size_t>(p)] != t0 ||
                hist_[static_cast<size_t>(p - 1)] != t1 ||
                hist_[static_cast<size_t>(p - 2)] != t2) {
                continue;
            }
            const int max_back = std::min({MAX_MATCH, p + 1, static_cast<int>(qlen)});
            int ml = 3;
            while (ml < max_back &&
                   hist_[static_cast<size_t>(p - ml)] ==
                       hist_[qlen - 1u - static_cast<size_t>(ml)]) {
                ++ml;
            }
            if (ml > best_ml) {
                best_ml = ml;
                ties[0] = static_cast<size_t>(p);
                n_ties = 1;
            } else if (ml == best_ml && n_ties < MAX_TIES) {
                ties[static_cast<size_t>(n_ties++)] = static_cast<size_t>(p);
            }
        }
        if (best_ml < 3 || n_ties == 0) return empty;
        return pick_continuation(ties, n_ties, best_ml, max_tokens);
    }

    /* Lightweight probe: returns true iff the current history tail has a confident suffix hit
     * matching either the standard (min_count, min_match_len) gate or extended burst gate. */
    bool has_confident_match(int max_tokens, int min_count, int min_match_len,
                             bool allow_ext_burst = true, int ext_count = 8, int ext_match_len = 10) const noexcept {
        if (max_tokens <= 0) return false;
        const SuffixMatch sm = lookup(max_tokens);
        if (allow_ext_burst && sm.count >= ext_count && sm.match_len >= ext_match_len) return true;
        return (sm.count >= min_count && sm.match_len >= min_match_len);
    }

    size_t size() const noexcept { return hist_.size(); }

private:
    static constexpr uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b185ebca87ull;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xc2b2ae3d27d4eb4full;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667b19e3779f9ull;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        return static_cast<uint32_t>(x);
    }

    void bump_gen() noexcept {
        ++gen_;
        if (gen_ == 0u) {
            std::fill(head_gen_.begin(), head_gen_.end(), 0u);
            gen_ = 1u;
        }
    }

    void index_pos(int idx) noexcept {
        if (idx < 2) return;
        const uint32_t h =
            hash3(hist_[static_cast<size_t>(idx - 2)],
                  hist_[static_cast<size_t>(idx - 1)],
                  hist_[static_cast<size_t>(idx)]) &
            static_cast<uint32_t>(BUCKETS - 1);
        prev_[static_cast<size_t>(idx)] = (head_gen_[h] == gen_) ? head_[h] : -1;
        head_[h] = idx;
        head_gen_[h] = gen_;
    }

    void rebuild_index() noexcept {
        bump_gen();
        prev_.assign(hist_.size(), -1);
        const int n = static_cast<int>(hist_.size());
        for (int i = 2; i < n; ++i) index_pos(i);
    }

    SuffixMatch pick_continuation(const std::array<size_t, MAX_TIES>& ties, int n_ties,
                                  int best_ml, int max_tokens) const noexcept {
        SuffixMatch out{};
        if (n_ties <= 0 || max_tokens <= 0) return out;
        const int cap = std::min(max_tokens, SuffixMatch::MAX_TOKENS);
        out.match_len = best_ml;

        const size_t limit_n = hist_.size();
        std::array<size_t, MAX_TIES> active = ties;
        int n_active = n_ties;
        for (int k = 0; k < cap && n_active > 0; ++k) {
            std::array<int32_t, MAX_TIES> vals{};
            std::array<int, MAX_TIES> freqs{};
            int uniq = 0;
            for (int i = 0; i < n_active; ++i) {
                const size_t at = active[static_cast<size_t>(i)] + 1u + static_cast<size_t>(k);
                if (at >= limit_n) continue;
                const int32_t tok = hist_[at];
                if (tok < 0) continue;
                int found = -1;
                for (int u = 0; u < uniq; ++u) {
                    if (vals[static_cast<size_t>(u)] == tok) {
                        found = u;
                        break;
                    }
                }
                if (found >= 0) {
                    ++freqs[static_cast<size_t>(found)];
                } else {
                    vals[static_cast<size_t>(uniq)] = tok;
                    freqs[static_cast<size_t>(uniq)] = 1;
                    ++uniq;
                }
            }
            if (uniq == 0) break;
            int best_u = 0;
            for (int u = 1; u < uniq; ++u) {
                if (freqs[static_cast<size_t>(u)] > freqs[static_cast<size_t>(best_u)]) {
                    best_u = u;
                }
            }
            const int32_t pick = vals[static_cast<size_t>(best_u)];
            out.tokens[k] = pick;
            out.count = k + 1;

            int next_active = 0;
            for (int i = 0; i < n_active; ++i) {
                const size_t p = active[static_cast<size_t>(i)];
                const size_t at = p + 1u + static_cast<size_t>(k);
                if (at < limit_n && hist_[at] == pick) {
                    active[static_cast<size_t>(next_active++)] = p;
                }
            }
            n_active = next_active;
        }
        return out;
    }

    int cap_tokens_ = DEFAULT_CAP;
    int origin_pos_ = 0;
    uint32_t gen_ = 1u;
    std::vector<int32_t> hist_;
    std::vector<int32_t> prev_;
    std::vector<int32_t> head_;
    std::vector<uint32_t> head_gen_;
};

} /* namespace sparkles */

namespace qwen4 {
using sparkles::SuffixMatch;
using sparkles::SuffixIndex;
} /* namespace qwen4 */
