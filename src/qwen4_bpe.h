#pragma once
/*
 * Self-contained, zero-dependency C++17 Qwen4 Tiktoken BPE Tokenizer,
 * Qwen4 Chat Protocol Encoder, and Streaming UTF-8 / <think> Decoder.
 *
 * Matches HF models/Qwen4-35B-A3B:
 *   - tiktoken.model (248,044 BPE ranks)
 *   - tokenizer_config.json (276 special/reserved slots -> 248,320 vocab)
 *   - tokenization_qwen4.py + encoding_qwen4.py chat protocol
 */

#include <stdint.h>
#include <stddef.h>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>

namespace sparkles {

struct ChatMessage {
    std::string role;              /* "system", "developer", "user", "assistant" */
    std::string content;
    std::string reasoning_content; /* Optional historical reasoning */
    bool        has_reasoning = false;
};

struct ChatTemplateOptions {
    bool        add_generation_prompt = true;
    int         enable_thinking       = -1;   /* -1 = unset (default), 0 = false, 1 = true */
    std::string reasoning_effort;             /* "", "xhigh", "high", "low", "off" */
    bool        preserve_thinking     = true;
};

struct ProtocolBoundary {
    uint32_t key_byte_offset = 0u; /* Exact offset in rendered_bytes / visible_bytes */
    uint32_t token_offset    = 0u; /* Exact offset in token_ids (preserves per-segment allow_special!) */
};

struct RenderedChat {
    std::vector<int32_t>          token_ids;
    std::string                   rendered_bytes;            /* Canonical P/D-framed structural key (exact) */
    std::string                   visible_bytes;             /* Canonical P/D-framed visible key (<think>-aware) */
    std::string                   visible_prefix_before_gen; /* Canonical visible key up to "<|im_start|>assistant\n" */
    std::vector<uint32_t>         turn_token_offsets;        /* Exact token offsets at turn boundaries */
    std::vector<uint32_t>         turn_byte_offsets;         /* Exact rendered_bytes offsets at turn boundaries */
    std::vector<uint32_t>         turn_vis_offsets;          /* Exact visible_bytes offsets at turn boundaries */
    std::vector<ProtocolBoundary> rendered_boundaries;       /* Safe protocol boundaries in rendered_bytes */
    std::vector<ProtocolBoundary> visible_boundaries;        /* Safe protocol boundaries in visible_bytes */
    bool                          thinking_prefilled_open = true; /* True if prompt ends with "<think>" (no "</think>") */
    bool                          truncated_by_limit      = false;
};

class Qwen4Tokenizer {
public:
    Qwen4Tokenizer() = default;

    /* Load tiktoken.model + tokenizer_config.json from tokenizer_dir */
    bool load(const std::string& tokenizer_dir);
    bool is_loaded() const { return loaded_; }

    uint32_t vocab_size() const { return (uint32_t)decoder_.size(); }
    int32_t  eos_id() const { return eos_id_; }
    int32_t  pad_id() const { return pad_id_; }
    int32_t  im_start_id() const { return im_start_id_; }
    int32_t  im_end_id() const { return im_end_id_; }
    int32_t  think_open_id() const { return think_open_id_; }
    int32_t  think_close_id() const { return think_close_id_; }

    /* Encode UTF-8 text to token IDs.
     * allow_special == false matches tiktoken disallowed_special=() (anti-injection for data).
     * allow_special == true  matches tiktoken allowed_special="all" (protocol scaffolding). */
    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const;

    /* Bounded encode: appends into out, returning false immediately if out.size() exceeds max_tokens. */
    bool encode_bounded(std::string_view text, bool allow_special, size_t max_tokens,
                        std::vector<int32_t>& out) const;

    /* Decode token ID(s) back to raw UTF-8 bytes */
    std::string decode_token_bytes(int32_t token_id) const;
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = false) const;
    bool        is_special_token(int32_t token_id) const;

    /* Render & tokenize OpenAI chat messages following exact Qwen4ChatEncoder protocol.
     * If max_tokens > 0 and token count exceeds max_tokens, stops early with truncated_by_limit=true. */
    RenderedChat apply_chat_template(const std::vector<ChatMessage>& messages,
                                     const ChatTemplateOptions& opts = ChatTemplateOptions{},
                                     size_t max_tokens = 0u) const;

    /* Build canonical visible transcript key for a completed assistant turn (strips <think>...</think>,
     * trims outer whitespace matching Qwen4ChatEncoder, stops strictly before <|im_end|>). */
    std::string build_completed_turn_visible_key(const std::string& visible_prefix_before_gen,
                                                 const std::vector<int32_t>& generated_tokens,
                                                 bool thinking_prefilled_open) const;

private:
    bool encode_ordinary_bounded(std::string_view text, size_t max_tokens, std::vector<int32_t>& out) const;
    void bpe_merge_piece(std::string_view piece, std::vector<int32_t>& out) const;
    int32_t lookup_piece(std::string_view sv) const;

    bool loaded_ = false;
    uint32_t num_base_tokens_ = 0u;
    int32_t eos_id_         = 248046;
    int32_t pad_id_         = 248044;
    int32_t im_start_id_    = 248045;
    int32_t im_end_id_      = 248046;
    int32_t think_open_id_  = 248068;
    int32_t think_close_id_ = 248069;

    /* Compact flat hash table for zero-alloc O(1) string_view BPE lookup in C++17 */
    std::vector<uint8_t>  vocab_arena_;
    struct HashSlot {
        uint64_t hash   = 0ull;
        uint32_t offset = 0u;
        uint16_t len    = 0u;
        int32_t  id     = -1;
    };
    std::vector<HashSlot> hash_table_;
    uint32_t              hash_mask_ = 0u;
    std::vector<std::string> decoder_;

    struct SpecialEntry {
        std::string text;
        int32_t     id = 0;
    };
    std::vector<SpecialEntry> specials_by_first_[256];
};

/* Streaming UTF-8 + <think>...</think> + Stop-Sequence processor for OpenAI SSE & non-streaming */
class StreamTextDecoder {
public:
    StreamTextDecoder(const Qwen4Tokenizer* tok,
                      bool start_in_think,
                      std::vector<std::string> stop_seqs,
                      bool skip_special_in_text = true,
                      bool split_think = true);

    struct Delta {
        std::string reasoning;
        std::string content;
        bool        hit_stop = false;
    };

    /* Push one generated token ID; emits strictly valid UTF-8 deltas (holding back incomplete
     * multi-byte UTF-8 tails and up to max_stop_len-1 chars to guarantee stop sequences never leak). */
    Delta push_token(int32_t token_id);

    /* Flush any buffered text at end of generation (replaces incomplete UTF-8 tails with U+FFFD). */
    Delta finish();

private:
    const Qwen4Tokenizer*    tok_ = nullptr;
    bool                     in_think_ = false;
    bool                     skip_special_ = true;
    bool                     split_think_ = true;
    std::vector<std::string> stop_seqs_;
    size_t                   max_stop_len_ = 0;

    std::string              utf8_buf_;
    std::string              pending_reasoning_;
    std::string              pending_content_;

    static std::string extract_valid_utf8(std::string& buf, bool flush_all);
    bool check_and_flush_buffer(std::string& buf, std::string& out, bool flush_all);
};

} /* namespace sparkles */
