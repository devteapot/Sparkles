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
#include <unordered_set>

namespace sparkles {

struct ChatToolCall {
    std::string id;
    std::string name;
    std::vector<std::pair<std::string, std::string>> arguments; /* ordered (key, rendered_text) */
    std::string raw_xml_override; /* Optional verified raw XML body from replay cache */
};

struct ChatMessage {
    std::string role;              /* "system", "developer", "user", "assistant", "tool" */
    std::string content;
    std::string reasoning_content; /* Optional historical reasoning */
    bool        has_reasoning = false;
    std::vector<ChatToolCall> tool_calls;
    std::string               tool_call_id;
};

struct ChatTemplateOptions {
    bool        add_generation_prompt = true;
    int         enable_thinking       = -1;   /* -1 = unset (default), 0 = false, 1 = true */
    std::string reasoning_effort;             /* "", "xhigh", "high", "low", "off" */
    bool        preserve_thinking     = true;
    std::vector<std::string> tools_json;      /* Normalized tool specs serialized as JSON */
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
    int32_t  tool_call_open_id() const { return tool_call_open_id_; }
    int32_t  tool_call_close_id() const { return tool_call_close_id_; }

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
    int32_t think_open_id_      = 248068;
    int32_t think_close_id_     = 248069;
    int32_t tool_call_open_id_  = 248058;
    int32_t tool_call_close_id_ = 248059;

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

/* Map: function_name -> (parameter_name -> JSON Schema type string: "string", "integer", etc.) */
using ToolParamSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct ToolCallDelta {
    uint32_t    index = 0u;
    std::string id;              /* Non-empty only on opening delta */
    std::string name;            /* Non-empty only on opening delta */
    std::string arguments_delta; /* Incremental JSON fragment */
    bool        is_open = false; /* True on opening chunk */
};

struct CompletedToolCall {
    uint32_t    index = 0u;
    std::string id;
    std::string name;
    std::string arguments_json;
    std::string raw_xml_body;    /* Exact body after leading '\n' inside <tool_call>...</tool_call> */
};

enum class ToolChoiceMode {
    NONE = 0,
    AUTO,
    REQUIRED,
    NAMED
};

struct ToolPolicy {
    ToolChoiceMode                  mode = ToolChoiceMode::NONE;
    std::unordered_set<std::string> allowed_names;
    std::string                     required_name;
};

/* Streaming UTF-8 + <think>...</think> + Qwen4 <tool_call> Partial JSON + Stop-Sequence processor */
class StreamTextDecoder {
public:
    StreamTextDecoder(const Qwen4Tokenizer* tok,
                      bool start_in_think,
                      std::vector<std::string> stop_seqs,
                      bool skip_special_in_text = true,
                      bool split_think = true,
                      bool parse_tool_calls = false,
                      ToolParamSchemaMap tool_param_types = {},
                      uint64_t call_id_seed = 0ull,
                      ToolPolicy tool_policy = {});

    struct Delta {
        std::string                reasoning;
        std::string                content;
        std::vector<ToolCallDelta> tool_call_deltas;
        bool                       hit_stop = false;
    };

    /* Push one generated token ID; emits strictly valid UTF-8 deltas and incremental JSON tool-call deltas. */
    Delta push_token(int32_t token_id);

    /* Flush any buffered text at end of generation (replaces incomplete UTF-8 tails with U+FFFD). */
    Delta finish();

    bool has_tool_calls() const { return !completed_calls_.empty(); }
    bool has_tool_error() const { return !tc_error_.empty(); }
    const std::string& tool_error() const { return tc_error_; }
    const std::vector<CompletedToolCall>& completed_tool_calls() const { return completed_calls_; }

private:
    enum TcState {
        TC_OUTSIDE = 0,
        TC_WAIT_FUNC,
        TC_WAIT_PARAM,
        TC_STREAM_STRING_VAL,
        TC_BUFFER_TYPED_VAL,
        TC_WAIT_CLOSE
    };

    const Qwen4Tokenizer*    tok_ = nullptr;
    bool                     in_think_ = false;
    bool                     skip_special_ = true;
    bool                     split_think_ = true;
    bool                     parse_tool_calls_ = false;
    ToolParamSchemaMap       tool_param_types_;
    uint64_t                 call_id_seed_ = 0ull;
    ToolPolicy               tool_policy_;
    std::vector<std::string> stop_seqs_;
    size_t                   max_stop_len_ = 0;

    std::string              utf8_buf_;
    std::string              pending_reasoning_;
    std::string              pending_content_;

    TcState                  tc_state_ = TC_OUTSIDE;
    uint32_t                 tc_next_index_ = 0u;
    uint32_t                 tc_cur_index_ = 0u;
    std::string              tc_cur_id_;
    std::string              tc_cur_name_;
    std::string              tc_cur_key_;
    std::string              tc_cur_param_type_;
    uint32_t                 tc_param_count_ = 0u;
    bool                     tc_opened_ = false;
    bool                     tc_closed_ = false;
    bool                     tc_param_at_start_ = false;
    std::string              tc_buf_;
    std::string              tc_raw_body_;
    std::string              tc_cur_args_json_;
    std::string              tc_error_;
    std::vector<CompletedToolCall> completed_calls_;

    static std::string extract_valid_utf8(std::string& buf, bool flush_all);
    bool check_and_flush_buffer(std::string& buf, std::string& out, bool flush_all);
    void advance_tool_parser(Delta& d, bool closing_tag);
    std::string lookup_param_type(const std::string& fn, const std::string& key) const;
    static std::string decode_typed_param_json(const std::string& raw, const std::string& schema_type);
};

} /* namespace sparkles */
