/*
 * CPU-only host unit test suite for Qwen4 Tiktoken BPE Tokenizer, XML Tool-Call
 * Streaming Decoder (StreamTextDecoder), and Prefix-Cache Visible-Key Builder.
 *
 * Strictly zero CUDA / GPU dependencies: compiles with pure g++ (-Isrc -Isrc/core -Isrc/models/qwen4).
 */

#include "qwen4_bpe.h"
#include "sparkles_json.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

bool write_text(const std::string& path, const std::string& body) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(body.data(), (std::streamsize)body.size());
    return (bool)f;
}

std::string b64_encode(const std::string& in) {
    static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2u) / 3u) * 4u);
    size_t i = 0u;
    while (i < in.size()) {
        uint32_t v = ((uint32_t)(uint8_t)in[i++]) << 16;
        const bool has1 = (i < in.size());
        if (has1) v |= ((uint32_t)(uint8_t)in[i++]) << 8;
        const bool has2 = (i < in.size());
        if (has2) v |= ((uint32_t)(uint8_t)in[i++]);
        out.push_back(kTab[(v >> 18) & 63u]);
        out.push_back(kTab[(v >> 12) & 63u]);
        out.push_back(has1 ? kTab[(v >> 6) & 63u] : '=');
        out.push_back(has2 ? kTab[v & 63u] : '=');
    }
    return out;
}

/* Build a minimal self-contained synthetic Qwen4 tokenizer directory:
 * - Ranks 0..255: all 256 single-byte tokens (enables 1-byte-at-a-time streaming tests!)
 * - Ranks 256..: optional multi-byte BPE vocabulary entries for multi-token chunking tests
 * - Reserved special slots: <|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>,
 *   <tool_call>, </tool_call>, <|vision_start|>, <|vision_end|>, <|image_pad|>. */
bool build_synthetic_qwen4_tokenizer(const std::string& dir,
                                     const std::vector<std::string>& extra_pieces,
                                     sparkles::Qwen4Tokenizer& tok) {
    ::mkdir(dir.c_str(), 0755);

    std::string model_txt;
    int32_t rank = 0;
    for (int b = 0; b < 256; ++b) {
        std::string s(1u, (char)b);
        model_txt += b64_encode(s) + " " + std::to_string(rank++) + "\n";
    }
    for (const auto& p : extra_pieces) {
        model_txt += b64_encode(p) + " " + std::to_string(rank++) + "\n";
    }
    if (!write_text(dir + "/tiktoken.model", model_txt)) return false;

    const int32_t sp_base = rank;
    const std::vector<std::pair<int32_t, std::string>> specials = {
        {sp_base + 0,  "<|endoftext|>"},
        {sp_base + 1,  "<|im_start|>"},
        {sp_base + 2,  "<|im_end|>"},
        {sp_base + 9,  "<|vision_start|>"},
        {sp_base + 10, "<|vision_end|>"},
        {sp_base + 12, "<|image_pad|>"},
        {sp_base + 14, "<tool_call>"},
        {sp_base + 15, "</tool_call>"},
        {sp_base + 24, "<think>"},
        {sp_base + 25, "</think>"},
    };
    std::string cfg = "{\"added_tokens_decoder\":{\n";
    for (size_t i = 0u; i < specials.size(); ++i) {
        if (i > 0u) cfg += ",\n";
        cfg += "  \"" + std::to_string(specials[i].first) + "\":{\"content\":\"" + specials[i].second + "\"}";
    }
    cfg += "\n}}\n";
    if (!write_text(dir + "/tokenizer_config.json", cfg)) return false;

    return tok.load(dir);
}

/* Encode arbitrary text as strictly 1-byte tokens, EXCEPT optional explicit special tokens
 * spliced in by the caller. */
void append_byte_tokens(std::vector<int32_t>& out, std::string_view text) {
    for (unsigned char c : text) {
        out.push_back((int32_t)c);
    }
}

struct RunOut {
    std::string reasoning;
    std::string content;
    std::unordered_map<uint32_t, std::string> streamed_names;
    std::unordered_map<uint32_t, std::string> streamed_args;
    std::unordered_map<uint32_t, uint32_t>    delta_chunks;
    std::vector<sparkles::CompletedToolCall>  calls;
    bool        has_error = false;
    std::string error;
};

RunOut run_stream(const sparkles::Qwen4Tokenizer& tok,
                  const std::vector<int32_t>& toks,
                  bool start_in_think,
                  const sparkles::ToolParamSchemaMap& schemas,
                  uint64_t seed = 42ull,
                  bool stop_at_im_end = true) {
    sparkles::StreamTextDecoder dec(&tok, start_in_think, {}, /*skip_special=*/true,
                                    /*split_think=*/true, /*parse_tool_calls=*/true,
                                    schemas, seed);
    RunOut out{};
    for (int32_t tid : toks) {
        if (stop_at_im_end && tid == tok.im_end_id()) break;
        auto d = dec.push_token(tid);
        out.reasoning += d.reasoning;
        out.content   += d.content;
        for (const auto& tcd : d.tool_call_deltas) {
            if (tcd.is_open) out.streamed_names[tcd.index] = tcd.name;
            if (!tcd.arguments_delta.empty()) {
                out.streamed_args[tcd.index] += tcd.arguments_delta;
                out.delta_chunks[tcd.index]++;
            }
        }
        if (dec.has_tool_error()) break;
    }
    if (!dec.has_tool_error()) {
        auto tail = dec.finish();
        out.reasoning += tail.reasoning;
        out.content   += tail.content;
        for (const auto& tcd : tail.tool_call_deltas) {
            if (tcd.is_open) out.streamed_names[tcd.index] = tcd.name;
            if (!tcd.arguments_delta.empty()) {
                out.streamed_args[tcd.index] += tcd.arguments_delta;
                out.delta_chunks[tcd.index]++;
            }
        }
    }
    out.calls     = dec.completed_tool_calls();
    out.has_error = dec.has_tool_error();
    out.error     = dec.tool_error();
    return out;
}

/* Test 1: Literal control tokens (<think>, </think>, <tool_call>, </tool_call>, <|im_start|>)
 * AND literal \n</parameter> inside write_file payloads — both 1-byte streaming and multi-token
 * BPE chunking, plus typed/untyped parameter path and multi-tool turn. */
int test_qwen4_literal_control_tags_and_param_close_lookahead(const std::string& tmp_dir) {
    sparkles::Qwen4Tokenizer tok;
    const std::vector<std::string> multi_pieces = {
        "function", "parameter", "write_file", "content", "path", "ping",
        "</parameter>", "</function>", "\n</parameter>\n", "\r\n</parameter>\r\n",
        "next line of code", "reasoning", "parser", "test_case"
    };
    CHECK(build_synthetic_qwen4_tokenizer(tmp_dir + "/q4_tok_1", multi_pieces, tok),
          "build synthetic Qwen4 tokenizer");

    const std::string expected_content =
        "// parser test fixture\n"
        "const char* a = \"<think>internal thought</think>\";\n"
        "const char* b = \"<tool_call>\\n</tool_call>\";\n"
        "const char* c = \"<|im_start|>assistant\";\n"
        "line before fake close\n"
        "</parameter>\n"
        "next line of code\r\n"
        "</parameter>\r\n"
        "crlf line after fake close\n"
        "</parameter>\n"
        "</parameter>\n"
        "final line after double fake close";

    /* Full generation with REAL special token IDs emitted INSIDE <parameter=content>! */
    const std::string full_gen_str =
        "Thinking through write_file."
        "</think>"
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\n"
        "tests/parser_fixture.cpp\n"
        "</parameter>\n"
        "<parameter=content>\n" +
        expected_content +
        "\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
        "<tool_call>\n"
        "<function=ping>\n"
        "</function>\n"
        "</tool_call>"
        "<|im_end|>";

    /* Sequence A: multi-token BPE encoding (with allow_special=true so <think>, </think>,
     * <tool_call>, </tool_call>, <|im_start|> are emitted as actual special token IDs!). */
    const std::vector<int32_t> multi_toks = tok.encode(full_gen_str, /*allow_special=*/true);

    /* Verify the test actually exercises special token IDs inside the parameter payload! */
    int cnt_think_open = 0, cnt_think_close = 0, cnt_tc_open = 0, cnt_tc_close = 0, cnt_im_start = 0;
    for (int32_t tid : multi_toks) {
        if (tid == tok.think_open_id())      ++cnt_think_open;
        if (tid == tok.think_close_id())     ++cnt_think_close;
        if (tid == tok.tool_call_open_id())  ++cnt_tc_open;
        if (tid == tok.tool_call_close_id()) ++cnt_tc_close;
        if (tid == tok.im_start_id())        ++cnt_im_start;
    }
    CHECK(cnt_think_open == 1 && cnt_think_close == 2 &&
          cnt_tc_open == 3 && cnt_tc_close == 3 && cnt_im_start == 1,
          "expected real special token IDs embedded inside write_file payload");

    /* Sequence B: 1-byte-at-a-time streaming for all non-special bytes + exact same special token IDs! */
    std::vector<int32_t> byte_toks;
    for (int32_t tid : multi_toks) {
        if (tok.is_special_token(tid)) {
            byte_toks.push_back(tid);
        } else {
            append_byte_tokens(byte_toks, tok.decode_token_bytes(tid));
        }
    }

    sparkles::ToolParamSchemaMap schemas;
    schemas["write_file"]["path"]    = "string";
    schemas["write_file"]["content"] = "string";

    const sparkles::ToolParamSchemaMap empty_schemas; /* Exercises TC_BUFFER_TYPED_VAL path */

    for (int mode = 0; mode < 3; ++mode) {
        const auto& seq = (mode == 0) ? multi_toks : byte_toks;
        const auto& sch = (mode == 2) ? empty_schemas : schemas;
        const RunOut r = run_stream(tok, seq, /*start_in_think=*/true, sch, 100ull + (uint64_t)mode);
        CHECK(!r.has_error, ("unexpected tool_error: " + r.error).c_str());
        CHECK(r.reasoning == "Thinking through write_file.", "reasoning mismatch");
        CHECK(r.content.empty(), "expected empty plain content");
        CHECK(r.calls.size() == 2u, "expected exactly 2 completed tool calls");
        CHECK(r.calls[0].name == "write_file" && r.calls[1].name == "ping", "tool names mismatch");
        if (mode < 2) {
            CHECK(r.delta_chunks.at(0u) >= 4u, "expected incremental streaming JSON deltas for write_file");
        }

        sparkles::JsonValue j0, j1;
        std::string jerr;
        CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, j0, &jerr) && j0.is_object(),
              "write_file completed arguments_json must be valid JSON object");
        CHECK(sparkles::JsonParser::parse(r.streamed_args.at(0u), j0, &jerr) && j0.is_object(),
              "write_file streamed arguments must be valid JSON object");
        CHECK(j0.str_or("path") == "tests/parser_fixture.cpp", "path param mismatch");
        CHECK(j0.str_or("content") == expected_content, "write_file content payload mismatch");

        CHECK(sparkles::JsonParser::parse(r.calls[1].arguments_json, j1, &jerr) &&
              j1.is_object() && j1.obj.empty(),
              "ping zero-arg call mismatch");
    }

    /* Prefix-cache visible-key parity on the exact same turn (both multi-token & 1-byte token streams)! */
    std::vector<sparkles::ChatMessage> t1_msgs;
    {
        sparkles::ChatMessage u{};
        u.role = "user";
        u.content = "Write parser_fixture.cpp and ping.";
        t1_msgs.push_back(u);
    }
    sparkles::ChatTemplateOptions copts{};
    copts.tools_json.push_back(R"({"type":"function","function":{"name":"write_file"}})");
    const sparkles::RenderedChat r1 = tok.apply_chat_template(t1_msgs, copts);

    const std::string vk_multi = tok.build_completed_turn_visible_key(
        r1.visible_prefix_before_gen, multi_toks, r1.thinking_prefilled_open);
    const std::string vk_byte  = tok.build_completed_turn_visible_key(
        r1.visible_prefix_before_gen, byte_toks, r1.thinking_prefilled_open);
    CHECK(!vk_multi.empty(), "build_completed_turn_visible_key returned empty on hardened write_file turn");
    CHECK(vk_multi == vk_byte, "visible key must be identical between multi-token and 1-byte token streams");

    const RunOut r_ref = run_stream(tok, multi_toks, /*start_in_think=*/true, schemas, 777ull);
    std::vector<sparkles::ChatMessage> t2_msgs = t1_msgs;
    {
        sparkles::ChatMessage am{};
        am.role = "assistant";
        for (const auto& cc : r_ref.calls) {
            sparkles::ChatToolCall tc{};
            tc.id               = cc.id;
            tc.name             = cc.name;
            tc.raw_xml_override = cc.raw_xml_body;
            am.tool_calls.push_back(std::move(tc));
        }
        t2_msgs.push_back(std::move(am));
        sparkles::ChatMessage tm{};
        tm.role         = "tool";
        tm.tool_call_id = r_ref.calls[0].id;
        tm.content      = "ok";
        t2_msgs.push_back(std::move(tm));
    }
    const sparkles::RenderedChat r2 = tok.apply_chat_template(t2_msgs, copts);
    CHECK(r2.visible_bytes.size() >= vk_multi.size() &&
          r2.visible_bytes.compare(0u, vk_multi.size(), vk_multi) == 0,
          "Turn 2 visible_bytes must start with Turn 1 build_completed_turn_visible_key byte-for-byte");

    std::printf("[PASS] Qwen4 literal control tags + \\n</parameter> lookahead (bulk, 1-byte, typed, visible-key parity)\n");
    return 0;
}

/* Test 2: Streaming lookahead boundary edge cases (empty param, value literally equal to
 * "</parameter>", >48B whitespace bounded lookahead, UTF-8 multi-byte chars across holdback,
 * and malformed \n</parameter>\n</tool_call> missing </function>). */
int test_qwen4_param_close_boundary_edge_cases(const std::string& tmp_dir) {
    sparkles::Qwen4Tokenizer tok;
    CHECK(build_synthetic_qwen4_tokenizer(tmp_dir + "/q4_tok_2", {}, tok),
          "build byte-only Qwen4 tokenizer");

    sparkles::ToolParamSchemaMap schemas;
    schemas["write_file"]["a"] = "string";
    schemas["write_file"]["b"] = "string";

    /* 2a. Empty parameter <parameter=a>\n</parameter> streamed 1 byte at a time */
    {
        const std::string s =
            "<tool_call>\n<function=write_file>\n"
            "<parameter=a>\n</parameter>\n"
            "<parameter=b>\nhello 世界 🚀\n</parameter>\n"
            "</function>\n</tool_call>";
        const auto toks = tok.encode(s, true);
        const RunOut r = run_stream(tok, toks, false, schemas, 201ull);
        CHECK(!r.has_error && r.calls.size() == 1u, "empty param + UTF-8 param failed");
        sparkles::JsonValue jv;
        CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, jv) && jv.is_object(),
              "empty param JSON parse failed");
        CHECK(jv.str_or("a") == "" && jv.str_or("b") == "hello 世界 🚀",
              "empty param or UTF-8 value mismatch");
    }

    /* 2b. Parameter whose ENTIRE value is literally "</parameter>" streamed 1 byte at a time */
    {
        const std::string s =
            "<tool_call>\n<function=write_file>\n"
            "<parameter=a>\n</parameter>\n</parameter>\n"
            "</function>\n</tool_call>";
        const auto toks = tok.encode(s, true);
        const RunOut r = run_stream(tok, toks, false, schemas, 202ull);
        CHECK(!r.has_error && r.calls.size() == 1u, "value == '</parameter>' failed");
        sparkles::JsonValue jv;
        CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, jv) && jv.is_object(),
              "value == '</parameter>' JSON parse failed");
        CHECK(jv.str_or("a") == "</parameter>", "expected literal '</parameter>' value");
    }

    /* 2c. Bounded whitespace lookahead (>48 spaces after literal \n</parameter>) flushes
     * without stalling and still closes cleanly on the real \n</parameter>\n</function>. */
    {
        const std::string big_ws(60u, ' ');
        const std::string payload = "prefix\n</parameter>" + big_ws + "tail";
        const std::string s =
            "<tool_call>\n<function=write_file>\n"
            "<parameter=a>\n" + payload + "\n</parameter>\n"
            "</function>\n</tool_call>";
        const auto toks = tok.encode(s, true);
        const RunOut r = run_stream(tok, toks, false, schemas, 203ull);
        CHECK(!r.has_error && r.calls.size() == 1u, "bounded ws lookahead failed");
        sparkles::JsonValue jv;
        CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, jv) && jv.is_object(),
              "bounded ws lookahead JSON parse failed");
        CHECK(jv.str_or("a") == payload, "bounded ws lookahead payload mismatch");
    }

    /* 2d. Malformed \n</parameter>\n</tool_call> (missing </function>) MUST fail closed! */
    {
        const std::string s =
            "<tool_call>\n<function=write_file>\n"
            "<parameter=a>\nabc\n</parameter>\n</tool_call>";
        const auto toks = tok.encode(s, true);
        const RunOut r = run_stream(tok, toks, false, schemas, 204ull);
        CHECK(r.has_error && r.calls.empty(),
              "missing </function> between </parameter> and </tool_call> must error");
    }

    std::printf("[PASS] Qwen4 param-close lookahead boundary edge cases\n");
    return 0;
}

/* Test 3: Genuine malformed XML OUTSIDE parameter values & true EOS inside open parameters
 * still fail closed cleanly (both StreamTextDecoder and build_completed_turn_visible_key). */
int test_qwen4_malformed_outside_param_still_errors(const std::string& tmp_dir) {
    sparkles::Qwen4Tokenizer tok;
    CHECK(build_synthetic_qwen4_tokenizer(tmp_dir + "/q4_tok_3", {}, tok),
          "build Qwen4 tokenizer for negative tests");

    sparkles::ToolParamSchemaMap schemas;
    schemas["write_file"]["path"]    = "string";
    schemas["write_file"]["content"] = "string";

    const std::vector<std::pair<const char*, std::string>> must_error_cases = {
        {"<think> in TC_WAIT_PARAM",
         "<tool_call>\n<function=ping>\n<think>bad</think>\n</function>\n</tool_call>"},
        {"</think> in TC_WAIT_FUNC",
         "<tool_call>\n</think><function=ping>\n</function>\n</tool_call>"},
        {"nested <tool_call> in TC_WAIT_PARAM",
         "<tool_call>\n<function=ping>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>"},
        {"stray </tool_call> outside tool call",
         "hello</tool_call>"},
        {"trailing text after </function>",
         "<tool_call>\n<function=ping>\n</function>\nextra\n</tool_call>"},
        {"malformed <function=...>junk header",
         "<tool_call>\n<function=ping>junk\n</function>\n</tool_call>"},
        {"special token in TC_WAIT_CLOSE",
         "<tool_call>\n<function=ping>\n</function><|im_start|></tool_call>"},
        {"unclosed parameter hitting finish()",
         "<tool_call>\n<function=write_file>\n<parameter=path>\nabc\n</tool_call>"},
        {"missing newline before </parameter> hitting finish()",
         "<tool_call>\n<function=write_file>\n<parameter=content>\n0123456789abcdefghij</parameter>\n</function>\n</tool_call>"},
        {"true EOS (<|im_end|>) inside open parameter value",
         "<tool_call>\n<function=write_file>\n<parameter=content>\nunterminated<|im_end|>"},
        {"true EOS (<|endoftext|>) inside open parameter value",
         "<tool_call>\n<function=write_file>\n<parameter=content>\nunterminated<|endoftext|>"},
    };

    sparkles::ChatMessage u{};
    u.role = "user";
    u.content = "Check";
    const auto r1 = tok.apply_chat_template({u}, sparkles::ChatTemplateOptions{});

    for (size_t i = 0u; i < must_error_cases.size(); ++i) {
        const char* label = must_error_cases[i].first;
        const auto toks = tok.encode(must_error_cases[i].second, true);
        const RunOut r = run_stream(tok, toks, /*start_in_think=*/false, schemas,
                                    300ull + (uint64_t)i, /*stop_at_im_end=*/false);
        CHECK(r.has_error && r.calls.empty(),
              (std::string("StreamTextDecoder must fail closed on: ") + label).c_str());

        const std::string vk = tok.build_completed_turn_visible_key(
            r1.visible_prefix_before_gen, toks, /*thinking_prefilled_open=*/false);
        CHECK(vk.empty(),
              (std::string("build_completed_turn_visible_key must return empty on: ") + label).c_str());
    }

    std::printf("[PASS] Qwen4 malformed XML & EOS fail-closed invariants (%zu cases)\n",
                must_error_cases.size());
    return 0;
}

} /* anonymous namespace */

int main() {
    char tmpl[] = "/tmp/sparkles_qwen4_bpe_test_XXXXXX";
    char* tmp_c = ::mkdtemp(tmpl);
    CHECK(tmp_c != nullptr, "mkdtemp failed");
    const std::string tmp_dir(tmp_c);

    int rc = 0;
    if (rc == 0 && test_qwen4_literal_control_tags_and_param_close_lookahead(tmp_dir) != 0) rc = 1;
    if (rc == 0 && test_qwen4_param_close_boundary_edge_cases(tmp_dir) != 0)                rc = 1;
    if (rc == 0 && test_qwen4_malformed_outside_param_still_errors(tmp_dir) != 0)           rc = 1;

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    if (rc != 0) return rc;

    std::printf("ALL QWEN4 BPE HOST TESTS PASSED.\n");
    return 0;
}
