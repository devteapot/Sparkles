#pragma once
/*
 * Self-contained, zero-dependency, bounded C++17 Jinja2 Chat Template Engine
 * for Sparkles Serving Engine.
 *
 * Key properties:
 * - Preserves per-segment control-token provenance (allow_special=true ONLY for
 *   template-authored literals/text, allow_special=false for all request data
 *   such as messages, tool outputs, tool schemas, and kwargs) through macros,
 *   concatenation, trim, filters, and block-set.
 * - Strict work-unit, allocation-byte, recursion-depth, and output-size budgets
 *   charged inside all intermediate operations (replace, join, tojson, sort,
 *   list/string concatenation), with O(1) amortized append optimization for
 *   the common `ns.list = ns.list + [item]` Jinja accumulation pattern.
 * - Exact brace-depth expression scanning (`{{{'a': 1}}}`), UTF-8 codepoint
 *   string length, and Python floor-division (`//`) / modulo (`%`) semantics.
 */

#include "sparkles_json.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sparkles {

struct JinjaSegment {
    std::string text;
    bool        allow_special = false; /* true ONLY for template-authored text/literals */
};

static inline void append_jinja_seg(std::vector<JinjaSegment>& dst, std::string_view text, bool allow_sp) {
    if (text.empty()) return;
    if (!dst.empty() && dst.back().allow_special == allow_sp) {
        dst.back().text.append(text.data(), text.size());
    } else {
        dst.push_back(JinjaSegment{std::string(text), allow_sp});
    }
}

static inline void append_jinja_segs(std::vector<JinjaSegment>& dst, const std::vector<JinjaSegment>& src) {
    for (const auto& s : src) append_jinja_seg(dst, s.text, s.allow_special);
}

static inline std::string flatten_jinja_segs(const std::vector<JinjaSegment>& segs) {
    size_t total = 0u;
    for (const auto& s : segs) total += s.text.size();
    std::string out;
    out.reserve(total);
    for (const auto& s : segs) out += s.text;
    return out;
}

static inline size_t utf8_codepoint_count(std::string_view s) {
    size_t count = 0u;
    size_t i = 0u;
    const size_t n = s.size();
    while (i < n) {
        size_t slen = utf8_valid_seq_len(s, i);
        i += (slen > 0u) ? slen : 1u;
        ++count;
    }
    return count;
}

struct JinjaVal;
struct JinjaMacroDef;

struct JinjaDict {
    std::vector<std::pair<std::string, JinjaVal>> entries;

    const JinjaVal* find(const std::string& k) const;
    JinjaVal*       find_mut(const std::string& k);
    void            set(const std::string& k, JinjaVal v);
};

struct JinjaVal {
    enum Kind {
        UNDEF = 0,
        NONE,
        BOOL,
        INT,
        FLOAT,
        STR,
        LIST,
        DICT,
        NAMESPACE,
        MACRO
    };

    Kind kind = UNDEF;
    bool bval = false;
    int64_t ival = 0;
    double fval = 0.0;
    std::string sval;
    /* When non-empty on Kind::STR, tracks exact per-segment allow_special provenance.
     * When empty on Kind::STR, str_allow_special applies to all of sval. */
    bool str_allow_special = false;
    std::vector<JinjaSegment> str_segs;
    std::shared_ptr<std::vector<JinjaVal>> lval;
    std::shared_ptr<JinjaDict> dval;
    const JinjaMacroDef* macro = nullptr;

    JinjaVal() = default;
    JinjaVal(const JinjaVal&) = default;
    JinjaVal(JinjaVal&&) noexcept = default;
    JinjaVal& operator=(const JinjaVal&) = default;
    JinjaVal& operator=(JinjaVal&&) noexcept = default;
    inline ~JinjaVal();

    static JinjaVal make_undef() { return JinjaVal{}; }
    static JinjaVal make_none()  { JinjaVal v; v.kind = NONE; return v; }
    static JinjaVal make_bool(bool b) { JinjaVal v; v.kind = BOOL; v.bval = b; return v; }
    static JinjaVal make_int(int64_t i) { JinjaVal v; v.kind = INT; v.ival = i; return v; }
    static JinjaVal make_float(double f) { JinjaVal v; v.kind = FLOAT; v.fval = f; return v; }
    static JinjaVal make_str(std::string s, bool allow_special = false) {
        JinjaVal v;
        v.kind = STR;
        v.sval = std::move(s);
        v.str_allow_special = allow_special;
        return v;
    }
    static JinjaVal make_segmented_str(std::vector<JinjaSegment> segs) {
        JinjaVal v;
        v.kind = STR;
        if (segs.empty()) {
            v.str_allow_special = false;
        } else if (segs.size() == 1u) {
            v.sval = std::move(segs[0].text);
            v.str_allow_special = segs[0].allow_special;
        } else {
            v.sval = flatten_jinja_segs(segs);
            v.str_segs = std::move(segs);
        }
        return v;
    }
    static JinjaVal make_list(std::vector<JinjaVal> elems = {}) {
        JinjaVal v;
        v.kind = LIST;
        v.lval = std::make_shared<std::vector<JinjaVal>>(std::move(elems));
        return v;
    }
    static JinjaVal make_dict(JinjaDict d = {}) {
        JinjaVal v;
        v.kind = DICT;
        v.dval = std::make_shared<JinjaDict>(std::move(d));
        return v;
    }
    static JinjaVal make_namespace(JinjaDict d = {}) {
        JinjaVal v;
        v.kind = NAMESPACE;
        v.dval = std::make_shared<JinjaDict>(std::move(d));
        return v;
    }
    static JinjaVal make_macro(const JinjaMacroDef* m) {
        JinjaVal v;
        v.kind = MACRO;
        v.macro = m;
        return v;
    }

    static JinjaVal from_json(const JsonValue& j) {
        switch (j.type) {
            case JsonValue::NUL:  return make_none();
            case JsonValue::BOOL: return make_bool(j.bval);
            case JsonValue::NUMBER:
                if (j.has_int64) return make_int(j.ival);
                return make_float(j.nval);
            /* All request JSON strings are untrusted data: allow_special = false! */
            case JsonValue::STRING: return make_str(j.sval, false);
            case JsonValue::ARRAY: {
                std::vector<JinjaVal> out;
                out.reserve(j.arr.size());
                for (const auto& item : j.arr) out.push_back(from_json(item));
                return make_list(std::move(out));
            }
            case JsonValue::OBJECT: {
                JinjaDict d;
                if (!j.obj_keys.empty()) {
                    d.entries.reserve(j.obj_keys.size());
                    for (const auto& k : j.obj_keys) {
                        auto it = j.obj.find(k);
                        if (it != j.obj.end()) d.set(k, from_json(it->second));
                    }
                } else {
                    for (const auto& kv : j.obj) d.set(kv.first, from_json(kv.second));
                }
                return make_dict(std::move(d));
            }
        }
        return make_none();
    }

    bool truthy() const {
        switch (kind) {
            case UNDEF: case NONE: return false;
            case BOOL:  return bval;
            case INT:   return ival != 0;
            case FLOAT: return fval != 0.0;
            case STR:   return !sval.empty();
            case LIST:  return lval && !lval->empty();
            case DICT:  return dval && !dval->entries.empty();
            case NAMESPACE: return true;
            case MACRO: return true;
        }
        return false;
    }

    double as_double() const {
        if (kind == INT)   return (double)ival;
        if (kind == FLOAT) return fval;
        if (kind == BOOL)  return bval ? 1.0 : 0.0;
        return 0.0;
    }
};

inline const JinjaVal* JinjaDict::find(const std::string& k) const {
    for (const auto& kv : entries) {
        if (kv.first == k) return &kv.second;
    }
    return nullptr;
}

inline JinjaVal* JinjaDict::find_mut(const std::string& k) {
    for (auto& kv : entries) {
        if (kv.first == k) return &kv.second;
    }
    return nullptr;
}

inline void JinjaDict::set(const std::string& k, JinjaVal v) {
    for (auto& kv : entries) {
        if (kv.first == k) { kv.second = std::move(v); return; }
    }
    entries.emplace_back(k, std::move(v));
}

/* Non-recursive iterative destructor so dropping ANY JinjaVal (locals, FOR sequence temporaries,
 * overwritten attributes, or scope teardown) destroys arbitrarily deep chains in O(1) stack space. */
inline JinjaVal::~JinjaVal() {
    if ((kind == LIST && lval && lval.use_count() == 1) ||
        ((kind == DICT || kind == NAMESPACE) && dval && dval.use_count() == 1)) {
        static thread_local bool draining = false;
        static thread_local std::vector<JinjaVal> pending;
        if (draining) {
            JinjaVal deferred;
            deferred.kind = kind;
            deferred.lval = std::move(lval);
            deferred.dval = std::move(dval);
            pending.push_back(std::move(deferred));
            return;
        }
        draining = true;
        struct DrainGuard {
            bool& f;
            std::vector<JinjaVal>& p;
            ~DrainGuard() {
                std::vector<JinjaVal>().swap(p);
                f = false;
            }
        } dg{draining, pending};
        JinjaVal root;
        root.kind = kind;
        root.lval = std::move(lval);
        root.dval = std::move(dval);
        pending.push_back(std::move(root));
        while (!pending.empty()) {
            JinjaVal v = std::move(pending.back());
            pending.pop_back();
            if (v.kind == LIST && v.lval && v.lval.use_count() == 1) {
                auto lp = std::move(v.lval);
                for (auto& el : *lp) {
                    if (el.kind == LIST || el.kind == DICT || el.kind == NAMESPACE) {
                        pending.push_back(std::move(el));
                    }
                }
                lp->clear();
            } else if ((v.kind == DICT || v.kind == NAMESPACE) && v.dval && v.dval.use_count() == 1) {
                auto dp = std::move(v.dval);
                for (auto& kv : dp->entries) {
                    if (kv.second.kind == LIST || kv.second.kind == DICT || kv.second.kind == NAMESPACE) {
                        pending.push_back(std::move(kv.second));
                    }
                }
                dp->entries.clear();
            }
        }
    }
}

/* AST nodes */
struct JinjaExpr;
struct JinjaStmt;

struct JinjaCallArg {
    std::string kw;
    std::unique_ptr<JinjaExpr> val;
};

struct JinjaExpr {
    enum Kind {
        LITERAL,
        VAR,
        LIST_LIT,
        DICT_LIT,
        UNARY,
        BINARY,
        TERNARY,
        ATTR,
        INDEX,
        SLICE,
        CALL,
        FILTER,
        TEST
    } kind = LITERAL;

    JinjaVal lit;
    std::string name;
    std::string op;
    bool negated = false;
    std::unique_ptr<JinjaExpr> lhs;
    std::unique_ptr<JinjaExpr> rhs;
    std::unique_ptr<JinjaExpr> third;
    std::vector<std::unique_ptr<JinjaExpr>> items;
    std::vector<std::pair<std::unique_ptr<JinjaExpr>, std::unique_ptr<JinjaExpr>>> dict_items;
    std::vector<JinjaCallArg> args;
};

struct JinjaMacroDef {
    std::string name;
    std::vector<std::pair<std::string, std::unique_ptr<JinjaExpr>>> params;
    std::vector<std::unique_ptr<JinjaStmt>> body;
};

struct JinjaStmt {
    enum Kind {
        TEXT,
        OUTPUT,
        IF,
        FOR,
        SET,
        SET_ATTR,
        SET_BLOCK,
        MACRO,
        GENERATION
    } kind = TEXT;

    std::string text;
    std::unique_ptr<JinjaExpr> expr;
    std::string target1;
    std::string target2;
    std::vector<std::pair<std::unique_ptr<JinjaExpr>, std::vector<std::unique_ptr<JinjaStmt>>>> branches;
    std::vector<std::unique_ptr<JinjaStmt>> body;
    std::vector<std::unique_ptr<JinjaStmt>> else_body;
    std::unique_ptr<JinjaMacroDef> macro_def;
};

class JinjaTemplate {
public:
    bool compile(std::string_view src, std::string* err = nullptr) {
        stmts_.clear();
        macros_.clear();
        std::vector<RawTok> rtoks;
        if (!tokenize_template(src, rtoks, err)) return false;
        size_t pos = 0;
        if (!parse_block(rtoks, pos, {}, stmts_, err, nullptr, 0)) return false;
        if (pos != rtoks.size()) {
            if (err) *err = "unexpected trailing template tag";
            return false;
        }
        return true;
    }

    bool is_compiled() const { return !stmts_.empty(); }

    /* Render preserving exact per-segment allow_special provenance (template text = true, data = false) */
    bool render_segments(const JinjaDict& globals, std::vector<JinjaSegment>& out_segs,
                         std::string* err = nullptr) const {
        out_segs.clear();
        EvalCtx ctx;
        ctx.scopes.push_back(globals);
        for (const auto* m : macros_) {
            ctx.scopes[0].set(m->name, JinjaVal::make_macro(m));
        }
        size_t out_bytes = 0u;
        if (!exec_stmts(stmts_, ctx, out_segs, out_bytes)) {
            if (err) *err = ctx.err;
            return false;
        }
        return true;
    }

    bool render(const JinjaDict& globals, std::string& out, std::string* err = nullptr) const {
        std::vector<JinjaSegment> segs;
        if (!render_segments(globals, segs, err)) return false;
        out = flatten_jinja_segs(segs);
        return true;
    }

private:
    struct RawTok {
        enum Kind { TEXT, EXPR, STMT } kind = TEXT;
        std::string content;
    };

    static void trim_right_ws(std::string& s) {
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
            s.pop_back();
        }
    }

    static void trim_left_ws(std::string& s) {
        size_t i = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
        if (i > 0) s.erase(0, i);
    }

    static std::string str_trim(const std::string& s) {
        size_t a = 0;
        while (a < s.size() && (unsigned char)s[a] <= ' ') ++a;
        size_t b = s.size();
        while (b > a && (unsigned char)s[b - 1] <= ' ') --b;
        return s.substr(a, b - a);
    }

    static std::vector<JinjaSegment> trim_segs(std::vector<JinjaSegment> segs, bool left, bool right) {
        if (left) {
            size_t i = 0u;
            while (i < segs.size()) {
                size_t k = 0u;
                while (k < segs[i].text.size() && (unsigned char)segs[i].text[k] <= ' ') ++k;
                if (k > 0u) segs[i].text.erase(0, k);
                if (!segs[i].text.empty()) break;
                ++i;
            }
            if (i > 0u) segs.erase(segs.begin(), segs.begin() + (ptrdiff_t)i);
        }
        if (right) {
            while (!segs.empty()) {
                std::string& t = segs.back().text;
                while (!t.empty() && (unsigned char)t.back() <= ' ') t.pop_back();
                if (!t.empty()) break;
                segs.pop_back();
            }
        }
        return segs;
    }

    static bool tokenize_template(std::string_view src, std::vector<RawTok>& out, std::string* err) {
        size_t pos = 0;
        const size_t n = src.size();
        bool trim_next_text = false;
        auto push_text = [&](std::string t) {
            if (trim_next_text) {
                trim_left_ws(t);
                trim_next_text = false;
            }
            if (!t.empty()) out.push_back(RawTok{RawTok::TEXT, std::move(t)});
        };

        while (pos < n) {
            size_t next = src.find('{', pos);
            while (next != std::string_view::npos && next + 1 < n &&
                   src[next + 1] != '{' && src[next + 1] != '%' && src[next + 1] != '#') {
                next = src.find('{', next + 1);
            }
            if (next == std::string_view::npos || next + 1 >= n) {
                push_text(std::string(src.substr(pos)));
                break;
            }
            if (next > pos) {
                push_text(std::string(src.substr(pos, next - pos)));
            }
            char kind_ch = src[next + 1];
            const char* close_seq = (kind_ch == '{') ? "}}" : (kind_ch == '%') ? "%}" : "#}";
            size_t body_start = next + 2;
            bool trim_prev = false;
            if (body_start < n && src[body_start] == '-') {
                trim_prev = true;
                ++body_start;
            }
            if (trim_prev && !out.empty() && out.back().kind == RawTok::TEXT) {
                trim_right_ws(out.back().content);
                if (out.back().content.empty()) out.pop_back();
            }

            /* Scan to matching close_seq respecting quoted strings AND nested {...} dict literals
             * (so compact expressions like `{{{'a': 1}}}` match the outer `}}` cleanly!). */
            size_t p = body_start;
            size_t close_pos = std::string_view::npos;
            if (kind_ch == '#') {
                close_pos = src.find("#}", p);
            } else {
                char quote = 0;
                int brace_depth = 0;
                while (p + 1 < n) {
                    char c = src[p];
                    if (quote) {
                        if (c == '\\' && p + 1 < n) { p += 2; continue; }
                        if (c == quote) quote = 0;
                        ++p;
                        continue;
                    }
                    if (c == '\'' || c == '"') { quote = c; ++p; continue; }
                    if (kind_ch == '{') {
                        if (c == '{') { ++brace_depth; ++p; continue; }
                        if (c == '}') {
                            if (brace_depth > 0) { --brace_depth; ++p; continue; }
                            if (src[p + 1] == '}') { close_pos = p; break; }
                        }
                    } else {
                        if (c == close_seq[0] && src[p + 1] == close_seq[1]) {
                            close_pos = p;
                            break;
                        }
                    }
                    ++p;
                }
            }
            if (close_pos == std::string_view::npos) {
                if (err) *err = "unterminated Jinja tag";
                return false;
            }
            size_t body_end = close_pos;
            bool trim_after = false;
            if (body_end > body_start && src[body_end - 1] == '-') {
                trim_after = true;
                --body_end;
            }
            std::string body(src.substr(body_start, body_end - body_start));
            pos = close_pos + 2;
            trim_next_text = trim_after;
            if (kind_ch == '{') {
                out.push_back(RawTok{RawTok::EXPR, str_trim(body)});
            } else if (kind_ch == '%') {
                out.push_back(RawTok{RawTok::STMT, str_trim(body)});
            }
        }
        return true;
    }

    struct ETok {
        enum Kind {
            END, IDENT, INT, FLOAT, STR,
            LPAREN, RPAREN, LBRACK, RBRACK, LBRACE, RBRACE,
            COMMA, COLON, DOT, PIPE, TILDE,
            PLUS, MINUS, STAR, SLASH, FLOORDIV, PERCENT,
            EQ, NEQ, LT, LE, GT, GE, ASSIGN
        } kind = END;
        std::string text;
        int64_t ival = 0;
        double fval = 0.0;
    };

    static bool lex_expr(std::string_view s, std::vector<ETok>& toks, std::string* err) {
        size_t i = 0, n = s.size();
        while (i < n) {
            while (i < n && (unsigned char)s[i] <= ' ') ++i;
            if (i >= n) break;
            char c = s[i];
            if (c == '\'' || c == '"') {
                char q = c;
                ++i;
                std::string val;
                while (i < n && s[i] != q) {
                    if (s[i] == '\\' && i + 1 < n) {
                        ++i;
                        char e = s[i++];
                        switch (e) {
                            case 'n': val.push_back('\n'); break;
                            case 'r': val.push_back('\r'); break;
                            case 't': val.push_back('\t'); break;
                            case '\\': val.push_back('\\'); break;
                            case '\'': val.push_back('\''); break;
                            case '"': val.push_back('"'); break;
                            default: val.push_back(e); break;
                        }
                    } else {
                        val.push_back(s[i++]);
                    }
                }
                if (i >= n || s[i] != q) {
                    if (err) *err = "unterminated string literal in Jinja expression";
                    return false;
                }
                ++i;
                ETok t; t.kind = ETok::STR; t.text = std::move(val);
                toks.push_back(std::move(t));
                continue;
            }
            if (c >= '0' && c <= '9') {
                size_t st = i;
                while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
                bool is_fl = false;
                if (i + 1 < n && s[i] == '.' && s[i + 1] >= '0' && s[i + 1] <= '9') {
                    is_fl = true;
                    ++i;
                    while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
                }
                std::string num(s.substr(st, i - st));
                ETok t;
                t.text = num;
                if (is_fl) {
                    t.kind = ETok::FLOAT;
                    t.fval = strtod(num.c_str(), nullptr);
                } else {
                    t.kind = ETok::INT;
                    t.ival = strtoll(num.c_str(), nullptr, 10);
                }
                toks.push_back(std::move(t));
                continue;
            }
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_') {
                size_t st = i;
                while (i < n && ((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') ||
                                 (s[i] >= '0' && s[i] <= '9') || s[i] == '_')) ++i;
                ETok t; t.kind = ETok::IDENT; t.text = std::string(s.substr(st, i - st));
                toks.push_back(std::move(t));
                continue;
            }
            if (i + 1 < n) {
                std::string_view two = s.substr(i, 2);
                if (two == "==") { toks.push_back(ETok{ETok::EQ, "=="}); i += 2; continue; }
                if (two == "!=") { toks.push_back(ETok{ETok::NEQ, "!="}); i += 2; continue; }
                if (two == "<=") { toks.push_back(ETok{ETok::LE, "<="}); i += 2; continue; }
                if (two == ">=") { toks.push_back(ETok{ETok::GE, ">="}); i += 2; continue; }
                if (two == "//") { toks.push_back(ETok{ETok::FLOORDIV, "//"}); i += 2; continue; }
            }
            switch (c) {
                case '(': toks.push_back(ETok{ETok::LPAREN, "("}); break;
                case ')': toks.push_back(ETok{ETok::RPAREN, ")"}); break;
                case '[': toks.push_back(ETok{ETok::LBRACK, "["}); break;
                case ']': toks.push_back(ETok{ETok::RBRACK, "]"}); break;
                case '{': toks.push_back(ETok{ETok::LBRACE, "{"}); break;
                case '}': toks.push_back(ETok{ETok::RBRACE, "}"}); break;
                case ',': toks.push_back(ETok{ETok::COMMA, ","}); break;
                case ':': toks.push_back(ETok{ETok::COLON, ":"}); break;
                case '.': toks.push_back(ETok{ETok::DOT, "."}); break;
                case '|': toks.push_back(ETok{ETok::PIPE, "|"}); break;
                case '~': toks.push_back(ETok{ETok::TILDE, "~"}); break;
                case '+': toks.push_back(ETok{ETok::PLUS, "+"}); break;
                case '-': toks.push_back(ETok{ETok::MINUS, "-"}); break;
                case '*': toks.push_back(ETok{ETok::STAR, "*"}); break;
                case '/': toks.push_back(ETok{ETok::SLASH, "/"}); break;
                case '%': toks.push_back(ETok{ETok::PERCENT, "%"}); break;
                case '<': toks.push_back(ETok{ETok::LT, "<"}); break;
                case '>': toks.push_back(ETok{ETok::GT, ">"}); break;
                case '=': toks.push_back(ETok{ETok::ASSIGN, "="}); break;
                default:
                    if (err) *err = std::string("unexpected character in Jinja expression: ") + c;
                    return false;
            }
            ++i;
        }
        toks.push_back(ETok{ETok::END, ""});
        return true;
    }

    struct ExprParser {
        const std::vector<ETok>& toks;
        size_t pos = 0;
        std::string* err = nullptr;
        int depth = 0;

        const ETok& cur() const { return toks[pos]; }
        bool is_kw(const char* kw) const { return cur().kind == ETok::IDENT && cur().text == kw; }
        bool consume_kw(const char* kw) {
            if (is_kw(kw)) { ++pos; return true; }
            return false;
        }
        bool fail(const std::string& m) { if (err && err->empty()) *err = m; return false; }

        std::unique_ptr<JinjaExpr> parse_expr() {
            if (++depth > 64) { fail("Jinja expression nesting too deep"); return nullptr; }
            auto e = parse_or();
            if (!e) return nullptr;
            if (consume_kw("if")) {
                auto cond = parse_or();
                if (!cond) return nullptr;
                std::unique_ptr<JinjaExpr> alt;
                if (consume_kw("else")) {
                    alt = parse_expr();
                    if (!alt) return nullptr;
                } else {
                    alt = std::make_unique<JinjaExpr>();
                    alt->kind = JinjaExpr::LITERAL;
                    alt->lit = JinjaVal::make_str("", true);
                }
                auto t = std::make_unique<JinjaExpr>();
                t->kind = JinjaExpr::TERNARY;
                t->lhs = std::move(cond);
                t->rhs = std::move(e);
                t->third = std::move(alt);
                --depth;
                return t;
            }
            --depth;
            return e;
        }

        std::unique_ptr<JinjaExpr> parse_or() {
            auto e = parse_and();
            while (e && consume_kw("or")) {
                auto r = parse_and();
                if (!r) return nullptr;
                auto b = std::make_unique<JinjaExpr>();
                b->kind = JinjaExpr::BINARY; b->op = "or";
                b->lhs = std::move(e); b->rhs = std::move(r);
                e = std::move(b);
            }
            return e;
        }

        std::unique_ptr<JinjaExpr> parse_and() {
            auto e = parse_not();
            while (e && consume_kw("and")) {
                auto r = parse_not();
                if (!r) return nullptr;
                auto b = std::make_unique<JinjaExpr>();
                b->kind = JinjaExpr::BINARY; b->op = "and";
                b->lhs = std::move(e); b->rhs = std::move(r);
                e = std::move(b);
            }
            return e;
        }

        std::unique_ptr<JinjaExpr> parse_not() {
            if (consume_kw("not")) {
                auto sub = parse_not();
                if (!sub) return nullptr;
                auto u = std::make_unique<JinjaExpr>();
                u->kind = JinjaExpr::UNARY; u->op = "not";
                u->lhs = std::move(sub);
                return u;
            }
            return parse_cmp();
        }

        std::unique_ptr<JinjaExpr> parse_cmp() {
            auto e = parse_concat();
            if (!e) return nullptr;
            while (true) {
                if (cur().kind == ETok::EQ || cur().kind == ETok::NEQ ||
                    cur().kind == ETok::LT || cur().kind == ETok::LE ||
                    cur().kind == ETok::GT || cur().kind == ETok::GE) {
                    std::string op = cur().text;
                    ++pos;
                    auto r = parse_concat();
                    if (!r) return nullptr;
                    auto b = std::make_unique<JinjaExpr>();
                    b->kind = JinjaExpr::BINARY; b->op = std::move(op);
                    b->lhs = std::move(e); b->rhs = std::move(r);
                    e = std::move(b);
                } else if (consume_kw("in")) {
                    auto r = parse_concat();
                    if (!r) return nullptr;
                    auto b = std::make_unique<JinjaExpr>();
                    b->kind = JinjaExpr::BINARY; b->op = "in";
                    b->lhs = std::move(e); b->rhs = std::move(r);
                    e = std::move(b);
                } else if (is_kw("not") && pos + 1 < toks.size() && toks[pos + 1].kind == ETok::IDENT && toks[pos + 1].text == "in") {
                    pos += 2;
                    auto r = parse_concat();
                    if (!r) return nullptr;
                    auto b = std::make_unique<JinjaExpr>();
                    b->kind = JinjaExpr::BINARY; b->op = "in"; b->negated = true;
                    b->lhs = std::move(e); b->rhs = std::move(r);
                    e = std::move(b);
                } else if (consume_kw("is")) {
                    bool neg = consume_kw("not");
                    if (cur().kind != ETok::IDENT) { fail("expected test name after 'is'"); return nullptr; }
                    std::string tname = cur().text;
                    ++pos;
                    auto t = std::make_unique<JinjaExpr>();
                    t->kind = JinjaExpr::TEST;
                    t->name = std::move(tname);
                    t->negated = neg;
                    t->lhs = std::move(e);
                    if (cur().kind == ETok::LPAREN) {
                        if (!parse_call_args(t->args)) return nullptr;
                    }
                    e = std::move(t);
                } else {
                    break;
                }
            }
            return e;
        }

        std::unique_ptr<JinjaExpr> parse_concat() {
            auto e = parse_add();
            while (e && cur().kind == ETok::TILDE) {
                ++pos;
                auto r = parse_add();
                if (!r) return nullptr;
                auto b = std::make_unique<JinjaExpr>();
                b->kind = JinjaExpr::BINARY; b->op = "~";
                b->lhs = std::move(e); b->rhs = std::move(r);
                e = std::move(b);
            }
            return e;
        }

        std::unique_ptr<JinjaExpr> parse_add() {
            auto e = parse_mul();
            while (e && (cur().kind == ETok::PLUS || cur().kind == ETok::MINUS)) {
                std::string op = cur().text;
                ++pos;
                auto r = parse_mul();
                if (!r) return nullptr;
                auto b = std::make_unique<JinjaExpr>();
                b->kind = JinjaExpr::BINARY; b->op = std::move(op);
                b->lhs = std::move(e); b->rhs = std::move(r);
                e = std::move(b);
            }
            return e;
        }

        std::unique_ptr<JinjaExpr> parse_mul() {
            auto e = parse_unary();
            while (e && (cur().kind == ETok::STAR || cur().kind == ETok::SLASH ||
                         cur().kind == ETok::FLOORDIV || cur().kind == ETok::PERCENT)) {
                std::string op = cur().text;
                ++pos;
                auto r = parse_unary();
                if (!r) return nullptr;
                auto b = std::make_unique<JinjaExpr>();
                b->kind = JinjaExpr::BINARY; b->op = std::move(op);
                b->lhs = std::move(e); b->rhs = std::move(r);
                e = std::move(b);
            }
            return e;
        }

        std::unique_ptr<JinjaExpr> parse_unary() {
            if (cur().kind == ETok::MINUS || cur().kind == ETok::PLUS) {
                std::string op = cur().text;
                ++pos;
                auto sub = parse_unary();
                if (!sub) return nullptr;
                auto u = std::make_unique<JinjaExpr>();
                u->kind = JinjaExpr::UNARY; u->op = std::move(op);
                u->lhs = std::move(sub);
                return u;
            }
            return parse_filter();
        }

        std::unique_ptr<JinjaExpr> parse_filter() {
            auto e = parse_postfix();
            while (e && cur().kind == ETok::PIPE) {
                ++pos;
                if (cur().kind != ETok::IDENT) { fail("expected filter name after '|'"); return nullptr; }
                std::string fname = cur().text;
                ++pos;
                auto f = std::make_unique<JinjaExpr>();
                f->kind = JinjaExpr::FILTER;
                f->name = std::move(fname);
                f->lhs = std::move(e);
                if (cur().kind == ETok::LPAREN) {
                    if (!parse_call_args(f->args)) return nullptr;
                }
                e = std::move(f);
            }
            return e;
        }

        bool parse_call_args(std::vector<JinjaCallArg>& out) {
            if (cur().kind != ETok::LPAREN) return fail("expected '('");
            ++pos;
            if (cur().kind == ETok::RPAREN) { ++pos; return true; }
            while (true) {
                JinjaCallArg arg;
                if (cur().kind == ETok::IDENT && pos + 1 < toks.size() && toks[pos + 1].kind == ETok::ASSIGN) {
                    arg.kw = cur().text;
                    pos += 2;
                }
                arg.val = parse_expr();
                if (!arg.val) return false;
                out.push_back(std::move(arg));
                if (cur().kind == ETok::COMMA) {
                    ++pos;
                    if (cur().kind == ETok::RPAREN) { ++pos; return true; }
                    continue;
                }
                if (cur().kind == ETok::RPAREN) { ++pos; return true; }
                return fail("expected ',' or ')' in call arguments");
            }
        }

        std::unique_ptr<JinjaExpr> parse_postfix() {
            auto e = parse_primary();
            while (e) {
                if (cur().kind == ETok::DOT) {
                    ++pos;
                    if (cur().kind != ETok::IDENT) { fail("expected attribute name after '.'"); return nullptr; }
                    auto a = std::make_unique<JinjaExpr>();
                    a->kind = JinjaExpr::ATTR;
                    a->lhs = std::move(e);
                    a->name = cur().text;
                    ++pos;
                    e = std::move(a);
                } else if (cur().kind == ETok::LBRACK) {
                    ++pos;
                    std::unique_ptr<JinjaExpr> start_e;
                    if (cur().kind != ETok::COLON) {
                        start_e = parse_expr();
                        if (!start_e) return nullptr;
                    }
                    if (cur().kind == ETok::COLON) {
                        ++pos;
                        std::unique_ptr<JinjaExpr> stop_e;
                        if (cur().kind != ETok::RBRACK && cur().kind != ETok::COLON) {
                            stop_e = parse_expr();
                            if (!stop_e) return nullptr;
                        }
                        std::unique_ptr<JinjaExpr> step_e;
                        if (cur().kind == ETok::COLON) {
                            ++pos;
                            if (cur().kind != ETok::RBRACK) {
                                step_e = parse_expr();
                                if (!step_e) return nullptr;
                            }
                        }
                        if (cur().kind != ETok::RBRACK) { fail("expected ']' after slice"); return nullptr; }
                        ++pos;
                        auto sl = std::make_unique<JinjaExpr>();
                        sl->kind = JinjaExpr::SLICE;
                        sl->lhs = std::move(e);
                        sl->rhs = std::move(start_e);
                        sl->third = std::move(stop_e);
                        if (step_e) sl->items.push_back(std::move(step_e));
                        e = std::move(sl);
                    } else {
                        if (cur().kind != ETok::RBRACK) { fail("expected ']' after index"); return nullptr; }
                        ++pos;
                        auto ix = std::make_unique<JinjaExpr>();
                        ix->kind = JinjaExpr::INDEX;
                        ix->lhs = std::move(e);
                        ix->rhs = std::move(start_e);
                        e = std::move(ix);
                    }
                } else if (cur().kind == ETok::LPAREN) {
                    auto c = std::make_unique<JinjaExpr>();
                    c->kind = JinjaExpr::CALL;
                    c->lhs = std::move(e);
                    if (!parse_call_args(c->args)) return nullptr;
                    e = std::move(c);
                } else {
                    break;
                }
            }
            return e;
        }

        std::unique_ptr<JinjaExpr> parse_primary() {
            const ETok& t = cur();
            if (t.kind == ETok::INT) {
                auto e = std::make_unique<JinjaExpr>();
                e->kind = JinjaExpr::LITERAL; e->lit = JinjaVal::make_int(t.ival);
                ++pos; return e;
            }
            if (t.kind == ETok::FLOAT) {
                auto e = std::make_unique<JinjaExpr>();
                e->kind = JinjaExpr::LITERAL; e->lit = JinjaVal::make_float(t.fval);
                ++pos; return e;
            }
            if (t.kind == ETok::STR) {
                /* String literals authored directly inside the template are trusted scaffolding */
                auto e = std::make_unique<JinjaExpr>();
                e->kind = JinjaExpr::LITERAL; e->lit = JinjaVal::make_str(t.text, true);
                ++pos; return e;
            }
            if (t.kind == ETok::IDENT) {
                if (t.text == "true" || t.text == "True") {
                    auto e = std::make_unique<JinjaExpr>();
                    e->kind = JinjaExpr::LITERAL; e->lit = JinjaVal::make_bool(true);
                    ++pos; return e;
                }
                if (t.text == "false" || t.text == "False") {
                    auto e = std::make_unique<JinjaExpr>();
                    e->kind = JinjaExpr::LITERAL; e->lit = JinjaVal::make_bool(false);
                    ++pos; return e;
                }
                if (t.text == "none" || t.text == "None") {
                    auto e = std::make_unique<JinjaExpr>();
                    e->kind = JinjaExpr::LITERAL; e->lit = JinjaVal::make_none();
                    ++pos; return e;
                }
                auto e = std::make_unique<JinjaExpr>();
                e->kind = JinjaExpr::VAR; e->name = t.text;
                ++pos; return e;
            }
            if (t.kind == ETok::LPAREN) {
                ++pos;
                if (cur().kind == ETok::RPAREN) {
                    ++pos;
                    auto e = std::make_unique<JinjaExpr>();
                    e->kind = JinjaExpr::LIST_LIT;
                    return e;
                }
                auto first = parse_expr();
                if (!first) return nullptr;
                if (cur().kind == ETok::COMMA) {
                    auto tup = std::make_unique<JinjaExpr>();
                    tup->kind = JinjaExpr::LIST_LIT;
                    tup->items.push_back(std::move(first));
                    while (cur().kind == ETok::COMMA) {
                        ++pos;
                        if (cur().kind == ETok::RPAREN) break;
                        auto it = parse_expr();
                        if (!it) return nullptr;
                        tup->items.push_back(std::move(it));
                    }
                    if (cur().kind != ETok::RPAREN) { fail("expected ')'"); return nullptr; }
                    ++pos;
                    return tup;
                }
                if (cur().kind != ETok::RPAREN) { fail("expected ')'"); return nullptr; }
                ++pos;
                return first;
            }
            if (t.kind == ETok::LBRACK) {
                ++pos;
                auto lst = std::make_unique<JinjaExpr>();
                lst->kind = JinjaExpr::LIST_LIT;
                if (cur().kind == ETok::RBRACK) { ++pos; return lst; }
                while (true) {
                    auto it = parse_expr();
                    if (!it) return nullptr;
                    lst->items.push_back(std::move(it));
                    if (cur().kind == ETok::COMMA) {
                        ++pos;
                        if (cur().kind == ETok::RBRACK) { ++pos; return lst; }
                        continue;
                    }
                    if (cur().kind == ETok::RBRACK) { ++pos; return lst; }
                    fail("expected ',' or ']' in list literal");
                    return nullptr;
                }
            }
            if (t.kind == ETok::LBRACE) {
                ++pos;
                auto d = std::make_unique<JinjaExpr>();
                d->kind = JinjaExpr::DICT_LIT;
                if (cur().kind == ETok::RBRACE) { ++pos; return d; }
                while (true) {
                    auto k = parse_expr();
                    if (!k) return nullptr;
                    if (cur().kind != ETok::COLON) { fail("expected ':' in dict literal"); return nullptr; }
                    ++pos;
                    auto v = parse_expr();
                    if (!v) return nullptr;
                    d->dict_items.emplace_back(std::move(k), std::move(v));
                    if (cur().kind == ETok::COMMA) {
                        ++pos;
                        if (cur().kind == ETok::RBRACE) { ++pos; return d; }
                        continue;
                    }
                    if (cur().kind == ETok::RBRACE) { ++pos; return d; }
                    fail("expected ',' or '}' in dict literal");
                    return nullptr;
                }
            }
            fail("unexpected token in Jinja expression: '" + t.text + "'");
            return nullptr;
        }
    };

    static std::unique_ptr<JinjaExpr> parse_expr_str(std::string_view s, std::string* err) {
        std::vector<ETok> toks;
        if (!lex_expr(s, toks, err)) return nullptr;
        std::string local_err;
        ExprParser ep{toks, 0, &local_err, 0};
        auto e = ep.parse_expr();
        if (!e || ep.cur().kind != ETok::END) {
            if (err) *err = local_err.empty() ? ("unexpected token '" + ep.cur().text + "' in Jinja expression") : local_err;
            return nullptr;
        }
        return e;
    }

    static std::string first_word(const std::string& s) {
        size_t i = 0;
        while (i < s.size() && (unsigned char)s[i] <= ' ') ++i;
        size_t st = i;
        while (i < s.size() && ((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') ||
                                (s[i] >= '0' && s[i] <= '9') || s[i] == '_')) ++i;
        return s.substr(st, i - st);
    }

    bool parse_block(const std::vector<RawTok>& rtoks, size_t& pos,
                     const std::vector<std::string>& stop_tags,
                     std::vector<std::unique_ptr<JinjaStmt>>& out,
                     std::string* err,
                     std::string* matched_stop = nullptr,
                     int parse_depth = 0) {
        if (parse_depth > 64) {
            if (err) *err = "Jinja block nesting too deep";
            return false;
        }
        while (pos < rtoks.size()) {
            const RawTok& rt = rtoks[pos];
            if (rt.kind == RawTok::TEXT) {
                auto st = std::make_unique<JinjaStmt>();
                st->kind = JinjaStmt::TEXT;
                st->text = rt.content;
                out.push_back(std::move(st));
                ++pos;
                continue;
            }
            if (rt.kind == RawTok::EXPR) {
                auto ex = parse_expr_str(rt.content, err);
                if (!ex) return false;
                auto st = std::make_unique<JinjaStmt>();
                st->kind = JinjaStmt::OUTPUT;
                st->expr = std::move(ex);
                out.push_back(std::move(st));
                ++pos;
                continue;
            }
            std::string kw = first_word(rt.content);
            for (const auto& stop : stop_tags) {
                if (kw == stop) {
                    if (matched_stop) *matched_stop = kw;
                    return true;
                }
            }
            std::string rest = str_trim(rt.content.substr(kw.size()));
            ++pos;

            if (kw == "if") {
                auto st = std::make_unique<JinjaStmt>();
                st->kind = JinjaStmt::IF;
                auto cond = parse_expr_str(rest, err);
                if (!cond) return false;
                std::vector<std::unique_ptr<JinjaStmt>> branch_body;
                std::string stop;
                if (!parse_block(rtoks, pos, {"elif", "else", "endif"}, branch_body, err, &stop, parse_depth + 1)) return false;
                st->branches.emplace_back(std::move(cond), std::move(branch_body));
                while (stop == "elif") {
                    std::string erest = str_trim(rtoks[pos].content.substr(4));
                    ++pos;
                    auto econd = parse_expr_str(erest, err);
                    if (!econd) return false;
                    std::vector<std::unique_ptr<JinjaStmt>> eb;
                    stop.clear();
                    if (!parse_block(rtoks, pos, {"elif", "else", "endif"}, eb, err, &stop, parse_depth + 1)) return false;
                    st->branches.emplace_back(std::move(econd), std::move(eb));
                }
                if (stop == "else") {
                    ++pos;
                    stop.clear();
                    if (!parse_block(rtoks, pos, {"endif"}, st->else_body, err, &stop, parse_depth + 1)) return false;
                }
                if (stop != "endif") { if (err) *err = "missing {% endif %}"; return false; }
                ++pos;
                out.push_back(std::move(st));
            } else if (kw == "for") {
                std::vector<ETok> toks;
                if (!lex_expr(rest, toks, err)) return false;
                size_t tp = 0;
                if (tp >= toks.size() || toks[tp].kind != ETok::IDENT) {
                    if (err) *err = "invalid {% for %} loop variable";
                    return false;
                }
                std::string v1 = toks[tp++].text;
                std::string v2;
                if (tp < toks.size() && toks[tp].kind == ETok::COMMA) {
                    ++tp;
                    if (tp >= toks.size() || toks[tp].kind != ETok::IDENT) {
                        if (err) *err = "invalid second {% for %} loop variable";
                        return false;
                    }
                    v2 = toks[tp++].text;
                }
                if (tp >= toks.size() || toks[tp].kind != ETok::IDENT || toks[tp].text != "in") {
                    if (err) *err = "expected 'in' in {% for %}";
                    return false;
                }
                ++tp;
                std::string local_err;
                ExprParser ep{toks, tp, &local_err, 0};
                auto seq = ep.parse_expr();
                if (!seq || ep.cur().kind != ETok::END) {
                    if (err) *err = local_err.empty() ? "invalid iterable in {% for %}" : local_err;
                    return false;
                }
                auto st = std::make_unique<JinjaStmt>();
                st->kind = JinjaStmt::FOR;
                st->target1 = std::move(v1);
                st->target2 = std::move(v2);
                st->expr = std::move(seq);
                std::string stop;
                if (!parse_block(rtoks, pos, {"else", "endfor"}, st->body, err, &stop, parse_depth + 1)) return false;
                if (stop == "else") {
                    ++pos;
                    stop.clear();
                    if (!parse_block(rtoks, pos, {"endfor"}, st->else_body, err, &stop, parse_depth + 1)) return false;
                }
                if (stop != "endfor") { if (err) *err = "missing {% endfor %}"; return false; }
                ++pos;
                out.push_back(std::move(st));
            } else if (kw == "set") {
                std::vector<ETok> toks;
                if (!lex_expr(rest, toks, err)) return false;
                if (toks.size() >= 2 && toks[0].kind == ETok::IDENT && toks[1].kind == ETok::END) {
                    auto st = std::make_unique<JinjaStmt>();
                    st->kind = JinjaStmt::SET_BLOCK;
                    st->target1 = toks[0].text;
                    std::string stop;
                    if (!parse_block(rtoks, pos, {"endset"}, st->body, err, &stop, parse_depth + 1)) return false;
                    if (stop != "endset") { if (err) *err = "missing {% endset %}"; return false; }
                    ++pos;
                    out.push_back(std::move(st));
                } else if (toks.size() >= 4 && toks[0].kind == ETok::IDENT && toks[1].kind == ETok::DOT &&
                           toks[2].kind == ETok::IDENT && toks[3].kind == ETok::ASSIGN) {
                    std::string local_err;
                    ExprParser ep{toks, 4, &local_err, 0};
                    auto val = ep.parse_expr();
                    if (!val || ep.cur().kind != ETok::END) {
                        if (err) *err = local_err.empty() ? "invalid {% set ns.attr = ... %}" : local_err;
                        return false;
                    }
                    auto st = std::make_unique<JinjaStmt>();
                    st->kind = JinjaStmt::SET_ATTR;
                    st->target1 = toks[0].text;
                    st->target2 = toks[2].text;
                    st->expr = std::move(val);
                    out.push_back(std::move(st));
                } else if (toks.size() >= 2 && toks[0].kind == ETok::IDENT && toks[1].kind == ETok::ASSIGN) {
                    std::string local_err;
                    ExprParser ep{toks, 2, &local_err, 0};
                    auto val = ep.parse_expr();
                    if (!val || ep.cur().kind != ETok::END) {
                        if (err) *err = local_err.empty() ? "invalid {% set var = ... %}" : local_err;
                        return false;
                    }
                    auto st = std::make_unique<JinjaStmt>();
                    st->kind = JinjaStmt::SET;
                    st->target1 = toks[0].text;
                    st->expr = std::move(val);
                    out.push_back(std::move(st));
                } else {
                    if (err) *err = "unsupported {% set %} syntax: " + rest;
                    return false;
                }
            } else if (kw == "macro") {
                std::vector<ETok> toks;
                if (!lex_expr(rest, toks, err)) return false;
                if (toks.size() < 3 || toks[0].kind != ETok::IDENT || toks[1].kind != ETok::LPAREN) {
                    if (err) *err = "invalid {% macro %} header";
                    return false;
                }
                auto mdef = std::make_unique<JinjaMacroDef>();
                mdef->name = toks[0].text;
                size_t tp = 2;
                if (toks[tp].kind != ETok::RPAREN) {
                    while (true) {
                        if (toks[tp].kind != ETok::IDENT) {
                            if (err) *err = "expected parameter name in {% macro %}";
                            return false;
                        }
                        std::string pname = toks[tp++].text;
                        std::unique_ptr<JinjaExpr> def_val;
                        if (toks[tp].kind == ETok::ASSIGN) {
                            ++tp;
                            std::string local_err;
                            ExprParser ep{toks, tp, &local_err, 0};
                            def_val = ep.parse_expr();
                            if (!def_val) { if (err) *err = local_err; return false; }
                            tp = ep.pos;
                        }
                        mdef->params.emplace_back(std::move(pname), std::move(def_val));
                        if (toks[tp].kind == ETok::COMMA) { ++tp; continue; }
                        if (toks[tp].kind == ETok::RPAREN) break;
                        if (err) *err = "expected ',' or ')' in {% macro %} parameters";
                        return false;
                    }
                }
                std::string stop;
                if (!parse_block(rtoks, pos, {"endmacro"}, mdef->body, err, &stop, parse_depth + 1)) return false;
                if (stop != "endmacro") { if (err) *err = "missing {% endmacro %}"; return false; }
                ++pos;
                macros_.push_back(mdef.get());
                auto st = std::make_unique<JinjaStmt>();
                st->kind = JinjaStmt::MACRO;
                st->macro_def = std::move(mdef);
                out.push_back(std::move(st));
            } else if (kw == "generation") {
                auto st = std::make_unique<JinjaStmt>();
                st->kind = JinjaStmt::GENERATION;
                std::string stop;
                if (!parse_block(rtoks, pos, {"endgeneration"}, st->body, err, &stop, parse_depth + 1)) return false;
                if (stop != "endgeneration") { if (err) *err = "missing {% endgeneration %}"; return false; }
                ++pos;
                out.push_back(std::move(st));
            } else {
                if (err) *err = "unsupported Jinja statement tag: '" + kw + "'";
                return false;
            }
        }
        if (!stop_tags.empty()) {
            if (err) *err = "unexpected EOF waiting for closing Jinja tag";
            return false;
        }
        return true;
    }

    struct EvalCtx {
        static constexpr size_t MAX_WORK_UNITS  = 2000000u;
        static constexpr size_t MAX_ALLOC_BYTES = 32u * 1024u * 1024u;
        static constexpr int    MAX_DEPTH       = 64;
        static constexpr size_t MAX_OUTPUT      = 16u * 1024u * 1024u;
        static constexpr size_t MAX_LIST_LEN    = 100000u;

        std::vector<JinjaDict> scopes;
        /* Track mutated containers via weak_ptr (never bumps use_count(), preserving O(1) unique append
         * while still breaking any self-referential cycles on teardown!) */
        std::vector<std::weak_ptr<std::vector<JinjaVal>>> mutated_lists;
        std::vector<std::weak_ptr<JinjaDict>>             mutated_dicts;
        size_t work = 0u;
        size_t alloc_bytes = 0u;
        int    depth = 0;
        std::string err;

        ~EvalCtx() {
            for (auto& wp : mutated_lists) {
                if (auto lp = wp.lock()) lp->clear();
            }
            mutated_lists.clear();
            for (auto& wp : mutated_dicts) {
                if (auto dp = wp.lock()) dp->entries.clear();
            }
            mutated_dicts.clear();
            scopes.clear();
        }

        bool charge(size_t units = 1u) {
            if (units > MAX_WORK_UNITS || work + units > MAX_WORK_UNITS) {
                err = "Jinja template exceeded maximum work budget";
                return false;
            }
            work += units;
            return true;
        }

        bool charge_bytes(size_t bytes) {
            if (bytes > MAX_ALLOC_BYTES || alloc_bytes + bytes > MAX_ALLOC_BYTES) {
                err = "Jinja template exceeded maximum intermediate memory budget";
                return false;
            }
            alloc_bytes += bytes;
            return true;
        }

        const JinjaVal* lookup(const std::string& name) const {
            for (int i = (int)scopes.size() - 1; i >= 0; --i) {
                if (const JinjaVal* v = scopes[(size_t)i].find(name)) return v;
            }
            return nullptr;
        }

        JinjaVal* lookup_mut(const std::string& name) {
            for (int i = (int)scopes.size() - 1; i >= 0; --i) {
                if (JinjaVal* v = scopes[(size_t)i].find_mut(name)) return v;
            }
            return nullptr;
        }

        void set_local(const std::string& name, JinjaVal v) {
            scopes.back().set(name, std::move(v));
        }

        void pop_scope() {
            if (!scopes.empty()) scopes.pop_back();
        }
    };

    static size_t val_shallow_bytes(const JinjaVal& v) {
        size_t b = sizeof(JinjaVal);
        if (v.kind == JinjaVal::STR) {
            b += v.sval.size();
            if (!v.str_segs.empty()) {
                b += v.str_segs.size() * sizeof(JinjaSegment);
                for (const auto& sg : v.str_segs) b += sg.text.size();
            }
        }
        return b;
    }

    static bool charge_list_copy(const std::vector<JinjaVal>& elems, EvalCtx& ctx) {
        if (!ctx.charge(1u + elems.size())) return false;
        for (const auto& el : elems) {
            if (!ctx.charge_bytes(val_shallow_bytes(el))) return false;
        }
        return true;
    }

    /* Pre-indexed view over a JinjaVal string's provenance segments:
     * O(1) amortized for monotonic forward scans via `hint`, O(log S) via binary search otherwise,
     * and every visited segment is charged against EvalCtx. */
    struct JinjaSegIndex {
        const JinjaVal* src = nullptr;
        std::vector<size_t> cum_ends;
        size_t hint = 0u;

        bool init(const JinjaVal& v, EvalCtx& ctx) {
            src = &v;
            cum_ends.clear();
            hint = 0u;
            if (v.kind != JinjaVal::STR || v.str_segs.empty()) return true;
            const size_t ns = v.str_segs.size();
            if (!ctx.charge(ns) || !ctx.charge_bytes(ns * sizeof(size_t))) return false;
            cum_ends.reserve(ns);
            size_t acc = 0u;
            for (const auto& sg : v.str_segs) {
                acc += sg.text.size();
                cum_ends.push_back(acc);
            }
            return true;
        }

        bool append_range(size_t byte_start, size_t byte_len, std::vector<JinjaSegment>& dst, EvalCtx& ctx) {
            if (byte_len == 0u || !src || src->kind != JinjaVal::STR) return true;
            const size_t byte_end = std::min(src->sval.size(), byte_start + byte_len);
            if (byte_start >= byte_end) return true;
            if (src->str_segs.empty()) {
                append_jinja_seg(dst, std::string_view(src->sval.data() + byte_start, byte_end - byte_start),
                                 src->str_allow_special);
                return true;
            }
            size_t idx = 0u;
            if (hint < cum_ends.size() &&
                byte_start < cum_ends[hint] &&
                (hint == 0u || byte_start >= cum_ends[hint - 1u])) {
                idx = hint;
            } else if (hint + 1u < cum_ends.size() &&
                       byte_start >= cum_ends[hint] &&
                       byte_start < cum_ends[hint + 1u]) {
                idx = hint + 1u;
            } else {
                size_t probes = 1u;
                for (size_t t = cum_ends.size(); t > 1u; t >>= 1) ++probes;
                if (!ctx.charge(probes)) return false;
                auto begin_it = (hint < cum_ends.size() && byte_start >= cum_ends[hint])
                                    ? (cum_ends.begin() + (ptrdiff_t)hint)
                                    : cum_ends.begin();
                auto it = std::upper_bound(begin_it, cum_ends.end(), byte_start);
                idx = (size_t)(it - cum_ends.begin());
            }
            while (idx < cum_ends.size()) {
                if (!ctx.charge(1u)) return false;
                const size_t seg_start = (idx == 0u) ? 0u : cum_ends[idx - 1u];
                const size_t seg_end   = cum_ends[idx];
                if (seg_start >= byte_end) break;
                const size_t lo = std::max(seg_start, byte_start);
                const size_t hi = std::min(seg_end, byte_end);
                if (hi > lo) {
                    const auto& sg = src->str_segs[idx];
                    append_jinja_seg(dst, std::string_view(sg.text.data() + (lo - seg_start), hi - lo),
                                     sg.allow_special);
                }
                hint = idx;
                if (seg_end >= byte_end) break;
                ++idx;
            }
            return true;
        }

        bool slice_val(size_t byte_start, size_t byte_len, JinjaVal& out, EvalCtx& ctx) {
            std::vector<JinjaSegment> segs;
            if (!append_range(byte_start, byte_len, segs, ctx)) return false;
            out = JinjaVal::make_segmented_str(std::move(segs));
            return true;
        }
    };

    /* Exact CPython float_divmod semantics for // and % including +/-inf, NaN, and signed zeros */
    static bool python_float_divmod(double vx, double wx, double& floordiv, double& mod, std::string& err) {
        if (wx == 0.0) {
            err = "division by zero in Jinja";
            return false;
        }
        if (std::isnan(vx) || std::isnan(wx) || std::isinf(vx)) {
            floordiv = std::numeric_limits<double>::quiet_NaN();
            mod      = std::numeric_limits<double>::quiet_NaN();
            return true;
        }
        if (std::isinf(wx)) {
            if (vx == 0.0) {
                floordiv = std::copysign(0.0, vx / wx);
                mod      = std::copysign(0.0, wx);
            } else if ((wx < 0.0) == (vx < 0.0)) {
                floordiv = 0.0;
                mod      = vx;
            } else {
                floordiv = -1.0;
                mod      = wx;
            }
            return true;
        }
        double m = std::fmod(vx, wx);
        double div = (vx - m) / wx;
        if (m != 0.0) {
            if ((wx < 0.0) != (m < 0.0)) {
                m += wx;
                div -= 1.0;
            }
        } else {
            m = std::copysign(0.0, wx);
        }
        double fl = 0.0;
        if (div != 0.0) {
            fl = std::floor(div);
            if (div - fl > 0.5) fl += 1.0;
        } else {
            fl = std::copysign(0.0, vx / wx);
        }
        floordiv = fl;
        mod = m;
        return true;
    }

    static bool emit_json_escaped_bounded(std::string_view sv, EvalCtx& ctx, std::string& out) {
        auto push_sv = [&](std::string_view s) -> bool {
            if (out.size() + s.size() > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(s.size())) {
                if (ctx.err.empty()) ctx.err = "Jinja tojson output exceeded maximum size";
                return false;
            }
            out.append(s.data(), s.size());
            return true;
        };
        if (!ctx.charge(1u + sv.size() / 64u)) return false;
        if (!push_sv("\"")) return false;
        size_t chunk_start = 0u;
        for (size_t i = 0u; i < sv.size(); ++i) {
            unsigned char c = (unsigned char)sv[i];
            if (c >= 0x20u && c != '"' && c != '\\') continue;
            if (i > chunk_start) {
                if (!push_sv(sv.substr(chunk_start, i - chunk_start))) return false;
            }
            switch (c) {
                case '"':  if (!push_sv("\\\"")) return false; break;
                case '\\': if (!push_sv("\\\\")) return false; break;
                case '\b': if (!push_sv("\\b"))  return false; break;
                case '\f': if (!push_sv("\\f"))  return false; break;
                case '\n': if (!push_sv("\\n"))  return false; break;
                case '\r': if (!push_sv("\\r"))  return false; break;
                case '\t': if (!push_sv("\\t"))  return false; break;
                default: {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    if (!push_sv(buf)) return false;
                    break;
                }
            }
            chunk_start = i + 1u;
        }
        if (chunk_start < sv.size()) {
            if (!push_sv(sv.substr(chunk_start))) return false;
        }
        return push_sv("\"");
    }

    static bool bounded_utf8_offsets(std::string_view s, EvalCtx& ctx, std::vector<size_t>& offsets) {
        offsets.clear();
        const size_t n = s.size();
        if (!ctx.charge(1u + n / 64u)) return false;
        const size_t cp_count = utf8_codepoint_count(s);
        if (!ctx.charge_bytes((cp_count + 1u) * sizeof(size_t))) return false;
        offsets.reserve(cp_count + 1u);
        size_t i = 0u;
        while (i < n) {
            offsets.push_back(i);
            size_t slen = utf8_valid_seq_len(s, i);
            i += (slen > 0u) ? slen : 1u;
        }
        offsets.push_back(n);
        return true;
    }

    static bool bounded_to_json(const JinjaVal& val, EvalCtx& ctx, std::string& out,
                                bool python_spacing, bool sort_keys, int indent, int level) {
        if (!ctx.charge(1u)) return false;
        if (level > EvalCtx::MAX_DEPTH) { ctx.err = "Jinja tojson recursion depth exceeded"; return false; }
        auto emit = [&](std::string_view sv) -> bool {
            if (out.size() + sv.size() > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(sv.size())) {
                if (ctx.err.empty()) ctx.err = "Jinja tojson output exceeded maximum size";
                return false;
            }
            out.append(sv.data(), sv.size());
            return true;
        };
        const char* item_sep = python_spacing ? ", " : ",";
        const char* kv_sep   = python_spacing ? ": " : ":";
        switch (val.kind) {
            case JinjaVal::UNDEF:
            case JinjaVal::NONE:  return emit("null");
            case JinjaVal::BOOL:  return emit(val.bval ? "true" : "false");
            case JinjaVal::INT:   return emit(std::to_string(val.ival));
            case JinjaVal::FLOAT: {
                if (!std::isfinite(val.fval)) return emit("null");
                char buf[64];
                snprintf(buf, sizeof(buf), "%.17g", val.fval);
                std::string s(buf);
                if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
                    s += ".0";
                }
                return emit(s);
            }
            case JinjaVal::STR: {
                return emit_json_escaped_bounded(val.sval, ctx, out);
            }
            case JinjaVal::LIST: {
                if (!val.lval || val.lval->empty()) return emit("[]");
                if (!emit("[")) return false;
                for (size_t i = 0; i < val.lval->size(); ++i) {
                    if (i > 0) { if (!emit(indent >= 0 ? ",\n" : item_sep)) return false; }
                    else if (indent >= 0) { if (!emit("\n")) return false; }
                    if (indent >= 0) {
                        std::string pad((size_t)(indent * (level + 1)), ' ');
                        if (!emit(pad)) return false;
                    }
                    if (!bounded_to_json((*val.lval)[i], ctx, out, python_spacing, sort_keys, indent, level + 1)) return false;
                }
                if (indent >= 0) {
                    std::string pad((size_t)(indent * level), ' ');
                    if (!emit("\n") || !emit(pad)) return false;
                }
                return emit("]");
            }
            case JinjaVal::DICT:
            case JinjaVal::NAMESPACE: {
                if (!val.dval || val.dval->entries.empty()) return emit("{}");
                std::vector<const std::pair<std::string, JinjaVal>*> items;
                items.reserve(val.dval->entries.size());
                for (const auto& kv : val.dval->entries) items.push_back(&kv);
                if (sort_keys) {
                    if (!ctx.charge(items.size())) return false;
                    std::stable_sort(items.begin(), items.end(), [](const auto* a, const auto* b) {
                        return a->first < b->first;
                    });
                }
                if (!emit("{")) return false;
                for (size_t i = 0; i < items.size(); ++i) {
                    if (i > 0) { if (!emit(indent >= 0 ? ",\n" : item_sep)) return false; }
                    else if (indent >= 0) { if (!emit("\n")) return false; }
                    if (indent >= 0) {
                        std::string pad((size_t)(indent * (level + 1)), ' ');
                        if (!emit(pad)) return false;
                    }
                    if (!emit_json_escaped_bounded(items[i]->first, ctx, out) || !emit(kv_sep)) return false;
                    if (!bounded_to_json(items[i]->second, ctx, out, python_spacing, sort_keys, indent, level + 1)) return false;
                }
                if (indent >= 0) {
                    std::string pad((size_t)(indent * level), ' ');
                    if (!emit("\n") || !emit(pad)) return false;
                }
                return emit("}");
            }
            case JinjaVal::MACRO: return emit("null");
        }
        return emit("null");
    }

    static bool bounded_to_string(const JinjaVal& val, EvalCtx& ctx, std::string& out) {
        out.clear();
        switch (val.kind) {
            case JinjaVal::UNDEF: return true;
            case JinjaVal::NONE:  out = "None"; return true;
            case JinjaVal::BOOL:  out = val.bval ? "True" : "False"; return true;
            case JinjaVal::INT:   out = std::to_string(val.ival); return true;
            case JinjaVal::FLOAT: {
                char buf[64];
                snprintf(buf, sizeof(buf), "%.17g", val.fval);
                out = buf;
                return true;
            }
            case JinjaVal::STR:
                if (!ctx.charge(1u + val.sval.size() / 64u) || !ctx.charge_bytes(val.sval.size())) return false;
                out = val.sval;
                return true;
            case JinjaVal::LIST:
            case JinjaVal::DICT:
            case JinjaVal::NAMESPACE:
                return bounded_to_json(val, ctx, out, true, false, -1, 0);
            case JinjaVal::MACRO:
                out = "<macro>";
                return true;
        }
        return true;
    }

    static bool bounded_to_segments(const JinjaVal& val, EvalCtx& ctx, std::vector<JinjaSegment>& out) {
        out.clear();
        if (val.kind == JinjaVal::STR) {
            if (!ctx.charge(1u + val.sval.size() / 64u) || !ctx.charge_bytes(val.sval.size())) return false;
            if (!val.str_segs.empty()) {
                append_jinja_segs(out, val.str_segs);
            } else {
                append_jinja_seg(out, val.sval, val.str_allow_special);
            }
            return true;
        }
        std::string s;
        if (!bounded_to_string(val, ctx, s)) return false;
        if (!s.empty()) append_jinja_seg(out, s, false);
        return true;
    }

    static bool bounded_jinja_equals(const JinjaVal& a, const JinjaVal& b, EvalCtx& ctx, bool& res, int depth = 0) {
        if (!ctx.charge(1u)) return false;
        if (depth > EvalCtx::MAX_DEPTH) {
            ctx.err = "Jinja equality comparison depth exceeded";
            return false;
        }
        if (a.kind == JinjaVal::UNDEF && b.kind == JinjaVal::UNDEF) { res = true; return true; }
        if (a.kind == JinjaVal::NONE && b.kind == JinjaVal::NONE) { res = true; return true; }
        if ((a.kind == JinjaVal::INT || a.kind == JinjaVal::FLOAT || a.kind == JinjaVal::BOOL) &&
            (b.kind == JinjaVal::INT || b.kind == JinjaVal::FLOAT || b.kind == JinjaVal::BOOL)) {
            if (a.kind == JinjaVal::BOOL && b.kind == JinjaVal::BOOL) { res = (a.bval == b.bval); return true; }
            if (a.kind == JinjaVal::INT && b.kind == JinjaVal::INT) { res = (a.ival == b.ival); return true; }
            res = (a.as_double() == b.as_double());
            return true;
        }
        if (a.kind != b.kind) { res = false; return true; }
        if (a.kind == JinjaVal::STR) {
            if (!ctx.charge(a.sval.size() / 64u)) return false;
            res = (a.sval == b.sval);
            return true;
        }
        if (a.kind == JinjaVal::LIST) {
            if (!a.lval || !b.lval || a.lval->size() != b.lval->size()) { res = false; return true; }
            for (size_t i = 0; i < a.lval->size(); ++i) {
                bool eq = false;
                if (!bounded_jinja_equals((*a.lval)[i], (*b.lval)[i], ctx, eq, depth + 1)) return false;
                if (!eq) { res = false; return true; }
            }
            res = true;
            return true;
        }
        if (a.kind == JinjaVal::DICT) {
            if (!a.dval || !b.dval || a.dval->entries.size() != b.dval->entries.size()) { res = false; return true; }
            const size_t n = a.dval->entries.size();
            if (n > 16u) {
                /* Deterministic O(n log n) sort-and-merge (zero hash-collision worst case) */
                using EntryRef = std::pair<std::string_view, const JinjaVal*>;
                size_t logn = 1u;
                for (size_t t = n; t > 1u; t >>= 1) ++logn;
                if (!ctx.charge_bytes(2u * n * sizeof(EntryRef))) return false;
                for (const auto& kv : a.dval->entries) {
                    if (!ctx.charge(logn * (1u + kv.first.size() / 64u))) return false;
                }
                for (const auto& kv : b.dval->entries) {
                    if (!ctx.charge(logn * (1u + kv.first.size() / 64u))) return false;
                }
                std::vector<EntryRef> a_items, b_items;
                a_items.reserve(n);
                b_items.reserve(n);
                for (const auto& kv : a.dval->entries) a_items.emplace_back(kv.first, &kv.second);
                for (const auto& kv : b.dval->entries) b_items.emplace_back(kv.first, &kv.second);
                auto key_cmp = [](const EntryRef& x, const EntryRef& y) { return x.first < y.first; };
                std::sort(a_items.begin(), a_items.end(), key_cmp);
                std::sort(b_items.begin(), b_items.end(), key_cmp);
                for (size_t i = 0u; i < n; ++i) {
                    if (!ctx.charge(1u + std::min(a_items[i].first.size(), b_items[i].first.size()) / 64u)) return false;
                    if (a_items[i].first != b_items[i].first) { res = false; return true; }
                    bool eq = false;
                    if (!bounded_jinja_equals(*a_items[i].second, *b_items[i].second, ctx, eq, depth + 1)) return false;
                    if (!eq) { res = false; return true; }
                }
            } else {
                for (const auto& kv : a.dval->entries) {
                    const JinjaVal* bv = nullptr;
                    for (const auto& bkv : b.dval->entries) {
                        if (!ctx.charge(1u + std::min(kv.first.size(), bkv.first.size()) / 64u)) return false;
                        if (bkv.first == kv.first) { bv = &bkv.second; break; }
                    }
                    if (!bv) { res = false; return true; }
                    bool eq = false;
                    if (!bounded_jinja_equals(kv.second, *bv, ctx, eq, depth + 1)) return false;
                    if (!eq) { res = false; return true; }
                }
            }
            res = true;
            return true;
        }
        res = false;
        return true;
    }

    static bool bounded_jinja_compare(const JinjaVal& a, const JinjaVal& b, EvalCtx& ctx, int& res, int depth = 0) {
        if (!ctx.charge(1u)) return false;
        if (depth > EvalCtx::MAX_DEPTH) {
            ctx.err = "Jinja comparison depth exceeded";
            return false;
        }
        if ((a.kind == JinjaVal::INT || a.kind == JinjaVal::FLOAT || a.kind == JinjaVal::BOOL) &&
            (b.kind == JinjaVal::INT || b.kind == JinjaVal::FLOAT || b.kind == JinjaVal::BOOL)) {
            if (a.kind == JinjaVal::INT && b.kind == JinjaVal::INT) {
                res = (a.ival < b.ival) ? -1 : (a.ival > b.ival ? 1 : 0);
                return true;
            }
            double da = a.as_double(), db = b.as_double();
            res = (da < db) ? -1 : (da > db ? 1 : 0);
            return true;
        }
        if (a.kind == JinjaVal::STR && b.kind == JinjaVal::STR) {
            if (!ctx.charge(std::min(a.sval.size(), b.sval.size()) / 64u)) return false;
            res = (a.sval < b.sval) ? -1 : (a.sval > b.sval ? 1 : 0);
            return true;
        }
        if (a.kind == JinjaVal::NONE && b.kind == JinjaVal::NONE) { res = 0; return true; }
        if (a.kind == JinjaVal::NONE) { res = -1; return true; }
        if (b.kind == JinjaVal::NONE) { res = 1; return true; }
        std::string sa, sb;
        if (!bounded_to_string(a, ctx, sa) || !bounded_to_string(b, ctx, sb)) return false;
        res = (sa < sb) ? -1 : (sa > sb ? 1 : 0);
        return true;
    }

    static bool eval_binary_add(const JinjaVal& l, const JinjaVal& r, EvalCtx& ctx, JinjaVal& out) {
        if (l.kind == JinjaVal::LIST && r.kind == JinjaVal::LIST && l.lval && r.lval) {
            const size_t ntot = l.lval->size() + r.lval->size();
            if (ntot > EvalCtx::MAX_LIST_LEN) {
                ctx.err = "Jinja list concatenation exceeded maximum size";
                return false;
            }
            if (!charge_list_copy(*l.lval, ctx) || !charge_list_copy(*r.lval, ctx)) return false;
            std::vector<JinjaVal> res;
            res.reserve(ntot);
            res.insert(res.end(), l.lval->begin(), l.lval->end());
            res.insert(res.end(), r.lval->begin(), r.lval->end());
            out = JinjaVal::make_list(std::move(res));
            return true;
        }
        if (l.kind == JinjaVal::STR || r.kind == JinjaVal::STR) {
            std::vector<JinjaSegment> lsegs, rsegs;
            if (!bounded_to_segments(l, ctx, lsegs) || !bounded_to_segments(r, ctx, rsegs)) return false;
            size_t tot = 0u;
            for (const auto& s : lsegs) tot += s.text.size();
            for (const auto& s : rsegs) tot += s.text.size();
            if (tot > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(tot)) {
                if (ctx.err.empty()) ctx.err = "Jinja string concatenation exceeded maximum size";
                return false;
            }
            append_jinja_segs(lsegs, rsegs);
            out = JinjaVal::make_segmented_str(std::move(lsegs));
            return true;
        }
        if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) {
            __int128 sum = (__int128)l.ival + (__int128)r.ival;
            if (sum < (__int128)std::numeric_limits<int64_t>::min() ||
                sum > (__int128)std::numeric_limits<int64_t>::max()) {
                ctx.err = "integer overflow in Jinja '+'";
                return false;
            }
            out = JinjaVal::make_int((int64_t)sum);
            return true;
        }
        out = JinjaVal::make_float(l.as_double() + r.as_double());
        return true;
    }

    /* Safe O(1)-amortized in-place list append for `{% set x = x + rhs %}` and
     * `{% set ns.attr = ns.attr + rhs %}`:
     * - Evaluates rhs EXACTLY ONCE (never re-evaluates on non-list fallback).
     * - Re-looks up the target slot AFTER evaluating rhs (immune to vector reallocation by macros).
     * - Verifies unique ownership and non-aliasing after releasing our temporary LHS snapshot. */
    template <typename LookupFn, typename StoreFn>
    bool exec_inplace_add_or_eval(LookupFn&& lookup_slot, StoreFn&& store_val,
                                  const JinjaExpr& add_expr, EvalCtx& ctx, bool& handled) const {
        handled = false;
        JinjaVal* existing = lookup_slot();
        if (!existing || existing->kind != JinjaVal::LIST || !existing->lval ||
            existing->lval.use_count() != 1) {
            return true;
        }
        /* Snapshot LHS before evaluating RHS (keeps exact left-to-right semantics & readability during RHS). */
        JinjaVal lhs_snap = *existing;
        const std::vector<JinjaVal>* orig_ptr = lhs_snap.lval.get();
        JinjaVal rhs;
        if (!eval_expr(*add_expr.rhs, ctx, rhs)) return false;

        /* Re-lookup target slot AFTER rhs evaluation so any dict reallocation cannot dangle! */
        JinjaVal* cur_slot = lookup_slot();
        if (rhs.kind == JinjaVal::LIST && rhs.lval &&
            cur_slot && cur_slot->kind == JinjaVal::LIST && cur_slot->lval.get() == orig_ptr) {
            const size_t cur_n = cur_slot->lval->size();
            const size_t add_n = rhs.lval->size();
            if (cur_n + add_n > EvalCtx::MAX_LIST_LEN) {
                ctx.err = "Jinja list exceeded maximum length";
                return false;
            }
            lhs_snap.lval.reset(); /* Drop our temporary ref so unique ownership check sees true refcount */
            if (cur_slot->lval.use_count() == 1 && rhs.lval.get() != cur_slot->lval.get()) {
                if (!charge_list_copy(*rhs.lval, ctx)) return false;
                for (const auto& el : *rhs.lval) {
                    if (el.kind == JinjaVal::LIST || el.kind == JinjaVal::DICT || el.kind == JinjaVal::NAMESPACE) {
                        ctx.mutated_lists.push_back(cur_slot->lval);
                        break;
                    }
                }
                cur_slot->lval->insert(cur_slot->lval->end(), rhs.lval->begin(), rhs.lval->end());
                handled = true;
                return true;
            }
            /* Aliased (`a = a + a` or macro captured a ref): allocate fresh list without re-evaluating rhs */
            if (!charge_list_copy(*cur_slot->lval, ctx) || !charge_list_copy(*rhs.lval, ctx)) return false;
            std::vector<JinjaVal> res;
            res.reserve(cur_n + add_n);
            res.insert(res.end(), cur_slot->lval->begin(), cur_slot->lval->end());
            res.insert(res.end(), rhs.lval->begin(), rhs.lval->end());
            store_val(JinjaVal::make_list(std::move(res)));
            handled = true;
            return true;
        }
        /* RHS was non-list or target was reassigned during RHS: finish add using already-evaluated lhs_snap & rhs */
        JinjaVal res;
        if (!eval_binary_add(lhs_snap, rhs, ctx, res)) return false;
        store_val(std::move(res));
        handled = true;
        return true;
    }

    bool exec_stmts(const std::vector<std::unique_ptr<JinjaStmt>>& stmts, EvalCtx& ctx,
                    std::vector<JinjaSegment>& out_segs, size_t& out_bytes) const {
        for (const auto& st : stmts) {
            if (!ctx.charge(1u)) return false;
            switch (st->kind) {
                case JinjaStmt::TEXT:
                    if (out_bytes + st->text.size() > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(st->text.size())) {
                        if (ctx.err.empty()) ctx.err = "Jinja output exceeded maximum size";
                        return false;
                    }
                    append_jinja_seg(out_segs, st->text, true);
                    out_bytes += st->text.size();
                    break;
                case JinjaStmt::OUTPUT: {
                    JinjaVal v;
                    if (!eval_expr(*st->expr, ctx, v)) return false;
                    std::vector<JinjaSegment> segs;
                    if (!bounded_to_segments(v, ctx, segs)) return false;
                    size_t added = 0u;
                    for (const auto& s : segs) added += s.text.size();
                    if (out_bytes + added > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(added)) {
                        if (ctx.err.empty()) ctx.err = "Jinja output exceeded maximum size";
                        return false;
                    }
                    append_jinja_segs(out_segs, segs);
                    out_bytes += added;
                    break;
                }
                case JinjaStmt::IF: {
                    bool matched = false;
                    for (const auto& br : st->branches) {
                        JinjaVal cv;
                        if (!eval_expr(*br.first, ctx, cv)) return false;
                        if (cv.truthy()) {
                            if (!exec_stmts(br.second, ctx, out_segs, out_bytes)) return false;
                            matched = true;
                            break;
                        }
                    }
                    if (!matched && !st->else_body.empty()) {
                        if (!exec_stmts(st->else_body, ctx, out_segs, out_bytes)) return false;
                    }
                    break;
                }
                case JinjaStmt::FOR: {
                    JinjaVal seq;
                    if (!eval_expr(*st->expr, ctx, seq)) return false;
                    std::vector<JinjaVal> items;
                    if (seq.kind == JinjaVal::LIST && seq.lval) {
                        if (!charge_list_copy(*seq.lval, ctx)) return false;
                        items = *seq.lval;
                    } else if (seq.kind == JinjaVal::DICT && seq.dval) {
                        const size_t n = seq.dval->entries.size();
                        if (!ctx.charge(n)) return false;
                        for (const auto& kv : seq.dval->entries) {
                            if (!ctx.charge_bytes(sizeof(JinjaVal) + kv.first.size())) return false;
                        }
                        items.reserve(n);
                        for (const auto& kv : seq.dval->entries) {
                            items.push_back(JinjaVal::make_str(kv.first, false));
                        }
                    } else if (seq.kind == JinjaVal::STR) {
                        std::vector<size_t> offs;
                        if (!bounded_utf8_offsets(seq.sval, ctx, offs)) return false;
                        const size_t ncp = offs.size() - 1u;
                        if (ncp > EvalCtx::MAX_LIST_LEN) {
                            ctx.err = "Jinja string iteration exceeded maximum length";
                            return false;
                        }
                        if (!ctx.charge(ncp) || !ctx.charge_bytes(seq.sval.size() + ncp * sizeof(JinjaVal))) return false;
                        JinjaSegIndex seg_idx;
                        if (!seg_idx.init(seq, ctx)) return false;
                        items.reserve(ncp);
                        for (size_t i = 0u; i < ncp; ++i) {
                            JinjaVal ch;
                            if (!seg_idx.slice_val(offs[i], offs[i + 1u] - offs[i], ch, ctx)) return false;
                            items.push_back(std::move(ch));
                        }
                    }
                    if (items.empty()) {
                        if (!exec_stmts(st->else_body, ctx, out_segs, out_bytes)) return false;
                        break;
                    }
                    ctx.scopes.emplace_back();
                    const size_t total = items.size();
                    for (size_t idx = 0; idx < total; ++idx) {
                        if (!ctx.charge(1u)) { ctx.pop_scope(); return false; }
                        JinjaDict loop_d;
                        loop_d.set("index",     JinjaVal::make_int((int64_t)idx + 1));
                        loop_d.set("index0",    JinjaVal::make_int((int64_t)idx));
                        loop_d.set("revindex",  JinjaVal::make_int((int64_t)(total - idx)));
                        loop_d.set("revindex0", JinjaVal::make_int((int64_t)(total - idx - 1)));
                        loop_d.set("first",     JinjaVal::make_bool(idx == 0));
                        loop_d.set("last",      JinjaVal::make_bool(idx + 1 == total));
                        loop_d.set("length",    JinjaVal::make_int((int64_t)total));
                        ctx.set_local("loop", JinjaVal::make_dict(std::move(loop_d)));
                        if (!st->target2.empty()) {
                            if (items[idx].kind == JinjaVal::LIST && items[idx].lval && items[idx].lval->size() >= 2) {
                                ctx.set_local(st->target1, (*items[idx].lval)[0]);
                                ctx.set_local(st->target2, (*items[idx].lval)[1]);
                            } else {
                                ctx.pop_scope();
                                ctx.err = "cannot unpack non-pair in {% for k, v %}";
                                return false;
                            }
                        } else {
                            ctx.set_local(st->target1, items[idx]);
                        }
                        if (!exec_stmts(st->body, ctx, out_segs, out_bytes)) { ctx.pop_scope(); return false; }
                    }
                    ctx.pop_scope();
                    break;
                }
                case JinjaStmt::SET: {
                    /* Safe O(1) append fast path for `{% set x = x + rhs %}` (re-looks up slot after rhs, single eval) */
                    if (st->expr->kind == JinjaExpr::BINARY && st->expr->op == "+" &&
                        st->expr->lhs->kind == JinjaExpr::VAR && st->expr->lhs->name == st->target1) {
                        bool handled = false;
                        if (!exec_inplace_add_or_eval(
                                [&]() -> JinjaVal* { return ctx.scopes.back().find_mut(st->target1); },
                                [&](JinjaVal nv) { ctx.set_local(st->target1, std::move(nv)); },
                                *st->expr, ctx, handled)) {
                            return false;
                        }
                        if (handled) break;
                    }
                    JinjaVal v;
                    if (!eval_expr(*st->expr, ctx, v)) return false;
                    ctx.set_local(st->target1, std::move(v));
                    break;
                }
                case JinjaStmt::SET_ATTR: {
                    JinjaVal* obj = ctx.lookup_mut(st->target1);
                    if (!obj || (obj->kind != JinjaVal::NAMESPACE && obj->kind != JinjaVal::DICT) || !obj->dval) {
                        ctx.err = "cannot set attribute '" + st->target2 + "' on non-namespace '" + st->target1 + "'";
                        return false;
                    }
                    std::shared_ptr<JinjaDict> obj_dval = obj->dval;
                    auto store_attr = [&](JinjaVal nv) {
                        if (nv.kind == JinjaVal::LIST || nv.kind == JinjaVal::DICT || nv.kind == JinjaVal::NAMESPACE) {
                            ctx.mutated_dicts.push_back(obj_dval);
                        }
                        obj_dval->set(st->target2, std::move(nv));
                    };
                    /* Safe O(1) append fast path for `{% set ns.attr = ns.attr + rhs %}` */
                    if (st->expr->kind == JinjaExpr::BINARY && st->expr->op == "+" &&
                        st->expr->lhs->kind == JinjaExpr::ATTR && st->expr->lhs->name == st->target2 &&
                        st->expr->lhs->lhs->kind == JinjaExpr::VAR && st->expr->lhs->lhs->name == st->target1) {
                        bool handled = false;
                        if (!exec_inplace_add_or_eval(
                                [&]() -> JinjaVal* { return obj_dval->find_mut(st->target2); },
                                store_attr, *st->expr, ctx, handled)) {
                            return false;
                        }
                        if (handled) break;
                    }
                    JinjaVal v;
                    if (!eval_expr(*st->expr, ctx, v)) return false;
                    store_attr(std::move(v));
                    break;
                }
                case JinjaStmt::SET_BLOCK: {
                    std::vector<JinjaSegment> cap_segs;
                    size_t cap_bytes = 0u;
                    if (!exec_stmts(st->body, ctx, cap_segs, cap_bytes)) return false;
                    ctx.set_local(st->target1, JinjaVal::make_segmented_str(std::move(cap_segs)));
                    break;
                }
                case JinjaStmt::MACRO:
                    if (st->macro_def) ctx.set_local(st->macro_def->name, JinjaVal::make_macro(st->macro_def.get()));
                    break;
                case JinjaStmt::GENERATION:
                    if (!exec_stmts(st->body, ctx, out_segs, out_bytes)) return false;
                    break;
            }
        }
        return true;
    }

    bool eval_args(const std::vector<JinjaCallArg>& args, EvalCtx& ctx,
                   std::vector<JinjaVal>& pos_args, JinjaDict& kw_args) const {
        for (const auto& a : args) {
            JinjaVal v;
            if (!eval_expr(*a.val, ctx, v)) return false;
            if (a.kw.empty()) pos_args.push_back(std::move(v));
            else kw_args.set(a.kw, std::move(v));
        }
        return true;
    }

    bool eval_test(const std::string& name, const JinjaVal& val, bool neg, EvalCtx& ctx, JinjaVal& out) const {
        bool res = false;
        if (name == "none")           res = (val.kind == JinjaVal::NONE);
        else if (name == "defined")   res = (val.kind != JinjaVal::UNDEF);
        else if (name == "undefined") res = (val.kind == JinjaVal::UNDEF);
        else if (name == "boolean")   res = (val.kind == JinjaVal::BOOL);
        else if (name == "string")    res = (val.kind == JinjaVal::STR);
        else if (name == "mapping")   res = (val.kind == JinjaVal::DICT || val.kind == JinjaVal::NAMESPACE);
        else if (name == "iterable")  res = (val.kind == JinjaVal::LIST || val.kind == JinjaVal::DICT || val.kind == JinjaVal::STR);
        else if (name == "sequence")  res = (val.kind == JinjaVal::LIST || val.kind == JinjaVal::STR);
        else if (name == "number")    res = (val.kind == JinjaVal::INT || val.kind == JinjaVal::FLOAT);
        else if (name == "integer")   res = (val.kind == JinjaVal::INT);
        else if (name == "float")     res = (val.kind == JinjaVal::FLOAT);
        else if (name == "true")      res = (val.kind == JinjaVal::BOOL && val.bval);
        else if (name == "false")     res = (val.kind == JinjaVal::BOOL && !val.bval);
        else if (name == "even")      res = (val.kind == JinjaVal::INT && (val.ival % 2 == 0));
        else if (name == "odd")       res = (val.kind == JinjaVal::INT && (val.ival % 2 != 0));
        else { ctx.err = "unsupported Jinja test: '" + name + "'"; return false; }
        out = JinjaVal::make_bool(neg ? !res : res);
        return true;
    }

    bool eval_filter(const std::string& name, const JinjaVal& val,
                     const std::vector<JinjaVal>& pargs, const JinjaDict& kwargs,
                     EvalCtx& ctx, JinjaVal& out) const {
        if (name == "tojson") {
            int indent = -1;
            bool sort_keys = false;
            if (const JinjaVal* iv = kwargs.find("indent")) {
                if (iv->kind == JinjaVal::INT) indent = (int)std::max<int64_t>(0, std::min<int64_t>(iv->ival, 16));
            }
            if (const JinjaVal* sk = kwargs.find("sort_keys")) sort_keys = sk->truthy();
            std::string json_out;
            if (!bounded_to_json(val, ctx, json_out, true, sort_keys, indent, 0)) return false;
            /* Serialized JSON values are always untrusted data (allow_special = false) */
            out = JinjaVal::make_str(std::move(json_out), false);
            return true;
        }
        if (name == "trim") {
            std::vector<JinjaSegment> segs;
            if (!bounded_to_segments(val, ctx, segs)) return false;
            out = JinjaVal::make_segmented_str(trim_segs(std::move(segs), true, true));
            return true;
        }
        if (name == "default" || name == "d") {
            JinjaVal def = pargs.empty() ? JinjaVal::make_str("", true) : pargs[0];
            bool as_bool = (pargs.size() >= 2 && pargs[1].truthy());
            if (const JinjaVal* bv = kwargs.find("boolean")) as_bool = bv->truthy();
            if (val.kind == JinjaVal::UNDEF || (as_bool && !val.truthy())) out = std::move(def);
            else out = val;
            return true;
        }
        if (name == "string") {
            if (val.kind == JinjaVal::STR) out = val;
            else {
                std::string s;
                if (!bounded_to_string(val, ctx, s)) return false;
                out = JinjaVal::make_str(std::move(s), false);
            }
            return true;
        }
        if (name == "int") {
            if (val.kind == JinjaVal::INT) out = val;
            else if (val.kind == JinjaVal::FLOAT) out = JinjaVal::make_int((int64_t)val.fval);
            else if (val.kind == JinjaVal::BOOL) out = JinjaVal::make_int(val.bval ? 1 : 0);
            else if (val.kind == JinjaVal::STR) out = JinjaVal::make_int(strtoll(val.sval.c_str(), nullptr, 10));
            else out = JinjaVal::make_int(0);
            return true;
        }
        if (name == "length") {
            /* Match Python len(): Unicode codepoints for strings, element count for list/dict */
            if (val.kind == JinjaVal::STR) out = JinjaVal::make_int((int64_t)utf8_codepoint_count(val.sval));
            else if (val.kind == JinjaVal::LIST && val.lval) out = JinjaVal::make_int((int64_t)val.lval->size());
            else if ((val.kind == JinjaVal::DICT || val.kind == JinjaVal::NAMESPACE) && val.dval)
                out = JinjaVal::make_int((int64_t)val.dval->entries.size());
            else out = JinjaVal::make_int(0);
            return true;
        }
        if (name == "items") {
            std::vector<JinjaVal> pairs;
            if ((val.kind == JinjaVal::DICT || val.kind == JinjaVal::NAMESPACE) && val.dval) {
                const size_t n = val.dval->entries.size();
                if (!ctx.charge(n)) return false;
                for (const auto& kv : val.dval->entries) {
                    if (!ctx.charge_bytes(sizeof(JinjaVal) * 2u + kv.first.size() + val_shallow_bytes(kv.second))) return false;
                }
                pairs.reserve(n);
                for (const auto& kv : val.dval->entries) {
                    pairs.push_back(JinjaVal::make_list({JinjaVal::make_str(kv.first, false), kv.second}));
                }
            }
            out = JinjaVal::make_list(std::move(pairs));
            return true;
        }
        if (name == "list") {
            if (val.kind == JinjaVal::LIST) out = val;
            else if (val.kind == JinjaVal::STR) {
                std::vector<size_t> offs;
                if (!bounded_utf8_offsets(val.sval, ctx, offs)) return false;
                const size_t ncp = offs.size() - 1u;
                if (ncp > EvalCtx::MAX_LIST_LEN) {
                    ctx.err = "Jinja string character list exceeded maximum length";
                    return false;
                }
                if (!ctx.charge(ncp) || !ctx.charge_bytes(val.sval.size() + ncp * sizeof(JinjaVal))) return false;
                JinjaSegIndex seg_idx;
                if (!seg_idx.init(val, ctx)) return false;
                std::vector<JinjaVal> cs;
                cs.reserve(ncp);
                for (size_t i = 0u; i < ncp; ++i) {
                    JinjaVal ch;
                    if (!seg_idx.slice_val(offs[i], offs[i + 1u] - offs[i], ch, ctx)) return false;
                    cs.push_back(std::move(ch));
                }
                out = JinjaVal::make_list(std::move(cs));
            } else if (val.kind == JinjaVal::DICT && val.dval) {
                const size_t n = val.dval->entries.size();
                if (!ctx.charge(n)) return false;
                for (const auto& kv : val.dval->entries) {
                    if (!ctx.charge_bytes(sizeof(JinjaVal) + kv.first.size())) return false;
                }
                std::vector<JinjaVal> ks;
                ks.reserve(n);
                for (const auto& kv : val.dval->entries) {
                    ks.push_back(JinjaVal::make_str(kv.first, false));
                }
                out = JinjaVal::make_list(std::move(ks));
            } else out = JinjaVal::make_list();
            return true;
        }
        if (name == "lower") {
            std::vector<JinjaSegment> segs;
            if (!bounded_to_segments(val, ctx, segs)) return false;
            for (auto& sg : segs) {
                for (char& c : sg.text) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            }
            out = JinjaVal::make_segmented_str(std::move(segs));
            return true;
        }
        if (name == "upper") {
            std::vector<JinjaSegment> segs;
            if (!bounded_to_segments(val, ctx, segs)) return false;
            for (auto& sg : segs) {
                for (char& c : sg.text) if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
            }
            out = JinjaVal::make_segmented_str(std::move(segs));
            return true;
        }
        if (name == "first") {
            if (val.kind == JinjaVal::LIST && val.lval && !val.lval->empty()) out = (*val.lval)[0];
            else if (val.kind == JinjaVal::STR && !val.sval.empty()) {
                size_t slen = utf8_valid_seq_len(val.sval, 0u);
                JinjaSegIndex seg_idx;
                if (!seg_idx.init(val, ctx)) return false;
                if (!seg_idx.slice_val(0u, slen ? slen : 1u, out, ctx)) return false;
            } else out = JinjaVal::make_undef();
            return true;
        }
        if (name == "last") {
            if (val.kind == JinjaVal::LIST && val.lval && !val.lval->empty()) out = val.lval->back();
            else if (val.kind == JinjaVal::STR && !val.sval.empty()) {
                if (!ctx.charge(1u + val.sval.size() / 64u)) return false;
                size_t last_start = 0u, i = 0u, n = val.sval.size();
                while (i < n) {
                    last_start = i;
                    size_t slen = utf8_valid_seq_len(val.sval, i);
                    i += (slen > 0u) ? slen : 1u;
                }
                JinjaSegIndex seg_idx;
                if (!seg_idx.init(val, ctx)) return false;
                if (!seg_idx.slice_val(last_start, n - last_start, out, ctx)) return false;
            } else out = JinjaVal::make_undef();
            return true;
        }
        if (name == "reverse") {
            if (val.kind == JinjaVal::LIST && val.lval) {
                if (!charge_list_copy(*val.lval, ctx)) return false;
                auto cp = *val.lval;
                std::reverse(cp.begin(), cp.end());
                out = JinjaVal::make_list(std::move(cp));
            } else {
                std::string s;
                if (!bounded_to_string(val, ctx, s)) return false;
                std::vector<size_t> offs;
                if (!bounded_utf8_offsets(s, ctx, offs)) return false;
                if (!ctx.charge_bytes(s.size())) return false;
                JinjaSegIndex seg_idx;
                if (val.kind == JinjaVal::STR && !seg_idx.init(val, ctx)) return false;
                std::vector<JinjaSegment> res_segs;
                for (size_t k = offs.size() - 1u; k > 0u; --k) {
                    const size_t lo = offs[k - 1u];
                    const size_t len = offs[k] - lo;
                    if (val.kind == JinjaVal::STR) {
                        if (!seg_idx.append_range(lo, len, res_segs, ctx)) return false;
                    } else {
                        append_jinja_seg(res_segs, std::string_view(s.data() + lo, len), false);
                    }
                }
                out = JinjaVal::make_segmented_str(std::move(res_segs));
            }
            return true;
        }
        if (name == "join") {
            std::vector<JinjaSegment> sep_segs;
            if (!pargs.empty()) {
                if (!bounded_to_segments(pargs[0], ctx, sep_segs)) return false;
            }
            size_t sep_len = 0u;
            for (const auto& s : sep_segs) sep_len += s.text.size();
            std::vector<JinjaSegment> res_segs;
            size_t total_bytes = 0u;
            if (val.kind == JinjaVal::LIST && val.lval) {
                const size_t n = val.lval->size();
                if (!ctx.charge(1u + n)) return false;
                for (size_t i = 0; i < n; ++i) {
                    if (i > 0u) {
                        if (total_bytes + sep_len > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(sep_len)) {
                            if (ctx.err.empty()) ctx.err = "Jinja join output exceeded maximum size";
                            return false;
                        }
                        append_jinja_segs(res_segs, sep_segs);
                        total_bytes += sep_len;
                    }
                    std::vector<JinjaSegment> esegs;
                    if (!bounded_to_segments((*val.lval)[i], ctx, esegs)) return false;
                    size_t elen = 0u;
                    for (const auto& s : esegs) elen += s.text.size();
                    if (total_bytes + elen > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(elen)) {
                        if (ctx.err.empty()) ctx.err = "Jinja join output exceeded maximum size";
                        return false;
                    }
                    append_jinja_segs(res_segs, esegs);
                    total_bytes += elen;
                }
            }
            out = JinjaVal::make_segmented_str(std::move(res_segs));
            return true;
        }
        if (name == "replace") {
            /* Linear O(|s| + |out|) bounded replacement preserving exact per-segment provenance */
            std::string s;
            if (!bounded_to_string(val, ctx, s)) return false;
            if (pargs.size() < 2) {
                out = val;
                return true;
            }
            std::string a;
            if (!bounded_to_string(pargs[0], ctx, a)) return false;
            std::vector<JinjaSegment> b_segs;
            if (!bounded_to_segments(pargs[1], ctx, b_segs)) return false;
            size_t b_len = 0u;
            for (const auto& sg : b_segs) b_len += sg.text.size();
            int64_t max_count = -1;
            if (pargs.size() >= 3 && pargs[2].kind == JinjaVal::INT) max_count = pargs[2].ival;

            JinjaSegIndex seg_idx;
            if (val.kind == JinjaVal::STR && !seg_idx.init(val, ctx)) return false;
            auto emit_src_span = [&](size_t start, size_t len, std::vector<JinjaSegment>& dst) -> bool {
                if (len == 0u) return true;
                if (val.kind == JinjaVal::STR) return seg_idx.append_range(start, len, dst, ctx);
                append_jinja_seg(dst, std::string_view(s.data() + start, len), false);
                return true;
            };

            std::vector<JinjaSegment> res_segs;
            size_t res_len = 0u;
            if (a.empty()) {
                /* Python "".replace("", b): insert b around every UTF-8 codepoint */
                std::vector<size_t> offs;
                if (!bounded_utf8_offsets(s, ctx, offs)) return false;
                const size_t ncp = offs.size() - 1u;
                int64_t done = 0;
                for (size_t i = 0; i <= ncp; ++i) {
                    if (!ctx.charge(1u)) return false;
                    if (max_count < 0 || done < max_count) {
                        if (res_len + b_len > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(b_len)) {
                            if (ctx.err.empty()) ctx.err = "Jinja replace output exceeded maximum size";
                            return false;
                        }
                        append_jinja_segs(res_segs, b_segs);
                        res_len += b_len;
                        ++done;
                    }
                    if (i < ncp) {
                        const size_t clen = offs[i + 1u] - offs[i];
                        if (res_len + clen > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(clen)) {
                            if (ctx.err.empty()) ctx.err = "Jinja replace output exceeded maximum size";
                            return false;
                        }
                        if (!emit_src_span(offs[i], clen, res_segs)) return false;
                        res_len += clen;
                    }
                }
            } else {
                size_t pos = 0u;
                int64_t done = 0;
                while (pos <= s.size()) {
                    if (!ctx.charge(1u)) return false;
                    size_t hit = (max_count < 0 || done < max_count) ? s.find(a, pos) : std::string::npos;
                    if (hit == std::string::npos) {
                        size_t tail_len = s.size() - pos;
                        if (res_len + tail_len > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(tail_len)) {
                            if (ctx.err.empty()) ctx.err = "Jinja replace output exceeded maximum size";
                            return false;
                        }
                        if (!emit_src_span(pos, tail_len, res_segs)) return false;
                        res_len += tail_len;
                        break;
                    }
                    size_t chunk_len = hit - pos;
                    if (res_len + chunk_len + b_len > EvalCtx::MAX_OUTPUT ||
                        !ctx.charge_bytes(chunk_len + b_len)) {
                        if (ctx.err.empty()) ctx.err = "Jinja replace output exceeded maximum size";
                        return false;
                    }
                    if (!emit_src_span(pos, chunk_len, res_segs)) return false;
                    append_jinja_segs(res_segs, b_segs);
                    res_len += chunk_len + b_len;
                    pos = hit + a.size();
                    ++done;
                }
            }
            out = JinjaVal::make_segmented_str(std::move(res_segs));
            return true;
        }
        if (name == "sort") {
            std::vector<JinjaVal> cp;
            if (val.kind == JinjaVal::LIST && val.lval) {
                const size_t n = val.lval->size();
                size_t logn = 1u;
                for (size_t t = n; t > 1u; t >>= 1) ++logn;
                if (!ctx.charge(n * logn) || !charge_list_copy(*val.lval, ctx)) return false;
                cp = *val.lval;
            }
            std::string attr;
            if (const JinjaVal* av = kwargs.find("attribute")) {
                if (!bounded_to_string(*av, ctx, attr)) return false;
            }
            bool rev = false;
            if (const JinjaVal* rv = kwargs.find("reverse")) rev = rv->truthy();
            auto get_key = [&](const JinjaVal& x) -> JinjaVal {
                if (attr.empty()) return x;
                if ((x.kind == JinjaVal::DICT || x.kind == JinjaVal::NAMESPACE) && x.dval) {
                    if (const JinjaVal* fv = x.dval->find(attr)) return *fv;
                }
                return JinjaVal::make_none();
            };
            bool sort_failed = false;
            std::stable_sort(cp.begin(), cp.end(), [&](const JinjaVal& a, const JinjaVal& b) {
                if (sort_failed) return false;
                int c = 0;
                if (!bounded_jinja_compare(get_key(a), get_key(b), ctx, c)) {
                    sort_failed = true;
                    return false;
                }
                return rev ? (c > 0) : (c < 0);
            });
            if (sort_failed) return false;
            out = JinjaVal::make_list(std::move(cp));
            return true;
        }
        if (name == "safe") {
            out = val;
            return true;
        }
        ctx.err = "unsupported Jinja filter: '" + name + "'";
        return false;
    }

    bool eval_expr(const JinjaExpr& e, EvalCtx& ctx, JinjaVal& out) const {
        if (!ctx.charge(1u)) return false;
        if (++ctx.depth > EvalCtx::MAX_DEPTH) {
            ctx.err = "Jinja recursion depth exceeded";
            return false;
        }
        struct DepthGuard { int& d; ~DepthGuard() { --d; } } dg{ctx.depth};

        switch (e.kind) {
            case JinjaExpr::LITERAL:
                out = e.lit;
                return true;
            case JinjaExpr::VAR: {
                if (const JinjaVal* v = ctx.lookup(e.name)) out = *v;
                else out = JinjaVal::make_undef();
                return true;
            }
            case JinjaExpr::LIST_LIT: {
                if (!ctx.charge_bytes(e.items.size() * sizeof(JinjaVal))) return false;
                std::vector<JinjaVal> items;
                items.reserve(e.items.size());
                for (const auto& it : e.items) {
                    JinjaVal v;
                    if (!eval_expr(*it, ctx, v)) return false;
                    items.push_back(std::move(v));
                }
                out = JinjaVal::make_list(std::move(items));
                return true;
            }
            case JinjaExpr::DICT_LIT: {
                if (!ctx.charge_bytes(e.dict_items.size() * (sizeof(std::string) + sizeof(JinjaVal)))) return false;
                JinjaDict d;
                for (const auto& kv : e.dict_items) {
                    JinjaVal k, v;
                    if (!eval_expr(*kv.first, ctx, k)) return false;
                    if (!eval_expr(*kv.second, ctx, v)) return false;
                    std::string ks;
                    if (!bounded_to_string(k, ctx, ks)) return false;
                    d.set(std::move(ks), std::move(v));
                }
                out = JinjaVal::make_dict(std::move(d));
                return true;
            }
            case JinjaExpr::UNARY: {
                JinjaVal v;
                if (!eval_expr(*e.lhs, ctx, v)) return false;
                if (e.op == "not") { out = JinjaVal::make_bool(!v.truthy()); return true; }
                if (e.op == "-") {
                    if (v.kind == JinjaVal::INT) {
                        if (v.ival == std::numeric_limits<int64_t>::min()) {
                            ctx.err = "integer overflow in unary minus";
                            return false;
                        }
                        out = JinjaVal::make_int(-v.ival);
                    } else out = JinjaVal::make_float(-v.as_double());
                    return true;
                }
                if (e.op == "+") { out = v; return true; }
                ctx.err = "unknown unary op";
                return false;
            }
            case JinjaExpr::TERNARY: {
                JinjaVal cv;
                if (!eval_expr(*e.lhs, ctx, cv)) return false;
                return eval_expr(cv.truthy() ? *e.rhs : *e.third, ctx, out);
            }
            case JinjaExpr::BINARY: {
                if (e.op == "or") {
                    JinjaVal l;
                    if (!eval_expr(*e.lhs, ctx, l)) return false;
                    if (l.truthy()) { out = std::move(l); return true; }
                    return eval_expr(*e.rhs, ctx, out);
                }
                if (e.op == "and") {
                    JinjaVal l;
                    if (!eval_expr(*e.lhs, ctx, l)) return false;
                    if (!l.truthy()) { out = std::move(l); return true; }
                    return eval_expr(*e.rhs, ctx, out);
                }
                JinjaVal l, r;
                if (!eval_expr(*e.lhs, ctx, l)) return false;
                if (!eval_expr(*e.rhs, ctx, r)) return false;
                if (e.op == "==" || e.op == "!=") {
                    bool eq = false;
                    if (!bounded_jinja_equals(l, r, ctx, eq)) return false;
                    out = JinjaVal::make_bool(e.op == "==" ? eq : !eq);
                    return true;
                }
                if (e.op == "<" || e.op == "<=" || e.op == ">" || e.op == ">=") {
                    int c = 0;
                    if (!bounded_jinja_compare(l, r, ctx, c)) return false;
                    bool b = (e.op == "<") ? (c < 0) : (e.op == "<=") ? (c <= 0) : (e.op == ">") ? (c > 0) : (c >= 0);
                    out = JinjaVal::make_bool(b);
                    return true;
                }
                if (e.op == "in") {
                    bool found = false;
                    if (r.kind == JinjaVal::LIST && r.lval) {
                        if (!ctx.charge(r.lval->size())) return false;
                        for (const auto& item : *r.lval) {
                            bool eq = false;
                            if (!bounded_jinja_equals(l, item, ctx, eq)) return false;
                            if (eq) { found = true; break; }
                        }
                    } else if ((r.kind == JinjaVal::DICT || r.kind == JinjaVal::NAMESPACE) && r.dval) {
                        std::string lk;
                        if (!bounded_to_string(l, ctx, lk)) return false;
                        found = (r.dval->find(lk) != nullptr);
                    } else if (r.kind == JinjaVal::STR && l.kind == JinjaVal::STR) {
                        if (!ctx.charge(1u + r.sval.size() / 64u)) return false;
                        found = (r.sval.find(l.sval) != std::string::npos);
                    }
                    out = JinjaVal::make_bool(e.negated ? !found : found);
                    return true;
                }
                if (e.op == "~") {
                    std::vector<JinjaSegment> lsegs, rsegs;
                    if (!bounded_to_segments(l, ctx, lsegs) || !bounded_to_segments(r, ctx, rsegs)) return false;
                    size_t tot = 0u;
                    for (const auto& s : lsegs) tot += s.text.size();
                    for (const auto& s : rsegs) tot += s.text.size();
                    if (tot > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(tot)) {
                        if (ctx.err.empty()) ctx.err = "Jinja string concatenation exceeded maximum size";
                        return false;
                    }
                    append_jinja_segs(lsegs, rsegs);
                    out = JinjaVal::make_segmented_str(std::move(lsegs));
                    return true;
                }
                if (e.op == "+") {
                    return eval_binary_add(l, r, ctx, out);
                }
                if (e.op == "-") {
                    if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) {
                        __int128 diff = (__int128)l.ival - (__int128)r.ival;
                        if (diff < (__int128)std::numeric_limits<int64_t>::min() ||
                            diff > (__int128)std::numeric_limits<int64_t>::max()) {
                            ctx.err = "integer overflow in Jinja '-'";
                            return false;
                        }
                        out = JinjaVal::make_int((int64_t)diff);
                    } else out = JinjaVal::make_float(l.as_double() - r.as_double());
                    return true;
                }
                if (e.op == "*") {
                    if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) {
                        __int128 prod = (__int128)l.ival * (__int128)r.ival;
                        if (prod < (__int128)std::numeric_limits<int64_t>::min() ||
                            prod > (__int128)std::numeric_limits<int64_t>::max()) {
                            ctx.err = "integer overflow in Jinja '*'";
                            return false;
                        }
                        out = JinjaVal::make_int((int64_t)prod);
                    } else out = JinjaVal::make_float(l.as_double() * r.as_double());
                    return true;
                }
                if (e.op == "/") {
                    double d = r.as_double();
                    if (d == 0.0) { ctx.err = "division by zero in Jinja"; return false; }
                    out = JinjaVal::make_float(l.as_double() / d);
                    return true;
                }
                if (e.op == "//") {
                    /* Exact Python floor division (CPython float_divmod for floats, floor toward -inf for ints) */
                    if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) {
                        if (r.ival == 0) { ctx.err = "division by zero in Jinja"; return false; }
                        if (l.ival == std::numeric_limits<int64_t>::min() && r.ival == -1) {
                            ctx.err = "integer overflow in floor division";
                            return false;
                        }
                        int64_t q = l.ival / r.ival;
                        int64_t rem = l.ival % r.ival;
                        if (rem != 0 && ((rem < 0) != (r.ival < 0))) --q;
                        out = JinjaVal::make_int(q);
                    } else if ((l.kind == JinjaVal::INT || l.kind == JinjaVal::FLOAT || l.kind == JinjaVal::BOOL) &&
                               (r.kind == JinjaVal::INT || r.kind == JinjaVal::FLOAT || r.kind == JinjaVal::BOOL)) {
                        double fl = 0.0, mod = 0.0;
                        if (!python_float_divmod(l.as_double(), r.as_double(), fl, mod, ctx.err)) return false;
                        out = JinjaVal::make_float(fl);
                    } else {
                        ctx.err = "unsupported '//' operands in Jinja";
                        return false;
                    }
                    return true;
                }
                if (e.op == "%") {
                    /* Exact Python modulo for both ints and floats (CPython float_divmod) */
                    if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) {
                        if (r.ival == 0) { ctx.err = "modulo by zero in Jinja"; return false; }
                        if (l.ival == std::numeric_limits<int64_t>::min() && r.ival == -1) {
                            out = JinjaVal::make_int(0);
                            return true;
                        }
                        int64_t rem = l.ival % r.ival;
                        if (rem != 0 && ((rem < 0) != (r.ival < 0))) rem += r.ival;
                        out = JinjaVal::make_int(rem);
                    } else if ((l.kind == JinjaVal::INT || l.kind == JinjaVal::FLOAT || l.kind == JinjaVal::BOOL) &&
                               (r.kind == JinjaVal::INT || r.kind == JinjaVal::FLOAT || r.kind == JinjaVal::BOOL)) {
                        double fl = 0.0, mod = 0.0;
                        if (!python_float_divmod(l.as_double(), r.as_double(), fl, mod, ctx.err)) return false;
                        out = JinjaVal::make_float(mod);
                    } else {
                        ctx.err = "unsupported '%' operands in Jinja";
                        return false;
                    }
                    return true;
                }
                ctx.err = "unsupported binary op: " + e.op;
                return false;
            }
            case JinjaExpr::ATTR: {
                JinjaVal obj;
                if (!eval_expr(*e.lhs, ctx, obj)) return false;
                if ((obj.kind == JinjaVal::DICT || obj.kind == JinjaVal::NAMESPACE) && obj.dval) {
                    if (const JinjaVal* v = obj.dval->find(e.name)) out = *v;
                    else out = JinjaVal::make_undef();
                    return true;
                }
                out = JinjaVal::make_undef();
                return true;
            }
            case JinjaExpr::INDEX: {
                JinjaVal obj, idx;
                if (!eval_expr(*e.lhs, ctx, obj)) return false;
                if (!eval_expr(*e.rhs, ctx, idx)) return false;
                if (obj.kind == JinjaVal::LIST && obj.lval && idx.kind == JinjaVal::INT) {
                    int64_t i = idx.ival;
                    if (i < 0) i += (int64_t)obj.lval->size();
                    if (i >= 0 && (size_t)i < obj.lval->size()) out = (*obj.lval)[(size_t)i];
                    else out = JinjaVal::make_undef();
                    return true;
                }
                if ((obj.kind == JinjaVal::DICT || obj.kind == JinjaVal::NAMESPACE) && obj.dval) {
                    std::string ik;
                    if (!bounded_to_string(idx, ctx, ik)) return false;
                    if (const JinjaVal* v = obj.dval->find(ik)) out = *v;
                    else out = JinjaVal::make_undef();
                    return true;
                }
                if (obj.kind == JinjaVal::STR && idx.kind == JinjaVal::INT) {
                    if (!ctx.charge(1u + obj.sval.size() / 64u)) return false;
                    const size_t ncp = utf8_codepoint_count(obj.sval);
                    int64_t i = idx.ival;
                    if (i < 0) i += (int64_t)ncp;
                    if (i >= 0 && (size_t)i < ncp) {
                        size_t pos = 0u, cur = 0u;
                        while (pos < obj.sval.size()) {
                            size_t slen = utf8_valid_seq_len(obj.sval, pos);
                            size_t step = (slen > 0u) ? slen : 1u;
                            if (cur == (size_t)i) {
                                JinjaSegIndex seg_idx;
                                if (!seg_idx.init(obj, ctx)) return false;
                                return seg_idx.slice_val(pos, step, out, ctx);
                            }
                            pos += step;
                            ++cur;
                        }
                    }
                    out = JinjaVal::make_undef();
                    return true;
                }
                out = JinjaVal::make_undef();
                return true;
            }
            case JinjaExpr::SLICE: {
                JinjaVal obj;
                if (!eval_expr(*e.lhs, ctx, obj)) return false;
                std::vector<size_t> str_offs;
                __int128 len = 0;
                if (obj.kind == JinjaVal::LIST && obj.lval) len = (__int128)obj.lval->size();
                else if (obj.kind == JinjaVal::STR) {
                    if (!bounded_utf8_offsets(obj.sval, ctx, str_offs)) return false;
                    len = (__int128)(str_offs.size() - 1u);
                }
                __int128 step = 1;
                if (!e.items.empty()) {
                    JinjaVal sv;
                    if (!eval_expr(*e.items[0], ctx, sv)) return false;
                    if (sv.kind == JinjaVal::INT) {
                        if (sv.ival == 0) {
                            ctx.err = "slice step cannot be zero";
                            return false;
                        }
                        step = (__int128)sv.ival;
                    } else if (sv.kind != JinjaVal::NONE && sv.kind != JinjaVal::UNDEF) {
                        ctx.err = "slice step must be an integer";
                        return false;
                    }
                }
                __int128 a = (step > 0) ? 0 : (len - 1);
                __int128 b = (step > 0) ? len : -1;
                if (e.rhs) {
                    JinjaVal av; if (!eval_expr(*e.rhs, ctx, av)) return false;
                    if (av.kind == JinjaVal::INT) { a = (__int128)av.ival; if (a < 0) a += len; }
                }
                if (e.third) {
                    JinjaVal bv; if (!eval_expr(*e.third, ctx, bv)) return false;
                    if (bv.kind == JinjaVal::INT) { b = (__int128)bv.ival; if (b < 0) b += len; }
                }
                auto clamp128 = [](__int128 x, __int128 lo, __int128 hi) -> __int128 {
                    return x < lo ? lo : (x > hi ? hi : x);
                };
                if (step > 0) {
                    a = clamp128(a, 0, len);
                    b = clamp128(b, 0, len);
                    const __int128 cnt128 = (b > a) ? (((b - a) + step - 1) / step) : 0;
                    const size_t cnt = (size_t)cnt128;
                    if (obj.kind == JinjaVal::LIST && obj.lval) {
                        if (!ctx.charge(cnt)) return false;
                        for (__int128 i = a; i < b; i += step) {
                            if (!ctx.charge_bytes(val_shallow_bytes((*obj.lval)[(size_t)i]))) return false;
                        }
                        std::vector<JinjaVal> res;
                        res.reserve(cnt);
                        for (__int128 i = a; i < b; i += step) res.push_back((*obj.lval)[(size_t)i]);
                        out = JinjaVal::make_list(std::move(res));
                    } else if (obj.kind == JinjaVal::STR) {
                        if (!ctx.charge(cnt)) return false;
                        JinjaSegIndex seg_idx;
                        if (!seg_idx.init(obj, ctx)) return false;
                        std::vector<JinjaSegment> res_segs;
                        size_t res_len = 0u;
                        for (__int128 i = a; i < b; i += step) {
                            const size_t lo = str_offs[(size_t)i];
                            const size_t slen = str_offs[(size_t)i + 1u] - lo;
                            if (res_len + slen > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(slen)) {
                                if (ctx.err.empty()) ctx.err = "Jinja slice exceeded maximum size";
                                return false;
                            }
                            if (!seg_idx.append_range(lo, slen, res_segs, ctx)) return false;
                            res_len += slen;
                        }
                        out = JinjaVal::make_segmented_str(std::move(res_segs));
                    } else out = JinjaVal::make_list();
                } else {
                    const __int128 nstep = -step; /* Safe in __int128 even when step == INT64_MIN */
                    a = clamp128(a, -1, len - 1);
                    b = clamp128(b, -1, len - 1);
                    const __int128 cnt128 = (a > b) ? (((a - b) + nstep - 1) / nstep) : 0;
                    const size_t cnt = (size_t)cnt128;
                    if (obj.kind == JinjaVal::LIST && obj.lval) {
                        if (!ctx.charge(cnt)) return false;
                        for (__int128 i = a; i > b; i += step) {
                            if (!ctx.charge_bytes(val_shallow_bytes((*obj.lval)[(size_t)i]))) return false;
                        }
                        std::vector<JinjaVal> res;
                        res.reserve(cnt);
                        for (__int128 i = a; i > b; i += step) res.push_back((*obj.lval)[(size_t)i]);
                        out = JinjaVal::make_list(std::move(res));
                    } else if (obj.kind == JinjaVal::STR) {
                        if (!ctx.charge(cnt)) return false;
                        JinjaSegIndex seg_idx;
                        if (!seg_idx.init(obj, ctx)) return false;
                        std::vector<JinjaSegment> res_segs;
                        size_t res_len = 0u;
                        for (__int128 i = a; i > b; i += step) {
                            const size_t lo = str_offs[(size_t)i];
                            const size_t slen = str_offs[(size_t)i + 1u] - lo;
                            if (res_len + slen > EvalCtx::MAX_OUTPUT || !ctx.charge_bytes(slen)) {
                                if (ctx.err.empty()) ctx.err = "Jinja slice exceeded maximum size";
                                return false;
                            }
                            if (!seg_idx.append_range(lo, slen, res_segs, ctx)) return false;
                            res_len += slen;
                        }
                        out = JinjaVal::make_segmented_str(std::move(res_segs));
                    } else out = JinjaVal::make_list();
                }
                return true;
            }
            case JinjaExpr::FILTER: {
                JinjaVal v;
                if (!eval_expr(*e.lhs, ctx, v)) return false;
                std::vector<JinjaVal> pargs;
                JinjaDict kwargs;
                if (!eval_args(e.args, ctx, pargs, kwargs)) return false;
                return eval_filter(e.name, v, pargs, kwargs, ctx, out);
            }
            case JinjaExpr::TEST: {
                JinjaVal v;
                if (!eval_expr(*e.lhs, ctx, v)) return false;
                return eval_test(e.name, v, e.negated, ctx, out);
            }
            case JinjaExpr::CALL: {
                std::vector<JinjaVal> pargs;
                JinjaDict kwargs;
                if (!eval_args(e.args, ctx, pargs, kwargs)) return false;

                if (e.lhs->kind == JinjaExpr::ATTR) {
                    JinjaVal obj;
                    if (!eval_expr(*e.lhs->lhs, ctx, obj)) return false;
                    const std::string& m = e.lhs->name;
                    if ((obj.kind == JinjaVal::DICT || obj.kind == JinjaVal::NAMESPACE) && obj.dval) {
                        if (m == "get") {
                            std::string key;
                            if (!pargs.empty()) {
                                if (!bounded_to_string(pargs[0], ctx, key)) return false;
                            }
                            if (const JinjaVal* v = obj.dval->find(key)) out = *v;
                            else if (pargs.size() >= 2) out = pargs[1];
                            else out = JinjaVal::make_none();
                            return true;
                        }
                        if (m == "items") return eval_filter("items", obj, {}, {}, ctx, out);
                        if (m == "keys") {
                            const size_t n = obj.dval->entries.size();
                            if (!ctx.charge(n)) return false;
                            for (const auto& kv : obj.dval->entries) {
                                if (!ctx.charge_bytes(sizeof(JinjaVal) + kv.first.size())) return false;
                            }
                            std::vector<JinjaVal> ks;
                            ks.reserve(n);
                            for (const auto& kv : obj.dval->entries) {
                                ks.push_back(JinjaVal::make_str(kv.first, false));
                            }
                            out = JinjaVal::make_list(std::move(ks));
                            return true;
                        }
                        if (m == "values") {
                            const size_t n = obj.dval->entries.size();
                            if (!ctx.charge(n)) return false;
                            for (const auto& kv : obj.dval->entries) {
                                if (!ctx.charge_bytes(val_shallow_bytes(kv.second))) return false;
                            }
                            std::vector<JinjaVal> vs;
                            vs.reserve(n);
                            for (const auto& kv : obj.dval->entries) {
                                vs.push_back(kv.second);
                            }
                            out = JinjaVal::make_list(std::move(vs));
                            return true;
                        }
                    }
                    if (obj.kind == JinjaVal::STR) {
                        if (m == "strip") {
                            std::vector<JinjaSegment> segs;
                            if (!bounded_to_segments(obj, ctx, segs)) return false;
                            out = JinjaVal::make_segmented_str(trim_segs(std::move(segs), true, true));
                            return true;
                        }
                        if (m == "lstrip") {
                            std::vector<JinjaSegment> segs;
                            if (!bounded_to_segments(obj, ctx, segs)) return false;
                            out = JinjaVal::make_segmented_str(trim_segs(std::move(segs), true, false));
                            return true;
                        }
                        if (m == "rstrip") {
                            std::vector<JinjaSegment> segs;
                            if (!bounded_to_segments(obj, ctx, segs)) return false;
                            out = JinjaVal::make_segmented_str(trim_segs(std::move(segs), false, true));
                            return true;
                        }
                        if (m == "startswith" && !pargs.empty()) {
                            std::string p;
                            if (!bounded_to_string(pargs[0], ctx, p)) return false;
                            out = JinjaVal::make_bool(obj.sval.size() >= p.size() && obj.sval.compare(0, p.size(), p) == 0);
                            return true;
                        }
                        if (m == "endswith" && !pargs.empty()) {
                            std::string p;
                            if (!bounded_to_string(pargs[0], ctx, p)) return false;
                            out = JinjaVal::make_bool(obj.sval.size() >= p.size() && obj.sval.compare(obj.sval.size() - p.size(), p.size(), p) == 0);
                            return true;
                        }
                        if (m == "lower") return eval_filter("lower", obj, {}, {}, ctx, out);
                        if (m == "upper") return eval_filter("upper", obj, {}, {}, ctx, out);
                        if (m == "replace") return eval_filter("replace", obj, pargs, kwargs, ctx, out);
                        if (m == "split") {
                            if (!ctx.charge(1u + obj.sval.size() / 64u)) return false;
                            std::vector<JinjaVal> parts;
                            std::string sep = " ";
                            if (!pargs.empty()) {
                                if (!bounded_to_string(pargs[0], ctx, sep)) return false;
                            }
                            if (sep.empty()) {
                                if (!ctx.charge_bytes(obj.sval.size() + sizeof(JinjaVal))) return false;
                                parts.push_back(obj);
                            } else {
                                JinjaSegIndex seg_idx;
                                if (!seg_idx.init(obj, ctx)) return false;
                                size_t pos = 0, p = 0;
                                while ((p = obj.sval.find(sep, pos)) != std::string::npos) {
                                    const size_t piece_len = p - pos;
                                    if (!ctx.charge(1u) || parts.size() >= EvalCtx::MAX_LIST_LEN ||
                                        !ctx.charge_bytes(piece_len + sizeof(JinjaVal))) {
                                        if (ctx.err.empty()) ctx.err = "Jinja split exceeded maximum list length";
                                        return false;
                                    }
                                    JinjaVal piece;
                                    if (!seg_idx.slice_val(pos, piece_len, piece, ctx)) return false;
                                    parts.push_back(std::move(piece));
                                    pos = p + sep.size();
                                }
                                const size_t tail_len = obj.sval.size() - pos;
                                if (!ctx.charge_bytes(tail_len + sizeof(JinjaVal))) return false;
                                JinjaVal tail;
                                if (!seg_idx.slice_val(pos, tail_len, tail, ctx)) return false;
                                parts.push_back(std::move(tail));
                            }
                            out = JinjaVal::make_list(std::move(parts));
                            return true;
                        }
                    }
                    if (obj.kind == JinjaVal::LIST && obj.lval && m == "append" && !pargs.empty()) {
                        if (obj.lval->size() >= EvalCtx::MAX_LIST_LEN || !ctx.charge_bytes(val_shallow_bytes(pargs[0]))) {
                            if (ctx.err.empty()) ctx.err = "Jinja list exceeded maximum length";
                            return false;
                        }
                        if (pargs[0].kind == JinjaVal::LIST || pargs[0].kind == JinjaVal::DICT ||
                            pargs[0].kind == JinjaVal::NAMESPACE) {
                            ctx.mutated_lists.push_back(obj.lval);
                        }
                        obj.lval->push_back(pargs[0]);
                        out = JinjaVal::make_none();
                        return true;
                    }
                    ctx.err = "unsupported Jinja method call '." + m + "()'";
                    return false;
                }

                if (e.lhs->kind == JinjaExpr::VAR) {
                    const std::string& fn = e.lhs->name;
                    if (fn == "namespace") {
                        out = JinjaVal::make_namespace(std::move(kwargs));
                        return true;
                    }
                    if (fn == "raise_exception") {
                        if (pargs.empty()) {
                            ctx.err = "Jinja template raised exception";
                        } else {
                            std::string msg;
                            if (bounded_to_string(pargs[0], ctx, msg)) ctx.err = std::move(msg);
                        }
                        return false;
                    }
                    if (fn == "len") {
                        JinjaVal arg = pargs.empty() ? JinjaVal::make_none() : pargs[0];
                        return eval_filter("length", arg, {}, {}, ctx, out);
                    }
                    if (fn == "range") {
                        int64_t a = 0, b = 0, step = 1;
                        if (pargs.size() == 1) b = pargs[0].ival;
                        else if (pargs.size() >= 2) { a = pargs[0].ival; b = pargs[1].ival; }
                        if (pargs.size() >= 3 && pargs[2].ival != 0) step = pargs[2].ival;
                        std::vector<JinjaVal> res;
                        for (__int128 i = a; (step > 0 ? i < b : i > b); i += step) {
                            if (!ctx.charge(1u) || res.size() >= EvalCtx::MAX_LIST_LEN ||
                                !ctx.charge_bytes(sizeof(JinjaVal))) {
                                if (ctx.err.empty()) ctx.err = "Jinja range exceeded maximum length";
                                return false;
                            }
                            res.push_back(JinjaVal::make_int((int64_t)i));
                        }
                        out = JinjaVal::make_list(std::move(res));
                        return true;
                    }
                }

                JinjaVal callee;
                if (!eval_expr(*e.lhs, ctx, callee)) return false;
                if (callee.kind == JinjaVal::MACRO && callee.macro) {
                    const JinjaMacroDef* m = callee.macro;
                    ctx.scopes.emplace_back();
                    for (size_t i = 0; i < m->params.size(); ++i) {
                        const std::string& pname = m->params[i].first;
                        if (i < pargs.size()) {
                            ctx.set_local(pname, pargs[i]);
                        } else if (const JinjaVal* kwv = kwargs.find(pname)) {
                            ctx.set_local(pname, *kwv);
                        } else if (m->params[i].second) {
                            JinjaVal dv;
                            if (!eval_expr(*m->params[i].second, ctx, dv)) { ctx.pop_scope(); return false; }
                            ctx.set_local(pname, std::move(dv));
                        } else {
                            ctx.set_local(pname, JinjaVal::make_undef());
                        }
                    }
                    std::vector<JinjaSegment> rendered_segs;
                    size_t rendered_bytes = 0u;
                    bool ok = exec_stmts(m->body, ctx, rendered_segs, rendered_bytes);
                    ctx.pop_scope();
                    if (!ok) return false;
                    out = JinjaVal::make_segmented_str(std::move(rendered_segs));
                    return true;
                }
                ctx.err = "object is not callable in Jinja expression";
                return false;
            }
        }
        return false;
    }

    std::vector<std::unique_ptr<JinjaStmt>> stmts_;
    std::vector<const JinjaMacroDef*> macros_;
};

} /* namespace sparkles */
