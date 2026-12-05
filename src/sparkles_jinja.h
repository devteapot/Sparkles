#pragma once
/*
 * Self-contained, zero-dependency, bounded C++17 Jinja2 Chat Template Engine
 * for Sparkles Serving Engine.
 *
 * Supports real HuggingFace chat_template.jinja templates (macros, namespace,
 * for/if/elif/else, set/block-set, generation blocks, filters, tests, slices,
 * dict/str methods, raise_exception, whitespace-trim delimiters) with strict
 * step, depth, and output-size bounds.
 */

#include "sparkles_json.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sparkles {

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
    std::shared_ptr<std::vector<JinjaVal>> lval;
    std::shared_ptr<JinjaDict> dval;
    const JinjaMacroDef* macro = nullptr;

    static JinjaVal make_undef() { return JinjaVal{}; }
    static JinjaVal make_none()  { JinjaVal v; v.kind = NONE; return v; }
    static JinjaVal make_bool(bool b) { JinjaVal v; v.kind = BOOL; v.bval = b; return v; }
    static JinjaVal make_int(int64_t i) { JinjaVal v; v.kind = INT; v.ival = i; return v; }
    static JinjaVal make_float(double f) { JinjaVal v; v.kind = FLOAT; v.fval = f; return v; }
    static JinjaVal make_str(std::string s) { JinjaVal v; v.kind = STR; v.sval = std::move(s); return v; }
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
            case JsonValue::STRING: return make_str(j.sval);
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

    std::string to_string() const {
        switch (kind) {
            case UNDEF: return "";
            case NONE:  return "None";
            case BOOL:  return bval ? "True" : "False";
            case INT:   return std::to_string(ival);
            case FLOAT: {
                char buf[64];
                snprintf(buf, sizeof(buf), "%.17g", fval);
                return std::string(buf);
            }
            case STR: return sval;
            case LIST:
            case DICT:
            case NAMESPACE:
                return to_json(true, false, false);
            case MACRO: return "<macro>";
        }
        return "";
    }

    std::string to_json(bool python_spacing = true, bool sort_keys = false, int indent = -1, int level = 0) const {
        const char* item_sep = python_spacing ? ", " : ",";
        const char* kv_sep   = python_spacing ? ": " : ":";
        switch (kind) {
            case UNDEF:
            case NONE: return "null";
            case BOOL: return bval ? "true" : "false";
            case INT:  return std::to_string(ival);
            case FLOAT: {
                if (!std::isfinite(fval)) return "null";
                char buf[64];
                snprintf(buf, sizeof(buf), "%.17g", fval);
                std::string s(buf);
                if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
                    s += ".0";
                }
                return s;
            }
            case STR: return json_escape(sval);
            case LIST: {
                if (!lval || lval->empty()) return "[]";
                std::string out = "[";
                for (size_t i = 0; i < lval->size(); ++i) {
                    if (i > 0) out += (indent >= 0) ? ",\n" : item_sep;
                    else if (indent >= 0) out += "\n";
                    if (indent >= 0) out.append((size_t)(indent * (level + 1)), ' ');
                    out += (*lval)[i].to_json(python_spacing, sort_keys, indent, level + 1);
                }
                if (indent >= 0) {
                    out += "\n";
                    out.append((size_t)(indent * level), ' ');
                }
                out += "]";
                return out;
            }
            case DICT:
            case NAMESPACE: {
                if (!dval || dval->entries.empty()) return "{}";
                std::vector<const std::pair<std::string, JinjaVal>*> items;
                items.reserve(dval->entries.size());
                for (const auto& kv : dval->entries) items.push_back(&kv);
                if (sort_keys) {
                    std::stable_sort(items.begin(), items.end(), [](const auto* a, const auto* b) {
                        return a->first < b->first;
                    });
                }
                std::string out = "{";
                for (size_t i = 0; i < items.size(); ++i) {
                    if (i > 0) out += (indent >= 0) ? ",\n" : item_sep;
                    else if (indent >= 0) out += "\n";
                    if (indent >= 0) out.append((size_t)(indent * (level + 1)), ' ');
                    out += json_escape(items[i]->first);
                    out += kv_sep;
                    out += items[i]->second.to_json(python_spacing, sort_keys, indent, level + 1);
                }
                if (indent >= 0) {
                    out += "\n";
                    out.append((size_t)(indent * level), ' ');
                }
                out += "}";
                return out;
            }
            case MACRO: return "null";
        }
        return "null";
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

inline bool jinja_equals(const JinjaVal& a, const JinjaVal& b) {
    if (a.kind == JinjaVal::UNDEF && b.kind == JinjaVal::UNDEF) return true;
    if (a.kind == JinjaVal::NONE && b.kind == JinjaVal::NONE) return true;
    if ((a.kind == JinjaVal::INT || a.kind == JinjaVal::FLOAT || a.kind == JinjaVal::BOOL) &&
        (b.kind == JinjaVal::INT || b.kind == JinjaVal::FLOAT || b.kind == JinjaVal::BOOL)) {
        if (a.kind == JinjaVal::BOOL && b.kind == JinjaVal::BOOL) return a.bval == b.bval;
        if (a.kind == JinjaVal::INT && b.kind == JinjaVal::INT) return a.ival == b.ival;
        return a.as_double() == b.as_double();
    }
    if (a.kind != b.kind) return false;
    if (a.kind == JinjaVal::STR) return a.sval == b.sval;
    if (a.kind == JinjaVal::LIST) {
        if (!a.lval || !b.lval || a.lval->size() != b.lval->size()) return false;
        for (size_t i = 0; i < a.lval->size(); ++i) {
            if (!jinja_equals((*a.lval)[i], (*b.lval)[i])) return false;
        }
        return true;
    }
    if (a.kind == JinjaVal::DICT) {
        if (!a.dval || !b.dval || a.dval->entries.size() != b.dval->entries.size()) return false;
        for (const auto& kv : a.dval->entries) {
            const JinjaVal* bv = b.dval->find(kv.first);
            if (!bv || !jinja_equals(kv.second, *bv)) return false;
        }
        return true;
    }
    return false;
}

inline int jinja_compare(const JinjaVal& a, const JinjaVal& b) {
    if ((a.kind == JinjaVal::INT || a.kind == JinjaVal::FLOAT || a.kind == JinjaVal::BOOL) &&
        (b.kind == JinjaVal::INT || b.kind == JinjaVal::FLOAT || b.kind == JinjaVal::BOOL)) {
        if (a.kind == JinjaVal::INT && b.kind == JinjaVal::INT) {
            return (a.ival < b.ival) ? -1 : (a.ival > b.ival ? 1 : 0);
        }
        double da = a.as_double(), db = b.as_double();
        return (da < db) ? -1 : (da > db ? 1 : 0);
    }
    if (a.kind == JinjaVal::STR && b.kind == JinjaVal::STR) {
        return (a.sval < b.sval) ? -1 : (a.sval > b.sval ? 1 : 0);
    }
    if (a.kind == JinjaVal::NONE && b.kind == JinjaVal::NONE) return 0;
    if (a.kind == JinjaVal::NONE) return -1;
    if (b.kind == JinjaVal::NONE) return 1;
    return (a.to_string() < b.to_string()) ? -1 : (a.to_string() > b.to_string() ? 1 : 0);
}

/* AST nodes */
struct JinjaExpr;
struct JinjaStmt;

struct JinjaCallArg {
    std::string kw; /* empty for positional */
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
    bool negated = false; /* for 'is not', 'not in' */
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
        if (!parse_block(rtoks, pos, {}, stmts_, err)) return false;
        if (pos != rtoks.size()) {
            if (err) *err = "unexpected trailing template tag";
            return false;
        }
        return true;
    }

    bool is_compiled() const { return !stmts_.empty(); }

    bool render(const JinjaDict& globals, std::string& out, std::string* err = nullptr) const {
        out.clear();
        EvalCtx ctx;
        ctx.scopes.push_back(globals);
        for (const auto* m : macros_) {
            ctx.scopes[0].set(m->name, JinjaVal::make_macro(m));
        }
        if (!exec_stmts(stmts_, ctx, out)) {
            if (err) *err = ctx.err;
            return false;
        }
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

            /* Scan to matching close_seq respecting quoted strings inside {{ }} and {% %} */
            size_t p = body_start;
            size_t close_pos = std::string_view::npos;
            if (kind_ch == '#') {
                close_pos = src.find("#}", p);
            } else {
                char quote = 0;
                while (p + 1 < n) {
                    char c = src[p];
                    if (quote) {
                        if (c == '\\' && p + 1 < n) { p += 2; continue; }
                        if (c == quote) quote = 0;
                        ++p;
                        continue;
                    }
                    if (c == '\'' || c == '"') { quote = c; ++p; continue; }
                    if (src[p] == close_seq[0] && src[p + 1] == close_seq[1]) {
                        close_pos = p;
                        break;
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
            /* Comments (#) are skipped, preserving trim_prev / trim_after */
        }
        return true;
    }

    /* Expression lexer */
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
            if ((c >= '0' && c <= '9')) {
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
                    alt->lit = JinjaVal::make_str("");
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
                auto e = std::make_unique<JinjaExpr>();
                e->kind = JinjaExpr::LITERAL; e->lit = JinjaVal::make_str(t.text);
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
            /* Statement tag */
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
                    /* Block set: {% set var %}...{% endset %} */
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
        static constexpr size_t MAX_STEPS  = 2000000u;
        static constexpr int    MAX_DEPTH  = 64;
        static constexpr size_t MAX_OUTPUT = 16u * 1024u * 1024u;

        std::vector<JinjaDict> scopes;
        size_t steps = 0;
        int    depth = 0;
        std::string err;

        bool tick() {
            if (++steps > MAX_STEPS) {
                err = "Jinja template exceeded maximum execution steps";
                return false;
            }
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
    };

    bool exec_stmts(const std::vector<std::unique_ptr<JinjaStmt>>& stmts, EvalCtx& ctx, std::string& out) const {
        for (const auto& st : stmts) {
            if (!ctx.tick()) return false;
            switch (st->kind) {
                case JinjaStmt::TEXT:
                    if (out.size() + st->text.size() > EvalCtx::MAX_OUTPUT) {
                        ctx.err = "Jinja output exceeded maximum size";
                        return false;
                    }
                    out += st->text;
                    break;
                case JinjaStmt::OUTPUT: {
                    JinjaVal v;
                    if (!eval_expr(*st->expr, ctx, v)) return false;
                    std::string s = v.to_string();
                    if (out.size() + s.size() > EvalCtx::MAX_OUTPUT) {
                        ctx.err = "Jinja output exceeded maximum size";
                        return false;
                    }
                    out += s;
                    break;
                }
                case JinjaStmt::IF: {
                    bool matched = false;
                    for (const auto& br : st->branches) {
                        JinjaVal cv;
                        if (!eval_expr(*br.first, ctx, cv)) return false;
                        if (cv.truthy()) {
                            if (!exec_stmts(br.second, ctx, out)) return false;
                            matched = true;
                            break;
                        }
                    }
                    if (!matched && !st->else_body.empty()) {
                        if (!exec_stmts(st->else_body, ctx, out)) return false;
                    }
                    break;
                }
                case JinjaStmt::FOR: {
                    JinjaVal seq;
                    if (!eval_expr(*st->expr, ctx, seq)) return false;
                    std::vector<JinjaVal> items;
                    if (seq.kind == JinjaVal::LIST && seq.lval) {
                        items = *seq.lval;
                    } else if (seq.kind == JinjaVal::DICT && seq.dval) {
                        for (const auto& kv : seq.dval->entries) items.push_back(JinjaVal::make_str(kv.first));
                    } else if (seq.kind == JinjaVal::STR) {
                        for (char c : seq.sval) items.push_back(JinjaVal::make_str(std::string(1, c)));
                    }
                    if (items.empty()) {
                        if (!exec_stmts(st->else_body, ctx, out)) return false;
                        break;
                    }
                    ctx.scopes.emplace_back();
                    const size_t total = items.size();
                    for (size_t idx = 0; idx < total; ++idx) {
                        if (!ctx.tick()) { ctx.scopes.pop_back(); return false; }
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
                                ctx.scopes.pop_back();
                                ctx.err = "cannot unpack non-pair in {% for k, v %}";
                                return false;
                            }
                        } else {
                            ctx.set_local(st->target1, items[idx]);
                        }
                        if (!exec_stmts(st->body, ctx, out)) { ctx.scopes.pop_back(); return false; }
                    }
                    ctx.scopes.pop_back();
                    break;
                }
                case JinjaStmt::SET: {
                    JinjaVal v;
                    if (!eval_expr(*st->expr, ctx, v)) return false;
                    ctx.set_local(st->target1, std::move(v));
                    break;
                }
                case JinjaStmt::SET_ATTR: {
                    JinjaVal v;
                    if (!eval_expr(*st->expr, ctx, v)) return false;
                    JinjaVal* obj = ctx.lookup_mut(st->target1);
                    if (!obj || (obj->kind != JinjaVal::NAMESPACE && obj->kind != JinjaVal::DICT) || !obj->dval) {
                        ctx.err = "cannot set attribute '" + st->target2 + "' on non-namespace '" + st->target1 + "'";
                        return false;
                    }
                    obj->dval->set(st->target2, std::move(v));
                    break;
                }
                case JinjaStmt::SET_BLOCK: {
                    std::string captured;
                    if (!exec_stmts(st->body, ctx, captured)) return false;
                    ctx.set_local(st->target1, JinjaVal::make_str(std::move(captured)));
                    break;
                }
                case JinjaStmt::MACRO:
                    if (st->macro_def) ctx.set_local(st->macro_def->name, JinjaVal::make_macro(st->macro_def.get()));
                    break;
                case JinjaStmt::GENERATION:
                    if (!exec_stmts(st->body, ctx, out)) return false;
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
                if (iv->kind == JinjaVal::INT) indent = (int)iv->ival;
            }
            if (const JinjaVal* sk = kwargs.find("sort_keys")) sort_keys = sk->truthy();
            out = JinjaVal::make_str(val.to_json(true, sort_keys, indent));
            return true;
        }
        if (name == "trim") {
            out = JinjaVal::make_str(str_trim(val.to_string()));
            return true;
        }
        if (name == "default" || name == "d") {
            JinjaVal def = pargs.empty() ? JinjaVal::make_str("") : pargs[0];
            bool as_bool = (pargs.size() >= 2 && pargs[1].truthy());
            if (const JinjaVal* bv = kwargs.find("boolean")) as_bool = bv->truthy();
            if (val.kind == JinjaVal::UNDEF || (as_bool && !val.truthy())) out = std::move(def);
            else out = val;
            return true;
        }
        if (name == "string") {
            out = JinjaVal::make_str(val.to_string());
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
            if (val.kind == JinjaVal::STR) out = JinjaVal::make_int((int64_t)val.sval.size());
            else if (val.kind == JinjaVal::LIST && val.lval) out = JinjaVal::make_int((int64_t)val.lval->size());
            else if ((val.kind == JinjaVal::DICT || val.kind == JinjaVal::NAMESPACE) && val.dval)
                out = JinjaVal::make_int((int64_t)val.dval->entries.size());
            else out = JinjaVal::make_int(0);
            return true;
        }
        if (name == "items") {
            std::vector<JinjaVal> pairs;
            if ((val.kind == JinjaVal::DICT || val.kind == JinjaVal::NAMESPACE) && val.dval) {
                pairs.reserve(val.dval->entries.size());
                for (const auto& kv : val.dval->entries) {
                    pairs.push_back(JinjaVal::make_list({JinjaVal::make_str(kv.first), kv.second}));
                }
            }
            out = JinjaVal::make_list(std::move(pairs));
            return true;
        }
        if (name == "list") {
            if (val.kind == JinjaVal::LIST) out = val;
            else if (val.kind == JinjaVal::STR) {
                std::vector<JinjaVal> cs;
                for (char c : val.sval) cs.push_back(JinjaVal::make_str(std::string(1, c)));
                out = JinjaVal::make_list(std::move(cs));
            } else if (val.kind == JinjaVal::DICT && val.dval) {
                std::vector<JinjaVal> ks;
                for (const auto& kv : val.dval->entries) ks.push_back(JinjaVal::make_str(kv.first));
                out = JinjaVal::make_list(std::move(ks));
            } else out = JinjaVal::make_list();
            return true;
        }
        if (name == "lower") {
            std::string s = val.to_string();
            for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            out = JinjaVal::make_str(std::move(s));
            return true;
        }
        if (name == "upper") {
            std::string s = val.to_string();
            for (char& c : s) if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
            out = JinjaVal::make_str(std::move(s));
            return true;
        }
        if (name == "first") {
            if (val.kind == JinjaVal::LIST && val.lval && !val.lval->empty()) out = (*val.lval)[0];
            else if (val.kind == JinjaVal::STR && !val.sval.empty()) out = JinjaVal::make_str(val.sval.substr(0, 1));
            else out = JinjaVal::make_undef();
            return true;
        }
        if (name == "last") {
            if (val.kind == JinjaVal::LIST && val.lval && !val.lval->empty()) out = val.lval->back();
            else if (val.kind == JinjaVal::STR && !val.sval.empty()) out = JinjaVal::make_str(val.sval.substr(val.sval.size() - 1));
            else out = JinjaVal::make_undef();
            return true;
        }
        if (name == "reverse") {
            if (val.kind == JinjaVal::LIST && val.lval) {
                auto cp = *val.lval;
                std::reverse(cp.begin(), cp.end());
                out = JinjaVal::make_list(std::move(cp));
            } else {
                std::string s = val.to_string();
                std::reverse(s.begin(), s.end());
                out = JinjaVal::make_str(std::move(s));
            }
            return true;
        }
        if (name == "join") {
            std::string sep = pargs.empty() ? "" : pargs[0].to_string();
            std::string res;
            if (val.kind == JinjaVal::LIST && val.lval) {
                for (size_t i = 0; i < val.lval->size(); ++i) {
                    if (i > 0) res += sep;
                    res += (*val.lval)[i].to_string();
                }
            }
            out = JinjaVal::make_str(std::move(res));
            return true;
        }
        if (name == "replace") {
            std::string s = val.to_string();
            if (pargs.size() >= 2) {
                std::string a = pargs[0].to_string();
                std::string b = pargs[1].to_string();
                if (!a.empty()) {
                    size_t p = 0;
                    while ((p = s.find(a, p)) != std::string::npos) {
                        s.replace(p, a.size(), b);
                        p += b.size();
                    }
                }
            }
            out = JinjaVal::make_str(std::move(s));
            return true;
        }
        if (name == "sort") {
            std::vector<JinjaVal> cp;
            if (val.kind == JinjaVal::LIST && val.lval) cp = *val.lval;
            std::string attr;
            if (const JinjaVal* av = kwargs.find("attribute")) attr = av->to_string();
            bool rev = false;
            if (const JinjaVal* rv = kwargs.find("reverse")) rev = rv->truthy();
            auto get_key = [&](const JinjaVal& x) -> JinjaVal {
                if (attr.empty()) return x;
                if ((x.kind == JinjaVal::DICT || x.kind == JinjaVal::NAMESPACE) && x.dval) {
                    if (const JinjaVal* fv = x.dval->find(attr)) return *fv;
                }
                return JinjaVal::make_none();
            };
            std::stable_sort(cp.begin(), cp.end(), [&](const JinjaVal& a, const JinjaVal& b) {
                int c = jinja_compare(get_key(a), get_key(b));
                return rev ? (c > 0) : (c < 0);
            });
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
        if (!ctx.tick()) return false;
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
                JinjaDict d;
                for (const auto& kv : e.dict_items) {
                    JinjaVal k, v;
                    if (!eval_expr(*kv.first, ctx, k)) return false;
                    if (!eval_expr(*kv.second, ctx, v)) return false;
                    d.set(k.to_string(), std::move(v));
                }
                out = JinjaVal::make_dict(std::move(d));
                return true;
            }
            case JinjaExpr::UNARY: {
                JinjaVal v;
                if (!eval_expr(*e.lhs, ctx, v)) return false;
                if (e.op == "not") { out = JinjaVal::make_bool(!v.truthy()); return true; }
                if (e.op == "-") {
                    if (v.kind == JinjaVal::INT) out = JinjaVal::make_int(-v.ival);
                    else out = JinjaVal::make_float(-v.as_double());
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
                if (e.op == "==") { out = JinjaVal::make_bool(jinja_equals(l, r)); return true; }
                if (e.op == "!=") { out = JinjaVal::make_bool(!jinja_equals(l, r)); return true; }
                if (e.op == "<")  { out = JinjaVal::make_bool(jinja_compare(l, r) < 0); return true; }
                if (e.op == "<=") { out = JinjaVal::make_bool(jinja_compare(l, r) <= 0); return true; }
                if (e.op == ">")  { out = JinjaVal::make_bool(jinja_compare(l, r) > 0); return true; }
                if (e.op == ">=") { out = JinjaVal::make_bool(jinja_compare(l, r) >= 0); return true; }
                if (e.op == "in") {
                    bool found = false;
                    if (r.kind == JinjaVal::LIST && r.lval) {
                        for (const auto& item : *r.lval) {
                            if (jinja_equals(l, item)) { found = true; break; }
                        }
                    } else if ((r.kind == JinjaVal::DICT || r.kind == JinjaVal::NAMESPACE) && r.dval) {
                        found = (r.dval->find(l.to_string()) != nullptr);
                    } else if (r.kind == JinjaVal::STR && l.kind == JinjaVal::STR) {
                        found = (r.sval.find(l.sval) != std::string::npos);
                    }
                    out = JinjaVal::make_bool(e.negated ? !found : found);
                    return true;
                }
                if (e.op == "~") {
                    std::string ls = l.to_string(), rs = r.to_string();
                    if (ls.size() + rs.size() > EvalCtx::MAX_OUTPUT) {
                        ctx.err = "Jinja string concatenation exceeded maximum size";
                        return false;
                    }
                    out = JinjaVal::make_str(ls + rs);
                    return true;
                }
                if (e.op == "+") {
                    if (l.kind == JinjaVal::LIST && r.kind == JinjaVal::LIST && l.lval && r.lval) {
                        if (l.lval->size() + r.lval->size() > 100000u) {
                            ctx.err = "Jinja list concatenation exceeded maximum size";
                            return false;
                        }
                        std::vector<JinjaVal> res = *l.lval;
                        res.insert(res.end(), r.lval->begin(), r.lval->end());
                        out = JinjaVal::make_list(std::move(res));
                        return true;
                    }
                    if (l.kind == JinjaVal::STR || r.kind == JinjaVal::STR) {
                        std::string ls = l.to_string(), rs = r.to_string();
                        if (ls.size() + rs.size() > EvalCtx::MAX_OUTPUT) {
                            ctx.err = "Jinja string concatenation exceeded maximum size";
                            return false;
                        }
                        out = JinjaVal::make_str(ls + rs);
                        return true;
                    }
                    if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) {
                        out = JinjaVal::make_int(l.ival + r.ival);
                        return true;
                    }
                    out = JinjaVal::make_float(l.as_double() + r.as_double());
                    return true;
                }
                if (e.op == "-") {
                    if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) out = JinjaVal::make_int(l.ival - r.ival);
                    else out = JinjaVal::make_float(l.as_double() - r.as_double());
                    return true;
                }
                if (e.op == "*") {
                    if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) out = JinjaVal::make_int(l.ival * r.ival);
                    else out = JinjaVal::make_float(l.as_double() * r.as_double());
                    return true;
                }
                if (e.op == "/") {
                    double d = r.as_double();
                    if (d == 0.0) { ctx.err = "division by zero in Jinja"; return false; }
                    out = JinjaVal::make_float(l.as_double() / d);
                    return true;
                }
                if (e.op == "//") {
                    if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) {
                        if (r.ival == 0) { ctx.err = "division by zero in Jinja"; return false; }
                        out = JinjaVal::make_int(l.ival / r.ival);
                    } else {
                        double d = r.as_double();
                        if (d == 0.0) { ctx.err = "division by zero in Jinja"; return false; }
                        out = JinjaVal::make_float(std::floor(l.as_double() / d));
                    }
                    return true;
                }
                if (e.op == "%") {
                    if (l.kind == JinjaVal::INT && r.kind == JinjaVal::INT) {
                        if (r.ival == 0) { ctx.err = "modulo by zero in Jinja"; return false; }
                        out = JinjaVal::make_int(l.ival % r.ival);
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
                    if (const JinjaVal* v = obj.dval->find(idx.to_string())) out = *v;
                    else out = JinjaVal::make_undef();
                    return true;
                }
                if (obj.kind == JinjaVal::STR && idx.kind == JinjaVal::INT) {
                    int64_t i = idx.ival;
                    if (i < 0) i += (int64_t)obj.sval.size();
                    if (i >= 0 && (size_t)i < obj.sval.size()) out = JinjaVal::make_str(obj.sval.substr((size_t)i, 1));
                    else out = JinjaVal::make_undef();
                    return true;
                }
                out = JinjaVal::make_undef();
                return true;
            }
            case JinjaExpr::SLICE: {
                JinjaVal obj;
                if (!eval_expr(*e.lhs, ctx, obj)) return false;
                int64_t len = 0;
                if (obj.kind == JinjaVal::LIST && obj.lval) len = (int64_t)obj.lval->size();
                else if (obj.kind == JinjaVal::STR) len = (int64_t)obj.sval.size();
                int64_t step = 1;
                if (!e.items.empty()) {
                    JinjaVal sv;
                    if (!eval_expr(*e.items[0], ctx, sv)) return false;
                    if (sv.kind == JinjaVal::INT && sv.ival != 0) step = sv.ival;
                }
                int64_t a = (step > 0) ? 0 : len - 1;
                int64_t b = (step > 0) ? len : -1;
                if (e.rhs) {
                    JinjaVal av; if (!eval_expr(*e.rhs, ctx, av)) return false;
                    if (av.kind == JinjaVal::INT) { a = av.ival; if (a < 0) a += len; }
                }
                if (e.third) {
                    JinjaVal bv; if (!eval_expr(*e.third, ctx, bv)) return false;
                    if (bv.kind == JinjaVal::INT) { b = bv.ival; if (b < 0) b += len; }
                }
                if (step > 0) {
                    a = std::max<int64_t>(0, std::min<int64_t>(a, len));
                    b = std::max<int64_t>(0, std::min<int64_t>(b, len));
                    if (obj.kind == JinjaVal::LIST && obj.lval) {
                        std::vector<JinjaVal> res;
                        for (int64_t i = a; i < b; i += step) res.push_back((*obj.lval)[(size_t)i]);
                        out = JinjaVal::make_list(std::move(res));
                    } else if (obj.kind == JinjaVal::STR) {
                        std::string res;
                        for (int64_t i = a; i < b; i += step) res.push_back(obj.sval[(size_t)i]);
                        out = JinjaVal::make_str(std::move(res));
                    } else out = JinjaVal::make_list();
                } else {
                    a = std::max<int64_t>(-1, std::min<int64_t>(a, len - 1));
                    b = std::max<int64_t>(-1, std::min<int64_t>(b, len - 1));
                    if (obj.kind == JinjaVal::LIST && obj.lval) {
                        std::vector<JinjaVal> res;
                        for (int64_t i = a; i > b; i += step) res.push_back((*obj.lval)[(size_t)i]);
                        out = JinjaVal::make_list(std::move(res));
                    } else if (obj.kind == JinjaVal::STR) {
                        std::string res;
                        for (int64_t i = a; i > b; i += step) res.push_back(obj.sval[(size_t)i]);
                        out = JinjaVal::make_str(std::move(res));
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

                /* Method call obj.method(...) */
                if (e.lhs->kind == JinjaExpr::ATTR) {
                    JinjaVal obj;
                    if (!eval_expr(*e.lhs->lhs, ctx, obj)) return false;
                    const std::string& m = e.lhs->name;
                    if ((obj.kind == JinjaVal::DICT || obj.kind == JinjaVal::NAMESPACE) && obj.dval) {
                        if (m == "get") {
                            std::string key = pargs.empty() ? "" : pargs[0].to_string();
                            if (const JinjaVal* v = obj.dval->find(key)) out = *v;
                            else if (pargs.size() >= 2) out = pargs[1];
                            else out = JinjaVal::make_none();
                            return true;
                        }
                        if (m == "items") {
                            return eval_filter("items", obj, {}, {}, ctx, out);
                        }
                        if (m == "keys") {
                            std::vector<JinjaVal> ks;
                            for (const auto& kv : obj.dval->entries) ks.push_back(JinjaVal::make_str(kv.first));
                            out = JinjaVal::make_list(std::move(ks));
                            return true;
                        }
                        if (m == "values") {
                            std::vector<JinjaVal> vs;
                            for (const auto& kv : obj.dval->entries) vs.push_back(kv.second);
                            out = JinjaVal::make_list(std::move(vs));
                            return true;
                        }
                    }
                    if (obj.kind == JinjaVal::STR) {
                        if (m == "strip") { out = JinjaVal::make_str(str_trim(obj.sval)); return true; }
                        if (m == "lstrip") {
                            std::string s = obj.sval; trim_left_ws(s);
                            out = JinjaVal::make_str(std::move(s)); return true;
                        }
                        if (m == "rstrip") {
                            std::string s = obj.sval; trim_right_ws(s);
                            out = JinjaVal::make_str(std::move(s)); return true;
                        }
                        if (m == "startswith" && !pargs.empty()) {
                            std::string p = pargs[0].to_string();
                            out = JinjaVal::make_bool(obj.sval.size() >= p.size() && obj.sval.compare(0, p.size(), p) == 0);
                            return true;
                        }
                        if (m == "endswith" && !pargs.empty()) {
                            std::string p = pargs[0].to_string();
                            out = JinjaVal::make_bool(obj.sval.size() >= p.size() && obj.sval.compare(obj.sval.size() - p.size(), p.size(), p) == 0);
                            return true;
                        }
                        if (m == "lower") return eval_filter("lower", obj, {}, {}, ctx, out);
                        if (m == "upper") return eval_filter("upper", obj, {}, {}, ctx, out);
                        if (m == "replace") return eval_filter("replace", obj, pargs, kwargs, ctx, out);
                        if (m == "split") {
                            std::vector<JinjaVal> parts;
                            std::string sep = pargs.empty() ? " " : pargs[0].to_string();
                            if (sep.empty()) {
                                parts.push_back(obj);
                            } else {
                                size_t pos = 0, p = 0;
                                while ((p = obj.sval.find(sep, pos)) != std::string::npos) {
                                    parts.push_back(JinjaVal::make_str(obj.sval.substr(pos, p - pos)));
                                    pos = p + sep.size();
                                }
                                parts.push_back(JinjaVal::make_str(obj.sval.substr(pos)));
                            }
                            out = JinjaVal::make_list(std::move(parts));
                            return true;
                        }
                    }
                    if (obj.kind == JinjaVal::LIST && obj.lval && m == "append" && !pargs.empty()) {
                        obj.lval->push_back(pargs[0]);
                        out = JinjaVal::make_none();
                        return true;
                    }
                    ctx.err = "unsupported Jinja method call '." + m + "()'";
                    return false;
                }

                /* Builtin or macro call */
                if (e.lhs->kind == JinjaExpr::VAR) {
                    const std::string& fn = e.lhs->name;
                    if (fn == "namespace") {
                        out = JinjaVal::make_namespace(std::move(kwargs));
                        return true;
                    }
                    if (fn == "raise_exception") {
                        ctx.err = pargs.empty() ? "Jinja template raised exception" : pargs[0].to_string();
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
                        for (int64_t i = a; (step > 0 ? i < b : i > b) && res.size() < 100000u; i += step) {
                            res.push_back(JinjaVal::make_int(i));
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
                            if (!eval_expr(*m->params[i].second, ctx, dv)) { ctx.scopes.pop_back(); return false; }
                            ctx.set_local(pname, std::move(dv));
                        } else {
                            ctx.set_local(pname, JinjaVal::make_undef());
                        }
                    }
                    std::string rendered;
                    bool ok = exec_stmts(m->body, ctx, rendered);
                    ctx.scopes.pop_back();
                    if (!ok) return false;
                    out = JinjaVal::make_str(std::move(rendered));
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
