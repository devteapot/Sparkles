#pragma once
/*
 * Lightweight token-ID I/O helpers for driving Qwen4-35B-A3B from external
 * Python/tiktoken harnesses (--token-ids, --token-ids-file) and EOS checks.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>

static inline bool qwen4_parse_token_ids_str(const std::string& s, std::vector<int32_t>& out) {
    out.clear();
    const char* p = s.c_str();
    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ',' || *p == '[' || *p == ']' || *p == ';')) {
            ++p;
        }
        if (!*p) break;
        char* end = nullptr;
        long val = strtol(p, &end, 10);
        if (end == p) {
            return false;
        }
        out.push_back((int32_t)val);
        p = end;
    }
    return !out.empty();
}

static inline bool qwen4_load_token_ids_file(const char* path, std::vector<int32_t>& out) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    return qwen4_parse_token_ids_str(ss.str(), out);
}

static inline bool qwen4_is_eos_token(int32_t tok, int32_t eos0 = 248046, int32_t eos1 = 248044) {
    return tok == eos0 || tok == eos1;
}

static inline std::string qwen4_format_token_ids(const std::vector<int32_t>& ids) {
    std::string res;
    res.reserve(ids.size() * 8);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) res.push_back(',');
        res += std::to_string(ids[i]);
    }
    return res;
}
