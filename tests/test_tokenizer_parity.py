#!/usr/bin/env python3
"""
Automated exact token-ID parity test: C++ Qwen4Tokenizer (src/qwen4_bpe.cpp)
vs HuggingFace tokenization_qwen4.py (Qwen/Qwen4-35B-A3B).
"""
import json
import os
import subprocess
import sys
from jinja2 import Environment
from transformers import AutoTokenizer

TOK_DIR = os.environ.get("QWEN4_TOKENIZER_DIR", "models/Qwen4-35B-A3B")
BIN = "./build/test_serving_engine"


def cpp_encode(text: str, allow_special: bool) -> list[int]:
    mode = "encode_special" if allow_special else "encode_ordinary"
    p = subprocess.run(
        [BIN, "--tok-cli", TOK_DIR, mode],
        input=text.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    s = p.stdout.decode("utf-8").strip()
    return [int(x) for x in s.split(",")] if s else []


def cpp_decode(ids: list[int]) -> str:
    payload = ",".join(str(x) for x in ids).encode("utf-8")
    p = subprocess.run(
        [BIN, "--tok-cli", TOK_DIR, "decode"],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return p.stdout.decode("utf-8")


def cpp_chat(mode: str) -> list[int]:
    p = subprocess.run(
        [BIN, "--tok-cli", TOK_DIR, mode],
        input=b"",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    s = p.stdout.decode("utf-8").strip()
    return [int(x) for x in s.split(",")] if s else []


def main() -> int:
    print("=== Tokenizer Parity Test: C++ Qwen4Tokenizer vs HF tokenization_qwen4.py ===")
    hf = AutoTokenizer.from_pretrained(TOK_DIR, trust_remote_code=True)

    cases = [
        ("prose_contractions", "It's a bright day! They've said we'll see what's up, I'm sure you'd agree: DON'T, CAN'T, WE'RE, THEY'LL."),
        ("code_cuda_cpp", """template <uint32_t D, bool KV_FP8>
__global__ void qsa_attn(float* __restrict__ out, const uint8_t* kc, int n) {
    // 128-bit load & FMA: x = 0x1A2B3C4Du;
    for (int i = 0; i < n; ++i) out[i] += 3.14159265f * (float)kc[i];
}
"""),
        ("python_code", "def fib(n: int) -> list[int]:\n    a, b = 0, 1\n    return [a := b + (b := a) - a for _ in range(n)]\n"),
        ("unicode_multilingual", "你好世界！こんにちは、東京タワー🗼。안녕하세요! Привет мир! مرحبا بالعالم! Café naïve résumé über — ∑∫√π≈≠≤≥ 🚀✨🔥👨‍👩‍👧‍👦"),
        ("combining_marks", "e\u0301 a\u0308 o\u0302 Z\u0335\u0301\u0302 combining marks + digits 0123456789 ٤٥٦"),
        ("long_pretoken_heap_bpe", "supercalifragilisticexpialidocious" * 8 + " " + "abracadabra" * 20 + " " + "a" * 256),
        ("whitespace_edges", "   abc\t\tdef   \n  \n\r\n   \n\nghi   "),
        ("punct_and_newlines", "foo...bar---baz!!!\r\n\n??? ()[]{} <> <= >= != == -> => ::"),
        ("special_tokens", "<|im_start|>system\nYou are Qwen4.<|im_end|>\n<|im_start|>assistant\n<think>Let's think.</think>Done.<|im_end|><|endoftext|><tool_call>\n</tool_call>"),
    ]

    for name, text in cases:
        for allow_sp in (True, False):
            hf_ids = hf.encode(text, allow_special_tokens=allow_sp)
            c_ids = cpp_encode(text, allow_sp)
            if c_ids != hf_ids:
                print(f"FAIL [{name} allow_special={allow_sp}]: len cpp={len(c_ids)} vs hf={len(hf_ids)}")
                for i, (a, b) in enumerate(zip(c_ids, hf_ids)):
                    if a != b:
                        print(f"  first diff at idx {i}: cpp={a} ({hf.decode([a])!r}) vs hf={b} ({hf.decode([b])!r})")
                        break
                return 1
            # Verify round-trip decode parity
            if cpp_decode(c_ids) != hf.decode(hf_ids):
                print(f"FAIL decode [{name} allow_special={allow_sp}]")
                return 1
        print(f"  PASS encode+decode (allow_special=True/False): {name} ({len(hf_ids)} tokens)")

    # Chat template exact parity checks
    chat_cases = [
        (
            "chat_default",
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello! Write `x = 42` in Python & explain <|im_end|>."},
            ],
            {},
        ),
        (
            "chat_nothink",
            [{"role": "user", "content": "What is 2+2?"}],
            {"enable_thinking": False},
        ),
        (
            "chat_multiturn",
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hi!"},
                {"role": "assistant", "content": "Hello there!", "reasoning_content": "The user greeted me."},
                {"role": "user", "content": "What's the capital of France?"},
            ],
            {},
        ),
        (
            "chat_tools",
            [
                {"role": "user", "content": "Check Rome and Tokyo weather."},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Calling get_weather for both cities.",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Rome", "units": "c"}'}},
                        {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo", "units": "c"}'}},
                    ],
                },
                {"role": "tool", "tool_call_id": "call_2", "content": '{"temp": 18}'},
                {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 22}'},
            ],
            {
                "reasoning_effort": "low",
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get current weather",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "units": {"type": "string"},
                                },
                                "required": ["city"],
                            },
                        },
                    }
                ],
            },
        ),
    ]
    for mode, msgs, kw in chat_cases:
        hf_ids = hf.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
        c_ids = cpp_chat(mode)
        if c_ids != hf_ids:
            print(f"FAIL chat template [{mode}]: len cpp={len(c_ids)} vs hf={len(hf_ids)}")
            for i, (a, b) in enumerate(zip(c_ids, hf_ids)):
                if a != b:
                    print(f"  first diff at idx {i}: cpp={a} ({hf.decode([a])!r}) vs hf={b} ({hf.decode([b])!r})")
                    break
            return 1
        print(f"  PASS chat template: {mode} ({len(hf_ids)} tokens, 100% exact ID match)")

    # Real C++17 Jinja engine bit-exact parity vs Python jinja2 on Qwen4's tokenizer-compat/chat_template.jinja
    tpl_path = f"{TOK_DIR}/tokenizer-compat/chat_template.jinja"
    tpl_src = open(tpl_path, "r", encoding="utf-8").read()
    env = Environment(trim_blocks=False, lstrip_blocks=False)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    py_tpl = env.from_string(tpl_src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", ""))
    jinja_globals = {
        "messages": [
            {"role": "user", "content": "Check Rome and Tokyo weather."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Calling get_weather for both cities.",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome", "units": "c"}}},
                    {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo", "units": "c"}}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_2", "content": '{"temp": 18}'},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 22}'},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "units": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "add_generation_prompt": True,
        "enable_thinking": True,
        "reasoning_effort": "low",
        "preserve_thinking": True,
    }
    py_rendered = py_tpl.render(**jinja_globals)
    p = subprocess.run(
        [BIN, "--tok-cli", TOK_DIR, "jinja_render"],
        input=json.dumps({"template": tpl_src, "globals": jinja_globals}, ensure_ascii=False).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    cpp_rendered = p.stdout.decode("utf-8")
    if cpp_rendered != py_rendered:
        print("FAIL jinja_compat_bit_exact!")
        print("  EXPECTED:", repr(py_rendered[:200]))
        print("  GOT:     ", repr(cpp_rendered[:200]))
        return 1
    print(f"  PASS Jinja engine bit-exact vs Python jinja2: tokenizer-compat/chat_template.jinja ({len(cpp_rendered)} bytes)")

    print("=== ALL TOKENIZER PARITY TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
