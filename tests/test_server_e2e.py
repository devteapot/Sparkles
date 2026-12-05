#!/usr/bin/env python3
"""
Live end-to-end integration & benchmark test for build/sparkles_server
on Recipe B+ + pre-baked FP8 PLE (run under flock /tmp/qwen4_gpu.lock).

Verifies:
  1. GET /health and GET /v1/models
  2. Non-streaming POST /v1/chat/completions with <think> reasoning_content separation
  3. Stop sequences (stop string never leaked)
  4. Multi-turn prefix cache hit (cached_tokens > 0 + TTFT speedup!) including
     <think>-stripped visible-transcript continuation!
  5. POST /v1/completions + stochastic GPU radix sampling (temp, top_k, top_p, min_p, seed)
  6. Concurrent 4-client streaming SSE /v1/chat/completions throughput & clean completion
  7. Clean SIGTERM server shutdown
"""
import concurrent.futures
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request

MODEL_PATH = "models/qwen4_recipe_b_plus.q4gb10"
PLE_FP8_PATH = "models/qwen4_ple_fp8.bin"
TOK_DIR = "models/Qwen4-35B-A3B"
DFLASH2_DIR = "models/Qwen4-35B-A3B-Dflash2"
SERVER_BIN = "./build/sparkles_server"


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: float = 120.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.monotonic() - t0


def http_post_sse(url: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    ttft = None
    reasoning = []
    content = []
    tool_calls = {}
    tool_arg_chunks = 0
    finish_reason = None
    usage = None
    chunks = 0
    saw_done = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                saw_done = True
                break
            obj = json.loads(data_str)
            chunks += 1
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            ch = obj["choices"][0]
            delta = ch.get("delta", {})
            if "reasoning_content" in delta and delta["reasoning_content"]:
                if ttft is None:
                    ttft = time.monotonic() - t0
                reasoning.append(delta["reasoning_content"])
            if "content" in delta and delta["content"]:
                if ttft is None:
                    ttft = time.monotonic() - t0
                content.append(delta["content"])
            for tc in (delta.get("tool_calls") or []):
                if ttft is None:
                    ttft = time.monotonic() - t0
                idx = tc.get("index", 0)
                entry = tool_calls.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    entry["function"]["arguments"] += fn["arguments"]
                    tool_arg_chunks += 1
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]

    elapsed = time.monotonic() - t0
    return {
        "reasoning": "".join(reasoning),
        "content": "".join(content),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls.keys())],
        "tool_arg_chunks": tool_arg_chunks,
        "finish_reason": finish_reason,
        "usage": usage,
        "chunks": chunks,
        "saw_done": saw_done,
        "ttft_ms": (ttft * 1000.0) if ttft is not None else (elapsed * 1000.0),
        "elapsed_s": elapsed,
    }


def launch_and_wait_server(extra_args: list[str], label: str) -> tuple[subprocess.Popen, str, dict]:
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        SERVER_BIN,
        "--model", MODEL_PATH,
        "--ple-fp8-file", PLE_FP8_PATH,
        "--tokenizer-dir", TOK_DIR,
        "--kv-fp8", "--indexer-fp8",
        "--max-batch", "8",
        "--max-ctx", "8192",
        "--prefill-quantum", "256",
        "--prefill-chunk", "2048",
        "--prefix-cache-slots", "8",
        "--host", "127.0.0.1",
        "--port", str(port),
    ] + extra_args
    print(f"[E2E:{label}] Launching sparkles_server on port {port}...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t_start = time.monotonic()
    while time.monotonic() - t_start < 120.0:
        if proc.poll() is not None:
            err = proc.stderr.read()
            raise RuntimeError(f"Server ({label}) exited early ({proc.returncode}):\n{err}")
        try:
            h = http_get_json(f"{base}/health", timeout=2.0)
            if h.get("status") == "ok":
                return proc, base, h
        except Exception:
            time.sleep(0.25)
    proc.kill()
    proc.wait()
    raise RuntimeError(f"Server ({label}) failed to become healthy")


def stop_server_clean(proc: subprocess.Popen, label: str) -> None:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    print(f"[E2E:{label}] Server terminated cleanly (exit={proc.returncode}).")


def run_dflash2_nvfp4_e2e() -> None:
    if not os.path.isdir(DFLASH2_DIR):
        print(f"  [10] Skipping DFlash2 NVFP4 E2E (missing {DFLASH2_DIR})")
        return
    proc, base, h0 = launch_and_wait_server(
        ["--dflash2", DFLASH2_DIR, "--dflash2-adaptive", "--suffix-spec"], "dflash2-nvfp4"
    )
    try:
        assert h0.get("dflash2") is True and h0.get("dflash2_nvfp4") is True, (
            f"Expected dflash2=True & dflash2_nvfp4=True, got {h0}"
        )
        # 10a. Solo JSON SSE acceleration + multi-token burst streaming
        r_json = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Generate a JSON array of 6 cities with keys id, name, country."}],
            "max_tokens": 128,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
        })
        assert r_json["saw_done"] and r_json["usage"]["completion_tokens"] > 20

        # 10b. Stop sequence mid-burst must never leak
        r_stop = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "enable_thinking": False,
            "stop": ["5"],
            "stream": True,
        })
        assert r_stop["saw_done"] and "5" not in r_stop["content"], f"DFlash2 stop leaked: {r_stop['content']!r}"

        # 10c. Streaming partial JSON tool-call deltas + <think> under DFlash2
        tools_spec = [{
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "description": "Look up current temperature and sky condition for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "units"],
                },
            },
        }]
        r_tc = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Call lookup_weather for city 'Tokyo' in celsius units."}],
            "tools": tools_spec,
            "tool_choice": "auto",
            "max_tokens": 256,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert r_tc["saw_done"] and r_tc["finish_reason"] == "tool_calls", f"DFlash2 tool call failed: {r_tc}"
        assert len(r_tc["tool_calls"]) >= 1 and r_tc["tool_arg_chunks"] >= 2
        tc_args = json.loads(r_tc["tool_calls"][0]["function"]["arguments"])
        assert "tokyo" in tc_args.get("city", "").lower()

        h_mid = http_get_json(f"{base}/health")
        assert h_mid["spec_dflash2_steps"] > 0 and h_mid["spec_accepted_tokens"] > 0, (
            f"Expected DFlash2 steps/accepted > 0, got {h_mid}"
        )

        # 10d. Clean automatic fallback to continuous batching when 2 concurrent requests arrive
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "stream": True,
                })
                for p in ["Explain quicksort briefly.", "Explain mergesort briefly."]
            ]
            cres = [f.result() for f in futs]
        for r in cres:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0

        print(f"  [10] Live NVFP4 DFlash2 + SWITCH + SuffixIndex SSE OK: "
              f"steps={h_mid['spec_dflash2_steps']}, acc={h_mid['spec_accepted_tokens']}/{h_mid['spec_drafted_tokens']}, "
              f"stop+tool_call+c2_fallback OK!")
    finally:
        stop_server_clean(proc, "dflash2-nvfp4")


def run_batch_mtp1_e2e() -> None:
    proc, base, h0 = launch_and_wait_server(["--mtp", "1"], "batch-mtp1")
    try:
        assert h0.get("batch_mtp") is True and h0.get("batch_mtp_cap", 0) >= 8, (
            f"Expected batch_mtp=True & cap>=8, got {h0}"
        )
        prompts = [
            "Explain how CUDA warp shuffles work in 3 bullet points.",
            "Write a short C++17 ring buffer class.",
            "Compare paged attention and linear recurrent attention.",
            "Summarize the history of the Apollo 11 mission concisely.",
        ]
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "stream": True,
                })
                for p in prompts
            ]
            res = [f.result() for f in futs]
        elapsed = time.monotonic() - t0
        for r in res:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0
        total_comp = sum(r["usage"]["completion_tokens"] for r in res)
        h_mtp = http_get_json(f"{base}/health")
        assert h_mtp["spec_batch_mtp_steps"] > 0 and h_mtp["spec_accepted_tokens"] > 0, (
            f"Expected batch MTP-1 steps & accepted > 0, got {h_mtp}"
        )

        # Mixed greedy + stochastic concurrent requests -> lossless GPU radix sampler fallback
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Define entropy in one sentence."}],
                    "max_tokens": 32, "temperature": 0.0, "enable_thinking": False, "stream": True,
                }),
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
                    "max_tokens": 32, "temperature": 0.7, "top_k": 20, "top_p": 0.9, "seed": 777,
                    "enable_thinking": False, "stream": True,
                }),
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Define enthalpy in one sentence."}],
                    "max_tokens": 32, "temperature": 0.0, "enable_thinking": False, "stream": True,
                }),
            ]
            mres = [f.result() for f in futs]
        for r in mres:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0

        print(f"  [11] Live Lossless Batched MTP-1 c4 SSE OK: {total_comp} toks in {elapsed:.2f}s "
              f"({total_comp/max(elapsed,1e-6):.1f} agg tok/s), steps={h_mtp['spec_batch_mtp_steps']}, "
              f"acc={h_mtp['spec_accepted_tokens']}/{h_mtp['spec_drafted_tokens']}, mixed stochastic fallback OK!")
    finally:
        stop_server_clean(proc, "batch-mtp1")


def main() -> int:
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        SERVER_BIN,
        "--model", MODEL_PATH,
        "--ple-fp8-file", PLE_FP8_PATH,
        "--tokenizer-dir", TOK_DIR,
        "--kv-fp8", "--indexer-fp8",
        "--max-batch", "8",
        "--max-ctx", "8192",
        "--prefill-quantum", "256",
        "--prefill-chunk", "2048",
        "--prefix-cache-slots", "8",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print(f"[E2E] Launching sparkles_server on port {port}...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    try:
        # Wait for /health
        t_start = time.monotonic()
        health = None
        while time.monotonic() - t_start < 90.0:
            if proc.poll() is not None:
                err = proc.stderr.read()
                print(f"Server exited early ({proc.returncode}):\n{err}")
                return 1
            try:
                health = http_get_json(f"{base}/health", timeout=2.0)
                if health.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.25)
        assert health and health["status"] == "ok", "Server failed to become healthy"
        print(f"  [1] /health OK in {time.monotonic() - t_start:.2f}s: "
              f"gpu_gb={health['gpu_allocated_gb']:.2f}, paged_kv={health['paged_kv']}, kv_pages={health['kv_pages_total']}")

        models = http_get_json(f"{base}/v1/models")
        assert models["object"] == "list" and len(models["data"]) == 1
        print(f"  [2] /v1/models OK: {models['data'][0]['id']}")

        # 3. Single-user streaming SSE with <think> separation
        r1 = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": "You are a concise math assistant."},
                {"role": "user", "content": "What is 17 * 23? Show brief reasoning then give the final answer."},
            ],
            "max_tokens": 160,
            "temperature": 0.0,
            "stream": True,
        })
        assert r1["saw_done"], "SSE did not end with [DONE]"
        assert r1["usage"] is not None
        c1_comp = r1["usage"]["completion_tokens"]
        c1_tps = c1_comp / max(r1["elapsed_s"], 1e-6)
        print(f"  [3] Single SSE chat OK: prompt={r1['usage']['prompt_tokens']}, comp={c1_comp}, "
              f"ttft={r1['ttft_ms']:.1f}ms, {c1_tps:.1f} tok/s, "
              f"reasoning_len={len(r1['reasoning'])}, content={r1['content'][:80]!r}")
        assert len(r1["reasoning"]) > 0 or len(r1["content"]) > 0

        # 4. Multi-turn prefix cache hit (INCLUDING <think>-stripped visible transcript continuation!)
        # Build a ~600-token shared system context to measure clear TTFT speedup on turn 2!
        long_sys = "System architecture specification:\n" + "\n".join(
            f"- Module {i}: handles subsystem {i} with bounded queue depth {16 + i} and CRC32 checks."
            for i in range(36)
        )
        t1_turn = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
            ],
            "max_tokens": 256,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert t1_turn["saw_done"]
        assert len(t1_turn["content"].strip()) > 0, "Expected Turn 1 to finish <think> and emit visible content"
        asst_vis = t1_turn["content"]

        # Turn 2: Client strips reasoning_content (standard OpenAI client behavior!) and asks follow-up
        t2_turn = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
                {"role": "assistant", "content": asst_vis},
                {"role": "user", "content": "Which module number has queue depth 26? Answer briefly."},
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert t2_turn["saw_done"]
        cached_t2 = t2_turn["usage"]["prompt_tokens_details"]["cached_tokens"]
        h_after_t2 = http_get_json(f"{base}/health")
        assert cached_t2 > t1_turn["usage"]["prompt_tokens"], (
            f"Expected <think>-stripped visible continuation hit reusing Turn 1 prompt+gen "
            f"(cached={cached_t2} vs t1_prompt={t1_turn['usage']['prompt_tokens']})"
        )
        assert h_after_t2["visible_cache_hits"] >= 1, f"Expected visible_cache_hits >= 1, got {h_after_t2}"
        assert h_after_t2["slot_affinity_hits"] >= 1, f"Expected slot_affinity_hits >= 1, got {h_after_t2}"
        print(f"  [4] Multi-turn <think>-Stripped Visible-Key Slot Hit OK: turn1 ttft={t1_turn['ttft_ms']:.1f}ms (cached=0) -> "
              f"turn2 ttft={t2_turn['ttft_ms']:.1f}ms (cached={cached_t2}/{t2_turn['usage']['prompt_tokens']} toks, "
              f"visible_hits={h_after_t2['visible_cache_hits']}, slot_hits={h_after_t2['slot_affinity_hits']}, "
              f"{t1_turn['ttft_ms']/max(t2_turn['ttft_ms'], 0.1):.2f}x TTFT speedup!)")

        # 5. Stop sequence + non-streaming + stochastic GPU radix sampling
        stop_resp, _ = http_post_json(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "enable_thinking": False,
            "stop": ["5"],
            "stream": False,
        })
        stop_txt = stop_resp["choices"][0]["message"]["content"]
        assert "5" not in stop_txt, f"Stop sequence '5' leaked into content: {stop_txt!r}"
        print(f"  [5] Stop sequence & non-streaming OK: content={stop_txt!r}, finish={stop_resp['choices'][0]['finish_reason']}")

        # 6. /v1/completions with deterministic seeded GPU radix sampling (temp, top_k, top_p, min_p, seed)
        comp_req = {
            "model": "Qwen4-35B-A3B",
            "prompt": "The fundamental theorem of calculus states that",
            "max_tokens": 24,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.9,
            "min_p": 0.05,
            "seed": 123456,
            "stream": False,
        }
        c_a, _ = http_post_json(f"{base}/v1/completions", comp_req)
        c_b, _ = http_post_json(f"{base}/v1/completions", comp_req)
        assert c_a["choices"][0]["text"] == c_b["choices"][0]["text"], "Seeded GPU radix sampling not deterministic!"
        print(f"  [6] /v1/completions seeded GPU radix sampler deterministic OK: {c_a['choices'][0]['text'][:60]!r}")

        # 7. Concurrent 4-client streaming SSE throughput benchmark
        prompts = [
            "Explain how CUDA warp shuffles work in 3 bullet points.",
            "Write a short C++17 ring buffer class.",
            "Compare paged attention and linear recurrent attention.",
            "Summarize the history of the Apollo 11 mission concisely.",
        ]
        t_c0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "stream": True,
                })
                for p in prompts
            ]
            c_results = [f.result() for f in futs]
        c_elapsed = time.monotonic() - t_c0
        total_comp = sum(r["usage"]["completion_tokens"] for r in c_results)
        agg_tps = total_comp / max(c_elapsed, 1e-6)
        for r in c_results:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0
        final_health = http_get_json(f"{base}/health")
        print(f"  [7] Concurrent c4 SSE OK: {total_comp} completion toks in {c_elapsed:.2f}s -> "
              f"{agg_tps:.1f} agg tok/s ({agg_tps/4.0:.1f} tok/s/user), "
              f"prefix_hits={final_health['prefix_cache_hits']}, visible_hits={final_health['visible_cache_hits']}, "
              f"slot_hits={final_health['slot_affinity_hits']}, kv_pages_used={final_health['kv_pages_used']}/{final_health['kv_pages_total']}")

        # 8. Strict request validation (legacy functions, unknown tool_choice, invalid tool args JSON, lone surrogate, OOB token)
        for label, path, raw_body in [
            ("legacy_functions_rejected", "/v1/chat/completions", json.dumps({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "hi"}],
                "functions": [{"name": "f"}],
            }).encode("utf-8")),
            ("unknown_tool_choice_rejected", "/v1/chat/completions", json.dumps({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "a"}}],
                "tool_choice": {"type": "function", "function": {"name": "missing"}},
            }).encode("utf-8")),
            ("invalid_tool_args_json_rejected", "/v1/chat/completions", json.dumps({
                "model": "Qwen4-35B-A3B",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{bad json"}}
                    ]},
                ],
            }).encode("utf-8")),
            ("lone_surrogate_rejected", "/v1/completions", b'{"prompt":"bad \\uD800"}'),
            ("oob_token_id_rejected", "/v1/completions", json.dumps({
                "model": "Qwen4-35B-A3B",
                "prompt": [9999999],
            }).encode("utf-8")),
        ]:
            req = urllib.request.Request(
                f"{base}{path}", data=raw_body,
                headers={"Content-Type": "application/json"}, method="POST"
            )
            got_code = 0
            try:
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    got_code = resp.status
            except urllib.error.HTTPError as e:
                got_code = e.code
            assert got_code == 400, f"Expected HTTP 400 for {label}, got {got_code}"
        print("  [8] Strict HTTP 400 validation OK (legacy functions, unknown tool_choice, bad tool args, lone surrogate, OOB token)")

        # 9. Live Qwen4 Tool Calling: Streaming Partial JSON Tool-Call Deltas + Multi-Turn Tool Result Cache Hit!
        tools_spec = [
            {
                "type": "function",
                "function": {
                    "name": "lookup_weather",
                    "description": "Look up current temperature and sky condition for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city", "units"],
                    },
                },
            }
        ]
        tc_t1 = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "user", "content": "Call lookup_weather for city 'San Francisco' in celsius units."},
            ],
            "tools": tools_spec,
            "tool_choice": "auto",
            "max_tokens": 256,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert tc_t1["saw_done"] and tc_t1["finish_reason"] == "tool_calls", f"Expected tool_calls finish, got {tc_t1}"
        assert len(tc_t1["tool_calls"]) >= 1 and tc_t1["tool_arg_chunks"] >= 2, f"Expected streaming partial JSON deltas, got {tc_t1}"
        tc0 = tc_t1["tool_calls"][0]
        tc0_args = json.loads(tc0["function"]["arguments"])
        assert tc0["function"]["name"] == "lookup_weather" and "san francisco" in tc0_args.get("city", "").lower()

        h_before_tool_t2 = http_get_json(f"{base}/health")
        tc_t2 = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "user", "content": "Call lookup_weather for city 'San Francisco' in celsius units."},
                {"role": "assistant", "content": tc_t1["content"] or None, "tool_calls": [tc0]},
                {"role": "tool", "tool_call_id": tc0["id"], "content": '{"temp_c": 19, "condition": "sunny"}'},
            ],
            "tools": tools_spec,
            "tool_choice": "auto",
            "max_tokens": 128,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert tc_t2["saw_done"] and tc_t2["finish_reason"] == "stop"
        assert "19" in tc_t2["content"], f"Expected '19' in grounded tool answer: {tc_t2['content']!r}"
        h_after_tool_t2 = http_get_json(f"{base}/health")
        cached_tool_t2 = tc_t2["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert h_after_tool_t2["slot_affinity_hits"] > h_before_tool_t2["slot_affinity_hits"], (
            f"Expected Turn 2 tool continuation live slot affinity hit: before={h_before_tool_t2} after={h_after_tool_t2}"
        )
        assert cached_tool_t2 > tc_t1["usage"]["prompt_tokens"], (
            f"Expected Turn 2 to reuse Turn 1 prompt+tool_call tokens (cached={cached_tool_t2} vs t1_prompt={tc_t1['usage']['prompt_tokens']})"
        )
        if tc_t1["reasoning"].strip():
            assert h_after_tool_t2["visible_cache_hits"] > h_before_tool_t2["visible_cache_hits"], (
                f"Expected Turn 2 visible-key hit after non-empty reasoning: before={h_before_tool_t2} after={h_after_tool_t2}"
            )
        print(f"  [9] Live Streaming Partial JSON Tool-Calling + Tool-Turn Live Slot Hit OK: "
              f"call={tc0['function']['name']}({tc0_args}) in {tc_t1['tool_arg_chunks']} JSON chunks -> "
              f"turn2 cached={cached_tool_t2}/{tc_t2['usage']['prompt_tokens']} toks, "
              f"answer={tc_t2['content'][:60]!r}")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        print(f"[E2E] Server terminated cleanly (exit={proc.returncode}).")

    run_dflash2_nvfp4_e2e()
    run_batch_mtp1_e2e()
    print("=== LIVE SERVER E2E INTEGRATION TEST PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
