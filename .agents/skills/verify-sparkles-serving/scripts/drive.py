#!/usr/bin/env python3
"""
HTTP/SSE behavioral verification driver for build/sparkles_server.
Exercises each mapped user-facing feature over real TCP/HTTP/SSE and saves
structured evidence JSON artifacts to --evidence-dir.
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request


def http_get_json(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload, timeout: float = 120.0):
    raw = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=raw, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return e.code, parsed, time.monotonic() - t0


def http_post_sse(url: str, payload: dict, timeout: float = 120.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    ttft = None
    reasoning = []
    content = []
    text_chunks = []
    usage = None
    finish_reason = None
    saw_done = False
    frames = 0
    saw_role = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                saw_done = True
                break
            frames += 1
            obj = json.loads(body)
            if "error" in obj:
                return {"status": status, "error": obj["error"], "saw_done": False, "frames": frames}
            if "usage" in obj and obj["usage"] is not None:
                usage = obj["usage"]
            choices = obj.get("choices", [])
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta", {})
                if delta.get("role") == "assistant":
                    saw_role = True
                rc = delta.get("reasoning_content")
                if rc:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    reasoning.append(rc)
                ct = delta.get("content")
                if ct:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    content.append(ct)
                tx = c0.get("text")
                if tx:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    text_chunks.append(tx)

    elapsed = time.monotonic() - t0
    return {
        "status": status,
        "saw_done": saw_done,
        "saw_role": saw_role,
        "frames": frames,
        "ttft_ms": (ttft if ttft is not None else elapsed) * 1e3,
        "elapsed_s": elapsed,
        "reasoning": "".join(reasoning),
        "content": "".join(content),
        "text": "".join(text_chunks),
        "usage": usage,
        "finish_reason": finish_reason,
    }


def raw_tcp_exchange(base_url: str, wire_bytes: bytes, timeout: float = 10.0) -> tuple[int, str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall(wire_bytes)
        chunks = []
        while True:
            try:
                buf = sock.recv(4096)
            except socket.timeout:
                break
            if not buf:
                break
            chunks.append(buf)
    resp = b"".join(chunks).decode("utf-8", errors="replace")
    first_line = resp.split("\r\n", 1)[0]
    parts = first_line.split(" ")
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    return code, resp


def drive_chat_sse(base: str) -> dict:
    r_sse = http_post_sse(f"{base}/v1/chat/completions", {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": "You are a concise math assistant."},
            {"role": "user", "content": "What is 17 * 23? Show brief reasoning then give the final answer."},
        ],
        "max_tokens": 160,
        "temperature": 0.0,
        "stream": True,
    })
    assert r_sse["status"] == 200 and r_sse["saw_done"] and r_sse["saw_role"]
    assert r_sse["usage"] and r_sse["usage"]["completion_tokens"] > 0
    assert "391" in r_sse["content"], f"Expected 391 in content: {r_sse['content']!r}"

    st_code, stop_resp, _ = http_post_json(f"{base}/v1/chat/completions", {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "enable_thinking": False,
        "stop": ["5"],
        "stream": False,
    })
    assert st_code == 200
    msg = stop_resp["choices"][0]["message"]
    assert "5" not in msg["content"], f"Stop sequence leaked: {msg['content']!r}"
    assert stop_resp["choices"][0]["finish_reason"] == "stop"
    assert not msg.get("reasoning_content"), "enable_thinking=False should not emit reasoning_content"

    return {
        "feature": "chat-sse",
        "passed": True,
        "sse": {
            "prompt_tokens": r_sse["usage"]["prompt_tokens"],
            "completion_tokens": r_sse["usage"]["completion_tokens"],
            "ttft_ms": round(r_sse["ttft_ms"], 2),
            "tok_s": round(r_sse["usage"]["completion_tokens"] / max(r_sse["elapsed_s"], 1e-6), 2),
            "reasoning_len": len(r_sse["reasoning"]),
            "content_preview": r_sse["content"][:120],
        },
        "stop_nonstream": {
            "content": msg["content"],
            "finish_reason": stop_resp["choices"][0]["finish_reason"],
        },
    }


def drive_prefix_cache(base: str) -> dict:
    _, h_before = http_get_json(f"{base}/health")
    long_sys = "System architecture specification:\n" + "\n".join(
        f"- Module {i}: handles subsystem {i} with bounded queue depth {16 + i} and CRC32 checks."
        for i in range(36)
    )
    t1 = http_post_sse(f"{base}/v1/chat/completions", {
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
    assert t1["saw_done"] and len(t1["content"].strip()) > 0

    t2 = http_post_sse(f"{base}/v1/chat/completions", {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
            {"role": "assistant", "content": t1["content"]},
            {"role": "user", "content": "Which module number has queue depth 26? Answer briefly."},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "enable_thinking": True,
        "stream": True,
    })
    assert t2["saw_done"]
    _, h_after_t2 = http_get_json(f"{base}/health")

    cached_t2 = t2["usage"]["prompt_tokens_details"]["cached_tokens"]
    vis_delta = h_after_t2["visible_cache_hits"] - h_before["visible_cache_hits"]
    slot_delta = h_after_t2["slot_affinity_hits"] - h_before["slot_affinity_hits"]
    assert cached_t2 > t1["usage"]["prompt_tokens"], (
        f"Expected cached_t2 ({cached_t2}) > t1 prompt ({t1['usage']['prompt_tokens']})"
    )
    assert vis_delta >= 1 and slot_delta >= 1, f"Expected visible+slot hit, got vis={vis_delta}, slot={slot_delta}"

    # Explicit historical reasoning MUST NOT falsely trigger a visible-key hit
    t2_explicit = http_post_sse(f"{base}/v1/chat/completions", {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
            {"role": "assistant", "reasoning_content": "Explicit custom reasoning override.", "content": t1["content"]},
            {"role": "user", "content": "Which module number has queue depth 26? Answer briefly."},
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "enable_thinking": False,
        "stream": True,
    })
    assert t2_explicit["saw_done"]
    _, h_after_exp = http_get_json(f"{base}/health")
    exp_vis_delta = h_after_exp["visible_cache_hits"] - h_after_t2["visible_cache_hits"]
    assert exp_vis_delta == 0, f"Explicit historical reasoning falsely matched visible key (delta={exp_vis_delta})"

    return {
        "feature": "prefix-cache",
        "passed": True,
        "turn1_ttft_ms": round(t1["ttft_ms"], 2),
        "turn2_ttft_ms": round(t2["ttft_ms"], 2),
        "ttft_speedup": round(t1["ttft_ms"] / max(t2["ttft_ms"], 0.1), 2),
        "turn1_prompt_tokens": t1["usage"]["prompt_tokens"],
        "turn2_prompt_tokens": t2["usage"]["prompt_tokens"],
        "turn2_cached_tokens": cached_t2,
        "visible_hit_delta": vis_delta,
        "slot_hit_delta": slot_delta,
        "explicit_reasoning_vis_delta": exp_vis_delta,
    }


def drive_sampling_completions(base: str) -> dict:
    # 64-bit seed > 2^53 verifies exact uint64 parsing without double precision loss
    req_a = {
        "model": "Qwen4-35B-A3B",
        "prompt": "The fundamental theorem of calculus states that",
        "max_tokens": 24,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.9,
        "min_p": 0.05,
        "seed": 9007199254740993,
        "stream": False,
    }
    s1, r1, _ = http_post_json(f"{base}/v1/completions", req_a)
    s2, r2, _ = http_post_json(f"{base}/v1/completions", req_a)
    assert s1 == 200 and s2 == 200
    assert r1["choices"][0]["text"] == r2["choices"][0]["text"], "Deterministic seeded sampling diverged"

    req_b = dict(req_a, seed=9007199254740994)
    s3, r3, _ = http_post_json(f"{base}/v1/completions", req_b)
    assert s3 == 200

    # Token-ID array prompt
    s4, r4, _ = http_post_json(f"{base}/v1/completions", {
        "model": "Qwen4-35B-A3B",
        "prompt": [785, 3691, 2000],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": False,
    })
    assert s4 == 200 and r4["usage"]["prompt_tokens"] == 3

    # Streaming + echo
    r_echo = http_post_sse(f"{base}/v1/completions", {
        "model": "Qwen4-35B-A3B",
        "prompt": "Hello ",
        "max_tokens": 8,
        "temperature": 0.0,
        "echo": True,
        "stream": True,
    })
    assert r_echo["status"] == 200 and r_echo["saw_done"] and r_echo["text"].startswith("Hello ")

    return {
        "feature": "sampling-completions",
        "passed": True,
        "seeded_text": r1["choices"][0]["text"],
        "alt_seed_text": r3["choices"][0]["text"],
        "token_array_prompt_tokens": r4["usage"]["prompt_tokens"],
        "stream_echo_text": r_echo["text"],
    }


def drive_concurrency_batching(base: str) -> dict:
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
        results = [f.result() for f in futs]
    elapsed = time.monotonic() - t0
    total_comp = sum(r["usage"]["completion_tokens"] for r in results)
    for r in results:
        assert r["saw_done"] and r["usage"]["completion_tokens"] > 0

    # Intentional mid-stream client disconnect cancellation check
    parsed = urllib.parse.urlparse(base)
    body = json.dumps({
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "Write a 500-word essay on compiler design."}],
        "max_tokens": 256,
        "temperature": 0.0,
        "enable_thinking": False,
        "stream": True,
    }).encode("utf-8")
    wire = (
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode("utf-8") + body
    with socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 8000), timeout=10.0) as sock:
        sock.sendall(wire)
        _ = sock.recv(512)
        # Abruptly drop socket mid-stream!

    drained = False
    h_after = {}
    for _ in range(30):
        _, h_after = http_get_json(f"{base}/health")
        if h_after.get("active_slots", 1) == 0:
            drained = True
            break
        time.sleep(0.1)
    assert drained, f"Server did not cancel disconnected client slot cleanly: {h_after}"

    return {
        "feature": "concurrency-batching",
        "passed": True,
        "c4_total_completion_tokens": total_comp,
        "c4_elapsed_s": round(elapsed, 3),
        "c4_agg_tok_s": round(total_comp / max(elapsed, 1e-6), 2),
        "disconnect_drained_active_slots": h_after["active_slots"],
        "kv_pages_used": h_after["kv_pages_used"],
        "kv_pages_total": h_after["kv_pages_total"],
    }


def drive_protocol_hardening(base: str) -> dict:
    checks = {}

    # 1. Valid chunked Transfer-Encoding POST /v1/completions -> 200
    payload = json.dumps({
        "model": "Qwen4-35B-A3B",
        "prompt": "2 + 2 =",
        "max_tokens": 4,
        "temperature": 0.0,
    }).encode("utf-8")
    p1, p2 = payload[:16], payload[16:]
    chunked_wire = (
        b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
        + f"{len(p1):x}\r\n".encode("ascii") + p1 + b"\r\n"
        + f"{len(p2):x}\r\n".encode("ascii") + p2 + b"\r\n"
        + b"0\r\n\r\n"
    )
    c_chunked, _ = raw_tcp_exchange(base, chunked_wire)
    assert c_chunked == 200, f"Expected 200 for valid chunked request, got {c_chunked}"
    checks["valid_chunked"] = c_chunked

    # 2. Conflicting Content-Length + Transfer-Encoding -> 400
    bad_framing = (
        b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
    )
    c_conflict, _ = raw_tcp_exchange(base, bad_framing)
    assert c_conflict == 400, f"Expected 400 for conflicting CL+TE, got {c_conflict}"
    checks["conflicting_cl_te"] = c_conflict

    # 3. Tools rejected -> 400
    c_tools, _, _ = http_post_json(f"{base}/v1/chat/completions", {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
    })
    assert c_tools == 400
    checks["tools_rejected"] = c_tools

    # 4. Role 'tool' rejected -> 400
    c_tool_role, _, _ = http_post_json(f"{base}/v1/chat/completions", {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "tool", "content": "result"}],
    })
    assert c_tool_role == 400
    checks["tool_role_rejected"] = c_tool_role

    # 5. Lone UTF-16 surrogate rejected -> 400
    c_surr, _, _ = http_post_json(f"{base}/v1/completions", b'{"prompt":"bad \\uD800"}')
    assert c_surr == 400
    checks["lone_surrogate_rejected"] = c_surr

    # 6. Out-of-range token ID rejected -> 400
    c_oob, _, _ = http_post_json(f"{base}/v1/completions", {"prompt": [9999999]})
    assert c_oob == 400
    checks["oob_token_id_rejected"] = c_oob

    # 7. Non-integer seed & invalid top_p rejected -> 400
    c_seed, _, _ = http_post_json(f"{base}/v1/completions", {"prompt": "hi", "seed": 1.5})
    c_topp, _, _ = http_post_json(f"{base}/v1/completions", {"prompt": "hi", "top_p": 0.0})
    assert c_seed == 400 and c_topp == 400
    checks["bad_seed_rejected"] = c_seed
    checks["bad_top_p_rejected"] = c_topp

    # 8. Unknown route -> 404, OPTIONS -> 204
    c_404, _ = raw_tcp_exchange(base, b"GET /v1/unknown HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    c_opt, _ = raw_tcp_exchange(base, b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    assert c_404 == 404 and c_opt == 204
    checks["unknown_route_404"] = c_404
    checks["options_204"] = c_opt

    return {"feature": "protocol-hardening", "passed": True, "checks": checks}


def _find_opencode_bin() -> str | None:
    p = shutil.which("opencode")
    if p:
        return p
    cand = "~/.opencode/bin/opencode"
    return cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None


def _run_opencode_turn(oc_bin: str, workdir: str, prompt: str, session_id: str | None = None,
                       timeout: float = 90.0) -> dict:
    cmd = [
        oc_bin, "run", "--standalone", "--archived", "--format", "json",
        "--agent", "chat", "--model", "sparkles/Qwen4-35B-A3B",
    ]
    if session_id:
        cmd.extend(["--session", session_id])
    cmd.append(prompt)
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    elapsed = time.monotonic() - t0
    out_str = p.stdout.decode("utf-8", errors="replace")
    err_str = p.stderr.decode("utf-8", errors="replace")
    assert p.returncode == 0, f"opencode exited {p.returncode}: stdout={out_str[-400:]!r} stderr={err_str[-400:]!r}"

    sid = session_id
    texts = []
    tokens = None
    reason = None
    errors = []
    for line in out_str.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not sid and "sessionID" in obj:
            sid = obj["sessionID"]
        if obj.get("type") == "text":
            texts.append(obj.get("part", {}).get("text", ""))
        elif obj.get("type") == "step_finish":
            part = obj.get("part", {})
            reason = part.get("reason")
            tokens = part.get("tokens")
        elif obj.get("type") == "error":
            errors.append(obj.get("error"))
    assert not errors, f"opencode emitted error events: {errors}"
    return {
        "session_id": sid,
        "text": "".join(texts).strip(),
        "reason": reason,
        "tokens": tokens,
        "elapsed_s": round(elapsed, 3),
    }


def drive_opencode_sessions(base: str) -> dict:
    oc_bin = _find_opencode_bin()
    if not oc_bin:
        raise RuntimeError("opencode binary not found in PATH or ~/.opencode/bin/opencode")

    oc_dir = tempfile.mkdtemp(prefix="sparkles-opencode-")
    try:
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "model": "sparkles/Qwen4-35B-A3B",
            "agent": {
                "chat": {
                    "mode": "primary",
                    "description": "Chat-only agent without tool calls",
                    "tools": {"*": False},
                }
            },
            "provider": {
                "sparkles": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Sparkles Local",
                    "options": {"baseURL": f"{base}/v1", "apiKey": "local-sparkles"},
                    "models": {
                        "Qwen4-35B-A3B": {
                            "name": "Qwen4-35B-A3B",
                            "tool_call": False,
                            "reasoning": True,
                            "limit": {"context": 8192, "output": 1024},
                        }
                    },
                }
            },
        }
        with open(os.path.join(oc_dir, "opencode.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        _, h_before = http_get_json(f"{base}/health")

        # 1. Single OpenCode session Turn 1
        t1 = _run_opencode_turn(oc_bin, oc_dir, "What is 19 * 21? Reply with just the final number.")
        assert t1["session_id"], "Expected session_id from OpenCode Turn 1"
        assert "399" in t1["text"], f"Expected '399' in OpenCode Turn 1 output: {t1['text']!r}"

        # 2. Multi-turn continuation via --session <id> (verifies OpenCode reads cached_tokens!)
        t2 = _run_opencode_turn(
            oc_bin, oc_dir,
            "Now add 1 to your previous answer and reply with just the number.",
            session_id=t1["session_id"],
        )
        assert "400" in t2["text"], f"Expected '400' in OpenCode Turn 2 output: {t2['text']!r}"
        cache_read_t2 = (t2["tokens"] or {}).get("cache", {}).get("read", 0)
        assert cache_read_t2 >= 300, f"Expected OpenCode Turn 2 cache.read >= 300, got {t2['tokens']}"

        # 3. Three concurrent independent OpenCode sessions in parallel
        conc_specs = [
            ("What is 11 * 12? Reply with just the final number.", "132"),
            ("What is 13 * 14? Reply with just the final number.", "182"),
            ("What is 15 * 16? Reply with just the final number.", "240"),
        ]
        t_c0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(_run_opencode_turn, oc_bin, oc_dir, p) for p, _ in conc_specs]
            conc_res = [f.result() for f in futs]
        conc_elapsed = time.monotonic() - t_c0
        for (prompt, expect), res in zip(conc_specs, conc_res):
            assert expect in res["text"], f"Concurrent OpenCode mismatch for {prompt!r}: got {res['text']!r}"

        _, h_after = http_get_json(f"{base}/health")
        assert h_after["active_slots"] == 0, f"Expected active_slots==0 after OpenCode runs: {h_after}"
        assert h_after["prefix_cache_hits"] > h_before["prefix_cache_hits"]

        return {
            "feature": "opencode-sessions",
            "passed": True,
            "turn1": t1,
            "turn2": t2,
            "turn2_cache_read": cache_read_t2,
            "concurrent_3_elapsed_s": round(conc_elapsed, 3),
            "concurrent_results": [{"text": r["text"], "tokens": r["tokens"]} for r in conc_res],
            "prefix_cache_hits_delta": h_after["prefix_cache_hits"] - h_before["prefix_cache_hits"],
        }
    finally:
        shutil.rmtree(oc_dir, ignore_errors=True)


DRIVERS = {
    "chat-sse": drive_chat_sse,
    "prefix-cache": drive_prefix_cache,
    "sampling-completions": drive_sampling_completions,
    "concurrency-batching": drive_concurrency_batching,
    "protocol-hardening": drive_protocol_hardening,
    "opencode-sessions": drive_opencode_sessions,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--feature", required=True, choices=list(DRIVERS.keys()) + ["all"])
    ap.add_argument("--evidence-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.evidence_dir, exist_ok=True)
    base = args.url.rstrip("/")
    targets = list(DRIVERS.keys()) if args.feature == "all" else [args.feature]

    summary = {"url": base, "features": {}, "all_passed": True}
    for name in targets:
        print(f"[drive] Running feature '{name}'...")
        res = DRIVERS[name](base)
        out_path = os.path.join(args.evidence_dir, f"{name}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        summary["features"][name] = res
        print(f"[drive] PASS '{name}' -> {out_path}")

    sum_path = os.path.join(args.evidence_dir, "summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[drive] Summary written to {sum_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
