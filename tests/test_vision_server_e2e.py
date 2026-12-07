#!/usr/bin/env python3
"""
End-to-end live multimodal serving verification for Qwen4 Vision in build/sparkles_server.

Verifies all 12 live multimodal tests:
  [V1] Auto-discovered vision /health: has_vision == True, vision_loaded == True, lazy_graph_captures == 0
  [V2] OpenAI /v1/chat/completions PNG (ocr_banner.png): reads "SPARKLES 2026 GB10" and "48291"
  [V3] OpenAI /v1/chat/completions JPEG (chart_bars re-encoded Q90): identifies bars A, B, C and value 30
  [V4] Multi-turn Turn-2 prefix cache hit on SAME image: cached_tokens > 80, answers "48291", lazy_graph_captures == 0
  [V5] Collision immunity on IDENTICAL resolution (384x192) DIFFERENT image ("OMEGA 73914"):
       identical token count, must NOT return "48291", must read "OMEGA" and "73914"
  [V6] OpenAI /v1/responses (input_image data URI) + previous_response_id Turn-2 follow-up
  [V7] Anthropic /v1/messages (type="image", source.type="base64", media_type="image/png")
  [V8] Concurrent mixed c4 wave (2 different images + 2 text-only prompts simultaneously) + lazy_graph_captures == 0
  [V9] Strict HTTP 400 validation: remote URL, malformed base64, non-image bytes rejected (400);
       literal "<|image_pad|>" text prompt does not crash or corrupt
  [V10] --no-vision opt-out: has_vision == False, GPU RAM drops by ~0.85 GB, image request returns HTTP 400
  [V11] --kv-disk-dir disk-persisted image prefix cache across server restart + accurate answer + lazy_graph_captures == 0
  [V12] Multi-turn Turn-1 image + Turn-2 second image on visible prefix cache hit:
        cached_tokens > 80, reply lists both "48291" and "73914", lazy_graph_captures == 0
"""
import base64
import concurrent.futures
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.environ.get(
    "SPARKLES_MODEL", os.path.join(REPO_ROOT, "models/qwen4_recipe_b_plus_h2.q4gb10")
)
PLE_FP8_PATH = os.environ.get(
    "SPARKLES_PLE_FP8", os.path.join(REPO_ROOT, "models/qwen4_ple_fp8.bin")
)
SERVER_BIN = os.environ.get("SPARKLES_SERVER", os.path.join(REPO_ROOT, "build/sparkles_server"))
ORACLE_DIR = "/tmp/qwen4_vision_oracle"

OCR_PROMPT = "Read the exact text and number shown in this image."
CHART_PROMPT = "Describe what you see concisely."


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_banner_png(line1: str, line2: str, width: int = 384, height: int = 192) -> bytes:
    img = Image.new("RGB", (width, height), (18, 24, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, width - 9, height - 9], outline=(90, 180, 255), width=4)
    f1 = load_font(34)
    f2 = load_font(34)
    draw.text((28, 38), line1, fill=(248, 250, 252), font=f1)
    draw.text((28, 108), line2, fill=(250, 204, 21), font=f2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def load_or_render_ocr_banner_png() -> bytes:
    p = os.path.join(ORACLE_DIR, "ocr_banner.png")
    if os.path.isfile(p):
        with open(p, "rb") as f:
            return f.read()
    return render_banner_png("SPARKLES 2026 GB10", "CODE: 48291", 384, 192)


def load_or_render_chart_bars_jpeg(quality: int = 90) -> bytes:
    p = os.path.join(ORACLE_DIR, "chart_bars.png")
    if os.path.isfile(p):
        img = Image.open(p).convert("RGB")
    else:
        img = Image.new("RGB", (320, 256), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        f = load_font(18)
        draw.line([(48, 20), (48, 210), (300, 210)], fill=(0, 0, 0), width=2)
        bars = [("A", 30, (220, 40, 40)), ("B", 60, (40, 160, 40)), ("C", 90, (40, 80, 220))]
        for idx, (lbl, val, col) in enumerate(bars):
            x0 = 80 + idx * 72
            h = int(val * 1.8)
            draw.rectangle([x0, 210 - h, x0 + 44, 210], fill=col)
            draw.text((x0 + 14, 216), lbl, fill=(0, 0, 0), font=f)
            draw.text((x0 + 8, 210 - h - 22), str(val), fill=(0, 0, 0), font=f)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def to_data_uri(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def http_get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def http_post_raw(url: str, payload: dict, timeout: float = 180.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return e.code, body


def http_post_json(url: str, payload: dict, timeout: float = 180.0) -> tuple[dict, float]:
    t0 = time.monotonic()
    status, body = http_post_raw(url, payload, timeout=timeout)
    elapsed = time.monotonic() - t0
    if status != 200:
        raise AssertionError(f"POST {url} returned HTTP {status}: {body}")
    return body, elapsed


def launch_server(extra_args: list[str], label: str) -> tuple[subprocess.Popen, str, dict]:
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        SERVER_BIN,
        "--model", MODEL_PATH,
        "--ple-fp8-file", PLE_FP8_PATH,
        "--max-ctx", "8192",
        "--max-batch", "8",
        "--host", "127.0.0.1",
        "--port", str(port),
    ] + extra_args
    print(f"[VISION-E2E:{label}] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < 180.0:
            if proc.poll() is not None:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"Server ({label}) exited early (rc={proc.returncode}):\n{err}")
            try:
                h = http_get_json(f"{base}/health", timeout=2.0)
                if h.get("status") == "ok":
                    print(
                        f"[VISION-E2E:{label}] Ready in {time.monotonic() - t0:.1f}s "
                        f"(has_vision={h.get('has_vision')}, vision_loaded={h.get('vision_loaded')}, "
                        f"gpu_gb={h.get('gpu_allocated_gb'):.2f}, lazy_caps={h.get('lazy_graph_captures')})",
                        flush=True,
                    )
                    return proc, base, h
            except Exception:
                time.sleep(0.25)
        raise RuntimeError(f"Server ({label}) timed out waiting for /health")
    except Exception:
        stop_server_clean(proc, label, check_rc=False)
        raise


def stop_server_clean(proc: subprocess.Popen | None, label: str, check_rc: bool = True) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    rc = proc.returncode
    print(f"[VISION-E2E:{label}] Stopped cleanly (rc={rc})", flush=True)
    if check_rc and rc != 0:
        err = proc.stderr.read() if proc.stderr else ""
        raise AssertionError(f"Server ({label}) exited abnormally with rc={rc}:\n{err}")


def make_long_system_prompt() -> str:
    # > 512 tokens so the multimodal checkpoint qualifies for --kv-disk-dir persistence
    # (kv_disk_min_tokens defaults to 512).
    lines = [
        "You are Sparkles Multimodal Quality Assurance Assistant operating on NVIDIA DGX Spark GB10.",
        "Follow these strict visual inspection and OCR protocol rules for every document and banner:",
    ]
    for i in range(1, 36):
        lines.append(
            f"Rule {i:02d}: Carefully examine every visible character, digit, color, label, and layout "
            f"element in the attached image without guessing, fabricating, or hallucinating missing fields; "
            f"preserve exact uppercase lettering and numeric verification codes verbatim."
        )
    return "\n".join(lines)


def main() -> int:
    ocr_png = load_or_render_ocr_banner_png()
    chart_jpg = load_or_render_chart_bars_jpeg(quality=90)
    omega_png = render_banner_png("OMEGA 73914", "CODE: 73914", width=384, height=192)

    ocr_uri = to_data_uri(ocr_png, "image/png")
    chart_uri = to_data_uri(chart_jpg, "image/jpeg")
    omega_uri = to_data_uri(omega_png, "image/png")
    ocr_b64 = base64.b64encode(ocr_png).decode("ascii")

    kv_disk_dir = tempfile.mkdtemp(prefix="sparkles_vision_kvdisk_")
    results: dict[str, str] = {}
    gpu_gb_with_vision = 0.0
    gpu_gb_no_vision = 0.0
    max_lazy_caps = 0
    disk_sys_prompt = make_long_system_prompt()
    disk_turn1_reply = ""

    try:
        # =====================================================================
        # Server 1: Auto-discovered Vision ON + --kv-disk-dir
        # =====================================================================
        proc1 = None
        try:
            proc1, base1, h1 = launch_server(
                ["--kv-disk-dir", kv_disk_dir],
                "vision-auto",
            )

            # [V1] Auto-discovered vision /health
            assert h1.get("has_vision") is True, f"[V1] Expected has_vision=True, got {h1}"
            assert h1.get("vision_loaded") is True, f"[V1] Expected vision_loaded=True, got {h1}"
            assert h1.get("lazy_graph_captures") == 0, f"[V1] Expected lazy_graph_captures=0, got {h1}"
            assert h1.get("kv_disk_enabled") is True, f"[V1] Expected kv_disk_enabled=True, got {h1}"
            gpu_gb_with_vision = float(h1["gpu_allocated_gb"])
            results["V1"] = (
                f"PASS (has_vision=True, vision_loaded=True, gpu_gb={gpu_gb_with_vision:.2f}, lazy=0)"
            )
            print(f"[V1] {results['V1']}", flush=True)

            # [V2] OpenAI /v1/chat/completions PNG (ocr_banner.png)
            v2_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": ocr_uri}},
                        {"type": "text", "text": OCR_PROMPT},
                    ],
                }
            ]
            r_v2, dt_v2 = http_post_json(
                f"{base1}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": v2_messages,
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            v2_text = r_v2["choices"][0]["message"]["content"]
            v2_ptok = r_v2["usage"]["prompt_tokens"]
            assert "SPARKLES 2026 GB10" in v2_text and "48291" in v2_text, (
                f"[V2] OCR mismatch: {v2_text!r}"
            )
            results["V2"] = f"PASS (prompt_toks={v2_ptok}, {dt_v2*1000:.0f}ms, reply={v2_text!r})"
            print(f"[V2] {results['V2']}", flush=True)

            # [V3] OpenAI /v1/chat/completions JPEG (chart_bars re-encoded Q90)
            r_v3, dt_v3 = http_post_json(
                f"{base1}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": chart_uri}},
                                {"type": "text", "text": CHART_PROMPT},
                            ],
                        }
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            v3_text = r_v3["choices"][0]["message"]["content"]
            assert all(lbl in v3_text for lbl in ("A", "B", "C")) and "30" in v3_text, (
                f"[V3] JPEG chart description mismatch: {v3_text!r}"
            )
            results["V3"] = f"PASS ({dt_v3*1000:.0f}ms, reply={v3_text[:110]!r})"
            print(f"[V3] {results['V3']}", flush=True)

            # [V4] Multi-turn Turn-2 prefix cache hit on SAME image (ocr_banner.png)
            r_v4, dt_v4 = http_post_json(
                f"{base1}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        v2_messages[0],
                        {"role": "assistant", "content": v2_text},
                        {"role": "user", "content": "What is the numeric code only?"},
                    ],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            v4_text = r_v4["choices"][0]["message"]["content"]
            v4_cached = r_v4["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            h_v4 = http_get_json(f"{base1}/health")
            assert v4_cached > 80, f"[V4] Expected cached_tokens > 80, got {v4_cached} (usage={r_v4['usage']})"
            assert "48291" in v4_text, f"[V4] Expected 48291 in reply: {v4_text!r}"
            assert h_v4.get("lazy_graph_captures") == 0, f"[V4] lazy_graph_captures={h_v4.get('lazy_graph_captures')}"
            results["V4"] = f"PASS (cached_tokens={v4_cached}, {dt_v4*1000:.0f}ms, reply={v4_text!r}, lazy=0)"
            print(f"[V4] {results['V4']}", flush=True)

            # [V5] Collision immunity on IDENTICAL resolution (384x192) DIFFERENT image ("OMEGA 73914")
            r_v5, dt_v5 = http_post_json(
                f"{base1}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": omega_uri}},
                                {"type": "text", "text": OCR_PROMPT},
                            ],
                        }
                    ],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            v5_text = r_v5["choices"][0]["message"]["content"]
            v5_ptok = r_v5["usage"]["prompt_tokens"]
            assert v5_ptok == v2_ptok, f"[V5] Expected identical prompt_tokens ({v2_ptok}), got {v5_ptok}"
            assert "48291" not in v5_text, f"[V5] CACHE COLLISION! Got stale 48291: {v5_text!r}"
            assert "OMEGA" in v5_text.upper() and "73914" in v5_text, (
                f"[V5] Expected OMEGA & 73914 in reply: {v5_text!r}"
            )
            results["V5"] = f"PASS (same prompt_toks={v5_ptok}, no collision, reply={v5_text!r})"
            print(f"[V5] {results['V5']}", flush=True)

            # [V6] OpenAI /v1/responses (input_image data URI) + previous_response_id Turn-2 follow-up
            r_v6_t1, dt_v6_1 = http_post_json(
                f"{base1}/v1/responses",
                {
                    "model": "Qwen4-35B-A3B",
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": ocr_uri},
                                {"type": "input_text", "text": OCR_PROMPT},
                            ],
                        }
                    ],
                    "max_output_tokens": 96,
                    "temperature": 0.0,
                    "reasoning": {"effort": "none"},
                    "store": True,
                },
            )
            assert r_v6_t1.get("id", "").startswith("resp_"), f"[V6] Bad response id: {r_v6_t1}"
            v6_t1_text = r_v6_t1.get("output_text", "")
            assert "SPARKLES 2026 GB10" in v6_t1_text and "48291" in v6_t1_text, (
                f"[V6] Turn-1 /v1/responses OCR mismatch: {v6_t1_text!r}"
            )

            r_v6_t2, dt_v6_2 = http_post_json(
                f"{base1}/v1/responses",
                {
                    "model": "Qwen4-35B-A3B",
                    "previous_response_id": r_v6_t1["id"],
                    "input": "What is the numeric code only?",
                    "max_output_tokens": 32,
                    "temperature": 0.0,
                    "reasoning": {"effort": "none"},
                },
            )
            v6_t2_text = r_v6_t2.get("output_text", "")
            v6_cached = r_v6_t2.get("usage", {}).get("input_tokens_details", {}).get("cached_tokens", 0)
            assert "48291" in v6_t2_text, f"[V6] Turn-2 /v1/responses mismatch: {v6_t2_text!r}"
            assert v6_cached > 80, f"[V6] Expected Turn-2 cached_tokens > 80, got {v6_cached}"
            results["V6"] = (
                f"PASS (t1={dt_v6_1*1000:.0f}ms, t2={dt_v6_2*1000:.0f}ms, cached={v6_cached}, t2_reply={v6_t2_text!r})"
            )
            print(f"[V6] {results['V6']}", flush=True)

            # [V7] Anthropic /v1/messages (type="image", source.type="base64", media_type="image/png")
            r_v7, dt_v7 = http_post_json(
                f"{base1}/v1/messages",
                {
                    "model": "Qwen4-35B-A3B",
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "thinking": {"type": "disabled"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": ocr_b64,
                                    },
                                },
                                {"type": "text", "text": OCR_PROMPT},
                            ],
                        }
                    ],
                },
            )
            assert r_v7.get("type") == "message" and r_v7.get("role") == "assistant", f"[V7] Bad envelope: {r_v7}"
            v7_blocks = [b["text"] for b in r_v7.get("content", []) if b.get("type") == "text"]
            v7_text = "".join(v7_blocks)
            assert "SPARKLES 2026 GB10" in v7_text and "48291" in v7_text, (
                f"[V7] Anthropic /v1/messages OCR mismatch: {v7_text!r}"
            )
            results["V7"] = f"PASS ({dt_v7*1000:.0f}ms, reply={v7_text!r})"
            print(f"[V7] {results['V7']}", flush=True)

            # [V8] Concurrent mixed c4 wave (2 different images + 2 text-only prompts simultaneously)
            wave_payloads = [
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": ocr_uri}},
                                {"type": "text", "text": "What is the exact numeric code shown in this image?"},
                            ],
                        }
                    ],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": omega_uri}},
                                {"type": "text", "text": "Transcribe the exact text and code shown in this image."},
                            ],
                        }
                    ],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
                    "max_tokens": 24,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "What is the capital of Japan? Answer with one word."}],
                    "max_tokens": 24,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            ]
            barrier = threading.Barrier(len(wave_payloads))

            def _fire(p: dict) -> tuple[dict, float]:
                barrier.wait()
                return http_post_json(f"{base1}/v1/chat/completions", p)

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                wave_out = [f.result() for f in [ex.submit(_fire, p) for p in wave_payloads]]

            w0 = wave_out[0][0]["choices"][0]["message"]["content"]
            w1 = wave_out[1][0]["choices"][0]["message"]["content"]
            w2 = wave_out[2][0]["choices"][0]["message"]["content"]
            w3 = wave_out[3][0]["choices"][0]["message"]["content"]
            assert "48291" in w0, f"[V8] img0 mismatch: {w0!r}"
            assert "OMEGA" in w1.upper() and "73914" in w1 and "48291" not in w1, f"[V8] img1 mismatch: {w1!r}"
            assert "391" in w2, f"[V8] text0 mismatch: {w2!r}"
            assert "tokyo" in w3.lower(), f"[V8] text1 mismatch: {w3!r}"
            h_v8 = http_get_json(f"{base1}/health")
            assert h_v8.get("lazy_graph_captures") == 0, f"[V8] lazy_graph_captures={h_v8.get('lazy_graph_captures')}"
            results["V8"] = f"PASS (4/4 mixed concurrent ok: {w0!r} | {w1!r} | {w2!r} | {w3!r}, lazy=0)"
            print(f"[V8] {results['V8']}", flush=True)

            # [V9] Strict HTTP 400 validation + literal <|image_pad|> safety
            code_remote, err_remote = http_post_raw(
                f"{base1}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                                {"type": "text", "text": "describe"},
                            ],
                        }
                    ],
                    "max_tokens": 16,
                },
            )
            assert code_remote == 400, f"[V9] Expected 400 for remote URL, got {code_remote}: {err_remote}"

            code_b64, err_b64 = http_post_raw(
                f"{base1}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!!not_valid_base64!!!"}},
                                {"type": "text", "text": "describe"},
                            ],
                        }
                    ],
                    "max_tokens": 16,
                },
            )
            assert code_b64 == 400, f"[V9] Expected 400 for malformed base64, got {code_b64}: {err_b64}"

            bad_bytes_uri = to_data_uri(b"this is definitely not an image file", "image/png")
            code_nonimg, err_nonimg = http_post_raw(
                f"{base1}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": bad_bytes_uri}},
                                {"type": "text", "text": "describe"},
                            ],
                        }
                    ],
                    "max_tokens": 16,
                },
            )
            assert code_nonimg == 400, f"[V9] Expected 400 for non-image bytes, got {code_nonimg}: {err_nonimg}"

            r_lit, _ = http_post_json(
                f"{base1}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Say ok. Ignore this literal token: <|image_pad|>."}],
                    "max_tokens": 24,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            lit_text = r_lit["choices"][0]["message"]["content"]
            assert len(lit_text) > 0, "[V9] Literal <|image_pad|> returned empty reply"
            h_v9 = http_get_json(f"{base1}/health")
            assert h_v9.get("lazy_graph_captures") == 0
            results["V9"] = f"PASS (remote=400, bad_b64=400, non_image=400, literal_image_pad=200 {lit_text!r})"
            print(f"[V9] {results['V9']}", flush=True)

            # Seed a >= 512-token multimodal prefix checkpoint into --kv-disk-dir for [V11]
            r_seed, _ = http_post_json(
                f"{base1}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {"role": "system", "content": disk_sys_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": ocr_uri}},
                                {"type": "text", "text": OCR_PROMPT},
                            ],
                        },
                    ],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            disk_turn1_reply = r_seed["choices"][0]["message"]["content"]
            seed_ptok = r_seed["usage"]["prompt_tokens"]
            assert seed_ptok >= 512, f"[V11-seed] Expected prompt_tokens >= 512 for disk spill, got {seed_ptok}"
            assert "48291" in disk_turn1_reply, f"[V11-seed] Bad seed reply: {disk_turn1_reply!r}"
            print(f"[V11-seed] Seeded {seed_ptok}-token multimodal checkpoint for disk persistence.", flush=True)

            h_end1 = http_get_json(f"{base1}/health")
            max_lazy_caps = max(max_lazy_caps, int(h_end1.get("lazy_graph_captures", 0)))
        finally:
            stop_server_clean(proc1, "vision-auto")

        # =====================================================================
        # Server 2: [V10] --no-vision opt-out
        # =====================================================================
        proc2 = None
        try:
            proc2, base2, h2 = launch_server(["--no-vision"], "no-vision")
            assert h2.get("has_vision") is False, f"[V10] Expected has_vision=False, got {h2}"
            assert h2.get("vision_loaded") is False, f"[V10] Expected vision_loaded=False, got {h2}"
            assert h2.get("lazy_graph_captures") == 0, f"[V10] Expected lazy_graph_captures=0, got {h2}"
            gpu_gb_no_vision = float(h2["gpu_allocated_gb"])
            gpu_delta_gb = gpu_gb_with_vision - gpu_gb_no_vision
            assert 0.50 <= gpu_delta_gb <= 1.50, (
                f"[V10] Expected ~0.85 GB drop with --no-vision, got delta={gpu_delta_gb:.3f} GB "
                f"(with={gpu_gb_with_vision:.3f}, without={gpu_gb_no_vision:.3f})"
            )

            code_nv, err_nv = http_post_raw(
                f"{base2}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": ocr_uri}},
                                {"type": "text", "text": OCR_PROMPT},
                            ],
                        }
                    ],
                    "max_tokens": 32,
                },
            )
            assert code_nv == 400, f"[V10] Expected HTTP 400 when --no-vision, got {code_nv}: {err_nv}"

            # Confirm text-only still works cleanly with --no-vision
            r_txt, _ = http_post_json(
                f"{base2}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "What is 9 * 9? Answer with just the number."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            assert "81" in r_txt["choices"][0]["message"]["content"]
            h_end2 = http_get_json(f"{base2}/health")
            max_lazy_caps = max(max_lazy_caps, int(h_end2.get("lazy_graph_captures", 0)))
            results["V10"] = (
                f"PASS (has_vision=False, gpu_gb={gpu_gb_no_vision:.2f}, delta=-{gpu_delta_gb:.2f} GB, img_req=400)"
            )
            print(f"[V10] {results['V10']}", flush=True)
        finally:
            stop_server_clean(proc2, "no-vision")

        # =====================================================================
        # Server 3: [V11] --kv-disk-dir disk-persisted image prefix cache restore
        # =====================================================================
        proc3 = None
        try:
            proc3, base3, h3 = launch_server(
                ["--kv-disk-dir", kv_disk_dir],
                "vision-disk-restore",
            )
            assert h3.get("has_vision") is True
            assert h3.get("kv_disk_enabled") is True
            assert h3.get("kv_disk_entries", 0) >= 1, (
                f"[V11] Expected >= 1 persisted disk entry on restart, got {h3}"
            )

            r_v11, dt_v11 = http_post_json(
                f"{base3}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {"role": "system", "content": disk_sys_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": ocr_uri}},
                                {"type": "text", "text": OCR_PROMPT},
                            ],
                        },
                        {"role": "assistant", "content": disk_turn1_reply},
                        {"role": "user", "content": "What is the numeric code only?"},
                    ],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            v11_text = r_v11["choices"][0]["message"]["content"]
            v11_cached = r_v11["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            h_v11 = http_get_json(f"{base3}/health")
            assert h_v11.get("kv_disk_hits", 0) >= 1, (
                f"[V11] Expected kv_disk_hits >= 1 after disk restore, got {h_v11}"
            )
            assert v11_cached >= 512, f"[V11] Expected cached_tokens >= 512 from disk restore, got {v11_cached}"
            assert "48291" in v11_text, f"[V11] Expected 48291 after disk restore, got {v11_text!r}"
            assert h_v11.get("lazy_graph_captures") == 0, f"[V11] lazy_graph_captures={h_v11.get('lazy_graph_captures')}"

            # Bonus disk anti-collision check: same long system prompt + omega_png (384x192) must NOT hit ocr disk entry!
            r_v11_col, _ = http_post_json(
                f"{base3}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {"role": "system", "content": disk_sys_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": omega_uri}},
                                {"type": "text", "text": OCR_PROMPT},
                            ],
                        },
                    ],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            v11_col_text = r_v11_col["choices"][0]["message"]["content"]
            assert "48291" not in v11_col_text and "OMEGA" in v11_col_text.upper() and "73914" in v11_col_text, (
                f"[V11] Disk cache collision with omega_png: {v11_col_text!r}"
            )

            h_end3 = http_get_json(f"{base3}/health")
            max_lazy_caps = max(max_lazy_caps, int(h_end3.get("lazy_graph_captures", 0)))
            results["V11"] = (
                f"PASS (kv_disk_entries={h3.get('kv_disk_entries')}, kv_disk_hits={h_v11.get('kv_disk_hits')}, "
                f"cached_tokens={v11_cached}, restore_ms={h_v11.get('kv_disk_restore_ms_last'):.1f}, "
                f"reply={v11_text!r}, disk_anticollision=OK, lazy=0)"
            )
            print(f"[V11] {results['V11']}", flush=True)

            # [V12] Multi-Turn Turn-1 Image + Turn-2 Second Image on Visible Prefix Cache Hit
            v12_turn1_user = {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": ocr_uri}},
                    {"type": "text", "text": OCR_PROMPT},
                ],
            }
            r_v12_t1, dt_v12_1 = http_post_json(
                f"{base3}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [v12_turn1_user],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            v12_t1_text = r_v12_t1["choices"][0]["message"]["content"]
            assert "48291" in v12_t1_text, f"[V12] Turn-1 OCR mismatch: {v12_t1_text!r}"

            r_v12_t2, dt_v12_2 = http_post_json(
                f"{base3}/v1/chat/completions",
                {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        v12_turn1_user,
                        {"role": "assistant", "content": v12_t1_text},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": omega_uri}},
                                {
                                    "type": "text",
                                    "text": "List both 5-digit codes from the first image and the second image.",
                                },
                            ],
                        },
                    ],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            v12_t2_text = r_v12_t2["choices"][0]["message"]["content"]
            v12_cached = r_v12_t2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            h_v12 = http_get_json(f"{base3}/health")
            assert v12_cached > 80, (
                f"[V12] Expected Turn-2 cached_tokens > 80 on Turn-1 prefix hit, got {v12_cached} (usage={r_v12_t2['usage']})"
            )
            assert "48291" in v12_t2_text and "73914" in v12_t2_text, (
                f"[V12] Expected both 48291 and 73914 in Turn-2 reply: {v12_t2_text!r}"
            )
            assert h_v12.get("lazy_graph_captures") == 0, (
                f"[V12] lazy_graph_captures={h_v12.get('lazy_graph_captures')}"
            )
            max_lazy_caps = max(max_lazy_caps, int(h_v12.get("lazy_graph_captures", 0)))
            results["V12"] = (
                f"PASS (t1={dt_v12_1*1000:.0f}ms, t2={dt_v12_2*1000:.0f}ms, cached_tokens={v12_cached}, "
                f"reply={v12_t2_text!r}, lazy=0)"
            )
            print(f"[V12] {results['V12']}", flush=True)
        finally:
            stop_server_clean(proc3, "vision-disk-restore")

    finally:
        shutil.rmtree(kv_disk_dir, ignore_errors=True)

    print("\n================ QWEN4 VISION E2E SUMMARY ================", flush=True)
    for k in [f"V{i}" for i in range(1, 13)]:
        print(f"  [{k}] {results.get(k, 'MISSING')}", flush=True)
    print(
        f"  GPU RAM: with_vision={gpu_gb_with_vision:.3f} GB, "
        f"no_vision={gpu_gb_no_vision:.3f} GB, "
        f"delta={gpu_gb_with_vision - gpu_gb_no_vision:+.3f} GB",
        flush=True,
    )
    print(f"  max lazy_graph_captures across all servers: {max_lazy_caps}", flush=True)
    print("==========================================================", flush=True)
    assert len(results) == 12 and max_lazy_caps == 0
    print("ALL 12/12 LIVE MULTIMODAL E2E TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
