#!/usr/bin/env python3
"""
Sparkles Rex Multi-Pane Live Showcase & Telemetry Recorder.

Builds a native multiplexed layout in Rex (1 top telemetry bar + rows x cols grid of
concurrent streaming panes) in a single atomic `session.new_window` RPC, streams real
OpenAI `/v1/chat/completions` SSE responses with live per-pane state pills, tok/s, peak
tok/s, TTFT, and token counts, and records microsecond-accurate events to `events.jsonl`
for deterministic Rex `--replay` or 60fps 1080p MP4 rendering.

Usage:
  # Run live against zero-flag sparkles_server (default http://127.0.0.1:8000):
  python3 tools/rex_showcase.py

  # Replay a saved showcase or opencode-stress wave trace directory inside Rex:
  python3 tools/rex_showcase.py --replay <trace_dir> --wait-key

  # Pure-CPU dry-run with built-in mock SSE server (no GPU or Rex needed):
  python3 tools/rex_showcase.py --mock --headless --hold-seconds 0
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# 16 diverse creative/technical prompts for live concurrent streaming benchmarks
DEFAULT_PROMPTS: list[tuple[str, str]] = [
    ("Unified Memory", "Write a clear, engaging essay explaining how unified memory architectures work on modern AI workstations and why memory bandwidth dominates LLM decoding."),
    ("Sci-Fi Server", "Write a vivid sci-fi scene set inside a humming, liquid-cooled orbital server room during a solar storm."),
    ("Pirate KV-Cache", "Write a dramatic pirate-captain monologue explaining KV-cache eviction and paged memory to a terrified crew."),
    ("Thermal Rhyme", "Write a clever nursery-rhyme style poem about a GPU that gets too hot and thermally throttles right before finishing a benchmark."),
    ("CUDA Stand-Up", "Write a sharp stand-up comedy routine about debugging a shared-memory race condition in CUDA at 3 AM."),
    ("Allocator Trial", "Write a tense courtroom cross-examination where a prosecutor grills a sloppy memory allocator about fragmentation and leaks."),
    ("Blackwell Guide", "Write an enthusiastic luxury travel brochure inviting tourists to vacation inside a liquid-cooled Blackwell datacenter cluster."),
    ("Cluster Weather", "Write a dramatic evening news weather report forecasting a thermal front rolling across a 16-node GPU cluster."),
    ("Quant Pitch", "Write a bold Silicon Valley product launch pitch for a zero-dependency NVFP4 quantized inference engine."),
    ("Cache Missed", "Write Chapter 1 of a suspenseful short story titled 'The Day the L2 Cache Missed'."),
    ("NVFP4 vs FP8", "Write a concise, vivid technical breakdown comparing block-16 NVFP4 scaling against row-scaled FP8 for MoE inference."),
    ("MoE Recipe", "Write a gourmet cookbook recipe for baking a perfectly coalesced, zero-spill 256-expert MoE CUDA kernel."),
    ("Attn Play-by-Play", "Write an excited sports-commentator play-by-play calling 16 concurrent token streams racing through sparse attention."),
    ("L2 Bedtime", "Write a gentle bedtime story for tired GPUs about a friendly L2 cache that always keeps hot weights close."),
    ("Noir NaN Hunt", "Write a hard-boiled detective noir monologue hunting down a single stray NaN hiding in FP16 attention logits."),
    ("Spill Ghost Story", "Write a spooky campfire ghost story told by kernel engineers about a silent register spill into local memory."),
]

# ANSI helpers (truecolor 24-bit for crisp Rex rendering)
ESC = "\x1b"
RESET = f"{ESC}[0m"
BOLD = f"{ESC}[1m"
DIM = f"{ESC}[2m"
ITALIC = f"{ESC}[3m"
HIDE_CURSOR = f"{ESC}[?25l"
SHOW_CURSOR = f"{ESC}[?25h"
ALT_SCREEN_ON = f"{ESC}[?1049h"
ALT_SCREEN_OFF = f"{ESC}[?1049l"
CLEAR_HOME = f"{ESC}[2J{ESC}[H"

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def fg(r: int, g: int, b: int) -> str:
    return f"{ESC}[38;2;{r};{g};{b}m"


def bg(r: int, g: int, b: int) -> str:
    return f"{ESC}[48;2;{r};{g};{b}m"


# Dark Rex truecolor palette
C_TEXT = fg(234, 238, 245)
C_MUTED = fg(122, 134, 154)
C_THINK = fg(168, 152, 198)
C_GOLD = fg(245, 194, 66)
C_GREEN = fg(74, 222, 128)
C_CYAN = fg(56, 189, 248)
C_PURPLE = fg(192, 132, 252)
C_RED = fg(248, 113, 113)
C_AMBER = fg(251, 191, 36)
C_RULE = fg(52, 60, 74)

STATE_PILLS: dict[str, str] = {
    "PENDING": f"{bg(55, 62, 76)}{fg(200, 208, 220)}{BOLD} PENDING {RESET}",
    "PREFILL": f"{bg(92, 64, 16)}{fg(253, 224, 71)}{BOLD} PREFILL {RESET}",
    "THINKING": f"{bg(76, 54, 118)}{fg(230, 204, 255)}{BOLD} THINKING {RESET}",
    "STREAMING": f"{bg(20, 83, 45)}{fg(134, 239, 172)}{BOLD} STREAMING {RESET}",
    "TOOL": f"{bg(14, 72, 102)}{fg(125, 211, 252)}{BOLD} TOOL {RESET}",
    "UNITTEST": f"{bg(113, 63, 18)}{fg(254, 240, 138)}{BOLD} UNITTEST {RESET}",
    "DONE": f"{bg(14, 72, 102)}{fg(125, 211, 252)}{BOLD} DONE {RESET}",
    "PASS": f"{bg(22, 101, 52)}{fg(187, 247, 208)}{BOLD} PASS {RESET}",
    "FAIL": f"{bg(127, 29, 29)}{fg(254, 202, 202)}{BOLD} FAIL {RESET}",
    "CANCELLED": f"{bg(75, 55, 68)}{fg(216, 180, 198)}{BOLD} CANCELLED {RESET}",
    "ERROR": f"{bg(127, 29, 29)}{fg(254, 202, 202)}{BOLD} ERROR {RESET}",
}

ACTIVE_STATES = frozenset({"PREFILL", "THINKING", "STREAMING", "TOOL", "UNITTEST"})
TERMINAL_STATES = frozenset({"DONE", "PASS", "FAIL", "CANCELLED", "ERROR"})


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def clip_ansi(text: str, max_vis: int) -> str:
    """Truncate an ANSI-colored single-line string to at most `max_vis` visible columns."""
    if max_vis <= 0:
        return ""
    out: list[str] = []
    vis = 0
    i = 0
    n = len(text)
    had_ansi = False
    while i < n and vis < max_vis:
        if text[i] == "\x1b":
            m = _ANSI_RE.match(text, i)
            if m:
                out.append(m.group(0))
                had_ansi = True
                i = m.end()
                continue
        out.append(text[i])
        vis += 1
        i += 1
    if had_ansi:
        out.append(RESET)
    return "".join(out)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def append_event(events_path: Path, record: dict[str, Any]) -> None:
    line = (json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    # O_APPEND writes < PIPE_BUF (4096B) are atomic on Linux
    fd = os.open(str(events_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def wrap_tail_lines(segments: list[tuple[str, str]], width: int, max_lines: int) -> list[str]:
    """Word-boundary wrap `(kind, text)` segments into terminal lines and return bottom `max_lines`."""
    if width < 8 or max_lines < 1:
        return []
    raw_lines: list[tuple[str, str]] = []
    for kind, text in segments:
        for ch in text:
            if ch == "\r":
                continue
            if ch == "\n":
                raw_lines.append((kind, ""))
                continue
            if ch == "\t":
                ch = "  "
            for sub in ch:
                if not raw_lines:
                    raw_lines.append((kind, sub))
                    continue
                cur_k, cur_s = raw_lines[-1]
                if cur_k != kind:
                    raw_lines.append((kind, sub))
                    continue
                if len(cur_s) >= width:
                    sp = cur_s.rfind(" ")
                    if sp > width // 2 and sub != " ":
                        raw_lines[-1] = (cur_k, cur_s[:sp])
                        raw_lines.append((kind, cur_s[sp + 1:] + sub))
                    else:
                        raw_lines.append((kind, "" if sub == " " else sub))
                else:
                    raw_lines[-1] = (cur_k, cur_s + sub)
    visible = raw_lines[-max_lines:]
    out: list[str] = []
    for kind, chunk in visible:
        if kind == "think":
            out.append(f"{C_THINK}{ITALIC}{chunk}{RESET}")
        elif kind == "label":
            out.append(f"{C_PURPLE}{BOLD}{chunk}{RESET}")
        elif kind == "tool":
            out.append(f"{C_CYAN}{BOLD}{chunk}{RESET}")
        elif kind == "test":
            out.append(f"{C_GOLD}{chunk}{RESET}")
        elif kind == "err":
            out.append(f"{C_RED}{chunk}{RESET}")
        else:
            out.append(f"{C_TEXT}{chunk}{RESET}")
    return out


def render_pane_frame(
    *,
    width: int,
    height: int,
    state: str,
    tps: float,
    peak_tps: float,
    tokens: int,
    think_tokens: int,
    ans_tokens: int,
    ttft_ms: float | None,
    segments: list[tuple[str, str]],
    session_label: str = "",
    turn: str = "",
    tool_count: int = 0,
) -> str:
    """Build a synchronized, cursor-addressed terminal frame whose Row 1-2 never scroll off."""
    w, h = max(16, width), max(4, height)
    usable_w = max(12, w - 1)  # never write last col to prevent terminal auto-wrap scroll
    pill = STATE_PILLS.get(state, STATE_PILLS["PENDING"])

    tps_col = (
        C_GREEN if state in ("STREAMING", "THINKING", "PASS")
        else (C_RED if state in ("FAIL", "ERROR") else (C_AMBER if state in ("PREFILL", "UNITTEST") else C_CYAN))
    )
    ttft_s = f"{ttft_ms:.0f}ms" if ttft_ms is not None else "—"
    if h >= 6:
        if usable_w >= 34:
            stat = f"{tps:5.1f} t/s · pk {peak_tps:5.1f}"
        else:
            stat = f"{tps:4.0f} t/s · {tokens}t"
    else:
        stat = f"{tps:5.1f} t/s · {tokens}t"
    pill_vis_len = len(state) + 2
    max_stat = max(4, usable_w - pill_vis_len - 1)
    stat = stat[:max_stat]
    pad1 = max(1, usable_w - pill_vis_len - len(stat))
    line1 = clip_ansi(f"{pill}{' ' * pad1}{tps_col}{BOLD}{stat}{RESET}", usable_w)

    if h >= 6:
        sub_parts: list[str] = []
        if session_label:
            lbl = session_label[: max(8, min(18, usable_w // 2))]
            sub_parts.append(f"{lbl} {turn}".strip() if turn else lbl)
        if tool_count > 0:
            sub_parts.append(f"tl:{tool_count}")
        if think_tokens > 0 or ans_tokens > 0:
            if usable_w >= 44 and not session_label:
                sub_parts.append(f"{tokens:4d} tok · ttft {ttft_s} · think {think_tokens} · ans {ans_tokens}")
            else:
                sub_parts.append(f"{tokens}t · {ttft_s} · r:{think_tokens} a:{ans_tokens}")
        else:
            sub_parts.append(f"{tokens} tok · ttft {ttft_s}")
        sub = " · ".join(sub_parts)
        line2 = f"{C_MUTED}{sub[:usable_w]}{RESET}"
        line3 = f"{C_RULE}{'─' * usable_w}{RESET}"
        header_lines = [line1, line2, line3]
    elif h >= 5:
        sub = f"{session_label} {turn} · {tokens}t · {ttft_s}".strip(" ·")
        header_lines = [line1, f"{C_MUTED}{sub[:usable_w]}{RESET}"]
    else:
        header_lines = [line1, f"{C_RULE}{'─' * usable_w}{RESET}"]

    body_rows = max(1, h - len(header_lines))
    body_lines = wrap_tail_lines(segments, usable_w, body_rows)
    while len(body_lines) < body_rows:
        body_lines.append("")

    frame_lines = header_lines + body_lines[:body_rows]
    # Explicit row cursor addressing (\x1b[row;1H) so row 1-2 can NEVER scroll off!
    buf = [f"{ESC}[?2026h"]
    for r_i, ln in enumerate(frame_lines[:h], start=1):
        buf.append(f"{ESC}[{r_i};1H{ln}{ESC}[K")
    buf.append(f"{ESC}[?2026l")
    return "".join(buf)


def fetch_health(base_url: str, timeout: float = 0.8) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def wait_for_gpu_free(lock_path: str = "/tmp/qwen4_gpu.lock", poll_s: float = 5.0) -> None:
    """Wait until no other process holds `/tmp/qwen4_gpu.lock` and GPU compute apps are empty."""
    import fcntl
    while True:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        locked = False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
            fcntl.flock(fd, fcntl.LOCK_UN)
        except BlockingIOError:
            locked = False
        finally:
            os.close(fd)
        if locked:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                if not out:
                    return
            except Exception:
                return
        time.sleep(poll_s)


# ---------------------------------------------------------------------------
# Role: WORKER (runs inside each Rex grid terminal pane)
# ---------------------------------------------------------------------------
def run_worker(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    slot = args.slot
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    title, prompt_text = meta["prompts"][slot]
    events_path = out_dir / "events.jsonl"
    state_path = out_dir / f"state_{slot:02d}.json"
    go_path = out_dir / "go.flag"

    state = "PENDING"
    session_label = ""
    turn = ""
    tool_count = 0
    tokens = 0
    think_tokens = 0
    ans_tokens = 0
    ttft_ms: float | None = None
    tps = 0.0
    peak_tps = 0.0
    t_start = 0.0
    t_first: float | None = None
    t_end: float | None = None
    err_msg = ""
    replay_done = False

    # Sliding window of (timestamp, token_count) for smooth live tok/s
    recent: list[tuple[float, int]] = []
    # Keep bounded tail of rendered text segments so wrapping stays O(1)
    segments: list[tuple[str, str]] = []
    seg_chars = 0
    MAX_SEG_CHARS = 5000
    saw_think_hdr = False
    saw_ans_hdr = False

    def push_seg(kind: str, text: str) -> None:
        nonlocal seg_chars
        if not text:
            return
        if segments and segments[-1][0] == kind:
            segments[-1] = (kind, segments[-1][1] + text)
        else:
            segments.append((kind, text))
        seg_chars += len(text)
        while seg_chars > MAX_SEG_CHARS and len(segments) > 1:
            _, dropped = segments.pop(0)
            seg_chars -= len(dropped)

    def publish_state(now: float) -> None:
        atomic_write_json(state_path, {
            "slot": slot,
            "title": title,
            "session": session_label,
            "turn": turn,
            "state": state,
            "tokens": tokens,
            "think_tokens": think_tokens,
            "ans_tokens": ans_tokens,
            "tool_count": tool_count,
            "tps": round(tps, 2),
            "peak_tps": round(peak_tps, 2),
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
            "t_start": t_start,
            "t_end": t_end,
            "updated": now,
            "error": err_msg,
            "replay_done": replay_done,
        })

    def render_pane() -> None:
        sz = shutil.get_terminal_size((40, 10))
        frame = render_pane_frame(
            width=sz.columns,
            height=sz.lines,
            state=state,
            tps=tps,
            peak_tps=peak_tps,
            tokens=tokens,
            think_tokens=think_tokens,
            ans_tokens=ans_tokens,
            ttft_ms=ttft_ms,
            segments=segments,
            session_label=session_label,
            turn=turn,
            tool_count=tool_count,
        )
        sys.stdout.write(frame)
        sys.stdout.flush()

    resized = [False]

    def _on_winch(_sig: int, _frm: Any) -> None:
        resized[0] = True

    try:
        signal.signal(signal.SIGWINCH, _on_winch)
    except Exception:
        pass

    sys.stdout.write(ALT_SCREEN_ON + HIDE_CURSOR + CLEAR_HOME)
    sys.stdout.flush()

    try:
        replay_src = meta.get("replay_source")
        replay_speed = float(meta.get("replay_speed", 1.0))
        slot_events: list[dict[str, Any]] = []
        if replay_src:
            ev_file = Path(replay_src) / "events.jsonl"
            for raw_ln in ev_file.read_text(encoding="utf-8").splitlines():
                raw_ln = raw_ln.strip()
                if not raw_ln:
                    continue
                try:
                    ev_obj = json.loads(raw_ln)
                except json.JSONDecodeError:
                    continue
                if ev_obj.get("slot") == slot:
                    slot_events.append(ev_obj)
            slot_events.sort(key=lambda e: float(e.get("t", 0.0)))

        push_seg("think", f"Prompt: {prompt_text}")
        publish_state(time.monotonic())
        render_pane()

        # Wait for synchronized go.flag (re-render immediately if Rex resizes pane!)
        last_sz = shutil.get_terminal_size((40, 10))
        while not go_path.exists():
            cur_sz = shutil.get_terminal_size((40, 10))
            if resized[0] or cur_sz != last_sz:
                resized[0] = False
                last_sz = cur_sz
                render_pane()
            time.sleep(0.015)

        run_t0 = float(go_path.read_text(encoding="utf-8").strip())
        t_start = time.monotonic()

        if replay_src:
            # Exact-timing replay from saved events.jsonl (zero network/jitter)
            cleared_prompt = False
            last_render = 0.0
            last_pub = 0.0
            last_sz = shutil.get_terminal_size((40, 10))
            for ev in slot_events:
                target_t = run_t0 + (float(ev.get("t", 0.0)) / max(replay_speed, 0.05))
                while True:
                    rem = target_t - time.monotonic()
                    cur_sz = shutil.get_terminal_size((40, 10))
                    if resized[0] or cur_sz != last_sz:
                        resized[0] = False
                        last_sz = cur_sz
                        render_pane()
                    if rem <= 0.002:
                        break
                    time.sleep(min(0.03, rem))

                now = time.monotonic()
                kind = ev.get("ev")
                prev_state = state
                if kind == "slot_bind":
                    title = str(ev.get("title") or title)
                    session_label = str(ev.get("session") or title)
                    turn = str(ev.get("turn") or "")
                    state = str(ev.get("st") or "PREFILL")
                    tokens = int(ev.get("n", 0))
                    think_tokens = int(ev.get("rn", 0))
                    ans_tokens = int(ev.get("an", 0))
                    tool_count = int(ev.get("tools", 0))
                    tps = float(ev.get("tps", 0.0))
                    peak_tps = float(ev.get("pk", 0.0))
                    ttft_ms = float(ev["ttft"]) if ev.get("ttft") is not None else None
                    segments.clear()
                    seg_chars = 0
                    saw_think_hdr = False
                    saw_ans_hdr = False
                    cleared_prompt = True
                    push_seg("label", f"» {session_label}\n")
                elif kind == "state":
                    if ev.get("session"):
                        session_label = str(ev["session"])
                    if ev.get("turn") is not None:
                        turn = str(ev["turn"])
                    if ev.get("st"):
                        state = str(ev["st"])
                    if ev.get("tools") is not None:
                        tool_count = int(ev["tools"])
                    if ev.get("n") is not None:
                        tokens = int(ev["n"])
                    if ev.get("tps") is not None:
                        tps = float(ev["tps"])
                    if ev.get("pk") is not None:
                        peak_tps = float(ev["pk"])
                    if ev.get("ttft") is not None:
                        ttft_ms = float(ev["ttft"])
                    msg = str(ev.get("msg") or "")
                    if msg:
                        seg_k = "err" if state in ("FAIL", "ERROR") else ("test" if state in ("UNITTEST", "PASS") else "label")
                        push_seg(seg_k, f"\n{msg}\n")
                elif kind == "tool":
                    if not cleared_prompt:
                        segments.clear()
                        seg_chars = 0
                        cleared_prompt = True
                    state = str(ev.get("st") or "TOOL")
                    tool_count = int(ev.get("tools", tool_count + 1))
                    t_name = str(ev.get("tool") or "tool")
                    t_args = str(ev.get("args") or "")
                    line = f"\n⚡ {t_name}({t_args})\n" if t_args else f"\n⚡ {t_name}()\n"
                    push_seg("tool", line)
                elif kind == "tok":
                    if not cleared_prompt:
                        segments.clear()
                        seg_chars = 0
                        cleared_prompt = True
                    if ev.get("session"):
                        session_label = str(ev["session"])
                    if ev.get("turn") is not None:
                        turn = str(ev["turn"])
                    r_txt = ev.get("r") or ""
                    c_txt = ev.get("c") or ""
                    if r_txt:
                        if not saw_think_hdr:
                            push_seg("label", "◆ Reasoning\n")
                            saw_think_hdr = True
                        push_seg("think", r_txt)
                    if c_txt:
                        if not saw_ans_hdr:
                            if saw_think_hdr:
                                push_seg("label", "\n\n▶ Response\n")
                            saw_ans_hdr = True
                        push_seg("ans", c_txt)
                    state = str(ev.get("st", state))
                    tokens = int(ev.get("n", tokens))
                    think_tokens = int(ev.get("rn", think_tokens))
                    ans_tokens = int(ev.get("an", ans_tokens))
                    if ev.get("tools") is not None:
                        tool_count = int(ev["tools"])
                    tps = float(ev.get("tps", tps))
                    peak_tps = float(ev.get("pk", peak_tps))
                    if ev.get("ttft") is not None:
                        ttft_ms = float(ev["ttft"])
                elif kind == "done":
                    state = str(ev.get("st") or "DONE")
                    tokens = int(ev.get("n", tokens))
                    think_tokens = int(ev.get("rn", think_tokens))
                    ans_tokens = int(ev.get("an", ans_tokens))
                    if ev.get("tools") is not None:
                        tool_count = int(ev["tools"])
                    tps = float(ev.get("tps", tps))
                    peak_tps = float(ev.get("pk", peak_tps))
                    if ev.get("ttft") is not None:
                        ttft_ms = float(ev["ttft"])
                    if ev.get("msg"):
                        push_seg("test" if state == "PASS" else "err", f"\n{ev['msg']}\n")
                    t_end = now
                elif kind == "error":
                    state = str(ev.get("st") or "ERROR")
                    err_msg = str(ev.get("msg", ""))
                    push_seg("err", f"\n[ERROR] {err_msg}")
                    t_end = now

                if now - last_pub >= 0.04 or prev_state != state or kind in ("slot_bind", "done", "error"):
                    publish_state(now)
                    last_pub = now
                if now - last_render >= 0.033 or prev_state != state or kind in ("slot_bind", "done", "error"):
                    render_pane()
                    last_render = now

            if state not in TERMINAL_STATES:
                state = "DONE"
                t_end = time.monotonic()
            replay_done = True
            publish_state(time.monotonic())
            render_pane()
        else:
            segments.clear()
            seg_chars = 0
            push_seg("think", f"» {prompt_text}\n")
            publish_state(t_start)
            render_pane()

            append_event(events_path, {
                "t": round(t_start - run_t0, 4),
                "ev": "start",
                "slot": slot,
                "title": title,
            })

            parsed = urllib.parse.urlparse(meta["url"])
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            path_url = parsed.path.rstrip("/") + "/v1/chat/completions"

            payload: dict[str, Any] = {
                "model": meta["api_model"],
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": meta["max_tokens"],
                "temperature": meta["temperature"],
                "top_p": meta.get("top_p", 0.95),
                "top_k": meta.get("top_k", 20),
                "seed": 1000 + slot,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if meta["thinking"]:
                payload["chat_template_kwargs"] = {"enable_thinking": True}
                payload["enable_thinking"] = True
            else:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
                payload["enable_thinking"] = False

            body_bytes = json.dumps(payload).encode("utf-8")
            conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(host, port, timeout=600)
            conn.request(
                "POST",
                path_url,
                body=body_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                raw = resp.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"HTTP {resp.status}: {raw}")

            last_render = 0.0
            last_pub = 0.0
            last_sz = shutil.get_terminal_size((40, 10))
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                now = time.monotonic()

                usage = obj.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    comp_tok = int(usage["completion_tokens"])
                    if comp_tok > tokens:
                        tokens = comp_tok

                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    c_txt = delta.get("content") or ""

                    if r_txt or c_txt:
                        if t_first is None:
                            t_first = now
                            ttft_ms = (t_first - t_start) * 1000.0
                            segments.clear()
                            seg_chars = 0

                        prev_state = state
                        if r_txt:
                            if not saw_think_hdr:
                                push_seg("label", "◆ Reasoning\n")
                                saw_think_hdr = True
                            state = "THINKING"
                            think_tokens += 1
                            tokens += 1
                            push_seg("think", r_txt)
                        if c_txt:
                            if not saw_ans_hdr:
                                if saw_think_hdr:
                                    push_seg("label", "\n\n▶ Response\n")
                                saw_ans_hdr = True
                            state = "STREAMING"
                            ans_tokens += 1
                            tokens += 1
                            push_seg("ans", c_txt)

                        recent.append((now, tokens))
                        cutoff = now - 1.2
                        while len(recent) > 2 and recent[0][0] < cutoff:
                            recent.pop(0)
                        if len(recent) >= 2 and (now - recent[0][0]) >= 0.08:
                            dt = now - recent[0][0]
                            tps = (tokens - recent[0][1]) / dt
                        elif t_first is not None and (now - t_first) > 0.03:
                            tps = tokens / (now - t_first)
                        if tokens >= 12 and tps > peak_tps:
                            peak_tps = tps

                        append_event(events_path, {
                            "t": round(now - run_t0, 4),
                            "ev": "tok",
                            "slot": slot,
                            "st": state,
                            "r": r_txt,
                            "c": c_txt,
                            "n": tokens,
                            "rn": think_tokens,
                            "an": ans_tokens,
                            "tps": round(tps, 2),
                            "pk": round(peak_tps, 2),
                            "ttft": round(ttft_ms, 1) if ttft_ms is not None else None,
                        })

                        if now - last_pub >= 0.05 or prev_state != state:
                            publish_state(now)
                            last_pub = now
                        cur_sz = shutil.get_terminal_size((40, 10))
                        if resized[0] or cur_sz != last_sz or now - last_render >= 0.05 or prev_state != state:
                            resized[0] = False
                            last_sz = cur_sz
                            render_pane()
                            last_render = now

            conn.close()
            t_end = time.monotonic()
            state = "DONE"
            if t_first is not None and t_end > t_first:
                tps = tokens / (t_end - t_first)
                if tps > peak_tps:
                    peak_tps = tps
            publish_state(t_end)
            render_pane()
            append_event(events_path, {
                "t": round(t_end - run_t0, 4),
                "ev": "done",
                "slot": slot,
                "n": tokens,
                "rn": think_tokens,
                "an": ans_tokens,
                "tps": round(tps, 2),
                "pk": round(peak_tps, 2),
                "ttft": round(ttft_ms, 1) if ttft_ms is not None else None,
            })

    except Exception as exc:
        state = "ERROR"
        err_msg = str(exc)
        t_end = time.monotonic()
        push_seg("err", f"\n[ERROR] {err_msg}")
        replay_done = True
        publish_state(t_end)
        render_pane()
        if not meta.get("replay_source"):
            append_event(events_path, {
                "t": round(max(0.0, t_end - (t_start or t_end)), 4),
                "ev": "error",
                "slot": slot,
                "msg": err_msg,
            })

    # Keep pane alive and responsive to Rex window resizes until showcase closes
    stop_flag = out_dir / "stop.flag"
    last_sz = shutil.get_terminal_size((40, 10))
    try:
        while not stop_flag.exists():
            cur_sz = shutil.get_terminal_size((40, 10))
            if resized[0] or cur_sz != last_sz:
                resized[0] = False
                last_sz = cur_sz
                render_pane()
            time.sleep(0.15)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(SHOW_CURSOR + ALT_SCREEN_OFF)
        sys.stdout.flush()
    return 0


# ---------------------------------------------------------------------------
# Role: HEADER (runs inside top full-width Rex telemetry block)
# ---------------------------------------------------------------------------
def run_header(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    n_slots = len(meta["prompts"])
    total_sessions = int(meta.get("concurrency", n_slots))
    events_path = out_dir / "events.jsonl"
    go_path = out_dir / "go.flag"
    done_path = out_dir / "done.flag"
    stop_flag = out_dir / "stop.flag"

    resized = [False]

    def _on_winch(_sig: int, _frm: Any) -> None:
        resized[0] = True

    try:
        signal.signal(signal.SIGWINCH, _on_winch)
    except Exception:
        pass

    sys.stdout.write(ALT_SCREEN_ON + HIDE_CURSOR + CLEAR_HOME)
    sys.stdout.flush()

    replay_src = meta.get("replay_source")
    replay_speed = float(meta.get("replay_speed", 1.0))
    replay_health: list[dict[str, Any]] = []
    if replay_src:
        ev_file = Path(replay_src) / "events.jsonl"
        for raw_ln in ev_file.read_text(encoding="utf-8").splitlines():
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            try:
                ev_obj = json.loads(raw_ln)
            except json.JSONDecodeError:
                continue
            if ev_obj.get("ev") == "health":
                replay_health.append(ev_obj)
        replay_health.sort(key=lambda e: float(e.get("t", 0.0)))
    rh_idx = 0
    rh_cur: dict[str, Any] = {}

    health_cache: dict[str, Any] = {}
    health_t0: dict[str, Any] = {}
    last_health = 0.0
    agg_history: list[tuple[float, int]] = []
    peak_agg = 0.0
    run_t0: float | None = None
    finished_at: float | None = None
    spark_samples: list[float] = []

    def sparkline(vals: list[float], width: int) -> str:
        if width <= 0 or not vals:
            return ""
        blocks = "▁▂▃▄▅▆▇█"
        slice_v = vals[-width:]
        mx = max(slice_v) if max(slice_v) > 0 else 1.0
        return "".join(blocks[min(7, int((v / mx) * 7.99))] for v in slice_v)

    try:
        while not stop_flag.exists():
            now = time.monotonic()
            if run_t0 is None and go_path.exists():
                run_t0 = float(go_path.read_text(encoding="utf-8").strip())
                if not replay_src:
                    h_init = fetch_health(meta["url"], timeout=0.6)
                    if h_init:
                        health_t0 = h_init
                        health_cache = h_init

            if replay_src:
                if run_t0 is not None:
                    sim_t = (now - run_t0) * replay_speed
                    while rh_idx < len(replay_health) and float(replay_health[rh_idx].get("t", 0.0)) <= sim_t:
                        rh_cur = replay_health[rh_idx]
                        rh_idx += 1
            elif now - last_health >= 0.6:
                h_cur = fetch_health(meta["url"], timeout=0.5)
                if h_cur:
                    health_cache = h_cur
                    if run_t0 is not None:
                        append_event(events_path, {
                            "t": round(now - run_t0, 4),
                            "ev": "health",
                            "gpu_gb": h_cur.get("gpu_allocated_gb"),
                            "kv_used": h_cur.get("kv_pages_used"),
                            "kv_total": h_cur.get("kv_pages_total"),
                            "phits": h_cur.get("prefix_cache_hits", 0) - health_t0.get("prefix_cache_hits", 0),
                            "df2": h_cur.get("spec_dflash2_steps", 0) - health_t0.get("spec_dflash2_steps", 0),
                            "mtp": h_cur.get("spec_batch_mtp_steps", 0) - health_t0.get("spec_batch_mtp_steps", 0),
                            "drafted": h_cur.get("spec_drafted_tokens", 0) - health_t0.get("spec_drafted_tokens", 0),
                            "accepted": h_cur.get("spec_accepted_tokens", 0) - health_t0.get("spec_accepted_tokens", 0),
                        })
                last_health = now

            states: list[dict[str, Any]] = []
            for i in range(n_slots):
                sp = out_dir / f"state_{i:02d}.json"
                if sp.exists():
                    try:
                        states.append(json.loads(sp.read_text(encoding="utf-8")))
                    except Exception:
                        pass

            total_tok = int(rh_cur.get("total_tokens") or 0) if (replay_src and rh_cur.get("total_tokens")) else sum(s.get("tokens", 0) for s in states)
            n_pend = sum(1 for s in states if s.get("state") in ("PENDING", "PREFILL"))
            n_think = sum(1 for s in states if s.get("state") == "THINKING")
            n_stream = sum(1 for s in states if s.get("state") in ("STREAMING", "TOOL", "UNITTEST"))
            n_done = sum(1 for s in states if s.get("state") in ("DONE", "PASS"))
            n_err = sum(1 for s in states if s.get("state") in ("ERROR", "FAIL", "CANCELLED"))
            n_active = sum(1 for s in states if s.get("state") in ACTIVE_STATES)

            if replay_src:
                all_finished = (len(states) == n_slots) and all(bool(s.get("replay_done")) for s in states)
            else:
                all_finished = (len(states) == n_slots) and (n_done + n_err == n_slots)

            if all_finished and finished_at is None and run_t0 is not None:
                finished_at = now
                elapsed_final = max(0.01, finished_at - run_t0)
                wall_avg_final = total_tok / elapsed_final
                summary = {
                    "hw_label": meta.get("hw_label", ""),
                    "model_label": meta.get("model_label", ""),
                    "concurrency": total_sessions,
                    "grid_slots": n_slots,
                    "max_tokens": meta.get("max_tokens", 0),
                    "temperature": meta.get("temperature", 0.0),
                    "thinking": meta.get("thinking", True),
                    "total_tokens": total_tok,
                    "elapsed_s": round(elapsed_final, 3),
                    "wall_avg_tps": round(wall_avg_final, 2),
                    "peak_agg_tps": round(peak_agg, 2),
                    "done": n_done,
                    "errors": n_err,
                    "per_slot": states,
                    "health_final": health_cache,
                    "health_start": health_t0,
                }
                atomic_write_json(out_dir / "summary.json", summary)
                done_path.write_text("ok\n", encoding="utf-8")

            elapsed = (finished_at or now) - run_t0 if run_t0 is not None else 0.0
            wall_avg = (total_tok / elapsed) if elapsed > 0.05 else 0.0

            if not all_finished and run_t0 is not None:
                agg_history.append((now, total_tok))
                cutoff = now - 1.0
                while len(agg_history) > 2 and agg_history[0][0] < cutoff:
                    agg_history.pop(0)
                if len(agg_history) >= 2 and (now - agg_history[0][0]) >= 0.12:
                    live_agg = (total_tok - agg_history[0][1]) / (now - agg_history[0][0])
                else:
                    live_agg = sum(s.get("tps", 0.0) for s in states if s.get("state") in ACTIVE_STATES)
                if total_tok >= n_slots * 4 and live_agg > peak_agg:
                    peak_agg = live_agg
                spark_samples.append(live_agg)
            else:
                live_agg = wall_avg

            if replay_src:
                d_draft = int(rh_cur.get("drafted") or 0)
                d_acc = int(rh_cur.get("accepted") or 0)
                d_mtp = int(rh_cur.get("mtp") or 0)
                d_df2 = int(rh_cur.get("df2") or 0)
                gpu_gb = rh_cur.get("gpu_gb")
                kv_u = rh_cur.get("kv_used")
                kv_t = rh_cur.get("kv_total")
                phits = int(rh_cur.get("phits") or 0)
                v_tools = rh_cur.get("valid_tools")
                s_pass = rh_cur.get("passed")
                s_fail = rh_cur.get("failed")
            else:
                d_draft = health_cache.get("spec_drafted_tokens", 0) - health_t0.get("spec_drafted_tokens", 0)
                d_acc = health_cache.get("spec_accepted_tokens", 0) - health_t0.get("spec_accepted_tokens", 0)
                d_mtp = health_cache.get("spec_batch_mtp_steps", 0) - health_t0.get("spec_batch_mtp_steps", 0)
                d_df2 = health_cache.get("spec_dflash2_steps", 0) - health_t0.get("spec_dflash2_steps", 0)
                gpu_gb = health_cache.get("gpu_allocated_gb")
                kv_u = health_cache.get("kv_pages_used")
                kv_t = health_cache.get("kv_pages_total")
                phits = health_cache.get("prefix_cache_hits", 0) - health_t0.get("prefix_cache_hits", 0)
                v_tools = None
                s_pass = None
                s_fail = None

            spec_parts: list[str] = []
            if d_draft > 0:
                acc_pct = 100.0 * d_acc / d_draft
                spec_parts.append(f"SPEC {d_mtp} MTP1/{d_df2} DF2 ({acc_pct:.0f}% acc)")
            elif gpu_gb:
                spec_parts.append(f"GPU {gpu_gb:.1f} GB")
            if kv_t:
                kv_pct = 100.0 * int(kv_u or 0) / int(kv_t)
                spec_parts.append(f"KV {kv_pct:.0f}%")
            if phits:
                spec_parts.append(f"2Q:{phits}")
            if v_tools is not None:
                spec_parts.append(f"TOOLS:{v_tools}")
            spec_str = " · ".join(spec_parts)

            sz = shutil.get_terminal_size((180, 6))
            w, h = max(48, sz.columns), max(3, sz.lines)
            usable_w = max(40, w - 1)
            resized[0] = False

            tier_tag = str(meta.get("tier") or "").upper()
            think_str = "Think ON" if meta.get("thinking", True) else "Think OFF"
            cfg_pill = (
                f"{tier_tag} c{total_sessions}" if tier_tag
                else f"c{total_sessions}·{meta.get('max_tokens', 0)}t·T={meta.get('temperature', 0)}·{think_str}"
            )
            if all_finished:
                if s_pass is not None:
                    status_badge = f"{bg(14,72,102)}{fg(125,211,252)}{BOLD} DONE {s_pass}/{total_sessions} (F:{s_fail or 0}) {RESET}"
                else:
                    status_badge = f"{bg(14,72,102)}{fg(125,211,252)}{BOLD} DONE {n_done}/{n_slots} {RESET}"
            else:
                status_badge = f"{bg(20,83,45)}{fg(134,239,172)}{BOLD} LIVE {n_active}/{n_slots} {RESET}"

            line1 = (
                f"{bg(38,44,58)}{C_GOLD}{BOLD} SPARKLES {RESET} "
                f"{C_TEXT}{BOLD}{meta.get('model_label', 'Qwen4-35B-A3B')}{RESET}  "
                f"{C_CYAN}{meta.get('hw_label', '')}{RESET}  "
                f"{C_MUTED}[{cfg_pill}]{RESET}  {status_badge}"
            )
            agg_label = "WALL AVG" if all_finished else "LIVE AGG"
            agg_val = wall_avg if all_finished else live_agg
            wall_seg = "" if all_finished else f"   {C_MUTED}WALL:{RESET} {C_CYAN}{BOLD}{wall_avg:6.1f} t/s{RESET}"
            line2 = (
                f"{C_MUTED}{agg_label}:{RESET} {C_GREEN if not all_finished else C_CYAN}{BOLD}{agg_val:6.1f} tok/s{RESET}   "
                f"{C_MUTED}PEAK:{RESET} {C_GOLD}{BOLD}{peak_agg:6.1f} tok/s{RESET}"
                f"{wall_seg}   "
                f"{C_MUTED}TOKENS:{RESET} {C_TEXT}{BOLD}{total_tok:,d}{RESET}   "
                f"{C_MUTED}TIME:{RESET} {C_TEXT}{BOLD}{elapsed:4.1f}s{RESET}"
                + (f"   {C_PURPLE}{spec_str}{RESET}" if spec_str else "")
            )
            spark_w = max(12, min(42, usable_w - 68))
            line3 = (
                f"{C_MUTED}STATES:{RESET} "
                f"{C_MUTED}PEND {n_pend:2d}{RESET} · "
                f"{C_PURPLE}THINK {n_think:2d}{RESET} · "
                f"{C_GREEN}STREAM {n_stream:2d}{RESET} · "
                f"{C_CYAN}DONE {n_done:2d}{RESET}"
                + (f" · {C_RED}ERR {n_err}{RESET}" if n_err else "")
                + f"    {C_GOLD}{sparkline(spark_samples, spark_w)}{RESET}"
            )

            lines = [clip_ansi(ln, usable_w) for ln in (line1, line2, line3)]
            buf = [f"{ESC}[?2026h"]
            for r_i, ln in enumerate(lines[:h], start=1):
                buf.append(f"{ESC}[{r_i};1H{ln}{ESC}[K")
            buf.append(f"{ESC}[?2026l")
            sys.stdout.write("".join(buf))
            sys.stdout.flush()
            time.sleep(0.06)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(SHOW_CURSOR + ALT_SCREEN_OFF)
        sys.stdout.flush()
    return 0


# ---------------------------------------------------------------------------
# Built-in Mock OpenAI SSE Server (pure-CPU, zero GPU needed)
# ---------------------------------------------------------------------------
def start_mock_server() -> tuple[ThreadingHTTPServer, int]:
    LOREM_THINK = (
        "Let me structure this carefully. First I should establish the core technical "
        "mechanism, keep the pacing tight, add concrete numbers and vivid imagery, "
        "and make sure the tone matches the prompt without fluff. Let's outline three "
        "beats: setup, escalation, and punchy payoff. "
    ).split()
    LOREM_ANS = (
        "Memory bandwidth is the quiet tyrant of autoregressive decoding. Every single "
        "token pulls billions of active weights across the bus while Tensor Cores wait "
        "for bytes to land in registers. On Blackwell, block-16 NVFP4 cuts expert traffic "
        "nearly in half compared to FP8, letting sixteen concurrent streams glide across "
        "GDDR7 at over two thousand tokens per second with zero register spills and "
        "deterministic cacheline coalescing. "
    ).split()

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({
                    "status": "ok",
                    "gpu_allocated_gb": 46.8,
                    "kv_pages_used": 1024,
                    "kv_pages_total": 90000,
                    "prefix_cache_hits": 12,
                    "spec_dflash2_steps": 0,
                    "spec_batch_mtp_steps": 42,
                    "spec_drafted_tokens": 672,
                    "spec_accepted_tokens": 498,
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            n_bytes = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n_bytes).decode("utf-8"))
            max_tok = min(int(req.get("max_tokens", 120)), 140)
            think = bool(req.get("enable_thinking", True))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            time.sleep(0.03 + (hash(str(req)) % 25) / 1000.0)
            think_n = int(max_tok * 0.4) if think else 0
            ans_n = max_tok - think_n
            step_s = 1.0 / (220.0 + (hash(str(req)) % 45))
            for i in range(think_n):
                w = LOREM_THINK[i % len(LOREM_THINK)] + (" " if (i + 1) % 12 else "\n")
                chunk = {"choices": [{"index": 0, "delta": {"reasoning_content": w}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(step_s)
            for i in range(ans_n):
                w = LOREM_ANS[i % len(LOREM_ANS)] + (" " if (i + 1) % 12 else "\n")
                chunk = {"choices": [{"index": 0, "delta": {"content": w}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(step_s)
            final = {"choices": [], "usage": {"completion_tokens": max_tok}}
            self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


# ---------------------------------------------------------------------------
# Rex Multi-Pane Atomic Window Builder
# ---------------------------------------------------------------------------
def build_rex_layout(
    script_path: str,
    out_dir: str,
    prompts: list[tuple[str, str]],
    rows: int = 4,
    cols: int = 4,
) -> dict[str, Any]:
    py = sys.executable

    def term_block(label: str, cmd: list[str]) -> dict[str, Any]:
        return {
            "block": {
                "flavor": "com.superlogical.terminal.shell",
                "label": label,
                "options": {
                    "shell": "none",
                    "command": cmd,
                    "cwd": str(Path(script_path).resolve().parent.parent),
                },
            }
        }

    def split_list(nodes: list[dict[str, Any]], direction: str) -> dict[str, Any]:
        if len(nodes) == 1:
            return nodes[0]
        mid = len(nodes) // 2
        ratio = mid / len(nodes)
        return {
            "split": {
                "direction": direction,
                "ratio": ratio,
                "before": split_list(nodes[:mid], direction),
                "after": split_list(nodes[mid:], direction),
            }
        }

    row_nodes: list[dict[str, Any]] = []
    idx = 0
    for _r in range(rows):
        col_nodes: list[dict[str, Any]] = []
        for _c in range(cols):
            if idx < len(prompts):
                title = prompts[idx][0]
                lbl = f"#{idx + 1:02d} {title[:18]}"
                cmd = [py, script_path, "--role", "worker", "--slot", str(idx), "--out-dir", out_dir]
                col_nodes.append(term_block(lbl, cmd))
                idx += 1
        if col_nodes:
            row_nodes.append(split_list(col_nodes, "horizontal"))

    grid_node = split_list(row_nodes, "vertical")
    header_node = term_block(
        "Sparkles Telemetry",
        [py, script_path, "--role", "header", "--out-dir", out_dir],
    )
    return {
        "split": {
            "direction": "vertical",
            "ratio": 0.09,
            "before": header_node,
            "after": grid_node,
        }
    }


def resolve_rex_session_id(session_name: str) -> str:
    raw = subprocess.check_output(["rex", "api", "call", "session.list"], text=True)
    data = json.loads(raw)
    sessions = data.get("sessions") or []
    for s in sessions:
        sid = s.get("session_id") or s.get("id")
        if s.get("label") == session_name or sid == session_name:
            return sid
    created = json.loads(subprocess.check_output(
        ["rex", "api", "call", "session.create", json.dumps({"label": session_name})],
        text=True,
    ))
    return created["session_id"]


def run_orchestrator(args: argparse.Namespace) -> int:
    mock_srv = None
    url = args.url
    replay_dir = Path(args.replay).resolve() if args.replay else None
    ephemeral_replay_dir = False

    if replay_dir is not None:
        if not (replay_dir / "meta.json").exists() or not (replay_dir / "events.jsonl").exists():
            print(f"[showcase] Missing meta.json or events.jsonl in {replay_dir}", file=sys.stderr)
            return 2
        saved_meta = json.loads((replay_dir / "meta.json").read_text(encoding="utf-8"))
        out_dir = Path(tempfile.gettempdir()) / f"sparkles_replay_{os.getpid()}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ephemeral_replay_dir = True
        prompts = saved_meta["prompts"]
        n = len(prompts)
        rows = int(saved_meta.get("rows", 4))
        cols = int(saved_meta.get("cols", 4))
        meta = dict(saved_meta)
        meta["replay_source"] = str(replay_dir)
        meta["replay_speed"] = args.speed
        meta["rex_session"] = args.rex_session
        meta["window_label"] = (
            args.window_label
            if args.window_label != "sparkles-showcase"
            else saved_meta.get("window_label", "sparkles-replay")
        )
        args.window_label = meta["window_label"]
        atomic_write_json(out_dir / "meta.json", meta)
    else:
        if args.wait_gpu_free:
            print("[showcase] Waiting for local GPU lock / compute apps to clear…", flush=True)
            wait_for_gpu_free()
            print("[showcase] GPU is free!", flush=True)

        if args.mock:
            mock_srv, port = start_mock_server()
            url = f"http://127.0.0.1:{port}"
            if args.max_tokens == 1024:
                args.max_tokens = 80
            print(f"[showcase] Mock SSE server listening on {url}", flush=True)

        out_dir = Path(args.out_dir).resolve()
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        n = args.concurrency
        prompts = DEFAULT_PROMPTS[:n]
        while len(prompts) < n:
            base = DEFAULT_PROMPTS[len(prompts) % len(DEFAULT_PROMPTS)]
            prompts.append((f"{base[0]} #{len(prompts) + 1}", base[1]))

        if n == 16:
            rows, cols = 4, 4
        elif n == 8:
            rows, cols = 2, 4
        elif n == 4:
            rows, cols = 2, 2
        else:
            cols = math.ceil(math.sqrt(n))
            rows = math.ceil(n / cols)

        meta = {
            "url": url,
            "api_model": args.api_model,
            "hw_label": args.hw_label,
            "model_label": args.model_label,
            "concurrency": n,
            "rows": rows,
            "cols": cols,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "thinking": not args.no_thinking,
            "prompts": prompts,
            "rex_session": args.rex_session,
            "window_label": args.window_label,
        }
        atomic_write_json(out_dir / "meta.json", meta)

    window_id = None
    session_id = None
    headless_procs: list[subprocess.Popen[Any]] = []
    script_path = str(Path(__file__).resolve())

    if not args.no_rex:
        session_id = resolve_rex_session_id(args.rex_session)
        layout = build_rex_layout(script_path, str(out_dir), prompts, rows=rows, cols=cols)
        req_payload = {
            "session_id": session_id,
            "window_label": args.window_label,
            "focus": True,
            "layout": layout,
        }
        res_raw = subprocess.check_output(
            ["rex", "api", "call", "session.new_window", json.dumps(req_payload)],
            text=True,
        )
        res = json.loads(res_raw)
        window_id = res["window_id"]
        print(
            f"[showcase] Created Rex window '{args.window_label}' ({window_id}) "
            f"in session '{args.rex_session}' with {len(res['block_ids'])} panes!",
            flush=True,
        )
    else:
        for i in range(n):
            headless_procs.append(subprocess.Popen(
                [sys.executable, script_path, "--role", "worker", "--slot", str(i), "--out-dir", str(out_dir)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ))
        headless_procs.append(subprocess.Popen(
            [sys.executable, script_path, "--role", "header", "--out-dir", str(out_dir)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ))

    # Wait until all N worker panes have booted and written PENDING state
    t_wait = time.monotonic()
    while time.monotonic() - t_wait < 20.0:
        ready = sum(1 for i in range(n) if (out_dir / f"state_{i:02d}.json").exists())
        if ready == n:
            break
        time.sleep(0.05)

    # Wait for keypress if --wait-key (for screen recording synchronization)
    if args.wait_key:
        input(f"[showcase] {n + 1}-pane Rex window is ready. Press Enter to launch… ")
    elif args.pre_delay > 0:
        time.sleep(args.pre_delay)

    # Atomic barrier release: go.flag.tmp -> go.flag
    run_t0 = time.monotonic()
    go_tmp = out_dir / "go.flag.tmp"
    go_tmp.write_text(f"{run_t0:.6f}\n", encoding="utf-8")
    os.replace(go_tmp, out_dir / "go.flag")
    print(f"[showcase] Fired {n} concurrent streams at t=0.000s…", flush=True)

    # Wait for completion
    done_path = out_dir / "done.flag"
    t_poll = time.monotonic()
    timed_out = False
    while not done_path.exists():
        if time.monotonic() - t_poll > args.timeout:
            print("[showcase] Timed out waiting for completion!", file=sys.stderr)
            timed_out = True
            break
        time.sleep(0.15)

    if (out_dir / "summary.json").exists():
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        print(
            f"[showcase] DONE: {summary['done']}/{n} completed ({summary['errors']} err) | "
            f"{summary['total_tokens']:,} tokens in {summary['elapsed_s']:.2f}s | "
            f"wall avg = {summary['wall_avg_tps']:.1f} tok/s | "
            f"peak agg = {summary['peak_agg_tps']:.1f} tok/s",
            flush=True,
        )

    if args.hold_seconds > 0 and not timed_out:
        time.sleep(args.hold_seconds)

    if args.close_window and window_id and session_id:
        (out_dir / "stop.flag").write_text("1\n", encoding="utf-8")
        time.sleep(0.35)
        subprocess.run(
            ["rex", "api", "call", "session.close_window", json.dumps({
                "session_id": session_id,
                "window_id": window_id,
            })],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    elif args.no_rex:
        (out_dir / "stop.flag").write_text("1\n", encoding="utf-8")
        for p in headless_procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()

    if mock_srv:
        mock_srv.shutdown()

    if ephemeral_replay_dir and (args.no_rex or args.close_window):
        shutil.rmtree(out_dir, ignore_errors=True)

    if args.render_video and not timed_out:
        renderer = Path(__file__).resolve().parent / "render_showcase_video.py"
        src_dir = replay_dir if replay_dir is not None else out_dir
        mp4_path = args.video_out or str(src_dir / f"{args.window_label}.mp4")
        print(f"[showcase] Rendering 60fps 1080p MP4 -> {mp4_path} …", flush=True)
        cmd = [
            "uv", "run", "--with", "pillow", "--with", "imageio-ffmpeg",
            "python3", str(renderer),
            "--run-dir", str(src_dir),
            "--out", mp4_path,
            "--fps", str(args.fps),
        ]
        subprocess.run(cmd, check=True)
        print(f"[showcase] Video ready: {mp4_path}", flush=True)

    return 1 if timed_out else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sparkles Rex Multi-Pane Live Showcase")
    p.add_argument("--role", choices=["orchestrator", "header", "worker"], default="orchestrator")
    p.add_argument("--slot", type=int, default=0)
    p.add_argument(
        "--server-url",
        "--url",
        dest="url",
        default="http://127.0.0.1:8000",
        help="OpenAI-compatible server base URL (default: http://127.0.0.1:8000)",
    )
    p.add_argument("--api-model", default="Qwen4-35B-A3B", help="Model name sent in API payload")
    p.add_argument("--hw-label", default="DGX Spark GB10 · 128 GB · 273 GB/s")
    p.add_argument("--model-label", default="Qwen4-35B-A3B · Sparkles NVFP4 H2")
    p.add_argument("--concurrency", "-c", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--rex-session", default="sparkles")
    p.add_argument("--window-label", default="sparkles-showcase")
    p.add_argument("--out-dir", default="/tmp/sparkles_showcase")
    p.add_argument("--pre-delay", type=float, default=0.8, help="Seconds to show clean Rex grid before firing")
    p.add_argument("--hold-seconds", type=float, default=3.0, help="Seconds to hold finished Rex panes")
    p.add_argument("--close-window", action="store_true", help="Close Rex window automatically after hold")
    p.add_argument(
        "--headless",
        "--no-rex",
        dest="no_rex",
        action="store_true",
        help="Run headless without launching Rex panes",
    )
    p.add_argument("--wait-gpu-free", action="store_true", help="Wait for /tmp/qwen4_gpu.lock before starting")
    p.add_argument("--mock", action="store_true", help="Use built-in pure-CPU mock SSE server")
    p.add_argument("--replay", default="", help="Replay a saved run or trace directory (meta.json + events.jsonl)")
    p.add_argument("--speed", type=float, default=1.0, help="Replay playback speed multiplier (default: 1.0 real-time)")
    p.add_argument("--wait-key", action="store_true", help="Wait for Enter before launching streams")
    p.add_argument("--render-video", action="store_true", help="Render 60fps 1080p MP4 after run")
    p.add_argument("--video-out", default="", help="Output MP4 path (default: <out-dir>/<window-label>.mp4)")
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--timeout", type=float, default=600.0)
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    if a.role == "worker":
        raise SystemExit(run_worker(a))
    elif a.role == "header":
        raise SystemExit(run_header(a))
    else:
        raise SystemExit(run_orchestrator(a))
