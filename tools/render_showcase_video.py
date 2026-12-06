#!/usr/bin/env python3
"""
Render a Sparkles Rex Multi-Pane Showcase or opencode-stress wave trace
(`events.jsonl` + `meta.json`) into a 1920x1080 60fps H.264 MP4 styled after
the live Rex multiplexed layout.

Run via:
  uv run --with pillow --with imageio-ffmpeg python3 tools/render_showcase_video.py \
      --run-dir /tmp/sparkles_showcase \
      --out /tmp/sparkles_showcase/showcase.mp4 \
      --fps 60
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

# 1920x1080 Studio Rex Dark Palette
W, H = 1920, 1080
BG_APP = (11, 13, 18)
BG_TITLEBAR = (17, 20, 27)
BG_HEADER = (15, 18, 25)
BG_CARD = (20, 24, 33)
BG_PANE = (14, 17, 23)
BG_PANE_HDR = (21, 25, 34)
BORDER = (38, 45, 59)
BORDER_ACTIVE = (56, 72, 98)

FG_TEXT = (232, 237, 245)
FG_MUTED = (128, 140, 160)
FG_THINK = (170, 154, 206)
FG_GOLD = (245, 194, 66)
FG_GREEN = (74, 222, 128)
FG_CYAN = (56, 189, 248)
FG_PURPLE = (196, 142, 252)
FG_RED = (248, 113, 113)

PILLS = {
    "PENDING": ((46, 53, 66), (195, 203, 218)),
    "PREFILL": ((92, 64, 16), (253, 224, 71)),
    "THINKING": ((66, 44, 108), (226, 196, 255)),
    "STREAMING": ((18, 76, 42), (134, 239, 172)),
    "TOOL": ((14, 72, 102), (125, 211, 252)),
    "UNITTEST": ((113, 63, 18), (254, 240, 138)),
    "DONE": ((14, 68, 98), (125, 211, 252)),
    "PASS": ((22, 101, 52), (187, 247, 208)),
    "FAIL": ((118, 26, 26), (254, 202, 202)),
    "CANCELLED": ((75, 55, 68), (216, 180, 198)),
    "ERROR": ((118, 26, 26), (254, 202, 202)),
}

ACTIVE_STATES = frozenset({"PREFILL", "THINKING", "STREAMING", "TOOL", "UNITTEST"})


def load_font(paths: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in paths:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT_MONO_REG = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono[wght].ttf",
]
FONT_MONO_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono[wght].ttf",
]
FONT_MONO_ITAL = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-BoldItalic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]
FONT_SANS_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu[wght].ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]
FONT_SANS_REG = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu[wght].ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


class PaneBuffer:
    """Incremental character-wrapped terminal buffer per Rex pane."""

    def __init__(self, slot: int, title: str, prompt: str, cols: int) -> None:
        self.slot = slot
        self.title = title
        self.prompt = prompt
        self.cols = max(16, cols)
        self.state = "PENDING"
        self.tokens = 0
        self.think_tokens = 0
        self.ans_tokens = 0
        self.tool_count = 0
        self.tps = 0.0
        self.peak_tps = 0.0
        self.ttft_ms: float | None = None
        self.saw_think = False
        self.saw_ans = False
        self.started = False
        self.cleared_prompt = False
        # list of (kind, str) lines where kind in {"think", "ans", "label", "tool", "test", "err"}
        self.lines: list[tuple[str, str]] = []
        self._append_text("think", f"Prompt: {prompt}")

    def _append_text(self, kind: str, text: str) -> None:
        if not text:
            return
        for ch in text:
            if ch == "\r":
                continue
            if ch == "\n":
                self.lines.append((kind, ""))
                continue
            if ch == "\t":
                ch = "  "
            for sub in ch:
                if not self.lines:
                    self.lines.append((kind, sub))
                    continue
                cur_k, cur_s = self.lines[-1]
                if cur_k != kind:
                    self.lines.append((kind, sub))
                    continue
                if len(cur_s) >= self.cols:
                    sp = cur_s.rfind(" ")
                    if sp > self.cols // 2 and sub != " ":
                        self.lines[-1] = (cur_k, cur_s[:sp])
                        self.lines.append((kind, cur_s[sp + 1:] + sub))
                    else:
                        self.lines.append((kind, "" if sub == " " else sub))
                else:
                    self.lines[-1] = (cur_k, cur_s + sub)
        if len(self.lines) > 200:
            self.lines = self.lines[-120:]

    def apply_event(self, ev: dict[str, Any]) -> None:
        kind = ev.get("ev")
        if kind == "start":
            self.started = True
        elif kind == "slot_bind":
            self.title = str(ev.get("title") or ev.get("session") or self.title)
            self.state = str(ev.get("st") or "PREFILL")
            self.tokens = int(ev.get("n", 0))
            self.think_tokens = int(ev.get("rn", 0))
            self.ans_tokens = int(ev.get("an", 0))
            self.tool_count = int(ev.get("tools", 0))
            self.tps = float(ev.get("tps", 0.0))
            self.peak_tps = float(ev.get("pk", 0.0))
            self.ttft_ms = float(ev["ttft"]) if ev.get("ttft") is not None else None
            self.saw_think = False
            self.saw_ans = False
            self.cleared_prompt = True
            self.lines.clear()
            self._append_text("label", f"» {self.title}\n")
        elif kind == "state":
            if ev.get("st"):
                self.state = str(ev["st"])
            if ev.get("tools") is not None:
                self.tool_count = int(ev["tools"])
            if ev.get("n") is not None:
                self.tokens = int(ev["n"])
            if ev.get("tps") is not None:
                self.tps = float(ev["tps"])
            if ev.get("pk") is not None:
                self.peak_tps = float(ev["pk"])
            if ev.get("ttft") is not None:
                self.ttft_ms = float(ev["ttft"])
            if ev.get("msg"):
                k = "err" if self.state in ("FAIL", "ERROR") else ("test" if self.state in ("UNITTEST", "PASS") else "label")
                self._append_text(k, f"\n{ev['msg']}\n")
        elif kind == "tool":
            if not self.cleared_prompt:
                self.lines.clear()
                self.cleared_prompt = True
            self.state = str(ev.get("st") or "TOOL")
            self.tool_count = int(ev.get("tools", self.tool_count + 1))
            t_name = str(ev.get("tool") or "tool")
            t_args = str(ev.get("args") or "")
            self._append_text("tool", f"\n⚡ {t_name}({t_args})\n" if t_args else f"\n⚡ {t_name}()\n")
        elif kind == "tok":
            if not self.cleared_prompt:
                self.lines.clear()
                self.cleared_prompt = True
            r_txt = ev.get("r") or ""
            c_txt = ev.get("c") or ""
            if r_txt:
                if not self.saw_think:
                    self._append_text("label", "◆ Reasoning\n")
                    self.saw_think = True
                self._append_text("think", r_txt)
            if c_txt:
                if not self.saw_ans:
                    if self.saw_think:
                        self._append_text("label", "\n\n▶ Response\n")
                    self.saw_ans = True
                self._append_text("ans", c_txt)
            self.state = str(ev.get("st", self.state))
            self.tokens = int(ev.get("n", self.tokens))
            self.think_tokens = int(ev.get("rn", self.think_tokens))
            self.ans_tokens = int(ev.get("an", self.ans_tokens))
            if ev.get("tools") is not None:
                self.tool_count = int(ev["tools"])
            self.tps = float(ev.get("tps", self.tps))
            self.peak_tps = float(ev.get("pk", self.peak_tps))
            if ev.get("ttft") is not None:
                self.ttft_ms = float(ev["ttft"])
        elif kind == "done":
            self.state = str(ev.get("st") or "DONE")
            self.tokens = int(ev.get("n", self.tokens))
            self.think_tokens = int(ev.get("rn", self.think_tokens))
            self.ans_tokens = int(ev.get("an", self.ans_tokens))
            if ev.get("tools") is not None:
                self.tool_count = int(ev["tools"])
            self.tps = float(ev.get("tps", self.tps))
            self.peak_tps = float(ev.get("pk", self.peak_tps))
            if ev.get("ttft") is not None:
                self.ttft_ms = float(ev["ttft"])
            if ev.get("msg"):
                self._append_text("test" if self.state == "PASS" else "err", f"\n{ev['msg']}\n")
        elif kind == "error":
            self.state = str(ev.get("st") or "ERROR")
            self._append_text("err", f"\n[ERROR] {ev.get('msg', '')}")


def render_video(run_dir: Path, out_mp4: Path, fps: int = 60, pre_roll: float = 0.7, post_hold: float = 2.6) -> None:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    events_file = run_dir / "events.jsonl"
    events: list[dict[str, Any]] = []
    for line in events_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    events.sort(key=lambda e: float(e.get("t", 0.0)))

    n_slots = len(meta["prompts"])
    rows = int(meta.get("rows", 4))
    cols = int(meta.get("cols", 4))

    stream_events = [e for e in events if e.get("ev") in ("tok", "done", "error", "state", "tool", "slot_bind")]
    if stream_events:
        t_end = max(float(e.get("t", 0.0)) for e in stream_events)
    elif events:
        t_end = max(float(e.get("t", 0.0)) for e in events)
    else:
        t_end = 1.0

    # Fonts
    f_titlebar = load_font(FONT_SANS_BOLD, 13)
    f_badge = load_font(FONT_MONO_BOLD, 14)
    f_model = load_font(FONT_SANS_BOLD, 18)
    f_hw = load_font(FONT_MONO_REG, 13)
    f_kpi_lbl = load_font(FONT_MONO_REG, 11)
    f_kpi_val = load_font(FONT_MONO_BOLD, 24)
    f_kpi_unit = load_font(FONT_MONO_REG, 12)
    f_pane_hdr = load_font(FONT_SANS_BOLD, 12)
    f_pane_stat = load_font(FONT_MONO_BOLD, 12)
    f_pane_sub = load_font(FONT_MONO_REG, 10)
    f_pill = load_font(FONT_MONO_BOLD, 10)
    f_body = load_font(FONT_MONO_REG, 11)
    f_body_ital = load_font(FONT_MONO_ITAL, 11)
    f_body_lbl = load_font(FONT_MONO_BOLD, 11)

    char_w = max(6.0, f_body.getlength("M"))
    line_h = 14

    TITLEBAR_H = 34
    HDR_Y = TITLEBAR_H + 8
    HDR_H = 112
    GRID_Y = HDR_Y + HDR_H + 8
    GRID_X = 12
    GRID_W = W - 24
    GRID_H = H - GRID_Y - 12
    GAP = 7
    PANE_W = (GRID_W - GAP * (cols - 1)) // cols
    PANE_H = (GRID_H - GAP * (rows - 1)) // rows
    PANE_BODY_W = PANE_W - 18
    PANE_COLS = max(24, int(PANE_BODY_W / char_w))
    PANE_HDR_H = 40
    PANE_BODY_LINES = max(4, (PANE_H - PANE_HDR_H - 10) // line_h)

    base = Image.new("RGB", (W, H), BG_APP)
    bd = ImageDraw.Draw(base)

    bd.rectangle([0, 0, W, TITLEBAR_H], fill=BG_TITLEBAR)
    bd.line([0, TITLEBAR_H, W, TITLEBAR_H], fill=BORDER, width=1)
    for cx, col in [(18, (255, 95, 86)), (36, (255, 189, 46)), (54, (39, 201, 63))]:
        bd.ellipse([cx - 5, 12, cx + 5, 22], fill=col)
    win_title = (
        f"Rex  ·  {meta.get('rex_session', 'sparkles')}  /  {meta.get('window_label', 'showcase')}  "
        f"—  {n_slots + 1} multiplexed blocks (1 telemetry + {rows}×{cols} streams)"
    )
    bd.text((76, 9), win_title, fill=FG_MUTED, font=f_titlebar)
    right_tag = "SPARKLES CUDA 13.5  ·  LIVE REX SESSION"
    rt_w = f_titlebar.getlength(right_tag)
    bd.text((W - rt_w - 16, 9), right_tag, fill=(92, 104, 126), font=f_titlebar)

    bd.rounded_rectangle([GRID_X, HDR_Y, W - GRID_X, HDR_Y + HDR_H], radius=8, fill=BG_HEADER, outline=BORDER, width=1)
    bd.rounded_rectangle([GRID_X + 14, HDR_Y + 12, GRID_X + 132, HDR_Y + 38], radius=5, fill=(46, 38, 18), outline=(120, 94, 30), width=1)
    bd.text((GRID_X + 24, HDR_Y + 17), "SPARKLES", fill=FG_GOLD, font=f_badge)
    model_lbl = meta.get("model_label", "Qwen4-35B-A3B")
    hw_str = meta.get("hw_label", "")
    bd.text((GRID_X + 144, HDR_Y + 14), model_lbl, fill=FG_TEXT, font=f_model)
    bd.text((GRID_X + 144 + f_model.getlength(model_lbl) + 18, HDR_Y + 18), hw_str, fill=FG_CYAN, font=f_hw)

    think_s = "Thinking ON" if meta.get("thinking", True) else "Thinking OFF"
    tier_tag = str(meta.get("tier") or "").upper()
    conc = int(meta.get("concurrency", n_slots))
    cfg_str = (
        f"{tier_tag}  ·  c{conc}  ·  {rows}×{cols} grid"
        if tier_tag
        else f"c{conc}  ·  max {meta.get('max_tokens', 0)} tok  ·  T={meta.get('temperature', 0)}  ·  {think_s}"
    )
    cfg_w = f_hw.getlength(cfg_str)
    bd.rounded_rectangle([W - GRID_X - cfg_w - 28, HDR_Y + 13, W - GRID_X - 12, HDR_Y + 37], radius=5, fill=BG_CARD, outline=BORDER, width=1)
    bd.text((W - GRID_X - cfg_w - 20, HDR_Y + 17), cfg_str, fill=FG_MUTED, font=f_hw)

    kpi_y1 = HDR_Y + 46
    kpi_y2 = HDR_Y + HDR_H - 10
    kpi_specs = [
        (GRID_X + 14, 240, "AGGREGATE THROUGHPUT"),
        (GRID_X + 264, 210, "PEAK AGGREGATE"),
        (GRID_X + 484, 195, "WALL AVERAGE"),
        (GRID_X + 689, 175, "TOTAL TOKENS"),
        (GRID_X + 874, 270, "STREAM STATES"),
        (GRID_X + 1154, 230, "SPECULATION / GPU"),
        (GRID_X + 1394, W - GRID_X - 14 - (GRID_X + 1394), "LIVE TOK/S CURVE"),
    ]
    for kx, kw, klbl in kpi_specs:
        bd.rounded_rectangle([kx, kpi_y1, kx + kw, kpi_y2], radius=6, fill=BG_CARD, outline=BORDER, width=1)
        bd.text((kx + 10, kpi_y1 + 6), klbl, fill=FG_MUTED, font=f_kpi_lbl)

    pane_rects: list[tuple[int, int, int, int]] = []
    for idx in range(n_slots):
        r = idx // cols
        c = idx % cols
        px = GRID_X + c * (PANE_W + GAP)
        py = GRID_Y + r * (PANE_H + GAP)
        pane_rects.append((px, py, px + PANE_W, py + PANE_H))

    panes = [
        PaneBuffer(i, meta["prompts"][i][0], meta["prompts"][i][1], PANE_COLS)
        for i in range(n_slots)
    ]

    agg_window: list[tuple[float, int]] = []
    peak_agg = 0.0
    spark_curve: list[float] = []
    last_health: dict[str, Any] = {}

    total_duration = pre_roll + t_end + post_hold
    total_frames = max(1, int(math.ceil(total_duration * fps)))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    ev_idx = 0
    n_events = len(events)
    peak_frame_img: Image.Image | None = None
    peak_frame_val = -1.0
    final_frame_img: Image.Image | None = None
    t_render_start = time.monotonic()

    try:
        for f_i in range(total_frames):
            sim_t = (f_i / fps) - pre_roll
            while ev_idx < n_events and float(events[ev_idx].get("t", 0.0)) <= sim_t:
                ev = events[ev_idx]
                ev_idx += 1
                if ev.get("ev") == "health":
                    last_health = ev
                elif "slot" in ev:
                    sl = int(ev["slot"])
                    if 0 <= sl < n_slots:
                        panes[sl].apply_event(ev)

            total_tok = int(last_health.get("total_tokens") or 0) or sum(p.tokens for p in panes)
            n_pend = sum(1 for p in panes if p.state in ("PENDING", "PREFILL"))
            n_think = sum(1 for p in panes if p.state == "THINKING")
            n_stream = sum(1 for p in panes if p.state in ("STREAMING", "TOOL", "UNITTEST"))
            n_done = sum(1 for p in panes if p.state in ("DONE", "PASS"))
            n_err = sum(1 for p in panes if p.state in ("ERROR", "FAIL", "CANCELLED"))
            all_done = (ev_idx >= n_events) and (n_done + n_err == n_slots) and sim_t >= 0.0

            elapsed = max(0.0, min(sim_t, t_end)) if sim_t >= 0.0 else 0.0
            wall_avg = (total_tok / elapsed) if elapsed > 0.05 else 0.0

            if sim_t >= 0.0 and not all_done:
                agg_window.append((sim_t, total_tok))
                cutoff = sim_t - 1.0
                while len(agg_window) > 2 and agg_window[0][0] < cutoff:
                    agg_window.pop(0)
                if len(agg_window) >= 2 and (sim_t - agg_window[0][0]) >= 0.15:
                    live_agg = (total_tok - agg_window[0][1]) / (sim_t - agg_window[0][0])
                else:
                    live_agg = sum(p.tps for p in panes if p.state in ACTIVE_STATES)
                if total_tok >= n_slots * 4 and live_agg > peak_agg:
                    peak_agg = live_agg
                if f_i % 3 == 0:
                    spark_curve.append(live_agg)
            elif all_done:
                live_agg = wall_avg
            else:
                live_agg = 0.0

            img = base.copy()
            d = ImageDraw.Draw(img)

            kx0 = kpi_specs[0][0]
            agg_col = FG_CYAN if all_done else FG_GREEN
            d.text((kx0 + 10, kpi_y1 + 21), f"{live_agg:7.1f}", fill=agg_col, font=f_kpi_val)
            d.text((kx0 + 125, kpi_y1 + 31), "tok/s", fill=FG_MUTED, font=f_kpi_unit)
            d.text((kx0 + 178, kpi_y1 + 31), f"{elapsed:4.1f}s", fill=FG_TEXT, font=f_kpi_unit)

            kx1 = kpi_specs[1][0]
            d.text((kx1 + 10, kpi_y1 + 21), f"{peak_agg:7.1f}", fill=FG_GOLD, font=f_kpi_val)
            d.text((kx1 + 125, kpi_y1 + 31), "tok/s", fill=FG_MUTED, font=f_kpi_unit)

            kx2 = kpi_specs[2][0]
            d.text((kx2 + 10, kpi_y1 + 21), f"{wall_avg:7.1f}", fill=FG_CYAN, font=f_kpi_val)
            d.text((kx2 + 125, kpi_y1 + 31), "tok/s", fill=FG_MUTED, font=f_kpi_unit)

            kx3 = kpi_specs[3][0]
            tok_s = f"{total_tok/1000:.1f}k" if total_tok >= 10000 else f"{total_tok:,}"
            d.text((kx3 + 10, kpi_y1 + 21), tok_s, fill=FG_TEXT, font=f_kpi_val)
            d.text((kx3 + 108, kpi_y1 + 31), f"{n_done}/{n_slots}", fill=FG_CYAN if all_done else FG_MUTED, font=f_kpi_unit)

            kx4 = kpi_specs[4][0]
            st_items = [
                ("PEND", n_pend, FG_MUTED),
                ("THINK", n_think, FG_PURPLE),
                ("STRM", n_stream, FG_GREEN),
                ("DONE", n_done, FG_CYAN),
            ]
            sx = kx4 + 10
            for lbl, cnt, col in st_items:
                d.text((sx, kpi_y1 + 23), f"{cnt:2d}", fill=col, font=f_badge)
                d.text((sx + 24, kpi_y1 + 25), lbl, fill=FG_MUTED, font=f_kpi_lbl)
                sx += 63

            kx5 = kpi_specs[5][0]
            drafted = int(last_health.get("drafted") or 0)
            accepted = int(last_health.get("accepted") or 0)
            mtp = int(last_health.get("mtp") or 0)
            df2 = int(last_health.get("df2") or 0)
            gpu_gb = last_health.get("gpu_gb")
            if drafted > 0:
                acc_pct = 100.0 * accepted / drafted
                d.text((kx5 + 10, kpi_y1 + 21), f"{acc_pct:4.1f}%", fill=FG_PURPLE, font=f_kpi_val)
                d.text((kx5 + 98, kpi_y1 + 23), f"MTP:{mtp} DF2:{df2}", fill=FG_TEXT, font=f_kpi_lbl)
                if gpu_gb:
                    d.text((kx5 + 98, kpi_y1 + 37), f"VRAM {gpu_gb:.1f} GB", fill=FG_MUTED, font=f_kpi_lbl)
            elif gpu_gb:
                d.text((kx5 + 10, kpi_y1 + 21), f"{gpu_gb:.1f} GB", fill=FG_CYAN, font=f_kpi_val)
                d.text((kx5 + 128, kpi_y1 + 31), "GPU alloc", fill=FG_MUTED, font=f_kpi_lbl)
            else:
                d.text((kx5 + 10, kpi_y1 + 25), "Live SSE Stream", fill=FG_MUTED, font=f_hw)

            kx6, kw6, _ = kpi_specs[6]
            if len(spark_curve) >= 2:
                mx = max(max(spark_curve), 10.0)
                gx1, gy1 = kx6 + 10, kpi_y1 + 20
                gx2, gy2 = kx6 + kw6 - 10, kpi_y2 - 6
                gw, gh = max(10, gx2 - gx1), max(10, gy2 - gy1)
                pts = []
                n_pts = len(spark_curve)
                for i_s, v_s in enumerate(spark_curve):
                    px = gx1 + int((i_s / max(1, n_pts - 1)) * gw)
                    py = gy2 - int((v_s / mx) * gh)
                    pts.append((px, py))
                d.line([(gx1, gy2), (gx2, gy2)], fill=BORDER, width=1)
                d.line(pts, fill=FG_GOLD, width=2)

            blink_on = ((f_i // 20) % 2 == 0)
            for idx, pane in enumerate(panes):
                x1, y1, x2, y2 = pane_rects[idx]
                is_active = pane.state in ACTIVE_STATES
                b_col = BORDER_ACTIVE if is_active else BORDER
                d.rounded_rectangle([x1, y1, x2, y2], radius=6, fill=BG_PANE, outline=b_col, width=1)
                d.rounded_rectangle([x1 + 1, y1 + 1, x2 - 1, y1 + PANE_HDR_H], radius=5, fill=BG_PANE_HDR)
                d.line([x1 + 1, y1 + PANE_HDR_H, x2 - 1, y1 + PANE_HDR_H], fill=BORDER, width=1)

                idx_lbl = f"#{idx + 1:02d}"
                d.text((x1 + 8, y1 + 6), idx_lbl, fill=FG_GOLD, font=f_pane_stat)
                t_max = 22
                t_disp = pane.title if len(pane.title) <= t_max else pane.title[:t_max - 1] + "…"
                d.text((x1 + 36, y1 + 6), t_disp, fill=FG_TEXT, font=f_pane_hdr)

                p_bg, p_fg = PILLS.get(pane.state, PILLS["PENDING"])
                tps_str = f"{pane.tps:5.1f} t/s"
                tps_w = f_pane_stat.getlength(tps_str)
                d.text((x2 - tps_w - 8, y1 + 6), tps_str, fill=FG_GREEN if is_active else FG_CYAN, font=f_pane_stat)

                pill_txt = pane.state
                pill_w = f_pill.getlength(pill_txt) + 12
                pill_x2 = x2 - tps_w - 16
                pill_x1 = pill_x2 - pill_w
                d.rounded_rectangle([pill_x1, y1 + 5, pill_x2, y1 + 20], radius=3, fill=p_bg)
                d.text((pill_x1 + 6, y1 + 7), pill_txt, fill=p_fg, font=f_pill)

                ttft_s = f"{pane.ttft_ms:.0f}ms" if pane.ttft_ms is not None else "—"
                sub_s = f"peak {pane.peak_tps:5.1f}  ·  {pane.tokens:4d} tok  ·  ttft {ttft_s}"
                if pane.tool_count > 0:
                    sub_s += f"  ·  tools:{pane.tool_count}"
                elif pane.think_tokens or pane.ans_tokens:
                    sub_s += f"  ·  r:{pane.think_tokens} a:{pane.ans_tokens}"
                d.text((x1 + 8, y1 + 24), sub_s, fill=FG_MUTED, font=f_pane_sub)

                vis = pane.lines[-PANE_BODY_LINES:]
                by = y1 + PANE_HDR_H + 5
                for li, (lkind, ltxt) in enumerate(vis):
                    if lkind == "think":
                        d.text((x1 + 9, by), ltxt, fill=FG_THINK, font=f_body_ital)
                    elif lkind == "label":
                        d.text((x1 + 9, by), ltxt, fill=FG_PURPLE, font=f_body_lbl)
                    elif lkind == "tool":
                        d.text((x1 + 9, by), ltxt, fill=FG_CYAN, font=f_body_lbl)
                    elif lkind == "test":
                        d.text((x1 + 9, by), ltxt, fill=FG_GOLD, font=f_body)
                    elif lkind == "err":
                        d.text((x1 + 9, by), ltxt, fill=FG_RED, font=f_body)
                    else:
                        d.text((x1 + 9, by), ltxt, fill=FG_TEXT, font=f_body)
                    if is_active and blink_on and li == len(vis) - 1:
                        cx = x1 + 9 + int(f_body.getlength(ltxt))
                        if cx + 6 < x2 - 6:
                            d.rectangle([cx + 1, by + 1, cx + 6, by + 12], fill=FG_GOLD)
                    by += line_h

            if not all_done and live_agg > peak_frame_val and total_tok >= n_slots * 15:
                peak_frame_val = live_agg
                peak_frame_img = img.copy()
            if f_i == total_frames - 1:
                final_frame_img = img.copy()

            proc.stdin.write(img.tobytes())

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr[-500:]}")
    finally:
        if proc.poll() is None:
            proc.kill()

    if peak_frame_img is not None:
        peak_frame_img.save(out_mp4.with_name(out_mp4.stem + "_peak.png"))
    if final_frame_img is not None:
        final_frame_img.save(out_mp4.with_name(out_mp4.stem + "_final.png"))

    dt_r = time.monotonic() - t_render_start
    sz_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(
        f"[render] Wrote {out_mp4} ({sz_mb:.2f} MB, {total_frames} frames @ {fps}fps, "
        f"{total_duration:.1f}s) in {dt_r:.1f}s",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Sparkles Rex showcase to 60fps 1080p MP4")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--pre-roll", type=float, default=0.7)
    ap.add_argument("--post-hold", type=float, default=2.6)
    args = ap.parse_args()
    render_video(Path(args.run_dir), Path(args.out), fps=args.fps, pre_roll=args.pre_roll, post_hold=args.post_hold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
