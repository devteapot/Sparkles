#!/usr/bin/env python3
"""
Rex Session Orchestrator & Live Telemetry Dashboard for Sparkles (`sparkles` session).

Provides:
  - Auto-ensure of Rex session (`sparkles` by default, with `overview` window)
  - Window & split-pane orchestration (`server`, `opencode-stress`, `bench`, ...)
  - Blocking command runner with `--wait` and `--keep-open-on-fail`
  - Screen/scrollback capture (`rex capture`) and clean ephemeral pane/window teardown
  - Live `/health` + NVIDIA DGX Spark GB10 GPU/unified-RAM ANSI status watcher (1-2s cadence)
  - State-file integration (`rex.json`) for `launch.sh` / `cleanup.sh`
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_SESSION = "sparkles"
PROTECTED_WINDOWS = frozenset({"overview"})


def find_rex_bin() -> str | None:
    p = shutil.which("rex")
    if p:
        return p
    if os.path.isfile("/usr/bin/rex") and os.access("/usr/bin/rex", os.X_OK):
        return "/usr/bin/rex"
    return None


def rex_available(rex_bin: str | None = None) -> bool:
    rb = rex_bin or find_rex_bin()
    if not rb:
        return False
    try:
        p = subprocess.run(
            [rb, "session", "ls", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5.0,
        )
        return p.returncode == 0
    except Exception:
        return False


def _parse_first_json(text: str) -> Any:
    """Parse the first JSON object/array from stdout (handles `--wait --json` where extra lines may follow)."""
    s = text.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(s, i)
                return obj
            except Exception:
                continue
    return None


class RexError(RuntimeError):
    """Raised when a Rex CLI operation fails unexpectedly."""


class RexOrchestrator:
    """Thin, safe wrapper around `/usr/bin/rex` scoped to a named session (default `sparkles`)."""

    def __init__(self, session: str = DEFAULT_SESSION, rex_bin: str | None = None) -> None:
        self.session = session or DEFAULT_SESSION
        self.rex_bin = rex_bin or find_rex_bin()
        if not self.rex_bin:
            raise RexError("rex binary not found in PATH or /usr/bin/rex")

    def _run(
        self,
        args: list[str],
        *,
        timeout: float | None = 15.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.rex_bin, *args]
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        if check and p.returncode != 0:
            raise RexError(
                f"rex command failed (rc={p.returncode}): {' '.join(cmd)}\n"
                f"stdout={p.stdout.strip()[:300]}\nstderr={p.stderr.strip()[:300]}"
            )
        return p

    # ---- Session & discovery ------------------------------------------------

    def list_sessions(self) -> list[dict[str, Any]]:
        p = self._run(["session", "ls", "--json"])
        data = _parse_first_json(p.stdout) or {}
        return list(data.get("sessions") or [])

    def ensure_session(self, first_window: str = "overview") -> str:
        """Ensure Rex session `self.session` exists; return its `session_id`."""
        for sess in self.list_sessions():
            if sess.get("label") == self.session or sess.get("session_id") == self.session:
                return str(sess["session_id"])
        p = self._run(["new", self.session, "--window", first_window, "--json"])
        data = _parse_first_json(p.stdout) or {}
        sid = data.get("session_id")
        if sid:
            return str(sid)
        # Re-query in case of concurrent creation race
        for sess in self.list_sessions():
            if sess.get("label") == self.session:
                return str(sess["session_id"])
        raise RexError(f"Failed to create or locate Rex session {self.session!r}")

    def list_windows(self) -> list[dict[str, Any]]:
        p = self._run(["window", "ls", "-s", self.session, "--json"])
        data = _parse_first_json(p.stdout) or {}
        return list(data.get("windows") or [])

    def find_window(self, label_or_id: str) -> dict[str, Any] | None:
        for w in self.list_windows():
            if w.get("label") == label_or_id or w.get("window_id") == label_or_id:
                return w
        return None

    def list_blocks(self, window_id: str | None = None) -> list[dict[str, Any]]:
        args = ["block", "ls", "-s", self.session, "--json"]
        if window_id:
            args.extend(["-w", window_id])
        p = self._run(args, check=False)
        if p.returncode != 0:
            return []
        data = _parse_first_json(p.stdout) or {}
        return list(data.get("blocks") or [])

    def inspect_block(self, block_id: str) -> dict[str, Any] | None:
        p = self._run(["block", "inspect", "-s", self.session, block_id, "--json"], check=False)
        if p.returncode != 0:
            return None
        obj = _parse_first_json(p.stdout)
        return obj if isinstance(obj, dict) else None

    # ---- Window & pane creation ---------------------------------------------

    def rename_block(self, block_id: str, label: str) -> bool:
        if not block_id or not label:
            return False
        p = self._run(["block", "rename", "-s", self.session, block_id, label], check=False)
        return p.returncode == 0

    def focus_window(self, window_id_or_label: str) -> bool:
        p = self._run(["window", "focus", "-s", self.session, window_id_or_label], check=False)
        return p.returncode == 0

    def create_window(
        self,
        window_label: str,
        cmd: list[str] | None = None,
        *,
        block_label: str = "",
        cwd: str | None = None,
        keep_open: bool = False,
        focus: bool = False,
        shell: str | None = None,
    ) -> dict[str, Any]:
        """Create a new labeled window in `self.session` (optionally running `cmd`)."""
        self.ensure_session()
        args = ["window", "new", "-s", self.session, window_label, "--json"]
        if not focus:
            args.append("--focus=false")
        if cwd:
            args.extend(["--cwd", cwd])
        if keep_open:
            args.append("--keep-open")
        if shell is not None:
            args.extend(["--shell", shell])
        if cmd:
            args.append("--")
            args.extend(cmd)

        p = self._run(args)
        data = _parse_first_json(p.stdout) or {}
        wid = str(data.get("window_id") or "")
        bids = list(data.get("block_ids") or [])
        bid = str(bids[0]) if bids else ""
        if bid and block_label:
            self.rename_block(bid, block_label)
        return {
            "window_id": wid,
            "block_id": bid,
            "created_window": True,
        }

    def split_pane(
        self,
        window_id: str,
        cmd: list[str],
        *,
        split: str = "right",
        ratio: int = 50,
        anchor_block_id: str | None = None,
        label: str = "",
        cwd: str | None = None,
        keep_open: bool = False,
        focus: bool = False,
        shell: str | None = None,
        wait: bool = False,
        wait_timeout: float | None = None,
    ) -> dict[str, Any]:
        """Split a pane inside `window_id` via `rex run --split=...`."""
        self.ensure_session()
        args = [
            "run",
            "-s",
            self.session,
            "-w",
            window_id,
            f"--split={split}",
            "--ratio",
            str(max(10, min(90, int(ratio)))),
            "--json",
        ]
        if anchor_block_id:
            args.extend(["-b", anchor_block_id])
        if label:
            args.extend(["--label", label])
        if cwd:
            args.extend(["--cwd", cwd])
        if keep_open:
            args.append("--keep-open")
        if not focus:
            args.append("--focus=false")
        if shell is not None:
            args.extend(["--shell", shell])
        if wait:
            args.append("--wait")
        args.append("--")
        args.extend(cmd)

        p = self._run(args, timeout=(wait_timeout if wait else 15.0), check=(not wait))
        data = _parse_first_json(p.stdout) or {}
        bids = list(data.get("block_ids") or [])
        bid = str(bids[0]) if bids else ""
        return {
            "window_id": window_id,
            "block_id": bid,
            "created_window": False,
            "returncode": p.returncode,
            "stderr": p.stderr.strip(),
        }

    def open_in_window(
        self,
        window_label: str,
        cmd: list[str],
        *,
        block_label: str = "",
        split: str = "below",
        ratio: int = 50,
        anchor_block_id: str | None = None,
        cwd: str | None = None,
        keep_open: bool = False,
        focus: bool = False,
        shell: str | None = None,
    ) -> dict[str, Any]:
        """Create window `window_label` if absent, otherwise split inside the existing window."""
        self.ensure_session()
        existing = self.find_window(window_label)
        if existing is None:
            return self.create_window(
                window_label,
                cmd=cmd,
                block_label=block_label,
                cwd=cwd,
                keep_open=keep_open,
                focus=focus,
                shell=shell,
            )
        wid = str(existing["window_id"])
        anchor = anchor_block_id or existing.get("focused_block_id")
        return self.split_pane(
            wid,
            cmd,
            split=split,
            ratio=ratio,
            anchor_block_id=anchor,
            label=block_label,
            cwd=cwd,
            keep_open=keep_open,
            focus=focus,
            shell=shell,
        )

    def run_blocking(
        self,
        window_label: str,
        cmd: list[str],
        *,
        block_label: str = "",
        split: str = "below",
        ratio: int = 50,
        anchor_block_id: str | None = None,
        cwd: str | None = None,
        keep_open_on_fail: bool = True,
        focus: bool = False,
        shell: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Run a command synchronously inside Rex (`--wait`).

        On exit 0: closes the ephemeral block (and window if created for this command).
        On non-zero exit: keeps the block open when `keep_open_on_fail=True`.
        """
        self.ensure_session()
        existing = self.find_window(window_label)
        if existing is not None:
            wid = str(existing["window_id"])
            anchor = anchor_block_id or existing.get("focused_block_id")
            res = self.split_pane(
                wid,
                cmd,
                split=split,
                ratio=ratio,
                anchor_block_id=anchor,
                label=block_label,
                cwd=cwd,
                keep_open=keep_open_on_fail,
                focus=focus,
                shell=shell,
                wait=True,
                wait_timeout=timeout,
            )
            created_win = False
        else:
            # Create the window via `rex run --wait` (then rename window to window_label)
            args = ["run", "-s", self.session, "--json", "--wait"]
            if block_label:
                args.extend(["--label", block_label])
            if cwd:
                args.extend(["--cwd", cwd])
            if keep_open_on_fail:
                args.append("--keep-open")
            if not focus:
                args.append("--focus=false")
            if shell is not None:
                args.extend(["--shell", shell])
            args.append("--")
            args.extend(cmd)
            p = self._run(args, timeout=timeout, check=False)
            data = _parse_first_json(p.stdout) or {}
            wid = str(data.get("window_id") or "")
            bids = list(data.get("block_ids") or [])
            bid = str(bids[0]) if bids else ""
            if wid and window_label:
                self._run(["window", "rename", "-s", self.session, wid, window_label], check=False)
            res = {
                "window_id": wid,
                "block_id": bid,
                "created_window": True,
                "returncode": p.returncode,
                "stderr": p.stderr.strip(),
            }
            created_win = True

        rc = int(res.get("returncode", 1))
        bid = str(res.get("block_id") or "")
        wid = str(res.get("window_id") or "")
        kept_open = False
        if rc == 0:
            self.close_ephemeral([bid] if bid else [], window_id=wid, created_window=created_win)
        elif keep_open_on_fail:
            kept_open = True
        else:
            self.close_ephemeral([bid] if bid else [], window_id=wid, created_window=created_win)

        res["kept_open"] = kept_open
        return res

    # ---- Capture & Teardown -------------------------------------------------

    def capture(
        self,
        block_id: str,
        *,
        fmt: str = "text",
        trim: bool = True,
        unwrap: bool = False,
    ) -> str:
        args = ["capture", "-s", self.session, "-b", block_id, f"--format={fmt}"]
        if trim:
            args.append("--trim")
        if unwrap:
            args.append("--unwrap")
        p = self._run(args, check=False)
        return p.stdout if p.returncode == 0 else ""

    def close_block(self, block_id: str) -> bool:
        if not block_id:
            return False
        p = self._run(["block", "close", "-s", self.session, block_id], check=False)
        return p.returncode == 0

    def close_window(self, window_id_or_label: str) -> bool:
        if not window_id_or_label or window_id_or_label in PROTECTED_WINDOWS:
            return False
        w = self.find_window(window_id_or_label)
        if w is not None and w.get("label") in PROTECTED_WINDOWS:
            return False
        p = self._run(["window", "close", "-s", self.session, window_id_or_label], check=False)
        return p.returncode == 0

    def close_ephemeral(
        self,
        block_ids: list[str],
        *,
        window_id: str | None = None,
        created_window: bool = False,
    ) -> None:
        """Close ephemeral blocks cleanly, and close `window_id` if we created it and nothing remains."""
        for bid in block_ids:
            if bid:
                self.close_block(bid)
        if created_window and window_id:
            # Give Rex a brief moment to remove closed blocks, then close window if empty
            rem = self.list_blocks(window_id=window_id)
            if not rem:
                self.close_window(window_id)

    # ---- Atomic 1-RPC Multi-Pane Grid Window Orchestration ------------------

    def resolve_session_id(self, first_window: str = "overview") -> str:
        """Resolve `session_id` via `rex api call session.list`, creating the session if needed."""
        p = self._run(["api", "call", "session.list"], check=False)
        if p.returncode == 0:
            data = _parse_first_json(p.stdout) or {}
            for s in data.get("sessions") or []:
                sid = str(s.get("session_id") or s.get("id") or "")
                if sid and (s.get("label") == self.session or sid == self.session):
                    return sid
        return self.ensure_session(first_window=first_window)

    def create_grid_window(
        self,
        window_label: str,
        rows: int,
        cols: int,
        header_cmd: list[str],
        pane_specs: list[tuple[str, list[str]]],
        *,
        header_label: str = "Sparkles Telemetry",
        header_ratio: float = 0.09,
        cwd: str | None = None,
        focus: bool = True,
    ) -> dict[str, Any]:
        """Create a balanced multi-pane grid window in a single atomic `session.new_window` RPC."""
        session_id = self.resolve_session_id()
        layout = build_grid_layout_tree(
            rows=rows,
            cols=cols,
            header_cmd=header_cmd,
            pane_specs=pane_specs,
            header_label=header_label,
            header_ratio=header_ratio,
            cwd=cwd,
        )
        req_payload = {
            "session_id": session_id,
            "window_label": window_label,
            "focus": bool(focus),
            "layout": layout,
        }
        p = self._run(["api", "call", "session.new_window", json.dumps(req_payload)])
        data = _parse_first_json(p.stdout) or {}
        wid = str(data.get("window_id") or "")
        block_ids = [str(b) for b in (data.get("block_ids") or [])]
        if not wid:
            raise RexError(f"session.new_window returned no window_id: {p.stdout[:300]}")
        return {
            "session_id": session_id,
            "window_id": wid,
            "block_ids": block_ids,
            "rows": rows,
            "cols": cols,
            "window_label": window_label,
        }

    def close_grid_window(
        self,
        window_id: str,
        *,
        session_id: str | None = None,
        return_to_overview: bool = True,
    ) -> bool:
        """Close an ephemeral grid window and optionally focus `overview`."""
        if not window_id or window_id in PROTECTED_WINDOWS:
            return False
        w = self.find_window(window_id)
        if w is not None and w.get("label") in PROTECTED_WINDOWS:
            return False
        closed = False
        if session_id:
            p = self._run(
                [
                    "api",
                    "call",
                    "session.close_window",
                    json.dumps({"session_id": session_id, "window_id": window_id}),
                ],
                check=False,
            )
            closed = p.returncode == 0
        if not closed:
            closed = self.close_window(window_id)
        if return_to_overview:
            self.focus_window("overview")
        return closed


# ---------------------------------------------------------------------------
# Atomic Multi-Pane Grid Layout Builder & Auto-Sizer
# ---------------------------------------------------------------------------

def select_grid_dimensions(concurrency: int, tier: str = "") -> tuple[int, int] | None:
    """Return balanced `(rows, cols)` grid dimensions for multi-session tiers, or `None` for c1 spotlight.

    - `c <= 1` (`1m c1`): `None` (use existing single-session native OpenCode spotlight TUI)
    - `2 <= c <= 4` (`256k c4` / quick `burst c4`): `(2, 2)` -> 4 panes + 1 header = 5 blocks
    - `5 <= c <= 8` (`128k c8`): `(2, 4)` -> 8 panes + 1 header = 9 blocks
    - `c > 8` (`burst c32` / `c16`): `(4, 4)` -> 16 panes + 1 header = 17 blocks
    """
    _ = tier
    if concurrency <= 1:
        return None
    if concurrency <= 4:
        return (2, 2)
    if concurrency <= 8:
        return (2, 4)
    return (4, 4)


def build_grid_layout_tree(
    rows: int,
    cols: int,
    header_cmd: list[str],
    pane_specs: list[tuple[str, list[str]]],
    *,
    header_label: str = "Sparkles Telemetry",
    header_ratio: float = 0.09,
    cwd: str | None = None,
) -> dict[str, Any]:
    """Build a recursive binary `split` tree for `rex api call session.new_window`.

    Places a full-width top telemetry bar (`direction="vertical"`, `ratio=0.09`) above a
    balanced `rows x cols` grid of `com.superlogical.terminal.shell` blocks with `shell="none"`.
    """
    if rows < 1 or cols < 1:
        raise ValueError(f"rows and cols must be >= 1, got ({rows}, {cols})")
    expected_panes = rows * cols
    if len(pane_specs) < expected_panes:
        raise ValueError(
            f"pane_specs length ({len(pane_specs)}) < rows*cols ({expected_panes})"
        )

    def _term_block(label: str, cmd: list[str]) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "shell": "none",
            "command": list(cmd),
        }
        if cwd:
            opts["cwd"] = cwd
        return {
            "block": {
                "flavor": "com.superlogical.terminal.shell",
                "label": label,
                "options": opts,
            }
        }

    def _split_list(nodes: list[dict[str, Any]], direction: str) -> dict[str, Any]:
        if len(nodes) == 1:
            return nodes[0]
        mid = len(nodes) // 2
        ratio = mid / len(nodes)
        return {
            "split": {
                "direction": direction,
                "ratio": ratio,
                "before": _split_list(nodes[:mid], direction),
                "after": _split_list(nodes[mid:], direction),
            }
        }

    row_nodes: list[dict[str, Any]] = []
    idx = 0
    for _r in range(rows):
        col_nodes: list[dict[str, Any]] = []
        for _c in range(cols):
            lbl, cmd = pane_specs[idx]
            col_nodes.append(_term_block(lbl, cmd))
            idx += 1
        row_nodes.append(_split_list(col_nodes, "horizontal"))

    grid_node = _split_list(row_nodes, "vertical")
    header_node = _term_block(header_label, header_cmd)
    return {
        "split": {
            "direction": "vertical",
            "ratio": float(header_ratio),
            "before": header_node,
            "after": grid_node,
        }
    }


def count_layout_blocks(layout: dict[str, Any]) -> int:
    """Recursively validate a Rex binary layout tree and return total leaf terminal blocks."""
    if "block" in layout:
        blk = layout["block"]
        if blk.get("flavor") != "com.superlogical.terminal.shell":
            raise ValueError(f"Unexpected block flavor: {blk.get('flavor')!r}")
        opts = blk.get("options") or {}
        if opts.get("shell") != "none":
            raise ValueError(f"Expected shell='none', got {opts.get('shell')!r}")
        if not isinstance(opts.get("command"), list) or not opts["command"]:
            raise ValueError(f"Block command must be non-empty list: {opts!r}")
        return 1
    if "split" in layout:
        sp = layout["split"]
        if sp.get("direction") not in ("horizontal", "vertical"):
            raise ValueError(f"Invalid split direction: {sp.get('direction')!r}")
        ratio = float(sp.get("ratio", 0.0))
        if not (0.0 < ratio < 1.0):
            raise ValueError(f"Split ratio out of (0,1): {ratio}")
        return count_layout_blocks(sp["before"]) + count_layout_blocks(sp["after"])
    raise ValueError(f"Layout node missing 'block' or 'split': {layout!r}")


# ---------------------------------------------------------------------------
# Resize-Safe Synchronized Grid Pane & Header Renderers (TUI_MODE=grid)
# ---------------------------------------------------------------------------

_ESC = "\x1b"
_RST = f"{_ESC}[0m"
_BOLD = f"{_ESC}[1m"
_ITAL = f"{_ESC}[3m"
_HIDE_CUR = f"{_ESC}[?25l"
_SHOW_CUR = f"{_ESC}[?25h"
_ALT_ON = f"{_ESC}[?1049h"
_ALT_OFF = f"{_ESC}[?1049l"
_CLR_HOME = f"{_ESC}[2J{_ESC}[H"
_ANSI_ESC_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _fg(r: int, g: int, b: int) -> str:
    return f"{_ESC}[38;2;{r};{g};{b}m"


def _bg(r: int, g: int, b: int) -> str:
    return f"{_ESC}[48;2;{r};{g};{b}m"


_C_TEXT = _fg(234, 238, 245)
_C_MUTED = _fg(122, 134, 154)
_C_THINK = _fg(168, 152, 198)
_C_GOLD = _fg(245, 194, 66)
_C_GREEN = _fg(74, 222, 128)
_C_CYAN = _fg(56, 189, 248)
_C_PURPLE = _fg(192, 132, 252)
_C_RED = _fg(248, 113, 113)
_C_AMBER = _fg(251, 191, 36)
_C_RULE = _fg(52, 60, 74)

GRID_STATE_PILLS: dict[str, str] = {
    "PENDING": f"{_bg(55, 62, 76)}{_fg(200, 208, 220)}{_BOLD} PENDING {_RST}",
    "PREFILL": f"{_bg(92, 64, 16)}{_fg(253, 224, 71)}{_BOLD} PREFILL {_RST}",
    "THINKING": f"{_bg(76, 54, 118)}{_fg(230, 204, 255)}{_BOLD} THINKING {_RST}",
    "STREAMING": f"{_bg(20, 83, 45)}{_fg(134, 239, 172)}{_BOLD} STREAMING {_RST}",
    "TOOL": f"{_bg(14, 72, 102)}{_fg(125, 211, 252)}{_BOLD} TOOL {_RST}",
    "UNITTEST": f"{_bg(113, 63, 18)}{_fg(254, 240, 138)}{_BOLD} UNITTEST {_RST}",
    "PASS": f"{_bg(22, 101, 52)}{_fg(187, 247, 208)}{_BOLD} PASS {_RST}",
    "FAIL": f"{_bg(127, 29, 29)}{_fg(254, 202, 202)}{_BOLD} FAIL {_RST}",
    "CANCELLED": f"{_bg(75, 55, 68)}{_fg(216, 180, 198)}{_BOLD} CANCELLED {_RST}",
    "DONE": f"{_bg(14, 72, 102)}{_fg(125, 211, 252)}{_BOLD} DONE {_RST}",
    "ERROR": f"{_bg(127, 29, 29)}{_fg(254, 202, 202)}{_BOLD} ERROR {_RST}",
}


def strip_ansi(text: str) -> str:
    return _ANSI_ESC_RE.sub("", text)


def clip_ansi(text: str, max_vis: int) -> str:
    """Truncate a single ANSI-colored line to at most `max_vis` visible columns."""
    if max_vis <= 0:
        return ""
    out: list[str] = []
    vis = 0
    i = 0
    n = len(text)
    had_ansi = False
    while i < n and vis < max_vis:
        if text[i] == "\x1b":
            m = _ANSI_ESC_RE.match(text, i)
            if m:
                out.append(m.group(0))
                had_ansi = True
                i = m.end()
                continue
        out.append(text[i])
        vis += 1
        i += 1
    if had_ansi:
        out.append(_RST)
    return "".join(out)


def wrap_grid_segments(segments: list[tuple[str, str]], width: int, max_lines: int) -> list[str]:
    """Word-boundary wrap `(kind, text)` segments to `width` and return the bottom `max_lines`."""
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
        chunk = chunk[:width]
        if kind == "think":
            out.append(f"{_C_THINK}{_ITAL}{chunk}{_RST}")
        elif kind == "label":
            out.append(f"{_C_PURPLE}{_BOLD}{chunk}{_RST}")
        elif kind == "tool":
            out.append(f"{_C_CYAN}{_BOLD}{chunk}{_RST}")
        elif kind == "test":
            out.append(f"{_C_GOLD}{chunk}{_RST}")
        elif kind == "err":
            out.append(f"{_C_RED}{chunk}{_RST}")
        else:
            out.append(f"{_C_TEXT}{chunk}{_RST}")
    return out


def _sparkline(vals: list[float], width: int) -> str:
    if width <= 0 or not vals:
        return ""
    blocks = "▁▂▃▄▅▆▇█"
    slice_v = vals[-width:]
    mx = max(slice_v) if max(slice_v) > 0 else 1.0
    return "".join(blocks[min(7, int((v / mx) * 7.99))] for v in slice_v)


def render_grid_pane_frame(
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
    tool_count: int,
    session_id: str,
    turn: str,
    segments: list[tuple[str, str]],
) -> str:
    """Render one synchronized cursor-addressed agent pane frame with pinned Row 1-2 header.

    Uses `usable_w = max(12, width - 1)` and explicit `\\x1b[{row};1H...\\x1b[K` lines wrapped in
    `\\x1b[?2026h` / `\\x1b[?2026l` so Row 1-2 never scroll off across terminal resizes (`80x24 -> 42x14`).
    """
    w = max(16, int(width))
    h = max(4, int(height))
    usable_w = max(12, w - 1)
    st = state or "PENDING"
    pill = GRID_STATE_PILLS.get(st, GRID_STATE_PILLS["PENDING"])

    tps_col = (
        _C_GREEN if st in ("STREAMING", "THINKING", "PASS")
        else (_C_RED if st in ("FAIL", "ERROR") else (_C_AMBER if st in ("PREFILL", "UNITTEST") else _C_CYAN))
    )
    ttft_s = f"{ttft_ms:.0f}ms" if ttft_ms is not None else "-"
    if usable_w >= 34:
        stat = f"{tps:5.1f} t/s · pk {peak_tps:5.1f}"
    else:
        stat = f"{tps:4.0f} t/s · tl:{tool_count}"
    pill_vis_len = len(st) + 2
    max_stat = max(4, usable_w - pill_vis_len - 1)
    stat = stat[:max_stat]
    pad1 = max(1, usable_w - pill_vis_len - len(stat))
    line1 = clip_ansi(f"{pill}{' ' * pad1}{tps_col}{_BOLD}{stat}{_RST}", usable_w)

    turn_s = f" {turn}" if turn else ""
    if usable_w >= 46:
        sess_short = (session_id or "idle")[:18]
        sub = f"{sess_short}{turn_s} · ttft {ttft_s} · tl:{tool_count} · {tokens} tok"
    elif usable_w >= 34:
        sess_short = (session_id or "idle")[:12]
        sub = f"{sess_short}{turn_s} · {ttft_s} · tl:{tool_count} · {tokens}t"
    else:
        sess_short = (session_id or "idle")[:8]
        sub = f"{sess_short}{turn_s} · tl:{tool_count} · {ttft_s}"
    line2 = f"{_C_MUTED}{sub[:usable_w]}{_RST}"

    if h >= 6:
        header_lines = [line1, line2, f"{_C_RULE}{'─' * usable_w}{_RST}"]
    elif h >= 5:
        header_lines = [line1, line2]
    else:
        header_lines = [line1, f"{_C_RULE}{'─' * usable_w}{_RST}"]

    body_rows = max(1, h - len(header_lines))
    body_lines = wrap_grid_segments(segments, usable_w, body_rows)
    while len(body_lines) < body_rows:
        body_lines.append("")

    frame_lines = header_lines + body_lines[:body_rows]
    buf = [f"{_ESC}[?2026h"]
    for r_i, ln in enumerate(frame_lines[:h], start=1):
        buf.append(f"{_ESC}[{r_i};1H{ln}{_ESC}[K")
    buf.append(f"{_ESC}[?2026l")
    return "".join(buf)


def render_grid_header_frame(
    *,
    width: int,
    height: int,
    meta: dict[str, Any],
    header_state: dict[str, Any],
    spark_samples: list[float],
) -> str:
    """Render the top 3-row synchronized telemetry bar for a `TUI_MODE=grid` wave."""
    w = max(48, int(width))
    h = max(3, int(height))
    usable_w = max(40, w - 1)

    tier = str(header_state.get("tier") or meta.get("tier") or "stress").upper()
    total_sess = int(header_state.get("sessions_total") or meta.get("concurrency") or 0)
    grid_panes = int(header_state.get("grid_slots") or len(meta.get("prompts") or []))
    model_lbl = str(meta.get("model_label") or meta.get("api_model") or "Qwen4-35B-A3B")
    live_agg = float(header_state.get("live_agg_tps") or 0.0)
    peak_agg = float(header_state.get("peak_agg_tps") or 0.0)
    total_tok = int(header_state.get("total_tokens") or 0)
    elapsed_s = float(header_state.get("elapsed_s") or 0.0)
    valid_tools = int(header_state.get("valid_tools") or 0)
    total_tools = int(header_state.get("total_tools") or 0)
    n_pass = int(header_state.get("passed") or 0)
    n_fail = int(header_state.get("failed") or 0)
    n_canc = int(header_state.get("cancelled") or 0)
    n_active = int(header_state.get("active") or 0)
    finished = bool(header_state.get("done"))

    kv_used = int(header_state.get("kv_pages_used") or 0)
    kv_total = int(header_state.get("kv_pages_total") or 0)
    kv_page_toks = max(1, int(header_state.get("kv_page_tokens") or 16))
    kv_str = ""
    if kv_total > 0:
        kv_pct = 100.0 * kv_used / kv_total
        free_toks = max(0, kv_total - kv_used) * kv_page_toks
        rem_128k = free_toks // 131072
        rem_256k = free_toks // 262144
        kv_str = f"KV {kv_used:,}/{kv_total:,} ({kv_pct:.0f}% · 128K:{rem_128k} 256K:{rem_256k})"

    df2 = int(header_state.get("df2_steps") or 0)
    mtp = int(header_state.get("mtp_steps") or 0)
    drafted = int(header_state.get("drafted_tokens") or 0)
    accepted = int(header_state.get("accepted_tokens") or 0)
    acc_pct = (100.0 * accepted / drafted) if drafted > 0 else 0.0
    phits = int(header_state.get("prefix_cache_hits") or 0)
    prot = int(header_state.get("protected_checkpoints") or 0)

    if finished:
        if n_fail == 0:
            badge = f"{_bg(22, 101, 52)}{_fg(187, 247, 208)}{_BOLD} PASS {n_pass}/{total_sess} {_RST}"
        else:
            badge = f"{_bg(127, 29, 29)}{_fg(254, 202, 202)}{_BOLD} FAIL {n_fail}/{total_sess} {_RST}"
    else:
        badge = f"{_bg(20, 83, 45)}{_fg(134, 239, 172)}{_BOLD} LIVE {n_active}/{total_sess} ({grid_panes}p) {_RST}"

    line1 = (
        f"{_bg(38, 44, 58)}{_C_GOLD}{_BOLD} SPARKLES {_RST} "
        f"{_C_CYAN}{_BOLD}{tier} c{total_sess}{_RST} · "
        f"{_C_TEXT}{model_lbl}{_RST}  "
        + (f"{_C_MUTED}{kv_str}{_RST}  " if kv_str else "")
        + badge
    )
    canc_seg = f" {_C_MUTED}CANC:{n_canc}{_RST}" if n_canc else ""
    line2 = (
        f"{_C_MUTED}AGG:{_RST} {_C_GREEN if not finished else _C_CYAN}{_BOLD}{live_agg:6.1f} tok/s{_RST}  "
        f"{_C_MUTED}PEAK:{_RST} {_C_GOLD}{_BOLD}{peak_agg:6.1f} tok/s{_RST}  "
        f"{_C_MUTED}TOK:{_RST} {_C_TEXT}{_BOLD}{total_tok:,}{_RST}  "
        f"{_C_MUTED}TIME:{_RST} {_C_TEXT}{elapsed_s:4.1f}s{_RST}  "
        f"{_C_MUTED}TOOLS:{_RST} {_C_CYAN}{valid_tools}/{total_tools}{_RST}  "
        f"{_C_GREEN}PASS:{n_pass}{_RST} {_C_RED if n_fail else _C_MUTED}FAIL:{n_fail}{_RST}{canc_seg}"
    )

    spec_s = (
        f"DF2:{df2} MTP1:{mtp} ({acc_pct:.0f}% acc)"
        if (df2 > 0 or mtp > 0 or drafted > 0)
        else "SPEC:0"
    )
    cache_s = f"2Q hits:{phits} prot:{prot}"
    st_counts = header_state.get("state_counts") or {}
    st_s = (
        f"PRE:{st_counts.get('PREFILL', 0)} "
        f"THK:{st_counts.get('THINKING', 0)} "
        f"STR:{st_counts.get('STREAMING', 0)} "
        f"TL:{st_counts.get('TOOL', 0)} "
        f"UT:{st_counts.get('UNITTEST', 0)}"
    )
    prefix3 = f"{_C_PURPLE}{spec_s}{_RST} · {_C_CYAN}{cache_s}{_RST} · {_C_MUTED}{st_s}{_RST}  "
    rem_w = max(8, min(36, usable_w - len(strip_ansi(prefix3))))
    line3 = prefix3 + f"{_C_GOLD}{_sparkline(spark_samples, rem_w)}{_RST}"

    lines = [clip_ansi(ln, usable_w) for ln in (line1, line2, line3)]
    buf = [f"{_ESC}[?2026h"]
    for r_i, ln in enumerate(lines[:h], start=1):
        buf.append(f"{_ESC}[{r_i};1H{ln}{_ESC}[K")
    buf.append(f"{_ESC}[?2026l")
    return "".join(buf)


def run_grid_pane_loop(run_dir: str, slot: int, ipc_dir: str = "") -> int:
    """Tail `<run_dir>/events.jsonl` for `slot` and render a resize-safe agent pane inside Rex."""
    ipc = ipc_dir or run_dir
    events_path = os.path.join(run_dir, "events.jsonl")
    stop_flag = os.path.join(ipc, "stop.flag")
    ready_flag = os.path.join(ipc, f"pane_{slot:02d}.ready")
    meta_path = os.path.join(run_dir, "meta.json")

    session_id = f"slot-{slot + 1:02d}"
    turn = ""
    state = "PENDING"
    tokens = 0
    think_tokens = 0
    ans_tokens = 0
    tool_count = 0
    tps = 0.0
    peak_tps = 0.0
    ttft_ms: float | None = None
    segments: list[tuple[str, str]] = []
    seg_chars = 0
    max_seg_chars = 5000
    saw_think_hdr = False
    saw_ans_hdr = False

    if os.path.isfile(meta_path):
        try:
            meta = json.loads(open(meta_path, "r", encoding="utf-8").read())
            prompts = meta.get("prompts") or []
            if 0 <= slot < len(prompts):
                session_id = str(prompts[slot][0])
        except Exception:
            pass

    def _push_seg(kind: str, text: str) -> None:
        nonlocal seg_chars
        if not text:
            return
        if segments and segments[-1][0] == kind:
            segments[-1] = (kind, segments[-1][1] + text)
        else:
            segments.append((kind, text))
        seg_chars += len(text)
        while seg_chars > max_seg_chars and len(segments) > 1:
            _, dropped = segments.pop(0)
            seg_chars -= len(dropped)

    def _apply_ev(ev: dict[str, Any]) -> bool:
        nonlocal session_id, turn, state, tokens, think_tokens, ans_tokens, tool_count
        nonlocal tps, peak_tps, ttft_ms, seg_chars, saw_think_hdr, saw_ans_hdr
        kind = ev.get("ev")
        changed = False
        if kind == "slot_bind":
            session_id = str(ev.get("session") or ev.get("title") or session_id)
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
            _push_seg("label", f"» {session_id}\n")
            changed = True
        elif kind == "state":
            if ev.get("session"):
                session_id = str(ev["session"])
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
                _push_seg(seg_k, f"\n{msg}\n")
            changed = True
        elif kind == "tool":
            state = str(ev.get("st") or "TOOL")
            tool_count = int(ev.get("tools", tool_count + 1))
            t_name = str(ev.get("tool") or "tool")
            t_args = str(ev.get("args") or "")
            _push_seg("tool", f"\n⚡ {t_name}({t_args})\n" if t_args else f"\n⚡ {t_name}()\n")
            changed = True
        elif kind == "tok":
            if ev.get("session"):
                session_id = str(ev["session"])
            if ev.get("turn") is not None:
                turn = str(ev["turn"])
            r_txt = ev.get("r") or ""
            c_txt = ev.get("c") or ""
            if r_txt:
                if not saw_think_hdr:
                    _push_seg("label", "◆ Reasoning\n")
                    saw_think_hdr = True
                _push_seg("think", r_txt)
            if c_txt:
                if not saw_ans_hdr:
                    if saw_think_hdr:
                        _push_seg("label", "\n\n▶ Response\n")
                    saw_ans_hdr = True
                _push_seg("ans", c_txt)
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
            changed = True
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
                _push_seg("test" if state == "PASS" else "err", f"\n{ev['msg']}\n")
            changed = True
        elif kind == "error":
            state = str(ev.get("st") or "ERROR")
            _push_seg("err", f"\n[ERROR] {ev.get('msg', '')}\n")
            changed = True
        return changed

    stop = False
    resized = [False]

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    def _on_winch(_signum: int, _frame: Any) -> None:
        resized[0] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGHUP, _on_sig)
    try:
        signal.signal(signal.SIGWINCH, _on_winch)
    except Exception:
        pass

    def _render() -> None:
        sz = shutil.get_terminal_size((42, 14))
        frame = render_grid_pane_frame(
            width=sz.columns,
            height=sz.lines,
            state=state,
            tps=tps,
            peak_tps=peak_tps,
            tokens=tokens,
            think_tokens=think_tokens,
            ans_tokens=ans_tokens,
            ttft_ms=ttft_ms,
            tool_count=tool_count,
            session_id=session_id,
            turn=turn,
            segments=segments,
        )
        sys.stdout.write(frame)
        sys.stdout.flush()

    sys.stdout.write(_ALT_ON + _HIDE_CUR + _CLR_HOME)
    sys.stdout.flush()

    try:
        os.makedirs(ipc, exist_ok=True)
        with open(ready_flag, "w", encoding="utf-8") as rf:
            rf.write("ready\n")
    except OSError:
        pass

    _render()
    last_sz = shutil.get_terminal_size((42, 14))
    last_render = time.monotonic()
    offset = 0
    partial_line = ""

    try:
        while not stop and not os.path.exists(stop_flag):
            dirty = False
            if os.path.isfile(events_path):
                try:
                    with open(events_path, "r", encoding="utf-8", errors="replace") as ef:
                        ef.seek(offset)
                        chunk = ef.read()
                        offset = ef.tell()
                    if chunk:
                        buf = partial_line + chunk
                        lines = buf.splitlines(keepends=True)
                        partial_line = ""
                        for raw_ln in lines:
                            if not raw_ln.endswith("\n"):
                                partial_line = raw_ln
                                break
                            s = raw_ln.strip()
                            if not s:
                                continue
                            try:
                                ev = json.loads(s)
                            except json.JSONDecodeError:
                                continue
                            if ev.get("slot") == slot:
                                if _apply_ev(ev):
                                    dirty = True
                except OSError:
                    pass

            cur_sz = shutil.get_terminal_size((42, 14))
            now = time.monotonic()
            if resized[0] or cur_sz != last_sz:
                resized[0] = False
                last_sz = cur_sz
                _render()
                last_render = now
            elif dirty and (now - last_render >= 0.033):
                _render()
                last_render = now
            elif dirty and state in ("PASS", "FAIL", "CANCELLED", "DONE", "ERROR"):
                _render()
                last_render = now
            time.sleep(0.025)
    finally:
        sys.stdout.write(_SHOW_CUR + _ALT_OFF)
        sys.stdout.flush()
    return 0


def run_grid_header_loop(run_dir: str, ipc_dir: str = "") -> int:
    """Render the top telemetry bar inside Rex from `<ipc_dir>/header_state.json`."""
    ipc = ipc_dir or run_dir
    meta_path = os.path.join(run_dir, "meta.json")
    state_path = os.path.join(ipc, "header_state.json")
    stop_flag = os.path.join(ipc, "stop.flag")
    ready_flag = os.path.join(ipc, "header.ready")

    meta: dict[str, Any] = {}
    if os.path.isfile(meta_path):
        try:
            meta = json.loads(open(meta_path, "r", encoding="utf-8").read())
        except Exception:
            pass

    stop = False
    resized = [False]

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    def _on_winch(_signum: int, _frame: Any) -> None:
        resized[0] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGHUP, _on_sig)
    try:
        signal.signal(signal.SIGWINCH, _on_winch)
    except Exception:
        pass

    sys.stdout.write(_ALT_ON + _HIDE_CUR + _CLR_HOME)
    sys.stdout.flush()

    try:
        os.makedirs(ipc, exist_ok=True)
        with open(ready_flag, "w", encoding="utf-8") as rf:
            rf.write("ready\n")
    except OSError:
        pass

    spark_samples: list[float] = []
    header_state: dict[str, Any] = {}
    last_spark_t = 0.0

    try:
        while not stop and not os.path.exists(stop_flag):
            if os.path.isfile(state_path):
                try:
                    header_state = json.loads(open(state_path, "r", encoding="utf-8").read())
                except Exception:
                    pass
            now = time.monotonic()
            if not header_state.get("done") and (now - last_spark_t >= 0.2):
                spark_samples.append(float(header_state.get("live_agg_tps") or 0.0))
                if len(spark_samples) > 120:
                    spark_samples = spark_samples[-120:]
                last_spark_t = now

            sz = shutil.get_terminal_size((180, 4))
            resized[0] = False
            frame = render_grid_header_frame(
                width=sz.columns,
                height=sz.lines,
                meta=meta,
                header_state=header_state,
                spark_samples=spark_samples,
            )
            sys.stdout.write(frame)
            sys.stdout.flush()
            time.sleep(0.07)
    finally:
        sys.stdout.write(_SHOW_CUR + _ALT_OFF)
        sys.stdout.flush()
    return 0


# ---------------------------------------------------------------------------
# State-file Persistence (launch.sh <-> cleanup.sh)
# ---------------------------------------------------------------------------

def save_rex_state(state_dir: str, payload: dict[str, Any]) -> str:
    path = os.path.join(state_dir, "rex.json")
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
        f.flush()
    os.replace(tmp, path)
    return path


def load_rex_state(state_dir: str) -> dict[str, Any] | None:
    path = os.path.join(state_dir, "rex.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def cleanup_rex_state(
    state_dir: str,
    *,
    failed: bool = False,
    keep_open_on_fail: bool | None = None,
) -> bool:
    """Close tracked Rex panes for `state_dir`.

    Always closes the `/health` watcher pane. Closes the server pane (and window if created by us)
    unless `failed` is True and `keep_open_on_fail` is enabled.
    """
    st = load_rex_state(state_dir)
    if not st:
        return False
    session = str(st.get("session") or DEFAULT_SESSION)
    if not rex_available():
        return False
    orch = RexOrchestrator(session=session)
    keep_fail = bool(st.get("keep_open_on_fail", True)) if keep_open_on_fail is None else keep_open_on_fail

    health_bid = str(st.get("health_block_id") or "")
    server_bid = str(st.get("server_block_id") or "")
    wid = str(st.get("window_id") or "")
    created_win = bool(st.get("created_window", False))

    if health_bid:
        orch.close_block(health_bid)

    if failed and keep_fail:
        if server_bid:
            print(
                f"[rex_orch] Preserved server pane {server_bid} in Rex session '{session}' for failure inspection "
                f"(attach via: rex attach {session})",
                file=sys.stderr,
            )
        return True

    to_close = [b for b in (server_bid, *(st.get("extra_block_ids") or [])) if b]
    orch.close_ephemeral(to_close, window_id=wid or None, created_window=created_win)
    return True


# ---------------------------------------------------------------------------
# Live `/health` + NVIDIA DGX Spark GB10 GPU & Unified RAM Telemetry Watcher
# ---------------------------------------------------------------------------

def _read_meminfo_gib() -> tuple[float, float, float]:
    """Return `(used_gib, total_gib, used_pct)` from `/proc/meminfo` (accurate on GB10 UMA)."""
    total_kb = 0
    avail_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb and avail_kb:
                    break
    except OSError:
        return 0.0, 0.0, 0.0
    if total_kb <= 0:
        return 0.0, 0.0, 0.0
    used_kb = max(0, total_kb - avail_kb)
    total_gib = total_kb / (1024.0 * 1024.0)
    used_gib = used_kb / (1024.0 * 1024.0)
    pct = 100.0 * used_kb / total_kb
    return used_gib, total_gib, pct


def _read_gpu_stats() -> dict[str, Any]:
    """Query `nvidia-smi` for GB10 GPU utilization, temperature, graphics clock, and power."""
    out: dict[str, Any] = {
        "name": "GPU",
        "util_pct": None,
        "temp_c": None,
        "clock_mhz": None,
        "power_w": None,
    }
    smi = shutil.which("nvidia-smi")
    if not smi:
        return out
    try:
        p = subprocess.run(
            [
                smi,
                "--query-gpu=name,utilization.gpu,temperature.gpu,clocks.gr,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        if p.returncode != 0 or not p.stdout.strip():
            return out
        parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
        if len(parts) >= 5:
            out["name"] = parts[0]
            out["util_pct"] = _parse_float_opt(parts[1])
            out["temp_c"] = _parse_float_opt(parts[2])
            out["clock_mhz"] = _parse_float_opt(parts[3])
            out["power_w"] = _parse_float_opt(parts[4])
    except Exception:
        pass
    return out


def _parse_float_opt(s: str) -> float | None:
    try:
        v = float(s)
        return v
    except Exception:
        return None


def _read_proc_info(state_dir: str | None, pid: int = 0) -> dict[str, Any] | None:
    if pid <= 0 and state_dir:
        try:
            raw = open(os.path.join(state_dir, "server.pid"), "r", encoding="utf-8").read().strip()
            if raw.isdigit():
                pid = int(raw)
        except OSError:
            pass
    if pid <= 0 or not os.path.isdir(f"/proc/{pid}"):
        return None
    rss_mb = 0.0
    fd_count = -1
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        rss_mb = int(parts[1]) / 1024.0
                    break
    except OSError:
        pass
    try:
        fd_count = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        pass
    return {"pid": pid, "rss_mb": rss_mb, "fd_count": fd_count}


def _fetch_health(url: str, timeout: float = 2.0) -> dict[str, Any] | None:
    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=timeout) as resp:
            if resp.status == 200:
                obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                return obj if isinstance(obj, dict) else None
    except Exception:
        return None
    return None


def _bar(used: float, total: float, width: int = 20) -> str:
    if total <= 0:
        return "[" + ("-" * width) + "]"
    frac = max(0.0, min(1.0, used / total))
    filled = int(round(frac * width))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"


def compute_kv_headroom_metrics(health: dict[str, Any]) -> dict[str, Any]:
    """Compute live KV page utilization and remaining per-tier (128K/256K/1M) concurrent headroom."""
    kv_u = max(0, int(health.get("kv_pages_used") or 0))
    kv_t = max(0, int(health.get("kv_pages_total") or 0))
    kv_free = max(0, kv_t - kv_u)
    page_toks = max(1, int(health.get("kv_page_tokens") or 16))
    used_pct = (100.0 * kv_u / kv_t) if kv_t > 0 else 0.0
    free_toks = kv_free * page_toks
    total_toks = kv_t * page_toks
    return {
        "kv_pages_used": kv_u,
        "kv_pages_total": kv_t,
        "kv_pages_free": kv_free,
        "kv_page_tokens": page_toks,
        "kv_used_pct": used_pct,
        "free_tokens": free_toks,
        "total_tokens": total_toks,
        "rem_128k": int(free_toks // 131072),
        "rem_256k": int(free_toks // 262144),
        "rem_1m": int(free_toks // 1048576),
        "rem_128k_f": free_toks / 131072.0,
        "rem_256k_f": free_toks / 262144.0,
        "rem_1m_f": free_toks / 1048576.0,
    }


def _format_spec_tier_breakdown(
    health: dict[str, Any],
    prev_health: dict[str, Any] | None = None,
    dt_s: float = 0.0,
) -> str:
    """Format `DF2: <steps> (<acc>%) | MTP1: <steps> (<acc>%)` plus draft/accept totals and live rate."""
    df_steps = int(health.get("spec_dflash2_steps") or 0)
    mtp_steps = int(health.get("spec_batch_mtp_steps") or 0)
    s_acc = int(health.get("spec_accepted_tokens") or 0)
    s_drf = int(health.get("spec_drafted_tokens") or 0)
    tot_steps = df_steps + mtp_steps
    acc_rate = (100.0 * s_acc / s_drf) if s_drf > 0 else 0.0
    avg_acc = (s_acc / tot_steps) if tot_steps > 0 else 0.0

    # Use exact per-tier draft/accept counters when exposed by /health; otherwise attribute cleanly.
    df_drf_opt = health.get("spec_dflash2_drafted_tokens")
    df_acc_opt = health.get("spec_dflash2_accepted_tokens")
    mtp_drf_opt = health.get("spec_batch_mtp_drafted_tokens")
    mtp_acc_opt = health.get("spec_batch_mtp_accepted_tokens")

    if df_drf_opt is not None and df_acc_opt is not None:
        df_drf = int(df_drf_opt or 0)
        df_acc = int(df_acc_opt or 0)
        df_pct = f"{(100.0 * df_acc / df_drf):.1f}%" if df_drf > 0 else "0.0%"
    elif df_steps > 0 and mtp_steps == 0:
        df_pct = f"{acc_rate:.1f}%"
    elif df_steps > 0 and mtp_steps > 0:
        df_pct = f"~{acc_rate:.1f}%"
    else:
        df_pct = "0.0%"

    if mtp_drf_opt is not None and mtp_acc_opt is not None:
        mtp_drf = int(mtp_drf_opt or 0)
        mtp_acc = int(mtp_acc_opt or 0)
        mtp_pct = f"{(100.0 * mtp_acc / mtp_drf):.1f}%" if mtp_drf > 0 else "0.0%"
    elif mtp_steps > 0 and df_steps == 0:
        mtp_pct = f"{acc_rate:.1f}%"
    elif df_steps > 0 and mtp_steps > 0:
        mtp_pct = f"~{acc_rate:.1f}%"
    else:
        mtp_pct = "0.0%"

    rate_str = ""
    if prev_health is not None and dt_s > 0.1:
        d_acc = s_acc - int(prev_health.get("spec_accepted_tokens") or 0)
        if d_acc > 0:
            rate_str = f" · +{d_acc / dt_s:.0f} acc/s"

    return (
        f"DF2: {df_steps:,} ({df_pct}) | MTP1: {mtp_steps:,} ({mtp_pct}) · "
        f"acc={s_acc:,}/{s_drf:,} ({acc_rate:.1f}%, {avg_acc:.2f}/step{rate_str})"
    )


def render_health_frame(
    url: str,
    health: dict[str, Any] | None,
    gpu: dict[str, Any],
    mem_gib: tuple[float, float, float],
    proc: dict[str, Any] | None,
    *,
    title: str = "SPARKLES LIVE TELEMETRY",
    uptime_s: float = 0.0,
    prev_health: dict[str, Any] | None = None,
    dt_s: float = 0.0,
) -> str:
    """Format a concise, flicker-free ANSI telemetry frame (zero per-token spam)."""
    now_str = datetime.datetime.now().strftime("%H:%M:%S")
    C_RST = "\x1b[0m"
    C_BOLD = "\x1b[1m"
    C_CYAN = "\x1b[36m"
    C_GREEN = "\x1b[32m"
    C_YELLOW = "\x1b[33m"
    C_RED = "\x1b[31m"
    C_DIM = "\x1b[2m"

    lines: list[str] = []
    lines.append(
        f"{C_BOLD}{C_CYAN}━━ {title} ━━{C_RST}  {C_DIM}{now_str} · up {int(uptime_s)}s{C_RST}"
    )
    lines.append(f"  Target : {url}")

    if health is None:
        lines.append(f"  Status : {C_YELLOW}WAITING / OFFLINE{C_RST} (polling /health...)")
    else:
        model = str(health.get("model") or "unknown")
        kv_nvfp4 = bool(health.get("kv_nvfp4"))
        kv_fp8 = bool(health.get("kv_fp8"))
        gdn_bf16 = bool(health.get("gdn_state_bf16"))
        has_df2 = bool(health.get("dflash2"))
        has_df2_nvfp4 = bool(health.get("dflash2_nvfp4"))
        has_bdf2 = bool(health.get("batch_dflash2"))
        bdf2_cap = int(health.get("batch_dflash2_cap") or (1 if has_df2 else 0))
        has_mtp = bool(health.get("batch_mtp"))
        mtp_cap = int(health.get("batch_mtp_cap") or 0)

        kv_badge = (
            f"{C_CYAN}[kv_nvfp4]{C_RST}"
            if kv_nvfp4
            else (f"{C_GREEN}[kv_fp8]{C_RST}" if kv_fp8 else f"{C_DIM}[kv_bf16]{C_RST}")
        )
        gdn_badge = (
            f"{C_GREEN}[gdn_state_bf16]{C_RST}" if gdn_bf16 else f"{C_DIM}[gdn_fp32]{C_RST}"
        )
        if has_df2:
            df_tag = "DF2:NVFP4" if has_df2_nvfp4 else "DF2"
            df_cap_s = f":c{bdf2_cap}" if (has_bdf2 and bdf2_cap > 0) else ":ON"
            df_badge = f"{C_GREEN}[{df_tag}{df_cap_s}]{C_RST}"
        else:
            df_badge = f"{C_DIM}[DF2:OFF]{C_RST}"
        if has_mtp:
            mtp_cap_s = f":c{mtp_cap}" if mtp_cap > 0 else ":ON"
            mtp_badge = f"{C_GREEN}[MTP1{mtp_cap_s}]{C_RST}"
        else:
            mtp_badge = f"{C_DIM}[MTP1:OFF]{C_RST}"

        max_b = int(health.get("max_batch") or 0)
        max_c = int(health.get("max_ctx") or 0)
        gpu_alloc_gb = float(health.get("gpu_allocated_gb") or 0.0)
        lines.append(
            f"  Status : {C_GREEN}OK{C_RST} · {C_BOLD}{model}{C_RST} · max_b={max_b} · ctx={max_c:,}"
        )
        lines.append(
            f"  Badges : {kv_badge} {gdn_badge} {df_badge} {mtp_badge}"
        )
        kv_m = compute_kv_headroom_metrics(health)
        lines.append(
            f"  Engine : page={kv_m['kv_page_tokens']}tok · gpu_alloc={gpu_alloc_gb:.2f} GB"
        )

        act = int(health.get("active_slots") or 0)
        dec = int(health.get("decoding_slots") or 0)
        pre = int(health.get("prefilling_slots") or 0)
        warm = int(health.get("idle_warm_slots") or 0)
        wait = int(health.get("waiting_requests") or 0)
        act_col = C_GREEN if act > 0 else C_DIM
        wait_col = C_YELLOW if wait > 0 else C_DIM
        lines.append(
            f"  Slots  : {act_col}active={act}/{max_b}{C_RST} "
            f"(dec={dec} pre={pre} warm={warm}) · {wait_col}waiting={wait}{C_RST}"
        )

        kv_u = kv_m["kv_pages_used"]
        kv_t = kv_m["kv_pages_total"]
        kv_pct = kv_m["kv_used_pct"]
        kv_col = C_RED if kv_pct >= 90.0 else (C_YELLOW if kv_pct >= 70.0 else C_CYAN)
        lines.append(
            f"  KV Pool: {kv_col}{_bar(kv_u, kv_t, 18)}{C_RST} {kv_u:,}/{kv_t:,} ({kv_pct:4.1f}%) · free={kv_m['kv_pages_free']:,}p"
        )
        lines.append(
            f"  Headrm : rem 128K={kv_m['rem_128k']} ({kv_m['rem_128k_f']:.1f}x) · "
            f"256K={kv_m['rem_256k']} ({kv_m['rem_256k_f']:.1f}x) · "
            f"1M={kv_m['rem_1m']} ({kv_m['rem_1m_f']:.1f}x)"
        )

        ckpts = int(health.get("prefix_checkpoints") or 0)
        prot = int(health.get("protected_prefix_checkpoints") or 0)
        prot_cap = int(health.get("protected_prefix_cap") or 0)
        if prot_cap <= 0:
            max_ckpts = int(health.get("max_prefix_checkpoints") or 0)
            prot_cap = max(1, max_ckpts // 2) if max_ckpts > 0 else ckpts
        phits = int(health.get("prefix_cache_hits") or 0)
        vhits = int(health.get("visible_cache_hits") or 0)
        ahits = int(health.get("slot_affinity_hits") or 0)
        chits = int(health.get("prefix_coalesce_hits") or 0)
        ctoks = int(health.get("total_cached_tokens") or 0)
        lines.append(
            f"  2Q Pref: prot={prot}/{prot_cap} (ckpts={ckpts}) · hits={phits:,} · {ctoks:,} tok"
        )
        lines.append(
            f"  Cache  : visible={vhits:,} · affinity={ahits:,} · coalesce={chits:,}"
        )

        spec_line = _format_spec_tier_breakdown(health, prev_health=prev_health, dt_s=dt_s)
        lines.append(f"  Spec   : {spec_line}")

    # Hardware line (GB10 GPU + Unified RAM)
    g_name = str(gpu.get("name") or "GPU")
    g_util = f"{gpu['util_pct']:.0f}%" if gpu.get("util_pct") is not None else "n/a"
    g_temp = f"{gpu['temp_c']:.0f}C" if gpu.get("temp_c") is not None else "n/a"
    g_clk = f"{gpu['clock_mhz']:.0f}MHz" if gpu.get("clock_mhz") is not None else "n/a"
    g_pwr = f"{gpu['power_w']:.1f}W" if gpu.get("power_w") is not None else "n/a"
    lines.append(
        f"  {g_name}: util={g_util} · temp={g_temp} · clk={g_clk} · pwr={g_pwr}"
    )

    used_gib, total_gib, mem_pct = mem_gib
    mem_col = C_RED if mem_pct >= 90.0 else (C_YELLOW if mem_pct >= 75.0 else C_GREEN)
    lines.append(
        f"  UMA RAM: {mem_col}{_bar(used_gib, total_gib, 18)}{C_RST} {used_gib:.1f}/{total_gib:.1f} GiB ({mem_pct:4.1f}%)"
    )

    if proc:
        lines.append(
            f"  Server : pid={proc['pid']} · RSS={proc['rss_mb']:.1f} MB · FDs={proc['fd_count']}"
        )

    return "\n".join(line + "\x1b[K" for line in lines)


def watch_health_loop(
    url: str,
    *,
    interval_s: float = 1.5,
    state_dir: str | None = None,
    pid: int = 0,
    title: str = "SPARKLES LIVE TELEMETRY",
    exit_on_down: bool = False,
) -> int:
    """Continuously render `/health` + GB10 GPU/RAM summary at 1-2s cadence."""
    interval_s = max(0.5, float(interval_s))
    stop = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    t0 = time.monotonic()
    prev_health: dict[str, Any] | None = None
    prev_t = t0
    saw_up = False
    down_streak = 0
    is_tty = sys.stdout.isatty()

    if is_tty:
        sys.stdout.write("\x1b[2J\x1b[H\x1b[?25l")
        sys.stdout.flush()

    try:
        while not stop:
            now = time.monotonic()
            h = _fetch_health(url, timeout=min(2.0, interval_s))
            if h is not None:
                saw_up = True
                down_streak = 0
            else:
                down_streak += 1

            gpu = _read_gpu_stats()
            mem = _read_meminfo_gib()
            proc = _read_proc_info(state_dir, pid=pid)

            frame = render_health_frame(
                url=url,
                health=h,
                gpu=gpu,
                mem_gib=mem,
                proc=proc,
                title=title,
                uptime_s=now - t0,
                prev_health=prev_health,
                dt_s=(now - prev_t),
            )
            if is_tty:
                sys.stdout.write("\x1b[H" + frame + "\n\x1b[J")
            else:
                sys.stdout.write(frame + "\n---\n")
            sys.stdout.flush()

            prev_health = h
            prev_t = now

            if exit_on_down and saw_up and down_streak >= 3:
                break

            # Sleep in small increments so SIGTERM exits promptly
            deadline = time.monotonic() + interval_s
            while not stop and time.monotonic() < deadline:
                time.sleep(min(0.2, max(0.01, deadline - time.monotonic())))
    finally:
        if is_tty:
            sys.stdout.write("\x1b[?25h")
            sys.stdout.flush()
    return 0


def follow_log_loop(path: str, *, stop_marker: str = "", poll_s: float = 0.15) -> int:
    """Tail a UTF-8 log file from byte 0 and exit cleanly on SIGTERM/SIGINT or `stop_marker`."""
    stop = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGHUP, _on_sig)

    # Wait briefly for file creation
    while not stop and not os.path.exists(path):
        time.sleep(poll_s)
    if stop:
        return 0

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while not stop:
            line = f.readline()
            if line:
                if stop_marker and stop_marker in line:
                    return 0
                sys.stdout.write(line)
                sys.stdout.flush()
            else:
                time.sleep(poll_s)
    return 0


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (verifies helpers, telemetry rendering, and Rex round-trip)
# ---------------------------------------------------------------------------

def run_selftest(session: str = DEFAULT_SESSION) -> int:
    print("[rex_orch self-test] Checking pure-CPU helpers & telemetry renderer...")
    # 1. JSON parser handles `--wait --json` mixed output
    assert _parse_first_json('{"window_id":"w1","block_ids":["b1"]}\nextra line') == {
        "window_id": "w1",
        "block_ids": ["b1"],
    }
    # 2. Meminfo & health frame rendering
    mem = _read_meminfo_gib()
    assert mem[1] > 0.0, f"Expected MemTotal > 0 GiB, got {mem}"
    fake_health = {
        "status": "ok",
        "model": "Qwen4-35B-A3B",
        "max_batch": 16,
        "max_ctx": 1048576,
        "kv_page_tokens": 16,
        "kv_nvfp4": True,
        "kv_fp8": False,
        "dflash2": True,
        "dflash2_nvfp4": True,
        "batch_dflash2": True,
        "batch_dflash2_cap": 4,
        "batch_mtp": True,
        "batch_mtp_cap": 16,
        "gdn_state_bf16": True,
        "active_slots": 4,
        "decoding_slots": 3,
        "prefilling_slots": 1,
        "idle_warm_slots": 2,
        "waiting_requests": 0,
        "kv_pages_used": 1024,
        "kv_pages_total": 90000,
        "prefix_checkpoints": 8,
        "protected_prefix_checkpoints": 5,
        "prefix_cache_hits": 42,
        "visible_cache_hits": 12,
        "slot_affinity_hits": 19,
        "prefix_coalesce_hits": 5,
        "total_cached_tokens": 24576,
        "spec_dflash2_steps": 120,
        "spec_batch_mtp_steps": 0,
        "spec_drafted_tokens": 960,
        "spec_accepted_tokens": 480,
        "gpu_allocated_gb": 46.5,
    }
    frame = render_health_frame(
        url="http://127.0.0.1:8000",
        health=fake_health,
        gpu={"name": "NVIDIA GB10", "util_pct": 87.0, "temp_c": 61.0, "clock_mhz": 2400.0, "power_w": 55.2},
        mem_gib=mem,
        proc={"pid": os.getpid(), "rss_mb": 123.4, "fd_count": 12},
        uptime_s=42.0,
    )
    for needle in (
        "Qwen4-35B-A3B",
        "[kv_nvfp4]",
        "[gdn_state_bf16]",
        "[DF2:NVFP4:c4]",
        "[MTP1:c16]",
        "active=4/16",
        "1,024/90,000",
        "rem 128K=10",
        "256K=5",
        "prot=5/8",
        "DF2: 120 (50.0%) | MTP1: 0 (0.0%)",
        "acc=480/960",
        "hits=42",
    ):
        assert needle in frame, f"Missing {needle!r} in rendered health frame:\n{frame}"

    # Verify per-tier speculative breakdown when both DF2 and MTP1 counters are active
    fake_mixed = dict(
        fake_health,
        protected_prefix_cap=16,
        spec_dflash2_steps=80,
        spec_batch_mtp_steps=40,
        spec_dflash2_drafted_tokens=640,
        spec_dflash2_accepted_tokens=400,
        spec_batch_mtp_drafted_tokens=160,
        spec_batch_mtp_accepted_tokens=120,
        spec_drafted_tokens=800,
        spec_accepted_tokens=520,
    )
    frame_mixed = render_health_frame(
        url="http://127.0.0.1:8000",
        health=fake_mixed,
        gpu={"name": "NVIDIA GB10", "util_pct": 92.0, "temp_c": 64.0, "clock_mhz": 2400.0, "power_w": 58.0},
        mem_gib=mem,
        proc=None,
        uptime_s=99.0,
    )
    for needle in ("prot=5/16", "DF2: 80 (62.5%) | MTP1: 40 (75.0%)", "acc=520/800"):
        assert needle in frame_mixed, f"Missing {needle!r} in mixed-tier rendered health frame:\n{frame_mixed}"

    # 2b. Verify grid auto-sizer & binary split-tree generation for 2x2 (5), 2x4 (9), 4x4 (17)
    assert select_grid_dimensions(1, tier="1m") is None, "1m c1 must keep spotlight TUI"
    assert select_grid_dimensions(4, tier="256k") == (2, 2)
    assert select_grid_dimensions(2, tier="256k") == (2, 2)
    assert select_grid_dimensions(8, tier="128k") == (2, 4)
    assert select_grid_dimensions(6, tier="128k") == (2, 4)
    assert select_grid_dimensions(32, tier="burst") == (4, 4)
    assert select_grid_dimensions(16, tier="burst") == (4, 4)

    for rows, cols, expected_blocks in ((2, 2, 5), (2, 4, 9), (4, 4, 17)):
        panes = [(f"#{i + 1:02d} sess-{i:02d}", ["python3", "worker.py", str(i)]) for i in range(rows * cols)]
        tree = build_grid_layout_tree(
            rows=rows,
            cols=cols,
            header_cmd=["python3", "header.py"],
            pane_specs=panes,
            header_label="Sparkles Telemetry",
            header_ratio=0.09,
        )
        # Validate JSON round-trip & recursive structure
        roundtripped = json.loads(json.dumps(tree))
        assert roundtripped["split"]["direction"] == "vertical"
        assert abs(roundtripped["split"]["ratio"] - 0.09) < 1e-6
        assert roundtripped["split"]["before"]["block"]["flavor"] == "com.superlogical.terminal.shell"
        assert roundtripped["split"]["before"]["block"]["options"]["shell"] == "none"
        blk_count = count_layout_blocks(roundtripped)
        assert blk_count == expected_blocks, f"{rows}x{cols} expected {expected_blocks} blocks, got {blk_count}"
    print("[rex_orch self-test] Binary split-tree builder (2x2=5, 2x4=9, 4x4=17) & auto-sizer: PASS")

    # 2c. Verify resize-safe cursor-addressed grid pane & header renderers across 80x24 -> 42x14
    sample_segs = [
        ("label", "◆ Reasoning\n"),
        ("think", "Analyzing rate limiter token refill math with a superlongidentifierwithoutspaces_0123456789abcdef\n"),
        ("tool", "⚡ read(src/ratelimit.py)\n"),
        ("ans", "Applied fix and ran unit tests successfully across all edge cases."),
    ]
    for w_test, h_test in ((80, 24), (42, 14), (28, 8)):
        usable_w = max(12, w_test - 1)
        p_frame = render_grid_pane_frame(
            width=w_test,
            height=h_test,
            state="STREAMING",
            tps=142.5,
            peak_tps=168.0,
            tokens=384,
            think_tokens=120,
            ans_tokens=264,
            ttft_ms=85.0,
            tool_count=3,
            session_id="burst_07_ratelimit",
            turn="T1",
            segments=sample_segs,
        )
        assert p_frame.startswith("\x1b[?2026h") and p_frame.endswith("\x1b[?2026l")
        assert "\x1b[1;1H" in p_frame and "\x1b[2;1H" in p_frame
        row_matches = re.findall(r"\x1b\[(\d+);1H(.*?)\x1b\[K", p_frame, flags=re.DOTALL)
        assert len(row_matches) == h_test, f"Expected {h_test} cursor rows, got {len(row_matches)}"
        assert [int(r) for r, _ in row_matches] == list(range(1, h_test + 1))
        row1_vis = strip_ansi(row_matches[0][1])
        row2_vis = strip_ansi(row_matches[1][1])
        assert "STREAMING" in row1_vis, f"Row 1 missing state pill at {w_test}x{h_test}: {row1_vis!r}"
        assert "tl:3" in row2_vis, f"Row 2 missing tool count at {w_test}x{h_test}: {row2_vis!r}"
        for r_idx, r_body in row_matches:
            vis_len = len(strip_ansi(r_body))
            assert vis_len <= usable_w, (
                f"Row {r_idx} overflowed usable_w={usable_w} at {w_test}x{h_test}: len={vis_len} ({strip_ansi(r_body)!r})"
            )

    hdr_frame = render_grid_header_frame(
        width=120,
        height=4,
        meta={"tier": "burst", "concurrency": 32, "model_label": "Qwen4-35B-A3B", "prompts": [["a", "b"]] * 16},
        header_state={
            "tier": "burst",
            "sessions_total": 32,
            "grid_slots": 16,
            "live_agg_tps": 1420.5,
            "peak_agg_tps": 1610.2,
            "total_tokens": 12480,
            "elapsed_s": 8.7,
            "valid_tools": 44,
            "total_tools": 44,
            "passed": 18,
            "failed": 0,
            "active": 14,
            "kv_pages_used": 4096,
            "kv_pages_total": 90000,
            "kv_page_tokens": 16,
            "df2_steps": 10,
            "mtp_steps": 120,
            "drafted_tokens": 900,
            "accepted_tokens": 630,
            "prefix_cache_hits": 29,
            "protected_checkpoints": 6,
            "state_counts": {"PREFILL": 2, "THINKING": 4, "STREAMING": 6, "TOOL": 2, "UNITTEST": 0},
        },
        spark_samples=[400.0, 900.0, 1420.5, 1610.2],
    )
    assert hdr_frame.startswith("\x1b[?2026h") and hdr_frame.endswith("\x1b[?2026l")
    hdr_plain = strip_ansi(hdr_frame)
    for needle in ("BURST c32", "1420.5 tok/s", "1610.2 tok/s", "TOOLS: 44/44", "PASS:18", "DF2:10 MTP1:120 (70% acc)", "2Q hits:29"):
        assert needle in hdr_plain, f"Missing {needle!r} in grid header frame:\n{hdr_plain}"
    print("[rex_orch self-test] Resize-safe synchronized grid pane (80x24 -> 42x14 -> 28x8) & header renderers: PASS")

    # 3. Live Rex round-trip (non-destructive ephemeral window in `sparkles`, zero GPU!)
    if rex_available():
        orch = RexOrchestrator(session=session)
        sid = orch.ensure_session()
        assert sid, "ensure_session returned empty session_id"
        win_label = f"selftest-{os.getpid()}"
        res = orch.open_in_window(
            win_label,
            ["bash", "-lc", "echo REX_ORCH_SELFTEST_OK; sleep 20"],
            block_label="st-left",
            keep_open=False,
            focus=False,
        )
        wid = res["window_id"]
        bid1 = res["block_id"]
        assert wid and bid1, f"Failed to open test window: {res}"
        try:
            sp = orch.split_pane(
                wid,
                ["bash", "-lc", "echo REX_ORCH_SPLIT_OK; sleep 20"],
                split="right",
                ratio=45,
                anchor_block_id=bid1,
                label="st-right",
                focus=False,
            )
            bid2 = sp["block_id"]
            assert bid2, f"Failed to split pane: {sp}"
            time.sleep(0.6)
            cap1 = orch.capture(bid1)
            cap2 = orch.capture(bid2)
            assert "REX_ORCH_SELFTEST_OK" in cap1, f"Unexpected capture 1: {cap1!r}"
            assert "REX_ORCH_SPLIT_OK" in cap2, f"Unexpected capture 2: {cap2!r}"

            # Also verify blocking `--wait` closes on rc=0
            b_ok = orch.run_blocking(
                win_label,
                ["bash", "-lc", "exit 0"],
                block_label="st-wait-ok",
                anchor_block_id=bid2,
                keep_open_on_fail=True,
                focus=False,
                timeout=10.0,
            )
            assert b_ok["returncode"] == 0 and not b_ok["kept_open"], f"Unexpected run_blocking: {b_ok}"
        finally:
            orch.close_window(wid)
        # Confirm window is gone and `overview` remains untouched
        assert orch.find_window(win_label) is None, f"Test window {win_label} leaked!"

        # 3b. Atomic 1-RPC 2x2 grid window round-trip (5 blocks, zero GPU, non-focused)
        g_win_label = f"selftest-grid-{os.getpid()}"
        g_panes = [(f"#{i + 1:02d} st", ["sleep", "15"]) for i in range(4)]
        g_res = orch.create_grid_window(
            window_label=g_win_label,
            rows=2,
            cols=2,
            header_cmd=["sleep", "15"],
            pane_specs=g_panes,
            header_label="st-hdr",
            focus=False,
        )
        try:
            assert g_res["window_id"] and len(g_res["block_ids"]) == 5, f"Unexpected 2x2 grid RPC result: {g_res}"
        finally:
            orch.close_grid_window(g_res["window_id"], session_id=g_res["session_id"], return_to_overview=False)
        assert orch.find_window(g_win_label) is None, f"Grid test window {g_win_label} leaked!"
        print(f"[rex_orch self-test] Live Rex round-trip + atomic 2x2 grid RPC in '{session}' PASS (0 leaked windows)")
    else:
        print("[rex_orch self-test] rex not available; skipped live round-trip")

    print("[rex_orch self-test] ALL CHECKS PASSED!")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint (used by launch.sh, cleanup.sh, Makefile, and ad-hoc runs)
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rex session orchestrator & live telemetry helper for Sparkles")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU & live Rex self-test and exit")
    ap.add_argument("--session", default=DEFAULT_SESSION, help=f"Rex session name (default: {DEFAULT_SESSION})")
    sub = ap.add_subparsers(dest="subcmd")

    p_ens = sub.add_parser("ensure", help="Ensure Rex session exists")
    p_ens.add_argument("--session", default=DEFAULT_SESSION)
    p_ens.add_argument("--window", default="overview")

    p_wh = sub.add_parser("watch-health", help="Live /health + GPU/RAM ANSI status dashboard")
    p_wh.add_argument("--url", required=True)
    p_wh.add_argument("--interval", type=float, default=1.5)
    p_wh.add_argument("--state-dir", default="")
    p_wh.add_argument("--pid", type=int, default=0)
    p_wh.add_argument("--title", default="SPARKLES LIVE TELEMETRY")
    p_wh.add_argument("--exit-on-down", action="store_true")

    p_open = sub.add_parser("open", help="Open a command in a labeled window (create or split) and print JSON")
    p_open.add_argument("--session", default=DEFAULT_SESSION)
    p_open.add_argument("--window", required=True)
    p_open.add_argument("--label", default="")
    p_open.add_argument("--split", default="right", choices=["right", "left", "above", "below"])
    p_open.add_argument("--ratio", type=int, default=50)
    p_open.add_argument("--anchor", default="")
    p_open.add_argument("--cwd", default="")
    p_open.add_argument("--keep-open", action="store_true")
    p_open.add_argument("--focus", action="store_true")
    p_open.add_argument("--shell", default=None)
    p_open.add_argument("cmd", nargs=argparse.REMAINDER)

    p_run = sub.add_parser("run", help="Run a blocking command in Rex (--wait) with cleanup on success")
    p_run.add_argument("--session", default=DEFAULT_SESSION)
    p_run.add_argument("--window", required=True)
    p_run.add_argument("--label", default="")
    p_run.add_argument("--split", default="below", choices=["right", "left", "above", "below"])
    p_run.add_argument("--ratio", type=int, default=50)
    p_run.add_argument("--cwd", default="")
    p_run.add_argument("--keep-open-on-fail", action="store_true", default=True)
    p_run.add_argument("--no-keep-open-on-fail", dest="keep_open_on_fail", action="store_false")
    p_run.add_argument("--focus", action="store_true")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)

    p_cap = sub.add_parser("capture", help="Capture terminal text from a Rex block")
    p_cap.add_argument("--session", default=DEFAULT_SESSION)
    p_cap.add_argument("--block", required=True)
    p_cap.add_argument("--format", default="text", choices=["text", "html", "vt"])

    p_close = sub.add_parser("close-state", help="Close Rex panes tracked in <state_dir>/rex.json")
    p_close.add_argument("--state-dir", required=True)
    p_close.add_argument("--failed", action="store_true")
    p_close.add_argument("--keep-open-on-fail", action="store_true", default=None)
    p_close.add_argument("--force-close", action="store_true")

    p_fol = sub.add_parser("follow-log", help="Stream a progress log file and exit cleanly on stop marker")
    p_fol.add_argument("--file", required=True)
    p_fol.add_argument("--stop-marker", default="")
    p_fol.add_argument("--poll-s", type=float, default=0.15)

    p_gh = sub.add_parser("grid-header", help="Render top telemetry bar for TUI_MODE=grid")
    p_gh.add_argument("--run-dir", required=True)
    p_gh.add_argument("--ipc-dir", default="")

    p_gp = sub.add_parser("grid-pane", help="Render live agent pane for TUI_MODE=grid")
    p_gp.add_argument("--run-dir", required=True)
    p_gp.add_argument("--slot", type=int, required=True)
    p_gp.add_argument("--ipc-dir", default="")

    args = ap.parse_args(argv)
    if args.self_test:
        return run_selftest(session=args.session)

    if args.subcmd == "ensure":
        orch = RexOrchestrator(session=args.session)
        sid = orch.ensure_session(first_window=args.window)
        print(json.dumps({"session": args.session, "session_id": sid}))
        return 0

    if args.subcmd == "watch-health":
        return watch_health_loop(
            url=args.url,
            interval_s=args.interval,
            state_dir=args.state_dir or None,
            pid=args.pid,
            title=args.title,
            exit_on_down=args.exit_on_down,
        )

    if args.subcmd == "open":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            ap.error("open requires a command after --")
        orch = RexOrchestrator(session=args.session)
        res = orch.open_in_window(
            args.window,
            cmd,
            block_label=args.label,
            split=args.split,
            ratio=args.ratio,
            anchor_block_id=args.anchor or None,
            cwd=args.cwd or None,
            keep_open=args.keep_open,
            focus=args.focus,
            shell=args.shell,
        )
        print(json.dumps(res))
        return 0

    if args.subcmd == "run":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            ap.error("run requires a command after --")
        orch = RexOrchestrator(session=args.session)
        res = orch.run_blocking(
            args.window,
            cmd,
            block_label=args.label,
            split=args.split,
            ratio=args.ratio,
            cwd=args.cwd or None,
            keep_open_on_fail=args.keep_open_on_fail,
            focus=args.focus,
        )
        return int(res.get("returncode", 1))

    if args.subcmd == "capture":
        orch = RexOrchestrator(session=args.session)
        sys.stdout.write(orch.capture(args.block, fmt=args.format, trim=True))
        return 0

    if args.subcmd == "close-state":
        keep_arg = False if args.force_close else args.keep_open_on_fail
        cleanup_rex_state(args.state_dir, failed=args.failed, keep_open_on_fail=keep_arg)
        return 0

    if args.subcmd == "follow-log":
        return follow_log_loop(args.file, stop_marker=args.stop_marker, poll_s=args.poll_s)

    if args.subcmd == "grid-header":
        return run_grid_header_loop(args.run_dir, ipc_dir=args.ipc_dir)

    if args.subcmd == "grid-pane":
        return run_grid_pane_loop(args.run_dir, slot=args.slot, ipc_dir=args.ipc_dir)

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
