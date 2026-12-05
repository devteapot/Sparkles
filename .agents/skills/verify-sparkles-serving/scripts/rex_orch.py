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
        print(f"[rex_orch self-test] Live Rex round-trip in session '{session}' PASS (0 leaked windows/panes)")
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

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
