#!/usr/bin/env python3
"""Immutable Verification Oracle, Quality Evaluator & Autoresearch Benchmark Harness
for Qwen/Qwen4-35B-A3B on NVIDIA DGX Spark (GB10, sm_121a).

DO NOT MODIFY DURING AUTORESEARCH RUNS (analogous to Karpathy's prepare.py).

Supported Modes:
  1. --mode quality (alias: --mode accuracy)
     Evaluates candidate logits against bench/ref_logits/ (authoritative HF BF16 oracle)
     over the FULL 248,320-token vocabulary in FP64:
       - forward KL (mean, p95, p99, max)
       - delta NLL & PPL ratio = exp(mean(NLL_cand) - mean(NLL_ref))
       - top-1 agreement, top-1-in-ref-top-5, top-5 Jaccard
       - margin-bucketed top-1 disagreements (<0.05, 0.05-0.25, 0.25-1.0, >=1.0)
       - logit RMSE & cosine similarity, NaN/Inf check, 8-gram shingle looping check
     Uses load-once `--batch-cases` when supported by `build/qwen4_engine` (with clean
     fallback to per-prompt `--eval-positions --dump-logits` if the binary predates
     per-case `dump_logits` in `--batch-cases`), or evaluates pre-dumped `--logits-dir`.

  2. --mode bench
     Serialized via flock (/tmp/qwen4_gpu.lock), idle-GPU & AC-power checked, thermal/clock
     logged, unified-RAM watchdog enforced (default cap 112.0 GiB), loads `qwen4_engine`
     ONCE per leg via `--batch-cases` (1 warmup + >=6 warm decode samples over the fixed
     bench/prompts.json panel), optional interleaved A/B (`--compare-control` running
     ctl_a -> cand -> ctl_b), and appends one row to untracked `results.tsv`.

  3. --mode needle
     Long-context exact code retrieval across QSA sparse attention (qsa_boundary_2500,
     needle_8k_3codes, and optionally needle_32k_3codes), loaded ONCE via `--batch-cases`
     with `--max-ctx` sized for the largest target + headroom.

  4. --mode bench_prefill
     Prefill throughput sweep across requested context lengths (`--prefill-ctx-lens`),
     loaded ONCE per leg via `--batch-cases` (`prefill_only: true`) with `--max-ctx` sized
     once to cover the largest requested context length + headroom.

  Pass `--separate-boots` for legacy per-case cold-boot isolation, or `--self-test` for
  pure-CPU end-to-end verification using a temporary fake engine script.

Expected `build/qwen4_engine` CLI contract:
  Load-once batch mode (default):
    build/qwen4_engine \
      --model <path.q4gb10> [--ple-dir <hf_dir>] \
      --batch-cases <manifest.json> \
      [--max-ctx <N>] [--prefill-chunk <N>] \
      [--bench-json <summary.json>] [extra --engine-args]

  Single-case legacy mode (`--separate-boots` or per-prompt `--dump-logits`):
    build/qwen4_engine \
      --model <path.q4gb10> [--ple-dir <hf_dir>] \
      --token-ids-file <ids.txt> \
      --max-tokens <N> [--greedy] \
      [--eval-positions <p0,p1,...> --dump-logits <out.bin>] \
      [--dump-tokens <out.txt>] \
      [--bench-json <out.json>] [extra --engine-args]

  Engine may write metrics JSON to `--bench-json` OR emit stdout `key: value` lines:
    prefill_tokens: <int>
    prefill_ms: <float>
    decode_tokens: <int>
    decode_ms: <float>
    generated_token_ids: <id0 id1 ...>
"""
from __future__ import annotations

import argparse
import array
import fcntl
import glob
import heapq
import json
import math
import os
import random
import re
import shlex
import signal
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback for bare host Python
    np = None  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS = ROOT / "bench" / "prompts.json"
DEFAULT_REF_DIR = ROOT / "bench" / "ref_logits"
DEFAULT_LOCK = Path("/tmp/qwen4_gpu.lock")
DEFAULT_RESULTS_TSV = ROOT / "results.tsv"
DEFAULT_LEDGER = ROOT / "bench" / "ledger.jsonl"
WARMUP_CASE_NAME = "__warmup__"
DEFAULT_PREFILL_CTX_LENS = "512,2048,4096,8192"

# Measured Split-BW + 400-node CUDA Graph decode ceilings from bench/THEORY.md (tok/s, short ctx)
CEILINGS_NO_MTP = {"BF16": 37.20, "C": 80.72, "B": 100.34, "A": 117.71}
CEILINGS_MTP1_32K = {"BF16": 50.0, "C": 115.91, "B": 138.06, "A": 157.80}

# Quality admission targets from docs/quantization_research.md §4.5
QUALITY_GATES = {
    "BF16": {"max_kl": 0.0005, "max_dnll": 0.0005, "min_top1": 0.995},
    "C":    {"max_kl": 0.0050, "max_dnll": 0.0050, "min_top1": 0.980},
    "B":    {"max_kl": 0.0100, "max_dnll": 0.0100, "min_top1": 0.970},
    "A":    {"max_kl": 0.0300, "max_dnll": 0.0300, "min_top1": 0.950},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git_short_rev() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "nogit00"


def check_on_ac() -> bool:
    try:
        vals = [Path(p).read_text().strip() for p in glob.glob("/sys/class/power_supply/*/online")]
        return (not vals) or ("1" in vals)
    except Exception:
        return True


def query_gpu_telemetry() -> dict:
    """Query GB10 temperature, power, SM clock, throttle reason, and active compute apps."""
    info = {"temp_c": None, "power_w": None, "sm_mhz": None, "throttle": "unknown", "compute_apps": []}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.current.sm,clocks_event_reasons.active",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                info["temp_c"] = float(parts[0]) if parts[0] not in ("", "[N/A]") else None
                info["power_w"] = float(parts[1]) if parts[1] not in ("", "[N/A]") else None
                info["sm_mhz"] = float(parts[2]) if parts[2] not in ("", "[N/A]") else None
                info["throttle"] = parts[3]
    except Exception:
        pass
    try:
        r2 = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if r2.returncode == 0:
            for line in r2.stdout.strip().splitlines():
                if not line.strip():
                    continue
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 3:
                    pid = int(parts[0])
                    mem_mib = 0.0 if parts[2] in ("", "[N/A]") else float(parts[2])
                    info["compute_apps"].append({"pid": pid, "name": parts[1], "used_mib": mem_mib})
    except Exception:
        pass
    return info


def read_meminfo_gib() -> tuple[float, float]:
    """Return (MemTotal_GiB, MemAvailable_GiB)."""
    total_kb = avail_kb = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    return total_kb / (1024 * 1024), avail_kb / (1024 * 1024)


def process_tree_anon_rss_bytes(root_pid: int) -> int:
    """Sum RssAnon (anonymous RAM) for root_pid and its direct children."""
    pids = [root_pid]
    try:
        children_path = Path(f"/proc/{root_pid}/task/{root_pid}/children")
        if children_path.exists():
            pids.extend(int(x) for x in children_path.read_text().split() if x.isdigit())
    except Exception:
        pass
    total = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("RssAnon:") or line.startswith("VmRSS:"):
                    if line.startswith("RssAnon:"):
                        total += int(line.split()[1]) * 1024
                        break
        except Exception:
            continue
    return total


def gpu_used_bytes_for_pid(root_pid: int) -> int:
    """Query nvidia-smi compute app memory for root_pid (if reported on GB10)."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0:
            tot = 0
            for line in r.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == root_pid:
                    if parts[1] not in ("", "[N/A]"):
                        tot += int(float(parts[1]) * 1024 * 1024)
            return tot
    except Exception:
        pass
    return 0


class UnifiedMemWatchdog(threading.Thread):
    """Monitors unified memory on GB10 (host-wide used = Total - Available AND process anon+GPU)
    and terminates the subprocess group cleanly if the memory cap is breached."""

    def __init__(self, proc: subprocess.Popen, cap_gib: float = 112.0, min_avail_gib: float = 6.0, interval_s: float = 1.0):
        super().__init__(daemon=True)
        self.proc = proc
        self.cap_gib = cap_gib
        self.min_avail_gib = min_avail_gib
        self.interval_s = interval_s
        self.stop_ev = threading.Event()
        self.peak_sys_used_gib = 0.0
        self.peak_proc_gib = 0.0
        self.tripped = False
        self.trip_reason = ""

    def run(self) -> None:
        while not self.stop_ev.wait(self.interval_s):
            if self.proc.poll() is not None:
                break
            total_gib, avail_gib = read_meminfo_gib()
            sys_used_gib = max(0.0, total_gib - avail_gib)
            anon_b = process_tree_anon_rss_bytes(self.proc.pid)
            gpu_b = gpu_used_bytes_for_pid(self.proc.pid)
            proc_gib = (anon_b + gpu_b) / (1024 ** 3)
            self.peak_sys_used_gib = max(self.peak_sys_used_gib, sys_used_gib)
            self.peak_proc_gib = max(self.peak_proc_gib, proc_gib)

            # Note: on GB10 unified memory, nvidia-smi may report [N/A] for per-process GPU mem,
            # so sys_used_gib = MemTotal - MemAvailable is the authoritative unified-RAM safety guard!
            peak_eff = max(sys_used_gib, proc_gib)
            if (peak_eff > self.cap_gib or avail_gib < self.min_avail_gib) and not self.tripped:
                self.tripped = True
                self.trip_reason = f"unified_used={sys_used_gib:.2f}GiB, proc={proc_gib:.2f}GiB, avail={avail_gib:.2f}GiB"
                log(f"MEM_CAP TRIPPED ({self.trip_reason}); terminating process group {self.proc.pid}")
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                    time.sleep(2.0)
                    if self.proc.poll() is None:
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
                break

    @property
    def peak_gib(self) -> float:
        return round(max(self.peak_sys_used_gib, self.peak_proc_gib), 2)


def is_looping_tokens(token_ids: list[int], n: int = 8, thresh: float = 0.5) -> bool:
    """Degenerate looping detector on token IDs (8-gram shingle repetition ratio > thresh)."""
    if len(token_ids) < n + 50:
        return False
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return (1.0 - len(set(grams)) / len(grams)) > thresh


def is_looping_text(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    """Degenerate looping detector on whitespace words (8-gram shingle repetition ratio > thresh)."""
    words = text.split()
    if len(words) < n + 50:
        return False
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return (1.0 - len(set(grams)) / len(grams)) > thresh


def parse_kv_stdout(stdout: str) -> dict:
    parsed = {}
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip().lower().replace(" ", "_")
        v = v.strip()
        if k in ("prefill_tokens", "decode_tokens", "prompt_tokens", "completion_tokens"):
            try:
                parsed[k] = int(v)
            except ValueError:
                pass
        elif k in (
            "prefill_ms", "decode_ms", "prefill_tok_s", "decode_tok_s", "c1_tok_s",
            "mtp_accepted_per_cycle", "avg_accept", "load_s", "peak_gpu_gb", "gpu_gb",
        ):
            try:
                parsed[k] = float(v)
            except ValueError:
                pass
        elif k == "generated_token_ids":
            try:
                parsed[k] = [int(x) for x in v.replace(",", " ").split() if x]
            except ValueError:
                pass
    return parsed


def _has_cli_flag(args_list: list[str] | None, flag: str) -> bool:
    if not args_list:
        return False
    prefix = flag + "="
    return any(a == flag or a.startswith(prefix) for a in args_list)


def _get_cli_int_flag(args_list: list[str] | None, flag: str) -> int | None:
    if not args_list:
        return None
    prefix = flag + "="
    for i, a in enumerate(args_list):
        if a == flag and i + 1 < len(args_list):
            try:
                return int(args_list[i + 1])
            except ValueError:
                return None
        if a.startswith(prefix):
            try:
                return int(a[len(prefix):])
            except ValueError:
                return None
    return None


def _can_use_batch_cases(extra_args: list[str] | None, separate_boots: bool) -> bool:
    if separate_boots:
        return False
    batch_val = _get_cli_int_flag(extra_args, "--batch")
    if batch_val is not None and batch_val > 1:
        log(f"Detected --batch {batch_val} > 1 in engine args; using separate boots (--batch-cases requires --batch 1).")
        return False
    return True


def resolve_batch_max_ctx(
    cases: list[dict[str, Any]],
    explicit_max_ctx: int | None,
    extra_args: list[str] | None = None,
    headroom: int = 64,
    default_floor: int = 4096,
) -> int | None:
    """Resolve `--max-ctx` for a load-once `--batch-cases` invocation.

    Returns None if `--max-ctx` is already present in `extra_args` so we never
    override or duplicate a caller-provided flag. Otherwise honors
    `explicit_max_ctx` verbatim when set, or sizes once to cover the largest
    case (`len(token_ids) + decode_tokens + headroom`, floored at `default_floor`).
    """
    if _has_cli_flag(extra_args, "--max-ctx"):
        return None
    if explicit_max_ctx is not None:
        return int(explicit_max_ctx)
    max_needed = 0
    for c in cases:
        tlen = len(c.get("token_ids") or [])
        c_max_tok = 0 if c.get("prefill_only") else int(c.get("max_tokens", 0))
        max_needed = max(max_needed, tlen + c_max_tok)
    if max_needed <= 0:
        return None
    return max(int(default_floor), max_needed + int(headroom))


def build_batch_cases_manifest(
    cases: list[dict[str, Any]],
    summary_out: Path | None = None,
) -> dict[str, Any]:
    """Build a JSON manifest matching `src/core/batch_cases.h` (`BatchCasesManifest`)."""
    if not cases:
        raise ValueError("batch-cases manifest requires at least one case")
    manifest: dict[str, Any] = {"cases": cases}
    if summary_out is not None:
        manifest["summary_out"] = str(summary_out)
    return manifest


def build_batch_engine_cmd(
    engine: Path,
    model: Path | None,
    ple_dir: Path | None,
    manifest_path: Path,
    *,
    summary_json: Path | None = None,
    max_ctx: int | None = None,
    prefill_chunk: int | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build a single load-once `qwen4_engine --batch-cases` command line."""
    cmd = [str(engine)]
    if model is not None:
        cmd += ["--model", str(model)]
    if ple_dir is not None:
        cmd += ["--ple-dir", str(ple_dir)]
    cmd += ["--batch-cases", str(manifest_path)]
    if summary_json is not None and not _has_cli_flag(extra_args, "--bench-json"):
        cmd += ["--bench-json", str(summary_json)]
    if max_ctx is not None and not _has_cli_flag(extra_args, "--max-ctx"):
        cmd += ["--max-ctx", str(int(max_ctx))]
    if prefill_chunk is not None and not _has_cli_flag(extra_args, "--prefill-chunk"):
        cmd += ["--prefill-chunk", str(int(prefill_chunk))]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    first_brace = s.find("{")
    last_brace = s.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        try:
            parsed = json.loads(s[first_brace : last_brace + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


_BATCH_CASE_LINE_RE = re.compile(
    r"^case\[(\d+)\]\s+(\S+):\s+"
    r"prompt=(\d+)\s+gen=(\d+)\s+"
    r"prefill=([0-9.eE+-]+)ms\s+\(([0-9.eE+-]+)\s+tok/s\)\s+"
    r"decode=([0-9.eE+-]+)ms\s+\(([0-9.eE+-]+)\s+tok/s\)\s+"
    r"wall=([0-9.eE+-]+)ms"
)


def _normalize_batch_case(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize one case entry from `core/batch_cases.h` summary JSON or stdout."""
    c = dict(raw)
    name = str(c.get("name", ""))
    tokens = c.get("tokens")
    if tokens is None:
        tokens = c.get("generated_token_ids")
    if tokens is None:
        tokens = []
    else:
        tokens = [int(x) for x in tokens]

    prompt_tokens = int(c.get("prompt_tokens", c.get("prefill_tokens", 0)) or 0)
    gen_tokens = int(c.get("gen_tokens", c.get("generated_tokens", c.get("decode_tokens", len(tokens)))) or 0)
    prefill_ms = float(c.get("prefill_ms", 0.0) or 0.0)
    decode_ms = float(c.get("decode_ms", 0.0) or 0.0)
    wall_ms = float(c.get("wall_ms", prefill_ms + decode_ms) or 0.0)

    prefill_tok_s = float(c.get("prefill_tok_s", 0.0) or 0.0)
    if prefill_tok_s <= 0.0 and prefill_ms > 0.0 and prompt_tokens > 0:
        prefill_tok_s = float(prompt_tokens) / (prefill_ms / 1000.0)

    decode_tok_s = float(c.get("decode_tok_s", c.get("c1_tok_s", 0.0)) or 0.0)
    if decode_tok_s <= 0.0 and decode_ms > 0.0:
        dec_toks = int(c.get("decode_tokens", gen_tokens) or 0)
        if dec_toks > 0:
            decode_tok_s = float(dec_toks) / (decode_ms / 1000.0)

    c.update({
        "name": name,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "prefill_ms": prefill_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_ms": decode_ms,
        "decode_tok_s": decode_tok_s,
        "wall_ms": wall_ms,
        "tokens": tokens,
        "generated_token_ids": tokens,
    })
    return c


def parse_batch_cases_summary(
    stdout: str,
    summary_json_path: Path | None = None,
) -> dict[str, Any]:
    """Parse `qwen4_engine --batch-cases` summary JSON (with stdout fallback)."""
    file_doc: dict[str, Any] | None = None
    if summary_json_path is not None and summary_json_path.exists():
        try:
            parsed = json.loads(summary_json_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                file_doc = parsed
        except Exception:
            file_doc = None

    stdout_doc = _extract_json_dict(stdout)
    kv = parse_kv_stdout(stdout)

    doc: dict[str, Any] | None = None
    if file_doc is not None and stdout_doc is not None:
        doc = dict(stdout_doc)
        doc.update(file_doc)
        stdout_by_name = {
            str(c.get("name", "")): c
            for c in (stdout_doc.get("cases") or [])
            if isinstance(c, dict)
        }
        merged_cases = []
        for c in (file_doc.get("cases") or []):
            if not isinstance(c, dict):
                continue
            mc = dict(stdout_by_name.get(str(c.get("name", "")), {}))
            mc.update(c)
            merged_cases.append(mc)
        doc["cases"] = merged_cases
    elif file_doc is not None:
        doc = file_doc
    elif stdout_doc is not None:
        doc = stdout_doc

    raw_cases: list[dict[str, Any]] = []
    if doc is not None and isinstance(doc.get("cases"), list):
        raw_cases = [c for c in doc["cases"] if isinstance(c, dict)]
    else:
        for line in (stdout or "").splitlines():
            m = _BATCH_CASE_LINE_RE.match(line.strip())
            if m:
                raw_cases.append({
                    "name": m.group(2),
                    "prompt_tokens": int(m.group(3)),
                    "gen_tokens": int(m.group(4)),
                    "prefill_ms": float(m.group(5)),
                    "prefill_tok_s": float(m.group(6)),
                    "decode_ms": float(m.group(7)),
                    "decode_tok_s": float(m.group(8)),
                    "wall_ms": float(m.group(9)),
                    "tokens": [],
                })

    all_cases = [_normalize_batch_case(c) for c in raw_cases]
    warmup_cases: list[dict[str, Any]] = []
    measured_cases: list[dict[str, Any]] = []
    for c in all_cases:
        if c["name"] == WARMUP_CASE_NAME or c["name"].startswith("__warmup"):
            warmup_cases.append(c)
        else:
            measured_cases.append(c)

    load_s: float | None = None
    if doc is not None and doc.get("load_s") is not None:
        load_s = float(doc["load_s"])
    elif "load_s" in kv:
        load_s = float(kv["load_s"])

    gpu_gb: float | None = None
    if doc is not None:
        for k in ("peak_gpu_gb", "gpu_gb"):
            if doc.get(k) is not None:
                gpu_gb = float(doc[k])
                break
    if gpu_gb is None:
        for k in ("peak_gpu_gb", "gpu_gb"):
            if k in kv:
                gpu_gb = float(kv[k])
                break

    return {
        "ok": bool(all_cases),
        "arch": str(doc.get("arch", "qwen4")) if doc is not None else "qwen4",
        "load_s": load_s,
        "gpu_gb": gpu_gb,
        "all_cases": all_cases,
        "warmup_cases": warmup_cases,
        "cases": measured_cases,
    }


def _run_subprocess_watched(
    cmd: list[str],
    *,
    mem_cap_gib: float = 112.0,
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Execute a subprocess in its own process group under UnifiedMemWatchdog."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=os.setsid,
    )
    watch = UnifiedMemWatchdog(proc, cap_gib=mem_cap_gib)
    watch.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        stdout, stderr = proc.communicate()
        watch.stop_ev.set()
        return {
            "ok": False,
            "error": f"timeout after {timeout_s}s",
            "returncode": -9,
            "wall_s": time.monotonic() - t0,
            "mem_peak_gib": watch.peak_gib,
            "mem_cap_tripped": watch.tripped,
            "stdout": stdout[-2000:],
            "stderr": stderr[-2000:],
        }
    finally:
        watch.stop_ev.set()
        watch.join(timeout=2.0)

    wall_s = time.monotonic() - t0
    if proc.returncode != 0 or watch.tripped:
        return {
            "ok": False,
            "error": f"mem_cap ({watch.trip_reason})" if watch.tripped else f"exit code {proc.returncode}",
            "returncode": proc.returncode,
            "wall_s": wall_s,
            "mem_peak_gib": watch.peak_gib,
            "mem_cap_tripped": watch.tripped,
            "stdout": stdout[-2000:],
            "stderr": stderr[-2000:],
        }

    return {
        "ok": True,
        "returncode": 0,
        "wall_s": wall_s,
        "mem_peak_gib": watch.peak_gib,
        "mem_cap_tripped": False,
        "stdout": stdout,
        "stderr": stderr,
    }


def run_engine_batch_cases(
    engine: Path,
    model: Path | None,
    ple_dir: Path | None,
    cases: list[dict[str, Any]],
    *,
    extra_args: list[str] | None = None,
    max_ctx: int | None = None,
    prefill_chunk: int | None = None,
    mem_cap_gib: float = 112.0,
    timeout_s: int | None = None,
) -> dict[str, Any]:
    """Load `qwen4_engine` ONCE and execute all `cases` via `--batch-cases`."""
    with tempfile.TemporaryDirectory(prefix="qwen4_batch_") as tmp:
        tmp_dir = Path(tmp)
        manifest_path = tmp_dir / "batch_cases.json"
        summary_path = tmp_dir / "batch_summary.json"

        manifest = build_batch_cases_manifest(cases, summary_out=summary_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        eff_max_ctx = resolve_batch_max_ctx(cases, max_ctx, extra_args)
        cmd = build_batch_engine_cmd(
            engine=engine,
            model=model,
            ple_dir=ple_dir,
            manifest_path=manifest_path,
            summary_json=summary_path,
            max_ctx=eff_max_ctx,
            prefill_chunk=prefill_chunk,
            extra_args=extra_args,
        )
        eff_timeout = timeout_s if timeout_s is not None else max(600, 120 + 60 * len(cases))
        raw = _run_subprocess_watched(cmd, mem_cap_gib=mem_cap_gib, timeout_s=eff_timeout)
        if not raw["ok"]:
            return raw

        summary = parse_batch_cases_summary(raw["stdout"], summary_path)
        if not summary["ok"]:
            return {
                "ok": False,
                "error": "missing or invalid --batch-cases summary JSON",
                "returncode": 0,
                "wall_s": raw["wall_s"],
                "mem_peak_gib": raw["mem_peak_gib"],
                "mem_cap_tripped": False,
                "stdout": raw["stdout"][-2000:],
                "stderr": raw["stderr"][-2000:],
            }

        summary.update({
            "ok": True,
            "returncode": 0,
            "wall_s": raw["wall_s"],
            "mem_peak_gib": raw["mem_peak_gib"],
            "mem_cap_tripped": False,
            "cmd": cmd,
            "max_ctx_used": eff_max_ctx,
        })
        return summary


def run_engine_once(
    engine: Path,
    model: Path | None,
    ple_dir: Path | None,
    token_ids: list[int],
    max_tokens: int,
    greedy: bool = True,
    eval_positions: list[int] | None = None,
    dump_logits_path: Path | None = None,
    extra_args: list[str] | None = None,
    mem_cap_gib: float = 112.0,
    timeout_s: int = 600,
    max_ctx: int | None = None,
    prefill_chunk: int | None = None,
) -> dict:
    """Invoke build/qwen4_engine for one prompt under UnifiedMemWatchdog."""
    with tempfile.TemporaryDirectory(prefix="qwen4_harness_") as tmp:
        tmp_dir = Path(tmp)
        ids_file = tmp_dir / "token_ids.txt"
        ids_file.write_text("\n".join(str(x) for x in token_ids) + "\n")
        bench_json_path = tmp_dir / "bench.json"
        dump_tok_path = tmp_dir / "gen_tokens.txt"

        cmd = [str(engine)]
        if model is not None:
            cmd += ["--model", str(model)]
        if ple_dir is not None:
            cmd += ["--ple-dir", str(ple_dir)]
        cmd += [
            "--token-ids-file", str(ids_file),
            "--max-tokens", str(max_tokens),
            "--bench-json", str(bench_json_path),
            "--dump-tokens", str(dump_tok_path),
        ]
        if greedy:
            cmd.append("--greedy")
        if max_ctx is not None and not _has_cli_flag(extra_args, "--max-ctx"):
            cmd += ["--max-ctx", str(int(max_ctx))]
        if prefill_chunk is not None and not _has_cli_flag(extra_args, "--prefill-chunk"):
            cmd += ["--prefill-chunk", str(int(prefill_chunk))]
        if eval_positions is not None and dump_logits_path is not None:
            cmd += [
                "--eval-positions", ",".join(str(p) for p in eval_positions),
                "--dump-logits", str(dump_logits_path),
            ]
        if extra_args:
            cmd.extend(extra_args)

        raw = _run_subprocess_watched(cmd, mem_cap_gib=mem_cap_gib, timeout_s=timeout_s)
        if not raw["ok"]:
            return raw

        stdout = raw["stdout"]
        data = {}
        if bench_json_path.exists():
            try:
                data.update(json.loads(bench_json_path.read_text()))
            except Exception:
                pass
        kv = parse_kv_stdout(stdout)
        for k, v in kv.items():
            data.setdefault(k, v)

        gen_ids = data.get("generated_token_ids")
        if gen_ids is None and dump_tok_path.exists():
            txt = dump_tok_path.read_text().strip()
            if txt:
                gen_ids = [int(x) for x in txt.replace(",", " ").split() if x]
        data["generated_token_ids"] = gen_ids or []

        # Compute derived tok/s if engine provided ms
        pt = data.get("prefill_tokens") or data.get("prompt_tokens") or len(token_ids)
        dt = data.get("decode_tokens") or data.get("completion_tokens") or len(data["generated_token_ids"])
        if "prefill_tok_s" not in data and data.get("prefill_ms", 0) > 0:
            data["prefill_tok_s"] = pt / (data["prefill_ms"] / 1000.0)
        if "decode_tok_s" not in data:
            if "c1_tok_s" in data:
                data["decode_tok_s"] = data["c1_tok_s"]
            elif data.get("decode_ms", 0) > 0 and dt > 0:
                data["decode_tok_s"] = dt / (data["decode_ms"] / 1000.0)

        data.update({
            "ok": True,
            "returncode": 0,
            "wall_s": raw["wall_s"],
            "mem_peak_gib": raw["mem_peak_gib"],
            "mem_cap_tripped": False,
        })
        return data


def _load_f32_logits_2d(path: Path, n_eval: int, vocab: int):
    """Load little-endian FP32 logits matrix of shape (n_eval, vocab)."""
    if np is not None:
        return np.fromfile(path, dtype="<f4").reshape(n_eval, vocab)
    raw = path.read_bytes()
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    expected = n_eval * vocab
    if len(arr) != expected:
        raise ValueError(f"Expected {expected} floats in {path}, got {len(arr)}")
    return [arr[i * vocab : (i + 1) * vocab] for i in range(n_eval)]


def _percentile_linear(vals: list[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    if len(s) == 1:
        return float(s[0])
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


def compute_full_vocab_metrics_fp64(
    ref_logits,
    cand_logits,
    gt_next_tokens: list[int],
) -> dict:
    """Exact full-vocab (248,320) FP64 forward KL, delta-NLL, PPL ratio, top-1/top-5, margin buckets."""
    if np is not None and isinstance(ref_logits, np.ndarray) and isinstance(cand_logits, np.ndarray):
        if ref_logits.shape != cand_logits.shape:
            raise ValueError(f"Shape mismatch: ref {ref_logits.shape} vs cand {cand_logits.shape}")
        if not np.all(np.isfinite(cand_logits)):
            n_bad = int(np.size(cand_logits) - np.sum(np.isfinite(cand_logits)))
            return {"ok": False, "error": f"nonfinite_logits ({n_bad} NaN/Inf values)", "nan_count": n_bad}

        n_pos, vocab = ref_logits.shape
        kls = []
        dnlls = []
        ref_nlls = []
        cand_nlls = []
        rmses = []
        cosines = []
        top1_match = 0
        top1_in_ref_top5 = 0
        top5_jaccards = []

        buckets = {
            "tie_<0.05":       {"total": 0, "disagree": 0},
            "narrow_0.05_0.25":{"total": 0, "disagree": 0},
            "medium_0.25_1.0": {"total": 0, "disagree": 0},
            "confident_>=1.0": {"total": 0, "disagree": 0},
        }

        for i in range(n_pos):
            r = ref_logits[i].astype(np.float64)
            c = cand_logits[i].astype(np.float64)

            # Numerically stable log-softmax over ALL 248,320 tokens in FP64
            r_max = float(np.max(r))
            c_max = float(np.max(c))
            r_shift = r - r_max
            c_shift = c - c_max
            r_lse = r_max + math.log(float(np.sum(np.exp(r_shift))))
            c_lse = c_max + math.log(float(np.sum(np.exp(c_shift))))
            log_p = r - r_lse
            log_q = c - c_lse
            p = np.exp(log_p)

            # Forward KL: sum_v p_v * (log p_v - log q_v), clamped >= 0 against -1e-16 rounding
            kl = max(0.0, float(np.sum(p * (log_p - log_q))))
            kls.append(kl)

            gt = gt_next_tokens[i]
            if gt >= 0:
                rnll = float(-log_p[gt])
                cnll = float(-log_q[gt])
                ref_nlls.append(rnll)
                cand_nlls.append(cnll)
                dnlls.append(cnll - rnll)

            diff = c - r
            rmses.append(float(np.sqrt(np.mean(diff * diff))))
            denom = float(np.linalg.norm(r) * np.linalg.norm(c))
            cosines.append(float(np.dot(r, c) / denom) if denom > 0 else 0.0)

            # Top-5 & margin
            k5 = min(5, vocab)
            r_top5 = np.argpartition(r, -k5)[-k5:]
            r_top5 = r_top5[np.argsort(r[r_top5])[::-1]]
            c_top5 = np.argpartition(c, -k5)[-k5:]
            c_top5 = c_top5[np.argsort(c[c_top5])[::-1]]

            margin = float(r[r_top5[0]] - r[r_top5[1]]) if len(r_top5) >= 2 else float("inf")
            agree = (int(c_top5[0]) == int(r_top5[0]))
            if agree:
                top1_match += 1
            if int(c_top5[0]) in set(int(x) for x in r_top5):
                top1_in_ref_top5 += 1
            s_r = set(int(x) for x in r_top5)
            s_c = set(int(x) for x in c_top5)
            top5_jaccards.append(len(s_r & s_c) / len(s_r | s_c))

            if margin < 0.05:
                bkey = "tie_<0.05"
            elif margin < 0.25:
                bkey = "narrow_0.05_0.25"
            elif margin < 1.0:
                bkey = "medium_0.25_1.0"
            else:
                bkey = "confident_>=1.0"
            buckets[bkey]["total"] += 1
            if not agree:
                buckets[bkey]["disagree"] += 1

        mean_dnll = float(np.mean(dnlls)) if dnlls else 0.0
        return {
            "ok": True,
            "num_positions": n_pos,
            "vocab_size": vocab,
            "nan_count": 0,
            "kl_mean": float(np.mean(kls)),
            "kl_p95": float(np.percentile(kls, 95)),
            "kl_p99": float(np.percentile(kls, 99)),
            "kl_max": float(np.max(kls)),
            "ref_nll_mean": float(np.mean(ref_nlls)) if ref_nlls else None,
            "cand_nll_mean": float(np.mean(cand_nlls)) if cand_nlls else None,
            "delta_nll": mean_dnll,
            "ppl_ratio": float(math.exp(min(mean_dnll, 50.0))),
            "top1_agree": top1_match / n_pos,
            "top1_in_ref_top5": top1_in_ref_top5 / n_pos,
            "top5_jaccard": float(np.mean(top5_jaccards)),
            "logit_rmse": float(np.mean(rmses)),
            "logit_cosine": float(np.mean(cosines)),
            "margin_buckets": buckets,
        }

    # Pure-Python FP64 fallback (zero third-party dependencies)
    n_pos = len(ref_logits)
    if n_pos != len(cand_logits) or n_pos == 0:
        raise ValueError(f"Shape mismatch: ref rows {n_pos} vs cand rows {len(cand_logits)}")
    vocab = len(ref_logits[0])
    n_bad = 0
    for i in range(n_pos):
        if len(ref_logits[i]) != vocab or len(cand_logits[i]) != vocab:
            raise ValueError(f"Row {i} vocab size mismatch")
        for x in cand_logits[i]:
            if not math.isfinite(float(x)):
                n_bad += 1
    if n_bad > 0:
        return {"ok": False, "error": f"nonfinite_logits ({n_bad} NaN/Inf values)", "nan_count": n_bad}

    kls = []
    dnlls = []
    ref_nlls = []
    cand_nlls = []
    rmses = []
    cosines = []
    top1_match = 0
    top1_in_ref_top5 = 0
    top5_jaccards = []

    buckets = {
        "tie_<0.05":       {"total": 0, "disagree": 0},
        "narrow_0.05_0.25":{"total": 0, "disagree": 0},
        "medium_0.25_1.0": {"total": 0, "disagree": 0},
        "confident_>=1.0": {"total": 0, "disagree": 0},
    }

    k5 = min(5, vocab)
    for i in range(n_pos):
        r = [float(x) for x in ref_logits[i]]
        c = [float(x) for x in cand_logits[i]]

        r_max = max(r)
        c_max = max(c)
        r_lse = r_max + math.log(sum(math.exp(x - r_max) for x in r))
        c_lse = c_max + math.log(sum(math.exp(x - c_max) for x in c))
        log_p = [x - r_lse for x in r]
        log_q = [x - c_lse for x in c]

        kl = max(0.0, sum(math.exp(lp) * (lp - lq) for lp, lq in zip(log_p, log_q)))
        kls.append(kl)

        gt = gt_next_tokens[i]
        if gt >= 0:
            rnll = -log_p[gt]
            cnll = -log_q[gt]
            ref_nlls.append(rnll)
            cand_nlls.append(cnll)
            dnlls.append(cnll - rnll)

        sq_diff = sum((cv - rv) * (cv - rv) for rv, cv in zip(r, c))
        rmses.append(math.sqrt(sq_diff / vocab))
        r_norm = math.sqrt(sum(rv * rv for rv in r))
        c_norm = math.sqrt(sum(cv * cv for cv in c))
        denom = r_norm * c_norm
        cosines.append((sum(rv * cv for rv, cv in zip(r, c)) / denom) if denom > 0.0 else 0.0)

        r_top5 = heapq.nlargest(k5, range(vocab), key=lambda idx: r[idx])
        c_top5 = heapq.nlargest(k5, range(vocab), key=lambda idx: c[idx])
        margin = (r[r_top5[0]] - r[r_top5[1]]) if len(r_top5) >= 2 else float("inf")
        agree = (c_top5[0] == r_top5[0])
        if agree:
            top1_match += 1
        s_r = set(r_top5)
        s_c = set(c_top5)
        if c_top5[0] in s_r:
            top1_in_ref_top5 += 1
        top5_jaccards.append(len(s_r & s_c) / len(s_r | s_c))

        if margin < 0.05:
            bkey = "tie_<0.05"
        elif margin < 0.25:
            bkey = "narrow_0.05_0.25"
        elif margin < 1.0:
            bkey = "medium_0.25_1.0"
        else:
            bkey = "confident_>=1.0"
        buckets[bkey]["total"] += 1
        if not agree:
            buckets[bkey]["disagree"] += 1

    mean_dnll = statistics.fmean(dnlls) if dnlls else 0.0
    return {
        "ok": True,
        "num_positions": n_pos,
        "vocab_size": vocab,
        "nan_count": 0,
        "kl_mean": statistics.fmean(kls),
        "kl_p95": _percentile_linear(kls, 95.0),
        "kl_p99": _percentile_linear(kls, 99.0),
        "kl_max": max(kls),
        "ref_nll_mean": statistics.fmean(ref_nlls) if ref_nlls else None,
        "cand_nll_mean": statistics.fmean(cand_nlls) if cand_nlls else None,
        "delta_nll": mean_dnll,
        "ppl_ratio": float(math.exp(min(mean_dnll, 50.0))),
        "top1_agree": top1_match / n_pos,
        "top1_in_ref_top5": top1_in_ref_top5 / n_pos,
        "top5_jaccard": statistics.fmean(top5_jaccards),
        "logit_rmse": statistics.fmean(rmses),
        "logit_cosine": statistics.fmean(cosines),
        "margin_buckets": buckets,
    }


def mode_quality(args) -> int:
    manifest_path = args.ref_dir / "manifest.json"
    if not manifest_path.exists():
        log(f"ERROR: Missing oracle manifest at {manifest_path}. Run bench/oracle_bf16.py first.")
        return 2
    manifest = json.loads(manifest_path.read_text())
    vocab = int(manifest["vocab_size"])
    gate = QUALITY_GATES[args.recipe]

    selected_prompts = manifest["prompts"]
    if args.prompt_ids:
        wanted = set(args.prompt_ids.split(","))
        selected_prompts = [p for p in selected_prompts if p["id"] in wanted]
    if not selected_prompts:
        log("ERROR: No matching prompts selected in manifest.")
        return 2

    extra_args = shlex.split(args.engine_args) if args.engine_args else []
    separate_boots = bool(getattr(args, "separate_boots", False))
    explicit_max_ctx = getattr(args, "max_ctx", None)
    prefill_chunk = getattr(args, "prefill_chunk", None)

    all_kls = []
    all_dnlls = []
    total_pos = 0
    total_top1 = 0
    total_top1_in5 = 0
    total_confident_disagree = 0
    total_confident = 0
    flags = []
    per_prompt = {}
    boots_used = 0
    batch_cases_used = False

    lock_fd = None
    if args.logits_dir is None:
        if args.engine is None or not args.engine.exists():
            log(f"ERROR: Engine binary not found: {args.engine}")
            return 2
        lock_fd = open(args.lock_file, "w")
        log(f"Acquiring GPU lock {args.lock_file}...")
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

    try:
        with tempfile.TemporaryDirectory(prefix="qwen4_qual_") as tmp:
            tmp_dir = Path(tmp)
            cand_paths: dict[str, Path] = {}
            gen_ids_by_pid: dict[str, list[int]] = {}

            if args.logits_dir is not None:
                for p in selected_prompts:
                    pid = p["id"]
                    cand_path = args.logits_dir / p["logits_file"]
                    if not cand_path.exists():
                        log(f"ERROR: Missing candidate logits file {cand_path}")
                        return 2
                    cand_paths[pid] = cand_path
                    gen_ids_by_pid[pid] = []
            else:
                use_batch = _can_use_batch_cases(extra_args, separate_boots) and len(selected_prompts) > 1
                need_per_prompt = not use_batch

                if use_batch:
                    qual_cases: list[dict[str, Any]] = []
                    for p in selected_prompts:
                        pid = p["id"]
                        cand_path = tmp_dir / p["logits_file"]
                        cand_paths[pid] = cand_path
                        qual_cases.append({
                            "name": pid,
                            "token_ids": [int(x) for x in p["eval_token_ids"]],
                            "max_tokens": int(args.quality_gen_tokens),
                            "greedy": True,
                            "temp": 0.0,
                            "prefill_only": (int(args.quality_gen_tokens) == 0),
                            "eval_positions": [int(x) for x in p["eval_positions"]],
                            "dump_logits": str(cand_path),
                        })

                    log(f"Running load-once --batch-cases quality pass ({len(qual_cases)} prompts) on {args.engine.name}...")
                    boots_used += 1
                    res = run_engine_batch_cases(
                        engine=args.engine,
                        model=args.model,
                        ple_dir=args.ple_dir,
                        cases=qual_cases,
                        extra_args=extra_args,
                        max_ctx=explicit_max_ctx,
                        prefill_chunk=prefill_chunk,
                        mem_cap_gib=args.mem_cap_gib,
                    )
                    if not res["ok"]:
                        log(f"FAIL on quality --batch-cases: {res['error']}\n{res.get('stderr', '')}")
                        flags.append("REQ_FAIL")
                        if res.get("mem_cap_tripped"):
                            flags.append("MEM_CAP")
                        return 1

                    existing = [p["id"] for p in selected_prompts if cand_paths[p["id"]].exists()]
                    if len(existing) == len(selected_prompts):
                        batch_cases_used = True
                        by_name = {c["name"]: c for c in res.get("cases", [])}
                        for idx, p in enumerate(selected_prompts):
                            pid = p["id"]
                            c_res = by_name.get(pid)
                            if c_res is None and idx < len(res.get("cases", [])):
                                c_res = res["cases"][idx]
                            gen_ids_by_pid[pid] = (c_res or {}).get("tokens", [])
                    elif len(existing) == 0:
                        log(
                            "WARNING: engine --batch-cases did not write per-case dump_logits files "
                            "(binary lacks per-case eval_positions/dump_logits in --batch-cases); "
                            "falling back to per-prompt --eval-positions --dump-logits."
                        )
                        need_per_prompt = True
                    else:
                        missing = [p["id"] for p in selected_prompts if not cand_paths[p["id"]].exists()]
                        log(f"FAIL: engine --batch-cases missed dump_logits for prompts: {missing}")
                        return 1

                if need_per_prompt:
                    for p in selected_prompts:
                        pid = p["id"]
                        cand_path = tmp_dir / p["logits_file"]
                        cand_paths[pid] = cand_path
                        boots_used += 1
                        res = run_engine_once(
                            engine=args.engine,
                            model=args.model,
                            ple_dir=args.ple_dir,
                            token_ids=p["eval_token_ids"],
                            max_tokens=args.quality_gen_tokens,
                            greedy=True,
                            eval_positions=p["eval_positions"],
                            dump_logits_path=cand_path,
                            extra_args=extra_args,
                            mem_cap_gib=args.mem_cap_gib,
                            max_ctx=explicit_max_ctx,
                            prefill_chunk=prefill_chunk,
                        )
                        if not res["ok"]:
                            log(f"FAIL on '{pid}': {res['error']}\n{res.get('stderr', '')}")
                            flags.append("REQ_FAIL")
                            if res.get("mem_cap_tripped"):
                                flags.append("MEM_CAP")
                            return 1
                        if not cand_path.exists():
                            log(f"FAIL on '{pid}': engine did not write --dump-logits file {cand_path}")
                            return 1
                        gen_ids_by_pid[pid] = res.get("generated_token_ids", [])

            for p in selected_prompts:
                pid = p["id"]
                ref_path = args.ref_dir / p["logits_file"]
                n_eval = len(p["eval_positions"])
                ref_logits = _load_f32_logits_2d(ref_path, n_eval, vocab)
                gt_next = p["summary"]["gt_next_tokens"]

                cand_path = cand_paths[pid]
                expected_bytes = n_eval * vocab * 4
                actual_bytes = cand_path.stat().st_size
                if actual_bytes != expected_bytes:
                    log(f"FAIL on '{pid}': logits size mismatch ({actual_bytes} bytes != expected {expected_bytes})")
                    return 1
                cand_logits = _load_f32_logits_2d(cand_path, n_eval, vocab)
                gen_ids = gen_ids_by_pid.get(pid, [])

                if is_looping_tokens(gen_ids):
                    flags.append(f"LOOP:{pid}")

                m = compute_full_vocab_metrics_fp64(ref_logits, cand_logits, gt_next)
                per_prompt[pid] = m
                if not m["ok"]:
                    flags.append(f"NAN:{pid}")
                    log(f"FAIL on '{pid}': {m['error']}")
                    continue

                all_kls.append(m["kl_mean"])
                all_dnlls.append(m["delta_nll"])
                total_pos += m["num_positions"]
                total_top1 += int(round(m["top1_agree"] * m["num_positions"]))
                total_top1_in5 += int(round(m["top1_in_ref_top5"] * m["num_positions"]))
                total_confident += m["margin_buckets"]["confident_>=1.0"]["total"]
                total_confident_disagree += m["margin_buckets"]["confident_>=1.0"]["disagree"]

                log(
                    f"  [{pid:18s}] KL={m['kl_mean']:.6f} (p99={m['kl_p99']:.6f}) "
                    f"dNLL={m['delta_nll']:+.6f} PPL_ratio={m['ppl_ratio']:.6f} "
                    f"top1={m['top1_agree']*100:.2f}% top5_in={m['top1_in_ref_top5']*100:.2f}% "
                    f"cos={m['logit_cosine']:.6f} conf_dis={m['margin_buckets']['confident_>=1.0']['disagree']}/{m['margin_buckets']['confident_>=1.0']['total']}"
                )
    finally:
        if lock_fd is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()

    if total_pos == 0 or any(f.startswith("NAN") for f in flags):
        print("---\nquality_pass:     false\nflags:            " + ",".join(flags))
        return 1

    agg_kl = float(statistics.fmean(all_kls))
    agg_dnll = float(statistics.fmean(all_dnlls))
    agg_ppl_ratio = float(math.exp(min(agg_dnll, 50.0)))
    agg_top1 = total_top1 / total_pos
    agg_top1_in5 = total_top1_in5 / total_pos

    passed = (
        not flags
        and agg_kl <= gate["max_kl"]
        and abs(agg_dnll) <= gate["max_dnll"]
        and agg_top1 >= gate["min_top1"]
    )
    if agg_kl > gate["max_kl"]:
        flags.append("KL_GATE")
    if abs(agg_dnll) > gate["max_dnll"]:
        flags.append("DNLL_GATE")
    if agg_top1 < gate["min_top1"]:
        flags.append("TOP1_GATE")

    print("---")
    print(f"quality_pass:     {'true' if passed else 'false'}")
    print(f"recipe_gate:      {args.recipe}")
    print(f"kl_mean:          {agg_kl:.6f}")
    print(f"delta_nll:        {agg_dnll:+.6f}")
    print(f"ppl_ratio:        {agg_ppl_ratio:.6f}")
    print(f"top1_agree:       {agg_top1:.4f}")
    print(f"top1_in_top5:     {agg_top1_in5:.4f}")
    print(f"confident_dis:    {total_confident_disagree}/{total_confident}")
    print(f"eval_positions:   {total_pos}")
    print(f"flags:            {','.join(flags) if flags else 'NONE'}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": passed, "recipe": args.recipe, "kl_mean": agg_kl, "delta_nll": agg_dnll,
            "ppl_ratio": agg_ppl_ratio, "top1_agree": agg_top1, "top1_in_top5": agg_top1_in5,
            "boots": boots_used, "batch_cases": batch_cases_used,
            "flags": flags, "per_prompt": per_prompt,
        }, indent=2) + "\n")

    return 0 if passed else 1


def _run_bench_panel(
    engine: Path,
    model: Path | None,
    ple_dir: Path | None,
    prompts: list[dict],
    reps: int,
    max_tokens: int,
    extra_args: list[str],
    mem_cap_gib: float,
    allow_busy: bool,
    separate_boots: bool = False,
    max_ctx: int | None = None,
    prefill_chunk: int | None = None,
) -> dict:
    """Execute 1 warmup + reps warm decode samples on fixed prompts, returning summary metrics.

    Defaults to load-once `--batch-cases` (1 engine boot per leg) unless
    `separate_boots=True` or `--batch > 1` is passed in `extra_args`.
    """
    flags = []
    if not check_on_ac():
        flags.append("ON_BATTERY")

    tele_pre = query_gpu_telemetry()
    if not allow_busy and tele_pre["compute_apps"]:
        raise RuntimeError(f"GPU not idle before benchmark: {tele_pre['compute_apps']}")

    c1_samples: list[float] = []
    prefill_samples: list[float] = []
    peak_mem = 0.0
    mtp_acc: list[float] = []
    avg_acc_num = 0.0
    avg_acc_den = 0.0
    load_s: float | None = None
    use_batch = _can_use_batch_cases(extra_args, separate_boots)
    boots_used = 0

    if use_batch:
        cases: list[dict[str, Any]] = [
            {
                "name": WARMUP_CASE_NAME,
                "token_ids": [int(x) for x in prompts[0]["token_ids"]],
                "max_tokens": 16,
                "greedy": True,
                "temp": 0.0,
            }
        ]
        planned_prompts: list[tuple[str, dict]] = []
        for i in range(reps):
            p = prompts[i % len(prompts)]
            cname = f"{p['id']}_{i}"
            planned_prompts.append((cname, p))
            cases.append({
                "name": cname,
                "token_ids": [int(x) for x in p["token_ids"]],
                "max_tokens": int(max_tokens),
                "greedy": True,
                "temp": 0.0,
            })

        log(f"Running load-once --batch-cases panel on {engine.name} (1 warmup + {reps} samples)...")
        boots_used = 1
        batch_res = run_engine_batch_cases(
            engine=engine,
            model=model,
            ple_dir=ple_dir,
            cases=cases,
            extra_args=extra_args,
            max_ctx=max_ctx,
            prefill_chunk=prefill_chunk,
            mem_cap_gib=mem_cap_gib,
        )
        peak_mem = max(peak_mem, float(batch_res.get("mem_peak_gib", 0.0)))
        if not batch_res["ok"]:
            flags.append("MEM_CAP" if batch_res.get("mem_cap_tripped") else "REQ_FAIL")
            return {"ok": False, "error": batch_res["error"], "flags": flags, "mem_peak_gib": peak_mem, "boots": boots_used}

        load_s = batch_res.get("load_s")
        measured = batch_res.get("cases", [])
        by_name = {c["name"]: c for c in measured}
        for i, (cname, p) in enumerate(planned_prompts):
            r = by_name.get(cname)
            if r is None and i < len(measured):
                r = measured[i]
            if r is None:
                flags.append("REQ_FAIL")
                return {
                    "ok": False,
                    "error": f"missing batch case result '{cname}'",
                    "flags": flags,
                    "mem_peak_gib": peak_mem,
                    "boots": boots_used,
                }
            if is_looping_tokens(r.get("tokens", [])):
                flags.append(f"LOOP:{p['id']}")
            if r.get("decode_tok_s"):
                c1_samples.append(round(float(r["decode_tok_s"]), 2))
            if r.get("prefill_tok_s"):
                prefill_samples.append(round(float(r["prefill_tok_s"]), 1))
            if r.get("mtp_accepted_per_cycle") is not None:
                mtp_acc.append(float(r["mtp_accepted_per_cycle"]))
            for acc_k in ("avg_accept", "dflash2_avg_accepted", "tokens_per_step"):
                if r.get(acc_k) is not None:
                    w = float(r.get("dflash2_rounds") or r.get("mtp_cycles") or 1.0)
                    avg_acc_num += float(r[acc_k]) * w
                    avg_acc_den += w
                    break
            log(
                f"  sample {i+1}/{reps} [{p['id']:14s}]: "
                f"decode={r.get('decode_tok_s', 0):.2f} tok/s, "
                f"prefill={r.get('prefill_tok_s', 0):.1f} tok/s, "
                f"mem={peak_mem:.2f} GiB"
            )
    else:
        # Legacy per-case cold-boot isolation (--separate-boots or --batch > 1)
        log(f"Warmup run on {engine.name} (discarded)...")
        boots_used += 1
        warm = run_engine_once(
            engine=engine, model=model, ple_dir=ple_dir,
            token_ids=prompts[0]["token_ids"], max_tokens=16, greedy=True,
            extra_args=extra_args, mem_cap_gib=mem_cap_gib,
            max_ctx=max_ctx, prefill_chunk=prefill_chunk,
        )
        peak_mem = max(peak_mem, float(warm.get("mem_peak_gib", 0.0)))
        if not warm["ok"]:
            flags.append("MEM_CAP" if warm.get("mem_cap_tripped") else "REQ_FAIL")
            return {"ok": False, "error": warm["error"], "flags": flags, "mem_peak_gib": peak_mem, "boots": boots_used}
        if warm.get("load_s") is not None:
            load_s = float(warm["load_s"])

        for i in range(reps):
            p = prompts[i % len(prompts)]
            boots_used += 1
            r = run_engine_once(
                engine=engine, model=model, ple_dir=ple_dir,
                token_ids=p["token_ids"], max_tokens=max_tokens, greedy=True,
                extra_args=extra_args, mem_cap_gib=mem_cap_gib,
                max_ctx=max_ctx, prefill_chunk=prefill_chunk,
            )
            peak_mem = max(peak_mem, float(r.get("mem_peak_gib", 0.0)))
            if not r["ok"]:
                flags.append("MEM_CAP" if r.get("mem_cap_tripped") else "REQ_FAIL")
                return {"ok": False, "error": r["error"], "flags": flags, "mem_peak_gib": peak_mem, "boots": boots_used}
            if is_looping_tokens(r.get("generated_token_ids", [])):
                flags.append(f"LOOP:{p['id']}")
            if r.get("decode_tok_s"):
                c1_samples.append(round(float(r["decode_tok_s"]), 2))
            if r.get("prefill_tok_s"):
                prefill_samples.append(round(float(r["prefill_tok_s"]), 1))
            if r.get("mtp_accepted_per_cycle") is not None:
                mtp_acc.append(float(r["mtp_accepted_per_cycle"]))
            if r.get("avg_accept") is not None:
                w = float(r.get("mtp_cycles") or 1.0)
                avg_acc_num += float(r["avg_accept"]) * w
                avg_acc_den += w
            log(f"  sample {i+1}/{reps} [{p['id']:14s}]: decode={r.get('decode_tok_s', 0):.2f} tok/s, prefill={r.get('prefill_tok_s', 0):.1f} tok/s, mem={r.get('mem_peak_gib', 0):.2f} GiB")

    tele_post = query_gpu_telemetry()
    if tele_post["throttle"] not in ("unknown", "0x0000000000000000", "0x0000000000000001", "Not Active"):
        flags.append(f"THROTTLE:{tele_post['throttle']}")

    return {
        "ok": len(c1_samples) == reps and not any(f.startswith(("REQ_FAIL", "MEM_CAP", "LOOP")) for f in flags),
        "c1_decode_tok_s": round(statistics.median(c1_samples), 2) if c1_samples else 0.0,
        "c1_samples": c1_samples,
        "prefill_tok_s": round(statistics.median(prefill_samples), 1) if prefill_samples else 0.0,
        "prefill_samples": prefill_samples,
        "mtp_accepted_mean": round(statistics.mean(mtp_acc), 3) if mtp_acc else None,
        "avg_accept_mean": round(avg_acc_num / avg_acc_den, 3) if avg_acc_den > 0.0 else None,
        "load_s": round(float(load_s), 4) if load_s is not None else None,
        "boots": boots_used,
        "batch_cases": use_batch,
        "mem_peak_gib": round(peak_mem, 2),
        "telemetry_pre": tele_pre,
        "telemetry_post": tele_post,
        "flags": sorted(set(flags)),
    }


def append_results_tsv(path: Path, commit: str, c1: float, prefill: float, kl_or_ppl: str, mem_gb: float, ceil_pct: float, status: str, desc: str) -> None:
    if not path.exists():
        path.write_text("commit\tc1_tok_s\tprefill_tok_s\tkl_or_ppl\tmem_gb\tceiling_pct\tstatus\tdescription\n")
    safe_desc = desc.replace("\t", " ").replace("\n", " ")
    with open(path, "a") as f:
        f.write(f"{commit}\t{c1:.2f}\t{prefill:.1f}\t{kl_or_ppl}\t{mem_gb:.1f}\t{ceil_pct:.1f}%\t{status}\t{safe_desc}\n")


def mode_bench(args) -> int:
    if args.reps < 6:
        log("WARNING: --reps < 6 violates noise-control rule; bumping to 6 (pass --force-reps to override).")
        if not args.force_reps:
            args.reps = 6

    prompts_doc = json.loads(args.prompts.read_text())
    std_prompts = prompts_doc["standard_prompts"]
    extra = shlex.split(args.engine_args) if args.engine_args else []
    ctl_extra = shlex.split(args.control_args) if args.control_args else extra
    separate_boots = bool(getattr(args, "separate_boots", False))
    max_ctx = getattr(args, "max_ctx", None)
    prefill_chunk = getattr(args, "prefill_chunk", None)

    lock_fd = open(args.lock_file, "w")
    log(f"Acquiring GPU lock {args.lock_file}...")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        if args.compare_control is not None:
            log("=== Interleaved A/B Benchmark: ctl_a -> cand -> ctl_b ===")
            ctl_a = _run_bench_panel(
                args.compare_control, args.control_model or args.model, args.ple_dir,
                std_prompts, args.reps, args.max_tokens, ctl_extra, args.mem_cap_gib, args.allow_busy,
                separate_boots=separate_boots, max_ctx=max_ctx, prefill_chunk=prefill_chunk,
            )
            cand = _run_bench_panel(
                args.engine, args.model, args.ple_dir,
                std_prompts, args.reps, args.max_tokens, extra, args.mem_cap_gib, args.allow_busy,
                separate_boots=separate_boots, max_ctx=max_ctx, prefill_chunk=prefill_chunk,
            )
            ctl_b = _run_bench_panel(
                args.compare_control, args.control_model or args.model, args.ple_dir,
                std_prompts, args.reps, args.max_tokens, ctl_extra, args.mem_cap_gib, args.allow_busy,
                separate_boots=separate_boots, max_ctx=max_ctx, prefill_chunk=prefill_chunk,
            )

            ctl_max_c1 = max(ctl_a.get("c1_decode_tok_s", 0.0), ctl_b.get("c1_decode_tok_s", 0.0))
            ctl_min_pf = min(ctl_a.get("prefill_tok_s", 0.0), ctl_b.get("prefill_tok_s", 0.0))
            beats_c1 = cand.get("ok") and cand["c1_decode_tok_s"] > ctl_max_c1
            no_pf_regress = (ctl_min_pf == 0.0) or (cand.get("prefill_tok_s", 0.0) >= 0.97 * ctl_min_pf)
            ab_pass = bool(beats_c1 and no_pf_regress)
            record = {"mode": "ab", "ctl_a": ctl_a, "cand": cand, "ctl_b": ctl_b, "ab_pass": ab_pass}
        else:
            cand = _run_bench_panel(
                args.engine, args.model, args.ple_dir,
                std_prompts, args.reps, args.max_tokens, extra, args.mem_cap_gib, args.allow_busy,
                separate_boots=separate_boots, max_ctx=max_ctx, prefill_chunk=prefill_chunk,
            )
            ab_pass = None
            record = {"mode": "single", "cand": cand}
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

    ceiling = (CEILINGS_MTP1_32K if args.mtp else CEILINGS_NO_MTP)[args.recipe]
    c1 = cand.get("c1_decode_tok_s", 0.0)
    pf = cand.get("prefill_tok_s", 0.0)
    mem_gib = cand.get("mem_peak_gib", 0.0)
    ceil_pct = (100.0 * c1 / ceiling) if ceiling > 0 else 0.0
    flags = cand.get("flags", [])

    record.update({
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": git_short_rev(),
        "recipe": args.recipe,
        "mtp": args.mtp,
        "ceiling_tok_s": ceiling,
        "ceiling_pct": round(ceil_pct, 2),
        "description": args.description,
    })
    with open(args.ledger, "a") as f:
        f.write(json.dumps(record) + "\n")

    if args.log_tsv:
        status = args.status or ("crash" if not cand.get("ok") else ("keep" if (ab_pass is None or ab_pass) else "discard"))
        append_results_tsv(args.results_tsv, record["commit"], c1, pf, args.kl_label, mem_gib, ceil_pct, status, args.description)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(record, indent=2) + "\n")

    print("---")
    print(f"bench_ok:         {'true' if cand.get('ok') else 'false'}")
    print(f"c1_decode_tok_s:  {c1:.2f}")
    print(f"prefill_tok_s:    {pf:.1f}")
    print(f"ceiling_tok_s:    {ceiling:.2f}")
    print(f"ceiling_pct:      {ceil_pct:.1f}%")
    print(f"mem_peak_gib:     {mem_gib:.2f}")
    if cand.get("load_s") is not None:
        print(f"load_s:           {cand['load_s']:.4f}")
    if cand.get("mtp_accepted_mean") is not None:
        print(f"mtp_accept_mean:  {cand['mtp_accepted_mean']:.3f}")
    if cand.get("avg_accept_mean") is not None:
        print(f"avg_accept_mean:  {cand['avg_accept_mean']:.3f}")
    if ab_pass is not None:
        print(f"ctl_a_c1_tok_s:   {record['ctl_a'].get('c1_decode_tok_s', 0.0):.2f}")
        print(f"ctl_b_c1_tok_s:   {record['ctl_b'].get('c1_decode_tok_s', 0.0):.2f}")
        print(f"ab_verdict:       {'PASS' if ab_pass else 'REJECT'}")
    post = cand.get("telemetry_post", {})
    print(f"gpu_temp_c:       {post.get('temp_c')}")
    print(f"gpu_sm_mhz:       {post.get('sm_mhz')}")
    print(f"flags:            {','.join(flags) if flags else 'NONE'}")

    return 0 if cand.get("ok") and (ab_pass is None or ab_pass) else 1


def _build_prefill_token_sequence(prompts_doc: dict[str, Any], ctx_len: int) -> list[int]:
    """Construct a deterministic valid Qwen4 token-ID sequence of exact length `ctx_len`."""
    pool: list[int] = []
    for key in ("standard_prompts", "long_context_prompts"):
        for p in prompts_doc.get(key) or []:
            ids = p.get("token_ids") or []
            if ids:
                pool.extend(int(x) for x in ids)
                if len(pool) >= ctx_len:
                    return pool[:ctx_len]
    if not pool:
        pool = [248045, 8678, 198, 264, 13]
    reps = (ctx_len + len(pool) - 1) // len(pool)
    return (pool * reps)[:ctx_len]


def _parse_ctx_lens(spec: str) -> list[int]:
    out: list[int] = []
    for tok in (spec or "").replace(" ", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v <= 0:
            raise ValueError(f"context length must be > 0, got {v}")
        out.append(v)
    if not out:
        raise ValueError("at least one context length is required for --prefill-ctx-lens")
    return out


def _run_prefill_panel(
    engine: Path,
    model: Path | None,
    ple_dir: Path | None,
    prompts_doc: dict[str, Any],
    ctx_lens: list[int],
    prefill_reps: int,
    extra_args: list[str],
    mem_cap_gib: float,
    allow_busy: bool,
    separate_boots: bool = False,
    max_ctx: int | None = None,
    prefill_chunk: int | None = None,
) -> dict[str, Any]:
    """Run prefill-only sweep across `ctx_lens` (default: 1 load-once `--batch-cases` boot)."""
    flags: list[str] = []
    if not check_on_ac():
        flags.append("ON_BATTERY")

    tele_pre = query_gpu_telemetry()
    if not allow_busy and tele_pre["compute_apps"]:
        raise RuntimeError(f"GPU not idle before prefill benchmark: {tele_pre['compute_apps']}")

    reps_per_ctx = max(1, int(prefill_reps))
    warmup_len = min(256, min(ctx_lens))
    warmup_ids = _build_prefill_token_sequence(prompts_doc, warmup_len)
    seqs = {ctx: _build_prefill_token_sequence(prompts_doc, ctx) for ctx in ctx_lens}

    use_batch = _can_use_batch_cases(extra_args, separate_boots)
    peak_mem = 0.0
    load_s: float | None = None
    boots_used = 0
    max_ctx_used: int | None = None
    per_ctx_rates: dict[int, list[float]] = {ctx: [] for ctx in ctx_lens}
    per_ctx_ms: dict[int, list[float]] = {ctx: [] for ctx in ctx_lens}

    if use_batch:
        cases: list[dict[str, Any]] = [
            {
                "name": WARMUP_CASE_NAME,
                "token_ids": warmup_ids,
                "max_tokens": 0,
                "prefill_only": True,
                "greedy": True,
                "temp": 0.0,
            }
        ]
        planned: list[tuple[str, int]] = []
        for ctx in ctx_lens:
            for rep_i in range(reps_per_ctx):
                cname = f"prefill_{ctx}_{rep_i}" if reps_per_ctx > 1 else f"prefill_{ctx}"
                planned.append((cname, ctx))
                cases.append({
                    "name": cname,
                    "token_ids": seqs[ctx],
                    "max_tokens": 0,
                    "prefill_only": True,
                    "greedy": True,
                    "temp": 0.0,
                })

        log(
            f"Running load-once --batch-cases prefill sweep on {engine.name} "
            f"(ctx_lens={ctx_lens}, reps={reps_per_ctx})..."
        )
        boots_used = 1
        batch_res = run_engine_batch_cases(
            engine=engine,
            model=model,
            ple_dir=ple_dir,
            cases=cases,
            extra_args=extra_args,
            max_ctx=max_ctx,
            prefill_chunk=prefill_chunk,
            mem_cap_gib=mem_cap_gib,
        )
        peak_mem = max(peak_mem, float(batch_res.get("mem_peak_gib", 0.0)))
        max_ctx_used = batch_res.get("max_ctx_used")
        if not batch_res["ok"]:
            flags.append("MEM_CAP" if batch_res.get("mem_cap_tripped") else "REQ_FAIL")
            return {"ok": False, "error": batch_res["error"], "flags": flags, "mem_peak_gib": peak_mem, "boots": boots_used}

        load_s = batch_res.get("load_s")
        measured = batch_res.get("cases", [])
        by_name = {c["name"]: c for c in measured}
        for idx, (cname, ctx) in enumerate(planned):
            r = by_name.get(cname)
            if r is None and idx < len(measured):
                r = measured[idx]
            if r is None:
                flags.append("REQ_FAIL")
                return {
                    "ok": False,
                    "error": f"missing prefill batch case '{cname}'",
                    "flags": flags,
                    "mem_peak_gib": peak_mem,
                    "boots": boots_used,
                }
            tps = float(r.get("prefill_tok_s", 0.0))
            pms = float(r.get("prefill_ms", 0.0))
            if tps > 0.0:
                per_ctx_rates[ctx].append(round(tps, 1))
            if pms > 0.0:
                per_ctx_ms[ctx].append(round(pms, 3))
            log(f"  [{cname:18s}] ctx={ctx:6d}: prefill={tps:.1f} tok/s ({pms:.2f} ms), mem={peak_mem:.2f} GiB")
    else:
        log(f"Warmup prefill run on {engine.name} (discarded)...")
        boots_used += 1
        eff_max_ctx = max_ctx if max_ctx is not None else max(4096, max(ctx_lens) + 64)
        max_ctx_used = None if _has_cli_flag(extra_args, "--max-ctx") else eff_max_ctx
        warm = run_engine_once(
            engine=engine, model=model, ple_dir=ple_dir,
            token_ids=warmup_ids, max_tokens=0, greedy=True,
            extra_args=extra_args, mem_cap_gib=mem_cap_gib,
            max_ctx=max_ctx_used, prefill_chunk=prefill_chunk,
        )
        peak_mem = max(peak_mem, float(warm.get("mem_peak_gib", 0.0)))
        if not warm["ok"]:
            flags.append("MEM_CAP" if warm.get("mem_cap_tripped") else "REQ_FAIL")
            return {"ok": False, "error": warm["error"], "flags": flags, "mem_peak_gib": peak_mem, "boots": boots_used}
        if warm.get("load_s") is not None:
            load_s = float(warm["load_s"])

        for ctx in ctx_lens:
            for rep_i in range(reps_per_ctx):
                cname = f"prefill_{ctx}_{rep_i}" if reps_per_ctx > 1 else f"prefill_{ctx}"
                boots_used += 1
                case_max_ctx = max_ctx if max_ctx is not None else max(4096, ctx + 64)
                r = run_engine_once(
                    engine=engine, model=model, ple_dir=ple_dir,
                    token_ids=seqs[ctx], max_tokens=0, greedy=True,
                    extra_args=extra_args, mem_cap_gib=mem_cap_gib,
                    max_ctx=None if _has_cli_flag(extra_args, "--max-ctx") else case_max_ctx,
                    prefill_chunk=prefill_chunk,
                )
                peak_mem = max(peak_mem, float(r.get("mem_peak_gib", 0.0)))
                if not r["ok"]:
                    flags.append("MEM_CAP" if r.get("mem_cap_tripped") else "REQ_FAIL")
                    return {"ok": False, "error": r["error"], "flags": flags, "mem_peak_gib": peak_mem, "boots": boots_used}
                tps = float(r.get("prefill_tok_s", 0.0))
                pms = float(r.get("prefill_ms", 0.0))
                if tps > 0.0:
                    per_ctx_rates[ctx].append(round(tps, 1))
                if pms > 0.0:
                    per_ctx_ms[ctx].append(round(pms, 3))
                log(f"  [{cname:18s}] ctx={ctx:6d}: prefill={tps:.1f} tok/s ({pms:.2f} ms), mem={peak_mem:.2f} GiB")

    tele_post = query_gpu_telemetry()
    if tele_post["throttle"] not in ("unknown", "0x0000000000000000", "0x0000000000000001", "Not Active"):
        flags.append(f"THROTTLE:{tele_post['throttle']}")

    by_ctx: dict[str, dict[str, Any]] = {}
    medians: list[float] = []
    all_present = True
    for ctx in ctx_lens:
        rates = per_ctx_rates[ctx]
        ms_list = per_ctx_ms[ctx]
        if len(rates) != reps_per_ctx:
            all_present = False
        med_tps = round(statistics.median(rates), 1) if rates else 0.0
        med_ms = round(statistics.median(ms_list), 3) if ms_list else 0.0
        if med_tps > 0.0:
            medians.append(med_tps)
        by_ctx[str(ctx)] = {
            "ctx_len": ctx,
            "prefill_tok_s": med_tps,
            "prefill_ms": med_ms,
            "samples_tok_s": rates,
            "samples_ms": ms_list,
        }

    return {
        "ok": all_present and not any(f.startswith(("REQ_FAIL", "MEM_CAP")) for f in flags),
        "ctx_lens": ctx_lens,
        "by_ctx": by_ctx,
        "prefill_tok_s": round(statistics.median(medians), 1) if medians else 0.0,
        "load_s": round(float(load_s), 4) if load_s is not None else None,
        "max_ctx_used": max_ctx_used,
        "boots": boots_used,
        "batch_cases": use_batch,
        "mem_peak_gib": round(peak_mem, 2),
        "telemetry_pre": tele_pre,
        "telemetry_post": tele_post,
        "flags": sorted(set(flags)),
    }


def mode_bench_prefill(args) -> int:
    prompts_doc = json.loads(args.prompts.read_text())
    ctx_lens = _parse_ctx_lens(args.prefill_ctx_lens)
    extra = shlex.split(args.engine_args) if args.engine_args else []
    ctl_extra = shlex.split(args.control_args) if args.control_args else extra
    separate_boots = bool(getattr(args, "separate_boots", False))
    max_ctx = getattr(args, "max_ctx", None)
    prefill_chunk = getattr(args, "prefill_chunk", None)
    prefill_reps = max(1, int(getattr(args, "prefill_reps", 1)))

    lock_fd = open(args.lock_file, "w")
    log(f"Acquiring GPU lock {args.lock_file}...")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        if args.compare_control is not None:
            log("=== Interleaved Prefill A/B Benchmark: ctl_a -> cand -> ctl_b ===")
            ctl_a = _run_prefill_panel(
                args.compare_control, args.control_model or args.model, args.ple_dir,
                prompts_doc, ctx_lens, prefill_reps, ctl_extra, args.mem_cap_gib, args.allow_busy,
                separate_boots=separate_boots, max_ctx=max_ctx, prefill_chunk=prefill_chunk,
            )
            cand = _run_prefill_panel(
                args.engine, args.model, args.ple_dir,
                prompts_doc, ctx_lens, prefill_reps, extra, args.mem_cap_gib, args.allow_busy,
                separate_boots=separate_boots, max_ctx=max_ctx, prefill_chunk=prefill_chunk,
            )
            ctl_b = _run_prefill_panel(
                args.compare_control, args.control_model or args.model, args.ple_dir,
                prompts_doc, ctx_lens, prefill_reps, ctl_extra, args.mem_cap_gib, args.allow_busy,
                separate_boots=separate_boots, max_ctx=max_ctx, prefill_chunk=prefill_chunk,
            )
            ctl_max_pf = max(ctl_a.get("prefill_tok_s", 0.0), ctl_b.get("prefill_tok_s", 0.0))
            ab_pass = bool(cand.get("ok") and ctl_a.get("ok") and ctl_b.get("ok") and cand["prefill_tok_s"] > ctl_max_pf)
            record: dict[str, Any] = {"mode": "prefill_ab", "ctl_a": ctl_a, "cand": cand, "ctl_b": ctl_b, "ab_pass": ab_pass}
        else:
            cand = _run_prefill_panel(
                args.engine, args.model, args.ple_dir,
                prompts_doc, ctx_lens, prefill_reps, extra, args.mem_cap_gib, args.allow_busy,
                separate_boots=separate_boots, max_ctx=max_ctx, prefill_chunk=prefill_chunk,
            )
            ab_pass = None
            record = {"mode": "prefill_single", "cand": cand}
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

    record.update({
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "commit": git_short_rev(),
        "recipe": args.recipe,
        "description": args.description,
    })
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(record, indent=2) + "\n")

    print("---")
    print(f"prefill_ok:       {'true' if cand.get('ok') else 'false'}")
    print(f"prefill_tok_s:    {cand.get('prefill_tok_s', 0.0):.1f}")
    for ctx in ctx_lens:
        entry = cand.get("by_ctx", {}).get(str(ctx), {})
        print(f"ctx_{ctx}_tok_s:     {entry.get('prefill_tok_s', 0.0):.1f}")
        print(f"ctx_{ctx}_ms:        {entry.get('prefill_ms', 0.0):.3f}")
    if cand.get("load_s") is not None:
        print(f"load_s:           {cand['load_s']:.4f}")
    if cand.get("max_ctx_used") is not None:
        print(f"max_ctx_used:     {cand['max_ctx_used']}")
    print(f"mem_peak_gib:     {cand.get('mem_peak_gib', 0.0):.2f}")
    if ab_pass is not None:
        print(f"ab_verdict:       {'PASS' if ab_pass else 'REJECT'}")
    flags = cand.get("flags", [])
    print(f"flags:            {','.join(flags) if flags else 'NONE'}")

    return 0 if cand.get("ok") and (ab_pass is None or ab_pass) else 1


def _load_needle_tokenizer(model_dir: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def mode_needle(args) -> int:
    prompts_doc = json.loads(args.prompts.read_text())
    long_by_id = {p["id"]: p for p in prompts_doc["long_context_prompts"]}

    if args.needle_ctx == "boundary":
        targets = [long_by_id["qsa_boundary_2500"]]
    elif args.needle_ctx == "8k":
        targets = [long_by_id["qsa_boundary_2500"], long_by_id["needle_8k_3codes"]]
    elif args.needle_ctx == "32k":
        targets = [long_by_id["needle_32k_3codes"]]
    else:
        targets = [long_by_id["qsa_boundary_2500"], long_by_id["needle_8k_3codes"], long_by_id["needle_32k_3codes"]]

    tok = _load_needle_tokenizer(prompts_doc["model_dir"])
    extra = shlex.split(args.engine_args) if args.engine_args else []
    separate_boots = bool(getattr(args, "separate_boots", False))
    max_ctx = getattr(args, "max_ctx", None)
    prefill_chunk = getattr(args, "prefill_chunk", None)

    total_needles = 0
    found_needles = 0
    all_ok = True
    peak_mem = 0.0
    use_batch = _can_use_batch_cases(extra, separate_boots)
    boots_used = 0

    lock_fd = open(args.lock_file, "w")
    log(f"Acquiring GPU lock {args.lock_file}...")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        if use_batch:
            cases: list[dict[str, Any]] = []
            for p in targets:
                cases.append({
                    "name": p["id"],
                    "token_ids": [int(x) for x in p["token_ids"]],
                    "max_tokens": int(p.get("recommended_max_tokens", 128)),
                    "greedy": True,
                    "temp": 0.0,
                })
            log(f"Running load-once --batch-cases needle suite ({[p['id'] for p in targets]}) on {args.engine.name}...")
            boots_used = 1
            batch_res = run_engine_batch_cases(
                engine=args.engine,
                model=args.model,
                ple_dir=args.ple_dir,
                cases=cases,
                extra_args=extra,
                max_ctx=max_ctx,
                prefill_chunk=prefill_chunk,
                mem_cap_gib=args.mem_cap_gib,
            )
            peak_mem = max(peak_mem, float(batch_res.get("mem_peak_gib", 0.0)))
            if not batch_res["ok"]:
                log(f"  FAIL needle --batch-cases: {batch_res['error']}")
                all_ok = False
            else:
                measured = batch_res.get("cases", [])
                by_name = {c["name"]: c for c in measured}
                for idx, p in enumerate(targets):
                    r = by_name.get(p["id"])
                    if r is None and idx < len(measured):
                        r = measured[idx]
                    if r is None:
                        log(f"  FAIL '{p['id']}': missing case result in batch summary")
                        all_ok = False
                        continue
                    gen_ids = r.get("tokens", [])
                    text = tok.decode(gen_ids, skip_special_tokens=False)
                    found = [c for c in p["expected_needles"] if c in text]
                    total_needles += len(p["expected_needles"])
                    found_needles += len(found)
                    ok = (len(found) == len(p["expected_needles"])) and not is_looping_text(text)
                    if not ok:
                        all_ok = False
                    log(
                        f"  [{p['id']:18s}] found={len(found)}/{len(p['expected_needles'])} {found} | "
                        f"prefill={r.get('prefill_tok_s', 0):.1f} tok/s decode={r.get('decode_tok_s', 0):.2f} tok/s | "
                        f"out={text[:120]!r}"
                    )
        else:
            for p in targets:
                log(f"Running needle test '{p['id']}' ({p['num_tokens']} tok, needles={p['expected_needles']})...")
                boots_used += 1
                res = run_engine_once(
                    engine=args.engine, model=args.model, ple_dir=args.ple_dir,
                    token_ids=p["token_ids"], max_tokens=p.get("recommended_max_tokens", 128),
                    greedy=True, extra_args=extra, mem_cap_gib=args.mem_cap_gib,
                    max_ctx=max_ctx, prefill_chunk=prefill_chunk,
                )
                peak_mem = max(peak_mem, float(res.get("mem_peak_gib", 0.0)))
                if not res["ok"]:
                    log(f"  FAIL '{p['id']}': {res['error']}")
                    all_ok = False
                    continue
                gen_ids = res.get("generated_token_ids", [])
                text = tok.decode(gen_ids, skip_special_tokens=False)
                found = [c for c in p["expected_needles"] if c in text]
                total_needles += len(p["expected_needles"])
                found_needles += len(found)
                ok = (len(found) == len(p["expected_needles"])) and not is_looping_text(text)
                if not ok:
                    all_ok = False
                log(
                    f"  [{p['id']:18s}] found={len(found)}/{len(p['expected_needles'])} {found} | "
                    f"prefill={res.get('prefill_tok_s', 0):.1f} tok/s decode={res.get('decode_tok_s', 0):.2f} tok/s | "
                    f"out={text[:120]!r}"
                )
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

    passed = all_ok and (found_needles == total_needles) and total_needles > 0
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "passed": passed,
            "found_needles": found_needles,
            "total_needles": total_needles,
            "boots": boots_used,
            "batch_cases": use_batch,
            "mem_peak_gib": round(peak_mem, 2),
        }, indent=2) + "\n")
    print("---")
    print(f"needle_pass:      {'true' if passed else 'false'}")
    print(f"needle_score:     {found_needles}/{total_needles}")
    print(f"mem_peak_gib:     {peak_mem:.2f}")
    return 0 if passed else 1


_FAKE_ENGINE_SCRIPT = r'''#!/usr/bin/env python3
"""Pure-CPU fake qwen4_engine matching src/core/batch_cases.h & src/models/qwen4/main.cu."""
import array
import json
import os
import sys
from pathlib import Path


def main() -> int:
    argv = sys.argv[1:]
    opts = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in (
            "--model", "--ple-dir", "--batch-cases", "--token-ids-file", "--max-tokens",
            "--bench-json", "--dump-tokens", "--eval-positions", "--dump-logits",
            "--max-ctx", "--prefill-chunk", "--batch",
        ):
            opts[a] = argv[i + 1]
            i += 2
        elif a in ("--greedy", "--bench"):
            opts[a] = True
            i += 1
        else:
            opts[a] = True
            i += 1

    boot_log = os.environ.get("FAKE_BOOT_LOG")
    if boot_log:
        with open(boot_log, "a", encoding="utf-8") as bf:
            bf.write(json.dumps({"argv": argv, "batch_cases": "--batch-cases" in opts, "max_ctx": opts.get("--max-ctx")}) + "\n")

    decode_speed = float(os.environ.get("FAKE_DECODE_TPS", "100.0"))
    prefill_speed = float(os.environ.get("FAKE_PREFILL_TPS", "4000.0"))
    ref_dir_env = os.environ.get("FAKE_REF_DIR", "")
    logit_noise = float(os.environ.get("FAKE_LOGIT_NOISE", "0.0"))
    emit_nan = os.environ.get("FAKE_EMIT_NAN", "0") == "1"
    no_batch_dump_logits = os.environ.get("FAKE_NO_BATCH_DUMP_LOGITS", "0") == "1"
    emit_mtp = os.environ.get("FAKE_EMIT_MTP", "0") == "1"

    def write_case_logits(case_name: str, eval_positions: list[int], out_path: Path) -> None:
        ref_manifest = json.loads((Path(ref_dir_env) / "manifest.json").read_text(encoding="utf-8"))
        vocab = int(ref_manifest["vocab_size"])
        matched = None
        for p in ref_manifest["prompts"]:
            if p["id"] == case_name or len(p["eval_positions"]) == len(eval_positions):
                matched = p
                if p["id"] == case_name:
                    break
        assert matched is not None, f"no ref prompt for {case_name}"
        arr = array.array("f")
        arr.frombytes((Path(ref_dir_env) / matched["logits_file"]).read_bytes())
        if sys.byteorder != "little":
            arr.byteswap()
        if logit_noise != 0.0:
            for r in range(len(eval_positions)):
                base = r * vocab
                for v in range(vocab):
                    arr[base + v] = float(arr[base + v]) + logit_noise * (float(v) / float(vocab))
        if emit_nan and len(arr) > 0:
            arr[0] = float("nan")
        if sys.byteorder != "little":
            arr.byteswap()
        out_path.write_bytes(arr.tobytes())

    if "--batch-cases" in opts:
        if int(opts.get("--batch", "1")) > 1:
            sys.stderr.write("Error: --batch-cases requires --batch 1\n")
            return 1
        manifest = json.loads(Path(opts["--batch-cases"]).read_text(encoding="utf-8"))
        assert isinstance(manifest, dict) and isinstance(manifest.get("cases"), list) and manifest["cases"]
        cases = manifest["cases"]
        max_ctx_cli = int(opts["--max-ctx"]) if "--max-ctx" in opts else 4096
        case_results = []
        print("load_s: 1.2500")
        for idx, c in enumerate(cases):
            name = str(c.get("name", f"case_{idx}"))
            toks = c.get("token_ids") or []
            assert isinstance(toks, list) and len(toks) > 0
            prefill_only = bool(c.get("prefill_only", False))
            max_tok = 0 if prefill_only else int(c.get("max_tokens", 16))
            assert len(toks) + max_tok <= max_ctx_cli, f"case {name} len {len(toks)}+{max_tok} > max_ctx {max_ctx_cli}"

            if c.get("dump_logits") and c.get("eval_positions") and not no_batch_dump_logits:
                write_case_logits(name, [int(x) for x in c["eval_positions"]], Path(c["dump_logits"]))

            gen_tokens = [100 + ((idx * 7 + j) % 50) for j in range(max_tok)]
            if name.startswith("needle_") or name.startswith("qsa_"):
                gen_tokens = [42, 43, 44]

            pt = len(toks)
            dt = len(gen_tokens)
            p_tps = prefill_speed + float(idx) * 10.0
            d_tps = (decode_speed + float(idx) * 0.5) if dt > 0 else 0.0
            p_ms = (1000.0 * pt / p_tps) if p_tps > 0 else 0.0
            d_ms = (1000.0 * dt / d_tps) if (d_tps > 0 and dt > 0) else 0.0
            entry = {
                "name": name,
                "prompt_tokens": pt,
                "gen_tokens": dt,
                "prefill_ms": round(p_ms, 3),
                "prefill_tok_s": round(p_tps, 3),
                "decode_ms": round(d_ms, 3),
                "decode_tok_s": round(d_tps, 3),
                "wall_ms": round(p_ms + d_ms, 3),
                "tokens": gen_tokens,
            }
            if emit_mtp and dt > 0:
                entry["mtp_accepted_per_cycle"] = 0.85
                entry["avg_accept"] = 1.85
            case_results.append(entry)
            print(
                f"case[{idx}] {name}: prompt={pt} gen={dt} "
                f"prefill={p_ms:.2f}ms ({p_tps:.1f} tok/s) "
                f"decode={d_ms:.2f}ms ({d_tps:.1f} tok/s) wall={p_ms + d_ms:.2f}ms"
            )

        summary_out = manifest.get("summary_out") or opts.get("--bench-json")
        if summary_out:
            Path(summary_out).write_text(
                json.dumps({"arch": "qwen4", "load_s": 1.25, "cases": case_results}, indent=2) + "\n",
                encoding="utf-8",
            )
        return 0

    # Single-case legacy mode
    toks = [int(x) for x in Path(opts["--token-ids-file"]).read_text(encoding="utf-8").split() if x.strip()]
    max_tok = int(opts.get("--max-tokens", "16"))
    if "--dump-logits" in opts and "--eval-positions" in opts:
        ev = [int(x) for x in opts["--eval-positions"].split(",") if x.strip()]
        # Match by token length in synthetic manifest
        ref_manifest = json.loads((Path(ref_dir_env) / "manifest.json").read_text(encoding="utf-8"))
        matched_id = ""
        for p in ref_manifest["prompts"]:
            if len(p["eval_token_ids"]) == len(toks) and p["eval_positions"] == ev:
                matched_id = p["id"]
                break
        write_case_logits(matched_id, ev, Path(opts["--dump-logits"]))

    gen_tokens = [42, 43, 44] if len(toks) >= 200 else [200 + (j % 40) for j in range(max_tok)]
    if "--dump-tokens" in opts:
        Path(opts["--dump-tokens"]).write_text(" ".join(str(x) for x in gen_tokens) + ("\n" if gen_tokens else ""), encoding="utf-8")

    pt = len(toks)
    dt = len(gen_tokens)
    p_ms = 1000.0 * pt / prefill_speed
    d_ms = (1000.0 * dt / decode_speed) if dt > 0 else 0.0
    payload = {
        "load_s": 1.25,
        "prefill_tokens": pt,
        "prefill_ms": round(p_ms, 3),
        "prefill_tok_s": round(prefill_speed, 3),
        "decode_tokens": dt,
        "decode_ms": round(d_ms, 3),
        "decode_tok_s": round(decode_speed if dt > 0 else 0.0, 3),
        "c1_tok_s": round(decode_speed if dt > 0 else 0.0, 3),
        "generated_token_ids": gen_tokens,
    }
    if emit_mtp and dt > 0:
        payload["mtp_accepted_per_cycle"] = 0.85
    if "--bench-json" in opts:
        Path(opts["--bench-json"]).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def run_self_test() -> int:
    """Pure-CPU end-to-end self-test (zero GPU usage) verifying load-once `--batch-cases`,
    `--separate-boots`, summary parsing, FP64 accuracy math, and all harness modes."""
    global query_gpu_telemetry, _load_needle_tokenizer

    orig_tele = query_gpu_telemetry
    orig_tok_loader = _load_needle_tokenizer

    def _stub_tele() -> dict:
        return {"temp_c": 42.0, "power_w": 30.0, "sm_mhz": 2400.0, "throttle": "Not Active", "compute_apps": []}

    class _MockTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "Retrieved codes: ALPHA-111 BETA-222 GAMMA-333" if ids == [42, 43, 44] else " ".join(str(x) for x in ids)

    query_gpu_telemetry = _stub_tele
    _load_needle_tokenizer = lambda _model_dir: _MockTokenizer()

    saved_env_keys = (
        "FAKE_BOOT_LOG", "FAKE_DECODE_TPS", "FAKE_PREFILL_TPS",
        "FAKE_REF_DIR", "FAKE_LOGIT_NOISE", "FAKE_EMIT_NAN",
        "FAKE_NO_BATCH_DUMP_LOGITS", "FAKE_EMIT_MTP",
    )
    saved_env = {k: os.environ.get(k) for k in saved_env_keys}

    def _reset_boot_log(path: Path) -> None:
        if path.exists():
            path.unlink()
        os.environ["FAKE_BOOT_LOG"] = str(path)

    def _read_boots(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    try:
        with tempfile.TemporaryDirectory(prefix="qwen4_harness_selftest_") as td:
            td_path = Path(td)
            fake_engine = td_path / "fake_qwen4_engine.py"
            fake_engine.write_text(_FAKE_ENGINE_SCRIPT, encoding="utf-8")
            fake_engine.chmod(fake_engine.stat().st_mode | stat.S_IXUSR)

            fake_ctl = td_path / "fake_qwen4_ctl.py"
            ctl_boot_log = td_path / "ctl_boots.jsonl"
            fake_ctl.write_text(
                f"#!/usr/bin/env python3\nimport os, subprocess, sys\n"
                f"env = dict(os.environ)\n"
                f"env['FAKE_BOOT_LOG'] = {str(ctl_boot_log)!r}\n"
                f"env['FAKE_DECODE_TPS'] = '90.0'\n"
                f"env['FAKE_PREFILL_TPS'] = '3800.0'\n"
                f"sys.exit(subprocess.call([{str(fake_engine)!r}] + sys.argv[1:], env=env))\n",
                encoding="utf-8",
            )
            fake_ctl.chmod(fake_ctl.stat().st_mode | stat.S_IXUSR)

            boot_log = td_path / "cand_boots.jsonl"
            lock_file = td_path / "test.lock"
            ledger_file = td_path / "ledger.jsonl"
            tsv_file = td_path / "results.tsv"

            # Synthetic prompts.json
            prompts_file = td_path / "prompts.json"
            prompts_doc = {
                "version": 1,
                "model_dir": "mock/model",
                "vocab_size": 64,
                "standard_prompts": [
                    {"id": "prose", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8]},
                    {"id": "code", "token_ids": [9, 10, 11, 12, 13, 14, 15, 16, 17, 18]},
                    {"id": "math", "token_ids": [19, 20, 21, 22, 23, 24]},
                ],
                "long_context_prompts": [
                    {
                        "id": "qsa_boundary_2500",
                        "num_tokens": 250,
                        "token_ids": [5] * 250,
                        "recommended_max_tokens": 32,
                        "expected_needles": ["ALPHA-111", "BETA-222"],
                    },
                    {
                        "id": "needle_8k_3codes",
                        "num_tokens": 4200,
                        "token_ids": [7] * 4200,
                        "recommended_max_tokens": 32,
                        "expected_needles": ["ALPHA-111", "BETA-222", "GAMMA-333"],
                    },
                ],
            }
            prompts_file.write_text(json.dumps(prompts_doc, indent=2) + "\n", encoding="utf-8")

            # Synthetic ref_logits/ manifest (vocab=64, 2 prompts, pure stdlib FP32)
            ref_dir = td_path / "ref_logits"
            ref_dir.mkdir()
            vocab = 64
            rng = random.Random(12345)

            def _gen_f32_rows(n_rows: int, n_cols: int) -> tuple[list[list[float]], bytes]:
                rows: list[list[float]] = []
                flat: list[float] = []
                for _ in range(n_rows):
                    row = [rng.gauss(0.0, 1.5) for _ in range(n_cols)]
                    # Round-trip through IEEE 754 float32 for bit-exact reference
                    packed_row = struct.pack(f"<{n_cols}f", *row)
                    f32_row = list(struct.unpack(f"<{n_cols}f", packed_row))
                    rows.append(f32_row)
                    flat.extend(f32_row)
                return rows, struct.pack(f"<{len(flat)}f", *flat)

            p1_rows, p1_bytes = _gen_f32_rows(4, vocab)
            p2_rows, p2_bytes = _gen_f32_rows(5, vocab)
            (ref_dir / "p1.logits.bin").write_bytes(p1_bytes)
            (ref_dir / "p2.logits.bin").write_bytes(p2_bytes)
            ref_manifest = {
                "version": 1,
                "vocab_size": vocab,
                "prompts": [
                    {
                        "id": "p1",
                        "logits_file": "p1.logits.bin",
                        "eval_token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                        "eval_positions": [2, 4, 6, 8],
                        "summary": {"gt_next_tokens": [max(range(vocab), key=lambda k, r=row: r[k]) for row in p1_rows]},
                    },
                    {
                        "id": "p2",
                        "logits_file": "p2.logits.bin",
                        "eval_token_ids": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
                        "eval_positions": [1, 3, 5, 7, 9],
                        "summary": {"gt_next_tokens": [max(range(vocab), key=lambda k, r=row: r[k]) for row in p2_rows]},
                    },
                ],
            }
            (ref_dir / "manifest.json").write_text(json.dumps(ref_manifest, indent=2) + "\n", encoding="utf-8")

            # 1. Unit checks: summary parsing (file, stdout JSON, stdout text fallback, warmup exclusion)
            sum_path = td_path / "unit_summary.json"
            sum_doc = {
                "arch": "qwen4",
                "load_s": 2.34,
                "cases": [
                    {"name": WARMUP_CASE_NAME, "prompt_tokens": 10, "gen_tokens": 16, "prefill_ms": 5.0, "prefill_tok_s": 2000.0, "decode_ms": 200.0, "decode_tok_s": 80.0, "wall_ms": 205.0, "tokens": [1, 2]},
                    {"name": "prose_0", "prompt_tokens": 20, "gen_tokens": 64, "prefill_ms": 5.0, "prefill_tok_s": 0.0, "decode_ms": 500.0, "decode_tok_s": 0.0, "wall_ms": 505.0, "tokens": [3, 4], "mtp_accepted_per_cycle": 0.9},
                ],
            }
            sum_path.write_text(json.dumps(sum_doc), encoding="utf-8")
            parsed_file = parse_batch_cases_summary("", sum_path)
            assert parsed_file["ok"] and abs(parsed_file["load_s"] - 2.34) < 1e-6
            assert len(parsed_file["warmup_cases"]) == 1 and len(parsed_file["cases"]) == 1
            assert abs(parsed_file["cases"][0]["prefill_tok_s"] - 4000.0) < 1e-3
            assert abs(parsed_file["cases"][0]["decode_tok_s"] - 128.0) < 1e-3
            assert abs(parsed_file["cases"][0]["mtp_accepted_per_cycle"] - 0.9) < 1e-6

            text_stdout = (
                "load_s: 3.5000\n"
                "case[0] __warmup__: prompt=16 gen=16 prefill=4.00ms (4000.0 tok/s) decode=160.00ms (100.0 tok/s) wall=164.00ms\n"
                "case[1] prose_0: prompt=64 gen=128 prefill=10.00ms (6400.0 tok/s) decode=1000.00ms (128.0 tok/s) wall=1010.00ms\n"
            )
            parsed_txt = parse_batch_cases_summary(text_stdout, td_path / "nonexistent.json")
            assert parsed_txt["ok"] and abs(parsed_txt["load_s"] - 3.5) < 1e-6
            assert len(parsed_txt["cases"]) == 1 and abs(parsed_txt["cases"][0]["decode_tok_s"] - 128.0) < 1e-3

            # 2. Unit check: FP64 accuracy math (identical, perturbed, NaN)
            p1_loaded = _load_f32_logits_2d(ref_dir / "p1.logits.bin", 4, vocab)
            m_same = compute_full_vocab_metrics_fp64(p1_loaded, p1_loaded, ref_manifest["prompts"][0]["summary"]["gt_next_tokens"])
            assert m_same["ok"] and m_same["kl_mean"] < 1e-12 and abs(m_same["logit_cosine"] - 1.0) < 1e-6 and m_same["top1_agree"] == 1.0
            p1_perturbed = [[x + (0.5 if j == 0 else 0.0) for j, x in enumerate(row)] for row in p1_rows]
            m_pert = compute_full_vocab_metrics_fp64(p1_rows, p1_perturbed, ref_manifest["prompts"][0]["summary"]["gt_next_tokens"])
            assert m_pert["ok"] and m_pert["kl_mean"] > 0.0 and m_pert["logit_rmse"] > 0.0
            p1_bad = [list(row) for row in p1_rows]
            p1_bad[0][0] = float("nan")
            m_nan = compute_full_vocab_metrics_fp64(p1_rows, p1_bad, ref_manifest["prompts"][0]["summary"]["gt_next_tokens"])
            assert not m_nan["ok"] and m_nan["nan_count"] == 1

            # 3. Bench mode (load-once default): boots == 1 for warmup + 6 reps
            os.environ["FAKE_DECODE_TPS"] = "105.0"
            os.environ["FAKE_PREFILL_TPS"] = "4200.0"
            os.environ["FAKE_EMIT_MTP"] = "1"
            os.environ["FAKE_REF_DIR"] = str(ref_dir)
            os.environ["FAKE_LOGIT_NOISE"] = "0.0"
            os.environ["FAKE_EMIT_NAN"] = "0"
            os.environ["FAKE_NO_BATCH_DUMP_LOGITS"] = "0"
            _reset_boot_log(boot_log)
            bench_json = td_path / "bench_single.json"
            ap = build_arg_parser()
            b_args = ap.parse_args([
                "--mode", "bench",
                "--engine", str(fake_engine),
                "--prompts", str(prompts_file),
                "--reps", "6",
                "--max-tokens", "32",
                "--lock-file", str(lock_file),
                "--ledger", str(ledger_file),
                "--results-tsv", str(tsv_file),
                "--log-tsv",
                "--json-out", str(bench_json),
                "--description", "selftest_bench_once",
            ])
            rc = mode_bench(b_args)
            assert rc == 0, f"mode_bench load-once failed: rc={rc}"
            boots = _read_boots(boot_log)
            assert len(boots) == 1 and boots[0]["batch_cases"] is True, f"expected 1 batch boot, got {boots}"
            b_rec = json.loads(bench_json.read_text(encoding="utf-8"))
            assert b_rec["cand"]["boots"] == 1 and b_rec["cand"]["batch_cases"] is True
            assert len(b_rec["cand"]["c1_samples"]) == 6
            assert b_rec["cand"]["mtp_accepted_mean"] == 0.85
            assert b_rec["cand"]["avg_accept_mean"] == 1.85
            assert tsv_file.exists() and "selftest_bench_once" in tsv_file.read_text(encoding="utf-8")

            # 4. Bench mode (interleaved A/B load-once): 1 boot per leg (ctl=2, cand=1)
            _reset_boot_log(boot_log)
            if ctl_boot_log.exists():
                ctl_boot_log.unlink()
            ab_json = td_path / "bench_ab.json"
            ab_args = ap.parse_args([
                "--mode", "bench",
                "--engine", str(fake_engine),
                "--compare-control", str(fake_ctl),
                "--prompts", str(prompts_file),
                "--reps", "6",
                "--max-tokens", "32",
                "--lock-file", str(lock_file),
                "--ledger", str(ledger_file),
                "--json-out", str(ab_json),
            ])
            rc = mode_bench(ab_args)
            assert rc == 0, f"mode_bench A/B failed: rc={rc}"
            cand_boots = _read_boots(boot_log)
            ctl_boots = _read_boots(ctl_boot_log)
            assert len(cand_boots) == 1 and len(ctl_boots) == 2, (len(cand_boots), len(ctl_boots))
            ab_rec = json.loads(ab_json.read_text(encoding="utf-8"))
            assert ab_rec["ab_pass"] is True

            # 5. Bench mode (--separate-boots): boots == 1 + reps = 7
            _reset_boot_log(boot_log)
            sep_args = ap.parse_args([
                "--mode", "bench",
                "--engine", str(fake_engine),
                "--prompts", str(prompts_file),
                "--reps", "6",
                "--max-tokens", "32",
                "--separate-boots",
                "--lock-file", str(lock_file),
                "--ledger", str(ledger_file),
            ])
            rc = mode_bench(sep_args)
            assert rc == 0, f"mode_bench --separate-boots failed: rc={rc}"
            boots = _read_boots(boot_log)
            assert len(boots) == 7 and all(not b["batch_cases"] for b in boots), f"expected 7 legacy boots, got {len(boots)}"

            # 6. Quality / accuracy mode (load-once with per-case dump_logits): boots == 1
            _reset_boot_log(boot_log)
            qual_json = td_path / "qual_once.json"
            q_args = ap.parse_args([
                "--mode", "accuracy",
                "--engine", str(fake_engine),
                "--ref-dir", str(ref_dir),
                "--recipe", "BF16",
                "--lock-file", str(lock_file),
                "--json-out", str(qual_json),
            ])
            rc = mode_quality(q_args)
            assert rc == 0, f"mode_quality load-once failed: rc={rc}"
            boots = _read_boots(boot_log)
            assert len(boots) == 1 and boots[0]["batch_cases"] is True, f"expected 1 quality batch boot, got {boots}"
            q_rec = json.loads(qual_json.read_text(encoding="utf-8"))
            assert q_rec["passed"] is True and q_rec["kl_mean"] < 1e-12 and q_rec["top1_agree"] == 1.0
            assert q_rec["boots"] == 1 and q_rec["batch_cases"] is True

            # 6b. Quality mode fallback when binary lacks per-case dump_logits in --batch-cases
            os.environ["FAKE_NO_BATCH_DUMP_LOGITS"] = "1"
            _reset_boot_log(boot_log)
            rc = mode_quality(q_args)
            assert rc == 0, f"mode_quality fallback failed: rc={rc}"
            boots = _read_boots(boot_log)
            assert len(boots) == 3 and boots[0]["batch_cases"] is True and not boots[1]["batch_cases"], boots
            os.environ["FAKE_NO_BATCH_DUMP_LOGITS"] = "0"

            # 6c. Quality mode (--separate-boots): boots == 2
            _reset_boot_log(boot_log)
            q_sep_args = ap.parse_args([
                "--mode", "quality",
                "--engine", str(fake_engine),
                "--ref-dir", str(ref_dir),
                "--recipe", "BF16",
                "--separate-boots",
                "--lock-file", str(lock_file),
            ])
            rc = mode_quality(q_sep_args)
            assert rc == 0, f"mode_quality --separate-boots failed: rc={rc}"
            boots = _read_boots(boot_log)
            assert len(boots) == 2 and all(not b["batch_cases"] for b in boots), boots

            # 6d. Quality mode rejects NaN logits and large perturbations cleanly
            os.environ["FAKE_EMIT_NAN"] = "1"
            _reset_boot_log(boot_log)
            rc = mode_quality(q_args)
            assert rc != 0, "expected mode_quality to fail on NaN logits"
            os.environ["FAKE_EMIT_NAN"] = "0"

            os.environ["FAKE_LOGIT_NOISE"] = "5.0"
            _reset_boot_log(boot_log)
            rc = mode_quality(q_args)
            assert rc != 0, "expected mode_quality to fail BF16 gate on large logit noise"
            os.environ["FAKE_LOGIT_NOISE"] = "0.0"

            # 5b. Bench mode with --batch 4 in --engine-args falls back cleanly (qwen4 --batch-cases requires --batch 1)
            _reset_boot_log(boot_log)
            b4_args = ap.parse_args([
                "--mode", "bench",
                "--engine", str(fake_engine),
                "--prompts", str(prompts_file),
                "--reps", "6",
                "--max-tokens", "16",
                "--engine-args", "--batch 4",
                "--lock-file", str(lock_file),
                "--ledger", str(ledger_file),
            ])
            rc = mode_bench(b4_args)
            assert rc == 0, f"mode_bench --batch 4 fallback failed: rc={rc}"
            boots = _read_boots(boot_log)
            assert len(boots) == 7 and all(not b["batch_cases"] for b in boots), boots

            # 7. bench_prefill mode (load-once across ctx lens, auto max-ctx sizing > 4096)
            _reset_boot_log(boot_log)
            pf_json = td_path / "prefill_once.json"
            pf_args = ap.parse_args([
                "--mode", "bench_prefill",
                "--engine", str(fake_engine),
                "--prompts", str(prompts_file),
                "--prefill-ctx-lens", "512,2048,5000",
                "--lock-file", str(lock_file),
                "--json-out", str(pf_json),
            ])
            rc = mode_bench_prefill(pf_args)
            assert rc == 0, f"mode_bench_prefill load-once failed: rc={rc}"
            boots = _read_boots(boot_log)
            assert len(boots) == 1 and boots[0]["batch_cases"] is True, boots
            assert int(boots[0]["max_ctx"]) == 5064, f"expected --max-ctx 5064, got {boots[0]['max_ctx']}"
            pf_rec = json.loads(pf_json.read_text(encoding="utf-8"))
            assert pf_rec["cand"]["ok"] is True and pf_rec["cand"]["boots"] == 1
            assert set(pf_rec["cand"]["by_ctx"].keys()) == {"512", "2048", "5000"}

            # 7b. bench_prefill honors explicit --max-ctx (both direct flag and via --engine-args)
            _reset_boot_log(boot_log)
            pf_exp_args = ap.parse_args([
                "--mode", "bench_prefill",
                "--engine", str(fake_engine),
                "--prompts", str(prompts_file),
                "--prefill-ctx-lens", "256,1024",
                "--max-ctx", "8192",
                "--lock-file", str(lock_file),
            ])
            rc = mode_bench_prefill(pf_exp_args)
            assert rc == 0
            boots = _read_boots(boot_log)
            assert len(boots) == 1 and int(boots[0]["max_ctx"]) == 8192, boots

            _reset_boot_log(boot_log)
            pf_ea_args = ap.parse_args([
                "--mode", "bench_prefill",
                "--engine", str(fake_engine),
                "--prompts", str(prompts_file),
                "--prefill-ctx-lens", "256,1024",
                "--engine-args", "--max-ctx 16384",
                "--lock-file", str(lock_file),
            ])
            rc = mode_bench_prefill(pf_ea_args)
            assert rc == 0
            boots = _read_boots(boot_log)
            assert len(boots) == 1 and int(boots[0]["max_ctx"]) == 16384, boots
            assert boots[0]["argv"].count("--max-ctx") == 1, boots[0]["argv"]

            # 7c. bench_prefill (--separate-boots): 1 warmup + 3 ctx lengths = 4 boots
            _reset_boot_log(boot_log)
            pf_sep_args = ap.parse_args([
                "--mode", "bench_prefill",
                "--engine", str(fake_engine),
                "--prompts", str(prompts_file),
                "--prefill-ctx-lens", "256,512,1024",
                "--separate-boots",
                "--lock-file", str(lock_file),
            ])
            rc = mode_bench_prefill(pf_sep_args)
            assert rc == 0
            boots = _read_boots(boot_log)
            assert len(boots) == 4 and all(not b["batch_cases"] for b in boots), boots

            # 8. Needle mode (load-once & --separate-boots)
            _reset_boot_log(boot_log)
            nd_json = td_path / "needle_once.json"
            nd_args = ap.parse_args([
                "--mode", "needle",
                "--engine", str(fake_engine),
                "--prompts", str(prompts_file),
                "--needle-ctx", "8k",
                "--lock-file", str(lock_file),
                "--json-out", str(nd_json),
            ])
            rc = mode_needle(nd_args)
            assert rc == 0, f"mode_needle load-once failed: rc={rc}"
            boots = _read_boots(boot_log)
            assert len(boots) == 1 and boots[0]["batch_cases"] is True, boots
            assert int(boots[0]["max_ctx"]) == 4200 + 32 + 64, boots

            _reset_boot_log(boot_log)
            nd_sep_args = ap.parse_args([
                "--mode", "needle",
                "--engine", str(fake_engine),
                "--prompts", str(prompts_file),
                "--needle-ctx", "8k",
                "--separate-boots",
                "--lock-file", str(lock_file),
            ])
            rc = mode_needle(nd_sep_args)
            assert rc == 0
            boots = _read_boots(boot_log)
            assert len(boots) == 2 and all(not b["batch_cases"] for b in boots), boots

        print(
            "bench/harness.py --self-test PASSED "
            "(bench, interleaved A/B, quality/accuracy + fallback, bench_prefill, needle, "
            "--separate-boots, summary parser, FP64 KL/cosine/top-1 OK).",
            flush=True,
        )
        return 0
    finally:
        query_gpu_telemetry = orig_tele
        _load_needle_tokenizer = orig_tok_loader
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B GB10 Verification & Autoresearch Harness")
    ap.add_argument("--mode", choices=["quality", "accuracy", "bench", "needle", "bench_prefill"], default=None)
    ap.add_argument("--engine", type=Path, default=ROOT / "build" / "qwen4_engine")
    ap.add_argument("--model", type=Path, default=None, help="Path to .q4gb10 weight pack")
    ap.add_argument("--ple-dir", type=Path, default=ROOT / "models" / "Qwen4-35B-A3B")
    ap.add_argument("--engine-args", type=str, default="", help="Extra CLI flags passed verbatim to engine")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    ap.add_argument("--logits-dir", type=Path, default=None, help="[quality] Evaluate pre-dumped logits dir instead of invoking engine")
    ap.add_argument("--prompt-ids", type=str, default="", help="[quality] Comma-separated subset of prompt IDs")
    ap.add_argument("--quality-gen-tokens", type=int, default=0, help="[quality] Optional greedy tokens generated alongside logit dump")
    ap.add_argument("--recipe", choices=["BF16", "C", "B", "A"], default="B")
    ap.add_argument("--mtp", action="store_true", help="[bench] Report ceiling_pct against MTP k=1 32K draft ceiling")
    ap.add_argument("--reps", type=int, default=6, help="[bench] Number of warm decode samples (>=6)")
    ap.add_argument("--force-reps", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=256, help="[bench] Decode tokens per sample")
    ap.add_argument("--max-ctx", type=int, default=None, help="Explicit --max-ctx forwarded to qwen4_engine (overrides auto-sizing)")
    ap.add_argument("--prefill-chunk", type=int, default=None, help="Explicit --prefill-chunk forwarded to qwen4_engine")
    ap.add_argument("--prefill-ctx-lens", type=str, default=DEFAULT_PREFILL_CTX_LENS, help="[bench_prefill] Comma-separated context lengths")
    ap.add_argument("--prefill-reps", type=int, default=1, help="[bench_prefill] Measured repetitions per context length")
    ap.add_argument("--compare-control", type=Path, default=None, help="[bench] Interleaved ctl_a -> cand -> ctl_b binary")
    ap.add_argument("--control-model", type=Path, default=None)
    ap.add_argument("--control-args", type=str, default="")
    ap.add_argument("--needle-ctx", choices=["boundary", "8k", "32k", "all"], default="8k")
    ap.add_argument("--separate-boots", action="store_true", default=False, help="Legacy per-case cold-boot isolation (disables load-once --batch-cases)")
    ap.add_argument("--mem-cap-gib", type=float, default=112.0)
    ap.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK)
    ap.add_argument("--allow-busy", action="store_true")
    ap.add_argument("--log-tsv", action="store_true", help="[bench] Append result row to untracked results.tsv")
    ap.add_argument("--results-tsv", type=Path, default=DEFAULT_RESULTS_TSV)
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    ap.add_argument("--kl-label", type=str, default="-")
    ap.add_argument("--status", type=str, default="")
    ap.add_argument("--description", type=str, default="experiment")
    ap.add_argument("--json-out", type=str, default="")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU end-to-end self-test without GPU")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.mode:
        ap.error("--mode is required unless --self-test is passed")

    if args.mode in ("quality", "accuracy"):
        return mode_quality(args)
    if args.mode == "bench":
        return mode_bench(args)
    if args.mode == "bench_prefill":
        return mode_bench_prefill(args)
    return mode_needle(args)


if __name__ == "__main__":
    sys.exit(main())
