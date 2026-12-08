#!/usr/bin/env python3
"""Immutable Verification Oracle, Quality Evaluator & Autoresearch Benchmark Harness
for Qwen/Qwen4-35B-A3B on NVIDIA DGX Spark (GB10, sm_121a).

DO NOT MODIFY DURING AUTORESEARCH RUNS (analogous to Karpathy's prepare.py).

Supported Modes:
  1. --mode quality
     Evaluates candidate logits against bench/ref_logits/ (authoritative HF BF16 oracle)
     over the FULL 248,320-token vocabulary in FP64:
       - forward KL (mean, p95, p99, max)
       - delta NLL & PPL ratio = exp(mean(NLL_cand) - mean(NLL_ref))
       - top-1 agreement, top-1-in-ref-top-5, top-5 Jaccard
       - margin-bucketed top-1 disagreements (<0.05, 0.05-0.25, 0.25-1.0, >=1.0)
       - logit RMSE & cosine similarity, NaN/Inf check, 8-gram shingle looping check
     Can either invoke `build/qwen4_engine` OR evaluate pre-dumped `--logits-dir`.

  2. --mode bench
     Serialized via flock (/tmp/qwen4_gpu.lock), idle-GPU & AC-power checked, thermal/clock
     logged, unified-RAM watchdog enforced (default cap 112.0 GiB), >=6 warm decode samples
     over the fixed bench/prompts.json panel, optional interleaved A/B (`--compare-control`
     running ctl_a -> cand -> ctl_b), and appends one row to untracked `results.tsv`.

  3. --mode needle
     Long-context exact code retrieval across QSA sparse attention (qsa_boundary_2500,
     needle_8k_3codes, and optionally needle_32k_3codes).

Expected `build/qwen4_engine` CLI contract:
  build/qwen4_engine \\
    --model <path.q4gb10> [--ple-dir <hf_dir>] \\
    --token-ids-file <ids.txt> \\
    --max-tokens <N> [--greedy] \\
    [--eval-positions <p0,p1,...> --dump-logits <out.bin>] \\
    [--dump-tokens <out.txt>] \\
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
import fcntl
import glob
import json
import math
import os
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS = ROOT / "bench" / "prompts.json"
DEFAULT_REF_DIR = ROOT / "bench" / "ref_logits"
DEFAULT_LOCK = Path("/tmp/qwen4_gpu.lock")
DEFAULT_RESULTS_TSV = ROOT / "results.tsv"
DEFAULT_LEDGER = ROOT / "bench" / "ledger.jsonl"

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
        elif k in ("prefill_ms", "decode_ms", "prefill_tok_s", "decode_tok_s", "c1_tok_s", "mtp_accepted_per_cycle"):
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
        if eval_positions is not None and dump_logits_path is not None:
            cmd += [
                "--eval-positions", ",".join(str(p) for p in eval_positions),
                "--dump-logits", str(dump_logits_path),
            ]
        if extra_args:
            cmd.extend(extra_args)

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
                "ok": False, "error": f"timeout after {timeout_s}s", "returncode": -9,
                "wall_s": time.monotonic() - t0, "mem_peak_gib": watch.peak_gib,
                "mem_cap_tripped": watch.tripped, "stdout": stdout[-2000:], "stderr": stderr[-2000:],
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
            "wall_s": wall_s,
            "mem_peak_gib": watch.peak_gib,
            "mem_cap_tripped": False,
        })
        return data


def compute_full_vocab_metrics_fp64(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    gt_next_tokens: list[int],
) -> dict:
    """Exact full-vocab (248,320) FP64 forward KL, delta-NLL, PPL ratio, top-1/top-5, margin buckets."""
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
        r_top5 = np.argpartition(r, -5)[-5:]
        r_top5 = r_top5[np.argsort(r[r_top5])[::-1]]
        c_top5 = np.argpartition(c, -5)[-5:]
        c_top5 = c_top5[np.argsort(c[c_top5])[::-1]]

        margin = float(r[r_top5[0]] - r[r_top5[1]])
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

    all_kls = []
    all_dnlls = []
    total_pos = 0
    total_top1 = 0
    total_top1_in5 = 0
    total_confident_disagree = 0
    total_confident = 0
    flags = []
    per_prompt = {}

    lock_fd = None
    if args.logits_dir is None:
        lock_fd = open(args.lock_file, "w")
        log(f"Acquiring GPU lock {args.lock_file}...")
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

    try:
        for p in selected_prompts:
            pid = p["id"]
            ref_path = args.ref_dir / p["logits_file"]
            n_eval = len(p["eval_positions"])
            ref_logits = np.fromfile(ref_path, dtype="<f4").reshape(n_eval, vocab)
            gt_next = p["summary"]["gt_next_tokens"]

            if args.logits_dir is not None:
                cand_path = args.logits_dir / p["logits_file"]
                if not cand_path.exists():
                    log(f"ERROR: Missing candidate logits file {cand_path}")
                    return 2
                cand_logits = np.fromfile(cand_path, dtype="<f4").reshape(n_eval, vocab)
                gen_ids = []
            else:
                if args.engine is None or not args.engine.exists():
                    log(f"ERROR: Engine binary not found: {args.engine}")
                    return 2
                with tempfile.TemporaryDirectory(prefix=f"qwen4_qual_{pid}_") as tmp:
                    cand_path = Path(tmp) / p["logits_file"]
                    res = run_engine_once(
                        engine=args.engine,
                        model=args.model,
                        ple_dir=args.ple_dir,
                        token_ids=p["eval_token_ids"],
                        max_tokens=args.quality_gen_tokens,
                        greedy=True,
                        eval_positions=p["eval_positions"],
                        dump_logits_path=cand_path,
                        extra_args=shlex.split(args.engine_args) if args.engine_args else [],
                        mem_cap_gib=args.mem_cap_gib,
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
                    cand_logits = np.fromfile(cand_path, dtype="<f4").reshape(n_eval, vocab)
                    gen_ids = res.get("generated_token_ids", [])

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

    agg_kl = float(np.mean(all_kls))
    agg_dnll = float(np.mean(all_dnlls))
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
) -> dict:
    """Execute 1 warmup + reps warm decode samples on fixed prompts, returning summary metrics."""
    flags = []
    if not check_on_ac():
        flags.append("ON_BATTERY")

    tele_pre = query_gpu_telemetry()
    if not allow_busy and tele_pre["compute_apps"]:
        raise RuntimeError(f"GPU not idle before benchmark: {tele_pre['compute_apps']}")

    # Cold warmup (discarded)
    log(f"Warmup run on {engine.name} (discarded)...")
    warm = run_engine_once(
        engine=engine, model=model, ple_dir=ple_dir,
        token_ids=prompts[0]["token_ids"], max_tokens=16, greedy=True,
        extra_args=extra_args, mem_cap_gib=mem_cap_gib,
    )
    if not warm["ok"]:
        flags.append("MEM_CAP" if warm.get("mem_cap_tripped") else "REQ_FAIL")
        return {"ok": False, "error": warm["error"], "flags": flags, "mem_peak_gib": warm["mem_peak_gib"]}

    c1_samples = []
    prefill_samples = []
    peak_mem = warm["mem_peak_gib"]
    mtp_acc = []

    for i in range(reps):
        p = prompts[i % len(prompts)]
        r = run_engine_once(
            engine=engine, model=model, ple_dir=ple_dir,
            token_ids=p["token_ids"], max_tokens=max_tokens, greedy=True,
            extra_args=extra_args, mem_cap_gib=mem_cap_gib,
        )
        peak_mem = max(peak_mem, r.get("mem_peak_gib", 0.0))
        if not r["ok"]:
            flags.append("MEM_CAP" if r.get("mem_cap_tripped") else "REQ_FAIL")
            return {"ok": False, "error": r["error"], "flags": flags, "mem_peak_gib": peak_mem}
        if is_looping_tokens(r.get("generated_token_ids", [])):
            flags.append(f"LOOP:{p['id']}")
        if r.get("decode_tok_s"):
            c1_samples.append(round(float(r["decode_tok_s"]), 2))
        if r.get("prefill_tok_s"):
            prefill_samples.append(round(float(r["prefill_tok_s"]), 1))
        if r.get("mtp_accepted_per_cycle"):
            mtp_acc.append(float(r["mtp_accepted_per_cycle"]))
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

    lock_fd = open(args.lock_file, "w")
    log(f"Acquiring GPU lock {args.lock_file}...")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        if args.compare_control is not None:
            log("=== Interleaved A/B Benchmark: ctl_a -> cand -> ctl_b ===")
            ctl_a = _run_bench_panel(args.compare_control, args.control_model or args.model, args.ple_dir, std_prompts, args.reps, args.max_tokens, ctl_extra, args.mem_cap_gib, args.allow_busy)
            cand  = _run_bench_panel(args.engine, args.model, args.ple_dir, std_prompts, args.reps, args.max_tokens, extra, args.mem_cap_gib, args.allow_busy)
            ctl_b = _run_bench_panel(args.compare_control, args.control_model or args.model, args.ple_dir, std_prompts, args.reps, args.max_tokens, ctl_extra, args.mem_cap_gib, args.allow_busy)

            ctl_max_c1 = max(ctl_a.get("c1_decode_tok_s", 0.0), ctl_b.get("c1_decode_tok_s", 0.0))
            ctl_min_pf = min(ctl_a.get("prefill_tok_s", 0.0), ctl_b.get("prefill_tok_s", 0.0))
            beats_c1 = cand.get("ok") and cand["c1_decode_tok_s"] > ctl_max_c1
            no_pf_regress = (ctl_min_pf == 0.0) or (cand.get("prefill_tok_s", 0.0) >= 0.97 * ctl_min_pf)
            ab_pass = bool(beats_c1 and no_pf_regress)
            record = {"mode": "ab", "ctl_a": ctl_a, "cand": cand, "ctl_b": ctl_b, "ab_pass": ab_pass}
        else:
            cand = _run_bench_panel(args.engine, args.model, args.ple_dir, std_prompts, args.reps, args.max_tokens, extra, args.mem_cap_gib, args.allow_busy)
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

    print("---")
    print(f"bench_ok:         {'true' if cand.get('ok') else 'false'}")
    print(f"c1_decode_tok_s:  {c1:.2f}")
    print(f"prefill_tok_s:    {pf:.1f}")
    print(f"ceiling_tok_s:    {ceiling:.2f}")
    print(f"ceiling_pct:      {ceil_pct:.1f}%")
    print(f"mem_peak_gib:     {mem_gib:.2f}")
    if cand.get("mtp_accepted_mean") is not None:
        print(f"mtp_accept_mean:  {cand['mtp_accepted_mean']:.3f}")
    if ab_pass is not None:
        print(f"ctl_a_c1_tok_s:   {record['ctl_a'].get('c1_decode_tok_s', 0.0):.2f}")
        print(f"ctl_b_c1_tok_s:   {record['ctl_b'].get('c1_decode_tok_s', 0.0):.2f}")
        print(f"ab_verdict:       {'PASS' if ab_pass else 'REJECT'}")
    post = cand.get("telemetry_post", {})
    print(f"gpu_temp_c:       {post.get('temp_c')}")
    print(f"gpu_sm_mhz:       {post.get('sm_mhz')}")
    print(f"flags:            {','.join(flags) if flags else 'NONE'}")

    return 0 if cand.get("ok") and (ab_pass is None or ab_pass) else 1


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

    # Load Qwen4 tokenizer to decode engine's output token IDs to text
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(prompts_doc["model_dir"], trust_remote_code=True)
    extra = shlex.split(args.engine_args) if args.engine_args else []

    total_needles = 0
    found_needles = 0
    all_ok = True
    peak_mem = 0.0

    lock_fd = open(args.lock_file, "w")
    log(f"Acquiring GPU lock {args.lock_file}...")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        for p in targets:
            log(f"Running needle test '{p['id']}' ({p['num_tokens']} tok, needles={p['expected_needles']})...")
            res = run_engine_once(
                engine=args.engine, model=args.model, ple_dir=args.ple_dir,
                token_ids=p["token_ids"], max_tokens=p.get("recommended_max_tokens", 128),
                greedy=True, extra_args=extra, mem_cap_gib=args.mem_cap_gib,
            )
            peak_mem = max(peak_mem, res.get("mem_peak_gib", 0.0))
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
    print("---")
    print(f"needle_pass:      {'true' if passed else 'false'}")
    print(f"needle_score:     {found_needles}/{total_needles}")
    print(f"mem_peak_gib:     {peak_mem:.2f}")
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B GB10 Verification & Autoresearch Harness")
    ap.add_argument("--mode", required=True, choices=["quality", "bench", "needle"])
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
    ap.add_argument("--compare-control", type=Path, default=None, help="[bench] Interleaved ctl_a -> cand -> ctl_b binary")
    ap.add_argument("--control-model", type=Path, default=None)
    ap.add_argument("--control-args", type=str, default="")
    ap.add_argument("--needle-ctx", choices=["boundary", "8k", "32k", "all"], default="8k")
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
    args = ap.parse_args()

    if args.mode == "quality":
        return mode_quality(args)
    if args.mode == "bench":
        return mode_bench(args)
    return mode_needle(args)


if __name__ == "__main__":
    sys.exit(main())
