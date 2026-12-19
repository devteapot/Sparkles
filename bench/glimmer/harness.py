#!/usr/bin/env python3
"""
Autoresearch Benchmark & Interleaved A/B Harness for Muse-Glimmer-1.5-30B
(`build/glimmer_engine`, `--arch glimmer`) on NVIDIA DGX Spark (GB10, sm_121a).

Stdlib-only Python 3 (zero numpy/torch dependency so it runs in any host Python).

Modes:
  1. --mode bench
     Loads each engine binary ONCE per leg using `--batch-cases <manifest.json>`
     (warmup + `reps` measurements over `bench/glimmer/prompts.json`, zero cold
     reloads between prompts/reps) under a 112.0 GiB unified-memory watchdog, with
     optional interleaved A/B (`ctl_a -> cand -> ctl_b`) against
     `--compare-control build/glimmer_engine.best`.
     Records cold `load_s` once per leg alongside steady-state `prefill_tok_s`,
     `c1_decode_tok_s`, `avg_accepted_len`, and `ab_verdict`.
     Admits a candidate (`ab_verdict: PASS`) only when:
       - cand c1_decode_tok_s > max(ctl_a, ctl_b)
       - cand prefill_tok_s >= 0.97 * mean(ctl_a, ctl_b) (<= 3% regression)
       - cand peak unified RAM <= 112.0 GiB
  2. --mode quality
     Evaluates candidate FP32 logits from `build/glimmer_engine` (load-once
     `--batch-cases`) against reference FP32 logits (`--ref-dir`) in exact FP64
     (forward KL, top-1 agreement, max abs diff).
  3. --self-test
     Pure-CPU verification of `--batch-cases` manifest construction, batch summary
     parsing, interleaved A/B verdict logic, CLI command builder, prompt panel
     expansion, telemetry parser, and FP64 KL evaluator.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ENGINE = ROOT / "build" / "glimmer_engine"
DEFAULT_MODEL = ROOT / "models" / "Muse-Glimmer-1.5-30B-NVFP4"
DEFAULT_PROMPTS = ROOT / "bench" / "glimmer" / "prompts.json"
DEFAULT_RESULTS_TSV = ROOT / "results_glimmer.tsv"
WARMUP_CASE_NAME = "__warmup__"

# Measured Split-BW + Graph short-ctx ceilings from bench/glimmer/THEORY.md (tok/s)
CEILINGS_TOK_S: dict[str, float] = {
    "bf16": 4.80,
    "nvfp4": 17.03,
    "nvfp4_dflash": 88.80,
}

QUALITY_GATES: dict[str, dict[str, float]] = {
    "bf16": {"max_kl": 0.0005, "min_top1": 0.995},
    "nvfp4": {"max_kl": 0.0050, "min_top1": 0.980},
    "nvfp4_dflash": {"max_kl": 0.0050, "min_top1": 0.980},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git_short_rev() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "nogit00"


def read_meminfo_gib() -> tuple[float, float]:
    total_kb = 0
    avail_kb = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
    except OSError:
        return 0.0, 0.0
    return total_kb / (1024.0 * 1024.0), avail_kb / (1024.0 * 1024.0)


class UnifiedMemWatchdog(threading.Thread):
    def __init__(self, proc: subprocess.Popen, cap_gib: float = 112.0, poll_s: float = 0.25):
        super().__init__(daemon=True)
        self.proc = proc
        self.cap_gib = cap_gib
        self.poll_s = poll_s
        self.stop_ev = threading.Event()
        self.peak_used_gib = 0.0
        self.breached = False

    def run(self) -> None:
        while not self.stop_ev.is_set():
            tot, avail = read_meminfo_gib()
            used = max(0.0, tot - avail)
            if used > self.peak_used_gib:
                self.peak_used_gib = used
            if self.cap_gib > 0.0 and used > self.cap_gib and self.proc.poll() is None:
                self.breached = True
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                break
            self.stop_ev.wait(self.poll_s)


def run_engine_cmd(
    cmd: list[str],
    cap_gib: float = 112.0,
    timeout_s: float = 600.0,
) -> tuple[int, str, str, float, bool]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    wd = UnifiedMemWatchdog(proc, cap_gib=cap_gib)
    wd.start()
    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        out, err = proc.communicate()
        rc = -9
    finally:
        wd.stop_ev.set()
        wd.join(timeout=2.0)
    return rc, out, err, wd.peak_used_gib, wd.breached


def parse_engine_output(stdout: str, bench_json_path: Path | None = None) -> dict[str, Any]:
    res: dict[str, Any] = {}
    if bench_json_path is not None and bench_json_path.exists():
        try:
            res.update(json.loads(bench_json_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if k in ("prefill_tokens", "decode_tokens"):
            try:
                res[k] = int(v)
            except ValueError:
                pass
        elif k in ("prefill_ms", "decode_ms", "load_s", "gpu_gb", "prefill_tok_s", "decode_tok_s"):
            try:
                res[k] = float(v)
            except ValueError:
                pass
        elif k == "generated_token_ids":
            res[k] = [int(x) for x in v.split() if x.lstrip("-").isdigit()]
    return res


def expand_prompt_panel(prompts_doc: dict[str, Any], reps: int) -> list[dict[str, Any]]:
    """Expand prompts.json into exactly `reps` deterministic prompt entries."""
    base = prompts_doc.get("prompts") or prompts_doc.get("standard_prompts") or []
    if not base:
        raise ValueError("prompts.json contains no prompts")
    n = max(1, int(reps))
    panel: list[dict[str, Any]] = []
    for i in range(n):
        src = dict(base[i % len(base)])
        src["rep_index"] = i
        panel.append(src)
    return panel


def build_engine_cmd(
    engine: Path,
    model: Path,
    prompt_entry: dict[str, Any],
    *,
    max_tokens: int,
    max_ctx: int,
    prefill_chunk: int,
    bench_json: Path,
    extra_args: list[str],
    token_ids_file: Path | None = None,
) -> list[str]:
    cmd: list[str] = [
        str(engine),
        "--model",
        str(model),
        "--max-tokens",
        str(int(max_tokens)),
        "--max-ctx",
        str(int(max_ctx)),
        "--prefill-chunk",
        str(int(prefill_chunk)),
        "--greedy",
        "--bench-json",
        str(bench_json),
    ]
    tok_ids = prompt_entry.get("token_ids") or []
    if tok_ids and token_ids_file is not None:
        cmd.extend(["--token-ids-file", str(token_ids_file)])
    else:
        prompt_text = str(prompt_entry.get("prompt") or "Hello, Muse-Glimmer!")
        cmd.extend(["--prompt", prompt_text])
    cmd.extend(extra_args)
    return cmd


def _make_batch_case_entry(
    name: str,
    prompt_entry: dict[str, Any],
    *,
    max_tokens: int,
) -> dict[str, Any]:
    case: dict[str, Any] = {
        "name": name,
        "raw_prompt": bool(prompt_entry.get("raw_prompt", False)),
        "max_tokens": int(max_tokens),
        "greedy": True,
        "temp": 0.0,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.0,
        "seed": int(prompt_entry.get("seed", 42)),
    }
    tok_ids = prompt_entry.get("token_ids") or []
    if tok_ids:
        case["token_ids"] = [int(x) for x in tok_ids]
    else:
        case["prompt"] = str(prompt_entry.get("prompt") or "Hello, Muse-Glimmer!")

    for opt_key in (
        "prefill_only",
        "no_dflash",
        "no_dflash2",
        "no_lm_head_q2",
        "dflash2_draft_len",
        "ignore_eos",
        "logprobs_top_k",
        "dump_logprobs",
        "dump_tokens",
        "eval_positions",
        "dump_logits",
    ):
        if opt_key in prompt_entry and prompt_entry[opt_key] is not None:
            case[opt_key] = prompt_entry[opt_key]
    return case


def build_batch_manifest(
    panel: list[dict[str, Any]],
    *,
    max_tokens: int,
    summary_out: Path | None = None,
    include_warmup: bool = True,
    warmup_max_tokens: int | None = None,
) -> dict[str, Any]:
    """Build a load-once `--batch-cases` JSON manifest for a benchmark panel."""
    if not panel:
        raise ValueError("benchmark panel must be non-empty")

    cases: list[dict[str, Any]] = []
    if include_warmup:
        if warmup_max_tokens is not None:
            w_toks = max(0, int(warmup_max_tokens))
        else:
            w_toks = min(int(max_tokens), 16) if int(max_tokens) > 0 else 0
        cases.append(_make_batch_case_entry(WARMUP_CASE_NAME, panel[0], max_tokens=w_toks))

    for idx, p in enumerate(panel):
        pid = f"{p.get('id', 'p')}_{idx}"
        cases.append(_make_batch_case_entry(pid, p, max_tokens=max_tokens))

    manifest: dict[str, Any] = {"cases": cases}
    if summary_out is not None:
        manifest["summary_out"] = str(summary_out)
    return manifest


def build_batch_engine_cmd(
    engine: Path,
    model: Path,
    batch_manifest: Path,
    *,
    max_ctx: int,
    prefill_chunk: int,
    extra_args: list[str],
    summary_json: Path | None = None,
) -> list[str]:
    """Build a single load-once `glimmer_engine --batch-cases` invocation."""
    cmd: list[str] = [
        str(engine),
        "--model",
        str(model),
        "--batch-cases",
        str(batch_manifest),
        "--max-ctx",
        str(int(max_ctx)),
        "--prefill-chunk",
        str(int(prefill_chunk)),
    ]
    if summary_json is not None:
        cmd.extend(["--bench-json", str(summary_json)])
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


def parse_batch_summary(
    stdout: str,
    summary_json_path: Path | None = None,
) -> dict[str, Any]:
    """Parse `--batch-cases` summary JSON (merging shared core/batch_cases.h summary + Glimmer stdout telemetry)."""
    file_doc: dict[str, Any] | None = None
    if summary_json_path is not None and summary_json_path.exists():
        try:
            parsed = json.loads(summary_json_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                file_doc = parsed
        except Exception:
            file_doc = None

    stdout_doc = _extract_json_dict(stdout)
    doc: dict[str, Any] | None = None
    if file_doc is not None and stdout_doc is not None:
        # Merge shared core/batch_cases.h summary with Glimmer-specific telemetry emitted on stdout.
        doc = dict(stdout_doc)
        doc.update(file_doc)
        for k in ("gpu_gb", "warmup_ms", "q2_fallbacks", "suffix_hits", "suffix_accepted", "lazy_graph_captures"):
            if k not in file_doc and k in stdout_doc:
                doc[k] = stdout_doc[k]
        stdout_by_name = {
            str(c.get("name", "")): c
            for c in (stdout_doc.get("cases") or [])
            if isinstance(c, dict)
        }
        merged_cases: list[dict[str, Any]] = []
        for c in (file_doc.get("cases") or []):
            if not isinstance(c, dict):
                continue
            mc = dict(stdout_by_name.get(str(c.get("name", "")), {}))
            mc.update(c)
            merged_cases.append(mc)
        doc["cases"] = merged_cases
    elif file_doc is not None:
        doc = file_doc
    else:
        doc = stdout_doc

    if doc is None:
        return {
            "ok": False,
            "reps": 0,
            "c1_decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "avg_accepted_len": 0.0,
            "dflash2_rounds": 0,
            "load_s": 0.0,
            "gpu_gb": 0.0,
            "warmup_ms": 0.0,
            "cases": [],
        }

    raw_cases = doc.get("cases") or []
    measured_cases: list[dict[str, Any]] = []
    dec_rates: list[float] = []
    pref_rates: list[float] = []
    total_df2_rounds = 0
    weighted_acc_sum = 0.0

    for c in raw_cases:
        if not isinstance(c, dict):
            continue
        cname = str(c.get("name", ""))
        if cname == WARMUP_CASE_NAME or cname.startswith("__warmup"):
            continue
        measured_cases.append(c)

        dec_tok_s = float(c.get("decode_tok_s", 0.0))
        if dec_tok_s <= 0.0:
            dec_ms = float(c.get("decode_ms", 0.0))
            gen_cnt = int(c.get("generated_tokens", c.get("gen_tokens", 0)))
            dec_toks = int(c.get("decode_tokens", max(0, gen_cnt - 1)))
            if dec_ms > 0.0 and dec_toks > 0:
                dec_tok_s = float(dec_toks) / (dec_ms / 1000.0)
        if dec_tok_s > 0.0:
            dec_rates.append(dec_tok_s)

        pref_tok_s = float(c.get("prefill_tok_s", 0.0))
        if pref_tok_s <= 0.0:
            pref_ms = float(c.get("prefill_ms", 0.0))
            pref_toks = int(c.get("prompt_tokens", 0))
            if pref_ms > 0.0 and pref_toks > 0:
                pref_tok_s = float(pref_toks) / (pref_ms / 1000.0)
        if pref_tok_s > 0.0:
            pref_rates.append(pref_tok_s)

        rounds = int(c.get("dflash2_rounds", 0))
        if rounds > 0:
            total_df2_rounds += rounds
            weighted_acc_sum += float(c.get("dflash2_avg_accepted", 0.0)) * float(rounds)

    avg_accepted_len = (weighted_acc_sum / float(total_df2_rounds)) if total_df2_rounds > 0 else 0.0
    return {
        "ok": bool(dec_rates),
        "reps": len(dec_rates),
        "c1_decode_tok_s": statistics.median(dec_rates) if dec_rates else 0.0,
        "prefill_tok_s": statistics.median(pref_rates) if pref_rates else 0.0,
        "avg_accepted_len": avg_accepted_len,
        "dflash2_rounds": total_df2_rounds,
        "load_s": float(doc.get("load_s", 0.0)),
        "gpu_gb": float(doc.get("gpu_gb", 0.0)),
        "warmup_ms": float(doc.get("warmup_ms", 0.0)),
        "cases": measured_cases,
    }


def evaluate_ab_verdict(
    ctl_a: dict[str, Any],
    cand: dict[str, Any],
    ctl_b: dict[str, Any],
    *,
    max_prefill_regress: float = 0.03,
    mem_cap_gib: float = 112.0,
) -> dict[str, Any]:
    """
    Evaluate interleaved A/B benchmark (`ctl_a -> cand -> ctl_b`).

    PASS requires ALL of:
      1. ctl_a, cand, and ctl_b all succeeded (`ok == True`)
      2. cand c1_decode_tok_s strictly beats BOTH ctl_a and ctl_b
      3. cand prefill_tok_s does not regress by more than `max_prefill_regress` (3%) vs mean(ctl_a, ctl_b)
      4. cand mem_peak_gib <= mem_cap_gib (112.0 GiB GB10 operational cap)
    """
    if not (ctl_a.get("ok") and cand.get("ok") and ctl_b.get("ok")):
        return {
            "verdict": "FAIL",
            "reason": "run_failed",
            "beats_both": False,
            "prefill_ok": False,
            "mem_ok": False,
            "decode_gain_pct": 0.0,
            "prefill_delta_pct": 0.0,
            "ctl_decode_mean": 0.0,
            "ctl_prefill_mean": 0.0,
        }

    ca_dec = float(ctl_a["c1_decode_tok_s"])
    cb_dec = float(ctl_b["c1_decode_tok_s"])
    cd_dec = float(cand["c1_decode_tok_s"])

    ca_pre = float(ctl_a.get("prefill_tok_s", 0.0))
    cb_pre = float(ctl_b.get("prefill_tok_s", 0.0))
    cd_pre = float(cand.get("prefill_tok_s", 0.0))

    ctl_dec_mean = 0.5 * (ca_dec + cb_dec)
    ctl_dec_max = max(ca_dec, cb_dec)
    ctl_pre_mean = 0.5 * (ca_pre + cb_pre)

    decode_gain_pct = ((cd_dec - ctl_dec_mean) / ctl_dec_mean * 100.0) if ctl_dec_mean > 0.0 else 0.0
    prefill_delta_pct = ((cd_pre - ctl_pre_mean) / ctl_pre_mean * 100.0) if ctl_pre_mean > 0.0 else 0.0

    beats_both = cd_dec > ctl_dec_max
    prefill_ok = (ctl_pre_mean <= 0.0) or (cd_pre >= (1.0 - max_prefill_regress) * ctl_pre_mean)
    mem_peak = float(cand.get("mem_peak_gib", 0.0))
    mem_ok = (mem_cap_gib <= 0.0) or (mem_peak <= mem_cap_gib)

    reasons: list[str] = []
    if not beats_both:
        reasons.append("did_not_beat_both_controls")
    if not prefill_ok:
        reasons.append("prefill_regression_exceeded")
    if not mem_ok:
        reasons.append("mem_cap_exceeded")

    verdict = "PASS" if not reasons else "FAIL"
    return {
        "verdict": verdict,
        "reason": "none" if not reasons else ",".join(reasons),
        "beats_both": beats_both,
        "prefill_ok": prefill_ok,
        "mem_ok": mem_ok,
        "decode_gain_pct": round(decode_gain_pct, 3),
        "prefill_delta_pct": round(prefill_delta_pct, 3),
        "ctl_decode_mean": round(ctl_dec_mean, 4),
        "ctl_decode_max": round(ctl_dec_max, 4),
        "ctl_prefill_mean": round(ctl_pre_mean, 2),
    }


def compute_kl_and_top1_fp64(ref_logits: list[float], cand_logits: list[float]) -> dict[str, Any]:
    """Pure-Python FP64 forward KL(p_ref || p_cand), max_abs_diff, and top-1 match for one vocab row."""
    n = len(ref_logits)
    assert n == len(cand_logits) and n > 0
    if not all(math.isfinite(x) for x in cand_logits):
        return {"finite": False, "kl": float("inf"), "max_abs": float("inf"), "top1_match": False}

    max_r = max(ref_logits)
    max_c = max(cand_logits)
    sum_r = sum(math.exp(x - max_r) for x in ref_logits)
    sum_c = sum(math.exp(x - max_c) for x in cand_logits)
    lse_r = max_r + math.log(sum_r)
    lse_c = max_c + math.log(sum_c)

    kl = 0.0
    max_abs = 0.0
    best_r_i = 0
    best_c_i = 0
    best_r_v = ref_logits[0]
    best_c_v = cand_logits[0]

    for i in range(n):
        vr = ref_logits[i]
        vc = cand_logits[i]
        if vr > best_r_v:
            best_r_v = vr
            best_r_i = i
        if vc > best_c_v:
            best_c_v = vc
            best_c_i = i
        d = abs(vc - vr)
        if d > max_abs:
            max_abs = d
        lpr = vr - lse_r
        lpc = vc - lse_c
        kl += math.exp(lpr) * (lpr - lpc)

    return {
        "finite": True,
        "kl": max(0.0, kl),
        "max_abs": max_abs,
        "top1_match": best_r_i == best_c_i,
    }


def run_bench_panel(
    engine: Path,
    model: Path,
    panel: list[dict[str, Any]],
    *,
    max_tokens: int,
    max_ctx: int,
    prefill_chunk: int,
    extra_args: list[str],
    cap_gib: float,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="glimmer_bench_") as td:
        td_path = Path(td)
        manifest_path = td_path / "batch_cases.json"
        summary_path = td_path / "batch_summary.json"
        manifest = build_batch_manifest(
            panel,
            max_tokens=max_tokens,
            summary_out=summary_path,
            include_warmup=True,
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        cmd = build_batch_engine_cmd(
            engine,
            model,
            manifest_path,
            max_ctx=max_ctx,
            prefill_chunk=prefill_chunk,
            extra_args=extra_args,
        )
        timeout_s = max(600.0, 120.0 + 60.0 * len(panel))
        rc, out, err, pmem, breached = run_engine_cmd(cmd, cap_gib=cap_gib, timeout_s=timeout_s)
        if rc != 0 or breached:
            return {"ok": False, "err": f"rc={rc} breached={breached} {err[-240:]}"}

        parsed = parse_batch_summary(out, summary_path)
        parsed["mem_peak_gib"] = pmem
        if not parsed.get("ok"):
            return {"ok": False, "err": f"invalid_batch_summary {err[-240:]}"}
        return parsed


def mode_bench(args: argparse.Namespace) -> int:
    prompts_doc = json.loads(args.prompts.read_text(encoding="utf-8"))
    panel = expand_prompt_panel(prompts_doc, args.reps)
    extra_str = " ".join(s for s in (args.extra_args, args.engine_args) if s).strip()
    extra_args = shlex.split(extra_str) if extra_str else []
    ceiling = CEILINGS_TOK_S[args.recipe]

    if args.compare_control is not None:
        log(f"Running interleaved A/B ({args.reps} reps): ctl_a -> cand -> ctl_b")
        ctl_a = run_bench_panel(
            args.compare_control,
            args.model,
            panel,
            max_tokens=args.max_tokens,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
            extra_args=extra_args,
            cap_gib=args.mem_cap_gib,
        )
        cand = run_bench_panel(
            args.engine,
            args.model,
            panel,
            max_tokens=args.max_tokens,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
            extra_args=extra_args,
            cap_gib=args.mem_cap_gib,
        )
        ctl_b = run_bench_panel(
            args.compare_control,
            args.model,
            panel,
            max_tokens=args.max_tokens,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
            extra_args=extra_args,
            cap_gib=args.mem_cap_gib,
        )
        ab = evaluate_ab_verdict(ctl_a, cand, ctl_b, mem_cap_gib=args.mem_cap_gib)
        if not (ctl_a.get("ok") and cand.get("ok") and ctl_b.get("ok")):
            print("bench_ok: false")
            print(f"ab_verdict: FAIL")
            print(f"flags: ctl_a={ctl_a.get('err')} cand={cand.get('err')} ctl_b={ctl_b.get('err')}")
            return 1
        verdict = ab["verdict"]
        flags = ab["reason"]
    else:
        cand = run_bench_panel(
            args.engine,
            args.model,
            panel,
            max_tokens=args.max_tokens,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
            extra_args=extra_args,
            cap_gib=args.mem_cap_gib,
        )
        if not cand.get("ok"):
            print("bench_ok: false")
            print(f"flags: {cand.get('err')}")
            return 1
        ab = None
        verdict = "SINGLE"
        flags = "none" if cand["mem_peak_gib"] <= args.mem_cap_gib else "mem_cap_exceeded"

    ceil_pct = 100.0 * cand["c1_decode_tok_s"] / ceiling
    print("bench_ok: true")
    print(f"c1_decode_tok_s: {cand['c1_decode_tok_s']:.2f}")
    print(f"prefill_tok_s: {cand['prefill_tok_s']:.1f}")
    print(f"avg_accepted_len: {cand.get('avg_accepted_len', 0.0):.3f}")
    print(f"ceiling_pct: {ceil_pct:.1f}%")
    print(f"mem_peak_gib: {cand['mem_peak_gib']:.2f}")
    print(f"gpu_gb: {cand['gpu_gb']:.2f}")
    print(f"load_s: {cand['load_s']:.2f}")
    if ab is not None:
        print(f"ctl_a_decode_tok_s: {ctl_a['c1_decode_tok_s']:.2f}")
        print(f"ctl_b_decode_tok_s: {ctl_b['c1_decode_tok_s']:.2f}")
        print(f"ctl_a_prefill_tok_s: {ctl_a['prefill_tok_s']:.1f}")
        print(f"ctl_b_prefill_tok_s: {ctl_b['prefill_tok_s']:.1f}")
        print(f"ctl_a_avg_accepted_len: {ctl_a.get('avg_accepted_len', 0.0):.3f}")
        print(f"ctl_b_avg_accepted_len: {ctl_b.get('avg_accepted_len', 0.0):.3f}")
        print(f"ctl_a_load_s: {ctl_a['load_s']:.2f}")
        print(f"cand_load_s: {cand['load_s']:.2f}")
        print(f"ctl_b_load_s: {ctl_b['load_s']:.2f}")
        print(f"decode_gain_pct: {ab['decode_gain_pct']:+.2f}%")
        print(f"prefill_delta_pct: {ab['prefill_delta_pct']:+.2f}%")
    print(f"ab_verdict: {verdict}")
    print(f"flags: {flags}")

    if args.log_tsv:
        tsv = args.results_tsv
        if not tsv.exists():
            tsv.write_text(
                "commit\tc1_tok_s\tprefill_tok_s\tkl_mean\tmem_gb\tceiling_pct\tstatus\tdescription\n",
                encoding="utf-8",
            )
        status = "keep" if verdict in ("PASS", "SINGLE") and flags == "none" else "discard"
        with open(tsv, "a", encoding="utf-8") as f:
            f.write(
                f"{git_short_rev()}\t{cand['c1_decode_tok_s']:.2f}\t{cand['prefill_tok_s']:.1f}\t"
                f"{args.kl_label}\t{cand['mem_peak_gib']:.2f}\t{ceil_pct:.1f}%\t{status}\t{args.description}\n"
            )
    return 0 if (verdict in ("PASS", "SINGLE") and flags == "none") else 1


def mode_quality(args: argparse.Namespace) -> int:
    if args.ref_dir is None:
        raise ValueError("--ref-dir is required for --mode quality")
    manifest = json.loads((args.ref_dir / "manifest.json").read_text(encoding="utf-8"))
    gate = QUALITY_GATES[args.recipe]
    extra_str = " ".join(s for s in (args.extra_args, args.engine_args) if s).strip()
    extra_args = shlex.split(extra_str) if extra_str else []

    all_kl: list[float] = []
    top1_ok = 0
    top1_tot = 0
    max_abs = 0.0
    flags: list[str] = []

    with tempfile.TemporaryDirectory(prefix="glimmer_qual_") as td:
        td_path = Path(td)
        prompts_list = manifest.get("prompts") or []
        qual_cases: list[dict[str, Any]] = []
        cand_bins: list[tuple[dict[str, Any], Path]] = []
        for p in prompts_list:
            pid = p["id"]
            cand_bin = td_path / f"{pid}.cand.bin"
            cand_bins.append((p, cand_bin))
            qual_cases.append(
                {
                    "name": pid,
                    "token_ids": [int(x) for x in p["token_ids"]],
                    "max_tokens": max(1, len(p.get("greedy_ids") or [1])),
                    "greedy": True,
                    "temp": 0.0,
                    "temperature": 0.0,
                    "eval_positions": [int(x) for x in p["eval_positions"]],
                    "dump_logits": str(cand_bin),
                    "prefill_only": True,
                    "no_dflash2": True,
                    "no_lm_head_q2": True,
                }
            )

        if qual_cases:
            summary_path = td_path / "quality_summary.json"
            batch_path = td_path / "quality_cases.json"
            batch_path.write_text(
                json.dumps({"summary_out": str(summary_path), "cases": qual_cases}, indent=2) + "\n",
                encoding="utf-8",
            )
            cmd = build_batch_engine_cmd(
                args.engine,
                args.model,
                batch_path,
                max_ctx=args.max_ctx,
                prefill_chunk=args.prefill_chunk,
                extra_args=extra_args,
            )
            rc, _out, err, _pmem, breached = run_engine_cmd(
                cmd,
                cap_gib=args.mem_cap_gib,
                timeout_s=max(600.0, 120.0 + 60.0 * len(qual_cases)),
            )
            if rc != 0 or breached:
                flags.append(f"engine_fail:batch:rc={rc}:breached={breached}")
                log(f"ERROR on quality batch: rc={rc} stderr={err[-300:]}")
            else:
                for p, cand_bin in cand_bins:
                    pid = p["id"]
                    if not cand_bin.exists():
                        flags.append(f"missing_logits:{pid}")
                        break
                    eval_pos = p["eval_positions"]
                    vocab_size = int(p["vocab_size"])
                    ref_bytes = (args.ref_dir / p["logits_file"]).read_bytes()
                    expected_floats = len(eval_pos) * vocab_size
                    ref_vals = list(struct.unpack(f"<{expected_floats}f", ref_bytes))
                    cand_bytes = cand_bin.read_bytes()
                    cand_vals = list(struct.unpack(f"<{expected_floats}f", cand_bytes))
                    for r in range(len(eval_pos)):
                        s = r * vocab_size
                        ev = compute_kl_and_top1_fp64(
                            ref_vals[s : s + vocab_size],
                            cand_vals[s : s + vocab_size],
                        )
                        if not ev["finite"]:
                            flags.append(f"nan_inf:{pid}:{r}")
                            break
                        all_kl.append(ev["kl"])
                        max_abs = max(max_abs, ev["max_abs"])
                        top1_ok += 1 if ev["top1_match"] else 0
                        top1_tot += 1

    if flags or top1_tot == 0:
        print("quality_pass: false")
        print(f"flags: {','.join(flags) if flags else 'no_eval'}")
        return 1

    kl_mean = statistics.mean(all_kl)
    kl_max = max(all_kl)
    top1_agree = top1_ok / top1_tot
    passed = (kl_mean <= gate["max_kl"]) and (top1_agree >= gate["min_top1"])
    print(f"quality_pass: {'true' if passed else 'false'}")
    print(f"kl_mean: {kl_mean:.6f}")
    print(f"kl_max: {kl_max:.6f}")
    print(f"top1_agree: {top1_agree:.4f}")
    print(f"logit_max_abs: {max_abs:.6f}")
    print(f"flags: {'none' if passed else 'gate_failed'}")
    return 0 if passed else 1


def run_self_test() -> int:
    # 1. Interleaved A/B verdict logic
    ctl_a = {"ok": True, "c1_decode_tok_s": 15.10, "prefill_tok_s": 4200.0, "mem_peak_gib": 22.0}
    ctl_b = {"ok": True, "c1_decode_tok_s": 15.30, "prefill_tok_s": 4180.0, "mem_peak_gib": 22.1}

    # 1a. Clear PASS: beats both ctl_a and ctl_b, prefill within -3%, mem <= 112 GiB
    cand_pass = {"ok": True, "c1_decode_tok_s": 15.85, "prefill_tok_s": 4100.0, "mem_peak_gib": 22.5}
    ab = evaluate_ab_verdict(ctl_a, cand_pass, ctl_b)
    assert ab["verdict"] == "PASS" and ab["beats_both"] and ab["prefill_ok"] and ab["mem_ok"], ab

    # 1b. FAIL: beats ctl_a and mean (15.20), but fails to beat ctl_b (15.30) -> thermal drift guard!
    cand_drift = {"ok": True, "c1_decode_tok_s": 15.25, "prefill_tok_s": 4250.0, "mem_peak_gib": 22.0}
    ab_drift = evaluate_ab_verdict(ctl_a, cand_drift, ctl_b)
    assert ab_drift["verdict"] == "FAIL" and "did_not_beat_both_controls" in ab_drift["reason"], ab_drift

    # 1c. FAIL: beats both on decode, but prefill regresses > 3% (4000 < 0.97 * 4190 = 4064.3)
    cand_pref_reg = {"ok": True, "c1_decode_tok_s": 16.10, "prefill_tok_s": 4000.0, "mem_peak_gib": 22.0}
    ab_pref = evaluate_ab_verdict(ctl_a, cand_pref_reg, ctl_b)
    assert ab_pref["verdict"] == "FAIL" and "prefill_regression_exceeded" in ab_pref["reason"], ab_pref

    # 1d. FAIL: exceeds 112.0 GiB unified memory cap
    cand_oom = {"ok": True, "c1_decode_tok_s": 16.50, "prefill_tok_s": 4300.0, "mem_peak_gib": 113.5}
    ab_oom = evaluate_ab_verdict(ctl_a, cand_oom, ctl_b)
    assert ab_oom["verdict"] == "FAIL" and "mem_cap_exceeded" in ab_oom["reason"], ab_oom

    # 1e. FAIL: control run crashed
    ab_err = evaluate_ab_verdict({"ok": False, "err": "crash"}, cand_pass, ctl_b)
    assert ab_err["verdict"] == "FAIL" and ab_err["reason"] == "run_failed", ab_err

    # 2. Prompt panel expansion over repo's bench/glimmer/prompts.json
    prompts_doc = json.loads(DEFAULT_PROMPTS.read_text(encoding="utf-8"))
    panel = expand_prompt_panel(prompts_doc, reps=6)
    assert len(panel) == 6 and panel[0]["id"] == "factual_prose" and panel[4]["id"] == "factual_prose"

    # 3. Legacy single-run command builder & output parser
    with tempfile.TemporaryDirectory(prefix="glimmer_selftest_") as td:
        td_path = Path(td)
        fake_json = td_path / "fake.json"
        fake_json2 = td_path / "fake2.json"
        fake_ids = td_path / "fake.ids"

        cmd_prompt = build_engine_cmd(
            Path("build/glimmer_engine"),
            Path("models/Muse-Glimmer-1.5-30B-NVFP4"),
            panel[0],
            max_tokens=64,
            max_ctx=8192,
            prefill_chunk=1024,
            bench_json=fake_json,
            extra_args=["--no-vision"],
        )
        assert "--prompt" in cmd_prompt and "--max-ctx" in cmd_prompt and "--prefill-chunk" in cmd_prompt
        assert "--no-vision" in cmd_prompt

        cmd_ids = build_engine_cmd(
            Path("build/glimmer_engine"),
            Path("models/Muse-Glimmer-1.5-30B-NVFP4"),
            {"id": "tok", "token_ids": [200000, 12, 34]},
            max_tokens=32,
            max_ctx=4096,
            prefill_chunk=512,
            bench_json=fake_json2,
            extra_args=[],
            token_ids_file=fake_ids,
        )
        assert "--token-ids-file" in cmd_ids and str(fake_ids) in cmd_ids

        # 4. Load-once --batch-cases manifest construction & CLI command builder
        summary_out = td_path / "summary.json"
        manifest = build_batch_manifest(
            panel,
            max_tokens=64,
            summary_out=summary_out,
            include_warmup=True,
        )
        assert manifest["summary_out"] == str(summary_out)
        assert len(manifest["cases"]) == len(panel) + 1
        assert manifest["cases"][0]["name"] == WARMUP_CASE_NAME
        assert manifest["cases"][0]["max_tokens"] == 16
        assert manifest["cases"][1]["name"] == "factual_prose_0"
        assert manifest["cases"][1]["max_tokens"] == 64
        assert manifest["cases"][1]["greedy"] is True
        assert "prompt" in manifest["cases"][1] and "token_ids" not in manifest["cases"][1]

        manifest_tok = build_batch_manifest(
            [{"id": "tok_case", "token_ids": [200000, 12, 34], "no_dflash2": True}],
            max_tokens=32,
            include_warmup=False,
        )
        assert len(manifest_tok["cases"]) == 1
        assert manifest_tok["cases"][0]["token_ids"] == [200000, 12, 34]
        assert manifest_tok["cases"][0]["no_dflash2"] is True
        assert "prompt" not in manifest_tok["cases"][0]

        batch_manifest_path = td_path / "batch_cases.json"
        batch_cmd = build_batch_engine_cmd(
            Path("build/glimmer_engine"),
            Path("models/Muse-Glimmer-1.5-30B-NVFP4"),
            batch_manifest_path,
            max_ctx=8192,
            prefill_chunk=1024,
            extra_args=["--no-vision", "--kv-nvfp4"],
            summary_json=summary_out,
        )
        assert "--batch-cases" in batch_cmd and str(batch_manifest_path) in batch_cmd
        assert "--bench-json" in batch_cmd and str(summary_out) in batch_cmd
        assert "--no-vision" in batch_cmd and "--kv-nvfp4" in batch_cmd

        # 5. Batch summary parsing (file & stdout fallback, warmup exclusion, DFlash-2 avg_accepted_len)
        sample_summary = {
            "arch": "glimmer",
            "mode": "batch_cases",
            "load_s": 5.42,
            "gpu_gb": 19.25,
            "warmup_ms": 180.5,
            "dflash2": True,
            "cases": [
                {
                    "name": WARMUP_CASE_NAME,
                    "prompt_tokens": 24,
                    "generated_tokens": 16,
                    "decode_tokens": 15,
                    "prefill_ms": 50.0,
                    "prefill_tok_s": 480.0,
                    "decode_ms": 500.0,
                    "decode_tok_s": 30.0,
                    "dflash2_used": True,
                    "dflash2_rounds": 10,
                    "dflash2_avg_accepted": 1.5,
                },
                {
                    "name": "factual_prose_0",
                    "prompt_tokens": 32,
                    "generated_tokens": 64,
                    "decode_tokens": 63,
                    "prefill_ms": 10.0,
                    "prefill_tok_s": 3200.0,
                    "decode_ms": 1000.0,
                    "decode_tok_s": 63.0,
                    "dflash2_used": True,
                    "dflash2_rounds": 12,
                    "dflash2_avg_accepted": 5.25,
                },
                {
                    "name": "code_python_1",
                    "prompt_tokens": 40,
                    "generated_tokens": 64,
                    "decode_tokens": 63,
                    "prefill_ms": 10.0,
                    "prefill_tok_s": 4000.0,
                    "decode_ms": 900.0,
                    "decode_tok_s": 70.0,
                    "dflash2_used": True,
                    "dflash2_rounds": 8,
                    "dflash2_avg_accepted": 7.875,
                },
                {
                    "name": "math_short_2",
                    "prompt_tokens": 36,
                    "generated_tokens": 64,
                    "decode_tokens": 63,
                    "prefill_ms": 10.0,
                    "prefill_tok_s": 3600.0,
                    "decode_ms": 950.0,
                    "decode_tok_s": 66.3158,
                    "dflash2_used": True,
                    "dflash2_rounds": 10,
                    "dflash2_avg_accepted": 6.3,
                },
            ],
        }
        summary_out.write_text(json.dumps(sample_summary), encoding="utf-8")
        bs_file = parse_batch_summary("", summary_out)
        assert bs_file["ok"] is True and bs_file["reps"] == 3, bs_file
        assert abs(bs_file["load_s"] - 5.42) < 1e-6
        assert abs(bs_file["gpu_gb"] - 19.25) < 1e-6
        assert abs(bs_file["c1_decode_tok_s"] - 66.3158) < 1e-4
        assert abs(bs_file["prefill_tok_s"] - 3600.0) < 1e-4
        expected_acc = (12 * 5.25 + 8 * 7.875 + 10 * 6.3) / 30.0
        assert abs(bs_file["avg_accepted_len"] - expected_acc) < 1e-6, bs_file
        assert bs_file["dflash2_rounds"] == 30

        # Stdout fallback when file does not exist
        bs_stdout = parse_batch_summary(json.dumps(sample_summary), td_path / "missing.json")
        assert bs_stdout["ok"] is True and bs_stdout["reps"] == 3
        assert abs(bs_stdout["avg_accepted_len"] - expected_acc) < 1e-6

        # Merge shared core/batch_cases.h summary_out + Glimmer stdout telemetry
        core_summary = {
            "arch": "glimmer",
            "load_s": 5.42,
            "cases": [
                {
                    "name": c["name"],
                    "prompt_tokens": c["prompt_tokens"],
                    "gen_tokens": c["generated_tokens"],
                    "prefill_ms": c["prefill_ms"],
                    "prefill_tok_s": c["prefill_tok_s"],
                    "decode_ms": c["decode_ms"],
                    "decode_tok_s": c["decode_tok_s"],
                    "wall_ms": c["prefill_ms"] + c["decode_ms"],
                    "tokens": [1, 2, 3],
                }
                for c in sample_summary["cases"]
            ],
        }
        core_summary_path = td_path / "core_summary.json"
        core_summary_path.write_text(json.dumps(core_summary), encoding="utf-8")
        bs_merged = parse_batch_summary(json.dumps(sample_summary), core_summary_path)
        assert bs_merged["ok"] is True and bs_merged["reps"] == 3, bs_merged
        assert abs(bs_merged["gpu_gb"] - 19.25) < 1e-6, bs_merged
        assert abs(bs_merged["warmup_ms"] - 180.5) < 1e-6, bs_merged
        assert bs_merged["dflash2_rounds"] == 30, bs_merged
        assert abs(bs_merged["avg_accepted_len"] - expected_acc) < 1e-6, bs_merged

        # Interleaved A/B verdict wired directly to parsed batch summaries
        ctl_a_leg = dict(bs_file, c1_decode_tok_s=64.0, prefill_tok_s=3580.0, mem_peak_gib=24.0)
        cand_leg = dict(bs_file, c1_decode_tok_s=66.3, prefill_tok_s=3600.0, mem_peak_gib=24.2)
        ctl_b_leg = dict(bs_file, c1_decode_tok_s=64.5, prefill_tok_s=3610.0, mem_peak_gib=24.1)
        ab_batch = evaluate_ab_verdict(ctl_a_leg, cand_leg, ctl_b_leg)
        assert ab_batch["verdict"] == "PASS" and ab_batch["beats_both"], ab_batch

    parsed = parse_engine_output(
        "load_s: 3.1200\ngpu_gb: 18.4500\nprefill_tokens: 128\nprefill_ms: 40.0\n"
        "decode_tokens: 64\ndecode_ms: 4000.0\ngenerated_token_ids: 10 20 30\n"
    )
    assert parsed["prefill_tokens"] == 128 and parsed["decode_tokens"] == 64
    assert parsed["generated_token_ids"] == [10, 20, 30]

    # 6. FP64 KL & top-1 evaluator
    ev_same = compute_kl_and_top1_fp64([1.0, 3.0, -2.0], [1.0, 3.0, -2.0])
    assert ev_same["finite"] and ev_same["kl"] < 1e-12 and ev_same["top1_match"]
    ev_diff = compute_kl_and_top1_fp64([1.0, 3.0, -2.0], [3.5, 1.0, -2.0])
    assert ev_diff["finite"] and ev_diff["kl"] > 0.5 and not ev_diff["top1_match"]
    ev_nan = compute_kl_and_top1_fp64([1.0, 2.0], [float("nan"), 2.0])
    assert not ev_nan["finite"]

    print(
        "bench/glimmer/harness.py --self-test PASSED "
        "(batch-cases manifest, summary parser, A/B verdict, panel, CLI, KL OK).",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B autoresearch benchmark & A/B harness")
    ap.add_argument("--mode", choices=["bench", "quality"], default="bench", help="Harness mode (default: bench)")
    ap.add_argument("--engine", type=Path, default=DEFAULT_ENGINE, help="Candidate engine binary")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Muse-Glimmer model directory")
    ap.add_argument("--recipe", choices=list(CEILINGS_TOK_S.keys()), default="nvfp4", help="Ceiling/quality recipe")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS, help="Prompts JSON path")
    ap.add_argument("--ref-dir", type=Path, default=None, help="Reference logits directory (for --mode quality)")
    ap.add_argument("--reps", type=int, default=6, help="Benchmark repetitions per panel (default: 6)")
    ap.add_argument("--max-tokens", type=int, default=64, help="Max decode tokens per prompt (default: 64)")
    ap.add_argument("--max-ctx", type=int, default=8192, help="Context length --max-ctx (default: 8192)")
    ap.add_argument("--prefill-chunk", type=int, default=1024, help="Prefill chunk size (default: 1024)")
    ap.add_argument("--compare-control", type=Path, default=None, help="Control binary for interleaved ctl_a/cand/ctl_b A/B")
    ap.add_argument("--extra-args", type=str, default="", help="Extra CLI flags forwarded to glimmer_engine")
    ap.add_argument("--engine-args", type=str, default="", help="Alias for --extra-args")
    ap.add_argument("--mem-cap-gib", type=float, default=112.0, help="Unified RAM watchdog cap in GiB (default: 112.0)")
    ap.add_argument("--log-tsv", action="store_true", help="Append summary row to results TSV")
    ap.add_argument("--results-tsv", type=Path, default=DEFAULT_RESULTS_TSV, help="Results TSV path")
    ap.add_argument("--kl-label", type=str, default="NA", help="KL label to log in results TSV")
    ap.add_argument("--description", type=str, default="", help="Experiment description for results TSV")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU unit self-test without GPU")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.mode == "quality":
        return mode_quality(args)
    return mode_bench(args)


if __name__ == "__main__":
    sys.exit(main())
