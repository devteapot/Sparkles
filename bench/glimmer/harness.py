#!/usr/bin/env python3
"""
Autoresearch Benchmark & Interleaved A/B Harness for Muse-Glimmer-1.5-30B
(`build/glimmer_engine`, `--arch glimmer`) on NVIDIA DGX Spark (GB10, sm_121a).

Stdlib-only Python 3 (zero numpy/torch dependency so it runs in any host Python).

Modes:
  1. --mode bench
     Runs `reps` warm decode/prefill measurements over `bench/glimmer/prompts.json`
     under a 112.0 GiB unified-memory watchdog, with optional interleaved A/B
     (`ctl_a -> cand -> ctl_b`) against `--compare-control build/glimmer_engine.best`.
     Admits a candidate (`ab_verdict: PASS`) only when:
       - cand c1_decode_tok_s > max(ctl_a, ctl_b)
       - cand prefill_tok_s >= 0.97 * mean(ctl_a, ctl_b) (<= 3% regression)
       - cand peak unified RAM <= 112.0 GiB
  2. --mode quality
     Evaluates candidate FP32 logits from `build/glimmer_engine` against reference
     FP32 logits (`--ref-dir`) in exact FP64 (forward KL, top-1 agreement, max abs diff).
  3. --self-test
     Pure-CPU verification of interleaved A/B verdict logic, CLI command builder,
     prompt panel expansion, telemetry parser, and FP64 KL evaluator.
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
    dec_rates: list[float] = []
    pref_rates: list[float] = []
    peak_mem = 0.0
    load_s = 0.0
    gpu_gb = 0.0

    with tempfile.TemporaryDirectory(prefix="glimmer_bench_") as td:
        td_path = Path(td)
        for idx, p in enumerate(panel):
            pid = f"{p.get('id', 'p')}_{idx}"
            tok_file: Path | None = None
            tok_ids = p.get("token_ids") or []
            if tok_ids:
                tok_file = td_path / f"{pid}.ids"
                tok_file.write_text(" ".join(str(x) for x in tok_ids) + "\n", encoding="utf-8")
            bj = td_path / f"{pid}.json"
            cmd = build_engine_cmd(
                engine,
                model,
                p,
                max_tokens=max_tokens,
                max_ctx=max_ctx,
                prefill_chunk=prefill_chunk,
                bench_json=bj,
                extra_args=extra_args,
                token_ids_file=tok_file,
            )
            rc, out, err, pmem, breached = run_engine_cmd(cmd, cap_gib=cap_gib)
            peak_mem = max(peak_mem, pmem)
            if rc != 0 or breached:
                return {"ok": False, "err": f"rc={rc} breached={breached} {err[-240:]}"}
            m = parse_engine_output(out, bj)
            if m.get("decode_tok_s", 0.0) > 0.0:
                dec_rates.append(float(m["decode_tok_s"]))
            elif m.get("decode_ms", 0.0) > 0.0 and m.get("decode_tokens", 0) > 0:
                dec_rates.append(float(m["decode_tokens"]) / (float(m["decode_ms"]) / 1000.0))
            if m.get("prefill_tok_s", 0.0) > 0.0:
                pref_rates.append(float(m["prefill_tok_s"]))
            elif m.get("prefill_ms", 0.0) > 0.0 and m.get("prefill_tokens", 0) > 0:
                pref_rates.append(float(m["prefill_tokens"]) / (float(m["prefill_ms"]) / 1000.0))
            if m.get("load_s", 0.0) > 0.0:
                load_s = float(m["load_s"])
            if m.get("gpu_gb", 0.0) > 0.0:
                gpu_gb = float(m["gpu_gb"])

    return {
        "ok": bool(dec_rates),
        "reps": len(dec_rates),
        "c1_decode_tok_s": statistics.median(dec_rates) if dec_rates else 0.0,
        "prefill_tok_s": statistics.median(pref_rates) if pref_rates else 0.0,
        "mem_peak_gib": peak_mem,
        "gpu_gb": gpu_gb,
        "load_s": load_s,
    }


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
    print(f"ceiling_pct: {ceil_pct:.1f}%")
    print(f"mem_peak_gib: {cand['mem_peak_gib']:.2f}")
    print(f"gpu_gb: {cand['gpu_gb']:.2f}")
    print(f"load_s: {cand['load_s']:.2f}")
    if ab is not None:
        print(f"ctl_a_decode_tok_s: {ctl_a['c1_decode_tok_s']:.2f}")
        print(f"ctl_b_decode_tok_s: {ctl_b['c1_decode_tok_s']:.2f}")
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
        for p in manifest.get("prompts") or []:
            pid = p["id"]
            eval_pos = p["eval_positions"]
            vocab_size = int(p["vocab_size"])
            ref_bytes = (args.ref_dir / p["logits_file"]).read_bytes()
            expected_floats = len(eval_pos) * vocab_size
            ref_vals = list(struct.unpack(f"<{expected_floats}f", ref_bytes))

            tok_file = td_path / f"{pid}.ids"
            tok_file.write_text(" ".join(str(x) for x in p["token_ids"]) + "\n", encoding="utf-8")
            cand_bin = td_path / f"{pid}.cand.bin"
            bj = td_path / f"{pid}.json"
            cmd = [
                str(args.engine),
                "--model",
                str(args.model),
                "--token-ids-file",
                str(tok_file),
                "--max-tokens",
                str(max(1, len(p.get("greedy_ids") or [1]))),
                "--max-ctx",
                str(args.max_ctx),
                "--prefill-chunk",
                str(args.prefill_chunk),
                "--greedy",
                "--eval-positions",
                ",".join(str(x) for x in eval_pos),
                "--dump-logits",
                str(cand_bin),
                "--bench-json",
                str(bj),
            ] + extra_args
            rc, _out, err, _pmem, breached = run_engine_cmd(cmd, cap_gib=args.mem_cap_gib)
            if rc != 0 or breached or not cand_bin.exists():
                flags.append(f"engine_fail:{pid}:rc={rc}:breached={breached}")
                log(f"ERROR on {pid}: rc={rc} stderr={err[-300:]}")
                break

            cand_bytes = cand_bin.read_bytes()
            cand_vals = list(struct.unpack(f"<{expected_floats}f", cand_bytes))
            for r in range(len(eval_pos)):
                s = r * vocab_size
                ev = compute_kl_and_top1_fp64(ref_vals[s : s + vocab_size], cand_vals[s : s + vocab_size])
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

    # 3. Command builder & output parser
    cmd_prompt = build_engine_cmd(
        Path("build/glimmer_engine"),
        Path("models/Muse-Glimmer-1.5-30B-NVFP4"),
        panel[0],
        max_tokens=64,
        max_ctx=8192,
        prefill_chunk=1024,
        bench_json=Path("/tmp/fake.json"),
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
        bench_json=Path("/tmp/fake2.json"),
        extra_args=[],
        token_ids_file=Path("/tmp/fake.ids"),
    )
    assert "--token-ids-file" in cmd_ids and "/tmp/fake.ids" in cmd_ids

    parsed = parse_engine_output(
        "load_s: 3.1200\ngpu_gb: 18.4500\nprefill_tokens: 128\nprefill_ms: 40.0\n"
        "decode_tokens: 64\ndecode_ms: 4000.0\ngenerated_token_ids: 10 20 30\n"
    )
    assert parsed["prefill_tokens"] == 128 and parsed["decode_tokens"] == 64
    assert parsed["generated_token_ids"] == [10, 20, 30]

    # 4. FP64 KL & top-1 evaluator
    ev_same = compute_kl_and_top1_fp64([1.0, 3.0, -2.0], [1.0, 3.0, -2.0])
    assert ev_same["finite"] and ev_same["kl"] < 1e-12 and ev_same["top1_match"]
    ev_diff = compute_kl_and_top1_fp64([1.0, 3.0, -2.0], [3.5, 1.0, -2.0])
    assert ev_diff["finite"] and ev_diff["kl"] > 0.5 and not ev_diff["top1_match"]
    ev_nan = compute_kl_and_top1_fp64([1.0, 2.0], [float("nan"), 2.0])
    assert not ev_nan["finite"]

    print("bench/glimmer/harness.py --self-test PASSED (A/B verdict, panel, CLI, parser, KL OK).", flush=True)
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
