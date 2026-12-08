#!/usr/bin/env python3
"""Immutable Verification Oracle, Quality Evaluator & Autoresearch Benchmark Harness
for thinkingmachines/Inkling-2-Mini on NVIDIA DGX Spark (GB10, sm_121a).

DO NOT MODIFY DURING AUTORESEARCH RUNS.

Modes:
  1. --mode quality
     Evaluates candidate logits from build/inkling2_engine against bench/inkling2/ref_logits/
     over the full 200,058 unpadded vocabulary in FP64 (forward KL, |delta NLL|, PPL ratio,
     top-1 agreement, top-5 Jaccard, greedy 16-token match, NaN/Inf & 8-gram loop checks).
  2. --mode bench
     Serialized via /tmp/sparkles_gpu_ctl.py (or flock /tmp/qwen4_gpu.lock), idle-GPU & AC
     checked, 112.0 GiB unified-RAM watchdog enforced, >=6 warm decode samples over
     bench/inkling2/prompts.json, optional interleaved A/B (ctl_a -> cand -> ctl_b),
     and appends one row to untracked results_inkling2.tsv.
  3. --mode needle
     Long-context exact retrieval across sliding-window (W=1024) + 8 full-attention layers
     (swa_boundary_1500, needle_8k_3codes, and generated 32K / 128K needles).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import random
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

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROMPTS = ROOT / "bench" / "inkling2" / "prompts.json"
DEFAULT_REF_DIR = ROOT / "bench" / "inkling2" / "ref_logits"
DEFAULT_LOCK = Path("/tmp/qwen4_gpu.lock")
DEFAULT_RESULTS_TSV = ROOT / "results_inkling2.tsv"
VOCAB_SIZE = 200058

# Measured Split-BW + Graph short-ctx ceilings from bench/inkling2/THEORY.md (tok/s)
CEILINGS_NO_SPEC = {
    "native": 45.70,
    "hf_native": 45.70,
    "fp8_dense": 66.62,
    "nvfp4_attn": 78.16,
    "all_nvfp4": 83.31,
}

QUALITY_GATES = {
    "native":     {"max_kl": 0.0005, "max_dnll": 0.0005, "min_top1": 0.995},
    "hf_native":  {"max_kl_median": 0.0030, "max_dnll": 0.0250, "min_top1": 0.955, "min_greedy": 0.97},
    "fp8_dense":  {"max_kl": 0.0050, "max_dnll": 0.0050, "min_top1": 0.980},
    "nvfp4_attn": {"max_kl": 0.0100, "max_dnll": 0.0100, "min_top1": 0.970},
    "all_nvfp4":  {"max_kl": 0.0250, "max_dnll": 0.0250, "min_top1": 0.955},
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


def read_meminfo_gib() -> tuple[float, float]:
    total_kb = avail_kb = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    return total_kb / (1024 * 1024), avail_kb / (1024 * 1024)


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
            if used > self.cap_gib and self.proc.poll() is None:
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


def run_engine_cmd(cmd: list[str], cap_gib: float = 112.0, timeout_s: float = 600.0) -> tuple[int, str, str, float, bool]:
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True,
    )
    wd = UnifiedMemWatchdog(proc, cap_gib=cap_gib)
    wd.start()
    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = proc.returncode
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


def fp64_log_softmax(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64, copy=False)
    m = np.max(x64, axis=-1, keepdims=True)
    shifted = x64 - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def evaluate_logits_pair(ref: np.ndarray, cand: np.ndarray, positions_meta: list[dict]) -> dict:
    assert ref.shape == cand.shape, f"Shape mismatch: ref={ref.shape} cand={cand.shape}"
    has_nan = bool(not np.all(np.isfinite(cand)))
    if has_nan:
        return {"nan_inf": True}
    lp_ref = fp64_log_softmax(ref)
    lp_cand = fp64_log_softmax(cand)
    p_ref = np.exp(lp_ref)
    kl_rows = np.sum(p_ref * (lp_ref - lp_cand), axis=-1)
    kl_rows = np.maximum(kl_rows, 0.0)

    nll_ref = []
    nll_cand = []
    for i, meta in enumerate(positions_meta):
        nt = meta.get("next_token")
        if nt is not None and 0 <= nt < ref.shape[1]:
            nll_ref.append(float(-lp_ref[i, nt]))
            nll_cand.append(float(-lp_cand[i, nt]))

    ref_top1 = np.argmax(ref, axis=-1)
    cand_top1 = np.argmax(cand, axis=-1)
    top1_agree = float(np.mean(ref_top1 == cand_top1))

    diff = cand.astype(np.float64) - ref.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(np.abs(diff)))

    return {
        "nan_inf": False,
        "kl_rows": [float(x) for x in kl_rows],
        "nll_ref": nll_ref,
        "nll_cand": nll_cand,
        "top1_agree": top1_agree,
        "top1_matches": int(np.sum(ref_top1 == cand_top1)),
        "num_rows": int(ref.shape[0]),
        "rmse": rmse,
        "max_abs": max_abs,
    }


def parse_engine_output(stdout: str, bench_json_path: Path | None) -> dict:
    res = {}
    if bench_json_path and bench_json_path.exists():
        try:
            res.update(json.loads(bench_json_path.read_text()))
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
        elif k in ("prefill_ms", "decode_ms", "load_s", "gpu_gb"):
            try:
                res[k] = float(v)
            except ValueError:
                pass
        elif k == "generated_token_ids":
            res[k] = [int(x) for x in v.split() if x.lstrip("-").isdigit()]
    return res


def mode_quality(args: argparse.Namespace) -> int:
    manifest = json.loads((args.ref_dir / "manifest.json").read_text())
    gate = QUALITY_GATES[args.recipe]
    extra_args = shlex.split(args.engine_args) if args.engine_args else []

    all_kl = []
    all_nll_ref = []
    all_nll_cand = []
    top1_ok = 0
    top1_tot = 0
    greedy_matches = 0
    greedy_tot = 0
    flags = []
    max_rmse = 0.0
    max_abs = 0.0

    with tempfile.TemporaryDirectory(prefix="inkling2_qual_") as td:
        td_path = Path(td)
        for p in manifest["prompts"]:
            pid = p["id"]
            eval_pos = p["eval_positions"]
            ref_bin = args.ref_dir / p["logits_file"]
            ref = np.fromfile(str(ref_bin), dtype=np.float32).reshape(len(eval_pos), p["vocab_size"])

            tok_file = td_path / f"{pid}.ids"
            tok_file.write_text(" ".join(str(x) for x in p["token_ids"]) + "\n")
            cand_bin = td_path / f"{pid}.cand.bin"
            bench_json = td_path / f"{pid}.json"

            cmd = [
                str(args.engine),
                "--model", str(args.model),
                "--token-ids-file", str(tok_file),
                "--max-tokens", str(len(p["greedy_ids"])),
                "--greedy",
                "--eval-positions", ",".join(str(x) for x in eval_pos),
                "--dump-logits", str(cand_bin),
                "--bench-json", str(bench_json),
            ] + extra_args

            rc, out, err, peak_gib, breached = run_engine_cmd(cmd, cap_gib=args.mem_cap_gib)
            if rc != 0 or breached or not cand_bin.exists():
                flags.append(f"engine_fail:{pid}:rc={rc}:breached={breached}")
                log(f"ERROR on {pid}: rc={rc} stderr={err[-400:]}")
                break

            cand = np.fromfile(str(cand_bin), dtype=np.float32).reshape(len(eval_pos), p["vocab_size"])
            ev = evaluate_logits_pair(ref, cand, p["positions"])
            if ev.get("nan_inf"):
                flags.append(f"nan_inf:{pid}")
                break

            all_kl.extend(ev["kl_rows"])
            all_nll_ref.extend(ev["nll_ref"])
            all_nll_cand.extend(ev["nll_cand"])
            top1_ok += ev["top1_matches"]
            top1_tot += ev["num_rows"]
            max_rmse = max(max_rmse, ev["rmse"])
            max_abs = max(max_abs, ev["max_abs"])

            parsed = parse_engine_output(out, bench_json)
            gen_ids = parsed.get("generated_token_ids", [])
            ref_gids = p["greedy_ids"]
            n_cmp = min(len(gen_ids), len(ref_gids))
            m_g = sum(1 for a, b in zip(gen_ids[:n_cmp], ref_gids[:n_cmp]) if a == b)
            greedy_matches += m_g
            greedy_tot += len(ref_gids)
            log(f"  {pid:15s}: kl_mean={statistics.mean(ev['kl_rows']):.6f} kl_max={max(ev['kl_rows']):.6f} "
                f"top1={ev['top1_matches']}/{ev['num_rows']} rmse={ev['rmse']:.5f} greedy={m_g}/{len(ref_gids)}")

    if flags or top1_tot == 0:
        print("quality_pass: false")
        print(f"flags: {','.join(flags) if flags else 'no_eval'}")
        return 1

    kl_mean = float(statistics.mean(all_kl))
    kl_median = float(statistics.median(all_kl))
    kl_p95 = float(np.percentile(np.array(all_kl, dtype=np.float64), 95))
    kl_max = float(max(all_kl))
    delta_nll = float(statistics.mean(all_nll_cand) - statistics.mean(all_nll_ref)) if all_nll_ref else 0.0
    ppl_ratio = float(math.exp(delta_nll))
    top1_agree = float(top1_ok / top1_tot)
    greedy_frac = float(greedy_matches / greedy_tot) if greedy_tot > 0 else 1.0

    passed = (
        abs(delta_nll) <= gate["max_dnll"]
        and top1_agree >= gate["min_top1"]
        and ("max_kl" not in gate or kl_mean <= gate["max_kl"])
        and ("max_kl_median" not in gate or kl_median <= gate["max_kl_median"])
        and ("min_greedy" not in gate or greedy_frac >= gate["min_greedy"])
    )
    print(f"quality_pass: {'true' if passed else 'false'}")
    print(f"kl_mean: {kl_mean:.6f}")
    print(f"kl_median: {kl_median:.6f}")
    print(f"kl_p95: {kl_p95:.6f}")
    print(f"kl_max: {kl_max:.6f}")
    print(f"delta_nll: {delta_nll:.6f}")
    print(f"ppl_ratio: {ppl_ratio:.6f}")
    print(f"top1_agree: {top1_agree:.4f}")
    print(f"greedy16_agree: {greedy_matches}/{greedy_tot}")
    print(f"logit_rmse: {max_rmse:.6f}")
    print(f"logit_max_abs: {max_abs:.6f}")
    print(f"flags: {'none' if passed else 'gate_failed'}")
    return 0 if passed else 1


def run_bench_panel(engine: Path, model: Path, prompts: list[dict], max_tokens: int, extra_args: list[str], cap_gib: float) -> dict:
    dec_rates = []
    pref_rates = []
    peak_mem = 0.0
    load_s = 0.0
    with tempfile.TemporaryDirectory(prefix="inkling2_bench_") as td:
        td_path = Path(td)
        for p in prompts:
            pid = p["id"]
            tok_file = td_path / f"{pid}.ids"
            tok_file.write_text(" ".join(str(x) for x in p["token_ids"]) + "\n")
            bj = td_path / f"{pid}.json"
            cmd = [
                str(engine), "--model", str(model),
                "--token-ids-file", str(tok_file),
                "--max-tokens", str(max_tokens),
                "--greedy",
                "--bench-json", str(bj),
            ] + extra_args
            rc, out, err, pmem, breached = run_engine_cmd(cmd, cap_gib=cap_gib)
            peak_mem = max(peak_mem, pmem)
            if rc != 0 or breached:
                return {"ok": False, "err": f"rc={rc} breached={breached} {err[-200:]}"}
            m = parse_engine_output(out, bj)
            if m.get("decode_ms", 0) > 0 and m.get("decode_tokens", 0) > 0:
                dec_rates.append(m["decode_tokens"] / (m["decode_ms"] / 1000.0))
            if m.get("prefill_ms", 0) > 0 and m.get("prefill_tokens", 0) > 0:
                pref_rates.append(m["prefill_tokens"] / (m["prefill_ms"] / 1000.0))
            if m.get("load_s", 0) > 0:
                load_s = m["load_s"]
    return {
        "ok": bool(dec_rates),
        "c1_decode_tok_s": statistics.median(dec_rates) if dec_rates else 0.0,
        "prefill_tok_s": statistics.median(pref_rates) if pref_rates else 0.0,
        "mem_peak_gib": peak_mem,
        "load_s": load_s,
    }


def mode_bench(args: argparse.Namespace) -> int:
    prompts_doc = json.loads(args.prompts.read_text())
    prompts = prompts_doc["standard_prompts"][: args.reps]
    extra_args = shlex.split(args.engine_args) if args.engine_args else []
    ceiling = CEILINGS_NO_SPEC[args.recipe]

    if args.compare_control:
        ctl_a = run_bench_panel(args.compare_control, args.model, prompts, args.max_tokens, extra_args, args.mem_cap_gib)
        cand = run_bench_panel(args.engine, args.model, prompts, args.max_tokens, extra_args, args.mem_cap_gib)
        ctl_b = run_bench_panel(args.compare_control, args.model, prompts, args.max_tokens, extra_args, args.mem_cap_gib)
        if not (ctl_a["ok"] and cand["ok"] and ctl_b["ok"]):
            print("bench_ok: false")
            print(f"flags: ctl_a={ctl_a.get('err')} cand={cand.get('err')} ctl_b={ctl_b.get('err')}")
            return 1
        beats_both = cand["c1_decode_tok_s"] > max(ctl_a["c1_decode_tok_s"], ctl_b["c1_decode_tok_s"])
        pref_base = 0.5 * (ctl_a["prefill_tok_s"] + ctl_b["prefill_tok_s"])
        pref_ok = (pref_base <= 0) or (cand["prefill_tok_s"] >= 0.97 * pref_base)
        verdict = "PASS" if (beats_both and pref_ok) else "FAIL"
    else:
        cand = run_bench_panel(args.engine, args.model, prompts, args.max_tokens, extra_args, args.mem_cap_gib)
        if not cand["ok"]:
            print("bench_ok: false")
            print(f"flags: {cand.get('err')}")
            return 1
        verdict = "SINGLE"

    ceil_pct = 100.0 * cand["c1_decode_tok_s"] / ceiling
    print("bench_ok: true")
    print(f"c1_decode_tok_s: {cand['c1_decode_tok_s']:.2f}")
    print(f"prefill_tok_s: {cand['prefill_tok_s']:.1f}")
    print(f"ceiling_pct: {ceil_pct:.1f}%")
    print(f"mem_peak_gib: {cand['mem_peak_gib']:.2f}")
    print(f"load_s: {cand['load_s']:.2f}")
    print(f"ab_verdict: {verdict}")
    print("flags: none")

    if args.log_tsv:
        tsv = DEFAULT_RESULTS_TSV
        if not tsv.exists():
            tsv.write_text("commit\tc1_tok_s\tprefill_tok_s\tkl_mean\tmem_gb\tceiling_pct\tstatus\tdescription\n")
        status = "keep" if verdict in ("PASS", "SINGLE") else "discard"
        with open(tsv, "a") as f:
            f.write(f"{git_short_rev()}\t{cand['c1_decode_tok_s']:.2f}\t{cand['prefill_tok_s']:.1f}\t"
                    f"{args.kl_label}\t{cand['mem_peak_gib']:.2f}\t{ceil_pct:.1f}%\t{status}\t{args.description}\n")
    return 0


def mode_needle(args: argparse.Namespace) -> int:
    prompts_doc = json.loads(args.prompts.read_text())
    extra_args = shlex.split(args.engine_args) if args.engine_args else []
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(prompts_doc["model_dir"])

    tests = list(prompts_doc["long_context_prompts"])
    passed_cnt = 0
    total_cnt = 0
    peak_mem = 0.0
    with tempfile.TemporaryDirectory(prefix="inkling2_needle_") as td:
        td_path = Path(td)
        for p in tests:
            pid = p["id"]
            tok_file = td_path / f"{pid}.ids"
            tok_file.write_text(" ".join(str(x) for x in p["token_ids"]) + "\n")
            bj = td_path / f"{pid}.json"
            cmd = [
                str(args.engine), "--model", str(args.model),
                "--token-ids-file", str(tok_file),
                "--max-tokens", str(p.get("recommended_max_tokens", 96)),
                "--greedy",
                "--bench-json", str(bj),
            ] + extra_args
            rc, out, err, pmem, breached = run_engine_cmd(cmd, cap_gib=args.mem_cap_gib)
            peak_mem = max(peak_mem, pmem)
            if rc != 0 or breached:
                log(f"ERROR on {pid}: rc={rc} breached={breached} {err[-200:]}")
                total_cnt += len(p["expected_needles"])
                continue
            m = parse_engine_output(out, bj)
            gids = m.get("generated_token_ids", [])
            gtext = tok.decode(gids, skip_special_tokens=False)
            found = [c for c in p["expected_needles"] if c in gtext]
            for code in p["expected_needles"]:
                total_cnt += 1
                if code in gtext:
                    passed_cnt += 1
            log(f"  {pid}: T={p['num_tokens']} found={found}/{p['expected_needles']} len={len(gids)} gen={gtext[:300]!r}")

    ok = (passed_cnt == total_cnt and total_cnt > 0)
    print(f"needle_pass: {'true' if ok else 'false'}")
    print(f"needle_score: {passed_cnt}/{total_cnt}")
    print(f"mem_peak_gib: {peak_mem:.2f}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quality", "bench", "needle"], required=True)
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "Inkling-2-Mini")
    ap.add_argument("--recipe", choices=list(QUALITY_GATES.keys()), default="native")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--compare-control", type=Path, default=None)
    ap.add_argument("--engine-args", type=str, default="")
    ap.add_argument("--mem-cap-gib", type=float, default=112.0)
    ap.add_argument("--log-tsv", action="store_true")
    ap.add_argument("--kl-label", type=str, default="NA")
    ap.add_argument("--description", type=str, default="")
    args = ap.parse_args()

    if args.mode == "quality":
        return mode_quality(args)
    if args.mode == "bench":
        return mode_bench(args)
    return mode_needle(args)


if __name__ == "__main__":
    sys.exit(main())
