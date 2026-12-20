#!/usr/bin/env python3
"""Immutable Verification Oracle, Quality Evaluator & Autoresearch Benchmark Harness
for thinkingmachines/Inkling-2-Mini on NVIDIA DGX Spark (GB10, sm_121a).

DO NOT MODIFY DURING AUTORESEARCH RUNS.

Modes:
  1. --mode quality (alias: accuracy)
     Evaluates candidate logits from build/inkling2_engine against bench/inkling2/ref_logits/
     over the full 200,058 unpadded vocabulary in FP64 (forward KL, |delta NLL|, PPL ratio,
     top-1 agreement, cosine similarity, greedy 16-token match, NaN/Inf checks).
     Attempts load-once `--batch-cases` first (1 boot) and gracefully falls back to
     per-prompt `--eval-positions --dump-logits` when the engine binary does not emit
     per-case logit binaries inside `--batch-cases`.
  2. --mode bench
     Loads `inkling2_engine` ONCE per binary/config leg via `--batch-cases <manifest.json>`
     (warmup + `reps` measurements over `bench/inkling2/prompts.json`, zero cold reloads
     between prompts) under a 112.0 GiB unified-RAM watchdog, supports optional interleaved
     A/B (`ctl_a -> cand -> ctl_b`, 1 load-once boot per leg), and appends one row to
     untracked `results_inkling2.tsv`.
  3. --mode prefill
     Loads `inkling2_engine` ONCE per binary/config leg via `--batch-cases <manifest.json>`
     with `prefill_only: true` (`max_tokens: 0`) across `reps` prompts, with optional
     interleaved A/B (`--compare-control`).
  4. --mode needle
     Long-context exact retrieval across sliding-window (W=1024) + 8 full-attention layers
     (`swa_boundary_1500`, `needle_8k_3codes`, etc.) executed in 1 single load-once
     `--batch-cases` boot (or per-test cold boots with `--separate-boots`).
  5. --self-test
     Pure-CPU verification (zero GPU usage) using a temporary fake-engine script covering
     `quality`/`accuracy`, `bench`, `prefill`, and `needle` manifest generation, single-boot
     invocation count (`boots == 1`), summary parsing, FP64 accuracy math, `--compare-control`,
     and `--separate-boots`.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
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
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ENGINE = ROOT / "build" / "inkling2_engine"
DEFAULT_MODEL = ROOT / "models" / "Inkling-2-Mini"
DEFAULT_PROMPTS = ROOT / "bench" / "inkling2" / "prompts.json"
DEFAULT_REF_DIR = ROOT / "bench" / "inkling2" / "ref_logits"
DEFAULT_RESULTS_TSV = ROOT / "results_inkling2.tsv"
VOCAB_SIZE = 200058
WARMUP_CASE_NAME = "__warmup__"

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

_CASE_LINE_RE = re.compile(
    r"^case\[\d+\]\s+(?P<name>\S+):\s+prompt=(?P<prompt_tokens>\d+)\s+gen=(?P<gen_tokens>\d+)\s+"
    r"prefill=(?P<prefill_ms>[0-9.]+)ms\s+\((?P<prefill_tok_s>[0-9.]+)\s+tok/s\)\s+"
    r"decode=(?P<decode_ms>[0-9.]+)ms\s+\((?P<decode_tok_s>[0-9.]+)\s+tok/s\)\s+"
    r"wall=(?P<wall_ms>[0-9.]+)ms$"
)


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
    total_kb = avail_kb = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
    except OSError:
        return 0.0, 0.0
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


def _has_flag(args_list: list[str], flag: str) -> bool:
    return any(a == flag or a.startswith(flag + "=") for a in args_list)


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class TokenDecoder:
    """Fast HF tokenizers/transformers decoder with zero-dependency ByteLevel BPE fallback."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._rust_tok = None
        self._hf_tok = None
        self._id_to_tok: dict[int, str] = {}
        self._added_id_to_str: dict[int, str] = {}
        self._u2b = {v: k for k, v in _gpt2_bytes_to_unicode().items()}

        tok_json = model_dir / "tokenizer.json"
        if tok_json.exists():
            try:
                from tokenizers import Tokenizer  # type: ignore

                self._rust_tok = Tokenizer.from_file(str(tok_json))
                return
            except Exception:
                pass
        try:
            from transformers import AutoTokenizer  # type: ignore

            self._hf_tok = AutoTokenizer.from_pretrained(str(model_dir))
            return
        except Exception:
            pass

        if not tok_json.exists():
            raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        vocab = data.get("model", {}).get("vocab", {})
        self._id_to_tok = {int(v): k for k, v in vocab.items()}
        for at in data.get("added_tokens", []):
            self._added_id_to_str[int(at["id"])] = str(at["content"])

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        if self._rust_tok is not None:
            return self._rust_tok.decode(ids, skip_special_tokens=skip_special_tokens)
        if self._hf_tok is not None:
            return self._hf_tok.decode(ids, skip_special_tokens=skip_special_tokens)

        out_parts: list[str] = []
        byte_buf = bytearray()
        for tid in ids:
            if tid in self._added_id_to_str:
                if byte_buf:
                    out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    out_parts.append(self._added_id_to_str[tid])
            else:
                tok = self._id_to_tok.get(int(tid), "")
                for ch in tok:
                    b = self._u2b.get(ch)
                    if b is not None:
                        byte_buf.append(b)
        if byte_buf:
            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)


def load_logits_f32(path: Path, num_rows: int, vocab_size: int) -> Any:
    if np is not None:
        return np.fromfile(str(path), dtype=np.float32).reshape(num_rows, vocab_size)
    raw = path.read_bytes()
    expected = num_rows * vocab_size
    if len(raw) != expected * 4:
        raise ValueError(f"Expected {expected * 4} bytes in {path}, got {len(raw)}")
    vals = struct.unpack(f"<{expected}f", raw)
    return [list(vals[r * vocab_size : (r + 1) * vocab_size]) for r in range(num_rows)]


def fp64_log_softmax(x: Any) -> Any:
    if np is not None:
        x64 = x.astype(np.float64, copy=False)
        m = np.max(x64, axis=-1, keepdims=True)
        shifted = x64 - m
        lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        return shifted - lse
    out: list[list[float]] = []
    for row in x:
        m = max(row)
        shifted = [float(v) - m for v in row]
        lse = math.log(sum(math.exp(v) for v in shifted))
        out.append([v - lse for v in shifted])
    return out


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if np is not None:
        return float(np.percentile(np.array(values, dtype=np.float64), pct))
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(k))
    hi = min(len(s) - 1, lo + 1)
    frac = k - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def evaluate_logits_pair(ref: Any, cand: Any, positions_meta: list[dict[str, Any]]) -> dict[str, Any]:
    if np is not None and isinstance(ref, np.ndarray) and isinstance(cand, np.ndarray):
        assert ref.shape == cand.shape, f"Shape mismatch: ref={ref.shape} cand={cand.shape}"
        if not bool(np.all(np.isfinite(cand))):
            return {"nan_inf": True}
        ref64 = ref.astype(np.float64, copy=False)
        cand64 = cand.astype(np.float64, copy=False)
        lp_ref = fp64_log_softmax(ref64)
        lp_cand = fp64_log_softmax(cand64)
        p_ref = np.exp(lp_ref)
        kl_rows = np.maximum(np.sum(p_ref * (lp_ref - lp_cand), axis=-1), 0.0)

        nll_ref: list[float] = []
        nll_cand: list[float] = []
        for i, meta in enumerate(positions_meta):
            nt = meta.get("next_token")
            if nt is not None and 0 <= nt < ref.shape[1]:
                nll_ref.append(float(-lp_ref[i, nt]))
                nll_cand.append(float(-lp_cand[i, nt]))

        ref_top1 = np.argmax(ref64, axis=-1)
        cand_top1 = np.argmax(cand64, axis=-1)
        top1_matches = int(np.sum(ref_top1 == cand_top1))
        top1_agree = float(np.mean(ref_top1 == cand_top1))

        dots = np.sum(ref64 * cand64, axis=-1)
        ref_norms = np.linalg.norm(ref64, axis=-1)
        cand_norms = np.linalg.norm(cand64, axis=-1)
        denom = ref_norms * cand_norms
        cos_rows: list[float] = []
        for d_val, rn, cn, dn in zip(dots, ref_norms, cand_norms, denom):
            if dn > 0.0:
                cos_rows.append(float(d_val / dn))
            elif rn == 0.0 and cn == 0.0:
                cos_rows.append(1.0)
            else:
                cos_rows.append(0.0)

        diff = cand64 - ref64
        rmse = float(np.sqrt(np.mean(diff * diff)))
        max_abs = float(np.max(np.abs(diff)))
        return {
            "nan_inf": False,
            "kl_rows": [float(x) for x in kl_rows],
            "cosine_rows": cos_rows,
            "cosine_mean": float(statistics.mean(cos_rows)) if cos_rows else 0.0,
            "nll_ref": nll_ref,
            "nll_cand": nll_cand,
            "top1_agree": top1_agree,
            "top1_matches": top1_matches,
            "num_rows": int(ref.shape[0]),
            "rmse": rmse,
            "max_abs": max_abs,
        }

    # Pure-Python FP64 path (exact parity without numpy)
    ref_rows = [list(r) for r in ref]
    cand_rows = [list(c) for c in cand]
    assert len(ref_rows) == len(cand_rows), f"Row count mismatch: {len(ref_rows)} vs {len(cand_rows)}"
    num_rows = len(ref_rows)
    if num_rows == 0:
        return {"nan_inf": True}
    vocab = len(ref_rows[0])
    for r_row, c_row in zip(ref_rows, cand_rows):
        assert len(r_row) == len(c_row) == vocab
        if not all(math.isfinite(x) for x in c_row):
            return {"nan_inf": True}

    kl_rows_py: list[float] = []
    cos_rows_py: list[float] = []
    nll_ref_py: list[float] = []
    nll_cand_py: list[float] = []
    top1_matches_py = 0
    sq_err_sum = 0.0
    max_abs_py = 0.0

    for i in range(num_rows):
        rr = ref_rows[i]
        cr = cand_rows[i]
        mr = max(rr)
        mc = max(cr)
        lse_r = mr + math.log(sum(math.exp(float(v) - mr) for v in rr))
        lse_c = mc + math.log(sum(math.exp(float(v) - mc) for v in cr))

        kl = 0.0
        dot = 0.0
        nr2 = 0.0
        nc2 = 0.0
        best_r_i = 0
        best_c_i = 0
        best_r_v = float(rr[0])
        best_c_v = float(cr[0])
        for j in range(vocab):
            vr = float(rr[j])
            vc = float(cr[j])
            if vr > best_r_v:
                best_r_v = vr
                best_r_i = j
            if vc > best_c_v:
                best_c_v = vc
                best_c_i = j
            d = vc - vr
            ad = abs(d)
            if ad > max_abs_py:
                max_abs_py = ad
            sq_err_sum += d * d
            dot += vr * vc
            nr2 += vr * vr
            nc2 += vc * vc
            lpr = vr - lse_r
            lpc = vc - lse_c
            kl += math.exp(lpr) * (lpr - lpc)

        kl_rows_py.append(max(0.0, kl))
        if best_r_i == best_c_i:
            top1_matches_py += 1
        dn = math.sqrt(nr2) * math.sqrt(nc2)
        if dn > 0.0:
            cos_rows_py.append(dot / dn)
        elif nr2 == 0.0 and nc2 == 0.0:
            cos_rows_py.append(1.0)
        else:
            cos_rows_py.append(0.0)

        if i < len(positions_meta):
            nt = positions_meta[i].get("next_token")
            if nt is not None and 0 <= nt < vocab:
                nll_ref_py.append(-(float(rr[nt]) - lse_r))
                nll_cand_py.append(-(float(cr[nt]) - lse_c))

    rmse_py = math.sqrt(sq_err_sum / float(num_rows * vocab))
    return {
        "nan_inf": False,
        "kl_rows": kl_rows_py,
        "cosine_rows": cos_rows_py,
        "cosine_mean": float(statistics.mean(cos_rows_py)) if cos_rows_py else 0.0,
        "nll_ref": nll_ref_py,
        "nll_cand": nll_cand_py,
        "top1_agree": float(top1_matches_py / num_rows),
        "top1_matches": top1_matches_py,
        "num_rows": num_rows,
        "rmse": rmse_py,
        "max_abs": max_abs_py,
    }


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
        elif k in ("prefill_ms", "decode_ms", "load_s", "gpu_gb"):
            try:
                res[k] = float(v)
            except ValueError:
                pass
        elif k == "generated_token_ids":
            res[k] = [int(x) for x in v.split() if x.lstrip("-").isdigit()]
    return res


def read_token_file(path: Path) -> list[int]:
    if not path.exists():
        return []
    toks: list[int] = []
    for piece in path.read_text(encoding="utf-8").replace(",", " ").split():
        if piece.lstrip("-").isdigit():
            toks.append(int(piece))
    return toks


def expand_prompt_panel(prompts_doc: dict[str, Any], reps: int) -> list[dict[str, Any]]:
    """Expand prompts.json standard_prompts into `reps` deterministic entries."""
    base = prompts_doc.get("standard_prompts") or prompts_doc.get("prompts") or []
    if not base:
        raise ValueError("prompts.json contains no standard_prompts")
    n = max(1, int(reps))
    panel: list[dict[str, Any]] = []
    for i in range(n):
        src = dict(base[i % len(base)])
        src["rep_index"] = i
        panel.append(src)
    return panel


def _make_batch_case(
    name: str,
    entry: dict[str, Any],
    *,
    max_tokens: int,
    prefill_only: bool = False,
    dump_tokens: Path | None = None,
    eval_positions: list[int] | None = None,
    dump_logits: Path | None = None,
) -> dict[str, Any]:
    """Construct one case entry matching `sparkles::BatchCaseSpec` in `src/core/batch_cases.h`."""
    case: dict[str, Any] = {
        "name": name,
        "max_tokens": 0 if prefill_only else max(0, int(max_tokens)),
        "greedy": True,
        "temp": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "seed": int(entry.get("seed", 42)),
    }
    if prefill_only:
        case["prefill_only"] = True
    tok_ids = entry.get("token_ids") or []
    if tok_ids:
        case["token_ids"] = [int(x) for x in tok_ids]
    else:
        case["prompt"] = str(entry.get("prompt") or entry.get("text") or "")
        if "raw_prompt" in entry:
            case["raw_prompt"] = bool(entry["raw_prompt"])
    if dump_tokens is not None:
        case["dump_tokens"] = str(dump_tokens)
    if eval_positions is not None:
        case["eval_positions"] = [int(x) for x in eval_positions]
    if dump_logits is not None:
        case["dump_logits"] = str(dump_logits)
    for opt_key in ("no_dspark", "no_suffix", "dump_logprobs", "logprobs_top_k"):
        if opt_key in entry and entry[opt_key] is not None:
            case[opt_key] = entry[opt_key]
    return case


def build_batch_manifest(
    panel: list[dict[str, Any]],
    *,
    max_tokens: int,
    summary_out: Path | None = None,
    include_warmup: bool = True,
    warmup_max_tokens: int | None = None,
    prefill_only: bool = False,
) -> dict[str, Any]:
    """Build a load-once `--batch-cases` JSON manifest matching `src/core/batch_cases.h`."""
    if not panel:
        raise ValueError("panel must be non-empty")
    cases: list[dict[str, Any]] = []
    if include_warmup:
        if prefill_only:
            w_toks = 0
        elif warmup_max_tokens is not None:
            w_toks = max(0, int(warmup_max_tokens))
        else:
            w_toks = min(int(max_tokens), 16) if int(max_tokens) > 0 else 0
        cases.append(
            _make_batch_case(
                WARMUP_CASE_NAME,
                panel[0],
                max_tokens=w_toks,
                prefill_only=prefill_only,
            )
        )
    for idx, p in enumerate(panel):
        pid = f"{p.get('id', 'p')}_{idx}"
        cases.append(
            _make_batch_case(
                pid,
                p,
                max_tokens=max_tokens,
                prefill_only=prefill_only,
            )
        )
    manifest: dict[str, Any] = {"cases": cases}
    if summary_out is not None:
        manifest["summary_out"] = str(summary_out)
    return manifest


def build_batch_engine_cmd(
    engine: Path,
    model: Path,
    manifest_path: Path,
    *,
    summary_json: Path | None = None,
    max_ctx: int | None = None,
    prefill_chunk: int | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    extras = list(extra_args or [])
    cmd: list[str] = [
        str(engine),
        "--model",
        str(model),
        "--batch-cases",
        str(manifest_path),
    ]
    if summary_json is not None:
        cmd.extend(["--bench-json", str(summary_json)])
    if max_ctx is not None and not _has_flag(extras, "--max-ctx"):
        cmd.extend(["--max-ctx", str(int(max_ctx))])
    if prefill_chunk is not None and not _has_flag(extras, "--prefill-chunk"):
        cmd.extend(["--prefill-chunk", str(int(prefill_chunk))])
    cmd.extend(extras)
    return cmd


def _parse_batch_stdout_fallback(stdout: str) -> dict[str, Any] | None:
    load_s = 0.0
    cases: list[dict[str, Any]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if line.startswith("load_s:"):
            try:
                load_s = float(line.split(":", 1)[1].strip())
            except ValueError:
                pass
            continue
        m = _CASE_LINE_RE.match(line)
        if m:
            cases.append(
                {
                    "name": m.group("name"),
                    "prompt_tokens": int(m.group("prompt_tokens")),
                    "gen_tokens": int(m.group("gen_tokens")),
                    "prefill_ms": float(m.group("prefill_ms")),
                    "prefill_tok_s": float(m.group("prefill_tok_s")),
                    "decode_ms": float(m.group("decode_ms")),
                    "decode_tok_s": float(m.group("decode_tok_s")),
                    "wall_ms": float(m.group("wall_ms")),
                    "tokens": [],
                }
            )
    if not cases:
        return None
    return {"arch": "inkling2", "load_s": load_s, "cases": cases}


def parse_batch_summary(
    stdout: str,
    summary_json_path: Path | None = None,
    *,
    require_decode: bool = True,
) -> dict[str, Any]:
    """Parse `sparkles::write_batch_cases_summary_json` output (with stdout fallback)."""
    doc: dict[str, Any] | None = None
    if summary_json_path is not None and summary_json_path.exists():
        try:
            parsed = json.loads(summary_json_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                doc = parsed
        except Exception:
            doc = None
    if doc is None:
        doc = _parse_batch_stdout_fallback(stdout)

    if doc is None:
        return {
            "ok": False,
            "reps": 0,
            "c1_decode_tok_s": 0.0,
            "prefill_tok_s": 0.0,
            "prefill_ms_median": 0.0,
            "load_s": 0.0,
            "cases": [],
        }

    measured_cases: list[dict[str, Any]] = []
    dec_rates: list[float] = []
    pref_rates: list[float] = []
    pref_ms_vals: list[float] = []

    for c in doc.get("cases") or []:
        if not isinstance(c, dict):
            continue
        cname = str(c.get("name", ""))
        if cname == WARMUP_CASE_NAME or cname.startswith("__warmup"):
            continue
        measured_cases.append(c)

        dec_tok_s = float(c.get("decode_tok_s", 0.0))
        if dec_tok_s <= 0.0:
            dec_ms = float(c.get("decode_ms", 0.0))
            gen_cnt = int(c.get("gen_tokens", c.get("generated_tokens", 0)))
            dec_toks = int(c.get("decode_tokens", max(0, gen_cnt - 1)))
            if dec_ms > 0.0 and dec_toks > 0:
                dec_tok_s = float(dec_toks) / (dec_ms / 1000.0)
        if dec_tok_s > 0.0:
            dec_rates.append(dec_tok_s)

        pref_ms = float(c.get("prefill_ms", 0.0))
        if pref_ms > 0.0:
            pref_ms_vals.append(pref_ms)
        pref_tok_s = float(c.get("prefill_tok_s", 0.0))
        if pref_tok_s <= 0.0:
            pref_toks = int(c.get("prompt_tokens", 0))
            if pref_ms > 0.0 and pref_toks > 0:
                pref_tok_s = float(pref_toks) / (pref_ms / 1000.0)
        if pref_tok_s > 0.0:
            pref_rates.append(pref_tok_s)

    ok = bool(dec_rates) if require_decode else bool(pref_rates)
    return {
        "ok": ok,
        "reps": len(measured_cases),
        "c1_decode_tok_s": statistics.median(dec_rates) if dec_rates else 0.0,
        "prefill_tok_s": statistics.median(pref_rates) if pref_rates else 0.0,
        "prefill_ms_median": statistics.median(pref_ms_vals) if pref_ms_vals else 0.0,
        "load_s": float(doc.get("load_s", 0.0)),
        "cases": measured_cases,
    }


def _run_quality_single_prompt(
    args: argparse.Namespace,
    p: dict[str, Any],
    td_path: Path,
    extra_args: list[str],
) -> tuple[bool, Path, list[int], str]:
    pid = p["id"]
    eval_pos = p["eval_positions"]
    tok_file = td_path / f"{pid}.ids"
    tok_file.write_text(" ".join(str(x) for x in p["token_ids"]) + "\n", encoding="utf-8")
    cand_bin = td_path / f"{pid}.cand.bin"
    bench_json = td_path / f"{pid}.json"

    cmd = [
        str(args.engine),
        "--model",
        str(args.model),
        "--token-ids-file",
        str(tok_file),
        "--max-tokens",
        str(len(p["greedy_ids"])),
        "--greedy",
        "--eval-positions",
        ",".join(str(x) for x in eval_pos),
        "--dump-logits",
        str(cand_bin),
        "--bench-json",
        str(bench_json),
    ]
    if args.max_ctx is not None and not _has_flag(extra_args, "--max-ctx"):
        cmd.extend(["--max-ctx", str(int(args.max_ctx))])
    if args.prefill_chunk is not None and not _has_flag(extra_args, "--prefill-chunk"):
        cmd.extend(["--prefill-chunk", str(int(args.prefill_chunk))])
    cmd.extend(extra_args)

    rc, out, err, _peak_gib, breached = run_engine_cmd(cmd, cap_gib=args.mem_cap_gib)
    if rc != 0 or breached or not cand_bin.exists():
        return False, cand_bin, [], f"engine_fail:{pid}:rc={rc}:breached={breached}:{err[-240:]}"
    parsed = parse_engine_output(out, bench_json)
    return True, cand_bin, [int(x) for x in parsed.get("generated_token_ids", [])], ""


def mode_quality(args: argparse.Namespace) -> int:
    manifest = json.loads((args.ref_dir / "manifest.json").read_text(encoding="utf-8"))
    gate = QUALITY_GATES[args.recipe]
    extra_args = shlex.split(args.engine_args) if args.engine_args else []
    prompts = list(manifest.get("prompts") or [])

    all_kl: list[float] = []
    all_cos: list[float] = []
    all_nll_ref: list[float] = []
    all_nll_cand: list[float] = []
    top1_ok = 0
    top1_tot = 0
    greedy_matches = 0
    greedy_tot = 0
    flags: list[str] = []
    max_rmse = 0.0
    max_abs = 0.0
    boots = 0

    with tempfile.TemporaryDirectory(prefix="inkling2_qual_") as td:
        td_path = Path(td)
        cand_bins: dict[str, Path] = {}
        gen_ids_map: dict[str, list[int]] = {}

        if not args.separate_boots and prompts:
            summary_path = td_path / "quality_summary.json"
            batch_path = td_path / "quality_cases.json"
            qual_cases: list[dict[str, Any]] = []
            tok_dump_paths: dict[str, Path] = {}
            max_need = 0
            for p in prompts:
                pid = p["id"]
                cand_bin = td_path / f"{pid}.cand.bin"
                tok_dump = td_path / f"{pid}.tokens"
                cand_bins[pid] = cand_bin
                tok_dump_paths[pid] = tok_dump
                g_len = len(p["greedy_ids"])
                max_need = max(max_need, len(p["token_ids"]) + g_len + 64)
                qual_cases.append(
                    _make_batch_case(
                        pid,
                        p,
                        max_tokens=g_len,
                        dump_tokens=tok_dump,
                        eval_positions=[int(x) for x in p["eval_positions"]],
                        dump_logits=cand_bin,
                    )
                )
            batch_manifest = {"summary_out": str(summary_path), "cases": qual_cases}
            batch_path.write_text(json.dumps(batch_manifest, indent=2) + "\n", encoding="utf-8")
            max_ctx_arg = max(args.max_ctx, max_need) if args.max_ctx is not None else max_need
            cmd = build_batch_engine_cmd(
                args.engine,
                args.model,
                batch_path,
                summary_json=summary_path,
                max_ctx=max_ctx_arg,
                prefill_chunk=args.prefill_chunk,
                extra_args=extra_args,
            )
            boots += 1
            rc, out, err, _pmem, breached = run_engine_cmd(
                cmd,
                cap_gib=args.mem_cap_gib,
                timeout_s=max(600.0, 120.0 + 60.0 * len(prompts)),
            )
            if rc != 0 or breached:
                flags.append(f"engine_fail:batch:rc={rc}:breached={breached}")
                log(f"ERROR on quality batch: rc={rc} breached={breached} stderr={err[-400:]}")
            else:
                bs = parse_batch_summary(out, summary_path, require_decode=False)
                by_name = {str(c.get("name", "")): c for c in bs.get("cases", [])}
                for p in prompts:
                    pid = p["id"]
                    c = by_name.get(pid, {})
                    toks = [int(x) for x in (c.get("tokens") or [])]
                    if not toks:
                        toks = read_token_file(tok_dump_paths[pid])
                    if toks:
                        gen_ids_map[pid] = toks

                missing = [p for p in prompts if not cand_bins[p["id"]].exists()]
                if missing:
                    log(
                        f"NOTE: engine --batch-cases did not emit per-case dump_logits for "
                        f"{len(missing)}/{len(prompts)} prompts; falling back to per-prompt "
                        f"--eval-positions --dump-logits."
                    )
                    for p in missing:
                        boots += 1
                        ok_s, cbin, gids, err_msg = _run_quality_single_prompt(args, p, td_path, extra_args)
                        if not ok_s:
                            flags.append(err_msg.split(":", 3)[0] + ":" + p["id"])
                            log(f"ERROR on {p['id']}: {err_msg}")
                            break
                        cand_bins[p["id"]] = cbin
                        if gids:
                            gen_ids_map[p["id"]] = gids
        else:
            for p in prompts:
                boots += 1
                ok_s, cbin, gids, err_msg = _run_quality_single_prompt(args, p, td_path, extra_args)
                if not ok_s:
                    flags.append(f"engine_fail:{p['id']}")
                    log(f"ERROR on {p['id']}: {err_msg}")
                    break
                cand_bins[p["id"]] = cbin
                gen_ids_map[p["id"]] = gids

        if not flags:
            for p in prompts:
                pid = p["id"]
                eval_pos = p["eval_positions"]
                vocab_size = int(p["vocab_size"])
                ref_bin = args.ref_dir / p["logits_file"]
                cand_bin = cand_bins.get(pid)
                if cand_bin is None or not cand_bin.exists():
                    flags.append(f"missing_logits:{pid}")
                    break
                ref = load_logits_f32(ref_bin, len(eval_pos), vocab_size)
                cand = load_logits_f32(cand_bin, len(eval_pos), vocab_size)
                ev = evaluate_logits_pair(ref, cand, p["positions"])
                if ev.get("nan_inf"):
                    flags.append(f"nan_inf:{pid}")
                    break

                all_kl.extend(ev["kl_rows"])
                all_cos.extend(ev["cosine_rows"])
                all_nll_ref.extend(ev["nll_ref"])
                all_nll_cand.extend(ev["nll_cand"])
                top1_ok += ev["top1_matches"]
                top1_tot += ev["num_rows"]
                max_rmse = max(max_rmse, ev["rmse"])
                max_abs = max(max_abs, ev["max_abs"])

                gen_ids = gen_ids_map.get(pid, [])
                ref_gids = p["greedy_ids"]
                n_cmp = min(len(gen_ids), len(ref_gids))
                m_g = sum(1 for a, b in zip(gen_ids[:n_cmp], ref_gids[:n_cmp]) if a == b)
                greedy_matches += m_g
                greedy_tot += len(ref_gids)
                log(
                    f"  {pid:15s}: kl_mean={statistics.mean(ev['kl_rows']):.6f} "
                    f"kl_max={max(ev['kl_rows']):.6f} cos={ev['cosine_mean']:.6f} "
                    f"top1={ev['top1_matches']}/{ev['num_rows']} rmse={ev['rmse']:.5f} "
                    f"greedy={m_g}/{len(ref_gids)}"
                )

    if flags or top1_tot == 0:
        print("quality_pass: false")
        print(f"boots: {boots}")
        print(f"flags: {','.join(flags) if flags else 'no_eval'}")
        return 1

    kl_mean = float(statistics.mean(all_kl))
    kl_median = float(statistics.median(all_kl))
    kl_p95 = _percentile(all_kl, 95.0)
    kl_max = float(max(all_kl))
    cosine_mean = float(statistics.mean(all_cos)) if all_cos else 0.0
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
    print(f"cosine_mean: {cosine_mean:.6f}")
    print(f"delta_nll: {delta_nll:.6f}")
    print(f"ppl_ratio: {ppl_ratio:.6f}")
    print(f"top1_agree: {top1_agree:.4f}")
    print(f"greedy16_agree: {greedy_matches}/{greedy_tot}")
    print(f"logit_rmse: {max_rmse:.6f}")
    print(f"logit_max_abs: {max_abs:.6f}")
    print(f"boots: {boots}")
    print(f"flags: {'none' if passed else 'gate_failed'}")
    return 0 if passed else 1


def run_bench_panel_separate(
    engine: Path,
    model: Path,
    prompts: list[dict[str, Any]],
    max_tokens: int,
    extra_args: list[str],
    cap_gib: float,
    *,
    prefill_only: bool = False,
    max_ctx: int | None = None,
    prefill_chunk: int | None = None,
) -> dict[str, Any]:
    dec_rates: list[float] = []
    pref_rates: list[float] = []
    pref_ms_vals: list[float] = []
    peak_mem = 0.0
    load_s = 0.0
    boots = 0
    eff_max_tokens = 0 if prefill_only else int(max_tokens)

    with tempfile.TemporaryDirectory(prefix="inkling2_bench_sep_") as td:
        td_path = Path(td)
        for idx, p in enumerate(prompts):
            pid = f"{p.get('id', 'p')}_{idx}"
            tok_file = td_path / f"{pid}.ids"
            tok_file.write_text(" ".join(str(x) for x in p["token_ids"]) + "\n", encoding="utf-8")
            bj = td_path / f"{pid}.json"
            cmd = [
                str(engine),
                "--model",
                str(model),
                "--token-ids-file",
                str(tok_file),
                "--max-tokens",
                str(eff_max_tokens),
                "--greedy",
                "--bench-json",
                str(bj),
            ]
            if max_ctx is not None and not _has_flag(extra_args, "--max-ctx"):
                cmd.extend(["--max-ctx", str(int(max_ctx))])
            if prefill_chunk is not None and not _has_flag(extra_args, "--prefill-chunk"):
                cmd.extend(["--prefill-chunk", str(int(prefill_chunk))])
            cmd.extend(extra_args)

            boots += 1
            rc, out, err, pmem, breached = run_engine_cmd(cmd, cap_gib=cap_gib)
            peak_mem = max(peak_mem, pmem)
            if rc != 0 or breached:
                return {"ok": False, "boots": boots, "err": f"rc={rc} breached={breached} {err[-200:]}"}
            m = parse_engine_output(out, bj)
            if m.get("decode_ms", 0) > 0 and m.get("decode_tokens", 0) > 0:
                dec_rates.append(m["decode_tokens"] / (m["decode_ms"] / 1000.0))
            if m.get("prefill_ms", 0) > 0 and m.get("prefill_tokens", 0) > 0:
                pref_ms_vals.append(float(m["prefill_ms"]))
                pref_rates.append(m["prefill_tokens"] / (m["prefill_ms"] / 1000.0))
            if m.get("load_s", 0) > 0:
                load_s = float(m["load_s"])

    ok = bool(pref_rates) if prefill_only else bool(dec_rates)
    return {
        "ok": ok,
        "boots": boots,
        "reps": len(pref_rates) if prefill_only else len(dec_rates),
        "c1_decode_tok_s": statistics.median(dec_rates) if dec_rates else 0.0,
        "prefill_tok_s": statistics.median(pref_rates) if pref_rates else 0.0,
        "prefill_ms_median": statistics.median(pref_ms_vals) if pref_ms_vals else 0.0,
        "mem_peak_gib": peak_mem,
        "load_s": load_s,
    }


def run_bench_panel(
    engine: Path,
    model: Path,
    prompts: list[dict[str, Any]],
    max_tokens: int,
    extra_args: list[str],
    cap_gib: float,
    *,
    separate_boots: bool = False,
    prefill_only: bool = False,
    max_ctx: int | None = None,
    prefill_chunk: int | None = None,
) -> dict[str, Any]:
    if separate_boots:
        return run_bench_panel_separate(
            engine,
            model,
            prompts,
            max_tokens,
            extra_args,
            cap_gib,
            prefill_only=prefill_only,
            max_ctx=max_ctx,
            prefill_chunk=prefill_chunk,
        )

    with tempfile.TemporaryDirectory(prefix="inkling2_bench_") as td:
        td_path = Path(td)
        manifest_path = td_path / "batch_cases.json"
        summary_path = td_path / "batch_summary.json"
        manifest = build_batch_manifest(
            prompts,
            max_tokens=max_tokens,
            summary_out=summary_path,
            include_warmup=True,
            prefill_only=prefill_only,
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        cmd = build_batch_engine_cmd(
            engine,
            model,
            manifest_path,
            summary_json=summary_path,
            max_ctx=max_ctx,
            prefill_chunk=prefill_chunk,
            extra_args=extra_args,
        )
        timeout_s = max(600.0, 120.0 + 60.0 * len(prompts))
        rc, out, err, pmem, breached = run_engine_cmd(cmd, cap_gib=cap_gib, timeout_s=timeout_s)
        if rc != 0 or breached:
            return {"ok": False, "boots": 1, "err": f"rc={rc} breached={breached} {err[-240:]}"}

        parsed = parse_batch_summary(out, summary_path, require_decode=not prefill_only)
        parsed["mem_peak_gib"] = pmem
        parsed["boots"] = 1
        if not parsed.get("ok"):
            return {"ok": False, "boots": 1, "err": f"invalid_batch_summary {err[-240:]}"}
        return parsed


def mode_bench(args: argparse.Namespace) -> int:
    prompts_doc = json.loads(args.prompts.read_text(encoding="utf-8"))
    prompts = expand_prompt_panel(prompts_doc, args.reps)
    extra_args = shlex.split(args.engine_args) if args.engine_args else []
    ceiling = CEILINGS_NO_SPEC[args.recipe]

    ctl_a: dict[str, Any] | None = None
    ctl_b: dict[str, Any] | None = None
    if args.compare_control:
        ctl_a = run_bench_panel(
            args.compare_control,
            args.model,
            prompts,
            args.max_tokens,
            extra_args,
            args.mem_cap_gib,
            separate_boots=args.separate_boots,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
        )
        cand = run_bench_panel(
            args.engine,
            args.model,
            prompts,
            args.max_tokens,
            extra_args,
            args.mem_cap_gib,
            separate_boots=args.separate_boots,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
        )
        ctl_b = run_bench_panel(
            args.compare_control,
            args.model,
            prompts,
            args.max_tokens,
            extra_args,
            args.mem_cap_gib,
            separate_boots=args.separate_boots,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
        )
        if not (ctl_a["ok"] and cand["ok"] and ctl_b["ok"]):
            print("bench_ok: false")
            print(f"flags: ctl_a={ctl_a.get('err')} cand={cand.get('err')} ctl_b={ctl_b.get('err')}")
            return 1
        beats_both = cand["c1_decode_tok_s"] > max(ctl_a["c1_decode_tok_s"], ctl_b["c1_decode_tok_s"])
        pref_base = 0.5 * (ctl_a["prefill_tok_s"] + ctl_b["prefill_tok_s"])
        pref_ok = (pref_base <= 0) or (cand["prefill_tok_s"] >= 0.97 * pref_base)
        mem_ok = (args.mem_cap_gib <= 0) or (cand["mem_peak_gib"] <= args.mem_cap_gib)
        verdict = "PASS" if (beats_both and pref_ok and mem_ok) else "FAIL"
        total_boots = int(ctl_a.get("boots", 0)) + int(cand.get("boots", 0)) + int(ctl_b.get("boots", 0))
    else:
        cand = run_bench_panel(
            args.engine,
            args.model,
            prompts,
            args.max_tokens,
            extra_args,
            args.mem_cap_gib,
            separate_boots=args.separate_boots,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
        )
        if not cand["ok"]:
            print("bench_ok: false")
            print(f"flags: {cand.get('err')}")
            return 1
        verdict = "SINGLE"
        total_boots = int(cand.get("boots", 0))

    ceil_pct = 100.0 * cand["c1_decode_tok_s"] / ceiling
    print("bench_ok: true")
    print(f"c1_decode_tok_s: {cand['c1_decode_tok_s']:.2f}")
    print(f"prefill_tok_s: {cand['prefill_tok_s']:.1f}")
    print(f"ceiling_pct: {ceil_pct:.1f}%")
    print(f"mem_peak_gib: {cand['mem_peak_gib']:.2f}")
    print(f"load_s: {cand['load_s']:.2f}")
    if ctl_a is not None and ctl_b is not None:
        print(f"ctl_a_decode_tok_s: {ctl_a['c1_decode_tok_s']:.2f}")
        print(f"ctl_b_decode_tok_s: {ctl_b['c1_decode_tok_s']:.2f}")
        print(f"ctl_a_prefill_tok_s: {ctl_a['prefill_tok_s']:.1f}")
        print(f"ctl_b_prefill_tok_s: {ctl_b['prefill_tok_s']:.1f}")
    print(f"boots: {total_boots}")
    print(f"ab_verdict: {verdict}")
    print("flags: none")

    if args.log_tsv:
        tsv = args.results_tsv
        if not tsv.exists():
            tsv.write_text(
                "commit\tc1_tok_s\tprefill_tok_s\tkl_mean\tmem_gb\tceiling_pct\tstatus\tdescription\n",
                encoding="utf-8",
            )
        status = "keep" if verdict in ("PASS", "SINGLE") else "discard"
        with open(tsv, "a", encoding="utf-8") as f:
            f.write(
                f"{git_short_rev()}\t{cand['c1_decode_tok_s']:.2f}\t{cand['prefill_tok_s']:.1f}\t"
                f"{args.kl_label}\t{cand['mem_peak_gib']:.2f}\t{ceil_pct:.1f}%\t{status}\t{args.description}\n"
            )
    return 0


def mode_prefill(args: argparse.Namespace) -> int:
    prompts_doc = json.loads(args.prompts.read_text(encoding="utf-8"))
    prompts = expand_prompt_panel(prompts_doc, args.reps)
    extra_args = shlex.split(args.engine_args) if args.engine_args else []

    ctl_a: dict[str, Any] | None = None
    ctl_b: dict[str, Any] | None = None
    if args.compare_control:
        ctl_a = run_bench_panel(
            args.compare_control,
            args.model,
            prompts,
            0,
            extra_args,
            args.mem_cap_gib,
            separate_boots=args.separate_boots,
            prefill_only=True,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
        )
        cand = run_bench_panel(
            args.engine,
            args.model,
            prompts,
            0,
            extra_args,
            args.mem_cap_gib,
            separate_boots=args.separate_boots,
            prefill_only=True,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
        )
        ctl_b = run_bench_panel(
            args.compare_control,
            args.model,
            prompts,
            0,
            extra_args,
            args.mem_cap_gib,
            separate_boots=args.separate_boots,
            prefill_only=True,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
        )
        if not (ctl_a["ok"] and cand["ok"] and ctl_b["ok"]):
            print("prefill_ok: false")
            print(f"flags: ctl_a={ctl_a.get('err')} cand={cand.get('err')} ctl_b={ctl_b.get('err')}")
            return 1
        beats_both = cand["prefill_tok_s"] > max(ctl_a["prefill_tok_s"], ctl_b["prefill_tok_s"])
        mem_ok = (args.mem_cap_gib <= 0) or (cand["mem_peak_gib"] <= args.mem_cap_gib)
        verdict = "PASS" if (beats_both and mem_ok) else "FAIL"
        total_boots = int(ctl_a.get("boots", 0)) + int(cand.get("boots", 0)) + int(ctl_b.get("boots", 0))
    else:
        cand = run_bench_panel(
            args.engine,
            args.model,
            prompts,
            0,
            extra_args,
            args.mem_cap_gib,
            separate_boots=args.separate_boots,
            prefill_only=True,
            max_ctx=args.max_ctx,
            prefill_chunk=args.prefill_chunk,
        )
        if not cand["ok"]:
            print("prefill_ok: false")
            print(f"flags: {cand.get('err')}")
            return 1
        verdict = "SINGLE"
        total_boots = int(cand.get("boots", 0))

    print("prefill_ok: true")
    print(f"prefill_tok_s: {cand['prefill_tok_s']:.1f}")
    print(f"prefill_ms_median: {cand['prefill_ms_median']:.2f}")
    print(f"mem_peak_gib: {cand['mem_peak_gib']:.2f}")
    print(f"load_s: {cand['load_s']:.2f}")
    if ctl_a is not None and ctl_b is not None:
        print(f"ctl_a_prefill_tok_s: {ctl_a['prefill_tok_s']:.1f}")
        print(f"ctl_b_prefill_tok_s: {ctl_b['prefill_tok_s']:.1f}")
    print(f"boots: {total_boots}")
    print(f"ab_verdict: {verdict}")
    print("flags: none")
    return 0


def _resolve_tokenizer_dir(args: argparse.Namespace, prompts_doc: dict[str, Any]) -> Path:
    if (args.model / "tokenizer.json").exists():
        return args.model
    doc_dir = prompts_doc.get("model_dir")
    if doc_dir:
        p = Path(doc_dir)
        if p.exists():
            return p
        if (ROOT / p).exists():
            return ROOT / p
    return args.model


def mode_needle(args: argparse.Namespace) -> int:
    prompts_doc = json.loads(args.prompts.read_text(encoding="utf-8"))
    extra_args = shlex.split(args.engine_args) if args.engine_args else []
    tok = TokenDecoder(_resolve_tokenizer_dir(args, prompts_doc))

    tests = list(prompts_doc["long_context_prompts"])
    passed_cnt = 0
    total_cnt = 0
    peak_mem = 0.0
    boots = 0

    with tempfile.TemporaryDirectory(prefix="inkling2_needle_") as td:
        td_path = Path(td)
        if not args.separate_boots and tests:
            summary_path = td_path / "needle_summary.json"
            manifest_path = td_path / "needle_cases.json"
            cases: list[dict[str, Any]] = []
            tok_dump_paths: dict[str, Path] = {}
            max_need = 0
            for idx, p in enumerate(tests):
                pid = str(p.get("id", f"needle_{idx}"))
                rec_max = int(p.get("recommended_max_tokens", 96))
                max_need = max(max_need, len(p["token_ids"]) + rec_max + 64)
                dump_path = td_path / f"{pid}_{idx}.tokens"
                case_name = f"{pid}_{idx}"
                tok_dump_paths[case_name] = dump_path
                cases.append(
                    _make_batch_case(
                        case_name,
                        p,
                        max_tokens=rec_max,
                        dump_tokens=dump_path,
                    )
                )
            manifest = {"summary_out": str(summary_path), "cases": cases}
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            max_ctx_arg = max(args.max_ctx, max_need) if args.max_ctx is not None else max_need
            cmd = build_batch_engine_cmd(
                args.engine,
                args.model,
                manifest_path,
                summary_json=summary_path,
                max_ctx=max_ctx_arg,
                prefill_chunk=args.prefill_chunk,
                extra_args=extra_args,
            )
            boots = 1
            rc, out, err, pmem, breached = run_engine_cmd(
                cmd,
                cap_gib=args.mem_cap_gib,
                timeout_s=max(600.0, 180.0 * len(tests)),
            )
            peak_mem = max(peak_mem, pmem)
            if rc != 0 or breached:
                log(f"ERROR on needle batch: rc={rc} breached={breached} {err[-240:]}")
                total_cnt = sum(len(p["expected_needles"]) for p in tests)
            else:
                bs = parse_batch_summary(out, summary_path, require_decode=False)
                by_name = {str(c.get("name", "")): c for c in bs.get("cases", [])}
                for idx, p in enumerate(tests):
                    pid = str(p.get("id", f"needle_{idx}"))
                    case_name = f"{pid}_{idx}"
                    c = by_name.get(case_name, {})
                    gids = [int(x) for x in (c.get("tokens") or [])]
                    if not gids:
                        gids = read_token_file(tok_dump_paths[case_name])
                    gtext = tok.decode(gids, skip_special_tokens=False)
                    found = [code for code in p["expected_needles"] if code in gtext]
                    for code in p["expected_needles"]:
                        total_cnt += 1
                        if code in gtext:
                            passed_cnt += 1
                    log(
                        f"  {pid}: T={p.get('num_tokens', len(p['token_ids']))} "
                        f"found={found}/{p['expected_needles']} len={len(gids)} gen={gtext[:300]!r}"
                    )
        else:
            for p in tests:
                pid = p["id"]
                tok_file = td_path / f"{pid}.ids"
                tok_file.write_text(" ".join(str(x) for x in p["token_ids"]) + "\n", encoding="utf-8")
                bj = td_path / f"{pid}.json"
                rec_max = int(p.get("recommended_max_tokens", 96))
                cmd = [
                    str(args.engine),
                    "--model",
                    str(args.model),
                    "--token-ids-file",
                    str(tok_file),
                    "--max-tokens",
                    str(rec_max),
                    "--greedy",
                    "--bench-json",
                    str(bj),
                ]
                if args.max_ctx is not None and not _has_flag(extra_args, "--max-ctx"):
                    cmd.extend(["--max-ctx", str(int(args.max_ctx))])
                if args.prefill_chunk is not None and not _has_flag(extra_args, "--prefill-chunk"):
                    cmd.extend(["--prefill-chunk", str(int(args.prefill_chunk))])
                cmd.extend(extra_args)

                boots += 1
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
                log(
                    f"  {pid}: T={p.get('num_tokens', len(p['token_ids']))} "
                    f"found={found}/{p['expected_needles']} len={len(gids)} gen={gtext[:300]!r}"
                )

    ok = passed_cnt == total_cnt and total_cnt > 0
    print(f"needle_pass: {'true' if ok else 'false'}")
    print(f"needle_score: {passed_cnt}/{total_cnt}")
    print(f"mem_peak_gib: {peak_mem:.2f}")
    print(f"boots: {boots}")
    return 0 if ok else 1


def _write_synthetic_tokenizer(model_dir: Path) -> None:
    b2u = _gpt2_bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    tok_doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_doc), encoding="utf-8")


def _write_fake_engine(
    script_path: Path,
    log_path: Path,
    *,
    decode_tok_s: float = 55.0,
    prefill_tok_s: float = 4200.0,
    support_batch_logits: bool = True,
    ref_dir: Path | None = None,
) -> None:
    code = f"""#!{sys.executable}
import json
import os
import re
import sys
from pathlib import Path

LOG_PATH = Path({str(log_path)!r})
DECODE_TOK_S = {float(decode_tok_s)!r}
PREFILL_TOK_S = {float(prefill_tok_s)!r}
SUPPORT_BATCH_LOGITS = {bool(support_batch_logits)!r}
REF_DIR = Path({str(ref_dir)!r}) if {ref_dir is not None!r} else None

def main() -> int:
    argv = sys.argv[1:]
    args = {{}}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--model", "--batch-cases", "--token-ids-file", "--token-ids",
                 "--max-tokens", "--max-ctx", "--prefill-chunk", "--bench-json",
                 "--eval-positions", "--dump-logits", "--dump-tokens"):
            args[a] = argv[i + 1]
            i += 2
        else:
            args[a] = True
            i += 1

    rec = {{"argv": argv, "batch": "--batch-cases" in args}}
    with open(LOG_PATH, "a", encoding="utf-8") as lf:
        lf.write(json.dumps(rec) + "\\n")

    if "--batch-cases" in args:
        manifest = json.loads(Path(args["--batch-cases"]).read_text(encoding="utf-8"))
        summary_out = manifest.get("summary_out") or args.get("--bench-json")
        cases_out = []
        print("load_s: 1.2500")
        for idx, c in enumerate(manifest["cases"]):
            name = c.get("name", f"case_{{idx}}")
            tids = [int(x) for x in (c.get("token_ids") or [1, 2, 3, 4])]
            prefill_only = bool(c.get("prefill_only", False))
            max_tok = 0 if prefill_only else int(c.get("max_tokens", args.get("--max-tokens", 16)))
            pref_ms = 1000.0 * len(tids) / PREFILL_TOK_S
            gen = []
            if max_tok > 0:
                raw_text = bytes(t for t in tids if 0 <= t < 256).decode("utf-8", errors="ignore")
                found_codes = re.findall(r"CODE_[A-Z0-9]+", raw_text)
                if found_codes:
                    reply = " ".join(found_codes).encode("utf-8")
                    gen = list(reply[:max_tok])
                elif REF_DIR is not None and (REF_DIR / "manifest.json").exists():
                    ref_m = json.loads((REF_DIR / "manifest.json").read_text(encoding="utf-8"))
                    matched = [p for p in ref_m["prompts"] if p["id"] == name]
                    if matched:
                        gen = [int(x) for x in matched[0]["greedy_ids"][:max_tok]]
                    else:
                        gen = [100 + k for k in range(max_tok)]
                else:
                    gen = [100 + k for k in range(max_tok)]

            if SUPPORT_BATCH_LOGITS and c.get("dump_logits") and REF_DIR is not None:
                ref_m = json.loads((REF_DIR / "manifest.json").read_text(encoding="utf-8"))
                matched = [p for p in ref_m["prompts"] if p["id"] == name]
                if matched:
                    src = REF_DIR / matched[0]["logits_file"]
                    Path(c["dump_logits"]).write_bytes(src.read_bytes())

            if c.get("dump_tokens"):
                Path(c["dump_tokens"]).write_text(" ".join(str(x) for x in gen) + ("\\n" if gen else ""), encoding="utf-8")

            dec_steps = max(0, len(gen) - 1)
            dec_ms = (1000.0 * dec_steps / DECODE_TOK_S) if dec_steps > 0 else 0.0
            dec_tps = (1000.0 * dec_steps / dec_ms) if dec_ms > 0 else 0.0
            pref_tps = (1000.0 * len(tids) / pref_ms) if pref_ms > 0 else 0.0
            wall_ms = pref_ms + dec_ms
            print(
                f"case[{{idx}}] {{name}}: prompt={{len(tids)}} gen={{len(gen)}} "
                f"prefill={{pref_ms:.2f}}ms ({{pref_tps:.1f}} tok/s) "
                f"decode={{dec_ms:.2f}}ms ({{dec_tps:.1f}} tok/s) wall={{wall_ms:.2f}}ms"
            )
            cases_out.append({{
                "name": name,
                "prompt_tokens": len(tids),
                "gen_tokens": len(gen),
                "prefill_ms": round(pref_ms, 3),
                "prefill_tok_s": round(pref_tps, 3),
                "decode_ms": round(dec_ms, 3),
                "decode_tok_s": round(dec_tps, 3),
                "wall_ms": round(wall_ms, 3),
                "tokens": gen,
            }})
        if summary_out:
            Path(summary_out).write_text(
                json.dumps({{"arch": "inkling2", "load_s": 1.25, "cases": cases_out}}, indent=2) + "\\n",
                encoding="utf-8",
            )
        return 0

    # Single-case path
    tids = [int(x) for x in Path(args["--token-ids-file"]).read_text(encoding="utf-8").split()]
    max_tok = int(args.get("--max-tokens", 16))
    pref_ms = 1000.0 * len(tids) / PREFILL_TOK_S
    gen = []
    if max_tok > 0:
        raw_text = bytes(t for t in tids if 0 <= t < 256).decode("utf-8", errors="ignore")
        found_codes = re.findall(r"CODE_[A-Z0-9]+", raw_text)
        if found_codes:
            gen = list(" ".join(found_codes).encode("utf-8")[:max_tok])
        elif REF_DIR is not None and (REF_DIR / "manifest.json").exists():
            ref_m = json.loads((REF_DIR / "manifest.json").read_text(encoding="utf-8"))
            matched = [p for p in ref_m["prompts"] if p["token_ids"] == tids]
            gen = [int(x) for x in matched[0]["greedy_ids"][:max_tok]] if matched else [100 + k for k in range(max_tok)]
        else:
            gen = [100 + k for k in range(max_tok)]

    if "--dump-logits" in args and REF_DIR is not None:
        ref_m = json.loads((REF_DIR / "manifest.json").read_text(encoding="utf-8"))
        matched = [p for p in ref_m["prompts"] if p["token_ids"] == tids]
        if matched:
            Path(args["--dump-logits"]).write_bytes((REF_DIR / matched[0]["logits_file"]).read_bytes())

    dec_steps = max(0, len(gen) - 1)
    dec_ms = (1000.0 * dec_steps / DECODE_TOK_S) if dec_steps > 0 else 0.0
    print("load_s: 1.2500")
    print("gpu_gb: 14.5000")
    print(f"prefill_tokens: {{len(tids)}}")
    print(f"prefill_ms: {{pref_ms:.3f}}")
    print(f"decode_tokens: {{dec_steps}}")
    print(f"decode_ms: {{dec_ms:.3f}}")
    print("generated_token_ids: " + " ".join(str(x) for x in gen))
    if "--bench-json" in args:
        Path(args["--bench-json"]).write_text(
            json.dumps({{
                "load_s": 1.25,
                "gpu_gb": 14.5,
                "prefill_tokens": len(tids),
                "prefill_ms": pref_ms,
                "decode_tokens": dec_steps,
                "decode_ms": dec_ms,
                "generated_token_ids": gen,
            }}),
            encoding="utf-8",
        )
    return 0

if __name__ == "__main__":
    sys.exit(main())
"""
    script_path.write_text(code, encoding="utf-8")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)


def run_self_test() -> int:
    # 1. FP64 accuracy math (KL, cosine, delta_nll, top-1, rmse, max_abs, NaN)
    ref_rows = [[1.0, 3.0, -2.0, 0.5], [2.5, -1.0, 0.2, 0.1]]
    cand_same = [[1.0, 3.0, -2.0, 0.5], [2.5, -1.0, 0.2, 0.1]]
    cand_diff = [[3.2, 1.0, -2.0, 0.5], [2.5, -1.0, 0.2, 0.1]]
    cand_nan = [[float("nan"), 3.0, -2.0, 0.5], [2.5, -1.0, 0.2, 0.1]]
    meta = [{"next_token": 1}, {"next_token": 0}]
    if np is not None:
        r_arr = np.array(ref_rows, dtype=np.float32)
        ev_same = evaluate_logits_pair(r_arr, np.array(cand_same, dtype=np.float32), meta)
        ev_diff = evaluate_logits_pair(r_arr, np.array(cand_diff, dtype=np.float32), meta)
        ev_nan = evaluate_logits_pair(r_arr, np.array(cand_nan, dtype=np.float32), meta)
    else:
        ev_same = evaluate_logits_pair(ref_rows, cand_same, meta)
        ev_diff = evaluate_logits_pair(ref_rows, cand_diff, meta)
        ev_nan = evaluate_logits_pair(ref_rows, cand_nan, meta)
    assert not ev_same["nan_inf"] and max(ev_same["kl_rows"]) < 1e-12
    assert abs(ev_same["cosine_mean"] - 1.0) < 1e-12 and ev_same["top1_agree"] == 1.0
    assert not ev_diff["nan_inf"] and ev_diff["kl_rows"][0] > 0.4 and ev_diff["top1_agree"] == 0.5
    assert ev_diff["cosine_mean"] < 1.0 and ev_nan["nan_inf"] is True

    with tempfile.TemporaryDirectory(prefix="inkling2_harness_selftest_") as td:
        td_path = Path(td)
        model_dir = td_path / "fake_model"
        _write_synthetic_tokenizer(model_dir)

        # Synthetic prompts.json (standard + long-context needles)
        p1_toks = list(b"Prompt one about hydrothermal vents.")
        p2_toks = list(b"Prompt two about CUDA tensor cores.")
        p3_toks = list(b"Prompt three about number theory.")
        n1_toks = list(b"Report A: secret is CODE_ALPHA11 end.")
        n2_toks = list(b"Report B: codes CODE_BETA22 and CODE_GAMMA33 end.")
        prompts_path = td_path / "prompts.json"
        prompts_doc = {
            "version": 1,
            "model_dir": str(model_dir),
            "standard_prompts": [
                {"id": "p1", "token_ids": p1_toks, "num_tokens": len(p1_toks)},
                {"id": "p2", "token_ids": p2_toks, "num_tokens": len(p2_toks)},
                {"id": "p3", "token_ids": p3_toks, "num_tokens": len(p3_toks)},
            ],
            "long_context_prompts": [
                {
                    "id": "needle_a",
                    "token_ids": n1_toks,
                    "num_tokens": len(n1_toks),
                    "recommended_max_tokens": 32,
                    "expected_needles": ["CODE_ALPHA11"],
                },
                {
                    "id": "needle_b",
                    "token_ids": n2_toks,
                    "num_tokens": len(n2_toks),
                    "recommended_max_tokens": 48,
                    "expected_needles": ["CODE_BETA22", "CODE_GAMMA33"],
                },
            ],
        }
        prompts_path.write_text(json.dumps(prompts_doc), encoding="utf-8")

        # Synthetic ref_logits/manifest.json + binary logits
        ref_dir = td_path / "ref_logits"
        ref_dir.mkdir()
        vocab_small = 16
        ref_prompts = []
        for idx, (pid, toks) in enumerate([("q1", [10, 11, 12, 13]), ("q2", [20, 21, 22, 23, 24])]):
            rows_flat = []
            for r in range(2):
                for v in range(vocab_small):
                    rows_flat.append(float((v == (idx + r + 1)) * 5.0 - 0.1 * v))
            bin_name = f"{pid}.logits.bin"
            (ref_dir / bin_name).write_bytes(struct.pack(f"<{len(rows_flat)}f", *rows_flat))
            ref_prompts.append(
                {
                    "id": pid,
                    "token_ids": toks,
                    "eval_positions": [0, 1],
                    "vocab_size": vocab_small,
                    "logits_file": bin_name,
                    "greedy_ids": [1, 2, 3, 4],
                    "positions": [{"pos": 0, "next_token": idx + 1}, {"pos": 1, "next_token": idx + 2}],
                }
            )
        (ref_dir / "manifest.json").write_text(json.dumps({"prompts": ref_prompts}), encoding="utf-8")

        # 2. Manifest builder & summary parser checks
        panel = expand_prompt_panel(prompts_doc, reps=4)
        assert len(panel) == 4 and panel[0]["id"] == "p1" and panel[3]["id"] == "p1"
        m_bench = build_batch_manifest(panel, max_tokens=32, summary_out=td_path / "s.json", include_warmup=True)
        assert len(m_bench["cases"]) == 5 and m_bench["cases"][0]["name"] == WARMUP_CASE_NAME
        assert m_bench["cases"][0]["max_tokens"] == 16 and m_bench["cases"][1]["max_tokens"] == 32
        assert m_bench["cases"][1]["token_ids"] == p1_toks
        m_pref = build_batch_manifest(panel, max_tokens=0, summary_out=td_path / "sp.json", prefill_only=True)
        assert all(c.get("prefill_only") is True and c["max_tokens"] == 0 for c in m_pref["cases"])

        def _run_cli(argv: list[str]) -> tuple[int, str]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(argv)
            return rc, buf.getvalue()

        def _boot_count(log_file: Path) -> int:
            if not log_file.exists():
                return 0
            return len([ln for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()])

        # 3. End-to-end bench mode: load-once (boots == 1), compare-control (3 boots), separate-boots (N boots)
        cand_log = td_path / "cand.log"
        ctl_log = td_path / "ctl.log"
        cand_eng = td_path / "fake_cand.py"
        ctl_eng = td_path / "fake_ctl.py"
        _write_fake_engine(cand_eng, cand_log, decode_tok_s=62.5, prefill_tok_s=4500.0, ref_dir=ref_dir)
        _write_fake_engine(ctl_eng, ctl_log, decode_tok_s=58.0, prefill_tok_s=4400.0, ref_dir=ref_dir)

        rc, out = _run_cli([
            "--mode", "bench",
            "--engine", str(cand_eng),
            "--model", str(model_dir),
            "--prompts", str(prompts_path),
            "--reps", "4",
            "--max-tokens", "24",
        ])
        assert rc == 0 and "bench_ok: true" in out and "boots: 1" in out, out
        assert _boot_count(cand_log) == 1, _boot_count(cand_log)

        cand_log.unlink()
        tsv_path = td_path / "results.tsv"
        rc, out = _run_cli([
            "--mode", "bench",
            "--engine", str(cand_eng),
            "--compare-control", str(ctl_eng),
            "--model", str(model_dir),
            "--prompts", str(prompts_path),
            "--reps", "4",
            "--max-tokens", "24",
            "--log-tsv",
            "--results-tsv", str(tsv_path),
            "--description", "selftest_ab_pass",
        ])
        assert rc == 0 and "ab_verdict: PASS" in out and "boots: 3" in out, out
        assert _boot_count(cand_log) == 1 and _boot_count(ctl_log) == 2
        assert tsv_path.exists() and "selftest_ab_pass" in tsv_path.read_text(encoding="utf-8")

        # Interleaved A/B FAIL when candidate is slower than control
        cand_log.unlink()
        ctl_log.unlink()
        rc, out = _run_cli([
            "--mode", "bench",
            "--engine", str(ctl_eng),
            "--compare-control", str(cand_eng),
            "--model", str(model_dir),
            "--prompts", str(prompts_path),
            "--reps", "3",
            "--max-tokens", "24",
        ])
        assert rc == 0 and "ab_verdict: FAIL" in out and "boots: 3" in out, out
        assert _boot_count(ctl_log) == 1 and _boot_count(cand_log) == 2

        cand_log.unlink()
        rc, out = _run_cli([
            "--mode", "bench",
            "--engine", str(cand_eng),
            "--model", str(model_dir),
            "--prompts", str(prompts_path),
            "--reps", "3",
            "--max-tokens", "24",
            "--separate-boots",
        ])
        assert rc == 0 and "bench_ok: true" in out and "boots: 3" in out, out
        assert _boot_count(cand_log) == 3

        # 4. End-to-end prefill mode: load-once (boots == 1), compare-control (3 boots), separate-boots (3 boots)
        cand_log.unlink()
        ctl_log.unlink()
        rc, out = _run_cli([
            "--mode", "prefill",
            "--engine", str(cand_eng),
            "--model", str(model_dir),
            "--prompts", str(prompts_path),
            "--reps", "4",
        ])
        assert rc == 0 and "prefill_ok: true" in out and "boots: 1" in out, out
        assert _boot_count(cand_log) == 1

        cand_log.unlink()
        rc, out = _run_cli([
            "--mode", "prefill",
            "--engine", str(cand_eng),
            "--compare-control", str(ctl_eng),
            "--model", str(model_dir),
            "--prompts", str(prompts_path),
            "--reps", "3",
        ])
        assert rc == 0 and "ab_verdict: PASS" in out and "boots: 3" in out, out
        assert _boot_count(cand_log) == 1 and _boot_count(ctl_log) == 2

        cand_log.unlink()
        rc, out = _run_cli([
            "--mode", "prefill",
            "--engine", str(cand_eng),
            "--model", str(model_dir),
            "--prompts", str(prompts_path),
            "--reps", "3",
            "--separate-boots",
        ])
        assert rc == 0 and "prefill_ok: true" in out and "boots: 3" in out, out
        assert _boot_count(cand_log) == 3

        # 5. End-to-end quality / accuracy mode:
        #    (a) 1-boot batch-logits capable engine
        cand_log.unlink()
        rc, out = _run_cli([
            "--mode", "accuracy",
            "--engine", str(cand_eng),
            "--model", str(model_dir),
            "--ref-dir", str(ref_dir),
        ])
        assert rc == 0 and "quality_pass: true" in out and "boots: 1" in out, out
        assert "kl_mean: 0.000000" in out and "cosine_mean: 1.000000" in out and "top1_agree: 1.0000" in out, out
        assert "greedy16_agree: 8/8" in out, out
        assert _boot_count(cand_log) == 1

        #    (b) Graceful fallback when engine does not emit dump_logits in --batch-cases
        fallback_log = td_path / "fallback.log"
        fallback_eng = td_path / "fake_fallback.py"
        _write_fake_engine(
            fallback_eng,
            fallback_log,
            support_batch_logits=False,
            ref_dir=ref_dir,
        )
        rc, out = _run_cli([
            "--mode", "quality",
            "--engine", str(fallback_eng),
            "--model", str(model_dir),
            "--ref-dir", str(ref_dir),
        ])
        assert rc == 0 and "quality_pass: true" in out and "greedy16_agree: 8/8" in out, out
        assert _boot_count(fallback_log) == 3  # 1 batch attempt + 2 fallback single-prompt boots

        #    (c) Explicit --separate-boots skips batch attempt
        fallback_log.unlink()
        rc, out = _run_cli([
            "--mode", "quality",
            "--engine", str(fallback_eng),
            "--model", str(model_dir),
            "--ref-dir", str(ref_dir),
            "--separate-boots",
        ])
        assert rc == 0 and "quality_pass: true" in out and "boots: 2" in out, out
        assert _boot_count(fallback_log) == 2

        # 6. End-to-end needle mode: load-once (boots == 1) and --separate-boots (boots == 2)
        cand_log.unlink()
        rc, out = _run_cli([
            "--mode", "needle",
            "--engine", str(cand_eng),
            "--model", str(model_dir),
            "--prompts", str(prompts_path),
        ])
        assert rc == 0 and "needle_pass: true" in out and "needle_score: 3/3" in out and "boots: 1" in out, out
        assert _boot_count(cand_log) == 1

        cand_log.unlink()
        rc, out = _run_cli([
            "--mode", "needle",
            "--engine", str(cand_eng),
            "--model", str(model_dir),
            "--prompts", str(prompts_path),
            "--separate-boots",
        ])
        assert rc == 0 and "needle_pass: true" in out and "needle_score: 3/3" in out and "boots: 2" in out, out
        assert _boot_count(cand_log) == 2

    print(
        "bench/inkling2/harness.py --self-test PASSED "
        "(accuracy/quality, bench, prefill, needle, compare-control, boots==1, separate-boots, FP64 KL/cos OK).",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini verification oracle & autoresearch benchmark harness")
    ap.add_argument(
        "--mode",
        choices=["quality", "accuracy", "bench", "prefill", "needle"],
        default="bench",
        help="Harness mode (default: bench; accuracy is an alias for quality)",
    )
    ap.add_argument("--engine", type=Path, default=DEFAULT_ENGINE, help="Path to build/inkling2_engine")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to Inkling-2-Mini model directory")
    ap.add_argument("--recipe", choices=list(QUALITY_GATES.keys()), default="native")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--ref-dir", type=Path, default=DEFAULT_REF_DIR)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-ctx", type=int, default=None)
    ap.add_argument("--prefill-chunk", type=int, default=None)
    ap.add_argument("--compare-control", type=Path, default=None)
    ap.add_argument("--engine-args", type=str, default="")
    ap.add_argument("--mem-cap-gib", type=float, default=112.0)
    ap.add_argument("--log-tsv", action="store_true")
    ap.add_argument("--results-tsv", type=Path, default=DEFAULT_RESULTS_TSV)
    ap.add_argument("--kl-label", type=str, default="NA")
    ap.add_argument("--description", type=str, default="")
    ap.add_argument(
        "--separate-boots",
        action="store_true",
        help="Opt into legacy per-case cold-boot isolation instead of load-once --batch-cases",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-CPU self-test with a temporary fake engine (zero GPU usage)",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.mode in ("quality", "accuracy"):
        return mode_quality(args)
    if args.mode == "bench":
        return mode_bench(args)
    if args.mode == "prefill":
        return mode_prefill(args)
    return mode_needle(args)


if __name__ == "__main__":
    sys.exit(main())
