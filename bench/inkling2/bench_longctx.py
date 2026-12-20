#!/usr/bin/env python3
"""Standalone Long-Context (8K / 32K / 128K / 512K / 1M) Prefill/Decode & Needle-in-a-Haystack
Benchmark for thinkingmachines/Inkling-2-Mini on NVIDIA DGX Spark (GB10, sm_121a).

By default, runs ALL `--ctx-lens` in ONE single load-once `inkling2_engine --batch-cases`
boot (sizing `--max-ctx` once to cover `max(ctx_lens) + max_tokens + 64`). Pass
`--separate-boots` to opt into legacy per-context-length isolated cold boots.

Examples:
  python3 bench/inkling2/bench_longctx.py --ctx-lens 8192,32768,131072 --kv-fp8 --dense-int8 --dspark-nvfp4 --needle
  python3 bench/inkling2/bench_longctx.py --ctx-lens 524288 --kv-fp8 --dense-int8 --dspark-nvfp4 --needle --max-tokens 192
  python3 bench/inkling2/bench_longctx.py --ctx-lens 1048576 --max-ctx 1052672 --prefill-chunk 1024 --kv-fp8 --dense-int8 --dspark-nvfp4 --needle
  python3 bench/inkling2/bench_longctx.py --self-test
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ENGINE = ROOT / "build" / "inkling2_engine"
DEFAULT_MODEL = ROOT / "models" / "Inkling-2-Mini"

HAYSTACK_SENTENCES = [
    "Geotechnical engineers logged piezometer readings across weathered basalt aquifers after seasonal snowmelt.",
    "Maritime historians traced nineteenth-century timber trade routes through archived harbour customs ledgers.",
    "Agronomists evaluated drought-tolerant barley cultivars across calcareous highland trial plots in autumn.",
    "Acoustic oceanographers calibrated drifting hydrophone arrays along continental shelf canyons at twilight.",
    "Metallurgists inspected grain-boundary carbide precipitation inside annealed nickel-chromium turbine blades.",
    "Cartographers reconciled barometric altimetry traverses with satellite interferometry across arid plateaus.",
    "Hydrologists compared sediment transport curves from acoustic Doppler flowmeters installed along aqueduct junctions.",
    "Seismologists analyzed broadband array waveforms to isolate faint regional shear waves from distant quarry blasts.",
    "Climatologists cross-checked ice-core sulfate anomalies against historical volcanic tephra chronologies.",
    "Structural engineers monitored thermal expansion joints on cable-stayed suspension spans during winter gales.",
    "Botanists catalogued alpine lichen colonization rates across recently deglaciated granite moraine ridges.",
    "Astronomers refined radial-velocity ephemerides using stabilized echelle spectrographs over multi-year baselines.",
    "Chemists characterized mesoporous silica catalysts with nitrogen sorption isotherms and powder diffraction.",
    "Paleontologists mapped articulated marine reptile vertebrae preserved within laminated Jurassic mudstones.",
    "Electrical engineers measured corona discharge inception voltages across porcelain insulator strings in fog.",
    "Forestry researchers tracked sap-flux velocity in old-growth cedar stands under shifting vapor pressure deficits.",
]

PROMPT_HEADER = (
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>Read the following archived technical report carefully. "
    "Several secret verification codes are embedded at different locations inside the report.\n\n"
    "--- REPORT START ---\n"
)

PROMPT_FOOTER = (
    "--- REPORT END ---\n\n"
    "List every secret verification code from the report in order (Code 1, Code 2, ...) "
    "using exact characters only.<|end_message|>"
)

BENCH_HEADER = (
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>Summarize the main recurring scientific themes "
    "present across the following archived technical log entries.\n\n"
    "--- LOG START ---\n"
)

BENCH_FOOTER = (
    "\n--- LOG END ---\n\n"
    "Provide a concise summary of the technical disciplines covered.<|end_message|>"
)

_CASE_LINE_RE = re.compile(
    r"^case\[\d+\]\s+(?P<name>\S+):\s+prompt=(?P<prompt_tokens>\d+)\s+gen=(?P<gen_tokens>\d+)\s+"
    r"prefill=(?P<prefill_ms>[0-9.]+)ms\s+\((?P<prefill_tok_s>[0-9.]+)\s+tok/s\)\s+"
    r"decode=(?P<decode_ms>[0-9.]+)ms\s+\((?P<decode_tok_s>[0-9.]+)\s+tok/s\)\s+"
    r"wall=(?P<wall_ms>[0-9.]+)ms$"
)
_STDERR_GPU_GB_RE = re.compile(r"\(GPU=(?P<gpu_gb>[0-9.]+)\s*GB")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


class InklingTokenizer:
    """Fast HF tokenizers/transformers wrapper with zero-dependency pure-Python BPE fallback."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._hf_tok = None
        self._rust_tok = None
        self._vocab: dict[str, int] = {}
        self._id_to_tok: dict[int, str] = {}
        self._added_str_to_id: dict[str, int] = {}
        self._added_id_to_str: dict[int, str] = {}
        self._merges: dict[tuple[str, str], int] = {}
        self._b2u = _gpt2_bytes_to_unicode()
        self._u2b = {v: k for k, v in self._b2u.items()}
        self._bpe_cache: dict[str, list[str]] = {}

        tok_json = model_dir / "tokenizer.json"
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

        # Pure-Python ByteLevel BPE loader from tokenizer.json
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        self._vocab = data["model"]["vocab"]
        self._id_to_tok = {v: k for k, v in self._vocab.items()}
        for at in data.get("added_tokens", []):
            self._added_str_to_id[at["content"]] = int(at["id"])
            self._added_id_to_str[int(at["id"])] = at["content"]
        for rank, m in enumerate(data["model"]["merges"]):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self._merges[(a, b)] = rank

        specials_esc = sorted(self._added_str_to_id.keys(), key=len, reverse=True)
        self._special_re = re.compile("|".join(re.escape(s) for s in specials_esc)) if specials_esc else None
        self._word_re = re.compile(
            r"[^\r\nA-Za-z0-9]?[A-Z]*[a-z]+(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL])?"
            r"|[^\r\nA-Za-z0-9]?[A-Z]+[a-z]*(?:'[sStTdDmM]|'[rR][eE]|'[vV][eE]|'[lL][lL])?"
            r"|[0-9]{1,3}"
            r"| ?[^\sA-Za-z0-9]+[\r\n/]*"
            r"|\s*[\r\n]+"
            r"|\s+(?!\S)|\s+"
        )

    def _bpe(self, token: str) -> list[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        while True:
            best_rank = None
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self._merges.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
        self._bpe_cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        if self._rust_tok is not None:
            return list(self._rust_tok.encode(text, add_special_tokens=False).ids)
        if self._hf_tok is not None:
            return list(self._hf_tok.encode(text, add_special_tokens=False))

        ids: list[int] = []
        pos = 0
        while pos < len(text):
            m = self._special_re.search(text, pos) if self._special_re else None
            end = m.start() if m else len(text)
            if end > pos:
                chunk = text[pos:end]
                for wm in self._word_re.finditer(chunk):
                    raw = wm.group(0).encode("utf-8")
                    enc = "".join(self._b2u[b] for b in raw)
                    for piece in self._bpe(enc):
                        tid = self._vocab.get(piece)
                        if tid is not None:
                            ids.append(tid)
            if m:
                ids.append(self._added_str_to_id[m.group(0)])
                pos = m.end()
            else:
                break
        return ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        if self._rust_tok is not None:
            return [list(enc.ids) for enc in self._rust_tok.encode_batch(texts, add_special_tokens=False)]
        return [self.encode(t) for t in texts]

    def decode(self, ids: list[int]) -> str:
        if self._rust_tok is not None:
            return self._rust_tok.decode(ids, skip_special_tokens=False)
        if self._hf_tok is not None:
            return self._hf_tok.decode(ids, skip_special_tokens=False)

        out_parts: list[str] = []
        byte_buf = bytearray()
        for tid in ids:
            if tid in self._added_id_to_str:
                if byte_buf:
                    out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                out_parts.append(self._added_id_to_str[tid])
            else:
                tok = self._id_to_tok.get(tid, "")
                for ch in tok:
                    b = self._u2b.get(ch)
                    if b is not None:
                        byte_buf.append(b)
        if byte_buf:
            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)


def gen_codes(rng: random.Random, n: int) -> list[str]:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return ["".join(rng.choice(alphabet) for _ in range(8)) for _ in range(n)]


def build_longctx_prompt(
    tok: InklingTokenizer,
    target_ctx: int,
    needle_mode: bool,
    num_needles: int,
    seed: int,
) -> tuple[list[int], list[str], list[float]]:
    """Build a deterministic token-ID prompt calibrated cleanly right up to target_ctx."""
    rng = random.Random(seed + target_ctx)
    header = PROMPT_HEADER if needle_mode else BENCH_HEADER
    footer = PROMPT_FOOTER if needle_mode else BENCH_FOOTER

    header_ids = tok.encode(header)
    footer_ids = tok.encode(footer)

    codes = gen_codes(rng, num_needles) if needle_mode else []
    if not needle_mode:
        depths = []
    elif num_needles == 3:
        depths = [0.10, 0.50, 0.90]
    elif num_needles > 1:
        depths = [0.10 + (0.80 * i / (num_needles - 1)) for i in range(num_needles)]
    else:
        depths = [0.50]

    needle_id_blocks = [
        tok.encode(
            f"[VERIFICATION RECORD] The secret verification code number {i + 1} is {code}. "
            f"Record {code} verbatim.\n"
        )
        for i, code in enumerate(codes)
    ]

    # Pre-tokenize 16 diverse template entries with a counter prefix for fast O(N) assembly
    # (even at 1M tokens, this takes < 1s with Rust tokenizers!).
    entry_body_ids = [tok.encode(f"] {s}\n") for s in HAYSTACK_SENTENCES]
    prefix_open = tok.encode("[Entry ")
    newline_ids = tok.encode("\n")
    pad_filler_ids = tok.encode(
        "Archived instrumentation notes confirm nominal calibration across all monitoring stations.\n"
    )
    num_digits = max(6000, min(40000, (target_ctx // 14) + 256))
    digit_ids = tok.encode_batch([f"{i:05d}" for i in range(num_digits)])

    body_target = max(64, target_ctx - len(header_ids) - len(footer_ids))
    body_ids: list[int] = []
    entry_idx = 1
    next_needle = 0
    needle_targets = [int(body_target * d) for d in depths]
    rem_needle_toks = sum(len(b) for b in needle_id_blocks)

    while len(body_ids) + rem_needle_toks < body_target:
        while next_needle < len(needle_id_blocks) and len(body_ids) >= needle_targets[next_needle]:
            nb = needle_id_blocks[next_needle]
            body_ids.extend(nb)
            rem_needle_toks -= len(nb)
            next_needle += 1
        d_tok = digit_ids[entry_idx % len(digit_ids)]
        s_tok = entry_body_ids[(entry_idx - 1) % len(entry_body_ids)]
        entry_len = len(prefix_open) + len(d_tok) + len(s_tok)
        if len(body_ids) + entry_len + rem_needle_toks > body_target and len(body_ids) > 0:
            break
        body_ids.extend(prefix_open)
        body_ids.extend(d_tok)
        body_ids.extend(s_tok)
        entry_idx += 1

    while next_needle < len(needle_id_blocks):
        nb = needle_id_blocks[next_needle]
        body_ids.extend(nb)
        rem_needle_toks -= len(nb)
        next_needle += 1

    # Pad cleanly right up to exact body_target (no undershoot at 1M!)
    rem_pad = body_target - len(body_ids)
    if rem_pad > 0 and pad_filler_ids:
        while rem_pad >= len(pad_filler_ids):
            body_ids.extend(pad_filler_ids)
            rem_pad -= len(pad_filler_ids)
        if rem_pad > 0:
            if newline_ids and rem_pad >= len(newline_ids):
                take = rem_pad - len(newline_ids)
                if take > 0:
                    body_ids.extend(pad_filler_ids[:take])
                body_ids.extend(newline_ids)
            else:
                body_ids.extend(pad_filler_ids[:rem_pad])

    full_ids = header_ids + body_ids + footer_ids
    return full_ids, codes, depths


def run_engine_cmd(
    cmd: list[str], cap_gib: float = 112.0, timeout_s: float = 900.0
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


def parse_engine_output(stdout: str, bench_json_path: Path) -> dict[str, Any]:
    res: dict[str, Any] = {}
    if bench_json_path.exists():
        try:
            res.update(json.loads(bench_json_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if k in ("prefill_tokens", "decode_tokens", "spec_cycles", "spec_drafted", "spec_accepted"):
            try:
                res[k] = int(v)
            except ValueError:
                pass
        elif k in ("prefill_ms", "decode_ms", "load_s", "gpu_gb", "avg_accepted_per_cycle", "draft_ms", "verify_ms"):
            try:
                res[k] = float(v)
            except ValueError:
                pass
        elif k == "generated_token_ids":
            res[k] = [int(x) for x in v.split() if x.lstrip("-").isdigit()]
    return res


def read_token_file(path: Path | None) -> list[int]:
    if path is None or not path.exists():
        return []
    toks: list[int] = []
    for piece in path.read_text(encoding="utf-8").replace(",", " ").split():
        if piece.lstrip("-").isdigit():
            toks.append(int(piece))
    return toks


def _per_ctx_timeout(ctx: int, base_timeout_s: float) -> float:
    if ctx >= 1000000:
        return max(base_timeout_s, 3600.0)
    if ctx >= 262144:
        return max(base_timeout_s, 1200.0)
    return base_timeout_s


def compute_batch_max_ctx(
    prepared: list[dict[str, Any]],
    max_tokens: int,
    explicit_max_ctx: int | None,
    headroom: int = 64,
) -> int:
    """Size `--max-ctx` once to cover `max(prompt_len) + max_tokens + headroom`."""
    max_needed = max(len(item["ids"]) + int(max_tokens) + int(headroom) for item in prepared)
    if explicit_max_ctx is not None:
        return max(int(explicit_max_ctx), max_needed)
    return max_needed


def build_longctx_batch_manifest(
    prepared: list[dict[str, Any]],
    *,
    max_tokens: int,
    seed: int,
    needle: bool,
    summary_out: Path,
) -> dict[str, Any]:
    """Build a `--batch-cases` JSON manifest strictly matching `src/core/batch_cases.h`."""
    cases: list[dict[str, Any]] = []
    for item in prepared:
        case: dict[str, Any] = {
            "name": str(item["case_name"]),
            "token_ids": [int(x) for x in item["ids"]],
            "max_tokens": int(max_tokens),
            "greedy": True,
            "temp": 0.0,
            "seed": int(seed),
        }
        if needle and item.get("dump_tokens") is not None:
            case["dump_tokens"] = str(item["dump_tokens"])
        cases.append(case)
    return {
        "summary_out": str(summary_out),
        "cases": cases,
    }


def _parse_batch_stdout_fallback(stdout: str) -> dict[str, Any] | None:
    load_s = 0.0
    gpu_gb = 0.0
    cases: list[dict[str, Any]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if line.startswith("load_s:"):
            try:
                load_s = float(line.split(":", 1)[1].strip())
            except ValueError:
                pass
            continue
        if line.startswith("gpu_gb:"):
            try:
                gpu_gb = float(line.split(":", 1)[1].strip())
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
    return {"arch": "inkling2", "load_s": load_s, "gpu_gb": gpu_gb, "cases": cases}


def parse_batch_summary(
    stdout: str, summary_json_path: Path, stderr: str = ""
) -> dict[str, Any] | None:
    doc: dict[str, Any] | None = None
    if summary_json_path.exists():
        try:
            parsed = json.loads(summary_json_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                doc = parsed
        except Exception:
            doc = None
    if doc is None:
        doc = _parse_batch_stdout_fallback(stdout)
    if doc is not None and float(doc.get("gpu_gb", 0.0)) <= 0.0 and stderr:
        m_gpu = _STDERR_GPU_GB_RE.search(stderr)
        if m_gpu:
            try:
                doc["gpu_gb"] = float(m_gpu.group("gpu_gb"))
            except ValueError:
                pass
    return doc


def extract_case_generated_tokens(
    case_data: dict[str, Any], dump_tokens_path: Path | None = None
) -> list[int]:
    """Extract generated token IDs from `summary_out` (`tokens`) with `dump_tokens` fallback."""
    toks = case_data.get("tokens")
    if isinstance(toks, list) and toks:
        return [int(x) for x in toks]
    gids = case_data.get("generated_token_ids")
    if isinstance(gids, list) and gids:
        return [int(x) for x in gids]
    return read_token_file(dump_tokens_path)


def _format_and_verify_row(
    *,
    ctx: int,
    ids_len: int,
    rc: int,
    breached: bool,
    peak_ram_gib: float,
    load_s: float,
    gpu_gb: float,
    pref_tok: int,
    pref_ms: float,
    pref_tps: float,
    dec_tok: int,
    dec_ms: float,
    dec_tps: float,
    extra_metrics: dict[str, Any],
    needle: bool,
    tok: InklingTokenizer,
    gids: list[int],
    expected_codes: list[str],
    depths: list[float],
) -> tuple[dict[str, Any], bool]:
    row: dict[str, Any] = {
        "target_ctx": ctx,
        "actual_tokens": ids_len,
        "rc": rc,
        "mem_breached": breached,
        "peak_unified_gib": round(peak_ram_gib, 3),
        "ok": True,
        "load_s": round(load_s, 3),
        "gpu_gb": round(gpu_gb, 3),
        "prefill_tokens": pref_tok,
        "prefill_ms": round(pref_ms, 2),
        "prefill_tok_s": round(pref_tps, 1),
        "decode_tokens": dec_tok,
        "decode_ms": round(dec_ms, 2),
        "decode_tok_s": round(dec_tps, 2),
    }
    if "avg_accepted_per_cycle" in extra_metrics:
        row["avg_accepted_per_cycle"] = round(float(extra_metrics["avg_accepted_per_cycle"]), 3)
        row["draft_ms"] = round(float(extra_metrics.get("draft_ms", 0.0)), 3)
        row["verify_ms"] = round(float(extra_metrics.get("verify_ms", 0.0)), 3)

    row_ok = True
    needle_str = "N/A"
    if needle:
        gtext = tok.decode(gids)
        found = [c for c in expected_codes if c in gtext]
        passed = len(found) == len(expected_codes) and len(expected_codes) > 0
        if not passed:
            row_ok = False
        row["needle_expected"] = expected_codes
        row["needle_found"] = found
        row["needle_depths"] = [round(d, 2) for d in depths]
        row["needle_pass"] = passed
        row["generated_preview"] = gtext[:300]
        needle_str = f"{'PASS' if passed else 'FAIL'} ({len(found)}/{len(expected_codes)})"

    log(
        f"  ctx={ctx:6d} (T={pref_tok:6d}): prefill={pref_tps:7.1f} tok/s ({pref_ms:8.1f} ms) | "
        f"decode={dec_tps:6.2f} tok/s ({dec_tok} tok) | gpu={gpu_gb:5.2f} GB | "
        f"ram_peak={peak_ram_gib:5.2f} GiB | needle={needle_str}"
    )
    if needle and not row.get("needle_pass", True):
        log(
            f"    expected={row.get('needle_expected')} found={row.get('needle_found')} "
            f"gen={row.get('generated_preview', '')!r}"
        )
    return row, row_ok


def _write_synthetic_tokenizer(model_dir: Path) -> None:
    b2u = _gpt2_bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    added = [
        {"id": 256, "content": "<|message_system|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 257, "content": "<|content_text|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 258, "content": "<|end_message|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 259, "content": "<|message_user|>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
    ]
    tok_doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_doc), encoding="utf-8")


def _write_fake_engine(script_path: Path, log_path: Path, *, corrupt_needles: bool = False) -> None:
    code = f"""#!{sys.executable}
import json
import re
import sys
from pathlib import Path

LOG_PATH = Path({str(log_path)!r})
CORRUPT_NEEDLES = {bool(corrupt_needles)!r}

def decode_ascii(tids):
    return bytes(t for t in tids if 0 <= t < 256).decode("utf-8", errors="ignore")

def make_reply(tids, max_tok):
    if CORRUPT_NEEDLES:
        return list(b"NO_CODES_HERE"[:max_tok])
    text = decode_ascii(tids)
    codes = re.findall(r"secret verification code number \\d+ is ([A-Z0-9]{{8}})\\.", text)
    if codes:
        reply = ", ".join(f"Code {{i + 1}}: {{c}}" for i, c in enumerate(codes))
        return list(reply.encode("utf-8")[:max_tok])
    return list(b"Summary of technical disciplines covered."[:max_tok])

def main() -> int:
    argv = sys.argv[1:]
    args = {{}}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--model", "--batch-cases", "--token-ids-file", "--max-tokens",
                 "--max-ctx", "--prefill-chunk", "--bench-json", "--draft-vocab"):
            args[a] = argv[i + 1]
            i += 2
        else:
            args[a] = True
            i += 1

    rec = {{
        "argv": argv,
        "batch": "--batch-cases" in args,
        "max_ctx": int(args["--max-ctx"]) if "--max-ctx" in args else None,
    }}
    with open(LOG_PATH, "a", encoding="utf-8") as lf:
        lf.write(json.dumps(rec) + "\\n")

    if "--batch-cases" in args:
        manifest = json.loads(Path(args["--batch-cases"]).read_text(encoding="utf-8"))
        summary_out = manifest.get("summary_out") or args.get("--bench-json")
        max_ctx_val = rec["max_ctx"] or 0
        cases_out = []
        sys.stderr.write("[Inkling2Engine] Loaded fake weights (FP8 KV) in 2.35s (GPU=15.20 GB, max_batch=1)\\n")
        print("load_s: 2.3450")
        for idx, c in enumerate(manifest["cases"]):
            name = c["name"]
            tids = [int(x) for x in c["token_ids"]]
            max_tok = int(c.get("max_tokens", args.get("--max-tokens", 64)))
            if max_ctx_val and len(tids) + max_tok + 64 > max_ctx_val:
                sys.stderr.write(f"max_ctx {{max_ctx_val}} too small for {{name}}\\n")
                return 2
            gen = make_reply(tids, max_tok)
            if c.get("dump_tokens"):
                Path(c["dump_tokens"]).write_text(
                    " ".join(str(x) for x in gen) + ("\\n" if gen else ""),
                    encoding="utf-8",
                )
            pref_ms = max(1.0, len(tids) / 4.0)
            pref_tps = 1000.0 * len(tids) / pref_ms
            dec_steps = max(0, len(gen) - 1)
            dec_ms = max(1.0, dec_steps * 15.0) if dec_steps > 0 else 0.0
            dec_tps = (1000.0 * dec_steps / dec_ms) if dec_ms > 0 else 0.0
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
                json.dumps({{"arch": "inkling2", "load_s": 2.345, "cases": cases_out}}, indent=2) + "\\n",
                encoding="utf-8",
            )
        return 0

    # Legacy single-case path
    tids = [int(x) for x in Path(args["--token-ids-file"]).read_text(encoding="utf-8").split()]
    max_tok = int(args.get("--max-tokens", 64))
    gen = make_reply(tids, max_tok)
    pref_ms = max(1.0, len(tids) / 4.0)
    dec_steps = max(0, len(gen) - 1)
    dec_ms = max(1.0, dec_steps * 15.0) if dec_steps > 0 else 0.0
    print("load_s: 2.3450")
    print("gpu_gb: 15.2000")
    print(f"prefill_tokens: {{len(tids)}}")
    print(f"prefill_ms: {{pref_ms:.3f}}")
    print(f"decode_tokens: {{dec_steps}}")
    print(f"decode_ms: {{dec_ms:.3f}}")
    print("generated_token_ids: " + " ".join(str(x) for x in gen))
    if "--bench-json" in args:
        Path(args["--bench-json"]).write_text(
            json.dumps({{
                "load_s": 2.345,
                "gpu_gb": 15.2,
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
    with tempfile.TemporaryDirectory(prefix="inkling2_longctx_selftest_") as td:
        td_path = Path(td)
        model_dir = td_path / "fake_model"
        _write_synthetic_tokenizer(model_dir)

        eng_log = td_path / "engine.log"
        fake_eng = td_path / "fake_engine.py"
        _write_fake_engine(fake_eng, eng_log, corrupt_needles=False)

        def _run_cli(argv: list[str]) -> tuple[int, str]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(argv)
            return rc, buf.getvalue()

        def _read_boots(log_file: Path) -> list[dict[str, Any]]:
            if not log_file.exists():
                return []
            return [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

        # 1. Load-once multi-ctx sweep WITHOUT --needle (boots == 1)
        out_non_needle = td_path / "out_bench.json"
        rc, out = _run_cli([
            "--engine", str(fake_eng),
            "--model", str(model_dir),
            "--ctx-lens", "384,768,1280",
            "--max-tokens", "48",
            "--prefill-chunk", "256",
            "--kv-fp8",
            "--dense-int8",
            "--dspark-nvfp4",
            "--out-json", str(out_non_needle),
        ])
        assert rc == 0 and "longctx_pass: true" in out, out
        boots = _read_boots(eng_log)
        assert len(boots) == 1 and boots[0]["batch"] is True, boots
        assert boots[0]["max_ctx"] >= 1280 + 48 + 64, boots[0]
        assert "--kv-fp8" in boots[0]["argv"] and "--dense-int8" in boots[0]["argv"]
        assert "--dspark-nvfp4" in boots[0]["argv"] and "--prefill-chunk" in boots[0]["argv"]

        doc_bench = json.loads(out_non_needle.read_text(encoding="utf-8"))
        assert doc_bench["all_ok"] is True and doc_bench["needle"] is False
        assert doc_bench["batch_cases"] is True and doc_bench["boots"] == 1
        assert len(doc_bench["results"]) == 3
        for r, expected_ctx in zip(doc_bench["results"], [384, 768, 1280]):
            assert r["target_ctx"] == expected_ctx and r["ok"] is True
            for req_key in (
                "target_ctx", "actual_tokens", "rc", "mem_breached", "peak_unified_gib",
                "load_s", "gpu_gb", "prefill_tokens", "prefill_ms", "prefill_tok_s",
                "decode_tokens", "decode_ms", "decode_tok_s",
            ):
                assert req_key in r, f"Missing key {req_key} in {r}"
            assert r["prefill_tok_s"] > 0.0 and r["decode_tok_s"] > 0.0
            assert abs(r["gpu_gb"] - 15.2) < 1e-6, r

        # 2. Load-once multi-ctx sweep WITH --needle + explicit --max-ctx override (boots == 1)
        eng_log.unlink()
        out_needle = td_path / "out_needle.json"
        rc, out = _run_cli([
            "--engine", str(fake_eng),
            "--model", str(model_dir),
            "--ctx-lens", "512,1024,1536",
            "--max-ctx", "4096",
            "--max-tokens", "96",
            "--needle",
            "--num-needles", "3",
            "--out-json", str(out_needle),
        ])
        assert rc == 0 and "longctx_pass: true" in out, out
        boots = _read_boots(eng_log)
        assert len(boots) == 1 and boots[0]["batch"] is True, boots
        assert boots[0]["max_ctx"] == 4096, boots[0]
        doc_needle = json.loads(out_needle.read_text(encoding="utf-8"))
        assert doc_needle["all_ok"] is True and doc_needle["needle"] is True and doc_needle["boots"] == 1
        assert len(doc_needle["results"]) == 3
        for r in doc_needle["results"]:
            assert r["ok"] is True and r["needle_pass"] is True
            assert len(r["needle_expected"]) == 3 and r["needle_found"] == r["needle_expected"]
            assert len(r["needle_depths"]) == 3 and r["generated_preview"]

        # 3. Opt-in --separate-boots with --needle (boots == len(ctx_lens)) + schema parity
        eng_log.unlink()
        out_sep = td_path / "out_sep.json"
        rc, out = _run_cli([
            "--engine", str(fake_eng),
            "--model", str(model_dir),
            "--ctx-lens", "512,1024",
            "--max-tokens", "96",
            "--needle",
            "--num-needles", "3",
            "--separate-boots",
            "--out-json", str(out_sep),
        ])
        assert rc == 0 and "longctx_pass: true" in out, out
        boots = _read_boots(eng_log)
        assert len(boots) == 2 and all(b["batch"] is False for b in boots), boots
        doc_sep = json.loads(out_sep.read_text(encoding="utf-8"))
        assert doc_sep["all_ok"] is True and doc_sep["batch_cases"] is False and doc_sep["boots"] == 2
        assert set(doc_sep["results"][0].keys()) == set(doc_needle["results"][0].keys())

        # 4. Negative needle verification check (missing needles => exit 1, all_ok == False)
        bad_log = td_path / "bad.log"
        bad_eng = td_path / "fake_bad.py"
        _write_fake_engine(bad_eng, bad_log, corrupt_needles=True)
        out_bad = td_path / "out_bad.json"
        rc, out = _run_cli([
            "--engine", str(bad_eng),
            "--model", str(model_dir),
            "--ctx-lens", "512,1024",
            "--max-tokens", "64",
            "--needle",
            "--out-json", str(out_bad),
        ])
        assert rc == 1 and "longctx_pass: false" in out, out
        assert len(_read_boots(bad_log)) == 1
        doc_bad = json.loads(out_bad.read_text(encoding="utf-8"))
        assert doc_bad["all_ok"] is False and all(r["needle_pass"] is False for r in doc_bad["results"])

    print(
        "bench/inkling2/bench_longctx.py --self-test PASSED "
        "(load-once boots==1 with/without --needle, max-ctx sizing, JSON schema parity, --separate-boots OK).",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Long-context (8K/32K/128K/512K) prefill/decode & Needle-in-a-Haystack benchmark for Inkling-2-Mini"
    )
    ap.add_argument("--ctx-lens", type=str, default="8192,32768,131072",
                    help="Comma-separated target prompt context lengths (default: 8192,32768,131072)")
    ap.add_argument("--engine", type=Path, default=DEFAULT_ENGINE,
                    help="Path to build/inkling2_engine")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                    help="Path to Inkling-2-Mini model directory")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="Number of decode tokens per context length (default: 256 with --needle, else 64)")
    ap.add_argument("--max-ctx", type=int, default=None,
                    help="Optional explicit --max-ctx override passed to inkling2_engine")
    ap.add_argument("--prefill-chunk", type=int, default=1024,
                    help="Prefill chunk size passed to inkling2_engine (default: 1024)")
    ap.add_argument("--kv-fp8", action="store_true",
                    help="Enable FP8 E4M3 paged KV & sliding ring (--kv-fp8)")
    dense_grp = ap.add_mutually_exclusive_group()
    dense_grp.add_argument("--dense-bf16", action="store_true", help="Native BF16 dense weights")
    dense_grp.add_argument("--dense-fp8", action="store_true", help="FP8 dense weights")
    dense_grp.add_argument("--dense-int8", action="store_true", help="Block-128 INT8 dense weights")
    dense_grp.add_argument("--dense-nvfp4-attn", action="store_true", help="NVFP4 attn + FP8 LM head")
    dspark_grp = ap.add_mutually_exclusive_group()
    dspark_grp.add_argument("--dspark", action="store_true", help="Enable DSpark drafter (default FP8)")
    dspark_grp.add_argument("--dspark-bf16", action="store_true", help="Enable DSpark BF16 drafter")
    dspark_grp.add_argument("--dspark-fp8", action="store_true", help="Enable DSpark FP8 drafter")
    dspark_grp.add_argument("--dspark-nvfp4", action="store_true", help="Enable DSpark NVFP4 drafter")
    ap.add_argument("--draft-vocab", type=str, default=None,
                    help="Optional DSpark --draft-vocab mode (auto|65536|32768|full)")
    ap.add_argument("--needle", action="store_true",
                    help="Embed secret needles across context and verify exact retrieval")
    ap.add_argument("--num-needles", type=int, default=3,
                    help="Number of embedded needles when --needle is set (default: 3)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    ap.add_argument("--mem-cap-gib", type=float, default=112.0,
                    help="Hard unified RAM cap in GiB (default: 112.0)")
    ap.add_argument("--timeout-s", type=float, default=900.0,
                    help="Per-context timeout in seconds (default: 900)")
    ap.add_argument("--engine-args", type=str, default="",
                    help="Additional raw flags passed to inkling2_engine")
    ap.add_argument("--out-json", type=Path, default=None,
                    help="Optional path to write structured JSON benchmark report")
    ap.add_argument("--separate-boots", action="store_true",
                    help="Opt into legacy per-context-length cold boots for isolated RSS checks")
    ap.add_argument("--self-test", action="store_true",
                    help="Run pure-CPU self-test with a temporary fake engine (zero GPU usage)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if not args.engine.exists():
        log(f"ERROR: engine binary not found: {args.engine}")
        return 2

    ctx_lens = [int(x.strip()) for x in args.ctx_lens.split(",") if x.strip()]
    if not ctx_lens:
        log("ERROR: empty --ctx-lens")
        return 2
    if args.max_tokens is None:
        args.max_tokens = 256 if args.needle else 64

    engine_flags: list[str] = ["--prefill-chunk", str(args.prefill_chunk), "--greedy"]
    if args.kv_fp8:
        engine_flags.append("--kv-fp8")
    if args.dense_bf16:
        engine_flags.append("--dense-bf16")
    elif args.dense_fp8:
        engine_flags.append("--dense-fp8")
    elif args.dense_int8:
        engine_flags.append("--dense-int8")
    elif args.dense_nvfp4_attn:
        engine_flags.append("--dense-nvfp4-attn")
    if args.dspark:
        engine_flags.append("--dspark")
    elif args.dspark_bf16:
        engine_flags.append("--dspark-bf16")
    elif args.dspark_fp8:
        engine_flags.append("--dspark-fp8")
    elif args.dspark_nvfp4:
        engine_flags.append("--dspark-nvfp4")
    if args.draft_vocab:
        engine_flags.extend(["--draft-vocab", args.draft_vocab])
    if args.engine_args:
        engine_flags.extend(shlex.split(args.engine_args))

    log(f"Loading tokenizer from {args.model} ...")
    tok = InklingTokenizer(args.model)

    results: list[dict[str, Any]] = []
    all_ok = True
    boots = 0
    boot_load_s = 0.0

    with tempfile.TemporaryDirectory(prefix="inkling2_longctx_") as td:
        td_path = Path(td)
        if not args.separate_boots:
            prepared: list[dict[str, Any]] = []
            seen_names: set[str] = set()
            for idx, ctx in enumerate(ctx_lens):
                t_build0 = time.perf_counter()
                ids, expected_codes, depths = build_longctx_prompt(
                    tok, ctx, args.needle, args.num_needles, args.seed
                )
                t_build1 = time.perf_counter()
                base_name = f"ctx_{ctx}"
                case_name = base_name if base_name not in seen_names else f"{base_name}_{idx}"
                seen_names.add(case_name)
                prepared.append(
                    {
                        "ctx": ctx,
                        "case_name": case_name,
                        "ids": ids,
                        "expected_codes": expected_codes,
                        "depths": depths,
                        "build_s": t_build1 - t_build0,
                        "dump_tokens": (td_path / f"{case_name}.tokens") if args.needle else None,
                    }
                )

            max_ctx_arg = compute_batch_max_ctx(prepared, args.max_tokens, args.max_ctx, headroom=64)
            manifest_path = td_path / "longctx_batch_cases.json"
            summary_path = td_path / "longctx_batch_summary.json"
            manifest = build_longctx_batch_manifest(
                prepared,
                max_tokens=args.max_tokens,
                seed=args.seed,
                needle=args.needle,
                summary_out=summary_path,
            )
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            tot_gib, avail_gib = read_meminfo_gib()
            used_gib = max(0.0, tot_gib - avail_gib)
            if used_gib >= args.mem_cap_gib:
                log(
                    f"  ABORT batch ctx_lens={ctx_lens}: pre-run unified RAM {used_gib:.2f} GiB "
                    f">= cap {args.mem_cap_gib:.2f} GiB"
                )
                all_ok = False
                for item in prepared:
                    results.append(
                        {
                            "target_ctx": item["ctx"],
                            "actual_tokens": len(item["ids"]),
                            "rc": -2,
                            "mem_breached": True,
                            "peak_unified_gib": round(used_gib, 3),
                            "ok": False,
                        }
                    )
            else:
                batch_timeout_s = sum(_per_ctx_timeout(item["ctx"], args.timeout_s) for item in prepared)
                total_build_s = sum(item["build_s"] for item in prepared)
                cmd = [
                    str(args.engine),
                    "--model",
                    str(args.model),
                    "--batch-cases",
                    str(manifest_path),
                    "--max-tokens",
                    str(args.max_tokens),
                    "--max-ctx",
                    str(max_ctx_arg),
                    "--bench-json",
                    str(summary_path),
                ] + engine_flags

                log(
                    f"Running load-once --batch-cases for ctx_lens={ctx_lens} "
                    f"(max_ctx={max_ctx_arg}, build={total_build_s:.2f}s, "
                    f"uma_used={used_gib:.1f}/{tot_gib:.1f} GiB, cap={args.mem_cap_gib:.1f} GiB, "
                    f"timeout={batch_timeout_s:.0f}s, flags={' '.join(engine_flags)}) ..."
                )
                boots = 1
                rc, out, err, peak_ram_gib, breached = run_engine_cmd(
                    cmd, cap_gib=args.mem_cap_gib, timeout_s=batch_timeout_s
                )
                if rc != 0 or breached:
                    all_ok = False
                    log(f"  FAIL batch ctx_lens={ctx_lens}: rc={rc} breached={breached} stderr={err[-300:]!r}")
                    for item in prepared:
                        results.append(
                            {
                                "target_ctx": item["ctx"],
                                "actual_tokens": len(item["ids"]),
                                "rc": rc,
                                "mem_breached": breached,
                                "peak_unified_gib": round(peak_ram_gib, 3),
                                "ok": False,
                                "stderr_tail": err[-500:],
                            }
                        )
                else:
                    summary_doc = parse_batch_summary(out, summary_path, stderr=err)
                    if summary_doc is None or not isinstance(summary_doc.get("cases"), list):
                        all_ok = False
                        log(f"  FAIL batch summary missing/invalid: stderr={err[-300:]!r}")
                        for item in prepared:
                            results.append(
                                {
                                    "target_ctx": item["ctx"],
                                    "actual_tokens": len(item["ids"]),
                                    "rc": rc,
                                    "mem_breached": breached,
                                    "peak_unified_gib": round(peak_ram_gib, 3),
                                    "ok": False,
                                    "stderr_tail": "invalid_batch_summary",
                                }
                            )
                    else:
                        boot_load_s = float(summary_doc.get("load_s", 0.0))
                        summary_gpu_gb = float(summary_doc.get("gpu_gb", 0.0))
                        raw_cases = [c for c in summary_doc["cases"] if isinstance(c, dict)]
                        by_name = {str(c.get("name", "")): c for c in raw_cases}
                        for idx, item in enumerate(prepared):
                            c = by_name.get(item["case_name"])
                            if c is None and idx < len(raw_cases):
                                c = raw_cases[idx]
                            if c is None:
                                all_ok = False
                                results.append(
                                    {
                                        "target_ctx": item["ctx"],
                                        "actual_tokens": len(item["ids"]),
                                        "rc": rc,
                                        "mem_breached": breached,
                                        "peak_unified_gib": round(peak_ram_gib, 3),
                                        "ok": False,
                                        "stderr_tail": f"missing_case:{item['case_name']}",
                                    }
                                )
                                continue

                            pref_tok = int(c.get("prompt_tokens", len(item["ids"])))
                            pref_ms = float(c.get("prefill_ms", 0.0))
                            pref_tps = float(c.get("prefill_tok_s", 0.0))
                            if pref_tps <= 0.0 and pref_ms > 0.0:
                                pref_tps = pref_tok / (pref_ms / 1000.0)

                            gen_tok = int(c.get("gen_tokens", c.get("generated_tokens", 0)))
                            dec_tok = int(c.get("decode_tokens", max(0, gen_tok - 1)))
                            dec_ms = float(c.get("decode_ms", 0.0))
                            dec_tps = float(c.get("decode_tok_s", 0.0))
                            if dec_tps <= 0.0 and dec_ms > 0.0 and dec_tok > 0:
                                dec_tps = dec_tok / (dec_ms / 1000.0)
                            case_gpu_gb = float(c.get("gpu_gb", summary_gpu_gb))
                            gids = extract_case_generated_tokens(c, item["dump_tokens"])

                            row, row_ok = _format_and_verify_row(
                                ctx=item["ctx"],
                                ids_len=len(item["ids"]),
                                rc=rc,
                                breached=breached,
                                peak_ram_gib=peak_ram_gib,
                                load_s=boot_load_s,
                                gpu_gb=case_gpu_gb,
                                pref_tok=pref_tok,
                                pref_ms=pref_ms,
                                pref_tps=pref_tps,
                                dec_tok=dec_tok,
                                dec_ms=dec_ms,
                                dec_tps=dec_tps,
                                extra_metrics=c,
                                needle=args.needle,
                                tok=tok,
                                gids=gids,
                                expected_codes=item["expected_codes"],
                                depths=item["depths"],
                            )
                            if not row_ok:
                                all_ok = False
                            results.append(row)
        else:
            for ctx in ctx_lens:
                t_build0 = time.perf_counter()
                ids, expected_codes, depths = build_longctx_prompt(
                    tok, ctx, args.needle, args.num_needles, args.seed
                )
                t_build1 = time.perf_counter()
                tok_file = td_path / f"ctx_{ctx}.ids"
                tok_file.write_text(" ".join(str(x) for x in ids) + "\n", encoding="utf-8")
                bj = td_path / f"ctx_{ctx}.json"

                min_needed_ctx = len(ids) + args.max_tokens + 64
                max_ctx_arg = max(args.max_ctx, min_needed_ctx) if args.max_ctx is not None else min_needed_ctx
                cmd = [
                    str(args.engine),
                    "--model",
                    str(args.model),
                    "--token-ids-file",
                    str(tok_file),
                    "--max-tokens",
                    str(args.max_tokens),
                    "--max-ctx",
                    str(max_ctx_arg),
                    "--bench-json",
                    str(bj),
                ] + engine_flags

                tot_gib, avail_gib = read_meminfo_gib()
                used_gib = max(0.0, tot_gib - avail_gib)
                if used_gib >= args.mem_cap_gib:
                    log(f"  ABORT ctx={ctx}: pre-run unified RAM {used_gib:.2f} GiB >= cap {args.mem_cap_gib:.2f} GiB")
                    all_ok = False
                    results.append(
                        {
                            "target_ctx": ctx,
                            "actual_tokens": len(ids),
                            "rc": -2,
                            "mem_breached": True,
                            "peak_unified_gib": round(used_gib, 3),
                            "ok": False,
                        }
                    )
                    continue

                ctx_timeout_s = _per_ctx_timeout(ctx, args.timeout_s)
                log(
                    f"Running ctx={ctx} (actual_T={len(ids)}, build={t_build1 - t_build0:.2f}s, "
                    f"uma_used={used_gib:.1f}/{tot_gib:.1f} GiB, cap={args.mem_cap_gib:.1f} GiB, "
                    f"timeout={ctx_timeout_s:.0f}s, flags={' '.join(engine_flags)}) ..."
                )
                boots += 1
                rc, out, err, peak_ram_gib, breached = run_engine_cmd(
                    cmd, cap_gib=args.mem_cap_gib, timeout_s=ctx_timeout_s
                )

                if rc != 0 or breached:
                    all_ok = False
                    log(f"  FAIL ctx={ctx}: rc={rc} breached={breached} stderr={err[-300:]!r}")
                    results.append(
                        {
                            "target_ctx": ctx,
                            "actual_tokens": len(ids),
                            "rc": rc,
                            "mem_breached": breached,
                            "peak_unified_gib": round(peak_ram_gib, 3),
                            "ok": False,
                            "stderr_tail": err[-500:],
                        }
                    )
                    continue

                m = parse_engine_output(out, bj)
                boot_load_s = float(m.get("load_s", boot_load_s))
                pref_tok = int(m.get("prefill_tokens", len(ids)))
                pref_ms = float(m.get("prefill_ms", 0.0))
                dec_tok = int(m.get("decode_tokens", 0))
                dec_ms = float(m.get("decode_ms", 0.0))
                gpu_gb = float(m.get("gpu_gb", 0.0))
                pref_tps = (pref_tok / (pref_ms / 1000.0)) if pref_ms > 0 else 0.0
                dec_tps = (dec_tok / (dec_ms / 1000.0)) if dec_ms > 0 else 0.0
                gids = [int(x) for x in (m.get("generated_token_ids") or [])]

                row, row_ok = _format_and_verify_row(
                    ctx=ctx,
                    ids_len=len(ids),
                    rc=rc,
                    breached=breached,
                    peak_ram_gib=peak_ram_gib,
                    load_s=float(m.get("load_s", 0.0)),
                    gpu_gb=gpu_gb,
                    pref_tok=pref_tok,
                    pref_ms=pref_ms,
                    pref_tps=pref_tps,
                    dec_tok=dec_tok,
                    dec_ms=dec_ms,
                    dec_tps=dec_tps,
                    extra_metrics=m,
                    needle=args.needle,
                    tok=tok,
                    gids=gids,
                    expected_codes=expected_codes,
                    depths=depths,
                )
                if not row_ok:
                    all_ok = False
                results.append(row)

    print("\n=== Inkling-2-Mini Long-Context Summary ===")
    print(f"{'Ctx':>8s} {'Prefill tok/s':>14s} {'Decode tok/s':>13s} {'GPU GB':>8s} {'RAM GiB':>8s} {'Needle':>14s}")
    for r in results:
        if not r.get("ok"):
            print(f"{r['target_ctx']:8d} {'ERROR':>14s} {'-':>13s} {'-':>8s} {r['peak_unified_gib']:8.2f} {'FAIL':>14s}")
        else:
            ns = (
                f"{'PASS' if r['needle_pass'] else 'FAIL'} "
                f"({len(r['needle_found'])}/{len(r['needle_expected'])})"
                if args.needle else "N/A"
            )
            print(
                f"{r['actual_tokens']:8d} {r['prefill_tok_s']:14.1f} {r['decode_tok_s']:13.2f} "
                f"{r['gpu_gb']:8.2f} {r['peak_unified_gib']:8.2f} {ns:>14s}"
            )

    summary = {
        "engine": str(args.engine),
        "model": str(args.model),
        "flags": engine_flags,
        "needle": args.needle,
        "batch_cases": not args.separate_boots,
        "boots": boots,
        "load_s": round(float(boot_load_s), 3),
        "all_ok": all_ok,
        "results": results,
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        log(f"Wrote JSON report to {args.out_json}")

    print(f"longctx_pass: {'true' if all_ok else 'false'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
