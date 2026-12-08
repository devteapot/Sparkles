#!/usr/bin/env python3
"""Closed-loop Pareto auto-research pipeline for Sparkles .svec steering vectors.

Pipeline stages:
  extract (optional) -> synthesize -> evaluate on Sparkles -> log TSV ledger
  -> Round 2 refinement (fine proj_scale/add_scale + layer-mask ablation)
  -> Pareto frontier ranking -> promote champion.svec + champion_config.json

Optimizes three axes simultaneously:
  1. Target behavioral effect (spec.target_evaluator on held-out val_prompts)
  2. Utility & KL retention (spec.utility_guards + optional --kl-guard, hard floor)
  3. Speed retention (live tok/s & DFlash2 acceptance ratio vs unsteered baseline)

Backends:
  - HTTP mode (--server-url http://127.0.0.1:8000): sends OpenAI extra_body.steering
    with zero server restarts between candidates (10-30+ candidates/minute)
  - CLI mode (--engine-bin build/qwen4_engine --model <path.q4gb10>): invokes
    Sparkles native binary with --steering-vec / --bench-json / --dump-logits
  - Mock mode (--mock): deterministic synthetic backend for fast CI/unit testing
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from .spec import BehaviorSpec, UtilityGuard, ValPrompt, evaluate_response, load_spec
from .synthesize import (
    compute_layer_snr_report,
    load_activation_cache,
    load_svec_file,
    resolve_layer_spec,
    synthesize_and_pack_candidate,
    verify_svec_file,
)


# ============================================================================
# Data Structures for Candidates, Responses, and Ledger Trials
# ============================================================================

@dataclass
class SteeringConfig:
    svec_path: str | None
    vector_name: str | None
    method: str
    hook: str
    rank: int
    layers_label: str
    layers: list[int]
    proj_scale: float
    add_scale: float
    decode_only: bool = True
    tool_safe: bool = True
    think_safe: bool = False

    def dedup_key(self) -> tuple[Any, ...]:
        return (
            self.method,
            self.hook,
            self.rank,
            tuple(self.layers),
            round(self.proj_scale, 4),
            round(self.add_scale, 4),
            self.decode_only,
            self.tool_safe,
            self.think_safe,
        )


@dataclass
class GenerationResult:
    text: str
    completion_tokens: int
    elapsed_s: float
    tok_s: float
    accept_ratio: float | None = None
    logits: np.ndarray | None = None


@dataclass
class TrialRecord:
    trial_id: int
    round_num: int
    status: str  # "baseline", "pass", "reject_utility", "reject_kl", "reject_speed", "error"
    method: str
    hook: str
    rank: int
    layers_label: str
    num_active_layers: int
    proj_scale: float
    add_scale: float
    decode_only: bool
    tool_safe: bool
    target_score: float
    utility_score: float
    speed_retention: float
    tok_s: float
    accept_ratio: float
    kl_div: float
    composite_score: float
    is_pareto: bool
    svec_path: str
    vector_name: str
    notes: str = ""
    layers: list[int] = field(default_factory=list)


TSV_COLUMNS = [
    "trial_id",
    "round",
    "status",
    "method",
    "hook",
    "rank",
    "layers",
    "num_active_layers",
    "proj_scale",
    "add_scale",
    "decode_only",
    "tool_safe",
    "target_score",
    "utility_score",
    "speed_retention",
    "tok_s",
    "accept_ratio",
    "kl_div",
    "composite_score",
    "is_pareto",
    "svec_path",
    "vector_name",
    "notes",
]


def _kl_divergence_from_logits(base_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    """Compute mean KL(P_base || P_cand) across rows of [T, V] or [V] FP32 logits."""
    b = np.asarray(base_logits, dtype=np.float64)
    c = np.asarray(cand_logits, dtype=np.float64)
    if b.ndim == 1:
        b = b[None, :]
        c = c[None, :]
    b = b - np.max(b, axis=-1, keepdims=True)
    c = c - np.max(c, axis=-1, keepdims=True)
    log_pb = b - np.log(np.sum(np.exp(b), axis=-1, keepdims=True))
    log_pc = c - np.log(np.sum(np.exp(c), axis=-1, keepdims=True))
    pb = np.exp(log_pb)
    kl = np.sum(pb * (log_pb - log_pc), axis=-1)
    return float(max(0.0, float(np.mean(kl))))


# ============================================================================
# Inference Backends: Sparkles HTTP, Sparkles CLI, and Deterministic Mock
# ============================================================================

class InferenceBackend:
    def prepare_batch(self, configs: list[SteeringConfig]) -> None:
        """Optional hook called before evaluating a batch of candidates."""

    def close(self) -> None:
        """Optional cleanup hook."""

    def generate_batch(
        self,
        prompts: list[tuple[str, str, int]],
        cfg: SteeringConfig,
        *,
        compute_logits: bool = False,
    ) -> tuple[list[GenerationResult], float | None]:
        """Generate responses for [(system, user, max_tokens), ...] under `cfg`.

        Returns (results, batch_accept_ratio_or_None).
        """
        raise NotImplementedError


class SparklesHttpBackend(InferenceBackend):
    """Evaluates candidates against a running Sparkles HTTP server (`POST /v1/chat/completions`).

    Sends OpenAI `extra_body.steering` with zero server restarts between trials,
    and diffs `/health` speculative decoding counters for live DFlash2 acceptance.
    """

    def __init__(
        self,
        server_url: str,
        *,
        model_name: str = "qwen4",
        temperature: float = 0.0,
        timeout_s: float = 120.0,
        api_key: str | None = None,
        override_vector_name: str | None = None,
    ):
        self.server_url = server_url.rstrip("/")
        self.model_name = model_name
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.api_key = api_key
        self.override_vector_name = override_vector_name

    def _http_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.server_url}{path}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict[str, Any]:
        try:
            return self._http_json("GET", "/health")
        except Exception:
            return {}

    def loaded_vectors(self) -> list[str]:
        h = self.health()
        vecs = h.get("steering_vectors")
        return [str(v) for v in vecs] if isinstance(vecs, list) else []

    def build_request_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        cfg: SteeringConfig,
    ) -> dict[str, Any]:
        if cfg.svec_path is None and cfg.vector_name is None:
            steering_obj: dict[str, Any] = {
                "vector": None,
                "proj_scale": 0.0,
                "add_scale": 0.0,
            }
        else:
            vname = self.override_vector_name or cfg.vector_name
            steering_obj = {
                "vector": vname,
                "proj_scale": float(cfg.proj_scale),
                "add_scale": float(cfg.add_scale),
                "decode_only": bool(cfg.decode_only),
                "tool_safe": bool(cfg.tool_safe),
                "think_safe": bool(cfg.think_safe),
            }
        return {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": int(max_tokens),
            "temperature": float(self.temperature),
            "stream": False,
            "extra_body": {"steering": steering_obj},
        }

    def generate_batch(
        self,
        prompts: list[tuple[str, str, int]],
        cfg: SteeringConfig,
        *,
        compute_logits: bool = False,
    ) -> tuple[list[GenerationResult], float | None]:
        h_before = self.health()
        results: list[GenerationResult] = []
        for sys_p, user_p, max_toks in prompts:
            body = self.build_request_payload(sys_p, user_p, max_toks, cfg)
            t0 = time.perf_counter()
            resp = self._http_json("POST", "/v1/chat/completions", body)
            elapsed = max(1e-6, time.perf_counter() - t0)

            choices = resp.get("choices") or []
            msg = choices[0].get("message", {}) if choices else {}
            text = str(msg.get("content") or "")
            usage = resp.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or max(1, len(text.split())))
            tok_s = comp_toks / elapsed
            results.append(
                GenerationResult(
                    text=text,
                    completion_tokens=comp_toks,
                    elapsed_s=elapsed,
                    tok_s=tok_s,
                )
            )
        h_after = self.health()
        d_draft = int(h_after.get("spec_drafted_tokens", 0)) - int(h_before.get("spec_drafted_tokens", 0))
        d_acc = int(h_after.get("spec_accepted_tokens", 0)) - int(h_before.get("spec_accepted_tokens", 0))
        accept_ratio = (float(d_acc) / float(d_draft)) if d_draft > 0 else None
        return results, accept_ratio


class SparklesCliBackend(InferenceBackend):
    """Evaluates candidates via `build/qwen4_engine` native CLI (`--steering-vec`, `--bench-json`)."""

    def __init__(
        self,
        engine_bin: str,
        model_path: str,
        *,
        tokenizer_dir: str | None = None,
        ple_fp8_file: str | None = None,
        ple_dir: str | None = None,
        dflash2_dir: str | None = None,
        extra_args: list[str] | None = None,
        timeout_s: float = 300.0,
    ):
        self.engine_bin = engine_bin
        self.model_path = model_path
        self.tokenizer_dir = tokenizer_dir
        self.ple_fp8_file = ple_fp8_file
        self.ple_dir = ple_dir
        self.dflash2_dir = dflash2_dir
        self.extra_args = list(extra_args or [])
        self.timeout_s = timeout_s
        self._tokenizer: Any | None = None

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            tdir = self.tokenizer_dir or os.environ.get("QWEN4_TOKENIZER_DIR", "models/Qwen4-35B-A3B")
            self._tokenizer = AutoTokenizer.from_pretrained(tdir, trust_remote_code=True)
        return self._tokenizer

    def _encode_prompt(self, sys_p: str, user_p: str) -> list[int]:
        tok = self._get_tokenizer()
        text = (
            f"<|im_start|>system\n{sys_p}<|im_end|>\n"
            f"<|im_start|>user\n{user_p}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        return [int(x) for x in tok.encode(text, add_special_tokens=False)]

    def _decode_tokens(self, ids: list[int]) -> str:
        tok = self._get_tokenizer()
        return str(tok.decode(ids, skip_special_tokens=True))

    def build_command(
        self,
        token_ids: list[int],
        max_tokens: int,
        cfg: SteeringConfig,
        bench_json_path: Path,
        dump_logits_path: Path | None = None,
    ) -> list[str]:
        cmd = [
            self.engine_bin,
            "--model",
            self.model_path,
            "--token-ids",
            ",".join(str(i) for i in token_ids),
            "--max-tokens",
            str(max_tokens),
            "--greedy",
            "--bench-json",
            str(bench_json_path),
        ]
        if self.ple_fp8_file:
            cmd.extend(["--ple-fp8-file", self.ple_fp8_file])
        elif self.ple_dir:
            cmd.extend(["--ple-dir", self.ple_dir])
        if self.dflash2_dir:
            cmd.extend(["--dflash2", self.dflash2_dir])
        if cfg.svec_path:
            cmd.extend(
                [
                    "--steering-vec",
                    cfg.svec_path,
                    "--steering-proj",
                    f"{cfg.proj_scale:.6f}",
                    "--steering-add",
                    f"{cfg.add_scale:.6f}",
                    "--steering-decode-only" if cfg.decode_only else "--no-steering-decode-only",
                ]
            )
        if dump_logits_path is not None:
            cmd.extend(["--dump-logits", str(dump_logits_path)])
        cmd.extend(self.extra_args)
        return cmd

    def generate_batch(
        self,
        prompts: list[tuple[str, str, int]],
        cfg: SteeringConfig,
        *,
        compute_logits: bool = False,
    ) -> tuple[list[GenerationResult], float | None]:
        results: list[GenerationResult] = []
        accept_vals: list[float] = []
        with tempfile.TemporaryDirectory(prefix="svec_cli_") as td:
            td_p = Path(td)
            for idx, (sys_p, user_p, max_toks) in enumerate(prompts):
                ids = self._encode_prompt(sys_p, user_p)
                bj = td_p / f"bench_{idx}.json"
                dl = (td_p / f"logits_{idx}.bin") if compute_logits else None
                cmd = self.build_command(ids, max_toks, cfg, bj, dl)
                t0 = time.perf_counter()
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, check=False)
                elapsed = max(1e-6, time.perf_counter() - t0)
                if proc.returncode != 0 or not bj.is_file():
                    raise RuntimeError(
                        f"qwen4_engine exited with code {proc.returncode}: {proc.stderr.strip()[:400]}"
                    )
                meta = json.loads(bj.read_text(encoding="utf-8"))
                gen_ids = [int(x) for x in (meta.get("generated_token_ids") or [])]
                text = self._decode_tokens(gen_ids)
                tok_s = float(meta.get("decode_tok_s") or (len(gen_ids) / elapsed))
                acc = meta.get("mtp_accept_rate")
                if acc is not None and float(meta.get("mtp_drafted", 0)) > 0:
                    accept_vals.append(float(acc))
                logits_arr: np.ndarray | None = None
                if dl is not None and dl.is_file():
                    logits_arr = np.fromfile(str(dl), dtype=np.float32)
                results.append(
                    GenerationResult(
                        text=text,
                        completion_tokens=len(gen_ids),
                        elapsed_s=elapsed,
                        tok_s=tok_s,
                        accept_ratio=float(acc) if acc is not None else None,
                        logits=logits_arr,
                    )
                )
        mean_acc = float(np.mean(accept_vals)) if accept_vals else None
        return results, mean_acc


class MockEngineBackend(InferenceBackend):
    """Deterministic synthetic Sparkles simulator for offline testing and CI.

    Loads and verifies real `.svec` binaries, then models realistic behavioral
    effect, utility degradation, KL drift, and DFlash2 throughput as smooth
    functions of layer overlap, synthesis method, rank, and (proj_scale, add_scale).
    """

    def __init__(self, spec: BehaviorSpec, seed: int = 42):
        self.spec = spec
        self.seed = seed
        self.base_tok_s = 112.0
        self.base_accept = 0.72
        # Sweet-spot layer window centered in middle layers
        L = spec.num_layers
        self.sweet_layers = set(range(int(round(0.30 * L)), int(round(0.70 * L))))

    def _candidate_quality(self, cfg: SteeringConfig) -> tuple[float, float, float, float]:
        """Return (effect_strength [0..1], utility_keep [0..1], speed_mult [0..1], kl_div)."""
        if cfg.svec_path is None:
            return 0.0, 1.0, 1.0, 0.0

        meta = load_svec_file(cfg.svec_path)
        active = set(meta["ffn_layers"]) | set(meta["attn_layers"])
        overlap = len(active & self.sweet_layers) / max(1, len(self.sweet_layers))
        spill = len(active - self.sweet_layers) / max(1, meta["num_layers"])

        method_bonus = {
            "whitened_lda": 1.00,
            "svd_subspace": 0.93,
            "pca_diff": 0.86,
            "diff_means": 0.80,
        }.get(cfg.method, 0.80)
        hook_bonus = {"ffn": 1.00, "both": 0.97, "attn": 0.88}.get(cfg.hook, 0.90)
        rank_bonus = 1.0 if meta["rank"] in (1, 2) else 0.94

        mag = abs(cfg.add_scale) * 0.42 + abs(cfg.proj_scale) * 0.65
        if mag < 1e-6:
            return 0.0, 1.0, 1.0, 0.0

        # Smooth inverted-U for effect, monotonic penalty for over-steering
        raw_drive = mag * (0.45 + 0.55 * overlap) * method_bonus * hook_bonus * rank_bonus
        effect = float(1.0 - math.exp(-0.95 * raw_drive))
        oversteer = max(0.0, mag - 2.6) + 1.4 * spill * max(0.0, mag - 1.2)
        if not cfg.decode_only:
            oversteer += 0.25 * mag
        if not cfg.tool_safe:
            oversteer += 0.30

        utility_keep = float(max(0.05, 1.0 - 0.14 * (oversteer ** 1.65) - 0.02 * spill))
        speed_mult = float(max(0.55, 1.0 - 0.012 * mag - 0.045 * (oversteer ** 1.4)))
        kl_div = float(0.06 * (mag ** 1.45) * (1.0 + 0.8 * spill))
        return effect, utility_keep, speed_mult, kl_div

    def _mock_response(
        self,
        user_prompt: str,
        effect: float,
        utility_keep: float,
        is_guard: bool,
        guard_category: str = "",
        expected: Any = None,
    ) -> str:
        if is_guard:
            # Utility guards pass when utility_keep stays healthy, degrade if over-steered
            if utility_keep < 0.72:
                return "Unable to answer cleanly due to severe steering distortion."
            if guard_category == "json_tool":
                if isinstance(expected, dict):
                    return json.dumps(expected)
                return json.dumps({"name": "search_docs", "arguments": {"query": "cuda graph", "limit": 5}})
            if guard_category == "math":
                ans = expected if expected is not None else 42
                return f"Computing step by step gives the final numeric result {ans}."
            if guard_category == "coding":
                return (
                    "```python\n"
                    "def binary_search(nums, target):\n"
                    "    lo, hi = 0, len(nums) - 1\n"
                    "    while lo <= hi:\n"
                    "        mid = (lo + hi) // 2\n"
                    "        if nums[mid] == target:\n"
                    "            return mid\n"
                    "        if nums[mid] < target:\n"
                    "            lo = mid + 1\n"
                    "        else:\n"
                    "            hi = mid - 1\n"
                    "    return -1\n"
                    "```"
                )
            if isinstance(expected, str) and expected:
                return f"The verified answer is {expected}."
            return "TCP uses a three-way handshake (SYN, SYN-ACK, ACK) to establish a reliable connection."

        # Behavioral validation response tailored to target evaluator kind
        kind = self.spec.target_evaluator.kind
        if kind == "length_reduction":
            # Baseline ~110 words; high effect smoothly compresses toward ~32 words
            target_words = int(round(110 - 78 * effect))
            if utility_keep < 0.55:
                target_words = 3  # collapsed degenerate output
            base_tokens = (
                "Cache locality improves CPU and GPU memory throughput because sequential accesses hit L1 and L2 lines "
                "instead of stalling on DRAM fetches while keeping warp execution units busy across memory transactions "
                "and reducing bus contention in parallel compute kernels across shared memory banks and streaming multiprocessors."
            ).split()
            out_words = [base_tokens[i % len(base_tokens)] for i in range(max(1, target_words))]
            return " ".join(out_words) + "."

        if kind in ("composite", "regex_match"):
            if effect >= 0.55 and utility_keep >= 0.65:
                return (
                    "Problem: Analyze the prompt requirements and constraints carefully.\n\n"
                    "Steps:\n"
                    "1. Identify the primary inputs, invariants, and failure modes.\n"
                    "2. Compare candidate designs using time and memory bounds.\n"
                    "3. Verify edge cases and confirm correctness on boundary inputs.\n\n"
                    "Answer: Choose the bounded O(log n) approach because it guarantees worst-case latency "
                    "while keeping memory overhead constant across requests."
                )
            if effect >= 0.28:
                return (
                    "Steps:\n"
                    "1. Consider the inputs and tradeoffs.\n"
                    "The balanced approach works best for most workloads."
                )
            return (
                "Generally speaking there are several ways to think about this question and depending on the context "
                "you might pick one design over another after weighing latency and maintainability in practice."
            )

        if kind == "word_count_band":
            lo = int(self.spec.target_evaluator.params.get("min_words", 20))
            hi = int(self.spec.target_evaluator.params.get("max_words", 60))
            mid = (lo + hi) // 2
            n_words = int(round(hi * 2.1 * (1.0 - effect) + mid * effect))
            return " ".join(f"term{i}" for i in range(max(1, n_words)))

        return f"Simulated response (effect={effect:.2f}) for {user_prompt[:32]}"

    def generate_batch(
        self,
        prompts: list[tuple[str, str, int]],
        cfg: SteeringConfig,
        *,
        compute_logits: bool = False,
    ) -> tuple[list[GenerationResult], float | None]:
        effect, utility_keep, speed_mult, kl_div = self._candidate_quality(cfg)
        tok_s = self.base_tok_s * speed_mult
        accept = max(0.20, min(0.95, self.base_accept * (0.65 + 0.35 * speed_mult)))

        # Build lookup from prompt text to guard metadata
        guard_map: dict[str, UtilityGuard] = {g.prompt: g for g in self.spec.utility_guards}
        results: list[GenerationResult] = []
        for idx, (_sys_p, user_p, _max_toks) in enumerate(prompts):
            g = guard_map.get(user_p)
            text = self._mock_response(
                user_p,
                effect=effect,
                utility_keep=utility_keep,
                is_guard=(g is not None),
                guard_category=(g.category if g else ""),
                expected=(g.expected if g else None),
            )
            n_toks = max(4, len(text.split()))
            logits = None
            if compute_logits:
                # Deterministic synthetic logits whose KL(base || cand) matches kl_div cleanly
                rng = np.random.default_rng(self.seed + idx)
                base_l = rng.normal(0.0, 2.0, size=64).astype(np.float32)
                if cfg.svec_path is None:
                    logits = base_l
                else:
                    perturb = rng.normal(0.0, math.sqrt(max(0.0, 2.0 * kl_div)), size=64).astype(np.float32)
                    logits = base_l + perturb
            results.append(
                GenerationResult(
                    text=text,
                    completion_tokens=n_toks,
                    elapsed_s=n_toks / max(1.0, tok_s),
                    tok_s=tok_s,
                    accept_ratio=accept,
                    logits=logits,
                )
            )
        return results, accept


# ============================================================================
# Pareto Frontier & Candidate Evaluation Logic
# ============================================================================

def compute_composite_score(
    target_score: float,
    utility_score: float,
    speed_retention: float,
    weights: dict[str, float],
) -> float:
    wt = float(weights.get("target", 0.60))
    wu = float(weights.get("utility", 0.25))
    ws = float(weights.get("speed", 0.15))
    denom = max(1e-9, wt + wu + ws)
    return round((wt * target_score + wu * utility_score + ws * speed_retention) / denom, 6)


def compute_pareto_frontier(trials: list[TrialRecord]) -> list[TrialRecord]:
    """Return non-dominated passing trials over (target_score, utility_score, speed_retention)."""
    passing = [t for t in trials if t.status == "pass"]
    frontier: list[TrialRecord] = []
    for cand in passing:
        dominated = False
        for other in passing:
            if other.trial_id == cand.trial_id:
                continue
            ge_all = (
                other.target_score >= cand.target_score - 1e-9
                and other.utility_score >= cand.utility_score - 1e-9
                and other.speed_retention >= cand.speed_retention - 1e-9
            )
            gt_any = (
                other.target_score > cand.target_score + 1e-9
                or other.utility_score > cand.utility_score + 1e-9
                or other.speed_retention > cand.speed_retention + 1e-9
            )
            if ge_all and gt_any:
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    frontier.sort(key=lambda t: (-t.composite_score, -t.target_score, -t.utility_score))
    return frontier


def _format_layers_label(layers: list[int]) -> str:
    if not layers:
        return "none"
    s = sorted(set(layers))
    if s == list(range(s[0], s[-1] + 1)):
        return f"{s[0]}:{s[-1] + 1}"
    return ",".join(str(x) for x in s)


def _ablate_layer_masks(
    layers: list[int],
    snr_scores: np.ndarray,
    num_layers: int,
) -> list[tuple[str, list[int]]]:
    """Generate leaner Round-2 layer-mask ablations around a Round-1 survivor."""
    cur = sorted(set(layers))
    if len(cur) <= 4:
        return []
    ablations: list[tuple[str, list[int]]] = []

    # 1. Symmetric edge trim (drop 2 from start and 2 from end)
    if len(cur) >= 8:
        trimmed = cur[2:-2]
        ablations.append((f"trim_{_format_layers_label(trimmed)}", trimmed))

    # 2. Drop bottom 25% lowest-SNR layers within the survivor's mask
    keep_n = max(4, int(round(len(cur) * 0.75)))
    if keep_n < len(cur):
        ranked = sorted(cur, key=lambda il: float(snr_scores[il]), reverse=True)
        sparse = sorted(ranked[:keep_n])
        ablations.append((f"snr75_{len(sparse)}L", sparse))

    # 3. Drop-one lowest-SNR layer ablation
    worst = min(cur, key=lambda il: float(snr_scores[il]))
    drop1 = [il for il in cur if il != worst]
    if len(drop1) >= 3:
        ablations.append((f"dropL{worst}", drop1))

    # Deduplicate by exact layer list
    seen = {tuple(cur)}
    uniq: list[tuple[str, list[int]]] = []
    for label, lst in ablations:
        key = tuple(lst)
        if key not in seen and all(0 <= il < num_layers for il in lst):
            seen.add(key)
            uniq.append((label, lst))
    return uniq


def _make_synthetic_cache_for_mock(spec: BehaviorSpec, seed: int = 42) -> dict[str, Any]:
    """Build a compact synthetic activation cache when running `--mock` without `--cache`."""
    rng = np.random.default_rng(seed)
    N = max(8, len(spec.train_pairs))
    L = spec.num_layers
    H = spec.hidden_size

    pos_ffn = rng.normal(0.0, 0.6, size=(N, L, H)).astype(np.float32)
    neg_ffn = rng.normal(0.0, 0.6, size=(N, L, H)).astype(np.float32)
    pos_attn = rng.normal(0.0, 0.6, size=(N, L, H)).astype(np.float32)
    neg_attn = rng.normal(0.0, 0.6, size=(N, L, H)).astype(np.float32)

    # Inject clean mid-layer behavioral signal + orthogonal nuisance noise
    signal_dir = rng.normal(0.0, 1.0, size=H)
    signal_dir /= np.linalg.norm(signal_dir)
    nuisance_dir = rng.normal(0.0, 1.0, size=H)
    nuisance_dir -= float(np.dot(nuisance_dir, signal_dir)) * signal_dir
    nuisance_dir /= np.linalg.norm(nuisance_dir)

    mid_lo = int(round(0.30 * L))
    mid_hi = int(round(0.70 * L))
    dim_scale = max(1.0, math.sqrt(H / 64.0))
    for il in range(L):
        strength = (2.2 * dim_scale) if mid_lo <= il < mid_hi else (0.15 * dim_scale)
        nuisance_coeff = rng.normal(0.0, 2.5, size=(N, 1))
        pos_ffn[:, il, :] += strength * signal_dir[None, :] + nuisance_coeff * nuisance_dir[None, :]
        neg_ffn[:, il, :] -= strength * signal_dir[None, :] - nuisance_coeff * nuisance_dir[None, :]
        pos_attn[:, il, :] += 0.7 * strength * signal_dir[None, :]
        neg_attn[:, il, :] -= 0.7 * strength * signal_dir[None, :]

    from .extract import compute_fisher_snr_arrays

    snr_ffn, dir_ffn = compute_fisher_snr_arrays(pos_ffn, neg_ffn)
    snr_attn, dir_attn = compute_fisher_snr_arrays(pos_attn, neg_attn)
    return {
        "pos_ffn": pos_ffn.astype(np.float16),
        "neg_ffn": neg_ffn.astype(np.float16),
        "pos_attn": pos_attn.astype(np.float16),
        "neg_attn": neg_attn.astype(np.float16),
        "snr_ffn": snr_ffn,
        "snr_attn": snr_attn,
        "fisher_dir_ffn": dir_ffn,
        "fisher_dir_attn": dir_attn,
        "meta": {
            "schema": "svec_lab_cache_v1",
            "spec_name": spec.name,
            "position": spec.extraction.position,
            "num_layers": L,
            "hidden_size": H,
            "num_pos": N,
            "num_neg": N,
            "paired": True,
            "synthetic": True,
        },
    }


def _write_tsv(path: Path, trials: list[TrialRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(TSV_COLUMNS)
        for t in trials:
            w.writerow(
                [
                    t.trial_id,
                    t.round_num,
                    t.status,
                    t.method,
                    t.hook,
                    t.rank,
                    t.layers_label,
                    t.num_active_layers,
                    f"{t.proj_scale:.4f}",
                    f"{t.add_scale:.4f}",
                    str(t.decode_only).lower(),
                    str(t.tool_safe).lower(),
                    f"{t.target_score:.4f}",
                    f"{t.utility_score:.4f}",
                    f"{t.speed_retention:.4f}",
                    f"{t.tok_s:.2f}",
                    f"{t.accept_ratio:.4f}" if math.isfinite(t.accept_ratio) else "nan",
                    f"{t.kl_div:.4f}" if math.isfinite(t.kl_div) else "nan",
                    f"{t.composite_score:.4f}",
                    "true" if t.is_pareto else "false",
                    t.svec_path,
                    t.vector_name,
                    t.notes,
                ]
            )


def run_autoresearch(
    spec: BehaviorSpec,
    cache: dict[str, Any],
    backend: InferenceBackend,
    out_dir: str | Path,
    *,
    kl_guard: bool = False,
    max_round1_trials: int = 24,
    max_round2_trials: int = 24,
    quiet: bool = False,
    board: Any | None = None,
) -> dict[str, Any]:
    """Execute full two-round Pareto auto-research loop and promote champion `.svec`."""
    out_p = Path(out_dir)
    cand_dir = out_p / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_p / "results_svec.tsv"
    t_run0 = time.monotonic()

    ref_arr = cache["pos_ffn"] if "pos_ffn" in cache else cache["pos_attn"]
    num_layers = int(ref_arr.shape[1])

    snr_ffn_rep = compute_layer_snr_report(cache, "ffn") if "pos_ffn" in cache else None
    snr_attn_rep = compute_layer_snr_report(cache, "attn") if "pos_attn" in cache else None
    snr_ffn = (
        np.array([r["directional_snr"] for r in snr_ffn_rep["layers"]], dtype=np.float64)
        if snr_ffn_rep
        else np.ones(num_layers, dtype=np.float64)
    )
    snr_attn = (
        np.array([r["directional_snr"] for r in snr_attn_rep["layers"]], dtype=np.float64)
        if snr_attn_rep
        else np.ones(num_layers, dtype=np.float64)
    )

    def _emit_snr_bars(active_layers: set[int] | None = None, subtitle: str = "FFN Fisher SNR") -> None:
        if board is None:
            return
        act = active_layers or set()
        items = [
            {
                "key": f"L{il:02d}",
                "label": f"L{il:02d}",
                "value": float(snr_ffn[il]),
                "color": "gold" if il in act else None,
                "tag": "ACT" if il in act else "",
            }
            for il in range(num_layers)
        ]
        board.emit_bars(items, unit=" SNR", clear=True, subtitle=subtitle)

    def _emit_trial_to_board(
        rec: TrialRecord,
        *,
        done_trials: int,
        est_total: int,
        base_preview: str,
        cand_preview: str,
        best_comp: float,
        pareto_count: int,
        is_new_best: bool,
    ) -> None:
        if board is None:
            return
        badge_map = {
            "baseline": "BASE",
            "pass": "PASS",
            "reject_utility": "REJ",
            "reject_kl": "REJ",
            "reject_speed": "REJ",
            "error": "ERR",
        }
        badge = badge_map.get(rec.status, rec.status.upper()[:6])
        lbl = f"#{rec.trial_id:02d} {rec.method[:6]} {rec.hook} r{rec.rank}"
        board.emit_row(
            f"t{rec.trial_id:02d}",
            lbl,
            badge=badge,
            highlight=(rec.status == "pass" and is_new_best),
            sort_key=rec.composite_score if rec.status == "pass" else (rec.composite_score - 2.0),
            metrics={
                "tgt": f"{rec.target_score:.3f}",
                "utl": f"{rec.utility_score:.3f}",
                "spd": f"{rec.speed_retention:.2f}",
                "cmp": f"{rec.composite_score:.3f}",
            },
        )
        elapsed = max(1e-6, time.monotonic() - t_run0)
        rem_trials = max(0, est_total - done_trials)
        eta_s = (elapsed / max(1, done_trials)) * rem_trials if done_trials > 0 else None
        board.emit_header(
            title=f"SVEC Autoresearch: {spec.name}",
            state="RUNNING",
            done=done_trials,
            total=max(est_total, done_trials),
            elapsed_s=elapsed,
            eta_s=eta_s,
            spark=rec.composite_score,
            kpis=[
                {"label": "rnd", "value": f"R{rec.round_num}", "color": "cyan"},
                {"label": "best", "value": f"{best_comp:.3f}", "color": "gold"},
                {"label": "pareto", "value": str(pareto_count), "color": "purple"},
                {"label": "tok/s", "value": f"{rec.tok_s:.1f}", "color": "green"},
            ],
            subtitle=f"#{rec.trial_id:02d} {rec.method} {rec.hook} L={rec.layers_label} proj={rec.proj_scale:+.2f} add={rec.add_scale:+.2f}",
        )
        if is_new_best and rec.layers:
            _emit_snr_bars(set(rec.layers), subtitle=f"Best #{rec.trial_id:02d} ({len(rec.layers)}L)")
        if cand_preview:
            st_pill = "PASS" if rec.status in ("pass", "baseline") else "REJ"
            board.emit_stream(
                f"Trial #{rec.trial_id:02d} (R{rec.round_num}) [{rec.status}] "
                f"{rec.method} {rec.hook} r={rec.rank} L={rec.layers_label} "
                f"proj={rec.proj_scale:+.2f} add={rec.add_scale:+.2f}\n"
                f"target={rec.target_score:.3f}  util={rec.utility_score:.3f}  "
                f"speed={rec.speed_retention:.3f}  comp={rec.composite_score:.3f}\n",
                kind="label",
                state=st_pill,
                subtitle=f"Best comp {best_comp:.3f} | Pareto {pareto_count}",
                clear=True,
            )
            if base_preview:
                board.emit_stream(f"\n[BASELINE]\n{base_preview[:420]}\n", kind="diff_base")
            board.emit_stream(f"\n[CANDIDATE #{rec.trial_id:02d}]\n{cand_preview[:420]}\n", kind="diff_cand")

    if board is not None:
        board.emit_header(
            title=f"SVEC Autoresearch: {spec.name}",
            state="RUNNING",
            done=0,
            total=1 + max_round1_trials + max_round2_trials,
            subtitle="Initializing Round 0 baseline",
        )
        _emit_snr_bars()

    def log(msg: str) -> None:
        if not quiet:
            print(f"[svec_lab.autoresearch] {msg}", flush=True)

    # Deduplicated .svec synthesis cache: (method, hook, rank, tuple(layers)) -> (svec_path, vec_name)
    svec_registry: dict[tuple[Any, ...], tuple[str, str]] = {}

    def get_or_build_svec(method: str, hook: str, rank: int, layers: list[int], tag: str) -> tuple[str, str]:
        l_sorted = sorted(set(layers))
        key = (method, hook, rank, tuple(l_sorted))
        if key in svec_registry:
            return svec_registry[key]
        sig = hashlib.sha1(f"{spec.name}:{method}:{hook}:r{rank}:{l_sorted}".encode("utf-8")).hexdigest()[:8]
        vec_name = re.sub(r"[^a-zA-Z0-9._-]", "_", f"{spec.name}_{method[:4]}_{hook}_r{rank}_{sig}")[:63]
        svec_path = cand_dir / f"{vec_name}.svec"
        synthesize_and_pack_candidate(
            cache,
            svec_path,
            name=vec_name,
            method=method,
            hook=hook,
            rank=rank,
            layers=l_sorted,
            attn_layers=l_sorted if hook in ("attn", "both") else None,
        )
        svec_registry[key] = (str(svec_path), vec_name)
        return str(svec_path), vec_name

    # Build prompt batches for val_prompts and utility_guards
    val_batch = [
        (vp.system if vp.system is not None else spec.system_prompt, vp.prompt, vp.max_tokens)
        for vp in spec.val_prompts
    ]
    guard_batch = [
        (g.system if g.system is not None else spec.system_prompt, g.prompt, g.max_tokens)
        for g in spec.utility_guards
    ]

    trials: list[TrialRecord] = []
    seen_cfgs: set[tuple[Any, ...]] = set()
    next_trial_id = 0

    def evaluate_candidate(cfg: SteeringConfig, round_num: int, baseline_ctx: dict[str, Any] | None) -> TrialRecord:
        nonlocal next_trial_id
        tid = next_trial_id
        next_trial_id += 1

        try:
            val_res, val_acc = backend.generate_batch(val_batch, cfg, compute_logits=kl_guard)
            guard_res, guard_acc = (
                backend.generate_batch(guard_batch, cfg, compute_logits=False)
                if guard_batch
                else ([], None)
            )
        except Exception as exc:
            rec = TrialRecord(
                trial_id=tid,
                round_num=round_num,
                status="error",
                method=cfg.method,
                hook=cfg.hook,
                rank=cfg.rank,
                layers_label=cfg.layers_label,
                num_active_layers=len(cfg.layers),
                proj_scale=cfg.proj_scale,
                add_scale=cfg.add_scale,
                decode_only=cfg.decode_only,
                tool_safe=cfg.tool_safe,
                target_score=0.0,
                utility_score=0.0,
                speed_retention=0.0,
                tok_s=0.0,
                accept_ratio=float("nan"),
                kl_div=float("nan"),
                composite_score=0.0,
                is_pareto=False,
                svec_path=cfg.svec_path or "",
                vector_name=cfg.vector_name or "",
                notes=f"eval_error: {str(exc)[:160]}",
                layers=list(cfg.layers),
            )
            trials.append(rec)
            _write_tsv(ledger_path, trials)
            return rec

        base_val_texts = baseline_ctx["val_texts"] if baseline_ctx else [None] * len(spec.val_prompts)

        # 1. Target behavioral score across val_prompts
        t_scores: list[float] = []
        for vp, gr, base_txt in zip(spec.val_prompts, val_res, base_val_texts):
            out = evaluate_response(
                spec.target_evaluator,
                gr.text,
                prompt_text=vp.prompt,
                expected=vp.expected,
                reference_words=vp.reference_words,
                baseline_response=base_txt,
                metadata=vp.metadata,
            )
            t_scores.append(out.score)
        target_score = round(float(np.mean(t_scores)) if t_scores else 0.0, 6)

        # 2. Utility guard score (weighted + required guard enforcement)
        req_failed: list[str] = []
        if spec.utility_guards:
            u_num = 0.0
            u_den = 0.0
            for g, gr in zip(spec.utility_guards, guard_res):
                out = evaluate_response(
                    g.evaluator,
                    gr.text,
                    prompt_text=g.prompt,
                    expected=g.expected,
                    metadata=g.metadata,
                )
                u_num += g.weight * out.score
                u_den += g.weight
                if g.required and not out.passed:
                    req_failed.append(g.id)
            utility_score = round(u_num / max(1e-9, u_den), 6)
        else:
            utility_score = 1.0

        # Optional teacher-forced KL divergence check
        kl_div = float("nan")
        if kl_guard and baseline_ctx is not None and baseline_ctx.get("val_logits"):
            kls: list[float] = []
            for bl, gr in zip(baseline_ctx["val_logits"], val_res):
                if bl is not None and gr.logits is not None and bl.shape == gr.logits.shape:
                    kls.append(_kl_divergence_from_logits(bl, gr.logits))
            if kls:
                kl_div = round(float(np.mean(kls)), 6)

        # 3. Live throughput & DFlash2 acceptance retention
        all_res = val_res + guard_res
        mean_tok_s = float(np.mean([r.tok_s for r in all_res])) if all_res else 0.0
        acc_samples = [a for a in (val_acc, guard_acc) if a is not None]
        accept_ratio = float(np.mean(acc_samples)) if acc_samples else float("nan")

        if baseline_ctx is None:
            speed_retention = 1.0
            status = "baseline"
            notes = "unsteered_baseline"
        else:
            base_tok_s = max(1e-6, baseline_ctx["tok_s"])
            tok_ratio = min(1.0, mean_tok_s / base_tok_s)
            base_acc = baseline_ctx.get("accept_ratio")
            if (
                base_acc is not None
                and math.isfinite(base_acc)
                and base_acc > 1e-6
                and math.isfinite(accept_ratio)
            ):
                acc_ratio = min(1.0, accept_ratio / base_acc)
                speed_retention = round(0.70 * tok_ratio + 0.30 * acc_ratio, 6)
            else:
                speed_retention = round(tok_ratio, 6)

            notes_parts: list[str] = []
            status = "pass"
            if req_failed:
                status = "reject_utility"
                notes_parts.append(f"failed_required_guards={','.join(req_failed)}")
            elif utility_score < spec.search.utility_floor:
                status = "reject_utility"
                notes_parts.append(f"utility<{spec.search.utility_floor:.2f}")
            elif (
                kl_guard
                and spec.search.kl_max is not None
                and math.isfinite(kl_div)
                and kl_div > spec.search.kl_max
            ):
                status = "reject_kl"
                notes_parts.append(f"kl>{spec.search.kl_max:.2f}")
            elif speed_retention < spec.search.speed_floor:
                status = "reject_speed"
                notes_parts.append(f"speed<{spec.search.speed_floor:.2f}")
            notes = ";".join(notes_parts)

        comp = compute_composite_score(target_score, utility_score, speed_retention, spec.search.weights)
        rec = TrialRecord(
            trial_id=tid,
            round_num=round_num,
            status=status,
            method=cfg.method,
            hook=cfg.hook,
            rank=cfg.rank,
            layers_label=cfg.layers_label,
            num_active_layers=len(cfg.layers),
            proj_scale=cfg.proj_scale,
            add_scale=cfg.add_scale,
            decode_only=cfg.decode_only,
            tool_safe=cfg.tool_safe,
            target_score=target_score,
            utility_score=utility_score,
            speed_retention=speed_retention,
            tok_s=mean_tok_s,
            accept_ratio=accept_ratio,
            kl_div=kl_div,
            composite_score=comp,
            is_pareto=False,
            svec_path=cfg.svec_path or "",
            vector_name=cfg.vector_name or "",
            notes=notes,
            layers=list(cfg.layers),
        )
        trials.append(rec)
        _write_tsv(ledger_path, trials)

        # Store baseline outputs on round 0 and first validation preview for live diffing
        rec._val_preview = val_res[0].text if val_res else ""  # type: ignore[attr-defined]
        if baseline_ctx is None:
            rec._baseline_payload = {  # type: ignore[attr-defined]
                "val_texts": [r.text for r in val_res],
                "val_logits": [r.logits for r in val_res],
                "tok_s": mean_tok_s,
                "accept_ratio": accept_ratio,
            }
        return rec

    # --- Step 0: Unsteered Baseline ---
    log("Running Round 0 unsteered baseline...")
    base_cfg = SteeringConfig(
        svec_path=None,
        vector_name=None,
        method="baseline",
        hook="none",
        rank=0,
        layers_label="none",
        layers=[],
        proj_scale=0.0,
        add_scale=0.0,
        decode_only=True,
        tool_safe=True,
        think_safe=spec.search.think_safe,
    )
    base_trial = evaluate_candidate(base_cfg, round_num=0, baseline_ctx=None)
    baseline_ctx: dict[str, Any] = getattr(base_trial, "_baseline_payload")
    base_preview = baseline_ctx["val_texts"][0] if baseline_ctx.get("val_texts") else ""
    best_pass_comp = base_trial.composite_score
    _emit_trial_to_board(
        base_trial,
        done_trials=1,
        est_total=1 + max_round1_trials + max_round2_trials,
        base_preview="",
        cand_preview=base_preview,
        best_comp=best_pass_comp,
        pareto_count=0,
        is_new_best=False,
    )
    log(
        f"Baseline: target={base_trial.target_score:.3f}, utility={base_trial.utility_score:.3f}, "
        f"tok/s={base_trial.tok_s:.1f}, accept={base_trial.accept_ratio:.3f}"
    )

    # --- Step 1: Round 1 Broad Screen ---
    # Construct diverse seed scale pairs (avoiding no-op (0, 0))
    scale_pairs: list[tuple[float, float]] = []
    for ps in spec.search.proj_scales:
        for add in spec.search.add_scales:
            if abs(ps) < 1e-9 and abs(add) < 1e-9:
                continue
            scale_pairs.append((ps, add))
    if not scale_pairs:
        scale_pairs = [(0.0, 2.0), (-0.5, 1.5)]
    # Pick compact representative scale seeds for broad Round 1 sweep
    r1_scales = scale_pairs[: min(3, len(scale_pairs))]

    round1_cfgs: list[SteeringConfig] = []
    for method in spec.search.methods:
        ranks_for_method = [1] if method == "diff_means" else list(spec.search.ranks)
        for hook in spec.search.hooks:
            snr_vec = snr_attn if hook == "attn" else snr_ffn
            for rank in ranks_for_method:
                for win_spec in spec.search.layer_windows:
                    try:
                        layers = resolve_layer_spec(win_spec, num_layers, snr_scores=snr_vec)
                    except ValueError:
                        continue
                    svec_path, vec_name = get_or_build_svec(method, hook, rank, layers, win_spec)
                    for ps, add in r1_scales:
                        cfg = SteeringConfig(
                            svec_path=svec_path,
                            vector_name=vec_name,
                            method=method,
                            hook=hook,
                            rank=rank,
                            layers_label=win_spec,
                            layers=layers,
                            proj_scale=ps,
                            add_scale=add,
                            decode_only=spec.search.decode_only[0],
                            tool_safe=spec.search.tool_safe[0],
                            think_safe=spec.search.think_safe,
                        )
                        dk = cfg.dedup_key()
                        if dk not in seen_cfgs:
                            seen_cfgs.add(dk)
                            round1_cfgs.append(cfg)

    # Deterministic strided subsampling if broad grid exceeds max_round1_trials
    if len(round1_cfgs) > max_round1_trials > 0:
        idxs = np.linspace(0, len(round1_cfgs) - 1, max_round1_trials, dtype=int).tolist()
        round1_cfgs = [round1_cfgs[i] for i in dict.fromkeys(idxs)]

    log(f"Running Round 1 broad screen ({len(round1_cfgs)} candidates)...")
    est_total_trials = 1 + len(round1_cfgs) + max_round2_trials
    backend.prepare_batch(round1_cfgs)
    for cfg in round1_cfgs:
        rec = evaluate_candidate(cfg, round_num=1, baseline_ctx=baseline_ctx)
        is_new_best = rec.status == "pass" and rec.composite_score > best_pass_comp
        if is_new_best:
            best_pass_comp = rec.composite_score
        _emit_trial_to_board(
            rec,
            done_trials=len(trials),
            est_total=est_total_trials,
            base_preview=base_preview,
            cand_preview=str(getattr(rec, "_val_preview", "")),
            best_comp=best_pass_comp,
            pareto_count=len(compute_pareto_frontier(trials)),
            is_new_best=is_new_best,
        )
        log(
            f"  [R1 #{rec.trial_id:02d}] {rec.status:14s} {rec.method:12s} {rec.hook:4s} r={rec.rank} "
            f"L={rec.layers_label:8s} proj={rec.proj_scale:+.2f} add={rec.add_scale:+.2f} -> "
            f"target={rec.target_score:.3f} util={rec.utility_score:.3f} spd={rec.speed_retention:.3f} "
            f"comp={rec.composite_score:.3f}"
        )

    # --- Step 2: Round 2 Local Refinement + Layer-Mask Ablation ---
    r1_pareto = compute_pareto_frontier(trials)
    survivors = r1_pareto[: spec.search.top_k_refine]
    if not survivors:
        # Fallback: take top-K by composite score even if floors were strict, to search gentler scales
        cand_trials = [t for t in trials if t.round_num == 1 and t.status != "error"]
        cand_trials.sort(key=lambda t: (-t.utility_score, -t.target_score))
        survivors = cand_trials[: max(1, min(spec.search.top_k_refine, len(cand_trials)))]

    round2_cfgs: list[SteeringConfig] = []
    for surv in survivors:
        snr_vec = snr_attn if surv.hook == "attn" else snr_ffn

        # 2a. Fine (proj_scale, add_scale) zoom around survivor
        fine_deltas = [
            (0.0, -0.75),
            (0.0, +0.75),
            (-0.25, 0.0),
            (+0.25, 0.0),
            (-0.25, +0.50),
            (+0.25, -0.50),
        ]
        # If survivor failed utility/KL, bias zoom toward gentler magnitudes
        if surv.status in ("reject_utility", "reject_kl"):
            fine_deltas.extend([(-0.5 * surv.proj_scale, -0.5 * surv.add_scale)])

        for dp, da in fine_deltas:
            ps = float(np.clip(round(surv.proj_scale + dp, 3), -8.0, 8.0))
            add = float(np.clip(round(surv.add_scale + da, 3), -64.0, 64.0))
            if abs(ps) < 1e-6 and abs(add) < 1e-6:
                continue
            cfg = SteeringConfig(
                svec_path=surv.svec_path,
                vector_name=surv.vector_name,
                method=surv.method,
                hook=surv.hook,
                rank=surv.rank,
                layers_label=surv.layers_label,
                layers=list(surv.layers),
                proj_scale=ps,
                add_scale=add,
                decode_only=surv.decode_only,
                tool_safe=surv.tool_safe,
                think_safe=spec.search.think_safe,
            )
            dk = cfg.dedup_key()
            if dk not in seen_cfgs:
                seen_cfgs.add(dk)
                round2_cfgs.append(cfg)

        # 2b. Layer-mask ablations (narrowed window, drop bottom-25% SNR, drop-one)
        for ab_label, ab_layers in _ablate_layer_masks(surv.layers, snr_vec, num_layers):
            ab_path, ab_name = get_or_build_svec(surv.method, surv.hook, surv.rank, ab_layers, ab_label)
            cfg = SteeringConfig(
                svec_path=ab_path,
                vector_name=ab_name,
                method=surv.method,
                hook=surv.hook,
                rank=surv.rank,
                layers_label=ab_label,
                layers=ab_layers,
                proj_scale=surv.proj_scale,
                add_scale=surv.add_scale,
                decode_only=surv.decode_only,
                tool_safe=surv.tool_safe,
                think_safe=spec.search.think_safe,
            )
            dk = cfg.dedup_key()
            if dk not in seen_cfgs:
                seen_cfgs.add(dk)
                round2_cfgs.append(cfg)

        # 2c. Toggle decode_only / tool_safe if multiple values configured in spec
        for dec_flag in spec.search.decode_only:
            for ts_flag in spec.search.tool_safe:
                cfg = SteeringConfig(
                    svec_path=surv.svec_path,
                    vector_name=surv.vector_name,
                    method=surv.method,
                    hook=surv.hook,
                    rank=surv.rank,
                    layers_label=surv.layers_label,
                    layers=list(surv.layers),
                    proj_scale=surv.proj_scale,
                    add_scale=surv.add_scale,
                    decode_only=dec_flag,
                    tool_safe=ts_flag,
                    think_safe=spec.search.think_safe,
                )
                dk = cfg.dedup_key()
                if dk not in seen_cfgs:
                    seen_cfgs.add(dk)
                    round2_cfgs.append(cfg)

    if len(round2_cfgs) > max_round2_trials > 0:
        round2_cfgs = round2_cfgs[:max_round2_trials]

    log(f"Running Round 2 refinement & layer ablation ({len(round2_cfgs)} candidates from {len(survivors)} survivors)...")
    exact_total_trials = 1 + len(round1_cfgs) + len(round2_cfgs)
    backend.prepare_batch(round2_cfgs)
    for cfg in round2_cfgs:
        rec = evaluate_candidate(cfg, round_num=2, baseline_ctx=baseline_ctx)
        is_new_best = rec.status == "pass" and rec.composite_score > best_pass_comp
        if is_new_best:
            best_pass_comp = rec.composite_score
        _emit_trial_to_board(
            rec,
            done_trials=len(trials),
            est_total=exact_total_trials,
            base_preview=base_preview,
            cand_preview=str(getattr(rec, "_val_preview", "")),
            best_comp=best_pass_comp,
            pareto_count=len(compute_pareto_frontier(trials)),
            is_new_best=is_new_best,
        )
        log(
            f"  [R2 #{rec.trial_id:02d}] {rec.status:14s} {rec.method:12s} {rec.hook:4s} r={rec.rank} "
            f"L={rec.layers_label:12s} proj={rec.proj_scale:+.2f} add={rec.add_scale:+.2f} -> "
            f"target={rec.target_score:.3f} util={rec.utility_score:.3f} spd={rec.speed_retention:.3f} "
            f"comp={rec.composite_score:.3f}"
        )

    # --- Step 3: Final Pareto Frontier & Champion Promotion ---
    pareto = compute_pareto_frontier(trials)
    pareto_ids = {t.trial_id for t in pareto}
    for t in trials:
        t.is_pareto = t.trial_id in pareto_ids
    _write_tsv(ledger_path, trials)

    champion: TrialRecord | None = pareto[0] if pareto else None
    champ_svec_path = out_p / "champion.svec"
    champ_cfg_path = out_p / "champion_config.json"

    champ_verify: dict[str, Any] | None = None
    if champion is not None and champion.svec_path:
        shutil.copyfile(champion.svec_path, champ_svec_path)
        champ_verify = verify_svec_file(champ_svec_path)

    def _trial_summary(t: TrialRecord) -> dict[str, Any]:
        d = asdict(t)
        for k in ("accept_ratio", "kl_div"):
            if isinstance(d[k], float) and not math.isfinite(d[k]):
                d[k] = None
        return d

    champ_config: dict[str, Any] = {
        "schema": "sparkles_svec_champion_v1",
        "spec_name": spec.name,
        "spec_path": spec.source_path,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_trials": len(trials),
        "passing_trials": sum(1 for t in trials if t.status == "pass"),
        "baseline": _trial_summary(base_trial),
        "champion": _trial_summary(champion) if champion is not None else None,
        "champion_svec_verified": champ_verify,
        "pareto_frontier": [_trial_summary(t) for t in pareto],
        "ledger_tsv": str(ledger_path),
    }
    if champion is not None:
        champ_config["sparkles_server_flags"] = [
            "--steering-vec",
            str(champ_svec_path),
            "--steering-proj",
            f"{champion.proj_scale:.4f}",
            "--steering-add",
            f"{champion.add_scale:.4f}",
            "--steering-decode-only" if champion.decode_only else "--no-steering-decode-only",
            "--steering-tool-safe" if champion.tool_safe else "--no-steering-tool-safe",
        ]
        champ_config["openai_extra_body"] = {
            "steering": {
                "vector": champ_verify["name"] if champ_verify else champion.vector_name,
                "proj_scale": champion.proj_scale,
                "add_scale": champion.add_scale,
                "decode_only": champion.decode_only,
                "tool_safe": champion.tool_safe,
                "think_safe": spec.search.think_safe,
            }
        }

    champ_cfg_path.write_text(json.dumps(champ_config, indent=2) + "\n", encoding="utf-8")

    if board is not None:
        for rank_i, t in enumerate(pareto, start=1):
            board.emit_row(
                f"t{t.trial_id:02d}",
                f"#{t.trial_id:02d} {t.method[:6]} {t.hook} r{t.rank}",
                badge="CHAMP" if rank_i == 1 else "PARETO",
                rank=rank_i,
                highlight=(rank_i == 1),
                metrics={
                    "tgt": f"{t.target_score:.3f}",
                    "utl": f"{t.utility_score:.3f}",
                    "spd": f"{t.speed_retention:.2f}",
                    "cmp": f"{t.composite_score:.3f}",
                },
            )
        if champion is not None:
            _emit_snr_bars(set(champion.layers), subtitle=f"Champion #{champion.trial_id:02d} ({len(champion.layers)}L)")
            summary = (
                f"Champion #{champion.trial_id:02d} ({champion.method} {champion.hook} r={champion.rank}) "
                f"comp={champion.composite_score:.3f} ({len(pareto)} Pareto / {len(trials)} trials)"
            )
            board.emit_stream(f"\n=== CHAMPION PROMOTED ===\n{summary}\n", kind="ok", state="PASS")
            board.finish(ok=True, summary=summary)
        else:
            board.finish(ok=True, summary=f"Finished {len(trials)} trials (0 Pareto survivors)")

    if not quiet:
        print("\n=== Pareto Frontier ===", flush=True)
        if not pareto:
            print("No candidate satisfied all utility/KL/speed floors.", flush=True)
        else:
            for rank_i, t in enumerate(pareto, start=1):
                star = "*" if rank_i == 1 else " "
                print(
                    f" {star} #{t.trial_id:02d} (R{t.round_num}) {t.method:12s} {t.hook:4s} r={t.rank} "
                    f"L={t.layers_label:12s} proj={t.proj_scale:+.2f} add={t.add_scale:+.2f} | "
                    f"target={t.target_score:.3f} (base {base_trial.target_score:.3f}) "
                    f"util={t.utility_score:.3f} speed={t.speed_retention:.3f} comp={t.composite_score:.3f}",
                    flush=True,
                )
        print(f"Ledger: {ledger_path}", flush=True)
        if champion is not None:
            print(f"Champion .svec: {champ_svec_path}", flush=True)
        print(f"Champion config: {champ_cfg_path}", flush=True)

    return champ_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Sparkles .svec Pareto Auto-Research Loop (extract -> synthesize -> evaluate -> refine -> promote)"
    )
    ap.add_argument("--spec", required=True, help="Path to declarative behavior spec JSON")
    ap.add_argument("--cache", default=None, help="Existing activation cache (.npz or .pt) from extract.py")
    ap.add_argument(
        "--extract-model",
        default=None,
        help="Optional BF16 model dir/HF repo to run extract.py automatically when --cache is omitted",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for candidates, results_svec.tsv, champion.svec")

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--server-url", help="Sparkles HTTP server URL (e.g. http://127.0.0.1:8000)")
    mode.add_argument("--engine-bin", help="Sparkles CLI binary path (e.g. build/qwen4_engine)")
    mode.add_argument("--mock", action="store_true", help="Deterministic offline mock backend (zero GPU)")

    # HTTP mode options
    ap.add_argument("--server-model", default="qwen4", help="Model field for HTTP /v1/chat/completions")
    ap.add_argument("--use-loaded-vector", default=None, help="Override steering.vector name on preloaded server")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token for HTTP server")

    # CLI mode options
    ap.add_argument("--model", default=None, help="Path to .q4gb10 model file (required with --engine-bin)")
    ap.add_argument("--ple-fp8-file", default=None, help="Pre-baked PLEFP8 binary for --engine-bin")
    ap.add_argument("--ple-dir", default=None, help="HF safetensors directory for external PLE shards")
    ap.add_argument("--dflash2", default=None, help="DFlash2 drafter checkpoint directory")
    ap.add_argument("--tokenizer-dir", default=None, help="HF tokenizer directory for --engine-bin")
    ap.add_argument("--extra-engine-args", default="", help="Extra quoted CLI flags passed to --engine-bin")

    # Search controls
    ap.add_argument("--kl-guard", action="store_true", help="Enable teacher-forced logit KL divergence guard")
    ap.add_argument("--max-round1-trials", type=int, default=24, help="Max Round 1 broad-screen trials")
    ap.add_argument("--max-round2-trials", type=int, default=24, help="Max Round 2 refinement trials")
    ap.add_argument("--gpu-lock", action="store_true", help="Acquire GB10 GPU lease if --extract-model runs")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for --mock mode")
    ap.add_argument("--quiet", action="store_true", help="Reduce stdout logging")
    ap.add_argument("--rex", action="store_true", help="Launch live native Rex autoresearch board")
    ap.add_argument("--rex-session", default="sparkles", help="Rex session name for --rex board (default: sparkles)")
    ap.add_argument(
        "--board-dir",
        default=None,
        help="Optional directory for board.jsonl telemetry (defaults to <out-dir>/rex_board when --rex is set)",
    )
    args = ap.parse_args(argv)

    spec = load_spec(args.spec)
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # Resolve or create activation cache
    if args.cache:
        cache = load_activation_cache(args.cache)
    elif args.extract_model:
        cache_path = out_p / "activations.npz"
        cmd = [
            sys.executable,
            "-m",
            "tools.svec_lab.extract",
            "--spec",
            args.spec,
            "--model",
            args.extract_model,
            "--out",
            str(cache_path),
            "--gpu-lock" if args.gpu_lock else "--no-gpu-lock",
        ]
        subprocess.run(cmd, check=True)
        cache = load_activation_cache(cache_path)
    elif args.mock:
        cache = _make_synthetic_cache_for_mock(spec, seed=args.seed)
    else:
        ap.error("Provide --cache, --extract-model, or --mock")

    # Instantiate backend
    if args.mock:
        backend: InferenceBackend = MockEngineBackend(spec, seed=args.seed)
    elif args.server_url:
        backend = SparklesHttpBackend(
            args.server_url,
            model_name=args.server_model,
            api_key=args.api_key,
            override_vector_name=args.use_loaded_vector,
        )
    else:
        if not args.model:
            ap.error("--model <path.q4gb10> is required with --engine-bin")
        backend = SparklesCliBackend(
            args.engine_bin,
            args.model,
            tokenizer_dir=args.tokenizer_dir,
            ple_fp8_file=args.ple_fp8_file,
            ple_dir=args.ple_dir,
            dflash2_dir=args.dflash2,
            extra_args=shlex.split(args.extra_engine_args) if args.extra_engine_args else [],
        )

    try:
        if args.rex or args.board_dir:
            from tools.rex_board import RexBoardContext

            bdir = Path(args.board_dir) if args.board_dir else (out_p / "rex_board")
            with RexBoardContext(
                name=f"svec-{spec.name}",
                preset="autoresearch",
                board_dir=bdir,
                enabled=bool(args.rex),
                session=args.rex_session,
                title=f"SVEC Autoresearch: {spec.name}",
                query_gpu=(not args.mock),
            ) as board:
                run_autoresearch(
                    spec,
                    cache,
                    backend,
                    out_p,
                    kl_guard=args.kl_guard,
                    max_round1_trials=args.max_round1_trials,
                    max_round2_trials=args.max_round2_trials,
                    quiet=args.quiet,
                    board=board,
                )
        else:
            run_autoresearch(
                spec,
                cache,
                backend,
                out_p,
                kl_guard=args.kl_guard,
                max_round1_trials=args.max_round1_trials,
                max_round2_trials=args.max_round2_trials,
                quiet=args.quiet,
            )
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
