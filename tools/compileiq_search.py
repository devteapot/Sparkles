#!/usr/bin/env python3
"""Native sm_121a CompileIQ PtxasSearchSpace search & validation harness for Sparkles.

Supports:
  --self-test      Run CompileIQ bootstrap, search-space, Welch t-test, and smoke-search checks.
  --canary-only    Run mandatory Debug-pack O0/O3 ACF-injection canary on target TU(s).
  --search         Run native sm_121a PtxasSearchSpace search on a target TU.
  --validate       Run alternating/interleaved Welch t-test validation on top-K candidates.
  --validate-acf   Run alternating/interleaved Welch t-test validation on a specific .acf file.

GPU Serialization:
  - CPU nvcc/ptxas compilation, spill screening, cuobjdump CALL.REL checks, and linking
    NEVER acquire /tmp/qwen4_gpu.lock.
  - Only the short GPU execution subprocess acquires an exclusive flock on /tmp/qwen4_gpu.lock.
  - Per-eval scratch artifacts live in unique /tmp/ciq_spark_* directories and are always
    deleted in finally blocks.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from compileiq.ciq import Search
from compileiq.results import SearchResult
from compileiq.search_spaces.compilers import PtxasSearchSpace
from compileiq.tracker import DisabledTrackerConfig, LoguruTrackerConfig
from compileiq.types import (
    BASELINE_CONFIG,
    INVALID_SCORE,
    ProblemType,
    SearchConfiguration,
)
from compileiq.utils.helpers import load_compiler_config, save_compiler_config
from compileiq.worker import IsoMultiProcessWorker, MultiProcessWorker

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CUDA_HOME = pathlib.Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.5"))
NVCC_BIN = CUDA_HOME / "bin" / "nvcc"
PTXAS_BIN = CUDA_HOME / "bin" / "ptxas"
CUOBJDUMP_BIN = CUDA_HOME / "bin" / "cuobjdump"
NVDISASM_DIR = pathlib.Path("/usr/local/cuda-13.0/bin")
GPU_LOCK_PATH = pathlib.Path(os.environ.get("SPARKLES_GPU_LOCK", "/tmp/qwen4_gpu.lock"))

DEFAULT_MODEL = REPO_ROOT / "models" / "qwen4_recipe_b_plus_h2.q4gb10"
DEFAULT_PLE = REPO_ROOT / "models" / "qwen4_ple_fp8.bin"
DEFAULT_DFLASH2 = REPO_ROOT / "models" / "Qwen4-35B-A3B-Dflash2"
DEFAULT_PROMPTS_JSON = REPO_ROOT / "bench" / "prompts.json"
DEFAULT_DEBUG_DIR = pathlib.Path("/tmp/ciq_spark_debug")
DEFAULT_PROMPTS_DIR = pathlib.Path("/tmp/ciq_spark_prompts")

ARCH_FLAG = ["-gencode", "arch=compute_121a,code=sm_121a"]
NVCC_COMPILE_FLAGS = [
    *ARCH_FLAG,
    "-O3",
    "-lineinfo",
    "-std=c++17",
    "--ptxas-options=--warn-on-local-memory-usage",
    "-Xcompiler",
    "-Wall -Wextra -Wno-unused-parameter -pthread",
    "-Isrc",
    f"-I{CUDA_HOME}/include",
    "-Isrc/core",
    "-Isrc/models/qwen4",
]
NVCC_LINK_FLAGS = [
    f"-L{CUDA_HOME}/lib64",
    "-Xlinker",
    f"-rpath,{CUDA_HOME}/compat:{CUDA_HOME}/lib64",
    "-lcublasLt",
    "-lcublas",
    "-lpthread",
]

ENGINE_OBJ_NAMES = [
    "qwen4_engine.o",
    "dflash2.o",
    "kernels_decode.o",
    "kernels_moe.o",
    "kernels_gdn_ple.o",
    "kernels_qsa.o",
    "kernels_prefill_hc.o",
    "kernels_sampler.o",
    "main.o",
]

SPILL_RE = re.compile(
    r"(local memory|lmem|stack frame|spill\s+stores|spill\s+loads|ptxas\s+error|ptxas\s+fatal)",
    re.IGNORECASE,
)
WARNING_RE = re.compile(r"\bwarning\b\s*:", re.IGNORECASE)


@dataclasses.dataclass(frozen=True)
class TargetSpec:
    name: str
    tu_relpath: str
    obj_name: str
    ss_version: str
    ss_variant: str
    prompt_id: str
    metric_key: str
    max_tokens: int
    search_bench_reps: int
    batch_size: int = 1
    use_dflash2: bool = False
    extra_engine_args: tuple[str, ...] = ()
    prompt_repeat: int = 1


TARGETS: dict[str, TargetSpec] = {
    "moe": TargetSpec(
        name="moe",
        tu_relpath="src/models/qwen4/kernels_moe.cu",
        obj_name="kernels_moe.o",
        ss_version="13.5",
        ss_variant="default",
        prompt_id="needle_8k_3codes",
        metric_key="prefill_ms",
        max_tokens=4,
        search_bench_reps=4,
        batch_size=1,
        use_dflash2=False,
    ),
    "qsa": TargetSpec(
        name="qsa",
        tu_relpath="src/models/qwen4/kernels_qsa.cu",
        obj_name="kernels_qsa.o",
        ss_version="13.5",
        ss_variant="att",
        prompt_id="needle_32k_3codes",
        metric_key="prefill_ms",
        max_tokens=4,
        search_bench_reps=3,
        batch_size=1,
        use_dflash2=False,
    ),
    "qsa128k": TargetSpec(
        name="qsa128k",
        tu_relpath="src/models/qwen4/kernels_qsa.cu",
        obj_name="kernels_qsa.o",
        ss_version="13.5",
        ss_variant="att",
        prompt_id="needle_32k_3codes",
        metric_key="prefill_ms",
        max_tokens=4,
        search_bench_reps=2,
        batch_size=1,
        use_dflash2=False,
        prompt_repeat=4,
    ),
    "dflash2": TargetSpec(
        name="dflash2",
        tu_relpath="src/models/qwen4/dflash2.cu",
        obj_name="dflash2.o",
        ss_version="13.5",
        ss_variant="default",
        prompt_id="code_cuda",
        metric_key="dflash2_avg_draft_ms",
        max_tokens=128,
        search_bench_reps=3,
        batch_size=1,
        use_dflash2=True,
    ),
    "dflash2_c4": TargetSpec(
        name="dflash2_c4",
        tu_relpath="src/models/qwen4/dflash2.cu",
        obj_name="dflash2.o",
        ss_version="13.5",
        ss_variant="default",
        prompt_id="code_cuda",
        metric_key="dflash2_avg_draft_ms",
        max_tokens=128,
        search_bench_reps=3,
        batch_size=4,
        use_dflash2=True,
    ),
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_prompt_file(spec: TargetSpec) -> pathlib.Path:
    DEFAULT_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_x{spec.prompt_repeat}" if spec.prompt_repeat > 1 else ""
    out_path = DEFAULT_PROMPTS_DIR / f"{spec.prompt_id}{suffix}.txt"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    with DEFAULT_PROMPTS_JSON.open() as f:
        data = json.load(f)
    by_id: dict[str, list[int]] = {}
    for item in data.get("standard_prompts", []) + data.get("long_context_prompts", []):
        by_id[item["id"]] = item["token_ids"]
    if spec.prompt_id not in by_id:
        raise KeyError(f"Prompt id {spec.prompt_id!r} not found in {DEFAULT_PROMPTS_JSON}")
    toks = by_id[spec.prompt_id] * spec.prompt_repeat
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(" ".join(map(str, toks)) + "\n")
    tmp.replace(out_path)
    return out_path


def ensure_baseline_objects() -> None:
    obj_dir = REPO_ROOT / "build" / "models" / "qwen4"
    missing = [name for name in ENGINE_OBJ_NAMES if not (obj_dir / name).exists()]
    if missing:
        print(f"[build] Missing baseline objects {missing}; running make -j4 build/qwen4_engine")
        subprocess.run(
            ["make", "-j4", "build/qwen4_engine"],
            cwd=REPO_ROOT,
            check=True,
        )


def check_cuobjdump_call_rel(obj_path: pathlib.Path) -> tuple[bool, int, str]:
    env = os.environ.copy()
    path_parts = [str(CUDA_HOME / "bin")]
    if NVDISASM_DIR.exists():
        path_parts.append(str(NVDISASM_DIR))
    path_parts.append(env.get("PATH", ""))
    env["PATH"] = ":".join(path_parts)
    proc = subprocess.run(
        [str(CUOBJDUMP_BIN), "--dump-sass", str(obj_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return False, -1, (proc.stderr or proc.stdout)[:400]
    # Match ABI CALL.REL (exclude non-ABI CALL.REL.NOINC local subroutines).
    calls = len(re.findall(r"\bCALL\.REL(?!\.NOINC)\b", proc.stdout))
    return (calls == 0), calls, ""


def compile_and_link_tu(
    spec: TargetSpec,
    acf_path: pathlib.Path | None,
    work_dir: pathlib.Path,
    enforce_zero_spill: bool = True,
    compile_timeout: int = 120,
) -> dict[str, Any]:
    """Compile target TU into a unique temp .o and link a fresh qwen4_engine binary.

    NEVER acquires GPU lock. Returns status dict with compile_ok, obj_sha256, bin_path, reason.
    """
    t0 = time.perf_counter()
    obj_path = work_dir / spec.obj_name
    bin_path = work_dir / "qwen4_engine"

    cmd = [str(NVCC_BIN), *NVCC_COMPILE_FLAGS]
    if acf_path is not None:
        cmd.extend(["-Xptxas", f"--apply-controls={acf_path}"])
    cmd.extend(["-c", str(REPO_ROOT / spec.tu_relpath), "-o", str(obj_path)])

    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=compile_timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "compile_ok": False,
            "reason": "compile_timeout",
            "compile_s": time.perf_counter() - t0,
        }

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    compile_s = time.perf_counter() - t0

    if proc.returncode != 0 or not obj_path.exists():
        return {
            "compile_ok": False,
            "reason": f"nvcc_rc_{proc.returncode}",
            "stderr_snippet": combined.strip()[:500],
            "compile_s": compile_s,
        }

    has_spill = bool(SPILL_RE.search(combined))
    has_warn = bool(WARNING_RE.search(combined))
    if enforce_zero_spill and has_spill:
        return {
            "compile_ok": False,
            "reason": "local_memory_spill",
            "stderr_snippet": combined.strip()[:500],
            "compile_s": compile_s,
        }
    if enforce_zero_spill and has_warn:
        return {
            "compile_ok": False,
            "reason": "compiler_warning",
            "stderr_snippet": combined.strip()[:500],
            "compile_s": compile_s,
        }

    if enforce_zero_spill:
        ok_call, call_cnt, call_err = check_cuobjdump_call_rel(obj_path)
        if not ok_call:
            return {
                "compile_ok": False,
                "reason": f"abi_call_rel_{call_cnt}" if call_cnt > 0 else "cuobjdump_failed",
                "stderr_snippet": call_err[:400],
                "compile_s": time.perf_counter() - t0,
            }

    obj_sha = sha256_file(obj_path)
    base_obj_dir = REPO_ROOT / "build" / "models" / "qwen4"
    link_objs = [
        str(obj_path if name == spec.obj_name else (base_obj_dir / name))
        for name in ENGINE_OBJ_NAMES
    ]
    link_cmd = [str(NVCC_BIN), *ARCH_FLAG, *link_objs, "-o", str(bin_path), *NVCC_LINK_FLAGS]
    try:
        lproc = subprocess.run(
            link_cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return {
            "compile_ok": False,
            "reason": "link_timeout",
            "compile_s": time.perf_counter() - t0,
        }
    if lproc.returncode != 0 or not bin_path.exists():
        return {
            "compile_ok": False,
            "reason": f"link_rc_{lproc.returncode}",
            "stderr_snippet": (lproc.stderr or lproc.stdout)[:500],
            "compile_s": time.perf_counter() - t0,
        }

    return {
        "compile_ok": True,
        "reason": "ok",
        "has_spill": has_spill,
        "has_warn": has_warn,
        "obj_path": obj_path,
        "bin_path": bin_path,
        "obj_sha256": obj_sha,
        "compile_s": time.perf_counter() - t0,
    }


def run_engine_benchmark(
    bin_path: pathlib.Path,
    spec: TargetSpec,
    bench_reps: int | None = None,
    gpu_timeout: int = 180,
) -> dict[str, Any]:
    """Run qwen4_engine strictly under exclusive flock(/tmp/qwen4_gpu.lock)."""
    prompt_file = ensure_prompt_file(spec)
    reps = bench_reps if bench_reps is not None else spec.search_bench_reps

    with tempfile.NamedTemporaryFile(
        prefix="ciq_spark_bjson_", suffix=".json", delete=False
    ) as tf:
        json_path = pathlib.Path(tf.name)

    cmd = [
        str(bin_path),
        "--model",
        str(DEFAULT_MODEL),
        "--ple-fp8-file",
        str(DEFAULT_PLE),
        "--kv-nvfp4",
        "--indexer-fp8",
        "--gdn-state-bf16",
        "--token-ids-file",
        str(prompt_file),
        "--max-tokens",
        str(spec.max_tokens),
        "--greedy",
        "--bench-reps",
        str(reps),
        "--bench-json",
        str(json_path),
    ]
    if spec.batch_size > 1:
        cmd.extend(["--batch", str(spec.batch_size)])
    if spec.use_dflash2:
        cmd.extend(
            [
                "--dflash2",
                str(DEFAULT_DFLASH2),
                "--dflash2-adaptive",
                "--dflash2-nvfp4",
            ]
        )
    if spec.extra_engine_args:
        cmd.extend(spec.extra_engine_args)

    t_wait = time.perf_counter()
    try:
        GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with GPU_LOCK_PATH.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            t_gpu = time.perf_counter()
            wait_s = t_gpu - t_wait
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=gpu_timeout,
                )
            finally:
                gpu_s = time.perf_counter() - t_gpu
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

        if proc.returncode != 0 or not json_path.exists():
            return {
                "run_ok": False,
                "reason": f"engine_rc_{proc.returncode}",
                "stderr_snippet": (proc.stderr or proc.stdout)[:500],
                "wait_s": wait_s,
                "gpu_s": gpu_s,
            }

        metrics = json.loads(json_path.read_text())
        if spec.metric_key not in metrics:
            return {
                "run_ok": False,
                "reason": f"missing_metric_{spec.metric_key}",
                "metrics": metrics,
                "wait_s": wait_s,
                "gpu_s": gpu_s,
            }

        val = float(metrics[spec.metric_key])
        if not np.isfinite(val) or val <= 0.0:
            return {
                "run_ok": False,
                "reason": "non_finite_metric",
                "metrics": metrics,
                "wait_s": wait_s,
                "gpu_s": gpu_s,
            }

        return {
            "run_ok": True,
            "reason": "ok",
            "score": val,
            "metrics": metrics,
            "wait_s": wait_s,
            "gpu_s": gpu_s,
        }
    except subprocess.TimeoutExpired:
        return {
            "run_ok": False,
            "reason": "gpu_timeout",
            "wait_s": 0.0,
            "gpu_s": float(gpu_timeout),
        }
    except Exception as exc:
        return {
            "run_ok": False,
            "reason": f"exception_{type(exc).__name__}",
            "stderr_snippet": str(exc)[:400],
            "wait_s": 0.0,
            "gpu_s": 0.0,
        }
    finally:
        try:
            json_path.unlink(missing_ok=True)
        except OSError:
            pass


def check_token_parity(metrics: dict[str, Any], ref_tokens: dict[str, Any]) -> bool:
    if ref_tokens.get("batch_generated_token_ids") is not None:
        return metrics.get("batch_generated_token_ids") == ref_tokens["batch_generated_token_ids"]
    return metrics.get("generated_token_ids") == ref_tokens.get("generated_token_ids")


def append_jsonl(path: pathlib.Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True) + "\n"
    with path.open("a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(line)
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class SparklesTargetObjective:
    """Picklable CompileIQ objective callable for a single Sparkles TU target."""

    def __init__(
        self,
        target_name: str,
        ref_tokens: dict[str, Any],
        eval_log_path: str | None = None,
        enforce_zero_spill: bool = True,
        bench_reps: int | None = None,
        compile_timeout: int = 90,
    ) -> None:
        self.target_name = target_name
        self.ref_tokens = ref_tokens
        self.eval_log_path = eval_log_path
        self.enforce_zero_spill = enforce_zero_spill
        self.bench_reps = bench_reps
        self.compile_timeout = compile_timeout

    def __call__(self, config: Any) -> float:
        spec = TARGETS[self.target_name]
        work_dir = pathlib.Path(
            tempfile.mkdtemp(prefix=f"ciq_spark_eval_{self.target_name}_")
        )
        t_start = time.perf_counter()
        acf_sha = "baseline"
        try:
            acf_path: pathlib.Path | None = None
            is_baseline = (config is None) or (isinstance(config, dict) and len(config) == 0)
            if not is_baseline:
                if not isinstance(config, str):
                    self._log(acf_sha, "invalid_config_type", INVALID_SCORE, 0.0, 0.0, "")
                    return INVALID_SCORE
                acf_path = work_dir / "candidate.acf"
                save_compiler_config(str(acf_path), config)
                acf_sha = sha256_file(acf_path)[:16]

            comp = compile_and_link_tu(
                spec=spec,
                acf_path=acf_path,
                work_dir=work_dir,
                enforce_zero_spill=self.enforce_zero_spill,
                compile_timeout=self.compile_timeout,
            )
            if not comp["compile_ok"]:
                self._log(
                    acf_sha,
                    comp["reason"],
                    INVALID_SCORE,
                    comp.get("compile_s", 0.0),
                    0.0,
                    "",
                )
                return INVALID_SCORE

            run = run_engine_benchmark(
                bin_path=comp["bin_path"],
                spec=spec,
                bench_reps=self.bench_reps,
            )
            if not run["run_ok"]:
                self._log(
                    acf_sha,
                    run["reason"],
                    INVALID_SCORE,
                    comp["compile_s"],
                    run.get("gpu_s", 0.0),
                    comp["obj_sha256"][:16],
                )
                return INVALID_SCORE

            if self.ref_tokens and not check_token_parity(run["metrics"], self.ref_tokens):
                self._log(
                    acf_sha,
                    "token_parity_mismatch",
                    INVALID_SCORE,
                    comp["compile_s"],
                    run["gpu_s"],
                    comp["obj_sha256"][:16],
                )
                return INVALID_SCORE

            score = float(run["score"])
            self._log(
                acf_sha,
                "ok",
                score,
                comp["compile_s"],
                run["gpu_s"],
                comp["obj_sha256"][:16],
                extra={
                    "wait_s": round(run.get("wait_s", 0.0), 3),
                    "total_s": round(time.perf_counter() - t_start, 3),
                    "prefill_ms": run["metrics"].get("prefill_ms"),
                    "decode_tok_s": run["metrics"].get("decode_tok_s"),
                    "dflash2_avg_draft_ms": run["metrics"].get("dflash2_avg_draft_ms"),
                },
            )
            return score
        except Exception as exc:
            self._log(
                acf_sha,
                f"unhandled_{type(exc).__name__}",
                INVALID_SCORE,
                time.perf_counter() - t_start,
                0.0,
                "",
            )
            return INVALID_SCORE
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _log(
        self,
        acf_sha: str,
        status: str,
        score: Any,
        compile_s: float,
        gpu_s: float,
        obj_sha: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self.eval_log_path:
            return
        rec: dict[str, Any] = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            "pid": os.getpid(),
            "target": self.target_name,
            "acf_sha": acf_sha,
            "obj_sha": obj_sha,
            "status": status,
            "score": None if score == INVALID_SCORE else score,
            "compile_s": round(compile_s, 3),
            "gpu_s": round(gpu_s, 3),
        }
        if extra:
            rec.update(extra)
        append_jsonl(pathlib.Path(self.eval_log_path), rec)


def measure_reference_baseline(
    spec: TargetSpec,
    bench_reps: int | None = None,
) -> dict[str, Any]:
    """Build a fresh no-ACF -O3 baseline and capture reference score + exact token IDs."""
    ensure_baseline_objects()
    work_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"ciq_spark_base_{spec.name}_"))
    try:
        comp = compile_and_link_tu(spec, acf_path=None, work_dir=work_dir, enforce_zero_spill=True)
        if not comp["compile_ok"]:
            raise RuntimeError(f"Baseline compile failed for {spec.name}: {comp}")
        run = run_engine_benchmark(comp["bin_path"], spec, bench_reps=bench_reps)
        if not run["run_ok"]:
            raise RuntimeError(f"Baseline GPU run failed for {spec.name}: {run}")
        return {
            "score": run["score"],
            "obj_sha256": comp["obj_sha256"],
            "metrics": run["metrics"],
            "ref_tokens": {
                "generated_token_ids": run["metrics"].get("generated_token_ids"),
                "batch_generated_token_ids": run["metrics"].get("batch_generated_token_ids"),
            },
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def ensure_debug_pack(debug_dir: pathlib.Path = DEFAULT_DEBUG_DIR) -> tuple[pathlib.Path, pathlib.Path]:
    o0 = debug_dir / "ptxas_opt0.acf"
    o3 = debug_dir / "ptxas_opt3.acf"
    if o0.exists() and o3.exists():
        return o0, o3
    debug_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "gh",
            "release",
            "download",
            "booster-packs-2026.11.10",
            "-R",
            "NVIDIA/CompileIQ",
            "-p",
            "booster-pack-debug.zip",
            "-p",
            "SHA256SUMS.txt",
            "-D",
            str(debug_dir),
            "--clobber",
        ],
        check=True,
    )
    subprocess.run(
        ["bash", "-lc", f"cd {debug_dir} && grep booster-pack-debug.zip SHA256SUMS.txt | sha256sum -c - && unzip -o -j booster-pack-debug.zip"],
        check=True,
    )
    return o0, o3


def run_canary(target_names: list[str], out_json: pathlib.Path | None = None) -> dict[str, Any]:
    """Mandatory Debug-pack O0/O3 ACF-injection canary on the exact objective harness."""
    ensure_baseline_objects()
    o0_path, o3_path = ensure_debug_pack()
    o0_hex = load_compiler_config(str(o0_path))
    o3_hex = load_compiler_config(str(o3_path))
    results: dict[str, Any] = {}

    for tname in target_names:
        spec = TARGETS[tname]
        print(f"\n=== Canary [{tname}] ({spec.tu_relpath}, metric={spec.metric_key}) ===")
        base_ref = measure_reference_baseline(spec)
        ref_tokens = base_ref["ref_tokens"]

        canary_log = str((out_json.parent if out_json else DEFAULT_DEBUG_DIR) / f"{tname}_canary_eval.jsonl")
        obj_o3 = SparklesTargetObjective(tname, ref_tokens=ref_tokens, eval_log_path=canary_log, enforce_zero_spill=True)
        # O0 intentionally disables PTXAS register optimization and FMA contraction (causing spills
        # and occasional FP32 rounding-tie flips), so relax spill/parity strictly for the O0 timing
        # regression proof while keeping strict zero-spill + exact-parity on O3 and all searches.
        obj_o0 = SparklesTargetObjective(tname, ref_tokens={}, eval_log_path=canary_log, enforce_zero_spill=False)

        score_base = obj_o3(BASELINE_CONFIG)
        score_o0 = obj_o0(o0_hex)
        score_o3 = obj_o3(o3_hex)

        # Also verify distinct object hashes between baseline, O0, and O3.
        hashes: dict[str, str] = {"baseline": base_ref["obj_sha256"][:16]}
        for label, acf in [("o0", o0_path), ("o3", o3_path)]:
            wd = pathlib.Path(tempfile.mkdtemp(prefix=f"ciq_spark_chash_{tname}_"))
            try:
                c = compile_and_link_tu(spec, acf_path=acf, work_dir=wd, enforce_zero_spill=(label == "o3"))
                hashes[label] = c.get("obj_sha256", "compile_fail")[:16]
                hashes[f"{label}_spills"] = str(c.get("has_spill", False))
            finally:
                shutil.rmtree(wd, ignore_errors=True)

        valid_base = isinstance(score_base, (int, float))
        valid_o0 = isinstance(score_o0, (int, float))
        valid_o3 = isinstance(score_o3, (int, float))
        o0_ratio = (score_o0 / score_base) if (valid_base and valid_o0) else float("nan")
        o3_diff = (abs(score_o3 - score_base) / score_base) if (valid_base and valid_o3) else float("nan")
        passed = bool(
            valid_base
            and valid_o0
            and valid_o3
            and o0_ratio > 1.05
            and o3_diff < 0.05
            and hashes["o0"] != hashes["baseline"]
        )
        rec = {
            "target": tname,
            "tu": spec.tu_relpath,
            "metric": spec.metric_key,
            "baseline": score_base,
            "o0": score_o0,
            "o3": score_o3,
            "o0_ratio": o0_ratio,
            "o3_rel_diff": o3_diff,
            "hashes": hashes,
            "passed": passed,
        }
        results[tname] = rec
        fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
        print(
            f"  baseline={fmt(score_base)}  O0={fmt(score_o0)} ({o0_ratio:.3f}x)  "
            f"O3={fmt(score_o3)} (diff={o3_diff*100:.2f}%)  hashes={hashes}  PASS={passed}"
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2) + "\n")
    return results


def validate_speedup(
    baseline_ms: np.ndarray,
    optimized_ms: np.ndarray,
    alpha: float = 0.05,
    min_cohens_d: float = 0.2,
    max_spread_ratio: float = 1.25,
) -> dict[str, Any]:
    """Welch's t-test, Cohen's d, and 3 false-positive checks per compileiq-validate-result."""
    b = np.asarray(baseline_ms, dtype=np.float64)
    o = np.asarray(optimized_ms, dtype=np.float64)
    t_stat, p_val = stats.ttest_ind(b, o, equal_var=False)
    b_mean, b_std = float(b.mean()), float(b.std(ddof=1))
    o_mean, o_std = float(o.mean()), float(o.std(ddof=1))
    pooled = float(np.sqrt((b_std**2 + o_std**2) / 2.0))
    d = (b_mean - o_mean) / pooled if pooled > 0.0 else 0.0

    b_p5, b_p50, b_p95 = [float(x) for x in np.percentile(b, [5, 50, 95])]
    o_p5, o_p50, o_p95 = [float(x) for x in np.percentile(o, [5, 50, 95])]
    b_spread = b_p95 - b_p5
    o_spread = o_p95 - o_p5
    spread_ratio = (o_spread / b_spread) if b_spread > 0 else (1.0 if o_spread == 0 else float("inf"))

    lucky_min = bool(o.min() < b.min() and o_mean >= b_mean)
    higher_variance = bool(b_spread > 0 and spread_ratio > max_spread_ratio)
    mean_improved = bool(o_mean < b_mean)
    significant = bool(
        np.isfinite(p_val)
        and p_val < alpha
        and mean_improved
        and d > min_cohens_d
        and not higher_variance
    )

    reasons: list[str] = []
    if not mean_improved:
        reasons.append("no_mean_improvement")
    if lucky_min:
        reasons.append("lucky_min")
    if higher_variance:
        reasons.append(f"higher_variance_{spread_ratio:.2f}x")
    if not (np.isfinite(p_val) and p_val < alpha):
        reasons.append(f"p>={alpha:.4g}")
    if d <= min_cohens_d:
        reasons.append(f"d<={min_cohens_d}")

    return {
        "n_baseline": int(len(b)),
        "n_optimized": int(len(o)),
        "speedup_mean": b_mean / o_mean if o_mean > 0 else 0.0,
        "speedup_median": b_p50 / o_p50 if o_p50 > 0 else 0.0,
        "pct_gain_mean": ((b_mean - o_mean) / b_mean * 100.0) if b_mean > 0 else 0.0,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "alpha": float(alpha),
        "cohens_d": float(d),
        "spread_ratio": float(spread_ratio),
        "lucky_min": lucky_min,
        "higher_variance": higher_variance,
        "significant": significant,
        "decision": "KEPT" if significant else ("REJECTED:" + ",".join(reasons)),
        "baseline": {
            "mean": b_mean,
            "std": b_std,
            "min": float(b.min()),
            "p5": b_p5,
            "p50": b_p50,
            "p95": b_p95,
            "spread": b_spread,
        },
        "optimized": {
            "mean": o_mean,
            "std": o_std,
            "min": float(o.min()),
            "p5": o_p5,
            "p50": o_p50,
            "p95": o_p95,
            "spread": o_spread,
        },
    }


def run_search(
    target_name: str,
    generations: int,
    pool_size: int,
    num_workers: int,
    task_timeout: int,
    out_dir: pathlib.Path,
    skip_canary: bool = False,
    variant_override: str | None = None,
    max_evals: int = 0,
    compile_timeout: int = 90,
) -> dict[str, Any]:
    spec = TARGETS[target_name]
    ss_variant = variant_override or spec.ss_variant
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_baseline_objects()

    if not skip_canary:
        canary = run_canary([target_name], out_json=out_dir / f"{target_name}_canary.json")
        if not canary[target_name]["passed"]:
            raise RuntimeError(f"Canary FAILED for {target_name}: {canary[target_name]}")

    print(f"\n=== Establishing fresh -O3 reference baseline for {target_name} ===")
    base_ref = measure_reference_baseline(spec)
    (out_dir / f"{target_name}_baseline.json").write_text(json.dumps(base_ref, indent=2) + "\n")
    print(
        f"  Baseline {spec.metric_key} = {base_ref['score']:.4f}  "
        f"obj_sha={base_ref['obj_sha256'][:16]}"
    )

    eval_log_path = str(out_dir / f"{target_name}_eval_log.jsonl")
    results_csv = out_dir / f"{target_name}_results.csv"
    log_path = out_dir / f"{target_name}_compileiq.log"

    objective = SparklesTargetObjective(
        target_name=target_name,
        ref_tokens=base_ref["ref_tokens"],
        eval_log_path=eval_log_path,
        enforce_zero_spill=True,
        compile_timeout=compile_timeout,
    )
    ss = PtxasSearchSpace(version=spec.ss_version, variant=ss_variant)
    cfg = SearchConfiguration(
        problem_type=ProblemType.MIN,
        generations=generations,
        pool_size=pool_size,
        normalize=False,
    )

    tuner = Search(
        objective_function=objective,
        search_space=ss,
        search_config=cfg,
        worker_type=IsoMultiProcessWorker,
        tracker_config=LoguruTrackerConfig(sink=str(log_path), level="INFO"),
        dump_results=results_csv,
        disable_progress_bar=True,
        exit_on_failure=False,
        debug=False,
    )
    # Shape check before launching full search (compileiq-author-objective).
    sample = tuner.sample(1)[0]
    assert isinstance(sample, str) and len(sample) > 0, f"Bad sample shape: {type(sample)}"
    print(
        f"=== Starting CompileIQ search [{target_name}] "
        f"(version={spec.ss_version}, variant={ss_variant}, gens={generations}, pool={pool_size}, "
        f"workers={num_workers}, timeout={task_timeout}s, max_evals={max_evals}, compile_timeout={compile_timeout}s) ==="
    )

    t0 = time.perf_counter()
    stopped_reason = "completed"
    if max_evals > 0:
        total_evaluated = 0
        if tuner.cache_folder is None or not tuner.cache_folder.exists():
            tuner._do_init_folders()
        tuner._tracker.search_starts(
            search_space_resolution_metadata=tuner._search_space_resolution_metadata
        )
        try:
            while (
                not tuner._backend_impl.is_complete
                and tuner._backend_impl.current_generation < generations
                and total_evaluated < max_evals
            ):
                candidates = tuner.ask()
                if not candidates:
                    break
                gen = tuner._backend_impl.current_generation
                tuner.current_generation = gen
                tuner._tracker.generation_starts(gen)
                scores = tuner._evaluate_candidate_batch(
                    candidates,
                    num_workers=num_workers,
                    task_timeout=task_timeout,
                    worker_kwargs={},
                )
                tuner.tell(scores)
                tuner._tracker.generation_ends(gen)
                total_evaluated += len(candidates)
                print(
                    f"  [{target_name}:{ss_variant}] gen={gen} batch={len(candidates)} "
                    f"total_evals={total_evaluated}/{max_evals}",
                    flush=True,
                )
            if total_evaluated >= max_evals and not tuner._backend_impl.is_complete:
                stopped_reason = f"max_evals_cap_{total_evaluated}"
        finally:
            tuner._tracker.search_ends()
            tuner.current_generation = 0
            tuner._backend_impl.close()
            tuner._clean_files()
        df = tuner._result.get_results()
    else:
        try:
            res = tuner.start(num_workers=num_workers, task_timeout=task_timeout)
            df = res.get_results()
        except RuntimeError as exc:
            if "max_refill_batches_per_generation" in str(exc):
                stopped_reason = str(exc)
                print(f"[search:{target_name}] Stopped cleanly at refill cap: {exc}")
                df = pd.read_csv(results_csv) if results_csv.exists() else pd.DataFrame(columns=["generation", "score_1", "params"])
            else:
                raise
    elapsed_s = time.perf_counter() - t0
    del tuner

    scores = pd.to_numeric(df["score_1"], errors="coerce") if "score_1" in df.columns else pd.Series(dtype=float)
    valid = df.assign(score_1=scores)[scores.notna() & (scores < 1e10)] if len(df) > 0 else df
    best = None
    if len(valid) > 0:
        row = valid.nsmallest(1, "score_1").iloc[0]
        best = {
            "score_1": float(row["score_1"]),
            "generation": int(row["generation"]),
            "params_hex_len": len(str(row["params"])),
            "pct_vs_baseline": (base_ref["score"] - float(row["score_1"])) / base_ref["score"] * 100.0,
        }

    summary = {
        "target": target_name,
        "tu": spec.tu_relpath,
        "ss_version": spec.ss_version,
        "variant": ss_variant,
        "metric": spec.metric_key,
        "baseline_score": base_ref["score"],
        "stopped_reason": stopped_reason,
        "total_rows": int(len(df)),
        "valid_rows": int(len(valid)),
        "invalid_rows": int(len(df) - len(valid)),
        "elapsed_s": round(elapsed_s, 2),
        "best": best,
        "results_csv": str(results_csv),
        "eval_log": eval_log_path,
    }
    (out_dir / f"{target_name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== Search [{target_name}] complete in {elapsed_s:.1f}s ===")
    print(json.dumps(summary, indent=2))
    return summary


def run_interleaved_validation(
    target_name: str,
    acf_path: pathlib.Path,
    trials: int,
    warmup: int,
    alpha: float,
    bench_reps: int = 2,
    validation_log: pathlib.Path | None = None,
    candidate_label: str = "",
) -> dict[str, Any]:
    """Alternating/interleaved A/B validation on freshly compiled binaries under GPU lock.

    Compiles fresh no-ACF baseline and fresh candidate binaries in isolated temp dirs
    (verifying 0 spills, 0 warnings, 0 CALL.REL, distinct .o SHA256), then runs `warmup`
    warmup runs followed by `trials` alternating pairs (base, cand) / (cand, base) to
    cancel thermal/DVFS drift while enforcing 100% bit-for-bit token-ID parity.
    """
    spec = TARGETS[target_name]
    ensure_baseline_objects()
    acf_sha = sha256_file(acf_path)

    work_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"ciq_spark_val_{target_name}_"))
    try:
        base_dir = work_dir / "base"
        cand_dir = work_dir / "cand"
        base_dir.mkdir()
        cand_dir.mkdir()

        base_comp = compile_and_link_tu(spec, acf_path=None, work_dir=base_dir, enforce_zero_spill=True)
        cand_comp = compile_and_link_tu(spec, acf_path=acf_path, work_dir=cand_dir, enforce_zero_spill=True)
        if not base_comp["compile_ok"]:
            raise RuntimeError(f"Baseline compile failed: {base_comp}")
        if not cand_comp["compile_ok"]:
            return {
                "target": target_name,
                "candidate": candidate_label or acf_path.name,
                "acf_sha256": acf_sha,
                "decision": f"REJECTED:compile_{cand_comp['reason']}",
                "significant": False,
            }

        print(
            f"\n=== Validating [{target_name}] {candidate_label or acf_path.name} "
            f"(N={trials}, warmup={warmup}, alpha={alpha:.4f}, reps={bench_reps}) ==="
        )
        print(
            f"  base_obj={base_comp['obj_sha256'][:16]}  cand_obj={cand_comp['obj_sha256'][:16]}  "
            f"acf_sha={acf_sha[:16]}"
        )

        ref_tokens: dict[str, Any] | None = None
        for w in range(warmup):
            rb = run_engine_benchmark(base_comp["bin_path"], spec, bench_reps=bench_reps)
            rc = run_engine_benchmark(cand_comp["bin_path"], spec, bench_reps=bench_reps)
            if not rb["run_ok"] or not rc["run_ok"]:
                raise RuntimeError(f"Warmup {w} failed: base={rb}, cand={rc}")
            if ref_tokens is None:
                ref_tokens = {
                    "generated_token_ids": rb["metrics"].get("generated_token_ids"),
                    "batch_generated_token_ids": rb["metrics"].get("batch_generated_token_ids"),
                }
            if not check_token_parity(rc["metrics"], ref_tokens):
                return {
                    "target": target_name,
                    "candidate": candidate_label or acf_path.name,
                    "acf_sha256": acf_sha,
                    "decision": "REJECTED:token_parity_mismatch",
                    "significant": False,
                }

        base_scores: list[float] = []
        cand_scores: list[float] = []
        for i in range(trials):
            # Alternate order (AB, BA, AB, BA...) to cancel monotonic thermal drift.
            order = ("base", "cand") if (i % 2 == 0) else ("cand", "base")
            pair: dict[str, dict[str, Any]] = {}
            for arm in order:
                bpath = base_comp["bin_path"] if arm == "base" else cand_comp["bin_path"]
                r = run_engine_benchmark(bpath, spec, bench_reps=bench_reps)
                if not r["run_ok"]:
                    raise RuntimeError(f"Trial {i} arm={arm} failed: {r}")
                if ref_tokens is None:
                    ref_tokens = {
                        "generated_token_ids": r["metrics"].get("generated_token_ids"),
                        "batch_generated_token_ids": r["metrics"].get("batch_generated_token_ids"),
                    }
                if not check_token_parity(r["metrics"], ref_tokens):
                    return {
                        "target": target_name,
                        "candidate": candidate_label or acf_path.name,
                        "acf_sha256": acf_sha,
                        "decision": f"REJECTED:token_parity_mismatch_trial_{i}",
                        "significant": False,
                    }
                pair[arm] = r
            base_scores.append(float(pair["base"]["score"]))
            cand_scores.append(float(pair["cand"]["score"]))
            if (i + 1) % 10 == 0 or (i + 1) == trials:
                b_arr = np.array(base_scores)
                c_arr = np.array(cand_scores)
                pct = (b_arr.mean() - c_arr.mean()) / b_arr.mean() * 100.0
                print(
                    f"  trial {i+1:3d}/{trials}: base={b_arr.mean():.4f}+-{b_arr.std(ddof=1) if i>0 else 0:.4f}  "
                    f"cand={c_arr.mean():.4f}+-{c_arr.std(ddof=1) if i>0 else 0:.4f}  gain={pct:+.3f}%",
                    flush=True,
                )

        v = validate_speedup(np.array(base_scores), np.array(cand_scores), alpha=alpha)
        v.update(
            {
                "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                "target": target_name,
                "tu": spec.tu_relpath,
                "metric": spec.metric_key,
                "candidate": candidate_label or acf_path.name,
                "acf_path": str(acf_path),
                "acf_sha256": acf_sha,
                "base_obj_sha256": base_comp["obj_sha256"],
                "cand_obj_sha256": cand_comp["obj_sha256"],
                "parity": "exact_100pct",
                "base_samples": base_scores,
                "cand_samples": cand_scores,
            }
        )

        if validation_log is not None:
            _append_validation_csv(validation_log, v)

        print(
            f"  RESULT [{target_name}] {v['candidate']}: gain={v['pct_gain_mean']:+.3f}%  "
            f"p={v['p_value']:.5g} (alpha={alpha:.4g})  d={v['cohens_d']:.3f}  "
            f"spread_ratio={v['spread_ratio']:.2f}x  decision={v['decision']}"
        )
        return v
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _append_validation_csv(csv_path: pathlib.Path, v: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "timestamp",
        "target",
        "tu",
        "metric",
        "candidate",
        "acf_sha256",
        "n_baseline",
        "n_optimized",
        "base_mean",
        "base_std",
        "base_p5",
        "base_p50",
        "base_p95",
        "cand_mean",
        "cand_std",
        "cand_p5",
        "cand_p50",
        "cand_p95",
        "pct_gain_mean",
        "speedup_mean",
        "t_stat",
        "p_value",
        "alpha",
        "cohens_d",
        "spread_ratio",
        "lucky_min",
        "higher_variance",
        "parity",
        "decision",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow(
            {
                "timestamp": v["timestamp"],
                "target": v["target"],
                "tu": v["tu"],
                "metric": v["metric"],
                "candidate": v["candidate"],
                "acf_sha256": v["acf_sha256"],
                "n_baseline": v["n_baseline"],
                "n_optimized": v["n_optimized"],
                "base_mean": f"{v['baseline']['mean']:.6f}",
                "base_std": f"{v['baseline']['std']:.6f}",
                "base_p5": f"{v['baseline']['p5']:.6f}",
                "base_p50": f"{v['baseline']['p50']:.6f}",
                "base_p95": f"{v['baseline']['p95']:.6f}",
                "cand_mean": f"{v['optimized']['mean']:.6f}",
                "cand_std": f"{v['optimized']['std']:.6f}",
                "cand_p5": f"{v['optimized']['p5']:.6f}",
                "cand_p50": f"{v['optimized']['p50']:.6f}",
                "cand_p95": f"{v['optimized']['p95']:.6f}",
                "pct_gain_mean": f"{v['pct_gain_mean']:.4f}",
                "speedup_mean": f"{v['speedup_mean']:.6f}",
                "t_stat": f"{v['t_stat']:.4f}",
                "p_value": f"{v['p_value']:.6g}",
                "alpha": f"{v['alpha']:.6g}",
                "cohens_d": f"{v['cohens_d']:.4f}",
                "spread_ratio": f"{v['spread_ratio']:.4f}",
                "lucky_min": v["lucky_min"],
                "higher_variance": v["higher_variance"],
                "parity": v["parity"],
                "decision": v["decision"],
            }
        )


def validate_from_results_csv(
    target_name: str,
    results_csv: pathlib.Path,
    baseline_score: float,
    top_k: int,
    min_gain_pct: float,
    trials: int,
    warmup: int,
    bench_reps: int,
    out_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    res = SearchResult.from_csv(str(results_csv), problem_type="min", clear_duplicates=True)
    df = res.get_results()
    scores = pd.to_numeric(df["score_1"], errors="coerce")
    valid = df.assign(score_1=scores)[scores.notna() & (scores < 1e10)].copy()
    valid["pct_gain"] = (baseline_score - valid["score_1"]) / baseline_score * 100.0

    # Filter to candidates beating baseline by >= min_gain_pct during search.
    cands = valid[valid["pct_gain"] >= min_gain_pct].nsmallest(top_k, "score_1")
    if len(cands) == 0:
        print(
            f"[validate:{target_name}] Zero candidates beat baseline ({baseline_score:.4f}) "
            f"by >= {min_gain_pct:.2f}% during search (valid={len(valid)}/{len(df)})."
        )
        return []

    k_tested = len(cands)
    alpha_bonf = 0.05 / k_tested
    out_dir.mkdir(parents=True, exist_ok=True)
    val_log = out_dir / "validation-log.csv"
    reports: list[dict[str, Any]] = []

    for rank, (_, row) in enumerate(cands.iterrows(), start=1):
        acf_hex = str(row["params"])
        cand_acf = out_dir / f"{target_name}_rank{rank}.acf"
        save_compiler_config(str(cand_acf), acf_hex)
        rep = run_interleaved_validation(
            target_name=target_name,
            acf_path=cand_acf,
            trials=trials,
            warmup=warmup,
            alpha=alpha_bonf,
            bench_reps=bench_reps,
            validation_log=val_log,
            candidate_label=f"{target_name}_rank{rank}_gen{int(row['generation'])}",
        )
        rep["search_score"] = float(row["score_1"])
        rep["search_pct_gain"] = float(row["pct_gain"])
        rep["bonferroni_k"] = k_tested
        reports.append(rep)

    (out_dir / f"{target_name}_validation.json").write_text(json.dumps(reports, indent=2) + "\n")
    return reports


def _smoke_objective(params: dict[str, Any]) -> float:
    if isinstance(params, dict) and not params:
        return 10.0
    x = float(params["x"])
    y = float(params["y"])
    return x * x + y * y


def run_self_test() -> int:
    print("=== CompileIQ Self-Test ===")
    # 1. CUDA 13.3+ check
    nvcc_out = subprocess.check_output([str(NVCC_BIN), "--version"], text=True)
    ptxas_out = subprocess.check_output([str(PTXAS_BIN), "--version"], text=True)
    assert re.search(r"release (13\.[3-9]|1[4-9]\.)", nvcc_out), f"Bad nvcc: {nvcc_out}"
    assert re.search(r"V(13\.[3-9]|1[4-9]\.)", ptxas_out), f"Bad ptxas: {ptxas_out}"
    print("[OK] CUDA toolkit 13.3+:", nvcc_out.splitlines()[-2].strip())

    # 2. Search spaces (CUDA 13.5 matching host ptxas V13.5.37)
    p_def = PtxasSearchSpace(version="13.5", variant="default").retrieve()
    p_att = PtxasSearchSpace(version="13.5", variant="att").retrieve()
    assert p_def.exists() and p_def.stat().st_size > 0
    assert p_att.exists() and p_att.stat().st_size > 0
    print(f"[OK] PtxasSearchSpace default={p_def.name} ({p_def.stat().st_size}B), att={p_att.name} ({p_att.stat().st_size}B)")

    # 3. Welch t-test self-test
    rng = np.random.default_rng(42)
    a = rng.normal(100.0, 2.0, size=200)
    b_same = rng.normal(100.0, 2.0, size=200)
    b_fast = a - 3.0 + rng.normal(0.0, 0.2, size=200)
    b_noisy = np.concatenate([rng.normal(95.0, 1.0, 100), rng.normal(105.0, 1.0, 100)])
    r_same = validate_speedup(a, b_same)
    r_fast = validate_speedup(a, b_fast)
    r_noisy = validate_speedup(a, b_noisy)
    assert not r_same["significant"], f"Identical dist marked significant: {r_same}"
    assert r_fast["significant"], f"Shifted dist not marked significant: {r_fast}"
    assert not r_noisy["significant"] and r_noisy["higher_variance"], f"Higher-variance trap missed: {r_noisy}"
    print(
        f"[OK] Welch t-test gate: same(sig={r_same['significant']}, p={r_same['p_value']:.3f}), "
        f"fast(sig={r_fast['significant']}, p={r_fast['p_value']:.2e}, d={r_fast['cohens_d']:.2f}), "
        f"noisy(higher_var={r_noisy['higher_variance']})"
    )

    # 4. 2-generation smoke Search()
    import compileiq.search_spaces.base as ss

    tmp_csv = pathlib.Path(tempfile.mkdtemp(prefix="ciq_spark_smoke_")) / "smoke.csv"
    try:
        tuner = Search(
            objective_function=_smoke_objective,
            search_space={"x": ss.range(-5, 5, 1), "y": ss.range(-5, 5, 1)},
            search_config=SearchConfiguration(problem_type=ProblemType.MIN, generations=2, pool_size=6),
            worker_type=MultiProcessWorker,
            tracker_config=DisabledTrackerConfig(),
            dump_results=tmp_csv,
            disable_progress_bar=True,
        )
        res = tuner.start(num_workers=2, task_timeout=30)
        best = res.get_best_result()
        del tuner
        assert "score_1" in best or "score" in best, f"Unexpected best dict: {best}"
        assert tmp_csv.exists() and tmp_csv.stat().st_size > 0
        print(f"[OK] Smoke Search() best={best}")
    finally:
        shutil.rmtree(tmp_csv.parent, ignore_errors=True)

    print("=== ALL SELF-TESTS PASSED ===")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Sparkles sm_121a CompileIQ search & validation tool")
    ap.add_argument("--self-test", action="store_true", help="Run CompileIQ + Welch self-tests")
    ap.add_argument("--canary-only", action="store_true", help="Run O0/O3 Debug-pack canary")
    ap.add_argument("--search", action="store_true", help="Run native sm_121a CompileIQ search")
    ap.add_argument("--validate", action="store_true", help="Validate top-K candidates from results CSV")
    ap.add_argument("--validate-acf", type=pathlib.Path, default=None, help="Validate a single .acf file")
    ap.add_argument("--target", default="moe", help=f"Target name ({', '.join(TARGETS.keys())}, or 'all' for canary)")
    ap.add_argument("--generations", type=int, default=6, help="Search generations (default: 6)")
    ap.add_argument("--pool-size", type=int, default=8, help="Search pool_size > 5 (default: 8)")
    ap.add_argument("--num-workers", type=int, default=2, help="CPU compile workers <= 4 (default: 2)")
    ap.add_argument("--task-timeout", type=int, default=240, help="Per-eval timeout seconds (default: 240)")
    ap.add_argument("--variant", default=None, help="Override PtxasSearchSpace variant (default|att)")
    ap.add_argument("--max-evals", type=int, default=0, help="Hard cap on total evaluations (0=unlimited)")
    ap.add_argument("--compile-timeout", type=int, default=90, help="Per-eval nvcc compile timeout seconds (default: 90)")
    ap.add_argument("--skip-canary", action="store_true", help="Skip pre-search canary if already verified")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/ciq_spark_runs"))
    ap.add_argument("--results-csv", type=pathlib.Path, default=None)
    ap.add_argument("--baseline-score", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-gain-pct", type=float, default=0.5)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--bench-reps", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    if args.num_workers > 4:
        raise ValueError("--num-workers must be <= 4 to avoid starving sibling tracks")

    if args.self_test:
        return run_self_test()

    if args.canary_only:
        targets = ["moe", "qsa", "dflash2"] if args.target == "all" else [args.target]
        res = run_canary(targets, out_json=args.out_dir / "canary_results.json")
        return 0 if all(v["passed"] for v in res.values()) else 1

    if args.search:
        run_search(
            target_name=args.target,
            generations=args.generations,
            pool_size=args.pool_size,
            num_workers=args.num_workers,
            task_timeout=args.task_timeout,
            out_dir=args.out_dir,
            skip_canary=args.skip_canary,
            variant_override=args.variant,
            max_evals=args.max_evals,
            compile_timeout=args.compile_timeout,
        )
        return 0

    if args.validate:
        if args.results_csv is None:
            raise ValueError("--results-csv is required with --validate")
        base_score = args.baseline_score
        if base_score is None:
            base_json = args.results_csv.parent / f"{args.target}_baseline.json"
            if base_json.exists():
                base_score = float(json.loads(base_json.read_text())["score"])
            else:
                base_score = measure_reference_baseline(TARGETS[args.target])["score"]
        validate_from_results_csv(
            target_name=args.target,
            results_csv=args.results_csv,
            baseline_score=base_score,
            top_k=args.top_k,
            min_gain_pct=args.min_gain_pct,
            trials=args.trials,
            warmup=args.warmup,
            bench_reps=args.bench_reps,
            out_dir=args.out_dir,
        )
        return 0

    if args.validate_acf is not None:
        run_interleaved_validation(
            target_name=args.target,
            acf_path=args.validate_acf,
            trials=args.trials,
            warmup=args.warmup,
            alpha=args.alpha,
            bench_reps=args.bench_reps,
            validation_log=args.out_dir / "validation-log.csv",
        )
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
