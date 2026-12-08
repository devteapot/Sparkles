#!/usr/bin/env python3
"""Native sm_121a CompileIQ PtxasSearchSpace search & Welch t-test validator for Inkling-2-Mini.

Supports:
  --self-test      Verify CUDA 13.3+, PtxasSearchSpace(13.5), Welch t-test gate, and smoke Search().
  --canary-only    Run mandatory Debug-pack O0/O3 ACF-injection canary on Inkling2 target TU(s).
  --search         Run native sm_121a PtxasSearchSpace search on an Inkling2 target TU.
  --validate       Run alternating AB/BA Welch t-test + Cohen's d validation on top-K search candidates.
  --validate-acf   Run alternating AB/BA Welch t-test + Cohen's d validation on a specific .acf file.

GPU & CPU Hygiene:
  - CPU nvcc/ptxas compilation, cuobjdump -res-usage STACK:0 LOCAL:0 screening, cuobjdump --dump-sass
    ABI CALL.REL checks, and linking run under `nice -n 19 ionice -c 3` and NEVER acquire a GPU lock.
  - Every GB10 GPU execution runs wrapped with BOTH `/tmp/sparkles_gpu_ctl.py acquire --track inkling2`
    AND `timeout --kill-after=10 <secs>`.
  - Per-eval scratch artifacts live in unique `/tmp/ciq_ink2_*` directories cleaned up in finally blocks.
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

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
CUDA_HOME = pathlib.Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-13.5"))
NVCC_BIN = CUDA_HOME / "bin" / "nvcc"
PTXAS_BIN = CUDA_HOME / "bin" / "ptxas"
CUOBJDUMP_BIN = CUDA_HOME / "bin" / "cuobjdump"
NVDISASM_DIR = pathlib.Path("/usr/local/cuda-13.0/bin")
GPU_CTL_BIN = pathlib.Path(os.environ.get("SPARKLES_GPU_CTL", "/tmp/sparkles_gpu_ctl.py"))
GPU_THREAD_ID = os.environ.get("SPARKLES_GPU_THREAD", "ink2-compileiq")

DEFAULT_MODEL_DIR = pathlib.Path(
    os.environ.get("INKLING2_MODEL_DIR", str(REPO_ROOT / "models" / "Inkling-2-Mini"))
)
DEFAULT_PROMPTS_JSON = REPO_ROOT / "bench" / "inkling2" / "prompts.json"
DEFAULT_DEBUG_DIR = pathlib.Path("/tmp/ciq_ink2_debug")
DEFAULT_PROMPTS_DIR = pathlib.Path("/tmp/ciq_ink2_prompts")

NICE_PREFIX = ["nice", "-n", "19", "ionice", "-c", "3"]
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
    "-Isrc/models/inkling2",
]
NVCC_LINK_FLAGS = [
    f"-L{CUDA_HOME}/lib64",
    "-Xlinker",
    f"-rpath,{CUDA_HOME}/compat:{CUDA_HOME}/lib64",
    "-lcublasLt",
    "-lcublas",
    "-lpthread",
]

INK2_ENGINE_OBJ_NAMES = [
    "inkling2_engine.o",
    "dspark.o",
    "kernels_core.o",
    "kernels_moe.o",
    "kernels_dense_quant.o",
    "inkling2_tokenizer.o",
    "main.o",
]

SPILL_RE = re.compile(
    r"(local memory|lmem|stack frame|spill\s+stores|spill\s+loads|ptxas\s+error|ptxas\s+fatal)",
    re.IGNORECASE,
)
WARNING_RE = re.compile(r"\bwarning\b\s*:", re.IGNORECASE)
RES_SPILL_RE = re.compile(r"\b(?:STACK|LOCAL):([1-9]\d*)\b")


# Standalone MoE microbenchmark harness compiled once and linked against candidate kernels_moe.o.
# Measures exact isolated M=8 verify MoE latency + M=1 decode MoE latency (NVFP4 + MXFP8) and
# outputs deterministic FNV-1a bit checksums of the output tensors for exact numerical parity.
MOE_MICROBENCH_SRC = r'''
#include "inkling2_config.h"
#include "inkling2_kernels.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <random>
#include <vector>

using namespace sparkles::ink2;

static uint64_t fnv1a_bytes(const void* data, size_t nbytes) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

template <typename Fn>
static double median_ms(cudaStream_t s, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaStreamSynchronize(s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<float> times;
    times.reserve((size_t)iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(e0, s);
        fn();
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        times.push_back(ms);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    std::sort(times.begin(), times.end());
    return (double)times[times.size() / 2];
}

int main(int argc, char** argv) {
    int warmup = 8;
    int iters = 35;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
    }
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) return 1;

    const uint32_t maxM = 8u;
    __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out_nv = nullptr, *d_out_mx = nullptr;
    int32_t* d_top_idx = nullptr;
    float* d_top_w = nullptr;
    cudaMalloc(&d_x, (size_t)maxM * INK2_H * sizeof(__nv_bfloat16));
    cudaMalloc(&d_act, (size_t)maxM * INK2_TOP_K * INK2_I * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out_nv, (size_t)maxM * INK2_H * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out_mx, (size_t)maxM * INK2_H * sizeof(__nv_bfloat16));
    cudaMalloc(&d_top_idx, (size_t)maxM * INK2_TOP_K * sizeof(int32_t));
    cudaMalloc(&d_top_w, (size_t)maxM * INK2_TOP_K * sizeof(float));

    std::mt19937 rng(20261207u);
    std::vector<uint16_t> h_x((size_t)maxM * INK2_H);
    for (size_t i = 0; i < h_x.size(); ++i) {
        float v = ((float)(rng() % 2001) - 1000.0f) * 0.001f;
        uint32_t b = 0;
        memcpy(&b, &v, 4);
        h_x[i] = (uint16_t)(b >> 16);
    }
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice);

    std::vector<int32_t> h_idx((size_t)maxM * INK2_TOP_K);
    std::vector<float> h_w((size_t)maxM * INK2_TOP_K);
    for (uint32_t m = 0; m < maxM; ++m) {
        std::vector<int> perm(INK2_N_EXP);
        for (uint32_t e = 0; e < INK2_N_EXP; ++e) perm[e] = (int)e;
        std::shuffle(perm.begin(), perm.end(), rng);
        float sum = 0.0f;
        for (uint32_t k = 0; k < INK2_TOP_K; ++k) {
            h_idx[m * INK2_TOP_K + k] = perm[k];
            float w = 0.05f + 0.02f * (float)(k + 1u);
            h_w[m * INK2_TOP_K + k] = w;
            sum += w;
        }
        for (uint32_t k = 0; k < INK2_TOP_K; ++k) h_w[m * INK2_TOP_K + k] /= sum;
    }
    cudaMemcpy(d_top_idx, h_idx.data(), h_idx.size() * 4u, cudaMemcpyHostToDevice);
    cudaMemcpy(d_top_w, h_w.data(), h_w.size() * 4u, cudaMemcpyHostToDevice);

    // Deterministic NVFP4 & MXFP8 weights
    const size_t nw13_b = (size_t)INK2_N_EXP * INK2_W13_ROWS * (INK2_H / 2u);
    const size_t nw13_s = (size_t)INK2_N_EXP * INK2_W13_ROWS * (INK2_H / 16u);
    const size_t nw2_b  = (size_t)INK2_N_EXP * INK2_H * (INK2_I / 2u);
    const size_t nw2_s  = (size_t)INK2_N_EXP * INK2_H * (INK2_I / 16u);
    uint8_t *d_w13 = nullptr, *d_w13_sc = nullptr, *d_w2 = nullptr, *d_w2_sc = nullptr;
    float *d_w13_f = nullptr, *d_w2_f = nullptr;
    cudaMalloc(&d_w13, nw13_b); cudaMalloc(&d_w13_sc, nw13_s); cudaMalloc(&d_w13_f, INK2_N_EXP * 4u);
    cudaMalloc(&d_w2, nw2_b);   cudaMalloc(&d_w2_sc, nw2_s);   cudaMalloc(&d_w2_f, INK2_N_EXP * 4u);
    cudaMemset(d_w13, 0x25, nw13_b);
    cudaMemset(d_w13_sc, 0x38, nw13_s);
    cudaMemset(d_w2, 0x31, nw2_b);
    cudaMemset(d_w2_sc, 0x38, nw2_s);
    std::vector<float> h_f(INK2_N_EXP, 0.25f);
    cudaMemcpy(d_w13_f, h_f.data(), INK2_N_EXP * 4u, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2_f, h_f.data(), INK2_N_EXP * 4u, cudaMemcpyHostToDevice);

    const size_t mw13_b = (size_t)INK2_N_EXP * INK2_W13_ROWS * INK2_H;
    const size_t mw13_s = (size_t)INK2_N_EXP * INK2_W13_ROWS * (INK2_H / 32u);
    const size_t mw2_b  = (size_t)INK2_N_EXP * INK2_H * INK2_I;
    const size_t mw2_s  = (size_t)INK2_N_EXP * INK2_H * (INK2_I / 32u);
    uint8_t *d_mw13 = nullptr, *d_mw13_sc = nullptr, *d_mw2 = nullptr, *d_mw2_sc = nullptr;
    cudaMalloc(&d_mw13, mw13_b); cudaMalloc(&d_mw13_sc, mw13_s);
    cudaMalloc(&d_mw2, mw2_b);   cudaMalloc(&d_mw2_sc, mw2_s);
    cudaMemset(d_mw13, 0x34, mw13_b);
    cudaMemset(d_mw13_sc, 0x7d, mw13_s);
    cudaMemset(d_mw2, 0x32, mw2_b);
    cudaMemset(d_mw2_sc, 0x7d, mw2_s);

    // Measure M=8 verify (weighted 20 NVFP4 layers + 4 MXFP8 layers -> exact Inkling-2-Mini 24-layer mix)
    double m8_nv = median_ms(s, warmup, iters, [&] {
        launch_moe_nvfp4(d_x, d_top_idx, d_top_w, d_w13, d_w13_sc, d_w13_f, d_w2, d_w2_sc, d_w2_f, d_act, d_out_nv, 8u, s);
    });
    double m8_mx = median_ms(s, warmup, iters, [&] {
        launch_moe_mxfp8(d_x, d_top_idx, d_top_w, d_mw13, d_mw13_sc, d_mw2, d_mw2_sc, d_act, d_out_mx, 8u, s);
    });
    std::vector<uint16_t> h_o8_nv(8u * INK2_H), h_o8_mx(8u * INK2_H);
    cudaMemcpy(h_o8_nv.data(), d_out_nv, h_o8_nv.size() * 2u, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_o8_mx.data(), d_out_mx, h_o8_mx.size() * 2u, cudaMemcpyDeviceToHost);

    // Measure M=1 decode
    double m1_nv = median_ms(s, warmup, iters, [&] {
        launch_moe_nvfp4(d_x, d_top_idx, d_top_w, d_w13, d_w13_sc, d_w13_f, d_w2, d_w2_sc, d_w2_f, d_act, d_out_nv, 1u, s);
    });
    double m1_mx = median_ms(s, warmup, iters, [&] {
        launch_moe_mxfp8(d_x, d_top_idx, d_top_w, d_mw13, d_mw13_sc, d_mw2, d_mw2_sc, d_act, d_out_mx, 1u, s);
    });
    std::vector<uint16_t> h_o1_nv(INK2_H), h_o1_mx(INK2_H);
    cudaMemcpy(h_o1_nv.data(), d_out_nv, h_o1_nv.size() * 2u, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_o1_mx.data(), d_out_mx, h_o1_mx.size() * 2u, cudaMemcpyDeviceToHost);

    // 48-layer Inkling-2-Mini MoE mix: 40 NVFP4 layers + 8 MXFP8 layers (wait: layers 20..23 = 4 MXFP8, 44 NVFP4)
    const double m8_layer_mix = 44.0 * m8_nv + 4.0 * m8_mx;
    const double m1_layer_mix = 44.0 * m1_nv + 4.0 * m1_mx;
    const uint64_t h8_nv = fnv1a_bytes(h_o8_nv.data(), h_o8_nv.size() * 2u);
    const uint64_t h8_mx = fnv1a_bytes(h_o8_mx.data(), h_o8_mx.size() * 2u);
    const uint64_t h1_nv = fnv1a_bytes(h_o1_nv.data(), h_o1_nv.size() * 2u);
    const uint64_t h1_mx = fnv1a_bytes(h_o1_mx.data(), h_o1_mx.size() * 2u);

    printf("{\"m8_nvfp4_ms\": %.6f, \"m8_mxfp8_ms\": %.6f, \"m8_48l_ms\": %.6f, "
           "\"m1_nvfp4_ms\": %.6f, \"m1_mxfp8_ms\": %.6f, \"m1_48l_ms\": %.6f, "
           "\"hash_m8_nv\": \"%016llx\", \"hash_m8_mx\": \"%016llx\", "
           "\"hash_m1_nv\": \"%016llx\", \"hash_m1_mx\": \"%016llx\"}\n",
           m8_nv, m8_mx, m8_layer_mix,
           m1_nv, m1_mx, m1_layer_mix,
           (unsigned long long)h8_nv, (unsigned long long)h8_mx,
           (unsigned long long)h1_nv, (unsigned long long)h1_mx);
    return 0;
}
'''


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
    engine_extra_args: tuple[str, ...]
    use_moe_microbench: bool = False
    est_mem_gib: int = 24


TARGETS: dict[str, TargetSpec] = {
    "moe": TargetSpec(
        name="moe",
        tu_relpath="src/models/inkling2/kernels_moe.cu",
        obj_name="kernels_moe.o",
        ss_version="13.5",
        ss_variant="default",
        prompt_id="code_cuda",
        metric_key="verify_ms",
        max_tokens=64,
        engine_extra_args=("--dense-int8", "--kv-fp8", "--dspark-nvfp4", "--no-suffix", "--greedy"),
        use_moe_microbench=True,
        est_mem_gib=24,
    ),
    "moe_m1": TargetSpec(
        name="moe_m1",
        tu_relpath="src/models/inkling2/kernels_moe.cu",
        obj_name="kernels_moe.o",
        ss_version="13.5",
        ss_variant="default",
        prompt_id="code_cuda",
        metric_key="decode_ms",
        max_tokens=32,
        engine_extra_args=("--dense-int8", "--kv-fp8", "--no-suffix", "--greedy"),
        use_moe_microbench=True,
        est_mem_gib=24,
    ),
    "dense_quant": TargetSpec(
        name="dense_quant",
        tu_relpath="src/models/inkling2/kernels_dense_quant.cu",
        obj_name="kernels_dense_quant.o",
        ss_version="13.5",
        ss_variant="default",
        prompt_id="code_cuda",
        metric_key="verify_ms",
        max_tokens=64,
        engine_extra_args=("--dense-int8", "--kv-fp8", "--dspark-nvfp4", "--no-suffix", "--greedy"),
        use_moe_microbench=False,
        est_mem_gib=24,
    ),
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_prompt_file(prompt_id: str) -> pathlib.Path:
    DEFAULT_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEFAULT_PROMPTS_DIR / f"{prompt_id}.txt"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    data = json.loads(DEFAULT_PROMPTS_JSON.read_text())
    by_id: dict[str, list[int]] = {}
    for item in data.get("standard_prompts", []) + data.get("long_context_prompts", []):
        by_id[item["id"]] = item["token_ids"]
    if prompt_id not in by_id:
        raise KeyError(f"Prompt id {prompt_id!r} not found in {DEFAULT_PROMPTS_JSON}")
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(" ".join(map(str, by_id[prompt_id])) + "\n")
    tmp.replace(out_path)
    return out_path


def ensure_baseline_objects() -> None:
    obj_dir = REPO_ROOT / "build" / "models" / "inkling2"
    missing = [name for name in INK2_ENGINE_OBJ_NAMES if not (obj_dir / name).exists()]
    if missing:
        print(f"[build] Missing baseline objects {missing}; building build/inkling2_engine (CPU nice/ionice)")
        subprocess.run(
            [*NICE_PREFIX, "make", "-j4", "build/inkling2_engine"],
            cwd=REPO_ROOT,
            check=True,
        )


def ensure_moe_microbench_obj() -> pathlib.Path:
    """Compile the fixed MoE microbench driver .o once (CPU-only, cached under /tmp/ciq_ink2_debug)."""
    DEFAULT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.sha256(MOE_MICROBENCH_SRC.encode()).hexdigest()[:12]
    obj_path = DEFAULT_DEBUG_DIR / f"moe_microbench_{src_hash}.o"
    if obj_path.exists() and obj_path.stat().st_size > 0:
        return obj_path
    src_path = DEFAULT_DEBUG_DIR / f"moe_microbench_{src_hash}.cu"
    tmp_obj = DEFAULT_DEBUG_DIR / f"moe_microbench_{src_hash}_{os.getpid()}.o"
    src_path.write_text(MOE_MICROBENCH_SRC)
    cmd = [
        *NICE_PREFIX,
        str(NVCC_BIN),
        *ARCH_FLAG,
        "-O3",
        "-std=c++17",
        "-Isrc",
        f"-I{CUDA_HOME}/include",
        "-Isrc/core",
        "-Isrc/models/inkling2",
        "-c",
        str(src_path),
        "-o",
        str(tmp_obj),
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    tmp_obj.replace(obj_path)
    return obj_path


def check_cuobjdump_res_and_call_rel(obj_path: pathlib.Path) -> tuple[bool, dict[str, Any]]:
    """Run cuobjdump -res-usage (STACK:0 LOCAL:0) and --dump-sass (0 ABI CALL.REL) on obj_path."""
    env = os.environ.copy()
    path_parts = [str(CUDA_HOME / "bin")]
    if NVDISASM_DIR.exists():
        path_parts.append(str(NVDISASM_DIR))
    path_parts.append(env.get("PATH", ""))
    env["PATH"] = ":".join(path_parts)

    res_proc = subprocess.run(
        [*NICE_PREFIX, str(CUOBJDUMP_BIN), "-res-usage", str(obj_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res_proc.returncode != 0:
        return False, {"reason": "cuobjdump_res_failed", "err": (res_proc.stderr or res_proc.stdout)[:300]}
    spill_hits = RES_SPILL_RE.findall(res_proc.stdout)
    if spill_hits:
        return False, {
            "reason": f"cuobjdump_spill_nonzero_{len(spill_hits)}",
            "spill_count": len(spill_hits),
        }

    sass_proc = subprocess.run(
        [*NICE_PREFIX, str(CUOBJDUMP_BIN), "--dump-sass", str(obj_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if sass_proc.returncode != 0:
        return False, {"reason": "cuobjdump_sass_failed", "err": (sass_proc.stderr or sass_proc.stdout)[:300]}
    calls = len(re.findall(r"\bCALL\.REL(?!\.NOINC)\b", sass_proc.stdout))
    if calls != 0:
        return False, {"reason": f"abi_call_rel_{calls}", "call_rel": calls}
    return True, {"reason": "ok", "spill_count": 0, "call_rel": 0}


def compile_and_link_tu(
    spec: TargetSpec,
    acf_path: pathlib.Path | None,
    work_dir: pathlib.Path,
    enforce_zero_spill: bool = True,
    compile_timeout: int = 90,
) -> dict[str, Any]:
    """CPU-only compile of target TU into unique temp .o + link fresh inkling2_engine (+ microbench).

    Runs strictly under nice -n 19 ionice -c 3 and NEVER acquires a GPU lock.
    """
    t0 = time.perf_counter()
    obj_path = work_dir / spec.obj_name
    bin_path = work_dir / "inkling2_engine"
    micro_bin_path = work_dir / "moe_microbench"

    cmd = [*NICE_PREFIX, str(NVCC_BIN), *NVCC_COMPILE_FLAGS]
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
        ok_dump, dump_info = check_cuobjdump_res_and_call_rel(obj_path)
        if not ok_dump:
            return {
                "compile_ok": False,
                "reason": dump_info["reason"],
                "stderr_snippet": dump_info.get("err", ""),
                "compile_s": time.perf_counter() - t0,
            }

    obj_sha = sha256_file(obj_path)
    base_obj_dir = REPO_ROOT / "build" / "models" / "inkling2"
    link_objs = [
        str(obj_path if name == spec.obj_name else (base_obj_dir / name))
        for name in INK2_ENGINE_OBJ_NAMES
    ]
    link_cmd = [*NICE_PREFIX, str(NVCC_BIN), *ARCH_FLAG, *link_objs, "-o", str(bin_path), *NVCC_LINK_FLAGS]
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

    linked_micro: pathlib.Path | None = None
    if spec.use_moe_microbench:
        micro_obj = ensure_moe_microbench_obj()
        mlink_cmd = [
            *NICE_PREFIX,
            str(NVCC_BIN),
            *ARCH_FLAG,
            str(micro_obj),
            str(obj_path),
            "-o",
            str(micro_bin_path),
            *NVCC_LINK_FLAGS,
        ]
        mproc = subprocess.run(mlink_cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
        if mproc.returncode == 0 and micro_bin_path.exists():
            linked_micro = micro_bin_path

    return {
        "compile_ok": True,
        "reason": "ok",
        "has_spill": has_spill,
        "has_warn": has_warn,
        "obj_path": obj_path,
        "bin_path": bin_path,
        "micro_bin_path": linked_micro,
        "obj_sha256": obj_sha,
        "compile_s": time.perf_counter() - t0,
    }


def _wrap_gpu_cmd(
    inner_cmd: list[str],
    purpose: str,
    est_min: int,
    mem_gib: int,
    timeout_s: int,
) -> list[str]:
    return [
        "python3",
        str(GPU_CTL_BIN),
        "acquire",
        "--track",
        "inkling2",
        "--thread",
        GPU_THREAD_ID,
        "--purpose",
        purpose,
        "--est-min",
        str(est_min),
        "--mem-gib",
        str(mem_gib),
        "--",
        "timeout",
        "--kill-after=10",
        str(timeout_s),
        *inner_cmd,
    ]


def parse_engine_stdout(stdout: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if key == "generated_token_ids":
            out[key] = [int(tok) for tok in val.split() if tok]
        elif key in {
            "load_s",
            "gpu_gb",
            "prefill_ms",
            "decode_ms",
            "avg_accepted_per_cycle",
            "draft_ms",
            "verify_ms",
        }:
            try:
                out[key] = float(val)
            except ValueError:
                pass
        elif key in {"prefill_tokens", "decode_tokens", "spec_cycles", "spec_drafted", "spec_accepted"}:
            try:
                out[key] = int(val)
            except ValueError:
                pass
    return out


def run_engine_benchmark(
    bin_path: pathlib.Path,
    spec: TargetSpec,
    micro_bin_path: pathlib.Path | None = None,
    purpose: str = "compileiq inkling2 eval",
    gpu_timeout: int = 120,
    micro_iters: int = 35,
) -> dict[str, Any]:
    """Run inkling2_engine (+ optional MoE M=8/M=1 microbench) under sparkles_gpu_ctl + timeout."""
    prompt_file = ensure_prompt_file(spec.prompt_id)
    with tempfile.NamedTemporaryFile(prefix="ciq_ink2_bjson_", suffix=".json", delete=False) as tf:
        json_path = pathlib.Path(tf.name)

    engine_cmd = [
        str(bin_path),
        "--model",
        str(DEFAULT_MODEL_DIR),
        "--token-ids-file",
        str(prompt_file),
        "--max-tokens",
        str(spec.max_tokens),
        *spec.engine_extra_args,
        "--bench-json",
        str(json_path),
    ]
    # Run engine + optional fast microbench inside ONE single GPU lease to minimize lease churn.
    if micro_bin_path is not None and micro_bin_path.exists():
        micro_json = json_path.with_suffix(".micro.json")
        shell_cmd = (
            f"{' '.join(engine_cmd)} && "
            f"{micro_bin_path} --warmup 6 --iters {micro_iters} > {micro_json}"
        )
        wrapped = _wrap_gpu_cmd(
            ["bash", "-lc", shell_cmd],
            purpose=purpose,
            est_min=2,
            mem_gib=spec.est_mem_gib,
            timeout_s=gpu_timeout,
        )
    else:
        micro_json = None
        wrapped = _wrap_gpu_cmd(
            engine_cmd,
            purpose=purpose,
            est_min=2,
            mem_gib=spec.est_mem_gib,
            timeout_s=gpu_timeout,
        )

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            wrapped,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=gpu_timeout + 60,
        )
        gpu_s = time.perf_counter() - t0
        if proc.returncode != 0 or not json_path.exists():
            return {
                "run_ok": False,
                "reason": f"engine_rc_{proc.returncode}",
                "stderr_snippet": (proc.stderr or proc.stdout)[-500:],
                "gpu_s": gpu_s,
            }
        metrics = json.loads(json_path.read_text())
        stdout_parsed = parse_engine_stdout(proc.stdout)
        if "generated_token_ids" in stdout_parsed:
            metrics["generated_token_ids"] = stdout_parsed["generated_token_ids"]
        if micro_json is not None and micro_json.exists():
            micro_txt = micro_json.read_text().strip()
            if micro_txt:
                metrics["moe_micro"] = json.loads(micro_txt)
        if spec.metric_key not in metrics:
            return {
                "run_ok": False,
                "reason": f"missing_metric_{spec.metric_key}",
                "metrics": metrics,
                "gpu_s": gpu_s,
            }
        val = float(metrics[spec.metric_key])
        if not np.isfinite(val) or val <= 0.0:
            return {
                "run_ok": False,
                "reason": "non_finite_metric",
                "metrics": metrics,
                "gpu_s": gpu_s,
            }
        return {
            "run_ok": True,
            "reason": "ok",
            "score": val,
            "metrics": metrics,
            "gpu_s": gpu_s,
        }
    except subprocess.TimeoutExpired:
        return {"run_ok": False, "reason": "gpu_timeout", "gpu_s": float(gpu_timeout)}
    except Exception as exc:
        return {
            "run_ok": False,
            "reason": f"exception_{type(exc).__name__}",
            "stderr_snippet": str(exc)[:400],
            "gpu_s": time.perf_counter() - t0,
        }
    finally:
        json_path.unlink(missing_ok=True)
        if micro_json is not None:
            micro_json.unlink(missing_ok=True)


def run_microbench_only(
    micro_bin_path: pathlib.Path,
    purpose: str = "compileiq inkling2 moe microbench",
    warmup: int = 10,
    iters: int = 45,
    gpu_timeout: int = 60,
) -> dict[str, Any]:
    wrapped = _wrap_gpu_cmd(
        [str(micro_bin_path), "--warmup", str(warmup), "--iters", str(iters)],
        purpose=purpose,
        est_min=1,
        mem_gib=4,
        timeout_s=gpu_timeout,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(wrapped, cwd=REPO_ROOT, capture_output=True, text=True, timeout=gpu_timeout + 60)
    gpu_s = time.perf_counter() - t0
    if proc.returncode != 0:
        return {"run_ok": False, "reason": f"micro_rc_{proc.returncode}", "stderr": (proc.stderr or proc.stdout)[-400:]}
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        return {"run_ok": False, "reason": "micro_no_json", "stderr": proc.stdout[-400:]}
    data = json.loads(lines[-1])
    return {"run_ok": True, "moe_micro": data, "gpu_s": gpu_s}


def check_parity(metrics: dict[str, Any], ref: dict[str, Any]) -> tuple[bool, str]:
    if ref.get("generated_token_ids") is not None:
        if metrics.get("generated_token_ids") != ref["generated_token_ids"]:
            return False, "token_parity_mismatch"
    ref_micro = ref.get("moe_micro")
    cand_micro = metrics.get("moe_micro")
    if ref_micro and cand_micro:
        for k in ("hash_m8_nv", "hash_m8_mx", "hash_m1_nv", "hash_m1_mx"):
            if ref_micro.get(k) != cand_micro.get(k):
                return False, f"micro_hash_mismatch_{k}"
    return True, "ok"


def append_jsonl(path: pathlib.Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True) + "\n"
    with path.open("a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(line)
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class Inkling2TargetObjective:
    """Picklable CompileIQ objective callable for an Inkling2 CUDA translation unit."""

    def __init__(
        self,
        target_name: str,
        ref_parity: dict[str, Any],
        eval_log_path: str | None = None,
        enforce_zero_spill: bool = True,
        compile_timeout: int = 90,
        score_mode: str = "engine",
    ) -> None:
        self.target_name = target_name
        self.ref_parity = ref_parity
        self.eval_log_path = eval_log_path
        self.enforce_zero_spill = enforce_zero_spill
        self.compile_timeout = compile_timeout
        self.score_mode = score_mode

    def __call__(self, config: Any) -> float:
        spec = TARGETS[self.target_name]
        work_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"ciq_ink2_eval_{self.target_name}_"))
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
                self._log(acf_sha, comp["reason"], INVALID_SCORE, comp.get("compile_s", 0.0), 0.0, "")
                return INVALID_SCORE

            run = run_engine_benchmark(
                bin_path=comp["bin_path"],
                spec=spec,
                micro_bin_path=comp.get("micro_bin_path"),
                purpose=f"ciq {self.target_name} {acf_sha[:8]}",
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

            if self.ref_parity:
                ok_par, par_reason = check_parity(run["metrics"], self.ref_parity)
                if not ok_par:
                    self._log(
                        acf_sha,
                        par_reason,
                        INVALID_SCORE,
                        comp["compile_s"],
                        run["gpu_s"],
                        comp["obj_sha256"][:16],
                    )
                    return INVALID_SCORE

            if self.score_mode == "micro_m8" and "moe_micro" in run["metrics"]:
                score = float(run["metrics"]["moe_micro"]["m8_48l_ms"])
            else:
                score = float(run["score"])

            extra: dict[str, Any] = {
                "total_s": round(time.perf_counter() - t_start, 3),
                "verify_ms": run["metrics"].get("verify_ms"),
                "draft_ms": run["metrics"].get("draft_ms"),
                "decode_ms": run["metrics"].get("decode_ms"),
            }
            if "moe_micro" in run["metrics"]:
                mm = run["metrics"]["moe_micro"]
                extra["m8_nvfp4_ms"] = mm.get("m8_nvfp4_ms")
                extra["m8_mxfp8_ms"] = mm.get("m8_mxfp8_ms")
                extra["m8_48l_ms"] = mm.get("m8_48l_ms")
                extra["m1_nvfp4_ms"] = mm.get("m1_nvfp4_ms")
                extra["m1_mxfp8_ms"] = mm.get("m1_mxfp8_ms")
                extra["m1_48l_ms"] = mm.get("m1_48l_ms")

            self._log(acf_sha, "ok", score, comp["compile_s"], run["gpu_s"], comp["obj_sha256"][:16], extra=extra)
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


def measure_reference_baseline(spec: TargetSpec) -> dict[str, Any]:
    ensure_baseline_objects()
    work_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"ciq_ink2_base_{spec.name}_"))
    try:
        comp = compile_and_link_tu(spec, acf_path=None, work_dir=work_dir, enforce_zero_spill=True)
        if not comp["compile_ok"]:
            raise RuntimeError(f"Baseline compile failed for {spec.name}: {comp}")
        run = run_engine_benchmark(
            comp["bin_path"],
            spec,
            micro_bin_path=comp.get("micro_bin_path"),
            purpose=f"ciq baseline {spec.name}",
        )
        if not run["run_ok"]:
            raise RuntimeError(f"Baseline GPU run failed for {spec.name}: {run}")
        return {
            "score": run["score"],
            "obj_sha256": comp["obj_sha256"],
            "metrics": run["metrics"],
            "ref_parity": {
                "generated_token_ids": run["metrics"].get("generated_token_ids"),
                "moe_micro": run["metrics"].get("moe_micro"),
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
        [
            "bash",
            "-lc",
            f"cd {debug_dir} && grep booster-pack-debug.zip SHA256SUMS.txt | sha256sum -c - && unzip -o -j booster-pack-debug.zip",
        ],
        check=True,
    )
    return o0, o3


def run_canary(target_names: list[str], out_json: pathlib.Path | None = None) -> dict[str, Any]:
    """Mandatory Debug-pack O0/O3 ACF-injection canary proving ACF reaches ptxas."""
    ensure_baseline_objects()
    o0_path, o3_path = ensure_debug_pack()
    o0_hex = load_compiler_config(str(o0_path))
    o3_hex = load_compiler_config(str(o3_path))
    results: dict[str, Any] = {}

    for tname in target_names:
        spec = TARGETS[tname]
        print(f"\n=== Canary [{tname}] ({spec.tu_relpath}, metric={spec.metric_key}) ===")
        base_ref = measure_reference_baseline(spec)
        ref_parity = base_ref["ref_parity"]

        canary_log = str((out_json.parent if out_json else DEFAULT_DEBUG_DIR) / f"{tname}_canary_eval.jsonl")
        obj_o3 = Inkling2TargetObjective(tname, ref_parity=ref_parity, eval_log_path=canary_log, enforce_zero_spill=True)
        # O0 intentionally disables PTXAS optimization & FMA contraction (causing spills / FP rounding flips),
        # so relax zero-spill & parity strictly on O0 to prove >1.05x timing regression.
        obj_o0 = Inkling2TargetObjective(tname, ref_parity={}, eval_log_path=canary_log, enforce_zero_spill=False)

        score_base = obj_o3(BASELINE_CONFIG)
        score_o0 = obj_o0(o0_hex)
        score_o3 = obj_o3(o3_hex)

        hashes: dict[str, str] = {"baseline": base_ref["obj_sha256"][:16]}
        for label, acf in [("o0", o0_path), ("o3", o3_path)]:
            wd = pathlib.Path(tempfile.mkdtemp(prefix=f"ciq_ink2_chash_{tname}_"))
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
            "baseline_micro": base_ref["metrics"].get("moe_micro"),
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
    """Welch's t-test, Cohen's d, CV%, and 3 false-positive checks per compileiq-validate-result."""
    b = np.asarray(baseline_ms, dtype=np.float64)
    o = np.asarray(optimized_ms, dtype=np.float64)
    t_stat, p_val = stats.ttest_ind(b, o, equal_var=False)
    b_mean, b_std = float(b.mean()), float(b.std(ddof=1))
    o_mean, o_std = float(o.mean()), float(o.std(ddof=1))
    b_cv = (b_std / b_mean * 100.0) if b_mean > 0 else 0.0
    o_cv = (o_std / o_mean * 100.0) if o_mean > 0 else 0.0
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
            "cv_pct": b_cv,
            "min": float(b.min()),
            "p5": b_p5,
            "p50": b_p50,
            "p95": b_p95,
            "spread": b_spread,
        },
        "optimized": {
            "mean": o_mean,
            "std": o_std,
            "cv_pct": o_cv,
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
    max_evals: int = 48,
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
    print(f"  Baseline {spec.metric_key} = {base_ref['score']:.4f} ms  obj_sha={base_ref['obj_sha256'][:16]}")
    if base_ref["metrics"].get("moe_micro"):
        mm = base_ref["metrics"]["moe_micro"]
        print(
            f"  Baseline MoE micro: M=8 NVFP4={mm['m8_nvfp4_ms']:.4f} ms, MXFP8={mm['m8_mxfp8_ms']:.4f} ms "
            f"(48L={mm['m8_48l_ms']:.3f} ms) | M=1 NVFP4={mm['m1_nvfp4_ms']:.4f} ms, MXFP8={mm['m1_mxfp8_ms']:.4f} ms "
            f"(48L={mm['m1_48l_ms']:.3f} ms)"
        )

    eval_log_path = str(out_dir / f"{target_name}_{ss_variant}_eval_log.jsonl")
    results_csv = out_dir / f"{target_name}_{ss_variant}_results.csv"
    log_path = out_dir / f"{target_name}_{ss_variant}_compileiq.log"

    objective = Inkling2TargetObjective(
        target_name=target_name,
        ref_parity=base_ref["ref_parity"],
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
    sample = tuner.sample(1)[0]
    assert isinstance(sample, str) and len(sample) > 0, f"Unexpected sample shape: {type(sample)}"
    print(
        f"=== Starting CompileIQ search [{target_name}:{ss_variant}] "
        f"(version={spec.ss_version}, gens={generations}, pool={pool_size}, "
        f"workers={num_workers}, max_evals={max_evals}, compile_timeout={compile_timeout}s) ==="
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
                remaining = max_evals - total_evaluated
                if len(candidates) > remaining:
                    candidates = candidates[:remaining]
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
                n_ok = sum(1 for s in scores if isinstance(s, (int, float)) and s < 1e10)
                print(
                    f"  [{target_name}:{ss_variant}] gen={gen} batch={len(candidates)} "
                    f"valid={n_ok} total_evals={total_evaluated}/{max_evals}",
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
                df = (
                    pd.read_csv(results_csv)
                    if results_csv.exists()
                    else pd.DataFrame(columns=["generation", "score_1", "params"])
                )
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

    # Summarize rejection reasons from eval_log
    reason_counts: dict[str, int] = {}
    if pathlib.Path(eval_log_path).exists():
        for line in pathlib.Path(eval_log_path).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            st = r.get("status", "unknown")
            reason_counts[st] = reason_counts.get(st, 0) + 1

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
        "reason_counts": reason_counts,
        "elapsed_s": round(elapsed_s, 2),
        "best": best,
        "results_csv": str(results_csv),
        "eval_log": eval_log_path,
    }
    (out_dir / f"{target_name}_{ss_variant}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== Search [{target_name}:{ss_variant}] complete in {elapsed_s:.1f}s ===")
    print(json.dumps(summary, indent=2))
    return summary


def run_interleaved_validation(
    target_name: str,
    acf_path: pathlib.Path,
    trials: int = 40,
    warmup: int = 3,
    alpha: float = 0.05,
    val_mode: str = "both",
    validation_log: pathlib.Path | None = None,
    candidate_label: str = "",
) -> dict[str, Any]:
    """Alternating AB/BA paired Welch t-test + Cohen's d on freshly compiled binaries."""
    spec = TARGETS[target_name]
    ensure_baseline_objects()
    acf_sha = sha256_file(acf_path)

    work_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"ciq_ink2_val_{target_name}_"))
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
            f"(N={trials} pairs, warmup={warmup}, alpha={alpha:.4f}, mode={val_mode}) ==="
        )
        print(
            f"  base_obj={base_comp['obj_sha256'][:16]}  cand_obj={cand_comp['obj_sha256'][:16]}  "
            f"acf_sha={acf_sha[:16]}"
        )

        # 1. Exact parity + optional end-to-end engine validation
        ref_parity: dict[str, Any] | None = None
        engine_base_scores: list[float] = []
        engine_cand_scores: list[float] = []
        micro_m8_base: list[float] = []
        micro_m8_cand: list[float] = []
        micro_m1_base: list[float] = []
        micro_m1_cand: list[float] = []

        if val_mode in ("engine", "both"):
            for w in range(warmup):
                rb = run_engine_benchmark(
                    base_comp["bin_path"],
                    spec,
                    micro_bin_path=base_comp.get("micro_bin_path"),
                    purpose=f"ciq val warmup base {w}",
                )
                rc = run_engine_benchmark(
                    cand_comp["bin_path"],
                    spec,
                    micro_bin_path=cand_comp.get("micro_bin_path"),
                    purpose=f"ciq val warmup cand {w}",
                )
                if not rb["run_ok"] or not rc["run_ok"]:
                    raise RuntimeError(f"Warmup {w} failed: base={rb}, cand={rc}")
                if ref_parity is None:
                    ref_parity = {
                        "generated_token_ids": rb["metrics"].get("generated_token_ids"),
                        "moe_micro": rb["metrics"].get("moe_micro"),
                    }
                ok_p, p_reason = check_parity(rc["metrics"], ref_parity)
                if not ok_p:
                    return {
                        "target": target_name,
                        "candidate": candidate_label or acf_path.name,
                        "acf_sha256": acf_sha,
                        "decision": f"REJECTED:{p_reason}",
                        "significant": False,
                    }

            for i in range(trials):
                order = ("base", "cand") if (i % 2 == 0) else ("cand", "base")
                pair: dict[str, dict[str, Any]] = {}
                for arm in order:
                    comp_arm = base_comp if arm == "base" else cand_comp
                    r = run_engine_benchmark(
                        comp_arm["bin_path"],
                        spec,
                        micro_bin_path=comp_arm.get("micro_bin_path") if val_mode == "both" else None,
                        purpose=f"ciq val pair {i+1}/{trials} {arm}",
                        micro_iters=25,
                    )
                    if not r["run_ok"]:
                        raise RuntimeError(f"Trial {i} arm={arm} failed: {r}")
                    ok_p, p_reason = check_parity(r["metrics"], ref_parity)
                    if not ok_p:
                        return {
                            "target": target_name,
                            "candidate": candidate_label or acf_path.name,
                            "acf_sha256": acf_sha,
                            "decision": f"REJECTED:{p_reason}_trial_{i}",
                            "significant": False,
                        }
                    pair[arm] = r
                engine_base_scores.append(float(pair["base"]["score"]))
                engine_cand_scores.append(float(pair["cand"]["score"]))
                if val_mode == "both" and "moe_micro" in pair["base"]["metrics"] and "moe_micro" in pair["cand"]["metrics"]:
                    micro_m8_base.append(float(pair["base"]["metrics"]["moe_micro"]["m8_48l_ms"]))
                    micro_m8_cand.append(float(pair["cand"]["metrics"]["moe_micro"]["m8_48l_ms"]))
                    micro_m1_base.append(float(pair["base"]["metrics"]["moe_micro"]["m1_48l_ms"]))
                    micro_m1_cand.append(float(pair["cand"]["metrics"]["moe_micro"]["m1_48l_ms"]))
                if (i + 1) % 10 == 0 or (i + 1) == trials:
                    ba = np.array(engine_base_scores)
                    ca = np.array(engine_cand_scores)
                    pct = (ba.mean() - ca.mean()) / ba.mean() * 100.0
                    print(
                        f"  pair {i+1:3d}/{trials}: base={ba.mean():.4f}+-{ba.std(ddof=1) if i>0 else 0:.4f} ms  "
                        f"cand={ca.mean():.4f}+-{ca.std(ddof=1) if i>0 else 0:.4f} ms  gain={pct:+.3f}%",
                        flush=True,
                    )
            primary_stat = validate_speedup(np.array(engine_base_scores), np.array(engine_cand_scores), alpha=alpha)
        else:
            # Fast isolated microbench mode (still checks 1x full engine token parity first!)
            rb0 = run_engine_benchmark(base_comp["bin_path"], spec, micro_bin_path=base_comp.get("micro_bin_path"), purpose="ciq val parity base")
            rc0 = run_engine_benchmark(cand_comp["bin_path"], spec, micro_bin_path=cand_comp.get("micro_bin_path"), purpose="ciq val parity cand")
            if not rb0["run_ok"] or not rc0["run_ok"]:
                raise RuntimeError(f"Parity check failed: base={rb0}, cand={rc0}")
            ref_parity = {"generated_token_ids": rb0["metrics"].get("generated_token_ids"), "moe_micro": rb0["metrics"].get("moe_micro")}
            ok_p, p_reason = check_parity(rc0["metrics"], ref_parity)
            if not ok_p:
                return {"target": target_name, "candidate": candidate_label or acf_path.name, "acf_sha256": acf_sha, "decision": f"REJECTED:{p_reason}", "significant": False}
            for i in range(trials):
                order = ("base", "cand") if (i % 2 == 0) else ("cand", "base")
                pair_m: dict[str, dict[str, Any]] = {}
                for arm in order:
                    mb = base_comp["micro_bin_path"] if arm == "base" else cand_comp["micro_bin_path"]
                    r = run_microbench_only(mb, purpose=f"ciq micro val {i+1}/{trials} {arm}")
                    if not r["run_ok"]:
                        raise RuntimeError(f"Micro trial {i} arm={arm} failed: {r}")
                    pair_m[arm] = r["moe_micro"]
                micro_m8_base.append(float(pair_m["base"]["m8_48l_ms"]))
                micro_m8_cand.append(float(pair_m["cand"]["m8_48l_ms"]))
                micro_m1_base.append(float(pair_m["base"]["m1_48l_ms"]))
                micro_m1_cand.append(float(pair_m["cand"]["m1_48l_ms"]))
            primary_stat = validate_speedup(np.array(micro_m8_base), np.array(micro_m8_cand), alpha=alpha)

        primary_stat.update(
            {
                "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                "target": target_name,
                "tu": spec.tu_relpath,
                "metric": spec.metric_key if val_mode != "micro" else "m8_48l_ms",
                "candidate": candidate_label or acf_path.name,
                "acf_path": str(acf_path),
                "acf_sha256": acf_sha,
                "base_obj_sha256": base_comp["obj_sha256"],
                "cand_obj_sha256": cand_comp["obj_sha256"],
                "parity": "exact_100pct",
                "spills": 0,
                "call_rel": 0,
            }
        )
        if micro_m8_base and val_mode == "both":
            primary_stat["moe_micro_m8_48l"] = validate_speedup(np.array(micro_m8_base), np.array(micro_m8_cand), alpha=alpha)
        if micro_m1_base:
            primary_stat["moe_micro_m1_48l"] = validate_speedup(np.array(micro_m1_base), np.array(micro_m1_cand), alpha=alpha)

        if validation_log is not None:
            _append_validation_csv(validation_log, primary_stat)

        print(
            f"  RESULT [{target_name}] {primary_stat['candidate']}: gain={primary_stat['pct_gain_mean']:+.3f}%  "
            f"p={primary_stat['p_value']:.5g} (alpha={alpha:.4g})  d={primary_stat['cohens_d']:.3f}  "
            f"base_cv={primary_stat['baseline']['cv_pct']:.2f}%  cand_cv={primary_stat['optimized']['cv_pct']:.2f}%  "
            f"spread_ratio={primary_stat['spread_ratio']:.2f}x  decision={primary_stat['decision']}"
        )
        return primary_stat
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
        "base_cv_pct",
        "cand_mean",
        "cand_std",
        "cand_cv_pct",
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
                "base_cv_pct": f"{v['baseline']['cv_pct']:.4f}",
                "cand_mean": f"{v['optimized']['mean']:.6f}",
                "cand_std": f"{v['optimized']['std']:.6f}",
                "cand_cv_pct": f"{v['optimized']['cv_pct']:.4f}",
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
    val_mode: str,
    out_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    res = SearchResult.from_csv(str(results_csv), problem_type="min", clear_duplicates=True)
    df = res.get_results()
    scores = pd.to_numeric(df["score_1"], errors="coerce")
    valid = df.assign(score_1=scores)[scores.notna() & (scores < 1e10)].copy()
    valid["pct_gain"] = (baseline_score - valid["score_1"]) / baseline_score * 100.0

    cands = valid[valid["pct_gain"] >= min_gain_pct].nsmallest(top_k, "score_1")
    if len(cands) == 0:
        print(
            f"[validate:{target_name}] Zero candidates beat baseline ({baseline_score:.4f}) "
            f"by >= {min_gain_pct:.2f}% (valid={len(valid)}/{len(df)})."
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
            val_mode=val_mode,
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
    print("=== Inkling2 CompileIQ Self-Test ===")
    nvcc_out = subprocess.check_output([str(NVCC_BIN), "--version"], text=True)
    ptxas_out = subprocess.check_output([str(PTXAS_BIN), "--version"], text=True)
    assert re.search(r"release (13\.[3-9]|1[4-9]\.)", nvcc_out), f"Bad nvcc: {nvcc_out}"
    assert re.search(r"V(13\.[3-9]|1[4-9]\.)", ptxas_out), f"Bad ptxas: {ptxas_out}"
    print("[OK] CUDA toolkit 13.3+:", nvcc_out.splitlines()[-2].strip())

    p_def = PtxasSearchSpace(version="13.5", variant="default").retrieve()
    p_att = PtxasSearchSpace(version="13.5", variant="att").retrieve()
    assert p_def.exists() and p_def.stat().st_size > 0
    assert p_att.exists() and p_att.stat().st_size > 0
    print(f"[OK] PtxasSearchSpace(13.5): default={p_def.name} ({p_def.stat().st_size}B), att={p_att.name} ({p_att.stat().st_size}B)")

    rng = np.random.default_rng(42)
    a = rng.normal(44.0, 0.5, size=100)
    b_same = rng.normal(44.0, 0.5, size=100)
    b_fast = a - 1.2 + rng.normal(0.0, 0.1, size=100)
    b_noisy = np.concatenate([rng.normal(42.0, 0.2, 50), rng.normal(46.0, 0.2, 50)])
    assert not validate_speedup(a, b_same)["significant"]
    assert validate_speedup(a, b_fast)["significant"]
    r_noisy = validate_speedup(a, b_noisy)
    assert not r_noisy["significant"] and r_noisy["higher_variance"]
    print("[OK] Welch t-test + Cohen's d + variance-trap gate passed")

    import compileiq.search_spaces.base as ss

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="ciq_ink2_smoke_"))
    try:
        tuner = Search(
            objective_function=_smoke_objective,
            search_space={"x": ss.range(-5, 5, 1), "y": ss.range(-5, 5, 1)},
            search_config=SearchConfiguration(problem_type=ProblemType.MIN, generations=2, pool_size=6),
            worker_type=MultiProcessWorker,
            tracker_config=DisabledTrackerConfig(),
            dump_results=tmp_dir / "smoke.csv",
            disable_progress_bar=True,
        )
        res = tuner.start(num_workers=2, task_timeout=30)
        best = res.get_best_result()
        del tuner
        assert "score_1" in best or "score" in best
        print(f"[OK] Smoke Search() best={best}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("=== ALL SELF-TESTS PASSED ===")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini sm_121a CompileIQ search & Welch validator")
    ap.add_argument("--self-test", action="store_true", help="Run CompileIQ + Welch self-tests")
    ap.add_argument("--canary-only", action="store_true", help="Run Debug-pack O0/O3 ACF-injection canary")
    ap.add_argument("--search", action="store_true", help="Run native sm_121a PtxasSearchSpace search")
    ap.add_argument("--validate", action="store_true", help="Validate top-K candidates from results CSV")
    ap.add_argument("--validate-acf", type=pathlib.Path, default=None, help="Validate a specific .acf file")
    ap.add_argument("--target", default="moe", help=f"Target ({', '.join(TARGETS.keys())}, or 'all' for canary)")
    ap.add_argument("--generations", type=int, default=4, help="Search generations (default: 4)")
    ap.add_argument("--pool-size", type=int, default=24, help="Search pool_size > 5 (default: 24)")
    ap.add_argument("--num-workers", type=int, default=3, help="CPU compile workers <= 4 (default: 3)")
    ap.add_argument("--task-timeout", type=int, default=240, help="Per-eval timeout seconds (default: 240)")
    ap.add_argument("--variant", default=None, help="Override PtxasSearchSpace variant (default|att)")
    ap.add_argument("--max-evals", type=int, default=48, help="Hard cap on total evaluations (default: 48)")
    ap.add_argument("--compile-timeout", type=int, default=90, help="Per-eval nvcc compile timeout seconds")
    ap.add_argument("--skip-canary", action="store_true", help="Skip pre-search canary if already verified")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/ciq_ink2_runs"))
    ap.add_argument("--results-csv", type=pathlib.Path, default=None)
    ap.add_argument("--baseline-score", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-gain-pct", type=float, default=-100.0)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--val-mode", choices=("both", "engine", "micro"), default="both")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    if args.num_workers > 4:
        raise ValueError("--num-workers must be <= 4")

    if args.self_test:
        return run_self_test()

    if args.canary_only:
        targets = ["moe", "dense_quant"] if args.target == "all" else [args.target]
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
            val_mode=args.val_mode,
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
            val_mode=args.val_mode,
            validation_log=args.out_dir / "validation-log.csv",
        )
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
