# Inkling-2-Mini GB10 Autoresearch Protocol

Autonomous optimization loop for single-host inference of `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) on NVIDIA DGX Spark (GB10, `sm_121a`, 119.6 GiB unified LPDDR5X), combining `karpathy/autoresearch` discipline with `inference-optimisation-skill` measurement rigor and clean shared-GPU coordination alongside Qwen4.

---

## 1. Shared GPU Coordination Rules (NON-NEGOTIABLE)
- **NEVER kill, stop, or disturb Qwen4 or other GPU processes.**
- **CPU-only work runs freely in parallel** (`CUDA_VISIBLE_DEVICES=""`, `nice -n 19 ionice -c 3 -j6` builds, CPU unit tests, code edits, math audits).
- **Every GPU run** (HF oracle dump, parity tests, solo A/B bench, `sparkles_server`, `nsys`) MUST acquire the GPU lock cleanly via `/tmp/sparkles_gpu_ctl.py acquire --track inkling2 ...` (when present) or `flock /tmp/qwen4_gpu.lock` coordinated with the GPU Coordinator thread (`mcp:launch:4141aa7d01ff22cbb8b6f3edde83246fbb8014f0817401ad41eb2ed1c43c4bbb`).
- **Unified-RAM Watchdog**: Always stay strictly under `112.0 GiB` total system used memory.

---

## 2. Hard Rules (Mutable vs. Immutable)

**Mutable targets:**
- Everything inside `src/models/inkling2/` (bespoke SM121 CUDA kernels, engine, DSpark drafter, tokenizer, backend adapter, `model.mk`).
- Outside `src/models/inkling2/`: ONLY the 3-line `ENABLE_INKLING2` block in `Makefile` and 4-line registration in `src/core/sparkles_registry.cpp`. ZERO edits to `src/sparkles_scheduler.{h,cpp}`, `src/sparkles_server.cpp`, or `src/models/qwen4/`.
- Always compile with `-gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage` and enforce **0 compiler warnings** and **0 local-memory spills**.

**Immutable ground truth (DO NOT MODIFY during autoresearch):**
- `bench/inkling2/hf_math_audit.md`, `bench/inkling2/THEORY.md`, `bench/inkling2/prompts.json`, `bench/inkling2/oracle_hf.py`, `bench/inkling2/harness.py`, `bench/inkling2/ref_logits/`.
- Never report a speed win without passing quality parity (`KL`, `|ΔNLL|`, `top-1 agree`) + needle gates.

---

## 3. 3-Axis Scorecard & Quality Admission Gates

| Mode / Recipe | Raw `c1` Split-BW+G Roof | Max Forward KL | Max `\|ΔNLL\|` | Min Top-1 Agree | Needle Gate |
|---|---:|---:|---:|---:|---|
| **Native** (BF16 dense/LM + NVFP4/MXFP8 MoE) | `45.70 tok/s` | `≤ 0.0005` | `≤ 0.0005` | `≥ 99.5%` | `100%` (`8K/32K/128K`) |
| **FP8-Dense** (on-load FP8 attn+LM) | `66.62 tok/s` | `≤ 0.0050` | `≤ 0.0050` | `≥ 98.0%` | `100%` (`8K/32K/128K`) |
| **NVFP4-Attn + FP8-LM** | `78.16 tok/s` | `≤ 0.0100` | `≤ 0.0100` | `≥ 97.0%` | `100%` (`8K/32K/128K`) |

**3-Axis Objectives:**
1. **`tok/s`**: `c1` raw decode (`% of GB10 roof`), `c1` DSpark RNN + SuffixIndex speculative decode (crushing vLLM `~50 tok/s`), prefill throughput (`prefill_tok_s`), and load time (`load_s`).
2. **`context scaling`**: Long-context decode + prefill + exact Needle-in-a-Haystack across `8K / 32K / 128K` (pushing to `256K–1M` with FP8/NVFP4 paged KV on the 8 full layers + ring-paged `W=1024` sliding KV).
3. **`concurrent sessions`**: Live `build/sparkles_server --arch inkling2` serving at `c4 / c8 / c16 / c32` (crushing vLLM `~200 tok/s` at `c16`, targeting `300+ tok/s` via 3-Wave Cross-Pass Loop Pipelining) with prefix caching, SSE streaming, tool calling, and `opencode-stress` parity.

---

## 4. Experiment Loop (Interleaved A/B + Simplicity Criterion)

Log every experiment to untracked `results_inkling2.tsv`:
`commit	c1_tok_s	prefill_tok_s	kl_mean	mem_gb	ceiling_pct	status	description`

1. Form ONE concrete hypothesis targeting the highest `(ceiling_gap × likelihood)` lever:
   - Tier 1: `cudaMalloc` native residency (`255` vs `165 GB/s`), vectorized 128-bit NVFP4/MXFP8/BF16 GEMV, fused `BlockAttnRes` + `MessageGate` + `RMSNorm`, full-step CUDA Graph + on-GPU argmax/sampling.
   - Tier 2: Fused MoE `gate+up+SoftcappedSwiGLU` (native interleaved `w13`!) + fused `w2` weighted reduce, fused Q/K/V/R/Gate/Sink input projections, fused `sconv` + L2Clip/RMSNorm + KV write.
   - Tier 3: DSpark RNN (`mtp.safetensors`, `block_size=8`) + 32K pruned draft LM head + CUDA 13.5 Conditional `SWITCH` verify graph + `SuffixIndex` hybrid + lossless stochastic (`T>0`) rejection sampling & EOS-bounded prefix preservation.
   - Tier 4: On-load `FP8-Dense` / `NVFP4-Attn` optional recipes (strictly KL-gated), `cuBLASLt` / native `OMMA.SF` / `QMMA.SF` prefill & batched verify (`C=1024..2048`).
   - Tier 5: Paged FP8/NVFP4 KV for 8 full layers + sliding `W=1024` KV, 128K–1M needle scaling, and **3-Wave Cross-Pass Loop Pipelining** for `c8/c16/c32` serving.
2. Implement, `git commit`, build with `nice -n 19 ionice -c 3 make -j6` (0 warnings, 0 spills).
3. Coordinate GPU slot → run `--mode quality` → run interleaved A/B `--mode bench --compare-control build/inkling2_engine.best`.
4. **Keep** ONLY if `quality_pass == true`, `ab_verdict == PASS` (beats BOTH `ctl_a` and `ctl_b`, no >3% prefill regression), and simplicity holds. Otherwise `git reset --hard HEAD~1`.
5. Escalate to `nsys profile` + `cuobjdump -sass` whenever 3 consecutive experiments plateau.
