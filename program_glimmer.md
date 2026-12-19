# Muse-Glimmer-1.5-30B GB10 autoresearch protocol

Autonomous optimization protocol for single-host inference of `meta-models/Muse-Glimmer-1.5-30B` (`--arch glimmer`, branch `autoresearch/glimmer-gb10`) on NVIDIA DGX Spark (`GB10`, `sm_121a`, 119.63 GiB unified LPDDR5X, 112.0 GiB safe cap).

- **Architecture slug:** `glimmer` (`ENABLE_GLIMMER=1`)
- **Model topology:** 100% Dense 30B text trunk (`52` layers, `H = 6656`, `I = 19968`, `32:2` GQA `D = 128`, `3:1` SWA-2048 RoPE `theta = 500000` / Full NoPE, attention output gate `sigmoid(gate_proj)`, `4` norms/layer with CenteredRMSNorm `eps = 1e-8`, `qk_scale_factor = 3.87`, `output_multiplier = 0.19611613513818404`, `final_logit_softcapping = 20.0`, `V = 202048` untied) + `1.92B` 50-layer ViT-G/14 perception encoder
- **Canonical precision target:** Official ModelOpt QAD NVFP4 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, `17.4 GB`, `14.914 GB` active/tok) + Hybrid NVFP4 global (`13` layers) / BF16 SWA (`39` layers) KV cache (`3.73 GiB` at `1M`)
- **Speculative strategy:** `dflash` (official `Muse-Glimmer-1.5-30B-NVFP4-assistant`, `1.9 GB`, 5 layers, `K = 15..16`) + zero-VRAM CPU `SuffixIndex`
- **Multimodal vision:** `enabled` (image + video, `max 4,096` visual tokens/image)

---

## 1. Setup and ground truth

Read these files before running the first experiment:

- `bench/glimmer/THEORY.md`: exact manifest-verified parameter/byte accounting (`29.777B` total, `26.510B` active/tok), measured GB10 rooflines (`254.92 GB/s` `cudaMalloc` read, `223.23 GB/s` D2D copy, `165 GB/s` `mmap` cliff, `0.53 us/node` CUDA Graph, `368.57`/`491.82 TFLOPS` NVFP4), DFlash-2 ceilings (`60–119+ tok/s` `c1`), and `1M` KV cache / UMA budget tables.
- `bench/glimmer/hf_math_audit.md`: verified Hugging Face `config.json`, `modeling_muse_glimmer.py`, and layer-by-layer mathematical audit (CenteredRMSNorm, `qk_scale_factor`, 3:1 SWA/NoPE, attention gate, logit softcap, tokenizer/chat template, `reasoning_effort`).
- `bench/glimmer/prompts.json`: deterministic four-prompt probe aligned 1:1 with `tests/test_logprob_vectors.py`.
- `results_glimmer.tsv`: experiment ledger tracking every kept, discarded, and crashed hypothesis.
- `src/models/glimmer/`: mutable SM121 CUDA engine, kernels, DFlash-2 drafter, vision tower, tokenizer, and `SparklesBackend` adapter.

---

## 2. Hard rules and GPU coordination

**Mutable files:**
- Everything under `src/models/glimmer/`.
- Outside `src/models/glimmer/`: only the `ENABLE_GLIMMER` block in `Makefile`, `nix/package.nix`, the registration block in `src/core/sparkles_registry.cpp`, and arch hooks in `tests/test_logprob_vectors.py`, `tests/test_glimmer_serving.py`, `tests/test_glimmer_vision_e2e.py`, and `tools/eval_suite.py`. Keep **zero edits** in `src/sparkles_scheduler.{h,cpp}`, `src/sparkles_server.cpp`, and sibling model directories (`qwen4`, `inkling2`, `m5`).
- Compile every CUDA translation unit with `-gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage` (`-rdc=false`) and enforce `0` compiler warnings, `0` local-memory spills (`STACK:0`, `LOCAL:0`), `0` ABI `CALL.REL` instructions, and `0` `libcuda.so` `DT_NEEDED` entries.

**Immutable ground truth during optimization:**
- `bench/glimmer/THEORY.md`, `bench/glimmer/hf_math_audit.md`, `bench/glimmer/prompts.json`, and captured Hugging Face BF16 / QAD NVFP4 reference oracle logits.

**GPU exclusivity, disk, and memory guardrails:**
- CPU work (`CUDA_VISIBLE_DEVICES=""`, `nice -n 19 ionice -c 3 make -j6`, `make test-cpu`, code edits, read-only math/SASS audits) runs freely in parallel.
- Every local GPU run (oracle dump, parity test, `compute-sanitizer`, benchmark, `sparkles_server`) must acquire the single-lease lock via `${SPARKLES_GPU_CTL}` (when configured) or `flock /tmp/qwen4_gpu.lock`.
- Any command that starts `sparkles_server` must register `trap cleanup EXIT INT TERM` to terminate its exact PID cleanly. Never spawn detached `setsid` or `nohup` GPU daemons, and never run `pkill` or `killall`.
- Keep total unified RAM strictly at or below `112.0 GiB`. Respect the UMA-safe `racecheck` rule: run unfiltered `racecheck` only on `< 2 GiB` synthetic unit tests (`test_glimmer_parity`, `test_serving_engine`), and filter full-weight runs with `--kernel-name kns=<substr>` plus `--max-ctx 2048 --prefill-chunk 512 --max-tokens 8`.
- **Disk budget guardrail:** Root volume has `~131 GiB` free. Keep only BF16 (`55.5 GiB`) and/or canonical NVFP4 + DFlash-2 (`18.0 GiB`) locally; never download all checkpoint variants (INT4, GGUF, ExecuTorch) simultaneously.

---

## 3. Three-axis scorecard and canonical recipe

Track all three axes on every milestone so speedups on one axis never regress quality, long-context retrieval, or concurrent stability:

1. **Axis 1 (`tok/s`).** Single-stream plain NVFP4 decode (`c1_decode_tok_s` vs `17.03 tok/s` GB10 Split-BW+Graph roof), DFlash-2 speculative decode (`K = 15..16`, target `60–105+ tok/s` practical across `tau = 4..8`, greedy & lossless Leviathan sampled `T = 1.0, p = 0.95, k = 64`), prefill throughput (`4K..128K` vs `5,188–7,323 tok/s` compute roof), and cold/warm startup time (`load_s`).
2. **Axis 2 (context scaling up to `1M`).** `VmmSlab` demand-paged Hybrid KV (NVFP4 global `13L` + BF16 SWA-2048 `39L` = `3.73 GiB` at `1M`), `100%` needle retrieval across `8K`, `32K`, `128K`, `256K`, and `1M` (`1,048,576`), `>= 75%` decode speed retention at `1M`, and `--kv-disk-dir` `.skv` cold-restart parity.
3. **Axis 3 (concurrent sessions & multimodal).** Live `build/sparkles_server --arch glimmer` saturation at `c4` (`~320 tok/s` batched DFlash-2 roof), `c8`, `c16`, and `c32` (`~451` plain / `~685 tok/s` batched DFlash-2 roof), `opencode_stress` stability (`lazy_graph_captures = 0`, `0` HTTP 5xx, `0` tool-call parse errors), and 50-layer ViT-G/14 image/video E2E parity.

| Recipe tier | Target quantization & KV | Active `W_act` | `c1` roof (`plain` / `DF2 tau=6`) | Max forward KL | Max `\|delta NLL\|` | Min top-1 agree | Needle gate |
|---|---|---:|---:|---:|---:|---:|---|
| **Native baseline** | Shipped BF16 + BF16 KV | `53.02 GB` | `4.80` / n/a | `<= 0.0005` (vs HF BF16) | `<= 0.0005` | `>= 99.5%` | `100%` (`8K/32K`) |
| **Primary canonical** | Official ModelOpt QAD NVFP4 (`17.4 GB`) + DFlash-2 (`1.9 GB`) + Hybrid NVFP4/BF16 KV | `14.91 GB` | `17.03` / `89.3` | `<= 0.0050` (vs QAD ref) | `<= 0.0050` | `>= 98.0%` | `100%` (`8K..1M`) |
| **Aggressive fast** | Primary + W4A4 `OMMA.SF` attention prefill + `64K` draft shortlist + batched `c1..c32` DFlash-2 | `14.91 GB` | `17.03` / `89.3+` | `<= 0.0150` (vs QAD ref) | `<= 0.0150` | `>= 97.0%` | `100%` (`8K..1M`) |

Converge early on **one zero-flag canonical default** (`build/sparkles_server --arch glimmer --model models/Muse-Glimmer-1.5-30B-NVFP4`): auto-detect companion `-assistant` DFlash-2 weights when present, default to Hybrid NVFP4 global / BF16 SWA `VmmSlab` KV, and adapt batch/speculation tiers dynamically across `c1..c32` and `1K..1M` with `lazy_graph_captures = 0`.

---

## 4. Concrete four-phase integration and optimization roadmap

### Phase 1: Lean plugin and bit-exact BF16 parity

Build a lean `src/models/glimmer/` backend (`model.mk`, `glimmer_config.h`, `glimmer_common.cuh`, `glimmer_kernels.h`, `glimmer_safetensors.h`, `kernels_core.cu`, `kernels_attn.cu`, `glimmer_engine.cu`, `glimmer_tokenizer.{h,cpp}`, `main.cu`) with `ENABLE_GLIMMER=1`.

1. **Required CLI flags from day one:** `--model`, `--token-ids`, `--token-ids-file`, `--max-tokens`, `--max-ctx`, `--prefill-chunk`, `--greedy`, `--dump-tokens`, `--dump-logprobs`, `--logprobs-top-k 20`, `--eval-positions`, `--dump-logits`, `--debug-layers`, `--bench-json`.
2. **Tokenizer & chat-template parity:** Implement `202,048`-vocab BPE tokenizer (`<|begin_of_text|>` `200000`, `<|end_of_text|>` `200001`, `<|finetune_right_pad|>` `200018`, image `200092`, video `200091`) and exact `chat_template.jinja` parity across prose, code, tool calls, and `reasoning_effort` (`low`, `medium`, `high`, `xhigh`).
3. **Exact BF16 numerical parity (`FP32_exact` layer probes):** Verify every Muse-Glimmer-specific op against `modeling_muse_glimmer.py` with `--debug-layers`:
   - `MuseGlimmerTextNormedEmbedding` (`embed_tokens` normalization if applied)
   - `MuseGlimmerRMSNorm` (`rms_norm_eps = 1e-5`) vs `MuseGlimmerTextCenteredRMSNorm` (`post_norm_eps = 1e-8`) across all `4` norms per layer
   - `3:1` SWA-2048 (`rope_theta = 500000.0`) vs Full NoPE (`rope_theta = 0`) layer schedule (`layer_idx % 4 == 3` full)
   - Per-head QK-Norm scaled by `qk_scale_factor = 3.87`
   - Attention output gate: `attn_output * sigmoid(self_attn.gate_proj(normed_x))`
   - SwiGLU MLP (`silu(gate_proj) * up_proj -> down_proj`)
   - Final logit pre-scale and softcap: `20.0 * tanh(logits * 0.19611613513818404 / 20.0)`
   - Gate: `KL <= 0.0005` and `>= 99.5%` top-1 agreement on all 4 prompts in `bench/glimmer/prompts.json`.

### Phase 2: Unified serving, canonical NVFP4 decision, and quality locks

1. **Zero-shell-edit registration:** Implement `glimmer_backend.{h,cpp}` (`uses_state_snapshots = false` — pure paged KV!), register `make_glimmer_backend_factory()` in `src/core/sparkles_registry.cpp`, and wire `ENABLE_GLIMMER ?= 1` into `Makefile` and `nix/package.nix`.
2. **Canonical format lock (QAD NVFP4 over FP8/INT4):** Confirm official ModelOpt `Muse-Glimmer-1.5-30B-NVFP4` (`17.4 GB`) loader parity against HF/ModelOpt reference (`<= 0.0050` KL). **Do not re-quantize BF16 weights to PTQ 4-bit** when Meta's QAD NVFP4 grid is available (`~1.3%` vs `~3%+` PTQ degradation). Keep BF16 / FP8 only as parity or ablation paths; reject INT4 on GB10 due to emulated `IMMA` (`112 TOPS`).
3. **Complete the four permanent locks before Phase 3 sprints:**
   - Canonical zero-flag default recipe documented and verified under `112.0 GiB` UMA.
   - Offline Top-20 logprob vectors: add `"glimmer"` to `tests/test_logprob_vectors.py`, capture `tests/test-vectors/glimmer/local-golden.vec.json`, and wire `make test-vectors-glimmer`.
   - Hard-smoke capability baseline: add `"glimmer"` to `tools/eval_suite.py` and lock `bench/baselines/glimmer_hard_smoke.json` (`--suite hard-smoke --arch glimmer --retry-incomplete`).
   - Live serving suite: add `tests/test_glimmer_serving.py` and certify HTTP/SSE, tool calls, prefix caching, and clean `SIGTERM` exit via `verify-sparkles-serving`.

### Phase 3: Dynamic N-way parallel exploration and unification sprints

The main thread acts as a lean orchestrator. For each sprint, inspect the roofline gap in `bench/glimmer/THEORY.md`, fan out into `N` (`2..5+`) disjoint-file worktree tracks (`isolation: "worktree"`), and close every sprint with **one solo unification and interleaved A/B certification pass** on local GB10:

- **Sprint Track A — Native QAD NVFP4 Loader, Dense Fusion & `OMMA.SF` / `QMMA.SF` Prefill:**
  - Direct offset-sorted multi-threaded ModelOpt NVFP4 safetensors loader into `cudaMalloc` (`POSIX_FADV_DONTNEED` host-cache eviction, `> 254 GB/s` weight residency, zero `mmap` cliff).
  - Coalesced 128/256-bit NVFP4 GEMV (`F2FP.F16.E2M1` native unpack) targeting `>= 90%` of `254.92 GB/s` (`>= 15.3 tok/s` plain `c1`).
  - Dense-30B architectural fusions: single **`[8704, 6656]` `QKVGate`** GEMV/GEMM, fused SwiGLU **`Gate+Up+SiLU`** (`-52` launches and `-8.5 GB` intermediate traffic at `C = 2048`), fused 4-norm + residual chains (`post_attention_layernorm` + res + `pre_feedforward_layernorm`), fused `attn_out * sigmoid(gate)` in FlashAttention epilogue, monotonic zero-DRAM online-argmax `lm_head` (skipping `tanh` for greedy argmax), SM121 PDL (`griddepcontrol`), and full-step CUDA Graph capture.
  - Tensor Core prefill: SM121 `OMMA.SF.16864` Early-TMA (`UTMALDG`) FFN prefill (`41.5 GF/tok`, `368–492 TFLOPS`) paired with QAD-faithful BF16-TC (`HMMA.16816`) or opt-in W4A8 `QMMA.SF` attention projections (`target >= 4,000–5,500 tok/s` at `4K..32K`), plus `discard.global.L2` dead-scratch eviction.
- **Sprint Track B — Official DFlash-2 Parallel Drafter (`K = 15..16`) & Leviathan Sampling:**
  - Load `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`1.9 GB`, 5 layers, W4A16 NVFP4) reusing Sparkles' proven `dflash2` patterns (`src/models/qwen4/dflash2.{h,cu}`): multi-layer target hidden-state taps, single-pass parallel block draft (`K = 15..16`), shared NVFP4 target `lm_head` with `64K` L2-friendly draft shortlist + dynamic rare-token supplement.
  - Pre-warmed CUDA 13.5 Conditional `SWITCH` / Fork-Join verify graphs (`M = 16..64`), leveraging dense `u_M = 1.000` flat verify latency (`59–67 ms/round`) to hit `60–105+ tok/s` `c1`.
  - Default-on lossless Leviathan stochastic verification tuned for Muse-Glimmer's recommended `T = 1.0, top_p = 0.95, top_k = 64` sampling (`0.0%` greedy overhead) + 1-pass Top-20 GPU sampler + CPU `SuffixIndex`.
  - Batched DFlash-2 graphs across `c1..c32` (`c4 x K=15`, `c8 x K=7`, `c16 x K=3`, `c32 x K=1`, keeping `M <= 64`).
- **Sprint Track C — 1M Context `VmmSlab` Hybrid KV Cache & Prefix Persistence:**
  - Zero-`-lcuda` `VmmSlab` (`src/core/vmm_slab.h`) demand-paged KV with `16`-token pages: `13` global NoPE layers in QAD-native block-16 NVFP4 (no global scale, `288 B/tok/layer` -> `3.66 GiB` at `1M`) and `39` SWA-2048 layers in BF16 fixed ring/paged window (`78 MiB` O(1) per slot).
  - 256B-aligned `d_phase_arena` aliasing disjoint prefill/decode scratch buffers, 64-bit KV offsets for `1M` (`65,536` pages), `--kv-disk-dir` `.skv` prefix persistence (`SKV_FLAG_HAS_MEDIA`), and `100%` needle certification across `8K`, `32K`, `128K`, `256K`, and `1M`.
- **Sprint Track D — 50-Layer ViT-G/14 Vision & Video Tower (`glimmer_vision.{h,cu}`):**
  - Implement 50-layer perception encoder (`H = 1536`, `I = 8960`, `16` heads, `3:1` window/full attention, `patch_size = 14`, `patch_temporal = 2`, `use_ij_pos_encoding`, `merge_size = 2`, `vision_adapter` `fc1/fc2` + `vision_projection`), loading ModelOpt mixed NVFP4/MXFP8 PTQ vision weights (`~1.73 GB` vs `3.84 GB` BF16).
  - Integrate with `src/core/sparkles_image.h`, `VisionEmbedCache`, `PageKey::media_hash` anti-collision, and `tests/test_glimmer_vision_e2e.py` (OpenAI + Anthropic endpoints, `0.0%` text-only overhead).
- **Sprint Track E — Serving Saturation, `opencode_stress`, and CompileIQ PTXAS Search:**
  - Pre-warmed `c1..c32` serving graphs (`lazy_graph_captures = 0`), Sarathi prefill-decode piggybacking, Cortex-X925 P-core affinity, and `opencode_stress` (`burst`, `128K`, `256K`, `1M`).
  - Run `compileiq-*` PTXAS tuning on hot NVFP4 GEMV, `OMMA.SF` prefill, and Hybrid NVFP4 FlashAttention kernels; track long runs with native Rex telemetry boards (`tools/rex_board.py`).

---

## 5. Single-lever experiment loop

Log every run to `results_glimmer.tsv`:
`commit	c1_tok_s	prefill_tok_s	kl_mean	mem_gb	ceiling_pct	status	description`

1. **Inspect state.** Review `git log -n 5`, `results_glimmer.tsv`, and the latest `nsys` timeline so you never re-test a logged dead end.
2. **Pick one bottleneck lever.** Target the largest `(ceiling_gap * likelihood)` gap from `bench/glimmer/THEORY.md`.
3. **Commit and build.** Commit the single hypothesis, build cleanly (`nice -n 19 ionice -c 3 make -j6`), and verify `0` warnings, `STACK:0 LOCAL:0`, and `CALL.REL == 0`.
4. **Gate quality first.** Run BF16/QAD layer parity or `make test-vectors-glimmer` before timing.
5. **Run interleaved A/B.** Under an uncontested GPU lock, compare `build/glimmer_engine` against `build/glimmer_engine.best` (`ctl_a`, candidate, `ctl_b`).
6. **Keep or discard.**
   - **Keep:** only when `quality_pass == true`, `ab_verdict == PASS` (beats both `ctl_a` and `ctl_b`), prefill regression is at most `3%`, UMA stays `<= 112.0 GiB`, and simplicity holds. Copy `build/glimmer_engine` to `build/glimmer_engine.best`.
   - **Discard:** run `git reset --hard HEAD~1` and preserve the `discard` or `crash` row in `results_glimmer.tsv` as permanent negative evidence.
7. **Plateau rule.** After three consecutive neutral runs, run `nsys profile` and `cuobjdump -sass` on the hottest kernel before writing the next patch.

---

## 6. Promotion to `main` and hygiene

Promote only production code, tests, locked baselines, and updated docs to `main` after passing all five QA tiers in `docs/TESTING.md`:

- **Promote to `main`:** `src/models/glimmer/`, `src/core/sparkles_registry.cpp`, `Makefile`, `nix/package.nix`, `tests/`, `tests/test-vectors/glimmer/`, `bench/baselines/glimmer_*.json`, and updates to `README.md`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, and `docs/TESTING.md`.
- **Keep strictly on `autoresearch/glimmer-gb10`:** `program_glimmer.md`, `results_glimmer.tsv`, `bench/glimmer/` roofline notes, oracle scripts, and raw experiment logs.
- **Required pre-merge gates:**
  1. `make test-cpu` (including `tests/test_docs_hygiene.py`, enforcing replace-only `README.md` budgets and zero local path leaks).
  2. `readelf -d build/sparkles_server` shows `0` `libcuda.so` `DT_NEEDED`; `cuobjdump` confirms `STACK:0 LOCAL:0` and `0` `CALL.REL`.
  3. `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, and UMA-safe `racecheck`) reports `0` errors and `0` leaked bytes.
  4. `make test-vectors-glimmer`, `make test-quality-hard ARCH=glimmer`, `tests/test_glimmer_serving.py`, `tests/test_glimmer_vision_e2e.py`, and `opencode_stress` (`100%` needles up to `1M`, `lazy_graph_captures = 0`).
  5. Zero matches from the repository leak scan and clean `unslop` pass on all modified docs.
