# Sparkles ✨ — Standalone Blackwell CUDA Engine & OpenAI Serving Server for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

**Sparkles** is a zero-dependency C++17 / CUDA 13.5 inference engine and production OpenAI-compatible HTTP/SSE serving server built from scratch for **`Qwen/Qwen4-35B-A3B`** on the **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X)** with a clean zero-overhead multi-model architecture (**`src/core/`** + bespoke **`src/models/qwen4/`**, `SparklesBackend` / `SparklesTokenizer` / `BackendRegistry`, `--arch qwen4`, compiler-enforced `-Isrc`-only serving shell isolation). It implements the full `qwen4_moe` hybrid architecture — 30 Gated DeltaNet (GDN) layers (with opt-in `--gdn-state-bf16` recurrent state & single-launch `gdn_ab_proj_bf16` for `B<=32`), 10 Qwen Sparse Attention (QSA) layers with **online tiled SM121 FP8-TC block-key indexer (`1M` prefill `5,848 tok/s` [`2.18×`])**, **QAT-native `--kv-nvfp4` KV cache (both standalone and live paged `sparkles_server`, `1.76×` KV pool savings, `-21.1%` lower KL than FP8, real `1M`-context OpenCode agent serving in `56.23 GB` GPU!)**, 256-expert top-8 MoE + shared expert with coalesced 128B-cacheline reduce, 4-stream Hyper-Connections (HC), Layer-1 PLE n-gram table, **lossless greedy + stochastic (`T>0`) & mixed speculative verification (`DFlash2` `c1`/`c2..c4` + `Batched MTP-1` `c2..c8`) via exact GPU rejection sampling**, **2Q pinned shared-prefix cache (`protected_prefix_checkpoints`)**, **backlog-aware SRPT chunked prefill (`-40.6%` `256K c4` TTFT!)**, **dedicated `epoll`+`eventfd` `AsyncSseWorker` with lock-free SPSC token rings**, and **live Rex session orchestration & native OpenCode spotlight TUI (`make test-opencode-stress-rex`)** — verified with **zero compiler warnings**, **zero `ptxas` local-memory spills**, **`11/11` engine parity**, **`16/16` serving parity**, **`14/14` tokenizer parity**, **`15/15` live server E2E (`exit=0`)**, **`7/7` + `128K` + `256K` + `512K` + real `1M` Needle-in-a-Haystack recall**, **`0` diffs (`SWITCH` vs eager)**, and a **100% PASS 4-tier Live-Rex `opencode v2.4.5` stress gate (`burst c32`, `128K c8`, `256K c4`, `1M c1`) + zero-regression baseline trace-diff**!

- **Code**: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- **Pre-quantized `Q4GB10` v1 checkpoints**: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- **Base model**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **DFlash2 drafter**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Highlights (Sprint 9C Grand Unification Solo Qualification & Live-Rex 4-Tier `opencode-stress` Gate on NVIDIA DGX Spark GB10, CUDA 13.5)

- **Lossless GPU Stochastic & Mixed Speculative Verification, 2Q Pinned Prefix Cache & Backlog-Aware SRPT (`Track 9B`)**:
  - **Lossless Stochastic & Mixed Speculation (`DFlash2` + `Batched MTP-1`)**: Exact GPU rejection sampling (`u < p(draft)` + residual Gumbel-Max, verified statistically to `max_TV=0.0045`, `max_chi2/df=0.85` across 16K draws × 4 regimes, 100% deterministic seed reproduction) unlocks speculative decoding for real-world `T>0` and mixed `T=0.0`/`T=0.6` serving waves! Solo live `sparkles_server`: **`DFlash2 c1 T=0.6 = 151.0 dec tok/s`** (`3.69 tok/step`, `53.1%` acc), **`DFlash2 c4 mixed (2×T=0 + 2×T=0.6) = 280.4 agg tok/s`** (`59.8%` acc), **`Batched MTP-1 c4/c8 mixed = 200.9 / 303.8 agg tok/s`** (`80.1%–82.8%` acc)!
  - **2Q 3-Tier Pinned Shared-Prefix Cache**: Protects hot reused system/turn prefixes (`Tier 2` & `Tier 1`, reported via `"protected_prefix_checkpoints"` in `/health`) from transient periodic long-prompt checkpoint eviction (`Tier 0`): **`4/4` post-churn retention** (vs `0/4` under plain LRU) and up to **`+12.1%` higher Turn-2 `cache.read`** on `256K c4` (`5,798 → 6,501`)!
  - **Backlog-Aware SRPT Chunked Prefill (`compute_prefill_budget` + bounded aging `srpt_max_skip_waves=16`)**: Prioritizes short Turn-2 tool continuations (`607 ms` vs `2.7–5.2 s` long prompts) while scaling mixed prefill chunks smoothly (`256 → 4096`) under massive `≥8K..32K` long-context backlogs — slashing **`256K c4` TTFT p50 by `-40.6%` (`0.675 s → 0.401 s`)**!
- **Zero-Overhead Multi-Model Bespoke Backend Architecture (`src/core/` + `src/models/qwen4/`)**:
  - Cleanly isolates bespoke SM121 Qwen4 kernels in `src/models/qwen4/` (`ENABLE_QWEN4=1`, `model.mk`) behind a coarse-grained per-step `SparklesBackend` + `SparklesTokenizer` + `BackendRegistry` (`--arch qwen4`, auto-detected from `.q4gb10` magic). `src/sparkles_scheduler.cpp` and `src/sparkles_server.cpp` compile strictly with `-Isrc` only (zero model includes!) with zero hot-path overhead (`Test 13` pure paged-KV 32-tok mock backend PASS; see [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md)).
- **Live Rex Session Orchestration & Spotlight Native OpenCode TUI (`Track 9A`, `REX=1`)**:
  - `make test-opencode-stress-rex` (`--rex --watch-tui`) orchestrates live `sparkles_server` logs, a 1.5 s `/health` + GB10 GPU/unified-RAM telemetry dashboard, concise per-turn progress, AND a live native OpenCode v2.4.5 TUI attached to each wave's spotlight session inside Rex session `sparkles` (`rex attach sparkles`) with automatic clean teardown (`1 overview`).
- **Online Tiled SM121 FP8-TC Indexer (`2.18×` Faster `1M` Prefill!) & Live Paged `--kv-nvfp4` (`1.76×` KV Savings, Real `1M` Serving!)**:
  - Streaming tiled SM121 FP8-TC indexer (`qsa_idx_score_select_tiled_fp8_tc_kernel`, unpaged & paged): **`128K` prefill = `6,868 tok/s` (`76.13` dec)**, **`256K` = `6,606 tok/s` (`73.83` dec)**, **`512K` = `6,287 tok/s` (`70.38` dec)**, and **real `1M` (`1,047,000` tok) = `5,847.6 tok/s` prefill (`2.18×` vs Sprint 7C!) / `67.04 tok/s` decode** — **all 4/4 long-context needles PASS (`M9X4V7KP` @ 1M)**!
  - **Bit-exact Paged `--kv-nvfp4` in `build/sparkles_server`**: **`1.76×` pure KV / `1.72×` pool RAM savings**, **`-21.1%` lower KL vs FP8**, and **90,000 paged NVFP4 KV pages (`1.44M` live token capacity!) in `56.23 GB` GPU RAM**!
- **Mandatory 4-Tier Live-Rex `opencode v2.4.5` Stress Gate — 100% PASS (`45/45` Real Coding-Agent Sessions, Zero Regression!)**:
  - **`burst c32` (+ 4 mid-stream cancel probes)**: **`32/32` pass & unittest**, **`269/269` valid tools**, `237/238` prefix hits (`99.6%`, `2Q=15/16`), **`196` active mixed `T=0/T=0.6` DFlash2 steps (`1,149/2,234` acc, `51.4%`)**, **`0.709 s` TTFT p50 (`-5.9%`)**, **`17.63 tok/s` dec (`+8.4%`) / `245.84` wall**, `52.50 GB` GPU, **`0` 5xx / `0` parse err / `0` leaks / `fd Δ=0` / `SIGTERM exit=0`**.
  - **`128K c8` (`8/8` pass, `83/83` tools, `102.56` agg [`+6.2%`], `7,459` T2 cache)**, **`256K c4` (`4/4` pass, `39/39` tools, `0.401 s` TTFT p50 [`-40.6%`!!], `6,501` T2 cache [`+12.1%`], `1,752` spec acc)**, & **Real `1M c1` (`1/1` pass, `943,601`-tok prompt, `9/9` tools, `0.195 s` TTFT p50, `141.64 tok/s` dec [`158` T2], `3,235` spec acc)** on a single **`56.23 GB`** `--kv-nvfp4` server (`0` 5xx, `0` parse err, `0` leaks, `SIGTERM exit=0`, Rex cleanly back to `1 overview`).
  - **Conservative Base (`--kv-fp8`, FP32-GDN, non-spec) vs Sprint 9C Turbo Trace-Diff (`--seed 42`)**: **`PASS — Zero Quality Regression`** (`100% → 100%` task/unittest/tool parity; `burst c4` **`47.97 s` wall [`1.30×` vs Base]**, **`1.22×` agg** [up from Sprint 8D `1.06×`], **`53` mixed DFlash2 steps / `615` acc**; `128K c1` **`1.93×` dec [`147.13 tok/s`] / `1.76×` agg**, identical `49.00 GB` GPU at 2× `max_batch`!).

---

## Verified 3-Axis + Live Server Solo Benchmarks on NVIDIA DGX Spark (GB10)

All Sprint 8D–9C measurements below were collected uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5 / cuBLASLt 13.10) on the unified `autoresearch/gb10-opt` build (**0 warnings, 0 `ptxas` spills, `-Isrc`-only serving shell isolation, `test_layout_contract` PASS, `11/11` engine parity, `16/16` serving parity, `14/14` tokenizer parity, `15/15` live E2E [`exit=0`], `7/7` + `128K` + `256K` + `512K` + real `1M` needles, `0/6` diffs `SWITCH` vs eager, and `4/4` Live-Rex `opencode-stress` tiers PASS**). Full history (Sprint 1–9C) is in [`docs/results_full.tsv`](docs/results_full.tsv).

### Axis 1 — Single-User (`c1`) Decode, Prefill & Ragged Parallel Prefill

| Engine / Recipe | Quantization & State | Speculation | `c1` Decode (tok/s) | 4K / 8K / 32K / 128K / 1M Prefill (tok/s) | Peak RAM | Boot (Warm) |
|---|---|---|---:|---:|---:|---:|
| **Sparkles — `Recipe B+` (`--kv-fp8`)** | NVFP4 exp/mid + FP8 prot/PLE/KV/Idx | `mtp=0` | **`78.38`** *(6p mean)* | **`7,615` / `7,739` / `7,429` / `6,999` / —** | **`43.63 GB`** | **`~2.8 s`** |
| **Sparkles — `Recipe B+` (`--kv-nvfp4 --gdn-state-bf16`)** | Same + **NVFP4 KV (`-21.1%` KL) + BF16 GDN** | `mtp=0` | **`79.37`** *(up to `80.0`)* | **`—` / `6,533` / `6,771` / `6,868` / `5,848`** | **`43.59 GB`** | **`~2.8 s`** |
| **Sparkles — `Recipe B+` (`--mtp 1`)** | `--kv-fp8 --indexer-fp8` | **MTP=1** | **`97.31`** *(`1.809` acc, up to `109.9`)* | **`7,615` / `7,739` / `7,429` / `6,999` / —** | **`43.65 GB`** | **`~2.8 s`** |
| **Sparkles — `Recipe B+` (`DFlash2 INT8-TC+BF16-TC`)** | `--kv-fp8` / **`--kv-nvfp4`** + **BF16-GDN + Suffix** | **Adaptive (`1.56 ms`)** | **`147.92` / `149.95` mean** (**`291.8`** JSON, **`163.3`** math) | **`7,615` / `7,739` / `7,377` / `6,868` / `5,848`** | **`44.16 GB`** | **`~3.1 s`** |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | `—` / `~6,110` / `~6,387` / `—` / `—` | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code | `—` / `~1,900` / `~4,300` / `—` / `—` | `~90 GiB` | `~525 s` |

#### Per-Prompt `c1` Decode (`Recipe B+`, `max_tokens=128`, warm reps, `--gdn-state-bf16` on Sprint 8D DFlash2)

| Prompt | `--kv-fp8` FP32 | `--kv-nvfp4` BF16-GDN | `--mtp 1` (`--kv-fp8`) | `DFlash2` (`--kv-fp8`, `1.562 ms`) | `DFlash2` (`--kv-nvfp4`, `1.581 ms`) |
|---|---:|---:|---:|---:|---:|
| `prose` | `78.5` | `79.2` | `92.3` | `101.3` | **`103.7`** |
| `code_cuda` | `78.1` | `79.2` | `103.4` | `121.0` | **`142.6`** |
| `math_reasoning` | `79.0` | `79.4` | `97.1` | `157.5` | **`163.3`** |
| `multilingual` | `78.3` | `80.0` | `90.0` | `109.5` | **`137.4`** |
| `tool_json` | `78.4` | `79.7` | `109.9` | **`291.8`** | `246.4` |
| `multiturn_chat` | `78.0` | `78.7` | `91.2` | **`106.5`** | `106.2` |
| **6-Prompt Mean** | **`78.38`** | **`79.37`** | **`97.31`** | **`147.92`** (**`+88.7%`**) | **`149.95`** (**`+91.3%`**, `0/6` diffs) |

### Axis 2 — Long-Context Scaling (`32K` → `128K` → `256K` → `512K` → Real `1M`, Tiled FP8-TC Indexer & Live Paged `--kv-nvfp4`)

| Context & Mode | Prefill (tok/s) | Decode (`--gdn-state-bf16`) | Speedup vs Sprint 7C | Peak GPU Alloc | Needle / Quality Gate |
|---|---:|---:|---:|---:|---|
| **`32K` (`32,814` tok) `--kv-nvfp4 --gdn-state-bf16`** | **`6,770.7`** (`7,535` paged) | **`77.88 tok/s`** | `120.3` w/ DFlash2 | `48.26 GB` | **`7/7` NVFP4 needles PASS (`-21.1%` KL)** |
| **`128K` (`130,000` tok) `--kv-nvfp4 --gdn-state-bf16`** | **`6,868.0`** | **`76.13 tok/s`** | **`+12.7%` prefill** | `46.34 GB` | **`1/1` 128K needle PASS (`NV4K128X`)** |
| **`256K` (`260,000` tok) `--kv-nvfp4 --gdn-state-bf16`** | **`6,606.1`** | **`73.83 tok/s`** | New tiled FP8-TC | `47.6 GB` | **`1/1` 256K needle PASS (`NV4K256Y`)** |
| **`512K` (`522,000` tok) `--kv-nvfp4 --gdn-state-bf16`** | **`6,287.0`** | **`70.38 tok/s`** | New tiled FP8-TC | `49.2 GB` | **`1/1` 512K needle PASS (`NV4K512Z`)** |
| **`1M` (`1,047,000` tok) `--kv-nvfp4 --gdn-state-bf16`** | **`5,847.6`** | **`67.04 tok/s`** | **`2.18×` prefill (`2,677 → 5,848`)!** | **`52.07 GB`** | **`1/1` REAL 1M NEEDLE PASS (`M9X4V7KP`)!** |
| **Live Paged `sparkles_server` `1M` (`90,000` `--kv-nvfp4` pages)** | **`1.44M` tok KV pool** | **`144.47 tok/s`** (`1m` OpenCode w/ DFlash2!) | Real `1M` live HTTP/SSE! | **`56.23 GB`** | **`1/1` `1M` + `4/4` `256K` + `8/8` `128K` OpenCode PASS!** |

### Axis 3 — Concurrent Scaling (`c4..c32`), Batched Speculation (`2.48 ms` INT8-TC Drafter) & Live OpenAI SSE

#### Standalone Engine Concurrent & Batched `c4` DFlash2 (`Recipe B+`, warm)

| Concurrency (`prompts.json`, `128t` unless noted) | `mtp=0` FP32 GDN (`agg` / `user`) | `mtp=0` `--gdn-state-bf16` (`agg`, RAM Δ) | `--kv-nvfp4 --gdn-state-bf16` / Batched `--mtp 1` | Peak GPU RAM (FP32 / BF16) |
|---|---:|---:|---:|---:|
| **`c4`** (`128t`) | **`165.51`** (`41.38`) | **`173.29`** (`-0.13 GB`) | — | `44.00 / 43.87 GB` |
| **`c8`** (`128t`) | **`226.95`** (`28.37`) | **`243.64`** (`-0.24 GB`) | `mtp1`: **`278.49`** / BF16+`mtp1`: **`287.63`** | `44.50 / 44.26 GB` |
| **`c16`** (`128t` / `64t` single) | **`323.99`** (`20.25`) | **`360.00`** / **`535.12`** (`64t`) | NVFP4+BF16: **`352.77`** (`45.52 GB`) | `46.31 / 45.81 GB` |
| **`c32`** (`128t` / `64t`) | **`553.67`** (`17.30`) | **`661.20`** (`128t`) / **`719.67–728.74`** (`64t`) | NVFP4+BF16: **`657.66`** (`48.84 GB`, **`-1.59 GB`**) | `50.43 / 49.43 GB` (`-1.00 GB`) |

| Batched `c4` `--dflash2` (`256t`, SM121 INT8-TC `2.48–2.53 ms` draft) | `c4` FP32-GDN (`agg` / `user`, `draft_ms`) | **`c4` `--gdn-state-bf16` (`agg` / `user`, `avg_acc`)** | Gain vs Sprint 6D |
|---|---:|---:|---:|
| **`tool_json`** | **`763.14`** (`190.79`, `2.47 ms`) | **`773.31 tok/s`** (`193.33`, `7.455`, `0` diffs) | **`+4.8%`** |
| **`code_cuda`** | **`390.17`** (`97.54`, `2.53 ms`) | **`440.53 tok/s`** (`110.13`, `3.036`, `0` diffs) | **`+6.8%`** |
| **`math_reasoning`** | **`289.09`** (`72.27`, `2.56 ms`) | **`365.24 tok/s`** (`91.31`, `3.543`) | **`+3.6%`** |
| **`prose`** | **`218.36`** (`54.59`, `2.51 ms`) | **`233.92 tok/s`** (`58.48`, `1.945`) | **`+5.5%`** |

#### Live OpenAI Serving Server (`build/sparkles_server`, Paged `--kv-nvfp4`, Sprint 8A × 8B Synergy!)

| Live Serving Workload (`/v1/chat/completions` SSE) | Cold / Baseline | **Sprint 8D Turbo SSE (`--kv-nvfp4 --gdn-state-bf16`)** | Speedup / Notes |
|---|---:|---:|---|
| **Cold vs Warm `c4` `--dflash2` (Boot Pre-Capture `194.6 ms`)** | Cold structured: **`620.8 dec`** (`500.5` wall); Cold het: **`245.7 dec`** | Warm structured: **`624.6 dec`** (`575.8` wall); Warm het: **`246.1 dec`** | **`99.4%–99.8%` cold/warm dec parity**, `4/4` exact! |
| **Live `c4` SSE `--dflash2 --kv-nvfp4` (`128t`, uncached)** | `code: 276.3`, `prose: 245.3` | **`json: 451.3 dec`**, **`math: 381.9 dec`**, `code: 276.3`, `prose: 245.3` | `47.60 GB` GPU (`kv_nvfp4=true`, `batch_df2=true`) |
| **Checkpoint Multi-Turn `~4.26K` (`--dflash2` / `--mtp 1`)** | Cold TTFT `744–879 ms` | Warm `c1`: **`101–107 ms` (`6.95×–8.73×`)**, **`194.2 tok/s`** DFlash2 | EOS-bounded DFlash2 preserves warm slots `100%`! |
| **Ragged Paged Prefill (`--prefill-chunk 8192`)** | Sprint 6D `32K`: `5,383 tok/s` | **`c4×2K = 7,341`**, **`c4×4K = 7,926`**, **`32K = 7,535 tok/s`** (`74.16` dec) | **`+40.0%`** 32K paged recovery, **`3/3` needles PASS** |
| **Live `c32` SSE (`AsyncSseWorker` + `--kv-nvfp4 --gdn-state-bf16`)** | Cold uncached: `565.3` wall / `609.5` dec | Warm uncached: **`611.5 dec`** (`48.45 GB`, `50.5 ms` warmup); Post-abort `c32`: **`745.7 agg tok/s`** | **`15/15` E2E PASS (`exit=0`)**, `fd_delta=0`, `0` lingering servers |
| **Lossless Stochastic & Mixed Spec SSE (`Track 9B`, `--kv-nvfp4`)** | Sprint 8D fell back to non-spec on `T>0` | **`DFlash2 c1 T=0.6 = 151.0 dec`** (`3.69` tok/step); **`c4 mixed = 280.4 agg`** (`59.8%` acc); **`MTP-1 c4/c8 mixed = 200.9 / 303.8 agg`** (`80–83%` acc) | Exact GPU rejection sampling (`max_TV=0.0045`), 2Q **`4/4`** post-churn, SRPT short TTFT **`607 ms`** vs `2.7–5.2 s` long! |

### Axis 4 — Live-Rex Real-World `opencode v2.4.5` 4-Tier Stress Gate & Baseline Trace-Diff (Sprint 9C, `--kv-nvfp4 --gdn-state-bf16 --dflash2`)

All 4 tiers drive real `opencode` v2.4.5 coding agents LIVE inside Rex session `sparkles` (`make test-opencode-stress-rex`, `REX=1`, `--rex --watch-tui`) with real tools (`read`, `grep`, `glob`, `edit`, `write`, `shell`), automated sandbox `unittest` + anti-cheat + canary-leak grading, Turn-2 `--session <sid>` prefix-cache checks, live spotlight OpenCode TUI, and `SIGTERM` hygiene:

| Tier (`--seed 42`) | Concurrency & Server Config | Task / Unittest Pass | Valid Tool Calls | Turn-2 `cache.read` Avg (2Q Prot) | TTFT p50 (vs 8D) | Decode / Agg tok/s | Active Spec Steps / Acc | Peak GPU / 5xx / Parse / Leaks / `SIGTERM` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Tier 1 (`burst`)** | **`c32`** + 4 cancels (`--max-batch 32 --kv-pages 24576 --kv-nvfp4`) | **`32/32` (`100%`)** | **`269/269` (`100%`)** | **`5,612.8`** (`237/238`, `2Q=15/16`) | **`0.709 s`** (**`-5.9%`**) | **`17.63`** (**`+8.4%`**) / **`245.84`** | **`196` / `1,149`** (`51.4%`) | `52.50 GB` / **`0` / `0` / `0` / `exit=0`** (`fd Δ=0`) |
| **Tier 2 (`128k`)** | **`c8`** (`--max-batch 8 --max-ctx 1M --kv-pages 90000 --kv-nvfp4`) | **`8/8` (`100%`)** | **`83/83` (`100%`)** | **`7,459.2`** (`80/83`, `2Q=15/16`) | `0.441 s` | `29.22` / **`102.56`** (**`+6.2%`**) | **`35` / `352`** (`56.5%`) | `56.23 GB` / **`0` / `0` / `0` / `exit=0`** |
| **Tier 3 (`256k`)** | **`c4`** (same `90,000`-page `1M` `--kv-nvfp4` server!) | **`4/4` (`100%`)** | **`39/39` (`100%`)** | **`6,501.0`** (**`+12.1%`**, `2Q=16/16`) | **`0.401 s`** (**`-40.6%`!!**) | `41.24` / **`51.85`** (`+2.2%`) | **`134` / `1,752`** (`53.9%`) | `56.23 GB` / **`0` / `0` / `0` / `exit=0`** |
| **Tier 4 (`1m`)** | **`c1`** (`943,601`-tok live prompt, `216.2 s` total!) | **`1/1` (`100%`)** | **`9/9` (`100%`)** | **`7,088.0`** (**`+8.1%`**, `2Q=16/16`) | **`0.195 s`** (`-1.2%`) | **`141.64 tok/s`** (`158` T2!) | **`1,100` / `3,235`** (`57.9%`) | **`56.23 GB`** / **`0` / `0` / `0` / `exit=0`** (`fd Δ=0`) |

#### Conservative Base (`--kv-fp8`, FP32-GDN, Non-Speculative) vs Sprint 9C Turbo (`--kv-nvfp4`, `--gdn-state-bf16`, `--dflash2`) Trace-Diff (`--seed 42`)

| Tier | Verdict | Task & Unittest Parity | Tool Validity | Wall Time (Base → 9C Turbo) | TTFT p50 (Base → 9C Turbo) | Decode tok/s (Base → 9C Turbo) | Agg Speedup & Mixed Spec | Peak GPU (Base `B=4` → Turbo `B=8`+DF2) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **`burst` (`c4`+1 cancel)** | **`PASS (0 reg)`** | **`100% → 100%`** (`4/4`) | **`100% → 100%`** (`37→33`) | `62.42 s → 47.97 s` (**`1.30×`**) | `0.277 s → 0.317 s` | `51.48 → 47.71` | **`1.22×`** (`53` DF2 / `615` acc!) | `48.97 GB → 49.00 GB` |
| **`128k` (`c1`)** | **`PASS (0 reg)`** | **`100% → 100%`** (`1/1`) | **`100% → 100%`** (`8→13`) | `66.97 s → 63.45 s` (`1.06×`) | `0.235 s → 0.297 s` | `76.15 → 147.13` (**`1.93×`**) | **`1.76×`** (`1,435` DF2 / `4,131` acc!) | `48.97 GB → 49.00 GB` |

---

## Quick Start

### 1. Requirements
- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU
- **CUDA Toolkit 13.5** (`/usr/local/cuda-13.5`, cuBLASLt 13.10+)
- Pre-quantized `.q4gb10` checkpoint from [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles) + HF `Qwen/Qwen4-35B-A3B` directory (for tokenizer + one-time `--save-ple-fp8`), plus optional [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for `--dflash2`.

### 2. Build & Run All Parity Suites

```bash
make clean && make -j8 all build/test_engine_parity build/sparkles_server build/test_serving_engine
make test          # 11/11 engine parity (incl. Test 10 --kv-nvfp4, Test 11 paged --kv-nvfp4 & 1.76x RAM savings)
make test-serving  # 16/16 serving parity (Tests 1-12 + Test 13 multi-model registry + Tests 14-16 stochastic spec/2Q/SRPT)
python3 tests/test_tokenizer_parity.py  # 14/14 C++ BPE + Jinja chat template parity
python3 tests/test_server_e2e.py        # 15/15 live HTTP/SSE OpenAI server E2E (incl. mixed T=0/T=0.6 spec & exit=0 checks)
make test-opencode-stress-selftest      # Pure-CPU verification of 4-tier OpenCode stress generators/graders/comparator + Rex round-trip

# Live-Rex 4-tier OpenCode stress gate with live /health dashboard & spotlight OpenCode TUI (watch via: rex attach sparkles)
make test-opencode-stress-quick-rex     # Fast burst c4 + 1 cancel smoke test LIVE inside Rex session `sparkles`
make test-opencode-stress-rex SERVER_ARGS="--max-batch 8 --max-ctx 1048576 --kv-pages 90000 --prefix-ckpts 16 --kv-nvfp4 --gdn-state-bf16 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec"
```

Expected build output: **0 compiler warnings** and **0 `ptxas` local-memory spills** across all binaries.

### 3. One-Time Pre-Bake `PLEFP8` (`~2.8 s` Warm Startup!)

```bash
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin
```

### 4. Start the Turbo OpenAI-Compatible Serving Server (`build/sparkles_server`)

```bash
# Turbo 1M-Context OpenAI Server: Paged --kv-nvfp4 (90,000 pages = 1.44M tok in 56.23 GB!) + DFlash2 + --gdn-state-bf16!
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec \
  --max-batch 8 --max-ctx 1048576 --kv-pages 90000 --prefix-cache-slots 16 \
  --host 127.0.0.1 --port 8000

# High-concurrency c32 serving with AsyncSseWorker + --kv-nvfp4 + --gdn-state-bf16 (up to 739 agg tok/s SSE, 48.45-52.50 GB!)
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-batch 32 --max-ctx 16384 --kv-pages 24576 \
  --host 127.0.0.1 --port 8000
```

Supports `/v1/chat/completions` (streaming SSE & non-streaming, `<think>` reasoning separation, streaming partial JSON tool-call deltas, `stream_options.include_usage`), `/v1/completions`, `/v1/models`, and `/health` (including `"model_arch"`, `"kv_nvfp4"`, `"kv_fp8"`, `"gdn_state_bf16"`, `"batch_dflash2"`, `"protected_prefix_checkpoints"`, and `"gpu_allocated_gb"` telemetry). Pass `--arch qwen4` (or default `--arch auto` from `.q4gb10` header magic) to select the bespoke model backend.

### 5. Run Standalone CLI Benchmarks (`build/qwen4_engine`)

```bash
# QAT-native --kv-nvfp4 (-21.1% KL vs FP8) + --gdn-state-bf16 + NVFP4 DFlash2 SWITCH (143.6 tok/s mean!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# Real 1M-context (1,048,576) decode & needle retrieval in 52.07 GB GPU alloc (65.6 tok/s @ 1M!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 1048576 --prefill-chunk 4096 \
  --token-ids-file prompt_1m_ids.txt \
  --max-tokens 32 --bench

# Lossless batched c4 DFlash2 (2.48 ms INT8-TC drafter: 773.3 tok/s JSON / 440.5 code!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --batch 4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench-reps 3 --bench

# High-concurrency c32 with --gdn-state-bf16 (661.2 @ 128t / 719.7-728.7 @ 64t, -1.00 GB RAM!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --batch 32 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench-reps 3 --bench
```

---

## Architecture & Engineering Overview

| Subsystem | Key Design in Sparkles |
|---|---|
| **Container (`Q4GB10` v1 + `PLEFP8`)** | 256-byte aligned binary format ([`src/q4gb10_format.h`](src/q4gb10_format.h)) sharing ONE weight layout between decode GEMVs and cuBLASLt/SM121 prefill TCs (`128×4` swizzled UE4M3 NVFP4 scales, row-scaled FP8, full CRC32 verification) + pre-baked `PLEFP8` v1 (`--ple-fp8-file`, `~2.8 s` warm boot). |
| **Decode (`c1..c32`) & `--gdn-state-bf16`** | 128-bit vectorized NVFP4/FP8 GEMVs, `T<=2` SIMT fusions with PDL, SM121 TC `hc.up+hc_mix` (`T=3..32`), **coalesced 128B-cacheline `moe_reduce_shared_hc_tc_batch`**, **single-launch 2D-grid `gdn_ab_proj_bf16` (`B<=32`)**, lossless 4-plane pruned `lm_head`, and opt-in **`--gdn-state-bf16`** (BF16 recurrent state with 100% FP32 register math, `-1.00 GB` at `c32`, `c1=79.4`, `c32=661–729` engine / `601` live SSE). |
| **NVFP4 DFlash2 (`c1` & Batched `c2–c4`)** | Exact `RadixArk/Qwen4-35B-A3B-Dflash2` 5-layer parallel block-8 drafter in **NVFP4** with post-MLP `attn_hc` `d_mixed` tap, **SM121 INT8-TC (`m16n8k32.u8.s8`) 192-CTA batch pass-1 top-K + 2D-grid L2-hot FP8 GEMV (`2.54×` faster pass-1, `c4` draft `2.48 ms`)**, **CUDA 13.5 Conditional `SWITCH` verify graph (`kd=0..7` + 1-round-ahead async overlap)**, per-slot zero-VRAM `SuffixIndex`, and lossless batched `c2..c4` verify (`773.3` engine / `646.1` live SSE JSON). |
| **QAT-Native `--kv-nvfp4` & `1M` Context** | **`--kv-nvfp4`** (`VEC16_UE4M3` + FP32 head scale + SM121 TC `m16n8k16` GQA-8 decode, **`-21.1%` lower KL than FP8**, `75.35 tok/s` @ `128K`, **real `1M`-token needle PASS @ `65.60 tok/s` in `52.07 GB` GPU / `~57 GiB` RSS**), plus `--kv-fp8` + `--indexer-fp8` direct `page_table` GQA-8 & FP8-TC sparse prefill (`7,535 tok/s` 32K paged prefill, `74.16 tok/s` decode). |
| **Deterministic Ragged Prefill (`6.3–8.3K tok/s`)** | Ragged multi-request super-batching in **both standalone engine (`c4×2K = 8,274`) and paged `sparkles_server` (`c4×4K = 7,926`, `32K = 7,535`)**, L2-hot micro-tiled HC & GDN WY recurrence, expert-contiguous MoE mid, slice-major packed `2×32b u64` deterministic `int32` MoE atomics + split-N hot-expert worklist, and native SM121 FP8 TC sparse QSA. |
| **OpenAI Serving Engine (`sparkles_server`)** | Continuous batching + ragged paged chunked prefill, CoW paged KV (`16` tok/page) + **checkpoint-preserved speculative state (DFlash2 tap ring + MTP-1 KV/`tail_R`, `6.95×–8.73×` TTFT)** + `<think>`-stripped visible-key slot affinity, **live batched `c2–c4` DFlash2 + per-slot `SuffixIndex`** & **live batched `--mtp 1` (`c2–c8`)**, opt-in **`--gdn-state-bf16`**, on-GPU multi-CTA radix sampler, C++17 BPE + Jinja, and streaming partial JSON tool-call deltas. |

---

## Repository Layout

- [`src/core/`](src/core/) — Zero-overhead model-agnostic serving interfaces (`sparkles_backend.h`, `sparkles_tokenizer.h`, `sparkles_registry.{h,cpp}`, `sparkles_types.h`, `sm121_primitives.cuh`, `suffix_draft.h`; see [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md))
- [`src/models/qwen4/`](src/models/qwen4/) — Self-contained bespoke `Qwen4-35B-A3B` SM121a backend (`model.mk`, `ENABLE_QWEN4=1`):
  - `q4gb10_format.h`, `qwen4_config.h`, `qwen4_common.cuh`, `qwen4_kernels.h` — `Q4GB10` v1 & `PLEFP8` v1 binary formats, options, and kernel declarations
  - `kernels_decode.cu`, `kernels_moe.cu`, `kernels_gdn_ple.cu`, `kernels_qsa.cu`, `kernels_prefill_hc.cu`, `kernels_sampler.cu` — Bespoke SM121a NVFP4/FP8/BF16-TC kernels, tiled FP8-TC indexer, paged `--kv-nvfp4`, GPU radix sampler, & lossless stochastic rejection-sampling verification
  - `dflash2.{cu,h}`, `qwen4_engine.cu`, `qwen4_backend.{h,cpp}`, `qwen4_bpe.{h,cpp}`, `main.cu` — NVFP4 DFlash2 parallel drafter, CUDA 13.5 `SWITCH` graphs, `Qwen4Backend` adapter, BPE tokenizer, & standalone CLI
- [`src/sparkles_server.cpp`](src/sparkles_server.cpp), [`src/sparkles_scheduler.{h,cpp}`](src/sparkles_scheduler.cpp), [`src/sparkles_jinja.h`](src/sparkles_jinja.h), [`src/sparkles_json.h`](src/sparkles_json.h) — Strictly model-agnostic (`-Isrc` only, zero model includes!) OpenAI HTTP/SSE server, `AsyncSseWorker`, 2Q pinned prefix cache, backlog-aware SRPT ragged scheduler, Jinja engine, & JSON parser
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu), [`tests/test_serving_engine.cu`](tests/test_serving_engine.cu), [`tests/test_tokenizer_parity.py`](tests/test_tokenizer_parity.py), [`tests/test_server_e2e.py`](tests/test_server_e2e.py) — Full automated correctness (`11/11`), serving (`16/16`), tokenizer (`14/14`), & live E2E (`15/15`) test suites, plus Live-Rex 4-tier real-world OpenCode stress suite (`make test-opencode-stress-rex`)
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py) & [`tools/quant_helper.cu`](tools/quant_helper.cu) — GPU-accelerated MSE-optimal NVFP4 / FP8_ROW quantizer
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md), & [`docs/results_full.tsv`](docs/results_full.tsv) — HF model card, multi-model backend guide, & full Sprint 1–9C autoresearch ledger

---

## License & Credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
