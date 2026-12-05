# Sparkles: standalone Blackwell CUDA engine and OpenAI serving server for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and OpenAI-compatible HTTP/SSE serving server built from scratch for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). It separates model-agnostic serving code in `src/core/` from the model backend in `src/models/qwen4/` behind `SparklesBackend`, `SparklesTokenizer`, and `BackendRegistry` (`--arch qwen4`), with compiler-enforced `-Isrc`-only isolation for the serving shell.

The engine implements the full `qwen4_moe` hybrid architecture:
- 30 Gated DeltaNet (GDN) layers with opt-in `--gdn-state-bf16` recurrent state and single-launch `gdn_ab_proj_bf16` for `B<=32`.
- 10 Qwen Sparse Attention (QSA) layers with an online tiled SM121 FP8 Tensor-Core block-key indexer (`1M` prefill at `5,848 tok/s`, a `2.18x` speedup over Sprint 7C).
- QAT-native `--kv-nvfp4` KV cache in both standalone and paged `sparkles_server` modes (`1.76x` pure KV savings, `-21.1%` lower KL than FP8, serving real `1M`-context OpenCode agents in `57.32 GB` GPU memory with paged MTP-1 KV cache and tiered DFlash2 and MTP-1).
- 256-expert top-8 MoE with a shared expert and coalesced 128-byte-cacheline reduction, 4-stream Hyper-Connections (HC), and a Layer-1 PLE n-gram table.
- Automatic tiered speculative decoding (`DFlash2` for `B=1..4`, batched `MTP-1` for `B=5..16`, configurable via `--batch-mtp-cap`, and Fast Path B for `B>16`, opt-out via `--no-mtp-tier`) with paged MTP-1 KV cache (`-4.34 GB` at `1M`/`90,000` pages), L2-hot packed BF16-R MTP-1 prefill, lossless greedy, stochastic (`T>0`), and mixed GPU rejection sampling, EOS-bounded warm-slot preservation, and pre-captured CUDA 13.5 conditional `SWITCH` and MTP verify graphs (`lazy_graph_captures == 0`, `99.5%..99.8%` cold versus warm `T=0.6` parity).
- A 2Q pinned shared-prefix cache (`protected_prefix_checkpoints`), backlog-aware SRPT chunked prefill, a dedicated `epoll` and `eventfd` `AsyncSseWorker` with lock-free SPSC token rings, and Rex session orchestration (`TelemetryProxy.wait_quiescent()`, `DF2`/`MTP1`/`2Q`/`KV-NVFP4` headroom dashboard, and OpenCode spotlight TUI via `make test-opencode-stress-rex`).

Verification on the unified v1.0 build passes with zero compiler warnings, zero `ptxas` local-memory spills, `compute-sanitizer` zero-hazard certification (`0` errors, `0` warnings, `0` bytes leaked across `memcheck`, `initcheck`, and `racecheck`), `11/11` engine parity tests, `19/19` serving parity tests, `14/14` tokenizer parity tests, `17/17` live server E2E tests (`exit=0`), `7/7` plus `128K`, `256K`, `512K`, and real `1M` Needle-in-a-Haystack recall checks, `0` diffs (`SWITCH` versus eager), a `100%` pass 4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions, `412/412` valid tools, `lazy_graph_captures=0`, `-4.34 GB` VRAM at `1M`, `-25.9%` `256K c4` TTFT recovery, `3.52x` more `burst c32` MTP-1 steps), and a zero-regression baseline trace-diff (`1.77x` `burst c4` aggregate throughput, `2.05x` `128K c1` decode, `48.52 GB` GPU below conservative base).

- Code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` v1 checkpoints: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- DFlash2 drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Sprint 11C v1.0 highlights on NVIDIA DGX Spark GB10 (CUDA 13.5)

- **Paged MTP-1 KV cache (`-4.34 GB` at `1M`/`90,000` pages), L2-hot BF16-R MTP prefill, and `B=9..16` batched MTP-1 (Track 11A and Sprint 11C).**
  - Paging the MTP-1 KV cache onto the shared physical page table cuts `1M`-context (`90,000` NVFP4 pages, `max_batch=8`) GPU memory from `61.66 GB` to `57.32 GB` (`-4.34 GB`) and drops trace-diff peak GPU memory (`48.52 GB`) below the conservative non-speculative FP8 baseline (`48.97 GB`), with zero-copy prefix checkpoints up to `1M` and page-aligned CoW (`Serving Test 19`).
  - L2-hot packed BF16-R MTP-1 prefill and `7.7x` `cache_only` QSA prep eliminate redundant `BF16` to `FP32` residual copies and speed up cached multi-turn TTFT (`256K c4` TTFT p50 drops `-25.9%` from `0.897 s` to `0.664 s`; `1M c1` TTFT p50 drops `-13.8%` from `0.226 s` to `0.195 s`).
  - Extending automatic batched MTP-1 tiering from `B=5..8` to `B=5..16` (`--batch-mtp-cap`, opt-out via `--no-mtp-tier`) delivers `335.9 agg tok/s` on live mixed `c12` SSE (`E2E Test 17`, `cap=16`, `lazy_cap=0`) and increases live `burst c32` batched MTP-1 steps `3.52x` (`209` to `735`), raising `burst c32` aggregate throughput to `288.70 tok/s` (`+3.4%` over Sprint 10C) and per-request decode to `19.05 tok/s` (`+7.9%`).
- **`compute-sanitizer` v1.0 zero-hazard certification and CompileIQ PTXAS `.acf` audit (Track 11B and Sprint 11C).**
  - Track 11B's `compute-sanitizer --tool racecheck` audit caught a real P0 `__shared__` data race in `qsa_idx_select_expand_multiblock_kernel` (`kernels_qsa.cu:1355`) and Sprint 11C's exhaustive `kns=qsa` `racecheck` caught an intra-warp WAR hazard in `qsa_gqa8_d256_tc_nvfp4_body` (`kernels_qsa.cu:4336`). Commit `6345342` adds both barriers and certifies `0` errors, `0` warnings, and `0` bytes leaked across `memcheck` (`test_serving_engine` `19/19`, `test_engine_parity` `11/11`), `initcheck` (`19/19`), and `racecheck` (all `qsa` launches plus `mtp`, `gdn`, `moe`, `gemv`, `hc_`, `dflash`).
  - Evaluated all 24 `NVIDIA/CompileIQ` Helion Booster Pack PTXAS `.acf` controls across 5 hot `sm_121a` translation units with Debug-pack O0/O3 canary validation and `N=100` Welch t-test screening; none beat hand-tuned CUDA 13.5 `-O3` `sm_121a` kernels cleanly, so `0` `.acf` files are shipped (see [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md)).
- **Automatic DFlash2 (`B=1..4`) to batched MTP-1 (`B=5..16`) tiering and 0-lazy graph pre-capture (Sprints 10A to 11C).**
  - Passing `--dflash2` with `max_batch >= 5` enables built-in batched MTP-1 tiering automatically with no manual `--mtp 1` flag (`B=1..4` uses DFlash2 plus per-slot `SuffixIndex`, `B=5..16` uses batched MTP-1, and `B>16` uses Fast Path B; opt out with `--no-mtp-tier`).
  - Lazy per-slot pending-`R` MTP staging covers `B=1..4` and `B>16` at `~1 us/slot` with zero serial MTP decode cost at `c32`, while EOS-bounded accept preserves `100%` of warm slots across turns and full `B=1..max_batch` pre-capture holds `lazy_graph_captures == 0` across all 4 live Rex `opencode-stress` tiers and trace-diff (`Test 16` `c4 T=0.6` cold `316.3` versus warm `317.9 dec tok/s`, `99.5%` parity; `c8 mixed` `336.2 agg tok/s`).
- **Rex orchestration, drain barrier, and multi-model backend layout (`src/core/` and `src/models/qwen4/`).**
  - `TelemetryProxy.wait_quiescent()` prevents in-flight compaction and title-generation socket races before spotlight `opencode serve` teardown (`proxy_drain.quiescent == true`, `wire_sse_error_samples == []`).
  - `src/sparkles_scheduler.cpp` and `src/sparkles_server.cpp` compile with `-Isrc` only and include no model headers (`Test 13` pure paged-KV 32-token mock backend passes; see [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md)).
- **Online tiled SM121 FP8-TC indexer (`2.18x` faster `1M` prefill) and live paged `--kv-nvfp4`.**
  - The streaming tiled SM121 FP8-TC indexer (`qsa_idx_score_select_tiled_fp8_tc_kernel`, unpaged and paged) reaches `6,868 tok/s` prefill and `76.13 tok/s` decode at `128K`, `6,606 tok/s` and `73.83 tok/s` at `256K`, `6,287 tok/s` and `70.38 tok/s` at `512K`, and `5,847.6 tok/s` prefill (`2.18x` over Sprint 7C) and `67.04 tok/s` decode at real `1M` (`1,047,000` tokens). All 4 long-context needles pass (`M9X4V7KP` at `1M`).
  - Bit-exact paged `--kv-nvfp4` in `build/sparkles_server` gives `1.76x` pure KV savings, `1.72x` pool RAM savings, and `-21.1%` lower KL than FP8. `90,000` paged NVFP4 KV pages (`1.44M` live token capacity) serve real `1M`, `256K c4`, and `128K c8` OpenCode agents in `57.32 GB` GPU memory with paged MTP-1 and DFlash2 active.
- **4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions, `412/412` valid tools, `lazy_graph_captures=0`).**
  - `burst c32` with 4 mid-stream cancel probes: `32/32` pass and unittest, `289/289` valid tools, `250/252` prefix hits (`99.2%`, `t2_cache=5,890.3`, `2Q=16/16`), `409` DF2 and `735` MTP1 steps (`3.52x` MTP1 over 10C, `9,436/12,770` accepted, `73.9%`), `288.70 agg tok/s` (`+3.4%` over 10C) and `19.05 dec tok/s` (`+7.9%`), `ttft_p50=0.752 s` and `p95=5.250 s`, `lazy=0`, `proxy_drain=quiescent`, `53.29 GB` GPU, `0` 5xx errors, `0` parse errors, `0` leaks, `fd delta=0`, and `SIGTERM exit=0`.
  - `128K c8`: `8/8` pass, `76/76` tools, `38.24 tok/s` decode and `110.85 agg tok/s`, `7,307.9` T2 cache (`2Q=15/16`), `485` DF2 and `2,010` MTP1 steps (`16,454/19,713` accepted, `83.5%`), `57.32 GB` GPU (`-4.34 GB`), and `lazy=0`.
  - `256K c4`: `4/4` pass, `40/40` tools, `0.664 s` TTFT p50 (`-25.9%` recovery over 10C), `67.56 tok/s` decode (`+5.3%`) and `59.90 agg tok/s` (`+10.1%`), `6,478` T2 cache (`+20.8%`), `1,273` DF2 steps (`11,040/19,774` accepted, `55.8%`), `57.32 GB` GPU (`-4.34 GB`), and `lazy=0`.
  - Real `1M c1`: `1/1` pass, `944,028`-token prompt in `212.01 s` (`-12.8 s` faster than 10C), `7/7` tools, `0.195 s` TTFT p50 (`-13.8%`), `140.35 tok/s` decode (`153 tok/s` T2), `7,103` T2 cache (`2Q=16/16`), `1,095` DF2 steps (`3,049/5,371` accepted, `56.8%`), and `lazy=0`. All three long-context tiers run on a single `57.32 GB` `--kv-nvfp4` server (`-4.34 GB` versus 10C) with `0` 5xx errors, `0` parse errors, `0` leaks, `proxy_drain=quiescent`, `SIGTERM exit=0`, and Rex returned to `1 overview`.
  - Trace-diff (`--seed 42`) comparing conservative base (`--kv-fp8`, FP32-GDN, non-speculative) against Sprint 11C Turbo passes with zero quality regression (`100%` to `100%` task, unittest, and tool parity, `lazy=0`, `proxy_drain=quiescent`). `burst c4` runs in `42.45 s` wall time (`1.47x` faster than base), `73.26 dec tok/s` (`1.42x`), `1.77x` aggregate throughput, and `685` DF2 steps (`5,630` accepted). `128K c1` runs in `48.11 s` wall time (`1.39x` faster than base, `-6.66 s` faster than 10C), `155.75 dec tok/s` (`2.05x`), `1.58x` aggregate throughput, and `916` DF2 steps (`2,871` accepted) in `48.52 GB` GPU (`-0.44 GB` below conservative base and `-1.32 GB` below Sprint 10C).

---

## Verified 3-axis and live server solo benchmarks on NVIDIA DGX Spark (GB10)

All Sprint 8D through 11C measurements below ran uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5, cuBLASLt 13.10) on the unified `autoresearch/gb10-opt` build. That build passes with 0 warnings, 0 `ptxas` spills, `-Isrc`-only serving shell isolation, `compute-sanitizer` zero-hazard certification (`memcheck`, `initcheck`, `racecheck`), `test_layout_contract` PASS, `11/11` engine parity, `19/19` serving parity, `14/14` tokenizer parity, `17/17` live E2E (`exit=0`, `lazy_graph_captures=0`), `7/7` plus `128K`, `256K`, `512K`, and real `1M` needles, `0/6` diffs (`SWITCH` versus eager), and `4/4` live Rex `opencode-stress` tiers. Full Sprint 1 through 11C history is in [`docs/results_full.tsv`](docs/results_full.tsv).

### Axis 1: single-user (`c1`) decode, prefill, and ragged parallel prefill

| Engine / Recipe | Quantization and state | Speculation | `c1` decode (tok/s) | 4K / 8K / 32K / 128K / 1M prefill (tok/s) | Peak RAM | Boot (warm) |
|---|---|---|---:|---:|---:|---:|
| Sparkles `Recipe B+` (`--kv-fp8`) | NVFP4 exp/mid + FP8 prot/PLE/KV/Idx | `mtp=0` | `78.38` *(6p mean)* | `7,615` / `7,739` / `7,429` / `6,999` / n/a | `43.63 GB` | `~2.8 s` |
| Sparkles `Recipe B+` (`--kv-nvfp4 --gdn-state-bf16`) | Same + NVFP4 KV (`-21.1%` KL) + BF16 GDN | `mtp=0` | `79.37` *(up to `80.0`)* | n/a / `6,533` / `6,771` / `6,868` / `5,848` | `43.59 GB` | `~2.8 s` |
| Sparkles `Recipe B+` (`--mtp 1`) | `--kv-fp8 --indexer-fp8` | MTP=1 | `97.31` *(`1.809` acc, up to `109.9`)* | `7,615` / `7,739` / `7,429` / `6,999` / n/a | `43.65 GB` | `~2.8 s` |
| Sparkles `Recipe B+` (`DFlash2 INT8-TC+BF16-TC`) | `--kv-fp8` / `--kv-nvfp4` + BF16-GDN + Suffix | Adaptive (`1.56 ms`) | `147.92` / `149.95` mean (`291.8` JSON, `163.3` math) | `7,615` / `7,739` / `7,377` / `6,868` / `5,848` | `44.16 GB` | `~3.1 s` |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | n/a / `~6,110` / `~6,387` / n/a / n/a | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code | n/a / `~1,900` / `~4,300` / n/a / n/a | `~90 GiB` | `~525 s` |

#### Per-prompt `c1` decode (`Recipe B+`, `max_tokens=128`, warm reps, `--gdn-state-bf16` on Sprint 8D DFlash2)

| Prompt | `--kv-fp8` FP32 | `--kv-nvfp4` BF16-GDN | `--mtp 1` (`--kv-fp8`) | `DFlash2` (`--kv-fp8`, `1.562 ms`) | `DFlash2` (`--kv-nvfp4`, `1.581 ms`) |
|---|---:|---:|---:|---:|---:|
| `prose` | `78.5` | `79.2` | `92.3` | `101.3` | `103.7` |
| `code_cuda` | `78.1` | `79.2` | `103.4` | `121.0` | `142.6` |
| `math_reasoning` | `79.0` | `79.4` | `97.1` | `157.5` | `163.3` |
| `multilingual` | `78.3` | `80.0` | `90.0` | `109.5` | `137.4` |
| `tool_json` | `78.4` | `79.7` | `109.9` | `291.8` | `246.4` |
| `multiturn_chat` | `78.0` | `78.7` | `91.2` | `106.5` | `106.2` |
| **6-prompt mean** | **`78.38`** | **`79.37`** | **`97.31`** | **`147.92`** (`+88.7%`) | **`149.95`** (`+91.3%`, `0/6` diffs) |

### Axis 2: long-context scaling (`32K` to `1M`, tiled FP8-TC indexer and live paged `--kv-nvfp4`)

| Context and mode | Prefill (tok/s) | Decode (`--gdn-state-bf16`) | Speedup versus Sprint 7C | Peak GPU alloc | Needle / quality gate |
|---|---:|---:|---:|---:|---|
| `32K` (`32,814` tok) `--kv-nvfp4 --gdn-state-bf16` | `6,770.7` (`7,535` paged) | `77.88 tok/s` | `120.3` with DFlash2 | `48.26 GB` | `7/7` NVFP4 needles PASS (`-21.1%` KL) |
| `128K` (`130,000` tok) `--kv-nvfp4 --gdn-state-bf16` | `6,868.0` | `76.13 tok/s` | `+12.7%` prefill | `46.34 GB` | `1/1` 128K needle PASS (`NV4K128X`) |
| `256K` (`260,000` tok) `--kv-nvfp4 --gdn-state-bf16` | `6,606.1` | `73.83 tok/s` | New tiled FP8-TC | `47.6 GB` | `1/1` 256K needle PASS (`NV4K256Y`) |
| `512K` (`522,000` tok) `--kv-nvfp4 --gdn-state-bf16` | `6,287.0` | `70.38 tok/s` | New tiled FP8-TC | `49.2 GB` | `1/1` 512K needle PASS (`NV4K512Z`) |
| `1M` (`1,047,000` tok) `--kv-nvfp4 --gdn-state-bf16` | `5,847.6` | `67.04 tok/s` | `2.18x` prefill (`2,677` to `5,848`) | `52.07 GB` | `1/1` real 1M needle PASS (`M9X4V7KP`) |
| Live paged `sparkles_server` `1M` (`90,000` `--kv-nvfp4` pages, paged MTP-1) | `1.44M` tok KV pool | `140.35 tok/s` (`153` T2, `1m` OpenCode with DFlash2) | `-4.34 GB` versus 10C (`lazy=0`, `212.0 s` wall) | `57.32 GB` | `1/1` `1M`, `4/4` `256K`, `8/8` `128K` OpenCode PASS |

### Axis 3: concurrent scaling (`c4..c32`), batched speculation (`2.48 ms` INT8-TC drafter), and live OpenAI SSE

#### Standalone engine concurrent and batched `c4` DFlash2 (`Recipe B+`, warm)

| Concurrency (`prompts.json`, `128t` unless noted) | `mtp=0` FP32 GDN (`agg` / `user`) | `mtp=0` `--gdn-state-bf16` (`agg`, RAM delta) | `--kv-nvfp4 --gdn-state-bf16` / batched `--mtp 1` | Peak GPU RAM (FP32 / BF16) |
|---|---:|---:|---:|---:|
| `c4` (`128t`) | `165.51` (`41.38`) | `173.29` (`-0.13 GB`) | n/a | `44.00 / 43.87 GB` |
| `c8` (`128t`) | `226.95` (`28.37`) | `243.64` (`-0.24 GB`) | `mtp1`: `278.49` / BF16+`mtp1`: `287.63` | `44.50 / 44.26 GB` |
| `c16` (`128t` / `64t` single) | `323.99` (`20.25`) | `360.00` / `535.12` (`64t`) | NVFP4+BF16: `352.77` (`45.52 GB`) | `46.31 / 45.81 GB` |
| `c32` (`128t` / `64t`) | `553.67` (`17.30`) | `661.20` (`128t`) / `719.67..728.74` (`64t`) | NVFP4+BF16: `657.66` (`48.84 GB`, `-1.59 GB`) | `50.43 / 49.43 GB` (`-1.00 GB`) |

| Batched `c4` `--dflash2` (`256t`, SM121 INT8-TC `2.48..2.53 ms` draft) | `c4` FP32-GDN (`agg` / `user`, `draft_ms`) | `c4` `--gdn-state-bf16` (`agg` / `user`, `avg_acc`) | Gain versus Sprint 6D |
|---|---:|---:|---:|
| `tool_json` | `763.14` (`190.79`, `2.47 ms`) | `773.31 tok/s` (`193.33`, `7.455`, `0` diffs) | `+4.8%` |
| `code_cuda` | `390.17` (`97.54`, `2.53 ms`) | `440.53 tok/s` (`110.13`, `3.036`, `0` diffs) | `+6.8%` |
| `math_reasoning` | `289.09` (`72.27`, `2.56 ms`) | `365.24 tok/s` (`91.31`, `3.543`) | `+3.6%` |
| `prose` | `218.36` (`54.59`, `2.51 ms`) | `233.92 tok/s` (`58.48`, `1.945`) | `+5.5%` |

#### Live OpenAI serving server (`build/sparkles_server`, paged `--kv-nvfp4`)

| Live serving workload (`/v1/chat/completions` SSE) | Cold / baseline | Sprint 8D/10C Turbo SSE (`--kv-nvfp4 --gdn-state-bf16`) | Speedup / notes |
|---|---:|---:|---|
| Cold versus warm `c4` `--dflash2` (boot pre-capture `194.6 ms`) | Cold structured: `620.8 dec` (`500.5` wall); cold het: `245.7 dec` | Warm structured: `624.6 dec` (`575.8` wall); warm het: `246.1 dec` | `99.4%..99.8%` cold/warm dec parity, `4/4` exact |
| Live `c4` SSE `--dflash2 --kv-nvfp4` (`128t`, uncached) | `code: 276.3`, `prose: 245.3` | `json: 451.3 dec`, `math: 381.9 dec`, `code: 276.3`, `prose: 245.3` | `47.60 GB` GPU (`kv_nvfp4=true`, `batch_df2=true`) |
| Checkpoint multi-turn `~4.26K` (`--dflash2` / `--mtp 1`) | Cold TTFT `744..879 ms` | Warm `c1`: `101..107 ms` (`6.95x..8.73x`), `194.2 tok/s` DFlash2 | EOS-bounded DFlash2 preserves warm slots `100%` |
| Ragged paged prefill (`--prefill-chunk 8192`) | Sprint 6D `32K`: `5,383 tok/s` | `c4x2K = 7,341`, `c4x4K = 7,926`, `32K = 7,535 tok/s` (`74.16` dec) | `+40.0%` 32K paged recovery, `3/3` needles PASS |
| Live `c32` SSE (`AsyncSseWorker` + `--kv-nvfp4 --gdn-state-bf16`) | Cold uncached: `565.3` wall / `609.5` dec | Warm uncached: `611.5 dec` (`48.45 GB`, `50.5 ms` warmup); post-abort `c32`: `745.9 agg tok/s` | `17/17` E2E PASS (`exit=0`), `fd_delta=0`, `0` lingering servers |
| Auto tiering, paged MTP-1, and `B=9..16` (Sprint 11A/11C, `--kv-nvfp4`) | Cold `T>0` previously captured lazily and capped MTP-1 at `B=8` | `c4 T=0.6`: cold `316.3` vs warm `317.9 dec` (`99.5%`, `lazy=0`); `c8 mixed`: `336.2 agg tok/s` (`35` MTP-1 + `15` DF2); `c12 mixed`: `335.9 agg tok/s` (`49` MTP-1, `cap=16`, `47.23 GB`, `lazy=0`) | Auto `DFlash2 (B=1..4)` to `MTP-1 (B=5..16)`, paged MTP-1 KV, `lazy_graph_captures=0` |

### Axis 4: live Rex `opencode v2.4.5` 4-tier stress gate and baseline trace-diff (Sprint 11C v1.0)

All 4 tiers run `opencode` v2.4.5 coding agents inside Rex session `sparkles` (`make test-opencode-stress-rex`, `REX=1`, `--rex --watch-tui`) with `--kv-nvfp4 --gdn-state-bf16 --dflash2` and no manual `--mtp 1` flag. Agents execute real tools (`read`, `grep`, `glob`, `edit`, `write`, `shell`), automated sandbox `unittest`, anti-cheat, canary-leak grading, Turn-2 `--session <sid>` prefix-cache checks, `TelemetryProxy.wait_quiescent()` drain verification, spotlight OpenCode TUI monitoring, and `SIGTERM` shutdown checks.

| Tier (`--seed 42`) | Concurrency and server config | Task / unittest pass | Valid tool calls | Turn-2 `cache.read` avg (2Q prot) | TTFT p50 (vs 10C) | Decode / agg tok/s (vs 10C) | Active `DF2` / `MTP1` steps and acc | `lazy_cap` / drain / peak GPU / hygiene |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tier 1 (`burst`) | `c32` + 4 cancels (`--max-batch 32 --kv-pages 24576 --kv-nvfp4`) | `32/32` (`100%`) | `289/289` (`100%`) | `5,890.3` (`250/252`, `2Q=16/16`) | `0.752 s` (`p95=5.250 s`, `-3.3%`) | `19.05` (`+7.9%`) / `288.70` (`+3.4%`) | `409` DF2 / `735` MTP1 (`3.52x`), `9,436/12,770` (`73.9%`) | `0` / `quiescent` / `53.29 GB` / `0/0/0/exit=0` |
| Tier 2 (`128k`) | `c8` (`--max-batch 8 --max-ctx 1M --kv-pages 90000 --kv-nvfp4`) | `8/8` (`100%`) | `76/76` (`100%`) | `7,307.9` (`76/80`, `2Q=15/16`) | `0.522 s` | `38.24` / `110.85` | `485` DF2 / `2,010` MTP1, `16,454/19,713` (`83.5%`) | `0` / `quiescent` / `57.32 GB` (`-4.34 GB`) / `0/0/0/exit=0` |
| Tier 3 (`256k`) | `c4` (same `90,000`-page `1M` `--kv-nvfp4` server) | `4/4` (`100%`) | `40/40` (`100%`) | `6,478.0` (`+20.8%`, `31/32`, `2Q=16/16`) | `0.664 s` (`-25.9%`) | `67.56` (`+5.3%`) / `59.90` (`+10.1%`) | `1,273` DF2 / `0` MTP1, `11,040/19,774` (`55.8%`) | `0` / `quiescent` / `57.32 GB` (`-4.34 GB`) / `0/0/0/exit=0` |
| Tier 4 (`1m`) | `c1` (`944,028`-tok live prompt, `212.0 s` total, `-12.8 s`) | `1/1` (`100%`) | `7/7` (`100%`) | `7,103.0` (`2Q=16/16`) | `0.195 s` (`-13.8%`) | `140.35 tok/s` (`153` T2) | `1,095` DF2 / `0` MTP1, `3,049/5,371` (`56.8%`) | `0` / `quiescent` / `57.32 GB` (`-4.34 GB`) / `0/0/0/exit=0` |

#### Conservative base (`--kv-fp8`, FP32-GDN, non-speculative) versus Sprint 11C Turbo (`--kv-nvfp4`, `--gdn-state-bf16`, `--dflash2`) trace-diff (`--seed 42`)

| Tier | Verdict | Task and unittest parity | Tool validity | Wall time (base to 11C Turbo) | TTFT p50 (base to 11C Turbo) | Decode tok/s (base to 11C Turbo) | Agg speedup and active spec (`DF2`/`MTP1`) | `lazy_cap` / peak GPU |
|---|---|---|---|---:|---:|---:|---:|---:|
| `burst` (`c4`+1 cancel) | `PASS (0 reg)` | `100%` to `100%` (`4/4`) | `100%` to `100%` (`37` to `36`) | `62.42 s` to `42.45 s` (`1.47x`) | `0.277 s` to `0.502 s` | `51.48` to `73.26` (`1.42x`) | `1.77x` (`685` DF2 / `5,630` acc) | `0` / `48.52 GB` (`-0.44 GB` vs base) |
| `128k` (`c1`) | `PASS (0 reg)` | `100%` to `100%` (`1/1`) | `100%` to `100%` (`8` to `12`) | `66.97 s` to `48.11 s` (`1.39x`) | `0.235 s` to `0.277 s` | `76.15` to `155.75` (`2.05x`) | `1.58x` (`916` DF2 / `2,871` acc) | `0` / `48.52 GB` (`-0.44 GB` vs base) |

---

## Quick start

### 1. Requirements
- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU.
- CUDA Toolkit 13.5 (`/usr/local/cuda-13.5`, cuBLASLt 13.10+).
- A pre-quantized `.q4gb10` checkpoint from [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles) and the upstream `Qwen/Qwen4-35B-A3B` directory (for tokenizer files and one-time `--save-ple-fp8`), plus [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for `--dflash2`.

### 2. Build and run all parity suites

```bash
make clean && make -j8 all build/test_engine_parity build/sparkles_server build/test_serving_engine
make test          # 11/11 engine parity (incl. Test 10 --kv-nvfp4, Test 11 paged --kv-nvfp4 & 1.76x RAM savings)
make test-serving  # 19/19 serving parity (Tests 1-19 incl. paged MTP-1 CoW & B=16 Batched MTP-1)
python3 tests/test_tokenizer_parity.py  # 14/14 C++ BPE + Jinja chat template parity
python3 tests/test_server_e2e.py        # 17/17 live HTTP/SSE OpenAI server E2E (incl. Test 17 B=9..16 paged MTP-1)
make test-opencode-stress-selftest      # Pure-CPU verification of 4-tier OpenCode stress generators/graders/comparator + Rex round-trip

# Live-Rex 4-tier OpenCode stress gate with live /health dashboard & spotlight OpenCode TUI (watch via: rex attach sparkles)
make test-opencode-stress-quick-rex     # Fast burst c4 + 1 cancel smoke test LIVE inside Rex session `sparkles`
make test-opencode-stress-rex SERVER_ARGS="--max-batch 8 --max-ctx 1048576 --kv-pages 90000 --prefix-ckpts 16 --kv-nvfp4 --gdn-state-bf16 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec"
```

Expected build output has 0 compiler warnings and 0 `ptxas` local-memory spills across all binaries.

### 3. One-time pre-bake `PLEFP8` (`~2.8 s` warm startup)

```bash
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin
```

### 4. Start the OpenAI-compatible serving server (`build/sparkles_server`)

```bash
# Turbo 1M-Context OpenAI Server: Paged --kv-nvfp4 + Paged MTP-1 (90,000 pages = 1.44M tok in 57.32 GB!) + DFlash2 + --gdn-state-bf16!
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

The server exposes `/v1/chat/completions` (streaming SSE and non-streaming, `<think>` reasoning separation, streaming partial JSON tool-call deltas, `stream_options.include_usage`), `/v1/completions`, `/v1/models`, and `/health` (reporting `"model_arch"`, `"kv_nvfp4"`, `"kv_fp8"`, `"gdn_state_bf16"`, `"batch_dflash2"`, `"batch_mtp"`, `"batch_mtp_cap"`, `"lazy_graph_captures"`, `"protected_prefix_checkpoints"`, and `"gpu_allocated_gb"`). Pass `--arch qwen4` (or keep the default `--arch auto` from `.q4gb10` header magic) to select the model backend, `--batch-mtp-cap <N>` to cap batched MTP-1 concurrency (`2..16`), and `--no-mtp-tier` to disable automatic `B=5..16` batched MTP-1 tiering.

### 5. Run standalone CLI benchmarks (`build/qwen4_engine`)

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

## Architecture and engineering overview

| Subsystem | Design in Sparkles |
|---|---|
| Container (`Q4GB10` v1 and `PLEFP8`) | 256-byte aligned binary format ([`src/models/qwen4/q4gb10_format.h`](src/models/qwen4/q4gb10_format.h)) sharing one weight layout between decode GEMVs and cuBLASLt/SM121 prefill Tensor Cores (`128x4` swizzled UE4M3 NVFP4 scales, row-scaled FP8, full CRC32 verification) plus pre-baked `PLEFP8` v1 (`--ple-fp8-file`, `~2.8 s` warm boot). |
| Decode (`c1..c32`) and `--gdn-state-bf16` | 128-bit vectorized NVFP4 and FP8 GEMVs, `T<=2` SIMT fusions with PDL, SM121 TC `hc.up+hc_mix` (`T=3..32`), coalesced 128-byte-cacheline `moe_reduce_shared_hc_tc_batch`, single-launch 2D-grid `gdn_ab_proj_bf16` (`B<=32`), lossless 4-plane pruned `lm_head`, and opt-in `--gdn-state-bf16` (BF16 recurrent state with FP32 register math, `-1.00 GB` at `c32`, `c1=79.4`, `c32=661..729` engine and `601` live SSE). |
| NVFP4 DFlash2 (`c1` and batched `c2..c4`) | Exact `RadixArk/Qwen4-35B-A3B-Dflash2` 5-layer parallel block-8 drafter in NVFP4 with post-MLP `attn_hc` `d_mixed` tap, SM121 INT8-TC (`m16n8k32.u8.s8`) 192-CTA batch pass-1 top-K plus 2D-grid L2-hot FP8 GEMV (`2.54x` faster pass-1, `c4` draft `2.48 ms`), CUDA 13.5 conditional `SWITCH` verify graph (`kd=0..7` plus 1-round-ahead async overlap), per-slot zero-VRAM `SuffixIndex`, and lossless batched `c2..c4` verify (`773.3` engine and `646.1` live SSE JSON). |
| QAT-native `--kv-nvfp4` and `1M` context | `--kv-nvfp4` (`VEC16_UE4M3` plus FP32 head scale and SM121 TC `m16n8k16` GQA-8 decode, `-21.1%` lower KL than FP8, `75.35 tok/s` at `128K`, real `1M`-token needle PASS at `65.60 tok/s` in `52.07 GB` GPU and `~57 GiB` RSS), plus `--kv-fp8` and `--indexer-fp8` direct `page_table` GQA-8 and FP8-TC sparse prefill (`7,535 tok/s` 32K paged prefill, `74.16 tok/s` decode). |
| Deterministic ragged prefill (`6.3..8.3K tok/s`) | Ragged multi-request super-batching in both standalone engine (`c4x2K = 8,274`) and paged `sparkles_server` (`c4x4K = 7,926`, `32K = 7,535`), L2-hot micro-tiled HC and GDN WY recurrence, expert-contiguous MoE mid, slice-major packed `2x32b u64` deterministic `int32` MoE atomics plus split-N hot-expert worklist, and native SM121 FP8 TC sparse QSA. |
| OpenAI serving engine (`sparkles_server`) | Continuous batching and ragged paged chunked prefill, CoW paged KV (`16` tok/page), checkpoint-preserved speculative state (DFlash2 tap ring and MTP-1 KV/`tail_R`, `6.95x..8.73x` TTFT), `<think>`-stripped visible-key slot affinity, live batched `c2..c4` DFlash2 plus per-slot `SuffixIndex`, live batched `--mtp 1` (`c2..c8`), opt-in `--gdn-state-bf16`, on-GPU multi-CTA radix sampler, C++17 BPE and Jinja, and streaming partial JSON tool-call deltas. |

---

## Repository layout

- [`src/core/`](src/core/): Model-agnostic serving interfaces (`sparkles_backend.h`, `sparkles_tokenizer.h`, `sparkles_registry.{h,cpp}`, `sparkles_types.h`, `sm121_primitives.cuh`, `suffix_draft.h`; see [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md)).
- [`src/models/qwen4/`](src/models/qwen4/): Self-contained `Qwen4-35B-A3B` SM121a backend (`model.mk`, `ENABLE_QWEN4=1`):
  - `q4gb10_format.h`, `qwen4_config.h`, `qwen4_common.cuh`, `qwen4_kernels.h`: `Q4GB10` v1 and `PLEFP8` v1 binary formats, options, and kernel declarations.
  - `kernels_decode.cu`, `kernels_moe.cu`, `kernels_gdn_ple.cu`, `kernels_qsa.cu`, `kernels_prefill_hc.cu`, `kernels_sampler.cu`: SM121a NVFP4/FP8/BF16-TC kernels, tiled FP8-TC indexer, paged `--kv-nvfp4`, GPU radix sampler, and lossless stochastic rejection-sampling verification.
  - `dflash2.{cu,h}`, `qwen4_engine.cu`, `qwen4_backend.{h,cpp}`, `qwen4_bpe.{h,cpp}`, `main.cu`: NVFP4 DFlash2 parallel drafter, CUDA 13.5 `SWITCH` graphs, `Qwen4Backend` adapter, BPE tokenizer, and standalone CLI.
- [`src/sparkles_server.cpp`](src/sparkles_server.cpp), [`src/sparkles_scheduler.{h,cpp}`](src/sparkles_scheduler.cpp), [`src/sparkles_jinja.h`](src/sparkles_jinja.h), [`src/sparkles_json.h`](src/sparkles_json.h): Model-agnostic (`-Isrc`-only, zero model includes) OpenAI HTTP/SSE server, `AsyncSseWorker`, 2Q pinned prefix cache, backlog-aware SRPT ragged scheduler, Jinja engine, and JSON parser.
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu), [`tests/test_serving_engine.cu`](tests/test_serving_engine.cu), [`tests/test_tokenizer_parity.py`](tests/test_tokenizer_parity.py), [`tests/test_server_e2e.py`](tests/test_server_e2e.py): Automated engine parity (`11/11`), serving parity (`19/19`), tokenizer parity (`14/14`), and live E2E (`17/17`) suites, plus the live Rex 4-tier OpenCode stress suite (`make test-opencode-stress-rex`).
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py) and [`tools/quant_helper.cu`](tools/quant_helper.cu): GPU-accelerated MSE-optimal NVFP4 and `FP8_ROW` quantizer.
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md), [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md), and [`docs/results_full.tsv`](docs/results_full.tsv): Hugging Face model card, multi-model backend guide, `compute-sanitizer` v1.0 certification and CompileIQ audit, and full Sprint 1 through 11C autoresearch ledger.

---

## License and credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
