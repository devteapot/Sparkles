# Sparkles: standalone Blackwell CUDA engine and OpenAI serving server for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and OpenAI-compatible HTTP/SSE serving server built from scratch for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). It separates model-agnostic serving code in `src/core/` from the model backend in `src/models/qwen4/` behind `SparklesBackend`, `SparklesTokenizer`, and `BackendRegistry` (`--arch qwen4`), with compiler-enforced `-Isrc`-only isolation for the serving shell.

The engine implements the full `qwen4_moe` hybrid architecture:
- 30 Gated DeltaNet (GDN) layers with opt-in `--gdn-state-bf16` recurrent state and single-launch `gdn_ab_proj_bf16` for `B<=32`.
- 10 Qwen Sparse Attention (QSA) layers with an online tiled SM121 FP8 Tensor-Core block-key indexer (`1M` prefill at `5,848 tok/s`, a `2.18x` speedup over Sprint 7C).
- QAT-native `--kv-nvfp4` KV cache in both standalone and paged `sparkles_server` modes (`1.76x` pure KV savings, `-21.1%` lower KL than FP8, serving real `1M`-context OpenCode agents in `61.66 GB` GPU memory with tiered DFlash2 and MTP-1).
- 256-expert top-8 MoE with a shared expert and coalesced 128-byte-cacheline reduction, 4-stream Hyper-Connections (HC), and a Layer-1 PLE n-gram table.
- Automatic tiered speculative decoding (`DFlash2` for `B=1..4`, batched `MTP-1` for `B=5..8`, and Fast Path B for `B>8`, opt-out via `--no-mtp-tier`) with lossless greedy, stochastic (`T>0`), and mixed GPU rejection sampling, EOS-bounded warm-slot preservation, lazy pending-`R` MTP staging (`T=256` Tensor-Core prefill and flush), and pre-captured CUDA 13.5 conditional `SWITCH` and MTP verify graphs (`lazy_graph_captures == 0`, `99.8%` cold versus warm `T=0.6` parity).
- A 2Q pinned shared-prefix cache (`protected_prefix_checkpoints`), backlog-aware SRPT chunked prefill, a dedicated `epoll` and `eventfd` `AsyncSseWorker` with lock-free SPSC token rings, and Rex session orchestration (`TelemetryProxy.wait_quiescent()`, `DF2`/`MTP1`/`2Q`/`KV-NVFP4` headroom dashboard, and OpenCode spotlight TUI via `make test-opencode-stress-rex`).

Verification on the unified build passes with zero compiler warnings, zero `ptxas` local-memory spills, `11/11` engine parity tests, `18/18` serving parity tests, `14/14` tokenizer parity tests, `16/16` live server E2E tests (`exit=0`), `7/7` plus `128K`, `256K`, `512K`, and real `1M` Needle-in-a-Haystack recall checks, `0` diffs (`SWITCH` versus eager), a `100%` pass 4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions, `424/424` valid tools, `lazy_graph_captures=0`, `+58.1%` on `128K c8` decode, `+55.6%` on `256K c4` decode), and a zero-regression baseline trace-diff (`1.93x` `burst c4` wall time, `2.09x` `128K c1` decode).

- Code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` v1 checkpoints: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- DFlash2 drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Sprint 10C highlights on NVIDIA DGX Spark GB10 (CUDA 13.5)

- **Automatic DFlash2 (`B=1..4`) to batched MTP-1 (`B=5..8`) tiering (Track 10A and Sprint 10C).**
  - Passing `--dflash2` with `max_batch >= 5` enables built-in batched MTP-1 tiering automatically with no manual `--mtp 1` flag (`B=1..4` uses DFlash2 plus per-slot `SuffixIndex`, `B=5..8` uses batched MTP-1, and `B>8` uses Fast Path B; opt out with `--no-mtp-tier`).
  - Lazy per-slot pending-`R` MTP staging covers both `B=1..4` and `B=9..32` at `~1 us/slot` with zero serial MTP decode cost at `c32`. `T=256` Blackwell Tensor-Core MTP prefill and lazy flush reduce calls by `64x` compared to `T=4`.
  - EOS-bounded batched MTP-1 and `c1` MTP accept preserve `100%` of warm slots across turns, and per-slot DFlash2 tap ring sync across all tiers lets draining waves engage both tiers immediately (`Test 16` live `c8` mixed SSE reaches `338.1 agg tok/s` with `35` MTP-1 steps, `14` DF2 steps, and `79.4%` acceptance).
  - Pre-captured fused trunk, GPU rejection sampler, and post-accept CUDA 13.5 conditional `SWITCH` and MTP verify graphs, combined with 1-round-ahead async draft overlap on stochastic `c1` DFlash2 and full `B=1..max_batch` plain, stochastic, and speculative warmup pre-capture, reach `99.8%` cold versus warm `c4 T=0.6` decode parity (`316.1` versus `316.7 dec tok/s`) and `lazy_graph_captures == 0` across all 4 live Rex `opencode-stress` tiers and trace-diff.
- **Rex orchestration, drain barrier, and KV-NVFP4 concurrency tuning (Track 10B).**
  - `TelemetryProxy.wait_quiescent()` prevents in-flight compaction and title-generation socket races before spotlight `opencode serve` teardown (`proxy_drain.quiescent == true`, `wire_sse_error_samples == []`).
  - The Rex `/health` ANSI dashboard shows live `[kv_nvfp4]`, `[gdn_state_bf16]`, `[DF2]`, and `[MTP1]` badges, `DF2` versus `MTP1` step and acceptance breakdowns, `2Q` protected counts, and `128K`, `256K`, and `1M` KV page headroom. `auto_tier_concurrency()` confirms `90,000` NVFP4 pages fit `10..12x 128K`, `5..6x 256K`, and `1x 1M`. `summary.json` and `regression_report.md` include speculation and 2Q delta tables.
- **Zero-overhead multi-model backend layout (`src/core/` and `src/models/qwen4/`).**
  - Qwen4 SM121 kernels live in `src/models/qwen4/` (`ENABLE_QWEN4=1`, `model.mk`) behind a coarse-grained per-step `SparklesBackend`, `SparklesTokenizer`, and `BackendRegistry` (`--arch qwen4`, auto-detected from `.q4gb10` magic).
  - `src/sparkles_scheduler.cpp` and `src/sparkles_server.cpp` compile with `-Isrc` only and include no model headers (`Test 13` pure paged-KV 32-token mock backend passes; see [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md)).
- **Online tiled SM121 FP8-TC indexer (`2.18x` faster `1M` prefill) and live paged `--kv-nvfp4`.**
  - The streaming tiled SM121 FP8-TC indexer (`qsa_idx_score_select_tiled_fp8_tc_kernel`, unpaged and paged) reaches `6,868 tok/s` prefill and `76.13 tok/s` decode at `128K`, `6,606 tok/s` and `73.83 tok/s` at `256K`, `6,287 tok/s` and `70.38 tok/s` at `512K`, and `5,847.6 tok/s` prefill (`2.18x` over Sprint 7C) and `67.04 tok/s` decode at real `1M` (`1,047,000` tokens). All 4 long-context needles pass (`M9X4V7KP` at `1M`).
  - Bit-exact paged `--kv-nvfp4` in `build/sparkles_server` gives `1.76x` pure KV savings, `1.72x` pool RAM savings, and `-21.1%` lower KL than FP8. `90,000` paged NVFP4 KV pages (`1.44M` live token capacity) serve real `1M`, `256K c4`, and `128K c8` OpenCode agents in `61.66 GB` GPU memory with 8-slot batched MTP-1 and DFlash2 active.
- **4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions, `424/424` valid tools, `lazy_graph_captures=0`).**
  - `burst c32` with 4 mid-stream cancel probes: `32/32` pass and unittest, `301/301` valid tools, `262/263` prefix hits (`99.6%`, `t2_cache=5,890.7`, `+5.0%`, `2Q=15/16`), `531` DF2 and `209` MTP1 steps (`4,278/6,701` accepted, `63.8%`, `3.72x` over 9C), `279.24 agg tok/s` (`+13.6%` over 9C) and `17.65 dec tok/s`, `ttft_p50=0.731 s` and `p95=5.428 s`, `lazy=0`, `proxy_drain=quiescent`, `53.32 GB` GPU, `0` 5xx errors, `0` parse errors, `0` leaks, `fd delta=0`, and `SIGTERM exit=0`.
  - `128K c8`: `8/8` pass, `79/79` tools, `46.20 tok/s` decode (`+58.1%`) and `113.12 agg tok/s` (`+10.3%`), `7,945` T2 cache (`+6.5%`), `1,605` DF2 and `1,953` MTP1 steps (`19,874` accepted, `76.8%`, `56.5x` over 9C), and `lazy=0`.
  - `256K c4`: `4/4` pass, `29/29` tools, `64.15 tok/s` decode (`+55.6%`, up to `108` T2) and `54.41 agg tok/s` (`+4.9%`), `1,010` DF2 steps (`9,823` accepted, `58.9%`), and `lazy=0`.
  - Real `1M c1`: `1/1` pass, `943,621`-token prompt, `15/15` tools, `0.226 s` TTFT p50, `149.37 tok/s` decode (`+5.5%`), `9,155` T2 cache (`+29.2%`), `1,478` DF2 steps (`3,733` accepted), and `lazy=0`. All three long-context tiers run on a single `61.66 GB` `--kv-nvfp4` server with `0` 5xx errors, `0` parse errors, `0` leaks, `proxy_drain=quiescent`, `SIGTERM exit=0`, and Rex returned to `1 overview`.
  - Trace-diff (`--seed 42`) comparing conservative base (`--kv-fp8`, FP32-GDN, non-speculative) against Sprint 10C Turbo passes with zero quality regression (`100%` to `100%` task, unittest, and tool parity, `lazy=0`, `proxy_drain=quiescent`). `burst c4` runs in `32.31 s` wall time (`1.93x` faster than base), `83.26 dec tok/s` (`1.62x`), `1.56x` aggregate throughput, and `520` DF2 steps (`3,697` accepted). `128K c1` runs in `54.77 s` wall time (`1.22x`), `159.39 dec tok/s` (`2.09x`, `164` T2), `1.79x` aggregate throughput, and `1,159` DF2 steps (`3,731` accepted) in `49.84 GB` GPU at 2x `max_batch`.

---

## Verified 3-axis and live server solo benchmarks on NVIDIA DGX Spark (GB10)

All Sprint 8D through 10C measurements below ran uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5, cuBLASLt 13.10) on the unified `autoresearch/gb10-opt` build. That build passes with 0 warnings, 0 `ptxas` spills, `-Isrc`-only serving shell isolation, `test_layout_contract` PASS, `11/11` engine parity, `18/18` serving parity, `14/14` tokenizer parity, `16/16` live E2E (`exit=0`, `lazy_graph_captures=0`), `7/7` plus `128K`, `256K`, `512K`, and real `1M` needles, `0/6` diffs (`SWITCH` versus eager), and `4/4` live Rex `opencode-stress` tiers. Full Sprint 1 through 10C history is in [`docs/results_full.tsv`](docs/results_full.tsv).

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
| Live paged `sparkles_server` `1M` (`90,000` `--kv-nvfp4` pages) | `1.44M` tok KV pool | `149.37 tok/s` (`1m` OpenCode with DFlash2) | Real `1M` live HTTP/SSE (`lazy=0`) | `61.66 GB` | `1/1` `1M`, `4/4` `256K`, `8/8` `128K` OpenCode PASS |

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
| Live `c32` SSE (`AsyncSseWorker` + `--kv-nvfp4 --gdn-state-bf16`) | Cold uncached: `565.3` wall / `609.5` dec | Warm uncached: `611.5 dec` (`48.45 GB`, `50.5 ms` warmup); post-abort `c32`: `743.4 agg tok/s` | `16/16` E2E PASS (`exit=0`), `fd_delta=0`, `0` lingering servers |
| Auto tiering and stochastic pre-capture (Sprint 10A/10C, `--kv-nvfp4`) | Cold `T>0` previously captured lazily and fell back to non-spec at `B=5..8` | `c4 T=0.6`: cold `316.1` vs warm `316.7 dec` (`99.8%`, `lazy=0`); `c8 mixed`: `338.1 agg tok/s` (`35` MTP-1 + `14` DF2, `79.4%` acc); `c1 T=0.6 = 151.0 dec` | Auto `DFlash2 (B=1..4)` to `MTP-1 (B=5..8)`, `lazy_graph_captures=0`, EOS-bounded warm slots |

### Axis 4: live Rex `opencode v2.4.5` 4-tier stress gate and baseline trace-diff (Sprint 10C)

All 4 tiers run `opencode` v2.4.5 coding agents inside Rex session `sparkles` (`make test-opencode-stress-rex`, `REX=1`, `--rex --watch-tui`) with `--kv-nvfp4 --gdn-state-bf16 --dflash2` and no manual `--mtp 1` flag. Agents execute real tools (`read`, `grep`, `glob`, `edit`, `write`, `shell`), automated sandbox `unittest`, anti-cheat, canary-leak grading, Turn-2 `--session <sid>` prefix-cache checks, `TelemetryProxy.wait_quiescent()` drain verification, spotlight OpenCode TUI monitoring, and `SIGTERM` shutdown checks.

| Tier (`--seed 42`) | Concurrency and server config | Task / unittest pass | Valid tool calls | Turn-2 `cache.read` avg (2Q prot) | TTFT p50 | Decode / agg tok/s (vs 9C) | Active `DF2` / `MTP1` steps and acc | `lazy_cap` / drain / peak GPU / hygiene |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tier 1 (`burst`) | `c32` + 4 cancels (`--max-batch 32 --kv-pages 24576 --kv-nvfp4`) | `32/32` (`100%`) | `301/301` (`100%`) | `5,890.7` (`+5.0%`, `262/263`, `2Q=15/16`) | `0.731 s` | `17.65` / `279.24` (`+13.6%`) | `531` DF2 / `209` MTP1, `4,278/6,701` (`63.8%`, `3.72x`) | `0` / `quiescent` / `53.32 GB` / `0/0/0/exit=0` |
| Tier 2 (`128k`) | `c8` (`--max-batch 8 --max-ctx 1M --kv-pages 90000 --kv-nvfp4`) | `8/8` (`100%`) | `79/79` (`100%`) | `7,945.0` (`+6.5%`, `80/81`, `2Q=15/16`) | `0.490 s` | `46.20` (`+58.1%`) / `113.12` (`+10.3%`) | `1,605` DF2 / `1,953` MTP1, `19,874/25,887` (`76.8%`, `56.5x`) | `0` / `quiescent` / `61.66 GB` / `0/0/0/exit=0` |
| Tier 3 (`256k`) | `c4` (same `90,000`-page `1M` `--kv-nvfp4` server) | `4/4` (`100%`) | `29/29` (`100%`) | `5,362.2` (`26/27`, `2Q=16/16`) | `0.897 s` | `64.15` (`+55.6%`) / `54.41` (`+4.9%`) | `1,010` DF2 / `0` MTP1, `9,823/16,693` (`58.9%`, `5.6x`) | `0` / `quiescent` / `61.66 GB` / `0/0/0/exit=0` |
| Tier 4 (`1m`) | `c1` (`943,621`-tok live prompt, `224.8 s` total) | `1/1` (`100%`) | `15/15` (`100%`) | `9,155.0` (`+29.2%`, `2Q=15/16`) | `0.226 s` | `149.37 tok/s` (`+5.5%`) | `1,478` DF2 / `0` MTP1, `3,733/6,930` (`53.9%`) | `0` / `quiescent` / `61.66 GB` / `0/0/0/exit=0` |

#### Conservative base (`--kv-fp8`, FP32-GDN, non-speculative) versus Sprint 10C Turbo (`--kv-nvfp4`, `--gdn-state-bf16`, `--dflash2`) trace-diff (`--seed 42`)

| Tier | Verdict | Task and unittest parity | Tool validity | Wall time (base to 10C Turbo) | TTFT p50 (base to 10C Turbo) | Decode tok/s (base to 10C Turbo) | Agg speedup and active spec (`DF2`/`MTP1`) | `lazy_cap` / peak GPU |
|---|---|---|---|---:|---:|---:|---:|---:|
| `burst` (`c4`+1 cancel) | `PASS (0 reg)` | `100%` to `100%` (`4/4`) | `100%` to `100%` (`37` to `34`) | `62.42 s` to `32.31 s` (`1.93x`) | `0.277 s` to `0.478 s` | `51.48` to `83.26` (`1.62x`) | `1.56x` (`520` DF2 / `3,697` acc) | `0` / `49.84 GB` |
| `128k` (`c1`) | `PASS (0 reg)` | `100%` to `100%` (`1/1`) | `100%` to `100%` (`8` to `10`) | `66.97 s` to `54.77 s` (`1.22x`) | `0.235 s` to `0.276 s` | `76.15` to `159.39` (`2.09x`) | `1.79x` (`1,159` DF2 / `3,731` acc) | `0` / `49.84 GB` |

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
make test-serving  # 18/18 serving parity (Tests 1-16 + Tests 17-18 automatic DF2->MTP1 tiering & 0-lazy pre-capture)
python3 tests/test_tokenizer_parity.py  # 14/14 C++ BPE + Jinja chat template parity
python3 tests/test_server_e2e.py        # 16/16 live HTTP/SSE OpenAI server E2E (incl. Test 16 tiered DF2->MTP1 + 0 lazy captures)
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

The server exposes `/v1/chat/completions` (streaming SSE and non-streaming, `<think>` reasoning separation, streaming partial JSON tool-call deltas, `stream_options.include_usage`), `/v1/completions`, `/v1/models`, and `/health` (reporting `"model_arch"`, `"kv_nvfp4"`, `"kv_fp8"`, `"gdn_state_bf16"`, `"batch_dflash2"`, `"batch_mtp"`, `"lazy_graph_captures"`, `"protected_prefix_checkpoints"`, and `"gpu_allocated_gb"`). Pass `--arch qwen4` (or keep the default `--arch auto` from `.q4gb10` header magic) to select the model backend, and pass `--no-mtp-tier` to disable automatic `B=5..8` batched MTP-1 tiering.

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
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu), [`tests/test_serving_engine.cu`](tests/test_serving_engine.cu), [`tests/test_tokenizer_parity.py`](tests/test_tokenizer_parity.py), [`tests/test_server_e2e.py`](tests/test_server_e2e.py): Automated engine parity (`11/11`), serving parity (`18/18`), tokenizer parity (`14/14`), and live E2E (`16/16`) suites, plus the live Rex 4-tier OpenCode stress suite (`make test-opencode-stress-rex`).
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py) and [`tools/quant_helper.cu`](tools/quant_helper.cu): GPU-accelerated MSE-optimal NVFP4 and `FP8_ROW` quantizer.
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md), and [`docs/results_full.tsv`](docs/results_full.tsv): Hugging Face model card, multi-model backend guide, and full Sprint 1 through 10C autoresearch ledger.

---

## License and credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
