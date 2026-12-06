# Sparkles: standalone Blackwell CUDA engine and OpenAI serving server for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and OpenAI-compatible HTTP/SSE serving server built from scratch for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). It separates model-agnostic serving code in `src/core/` from the model backend in `src/models/qwen4/` behind `SparklesBackend`, `SparklesTokenizer`, and `BackendRegistry` (`--arch qwen4`), with compiler-enforced `-Isrc`-only isolation for the serving shell.

The engine implements the full `qwen4_moe` hybrid architecture:
- 30 Gated DeltaNet (GDN) layers with opt-in `--gdn-state-bf16` recurrent state, 256-token L2-resident prefill strips with `ldmatrix` Gram computation, single-launch `gdn_ab_proj_bf16` for `B<=32`, and `T=1` PDL mega-GEMV fusion (`gdn_fused_qkvzab_t1`).
- 10 Qwen Sparse Attention (QSA) layers with an online tiled SM121 FP8 Tensor-Core block-key indexer, 2-level `G=16` FP8 coarse-to-fine `>128K` indexing (`1M` prefill at `6,596 tok/s`, a `2.46x` speedup over Sprint 7C, and `+12.8%` over v1.0.0), and `T=1` PDL mega-GEMV fusion (`qsa_fused_qkvi_t1`).
- QAT-native `--kv-nvfp4` KV cache in both standalone and paged `sparkles_server` modes (`1.76x` pure KV savings, `-21.1%` lower KL than FP8, serving real `1M`-context OpenCode agents in `57.38 GB` GPU memory with paged MTP-1 KV cache and tiered DFlash2 and MTP-1).
- 256-expert top-8 MoE with a shared expert, Block=512 double-buffered SM121 `OMMA.SF.16864` W4A4 MoE prefill with L2 pinning, coalesced 128-byte-cacheline decode reduction, 4-stream Hyper-Connections (HC) with `HC_L2_STRIP=768` and 256-bit `hc_up_scale_mix_fused`, and a Layer-1 PLE n-gram table with fused `T=1` key+val projection (`ple_fused_kv_t1`).
- Automatic tiered speculative decoding (`DFlash2` for `B=1..4`, batched `MTP-1` for `B=5..16`, configurable via `--batch-mtp-cap`, and Fast Path B for `B>16`, opt-out via `--no-mtp-tier`) with `1.30 ms` `c1` drafting (1-bit sign-plane INT8-TC Pass-1 and high-occupancy Stage-2), 23-node lossless inline-fork DFS tree verification (`T<=16`, 2 GDN register checkpoints) on a dedicated 16-branch CUDA 13.5 conditional `SWITCH` graph, paged MTP-1 KV cache (`-4.34 GB` at `1M`/`90,000` pages), lossless greedy, stochastic (`T>0`), and mixed GPU rejection sampling, EOS-bounded warm-slot preservation, and pre-captured verify graphs (`lazy_graph_captures == 0`).
- A 2Q pinned shared-prefix cache (`protected_prefix_checkpoints`), backlog-aware SRPT chunked prefill, a dedicated `epoll` and `eventfd` `AsyncSseWorker` with lock-free SPSC token rings, and Rex session orchestration (`TelemetryProxy.wait_quiescent()`, `DF2`/`MTP1`/`2Q`/`KV-NVFP4` headroom dashboard, and OpenCode spotlight TUI via `make test-opencode-stress-rex`).

Verification on the unified v1.1.0 build passes with zero compiler warnings, zero `ptxas` local-memory spills, `compute-sanitizer` zero-hazard re-certification (`0` errors, `0` warnings, `0` bytes leaked across `memcheck`, `initcheck`, and `racecheck`), `11/11` engine parity tests, `19/19` serving parity tests, `14/14` tokenizer parity tests, `17/17` live server E2E tests (`exit=0`, `c12_mixed = 361.0 agg tok/s`), `7/7` plus `128K`, `256K`, `512K`, and real `1M` Needle-in-a-Haystack recall checks, `5/5` bit-exact 8K prefill determinism, `0/6` diffs (`SWITCH` versus eager on both `--kv-nvfp4` and `--kv-fp8`), a `100%` pass 4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions, `396/396` valid tools, `lazy_graph_captures=0`, real `1M c1` in `197.4 s` at `157.14 dec tok/s`), and a zero-regression baseline trace-diff (`1.86x` `burst c4` decode at `95.67 tok/s`, `2.15x` `128K c1` decode at `163.70 tok/s`, `1.98x` `128K` aggregate throughput, `48.59 GB` GPU below conservative base).

- Code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` v1 checkpoints: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- DFlash2 drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Sprint 12D v1.1.0 highlights on NVIDIA DGX Spark GB10 (CUDA 13.5)

- **W4A4 SM121 `OMMA.SF.16864` MoE prefill, 256-token GDN L2 strips, and `HC_L2_STRIP=768` (`9,310 tok/s` ragged `c4x2K`, Track 12A).**
  - Block=512 double-buffered SM121 `OMMA.SF.16864` W4A4 MoE prefill with L2 pinning, 256-token whole-GDN L2-resident prefill strips with `ldmatrix` Gram computation, and `HC_L2_STRIP=768` with 256-bit `hc_up_scale_mix_fused` and `L2::evict_first`/`st.cs` streaming lift standalone prefill to `9,310.0 tok/s` on ragged `c4x2K`, `8,367.0 tok/s` on ragged `c4x4K`, `8,106` / `8,287` / `7,751 tok/s` at `4K` / `8K` / `32K` (`--kv-nvfp4`), and `7,734` / `8,392` / `8,265` / `7,518 tok/s` at `4K` / `8K` / `32K` / `128K` (`--kv-fp8`, `+11.3%` at `32K`).
  - HF 112-position quality improves to `kl_mean = 0.2989` (`-0.0136` lower KL than `v1.0.0`'s `0.3125`, `delta_nll = +0.0061`, `top1_agree = 90.18%`, `qsa_boundary_2500` `100.0%` top-1) with `5/5` bit-exact 8K prefill determinism (`sha256 2082a76c...`).
- **23-node lossless DFS tree verify and `1.30 ms` 1-bit INT8-TC DFlash2 drafting (`164.15 tok/s` `c1` mean, Track 12B).**
  - 1-bit sign-plane INT8-TC Pass-1 and high-occupancy Stage-2 cut `c1` draft latency from `1.58 ms` to `1.30 ms` (`-17.5%`), and `c4` `tool_json` reaches `849.80 agg tok/s` (`212.45 tok/s/user`, `2.22 ms` draft, `+9.9%` over v1.0.0).
  - 23-node inline-fork DFS tree verification (`T<=16`, 2 GDN register checkpoints) on a dedicated 16-branch CUDA 13.5 conditional `SWITCH` graph raises `c1` DFlash2 6-prompt mean (`256t`, `--kv-nvfp4 --gdn-state-bf16`) to `164.15 tok/s` (`+9.5%` over v1.0.0's `149.95`: `math_reasoning = 193.5`, `code_cuda = 164.9`, `tool_json = 271.8` on NVFP4 and `292.9` on FP8, `32K` needle `126.1 tok/s` with `3/3` codes), with `0/6` `SWITCH` versus eager diffs on both `--kv-nvfp4` and `--kv-fp8`.
  - On the apples-to-apples `400`-token `code_cuda` benchmark (`--kv-nvfp4 --gdn-state-bf16 --dflash2-nvfp4 --dflash2-adaptive --suffix-spec`), Sparkles reaches `161.30 tok/s` at `c1` (`44.26 GB`, `~3.1 s` boot) and `419.00 agg tok/s` (`104.75/user`, `44.79 GB`) at `c4`.
- **2-level `G=16` FP8 coarse-to-fine `>128K` indexer and `T=1` PDL mega-GEMV fusion (`81.19 tok/s` plain `c1`, `6,596 tok/s` `1M` prefill, Track 12C).**
  - Fusing `QSA Q+K+V+IQK`, `GDN QKV+Z+A+B`, and `PLE key+val` into `T=1` PDL mega-GEMVs cuts 88 launches per token and pushes plain `c1` `--kv-nvfp4 --gdn-state-bf16` 6-prompt mean to `81.19 tok/s` (`80.56..83.20` across all 6 prompts, `+2.3%` over v1.0.0's `79.37`) and FP32-GDN to `79.34 tok/s`.
  - Pairing Track 12C's 2-level `G=16` FP8 coarse-to-fine `>128K` indexer (`+34 MB` at `1M`, `52.10 GB` peak GPU) with Track 12A's W4A4/L2 prefill boosts real `1M` (`1,047,000` tokens) prefill to `6,595.6 tok/s` (`158.7 s`, `+12.8%` over v1.0.0's `5,847.6`, `2.46x` over Sprint 7C) and sustained 64-token `1M` decode to `69.04 tok/s` (`+3.0%` over `67.04`), with `4/4` long-context needles passing (`128K NV4K128X`, `256K NV4K256Y`, `512K NV4K512Z`, `1M M9X4V7KP`).
- **`compute-sanitizer` v1.1.0 zero-hazard re-certification and live Rex 4-tier `opencode v2.4.5` stress gate.**
  - Re-certified `0` errors, `0` warnings, and `0` bytes leaked across `memcheck` (`test_serving_engine` `19/19`, `test_engine_parity` `11/11`), `initcheck` (`19/19`), and `racecheck` (`kns=qsa` all launches, `moe`, `gdn`, `hc_`, `dflash`, `mtp`, `fused`, plus `c1` DFlash2 tree `--kv-nvfp4 --no-graph` and `c1` fused `T=1`; see [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md)).
  - Live Rex 4-tier `opencode-stress` (`45/45` sessions, `396/396` valid tools, `lazy_graph_captures=0`, `proxy_drain=quiescent`, `0` 5xx/parse/leaks, `fd_delta=0`, `SIGTERM exit=0`): `burst c32` reaches `0.691 s` TTFT p50 (`-8.1%` vs v1.0.0) and `21.04 dec tok/s` (`+10.4%`); `128K c8` hits `118.56 agg tok/s` (`+7.0%`, `87.1%` spec accept); real `1M c1` (`944,122`-token prompt) finishes in `197.39 s` (`-14.62 s` vs v1.0.0, under 200 s) at `157.14 dec tok/s` (`+12.0%`) on a single `57.38 GB` `--kv-nvfp4` server.
  - Trace-diff (`--seed 42`) against conservative base (`--kv-fp8`, FP32-GDN, non-speculative) passes with zero quality regression (`100%` to `100%` task, unittest, and tool parity, `lazy=0`): `burst c4` reaches `95.67 dec tok/s` (`1.86x` vs base, `+30.6%` vs v1.0.0, `0.351 s` TTFT p50) and `128K c1` reaches `163.70 dec tok/s` (`2.15x` vs base, `1.98x` agg, `0.256 s` TTFT p50) in `48.59 GB` GPU (`-0.38 GB` below base).

---

## Verified 3-axis and live server solo benchmarks on NVIDIA DGX Spark (GB10)

All Sprint 12D v1.1.0 measurements below ran uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5, cuBLASLt 13.10) on the unified `autoresearch/gb10-opt` build. That build passes with 0 warnings, 0 `ptxas` spills, `-Isrc`-only serving shell isolation, `compute-sanitizer` v1.1.0 zero-hazard certification (`memcheck`, `initcheck`, `racecheck`), `test_layout_contract` PASS, `11/11` engine parity, `19/19` serving parity, `14/14` tokenizer parity, `17/17` live E2E (`exit=0`, `lazy_graph_captures=0`), `7/7` plus `128K`, `256K`, `512K`, and real `1M` needles, `5/5` bit-exact 8K prefill determinism, `0/6` diffs (`SWITCH` versus eager on both `--kv-nvfp4` and `--kv-fp8`), and `4/4` live Rex `opencode-stress` tiers. Full Sprint 1 through 12D history is in [`docs/results_full.tsv`](docs/results_full.tsv).

### Axis 1: single-user (`c1`) decode, prefill, ragged parallel prefill, and `400t` code crown

| Engine / Recipe | Quantization and state | Speculation | `c1` decode (tok/s) | 4K / 8K / 32K / 128K / 1M prefill (tok/s) | Peak RAM | Boot (warm) |
|---|---|---|---:|---:|---:|---:|
| Sparkles `Recipe B+` (`--kv-fp8`) | NVFP4 exp/mid + FP8 prot/PLE/KV/Idx | `mtp=0` | `78.38` *(v1.0 6p)* | `7,734` / `8,392` / `8,265` / `7,518` / n/a | `43.63 GB` | `~2.8 s` |
| Sparkles `Recipe B+` (`--kv-nvfp4 --gdn-state-bf16`) | Same + NVFP4 KV (`-21.1%` KL) + BF16 GDN + `T=1` mega-GEMV | `mtp=0` | `81.19` *(`80.6..83.2`)* | `8,106` / `8,287` / `7,751` / `7,144` / `6,596` | `43.59 GB` | `~2.8 s` |
| Sparkles `Recipe B+` (`--mtp 1`) | `--kv-fp8 --indexer-fp8` | MTP=1 | `97.31` *(`1.809` acc, up to `109.9`)* | `7,734` / `8,392` / `8,265` / `7,518` / n/a | `43.65 GB` | `~2.8 s` |
| Sparkles `Recipe B+` (`DFlash2` 23-node DFS tree) | `--kv-fp8` / `--kv-nvfp4` + BF16-GDN + Suffix | Adaptive tree (`1.30 ms`) | `158.52` / `164.15` mean (`292.9` JSON, `193.5` math, `161.3` `400t` code) | `9,310` ragged `c4x2K`, `8,367` `c4x4K`, `6,596` `1M` | `44.26 GB` | `~3.1 s` |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | n/a / `~6,110` / `~6,387` / n/a / n/a | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code (`400t`) | n/a / `~1,900` / `~4,300` / n/a / n/a | `~90 GiB` | `~525 s` |

#### Per-prompt `c1` decode (`Recipe B+`, warm reps, v1.1.0 unified build)

| Prompt | `--kv-nvfp4` FP32-GDN (`128t`) | `--kv-nvfp4` BF16-GDN (`128t`) | `DFlash2` 23-node tree (`--kv-fp8`, `256t`, `1.31 ms`) | `DFlash2` 23-node tree (`--kv-nvfp4`, `256t`, `1.30 ms`) |
|---|---:|---:|---:|---:|
| `prose` | `78.91` | `80.59` | `102.92` | `107.72` |
| `code_cuda` | `79.93` | `80.74` | `153.60` | `164.92` (`161.30` at `400t`) |
| `math_reasoning` | `79.65` | `81.36` | `167.67` | `193.52` |
| `multilingual` | `78.63` | `80.69` | `112.09` | `127.53` |
| `tool_json` | `80.03` | `83.20` | `292.89` (`8.000` acc) | `271.81` (`7.500` acc) |
| `multiturn_chat` | `78.89` | `80.56` | `121.93` | `119.39` |
| **6-prompt mean** | **`79.34`** | **`81.19`** (`+2.3%` vs v1.0) | **`158.52`** (`+7.2%` vs v1.0, `0/6` diffs) | **`164.15`** (`+9.5%` vs v1.0, `0/6` diffs) |

### Axis 2: long-context scaling (`32K` to `1M`, 2-level `G=16` coarse FP8-TC indexer and live paged `--kv-nvfp4`)

| Context and mode | Prefill (tok/s) | Decode (`--gdn-state-bf16`) | Speedup versus v1.0.0 / Sprint 7C | Peak GPU alloc | Needle / quality gate |
|---|---:|---:|---:|---:|---|
| `32K` (`32,814` tok) `--kv-nvfp4 --gdn-state-bf16` | `7,750.6` (`8,265` FP8) | `81.28 tok/s` (`126.06` DF2 tree) | `+14.5%` NVFP4 prefill vs v1.0 | `48.25 GB` | `7/7` NVFP4 needles + `3/3` 32K DF2 PASS |
| `128K` (`130,000` tok) `--kv-nvfp4 --gdn-state-bf16` | `7,144.1` (`7,518` FP8) | `74.98 tok/s` | `+4.0%` NVFP4 / `+7.4%` FP8 vs v1.0 | `46.35 GB` | `1/1` 128K needle PASS (`NV4K128X`) |
| `256K` (`260,000` tok) `--kv-nvfp4 --gdn-state-bf16` | `6,918.1` | `74.62 tok/s` | `+4.7%` prefill vs v1.0 | `47.18 GB` | `1/1` 256K needle PASS (`NV4K256Y`) |
| `512K` (`522,000` tok) `--kv-nvfp4 --gdn-state-bf16` | `6,725.2` | `74.72 tok/s` | `+7.0%` prefill / `+6.2%` dec vs v1.0 | `48.82 GB` | `1/1` 512K needle PASS (`NV4K512Z`) |
| `1M` (`1,047,000` tok) `--kv-nvfp4 --gdn-state-bf16` | `6,595.6` (`158.7 s`) | `69.04` (`64t`) / `69.44` (`M9X4V7KP`) | `+12.8%` vs v1.0 (`2.46x` vs 7C) | `52.10 GB` | `1/1` real 1M needle PASS (`M9X4V7KP`) |
| Live paged `sparkles_server` `1M` (`90,000` `--kv-nvfp4` pages, paged MTP-1) | `1.44M` tok KV pool | `157.14 tok/s` (`1m` OpenCode with DFlash2) | `197.4 s` wall (`-14.6 s` vs v1.0, `+12.0%` dec) | `57.38 GB` | `1/1` `1M`, `4/4` `256K`, `8/8` `128K` OpenCode PASS |

### Axis 3: concurrent scaling (`c4..c32`), batched speculation (`2.48 ms` INT8-TC drafter), and live OpenAI SSE

#### Standalone engine concurrent and batched `c4` DFlash2 (`Recipe B+`, warm)

| Concurrency (`prompts.json`, `128t` unless noted) | `mtp=0` FP32 GDN (`agg` / `user`) | `mtp=0` `--gdn-state-bf16` (`agg`, RAM delta) | `--kv-nvfp4 --gdn-state-bf16` / batched `--mtp 1` | Peak GPU RAM (FP32 / BF16) |
|---|---:|---:|---:|---:|
| `c4` (`128t`) | `165.51` (`41.38`) | `173.29` (`-0.13 GB`) | n/a | `44.00 / 43.87 GB` |
| `c8` (`128t`) | `226.95` (`28.37`) | `243.64` (`-0.24 GB`) | `mtp1`: `278.49` / BF16+`mtp1`: `287.63` | `44.50 / 44.26 GB` |
| `c16` (`128t` / `64t` single) | `323.99` (`20.25`) | `360.00` / `535.12` (`64t`) | NVFP4+BF16: `352.77` (`45.52 GB`) | `46.31 / 45.81 GB` |
| `c32` (`128t` / `64t`) | `553.67` (`17.30`) | `661.20` (`128t`) / `719.67..728.74` (`64t`) | NVFP4+BF16: `657.66` (`48.84 GB`, `-1.59 GB`) | `50.43 / 49.43 GB` (`-1.00 GB`) |

| Batched `c4` `--dflash2` (`256t`/`400t`, `2.22..2.35 ms` draft) | v1.0.0 `--gdn-state-bf16` (`agg` / `user`) | v1.1.0 `--kv-nvfp4 --gdn-state-bf16` (`agg` / `user`, `avg_acc`) | Notes |
|---|---:|---:|---|
| `tool_json` (`256t`) | `773.31` (`193.33`) | `849.80 tok/s` (`212.45`, `8.000`, `2.22 ms`) | `+9.9%` vs v1.0.0 |
| `code_cuda` (`400t` crown) | `440.53` (`256t`, `110.13`) | `419.00 tok/s` (`104.75`, `3.417`, `2.35 ms`) | `400t` apples-to-apples (`44.79 GB`) |
| `math_reasoning` (`256t`, v1.0) | `365.24` (`91.31`) | n/a | `3.543` acc |
| `prose` (`256t`, v1.0) | `233.92` (`58.48`) | n/a | `1.945` acc |

#### Live OpenAI serving server (`build/sparkles_server`, paged `--kv-nvfp4`)

| Live serving workload (`/v1/chat/completions` SSE) | Cold / baseline | v1.1.0 Turbo SSE (`--kv-nvfp4 --gdn-state-bf16`) | Speedup / notes |
|---|---:|---:|---|
| Cold versus warm `c4` `--dflash2` (boot pre-capture) | Cold structured: `615.8 dec` (`492.0` wall) | Warm structured: `617.3 dec` (`572.9` wall) | `99.8%` cold/warm dec parity, `4/4` exact |
| Live `c4` SSE `--dflash2 --kv-nvfp4` (`128t`, uncached) | `code: 276.3`, `prose: 245.3` | `json: 451.3 dec`, `math: 381.9 dec`, `code: 276.3`, `prose: 245.3` | `47.60 GB` GPU (`kv_nvfp4=true`, `batch_df2=true`) |
| Checkpoint multi-turn `~4.26K` (`--dflash2` / `--mtp 1`) | Cold TTFT `744..879 ms` | Warm `c1`: `101..107 ms` (`6.95x..8.73x`), `194.2 tok/s` DFlash2 | EOS-bounded DFlash2 preserves warm slots `100%` |
| Ragged prefill (`--prefill-chunk 8192`) | v1.0.0 `c4x2K = 8,274`, `32K = 6,771` | v1.1.0 `c4x2K = 9,310`, `c4x4K = 8,367`, `32K = 7,751` (`8,265` FP8) | `+12.5%` ragged `c4x2K`, `5/5` bit-exact det |
| Live `c32` SSE (`AsyncSseWorker` + `--kv-nvfp4 --gdn-state-bf16`) | Cold uncached: `565.3` wall / `609.5` dec | Post-abort `c32`: `753.2 agg tok/s` (`E2E Test 14`, `fds 35->35`) | `17/17` E2E PASS (`exit=0`), `0` lingering servers |
| Auto tiering, paged MTP-1, and `B=9..16` (`--kv-nvfp4`) | v1.0.0 `c8 mixed = 336.2`, `c12 mixed = 335.9` | `c4 T=0.6`: cold `317.5` vs warm `333.7 dec` (`lazy=0`); `c8 mixed`: `347.4 agg`; `c12 mixed`: `361.0 agg tok/s` (`+7.5%`, `cap=16`, `47.29 GB`, `lazy=0`) | Auto `DFlash2 (B=1..4)` to `MTP-1 (B=5..16)`, paged MTP-1 KV, `lazy_graph_captures=0` |

### Axis 4: live Rex `opencode v2.4.5` 4-tier stress gate and baseline trace-diff (Sprint 12D v1.1.0)

All 4 tiers run `opencode` v2.4.5 coding agents inside Rex session `sparkles` (`make test-opencode-stress-rex`, `REX=1`, `--rex --watch-tui`) with `--kv-nvfp4 --gdn-state-bf16 --dflash2` and no manual `--mtp 1` flag. Agents execute real tools (`read`, `grep`, `glob`, `edit`, `write`, `shell`), automated sandbox `unittest`, anti-cheat, canary-leak grading, Turn-2 `--session <sid>` prefix-cache checks, `TelemetryProxy.wait_quiescent()` drain verification, spotlight OpenCode TUI monitoring, and `SIGTERM` shutdown checks.

| Tier (`--seed 42`) | Concurrency and server config | Task / unittest pass | Valid tool calls | Turn-2 `cache.read` avg (2Q prot) | TTFT p50 (vs v1.0.0) | Decode / agg tok/s (vs v1.0.0) | Active `DF2` / `MTP1` steps and acc | `lazy_cap` / drain / peak GPU / hygiene |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tier 1 (`burst`) | `c32` + 4 cancels (`--max-batch 32 --kv-pages 24576 --kv-nvfp4`) | `32/32` (`100%`) | `271/271` (`100%`) | `5,591.2` (`235/236`, `2Q=15/16`) | `0.691 s` (`-8.1%`) | `21.04` (`+10.4%`) / `283.39` | `532` DF2 / `609` MTP1, `7,435/9,812` (`75.8%`) | `0` / `quiescent` / `53.35 GB` / `0/0/0/exit=0` |
| Tier 2 (`128k`) | `c8` (`--max-batch 8 --max-ctx 1M --kv-pages 90000 --kv-nvfp4`) | `8/8` (`100%`) | `79/79` (`100%`) | `7,208.5` (`75/78`, `2Q=16/16`) | `0.544 s` | `38.03` / `118.56` (`+7.0%`) | `241` DF2 / `2,138` MTP1, `16,653/19,126` (`87.1%`) | `0` / `quiescent` / `57.38 GB` / `0/0/0/exit=0` |
| Tier 3 (`256k`) | `c4` (same `90,000`-page `1M` `--kv-nvfp4` server) | `4/4` (`100%`) | `37/37` (`100%`) | `5,634.5` (`29/30`, `2Q=16/16`) | `0.972 s` | `62.67` / `58.08` | `1,052` DF2 / `0` MTP1, `9,824/17,333` (`56.7%`) | `0` / `quiescent` / `57.38 GB` / `0/0/0/exit=0` |
| Tier 4 (`1m`) | `c1` (`944,122`-tok live prompt, `197.4 s` wall, `-14.6 s`) | `1/1` (`100%`) | `9/9` (`100%`) | `6,295.0` (`2Q=16/16`) | `0.210 s` | `157.14 tok/s` (`+12.0%`) | `831` DF2 / `0` MTP1, `2,404/4,347` (`55.3%`) | `0` / `quiescent` / `57.38 GB` / `0/0/0/exit=0` |

#### Conservative base (`--kv-fp8`, FP32-GDN, non-speculative) versus Sprint 12D v1.1.0 Turbo (`--kv-nvfp4`, `--gdn-state-bf16`, `--dflash2`) trace-diff (`--seed 42`)

| Tier | Verdict | Task and unittest parity | Tool validity | Wall time (base to v1.1.0 Turbo) | TTFT p50 (base to v1.1.0 Turbo) | Decode tok/s (base to v1.1.0 Turbo) | Agg speedup and active spec (`DF2`/`MTP1`) | `lazy_cap` / peak GPU |
|---|---|---|---|---:|---:|---:|---:|---:|
| `burst` (`c4`+1 cancel) | `PASS (0 reg)` | `100%` to `100%` (`4/4`) | `100%` to `100%` (`37` to `36`) | `62.42 s` to `45.18 s` (`1.38x`) | `0.277 s` to `0.351 s` (`-30.1%` vs v1.0) | `51.48` to `95.67` (`1.86x`, `+30.6%` vs v1.0) | `1.76x` (`923` DF2 / `6,081` acc) | `0` / `48.59 GB` (`-0.38 GB` vs base) |
| `128k` (`c1`) | `PASS (0 reg)` | `100%` to `100%` (`1/1`) | `100%` to `100%` (`8` to `13`) | `66.97 s` to `56.62 s` (`1.18x`) | `0.235 s` to `0.256 s` (`-7.8%` vs v1.0) | `76.15` to `163.70` (`2.15x`, `+5.1%` vs v1.0) | `1.98x` (`1,297` DF2 / `4,294` acc) | `0` / `48.59 GB` (`-0.38 GB` vs base) |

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
# Turbo 1M-Context OpenAI Server: Paged --kv-nvfp4 + Paged MTP-1 (90,000 pages = 1.44M tok in 57.38 GB) + DFlash2 + --gdn-state-bf16
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec \
  --max-batch 8 --max-ctx 1048576 --kv-pages 90000 --prefix-cache-slots 16 \
  --host 127.0.0.1 --port 8000

# High-concurrency c32 serving with AsyncSseWorker + --kv-nvfp4 + --gdn-state-bf16 (up to 753 agg tok/s post-abort SSE, 48.45-53.35 GB)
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
# QAT-native --kv-nvfp4 (-21.1% KL vs FP8) + --gdn-state-bf16 + NVFP4 DFlash2 23-node tree SWITCH (164.15 tok/s 6p mean)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench

# Real 1M-context (1,048,576) prefill (6,596 tok/s) & decode (69.04 tok/s) in 52.10 GB GPU alloc
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 1048576 --prefill-chunk 4096 \
  --token-ids-file prompt_1m_ids.txt \
  --max-tokens 64 --bench

# Lossless batched c4 DFlash2 (2.22-2.35 ms drafter: 849.8 tok/s JSON / 419.0 400t code)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --batch 4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench-reps 3 --bench

# High-concurrency c32 with --gdn-state-bf16 (661.2 @ 128t / 719.7-728.7 @ 64t, -1.00 GB RAM)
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
| Decode (`c1..c32`) and `--gdn-state-bf16` | 128-bit vectorized NVFP4 and FP8 GEMVs, `T=1` PDL mega-GEMV fusions (`qsa_fused_qkvi_t1`, `gdn_fused_qkvzab_t1`, `ple_fused_kv_t1`, `-88` launches/tok), SM121 TC `hc.up+hc_mix` (`T=3..32`), coalesced 128-byte-cacheline `moe_reduce_shared_hc_tc_batch`, single-launch 2D-grid `gdn_ab_proj_bf16` (`B<=32`), lossless 4-plane pruned `lm_head`, and opt-in `--gdn-state-bf16` (`c1=81.19` mean, `c32=661..729` engine and `753.2` post-abort SSE). |
| NVFP4 DFlash2 (`c1` 23-node tree and batched `c2..c4`) | Exact `RadixArk/Qwen4-35B-A3B-Dflash2` 5-layer parallel block-8 drafter in NVFP4 with 1-bit sign-plane INT8-TC Pass-1 and high-occupancy Stage-2 (`1.30 ms` `c1` / `2.22..2.35 ms` `c4` draft), 23-node lossless inline-fork DFS tree verify (`T<=16`, 2 GDN register checkpoints) on a 16-branch CUDA 13.5 conditional `SWITCH` graph (`164.15` mean, `292.9` JSON, `193.5` math, `161.3` `400t` code), per-slot zero-VRAM `SuffixIndex`, and lossless batched `c2..c4` verify (`849.8` JSON, `419.0` `400t` code). |
| QAT-native `--kv-nvfp4` and `1M` context | `--kv-nvfp4` (`VEC16_UE4M3` plus FP32 head scale and SM121 TC `m16n8k16` GQA-8 decode, `-21.1%` lower KL than FP8) paired with 2-level `G=16` FP8 coarse-to-fine `>128K` indexing (`6,596 tok/s` `1M` prefill, `69.04 tok/s` `1M` 64t decode in `52.10 GB` GPU, real `1M` needle PASS) and paged `1M` serving (`57.38 GB` GPU, `197.4 s` / `157.14 dec tok/s` live OpenCode). |
| Deterministic ragged prefill (`6.6..9.3K tok/s`) | Block=512 double-buffered SM121 `OMMA.SF.16864` W4A4 MoE prefill, 256-token L2-resident GDN prefill strips with `ldmatrix` Gram, `HC_L2_STRIP=768` + 256-bit `hc_up_scale_mix_fused` + `L2::evict_first`/`st.cs` pinning, ragged multi-request super-batching (`c4x2K = 9,310`, `c4x4K = 8,367`), slice-major packed `2x32b u64` deterministic `int32` MoE atomics (`5/5` bit-exact), and native SM121 FP8-TC sparse QSA. |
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
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md), [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md), and [`docs/results_full.tsv`](docs/results_full.tsv): Hugging Face model card, multi-model backend guide, `compute-sanitizer` v1.0 and v1.1.0 certification and CompileIQ audit, and full Sprint 1 through 12D autoresearch ledger.

---

## License and credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
