# Sparkles: standalone Blackwell CUDA engine and OpenAI serving server for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and OpenAI-compatible HTTP/SSE serving server built from scratch for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). It separates model-agnostic serving code in `src/core/` from the model backend in `src/models/qwen4/` behind `SparklesBackend`, `SparklesTokenizer`, and `BackendRegistry` (`--arch qwen4`), with compiler-enforced `-Isrc`-only isolation for the serving shell.

The engine implements the full `qwen4_moe` hybrid architecture:
- 30 Gated DeltaNet (GDN) layers with opt-in `--gdn-state-bf16` recurrent state, 256-token L2-resident prefill strips with parallel block-recursive WY inversion (`8x8 -> 16x16 -> 32x32`) and `ldmatrix` Gram computation, single-launch `gdn_ab_proj_bf16` for `B<=32`, and `T=1` PDL mega-GEMV fusion (`gdn_fused_qkvzab_t1`).
- 10 Qwen Sparse Attention (QSA) layers with an online tiled SM121 FP8 Tensor-Core block-key indexer, native SM121 FP8-TC QSA prefill (`mq4_fp8` and `sparse_mq4_fp8`), 2-level `G=16` FP8 coarse-to-fine `>128K` indexing (`1M` prefill at `7,487 tok/s`, `+13.5%` over v1.1.0 and `2.80x` over Sprint 7C), and `T=1` PDL mega-GEMV fusion (`qsa_fused_qkvi_t1`).
- QAT-native `--kv-nvfp4` KV cache in both standalone and paged `sparkles_server` modes (`1.76x` pure KV savings, `-21.1%` lower KL than FP8, serving real `1M`-context OpenCode agents in `57.40 GB` GPU memory with paged MTP-1 KV cache, live paged-KV 23-node DFS tree DFlash2, and tiered DFlash2 and MTP-1).
- 256-expert top-8 MoE with a shared expert, Block=512 double-buffered SM121 `OMMA.SF.16864` W4A4 MoE prefill with fused per-128-col `CHUNK_GSCALE` and L2 pinning, native SM121 `cvt.rn.bf16x2.e2m1x2` + `HMUL2.BF16` unpack with `fp4_quad_dot_reg` (`8 -> 10` CTAs/SM `c1` MoE occupancy), coalesced 128-byte-cacheline decode reduction, 4-stream Hyper-Connections (HC) with `HC_L2_STRIP=768` and 256-bit `hc_up_scale_mix_fused`, and a Layer-1 PLE n-gram table with fused `T=1` key+val projection (`ple_fused_kv_t1`).
- Activation-Hessian + Block-16 reverse-Cholesky GPTQ quantization (`tools/collect_hessian.py`, `tools/quant_helper.cu`, `tools/quantize_q4gb10.py`) producing `qwen4_recipe_b_plus_h2.q4gb10` (`21,727,710,976 B`, `0 B` overhead, `1046/1046` CRC32 PASS, cutting 112-position W4A16 KL by `-62.4%` from `0.2568` to `0.0966` and raising top-1 agreement from `88.39%` to `95.54%` with `100.0%` top-5; see [`docs/quantization_v2_ablation.md`](docs/quantization_v2_ablation.md)).
- Automatic tiered speculative decoding (`DFlash2` for `B=1..4`, batched `MTP-1` for `B=5..16`, configurable via `--batch-mtp-cap`, and Fast Path B for `B>16`, opt-out via `--no-mtp-tier`) with `1.13..1.27 ms` `c1` drafting (`64K+512` L2-resident shortlist + sticky OOV auto-escalation + 1-bit sign-plane INT8-TC Pass-1), 23-node lossless inline-fork DFS tree verification (`T<=16`, 2 GDN register checkpoints) on a dedicated 16-branch CUDA 13.5 conditional `SWITCH` graph in both standalone CLI and live paged `sparkles_server` (`dflash2_tree=true`, `165.93 dec tok/s` live SSE `400t` code), extended `kd<=15` `SuffixIndex`, `c4` `SWITCH` + overlap, paged MTP-1 KV cache (`-4.34 GB` at `1M`/`90,000` pages), lossless greedy, stochastic (`T>0`), and mixed GPU rejection sampling, EOS-bounded warm-slot preservation, and pre-captured verify graphs (`lazy_graph_captures == 0`).
- A 2Q pinned shared-prefix cache (`protected_prefix_checkpoints`), backlog-aware SRPT chunked prefill, a dedicated `epoll` and `eventfd` `AsyncSseWorker` with lock-free SPSC token rings, and Rex session orchestration (`TelemetryProxy.wait_quiescent()`, `DF2`/`MTP1`/`2Q`/`KV-NVFP4` headroom dashboard, and OpenCode spotlight TUI via `make test-opencode-stress-rex`).

Verification on the unified v1.2.0 build passes with zero compiler warnings, zero `ptxas` local-memory spills, `0` `CALL.REL` across all hot kernel objects, `compute-sanitizer` zero-hazard re-certification (`0` errors, `0` warnings, `0` bytes leaked across `memcheck`, `initcheck`, and `racecheck`), `5/5` `quant_helper` self-tests, `11/11` engine parity tests, `20/20` serving parity tests, `14/14` tokenizer parity tests, `18/18` live server E2E tests (`exit=0`, Test 18 live paged-KV 23-node tree SSE `167.2 tok/s`, `lazy=0`), `7/7` NVFP4 needles, `3/3` `32K` DFlash2 needles (`125.02 tok/s`), real `1M` Needle-in-a-Haystack (`M9X4V7KP` at `7,487 tok/s` prefill / `71.27 tok/s` decode), `5/5` bit-exact 8K prefill determinism, `0/2` H2 `SWITCH` versus eager diffs, a `100%` pass 4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions, `0` 5xx/parse/leaks, `lazy_graph_captures=0`, `dflash2_tree=true`, `fd_delta=0`, `SIGTERM exit=0`, real `1M c1` in `191.9 s` on v1 `seed=42` and `1/1` PASS on H2 `seed=43`), and a zero-regression baseline trace-diff on H2 (`2.62x` faster `burst c4` wall time at `23.86 s`, `1.54x` faster `128K c1` wall time at `43.40 s` and `161.81 dec tok/s` [`2.12x`], `0.187 s` TTFT p50, `48.60 GB` GPU below conservative base).

- Code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` v1 checkpoints: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- DFlash2 drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Sprint 13D v1.2.0 highlights on NVIDIA DGX Spark GB10 (CUDA 13.5)

- **Native SM121 BF16 NVFP4/FP8 unpack, fused `CHUNK_GSCALE` MoE prefill, parallel GDN WY inversion, and `8 -> 10` CTAs/SM `c1` MoE occupancy (`9,905 tok/s` ragged `c4x2K`, `7,487 tok/s` `1M` prefill, Track 13C).**
  - Upgrading NVFP4/FP8 unpack to native Blackwell `cvt.rn.bf16x2.e2m1x2` + `HMUL2.BF16`, fusing per-128-col `CHUNK_GSCALE` NVFP4 MoE quantization directly in `gate_up`, replacing serial GDN WY substitution with exact parallel block-recursive inversion (`8x8 -> 16x16 -> 32x32`), and adding native SM121 FP8-TC QSA prefill lift unified prefill on H2 weights (`--kv-nvfp4 --gdn-state-bf16`) to `9,905.0 tok/s` on ragged `c4x2K` (`+6.4%` vs v1.1.0), `9,192.6 tok/s` on ragged `c4x4K` (`+9.9%`), `9,013` / `8,994` / `8,570` / `8,047` / `7,805` / `7,577 tok/s` at `4K` / `8K` / `32K` / `128K` / `256K` / `512K`, and **`7,486.6 tok/s` at real `1M` (`1,047,000` tokens, `139.85 s` prefill, `+13.5%` vs v1.1.0, `71.27 tok/s` decode, `M9X4V7KP` PASS)**.
  - Streaming 4-float `fp4_quad_dot_reg` lifts `T=1` MoE occupancy from `8` to `10` CTAs/SM (`0` spills), pushing plain `c1` BF16-GDN 6-prompt mean to **`81.52 tok/s`** (`80.89..83.28`, `81.3%` GB10 DRAM ceiling) and FP32-GDN to `79.59 tok/s`.
- **Activation-Hessian + Block-16 reverse-Cholesky GPTQ quantization (`qwen4_recipe_b_plus_h2.q4gb10`, `KL 0.2568 -> 0.0966`, `-62.4%`, Track 13B).**
  - Calibrating the 74 dense NVFP4 projections on a balanced 6-domain, 65,536-token BF16 Hessian (`tools/collect_hessian.py`, `tools/quant_helper.cu` `5/5` self-tests, `0` spills) cuts full-stack 112-position W4A16 (`--prefill-mode 2`) KL from `0.2568` to **`0.0966`** (`-62.4%`, `2.66x` lower), lifts `top1_agree` from `88.39%` to **`95.54%`** (`+7.15 pp`) and `top1_in_top5` to **`100.0%`**, and lowers W4A4 (`--prefill-mode 1`) KL by `-24.6%` to `-34.9%` (`0.2774` BF16-GDN / `0.2539` FP32-GDN vs `0.3679` / `0.3900` on v1) with `0 B` size overhead (`21,727,710,976 B`, `1046/1046` CRC32 PASS).
  - Under live OpenCode coding workloads, H2 cuts wasted tool retries by `-11.5%` on `burst c32` (`240` vs `271` tools) and `-25%` on Trace-Diff `burst c4` (`27` vs `36` tools, cutting wall time from `45.18 s` to `23.86 s`, `2.62x` faster than base).
- **`64K+512` L2-resident DFlash2 shortlist, `c4` `SWITCH` + overlap, and live paged-KV 23-node DFS tree in `sparkles_server` (`165.93 dec tok/s` SSE `400t` code, Track 13A).**
  - `64K` L2-resident shortlist + `512`-token per-session dynamic supplement with sticky OOV auto-escalation cuts `c1` draft latency to **`1.13..1.27 ms`**, while extended `kd<=15` `SuffixIndex` and `c4` `SWITCH` + overlap lift `400t` `code_cuda` `c4` to **`453.44 agg tok/s`** (`--kv-nvfp4`, `+8.2%` vs v1.1.0) and **`493.96 agg tok/s`** (`123.49/user`, `--kv-fp8` on H2, `+29.9%` vs v1).
  - Live `build/sparkles_server` now runs the paged-KV 23-node DFS tree natively (`dflash2_tree=true`, `lazy_graph_captures=0`), reaching **`165.93 dec tok/s`** (`162.36` wall, `59.0 ms` TTFT, `4.11` tok/cycle, `45.48 GB`) on live SSE `400t` `code_cuda` with H2 weights and passing `20/20` serving parity + `18/18` live E2E (`Test 18` `167.2 tok/s`).
- **`compute-sanitizer` v1.2.0 zero-hazard re-certification and live Rex 4-tier `opencode v2.4.5` stress gate.**
  - Re-certified `0` errors, `0` warnings, and `0` bytes leaked across `memcheck` (`test_serving_engine` `20/20`, `test_engine_parity` `11/11`), `initcheck` (`20/20`), and `racecheck` (all 7 families `qsa`/`moe`/`gdn`/`hc_`/`dflash`/`gemv`/`fused`, plus `c1` DFlash2 tree `--kv-nvfp4 --no-graph` and `c1` fused `T=1`; see [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md)).
  - Live Rex 4-tier `opencode-stress` (`REX=1 --watch-tui`, H2 weights, `dflash2_tree=true`, `lazy_graph_captures=0`, `proxy_drain=quiescent`, `0` 5xx/parse/leaks, `fd_delta=0`, `SIGTERM exit=0`): `burst c32` passes `32/32` (`240/240` tools, `77.0%` spec accept, `282.5 agg tok/s`, `137.5 s`); `128k c8` passes `8/8` (`0.502 s` TTFT p50 [`-7.8%`], `39.35 dec tok/s` [`+3.5%`]); `256k c4` passes `4/4` (`0.517 s` TTFT p50 [`-46.8%`], `64.67 dec tok/s` [`+3.2%`]); real `1M c1` (`943,604` tok) passes `1/1` in `191.9 s` (`-5.5 s` vs v1.1.0, `0.196 s` TTFT p50) on v1 (`seed=42`) and `1/1` on H2 (`seed=43`, `142.58 dec tok/s`, `35/35` tools).
  - Trace-diff (`--seed 42`) against conservative base passes with zero quality regression (`100%` to `100%` task, unittest, and tool parity, `lazy=0`): `burst c4` finishes in **`23.86 s`** (`2.62x` vs base, `1.89x` vs v1.1.0, `83.51 dec tok/s`), and `128k c1` finishes in **`43.40 s`** (`1.54x` vs base, `-13.2 s` vs v1.1.0, `161.81 dec tok/s` [`2.12x`], `0.187 s` TTFT p50 [`1.26x`]) in `48.60 GB` GPU (`-0.37 GB` below base).

---

## Verified 3-axis and live server solo benchmarks on NVIDIA DGX Spark (GB10)

All Sprint 13D v1.2.0 measurements below ran uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5, cuBLASLt 13.10) on the unified `autoresearch/gb10-opt` build (`qwen4_recipe_b_plus_h2.q4gb10` unless noted). That build passes with 0 warnings, 0 `ptxas` spills, 0 `CALL.REL`, `-Isrc`-only serving shell isolation, `compute-sanitizer` v1.2.0 zero-hazard certification (`memcheck`, `initcheck`, `racecheck`), `5/5` `quant_helper`, `11/11` engine parity, `20/20` serving parity, `14/14` tokenizer parity, `18/18` live E2E (`exit=0`, `lazy_graph_captures=0`), `7/7` NVFP4 needles, `3/3` `32K` DFlash2 needles, real `1M` `M9X4V7KP` needle, `5/5` bit-exact 8K prefill determinism, `0/2` H2 `SWITCH` versus eager diffs, and `4/4` live Rex `opencode-stress` tiers. Full Sprint 1 through 13D history is in [`docs/results_full.tsv`](docs/results_full.tsv).

### Axis 1: single-user (`c1`) decode, prefill, ragged parallel prefill, and `400t` code crown

| Engine / Recipe | Quantization and state | Speculation | `c1` decode (tok/s) | 4K / 8K / 32K / 128K / 1M prefill (tok/s) | Peak RAM | Boot (warm) |
|---|---|---|---:|---:|---:|---:|
| Sparkles `Recipe B+ v2 (H2)` (`--kv-nvfp4 --gdn-state-bf16`) | Dense Block-16 GPTQ NVFP4 (`KL 0.0966`, `95.5%` top-1) + FP8 prot/PLE/Idx + NVFP4 KV + BF16 GDN + `10` CTAs/SM MoE | `mtp=0` | `81.52` *(`80.9..83.3`)* | `9,013` / `8,994` / `8,570` / `8,047` / `7,487` | `43.59 GB` | `~2.8 s` |
| Sparkles `Recipe B+ v2 (H2)` (`DFlash2` 23-node DFS tree) | `--kv-nvfp4` / `--kv-fp8` + BF16-GDN + `64K+512` shortlist + `SuffixIndex` | Adaptive tree (`1.13..1.27 ms`) | `151.74` CLI 6p mean / **`165.93`** live SSE `400t` code (`265.9` JSON, `186.9` math) | `9,905` ragged `c4x2K`, `9,193` `c4x4K`, `7,487` `1M` | `44.26 GB` (`45.48 GB` SSE) | `~3.1 s` |
| Sparkles `Recipe B+ v1` (`DFlash2` 23-node DFS tree) | Unweighted MSE NVFP4 (`KL 0.2568`) + BF16-GDN + `64K+512` shortlist | Adaptive tree (`1.21 ms`) | `146.13` CLI 6p mean (`152.6` `400t` code, `291.8` FP8 JSON) | `9,905` ragged `c4x2K`, `7,487` `1M` | `44.26 GB` | `~3.1 s` |
| Sparkles `Recipe B+` (`--mtp 1`, v1.0) | `--kv-fp8 --indexer-fp8` | MTP=1 | `97.31` *(`1.809` acc, up to `109.9`)* | `7,734` / `8,392` / `8,265` / `7,518` / n/a | `43.65 GB` | `~2.8 s` |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | n/a / `~6,110` / `~6,387` / n/a / n/a | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code (`400t`) | n/a / `~1,900` / `~4,300` / n/a / n/a | `~90 GiB` | `~525 s` |

#### Per-prompt `c1` decode (`Recipe B+ v2 (H2)` vs `v1`, warm reps, v1.2.0 unified build)

| Prompt | H2 `--kv-nvfp4` FP32-GDN (`128t`) | H2 `--kv-nvfp4` BF16-GDN (`128t`) | v1 `DFlash2` 23-node tree (`--kv-nvfp4`, `256t`) | H2 `DFlash2` 23-node tree (`--kv-nvfp4`, `256t`, `1.13..1.27 ms`) |
|---|---:|---:|---:|---:|
| `prose` | `78.64` | `80.96` | `93.09` | `93.14` |
| `code_cuda` | `79.49` | `80.95` | `150.43` (`152.60` at `400t`) | `136.23` (`151.45` FP8 `400t`; **`165.93`** live SSE `400t`) |
| `math_reasoning` | `80.53` | `81.43` | `152.94` | `186.89` |
| `multilingual` | `78.95` | `80.89` | `109.37` | `109.55` |
| `tool_json` | `80.43` | `83.28` | `264.33` (`291.75` FP8) | `265.89` (`257.01` FP8) |
| `multiturn_chat` | `79.53` | `81.62` | `106.60` | `118.71` |
| **6-prompt mean** | **`79.59`** | **`81.52`** (`81.3%` DRAM ceiling) | **`146.13`** | **`151.74`** (`+3.8%` vs v1, `0/2` `SWITCH` vs eager diffs) |

### Axis 2: long-context scaling (`32K` to `1M`, Track 13C prefill + 2-level `G=16` FP8-TC indexer and live paged `--kv-nvfp4`)

| Context and mode (`Recipe B+ v2 (H2)`) | Prefill (tok/s) | Decode (`--gdn-state-bf16`) | Speedup versus v1.1.0 / Sprint 7C | Peak GPU alloc | Needle / quality gate |
|---|---:|---:|---:|---:|---|
| `32K` (`32,768` tok) `--kv-nvfp4 --gdn-state-bf16` | `8,569.8` (`3.82 s`) | `79.98 tok/s` (`125.02` DF2 tree) | `+10.6%` prefill vs v1.1.0 | `50.15 GiB` (`50.68` DF2) | `7/7` NVFP4 needles + `3/3` 32K DF2 PASS |
| `128K` (`131,072` tok) `--kv-nvfp4 --gdn-state-bf16` | `8,046.9` (`16.29 s`) | `72.83 tok/s` | `+12.6%` prefill vs v1.1.0 | `~46.4 GB` | `8/8` `128K` live OpenCode PASS |
| `256K` (`262,144` tok) `--kv-nvfp4 --gdn-state-bf16` | `7,804.6` (`33.59 s`) | `69.85 tok/s` | `+12.8%` prefill vs v1.1.0 | `~47.2 GB` | `4/4` `256K` live OpenCode PASS |
| `512K` (`524,288` tok) `--kv-nvfp4 --gdn-state-bf16` | `7,576.7` (`69.20 s`) | `69.98 tok/s` | `+12.7%` prefill vs v1.1.0 | `~48.8 GB` | Unified H2 + Track 13C prefill |
| `1M` (`1,047,000` tok) `--kv-nvfp4 --gdn-state-bf16` | **`7,486.6`** (`139.85 s`) | **`71.27 tok/s`** (`64t`) | `+13.5%` vs v1.1.0 (`2.80x` vs 7C) | `52.10 GB` | `1/1` real 1M needle PASS (`M9X4V7KP`) |
| Live paged `sparkles_server` `1M` (`90,000` `--kv-nvfp4` pages, paged MTP-1 + live tree) | `1.44M` tok KV pool | `142.58` (H2 `s43`) / `138.97 tok/s` (v1 `s42`) | `191.9 s` wall on v1 `s42` (`-5.5 s` vs v1.1.0) | `57.40 GB` | `1/1` `1M`, `4/4` `256K`, `8/8` `128K` OpenCode PASS |

### Axis 3: concurrent scaling (`c4..c32`), batched speculation (`2.48 ms` INT8-TC drafter), and live OpenAI SSE

#### Standalone engine concurrent and batched `c4` DFlash2 (`Recipe B+`, warm)

| Concurrency (`prompts.json`, `128t` unless noted) | `mtp=0` FP32 GDN (`agg` / `user`) | `mtp=0` `--gdn-state-bf16` (`agg`, RAM delta) | `--kv-nvfp4 --gdn-state-bf16` / batched `--mtp 1` | Peak GPU RAM (FP32 / BF16) |
|---|---:|---:|---:|---:|
| `c4` (`128t`) | `165.51` (`41.38`) | `173.29` (`-0.13 GB`) | n/a | `44.00 / 43.87 GB` |
| `c8` (`128t`) | `226.95` (`28.37`) | `243.64` (`-0.24 GB`) | `mtp1`: `278.49` / BF16+`mtp1`: `287.63` | `44.50 / 44.26 GB` |
| `c16` (`128t` / `64t` single) | `323.99` (`20.25`) | `360.00` / `535.12` (`64t`) | NVFP4+BF16: `352.77` (`45.52 GB`) | `46.31 / 45.81 GB` |
| `c32` (`128t` / `64t`) | `553.67` (`17.30`) | `661.20` (`128t`) / `719.67..728.74` (`64t`) | NVFP4+BF16: `657.66` (`48.84 GB`, `-1.59 GB`) | `50.43 / 49.43 GB` (`-1.00 GB`) |

| Batched `c4` `--dflash2` (`256t`/`400t`, `c4` `SWITCH` + overlap) | v1.2.0 `Recipe B+ v1` (`agg` / `user`) | v1.2.0 `Recipe B+ v2 (H2)` (`agg` / `user`) | Notes |
|---|---:|---:|---|
| `code_cuda` (`400t` crown, `--kv-nvfp4`) | `453.44` (`113.36`) | `431.41` (`107.85`) | `+8.2%` over v1.1.0 (`419.00`) |
| `code_cuda` (`400t` crown, `--kv-fp8`) | `380.24` (`95.06`) | **`493.96`** (`123.49`) | `+29.9%` on H2 vs v1 |
| `tool_json` (`256t`, `--kv-nvfp4`) | `805.10` (`201.27`) | `739.35` (`184.84`) | `c4` `SWITCH` + overlap |
| `tool_json` (`256t`, `--kv-fp8`) | `702.39` (`175.60`) | **`790.35`** (`197.59`) | `+12.5%` on H2 vs v1 |

#### Live OpenAI serving server (`build/sparkles_server`, paged `--kv-nvfp4` + live 23-node DFS tree)

| Live serving workload (`/v1/chat/completions` SSE) | Cold / baseline | v1.2.0 Turbo SSE (`--kv-nvfp4 --gdn-state-bf16`, H2) | Speedup / notes |
|---|---|---|---|
| Live `c1` SSE paged-KV 23-node DFS tree (`dflash2_tree=true`) | `code_256t`: `161.23 dec` (`167.2` E2E Test 18) | `code_400t`: **`165.93 dec`** (`162.36` wall, `59.0 ms` TTFT, `4.11` tok/cycle) | `45.48 GB` GPU, `lazy_graph_captures=0` |
| Cold versus warm `c4` `--dflash2` (boot pre-capture, E2E Test 13) | Cold JSON: `557.3 dec` (`447.8` wall) | Warm JSON: `557.9 dec` (`522.6` wall) | `99.9%` cold/warm dec parity, `4/4` exact |
| Ragged prefill (`--prefill-chunk 8192`) | v1.1.0 `c4x2K = 9,310`, `c4x4K = 8,367` | v1.2.0 `c4x2K = 9,905`, `c4x4K = 9,193`, `32K = 8,570` | `+6.4%` to `+10.6%` vs v1.1.0, `5/5` bit-exact det |
| Live `c32` SSE (`AsyncSseWorker` + `--kv-nvfp4 --gdn-state-bf16`) | Cold uncached: `565.3` wall / `609.5` dec | Post-abort `c32`: `752.1 agg tok/s` (`E2E Test 14`, `fds 35->35`) | `18/18` E2E PASS (`exit=0`), `0` lingering servers |
| Auto tiering, paged MTP-1, and `B=9..16` (`--kv-nvfp4`) | v1.1.0 `c12 mixed = 361.0` | `c4 T=0.6`: cold `324.5` vs warm `324.3 dec` (`100.0%`, `lazy=0`); `c12 mixed`: **`367.1 agg tok/s`** (`cap=16`, `47.31 GB`, `lazy=0`) | Auto `DFlash2 (B=1..4)` to `MTP-1 (B=5..16)`, paged MTP-1 KV, `lazy_graph_captures=0` |

### Axis 4: live Rex `opencode v2.4.5` 4-tier stress gate and baseline trace-diff (Sprint 13D v1.2.0)

All 4 tiers run `opencode` v2.4.5 coding agents inside Rex session `sparkles` (`REX=1`, `--rex --watch-tui`) with `--kv-nvfp4 --gdn-state-bf16 --dflash2 --dflash2-adaptive --suffix-spec` (`dflash2_tree=true`) on `qwen4_recipe_b_plus_h2.q4gb10` (plus apples-to-apples `1m` `seed=42` on `v1`) and no manual `--mtp 1` flag.

| Tier | Concurrency and server config | Task / unittest pass | Valid tool calls | Turn-2 `cache.read` avg (2Q prot) | TTFT p50 (vs v1.1.0) | Decode / agg tok/s (vs v1.1.0) | Active `DF2` / `MTP1` steps and acc | `lazy_cap` / drain / peak GPU / hygiene |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tier 1 (`burst`, H2 `s42`) | `c32` + 4 cancels (`--max-batch 32 --kv-pages 24576 --kv-nvfp4`) | `32/32` (`100%`) | `240/240` (`-11.5%` calls) | `5,015.9` (`208/209`, `2Q=16/16`) | `0.879 s` | `18.98` / `282.49` (`137.5 s`) | `210` DF2 / `433` MTP1, `4,732/6,148` (`77.0%`) | `0` / `quiescent` / `53.36 GB` / `0/0/0/exit=0` |
| Tier 2 (`128k`, H2 `s42`) | `c8` (`--max-batch 8 --max-ctx 1M --kv-pages 90000 --kv-nvfp4`) | `8/8` (`100%`) | `78/78` (`100%`) | `6,614.6` (`74/78`, `2Q=16/16`) | **`0.502 s`** (`-7.8%`) | **`39.35`** (`+3.5%`) / `105.53` | `520` DF2 / `1,628` MTP1, `14,209/17,317` (`82.0%`) | `0` / `quiescent` / `57.40 GB` / `0/0/0/exit=0` |
| Tier 3 (`256k`, H2 `s42`) | `c4` (same `90,000`-page `1M` `--kv-nvfp4` server) | `4/4` (`100%`) | `36/36` (`100%`) | `5,663.2` (`32/35`, `2Q=16/16`) | **`0.517 s`** (`-46.8%`) | **`64.67`** (`+3.2%`) / `56.64` | `1,050` DF2 / `0` MTP1, `9,265/16,621` (`55.7%`) | `0` / `quiescent` / `57.40 GB` / `0/0/0/exit=0` |
| Tier 4 (`1m`, H2 `s43` / v1 `s42`) | `c1` (`943,604`-tok live prompt, `191.9 s` v1 `s42` [`-5.5 s`]) | `1/1` (`100%`) | `35/35` H2 / `10/10` v1 | `28,997` H2 / `7,287` v1 (`2Q=15..16/16`) | **`0.196 s`** v1 (`-6.9%`) / `0.232 s` H2 | `142.58` H2 / `138.97` v1 | `3,079` DF2 H2 / `885` DF2 v1 | `0` / `quiescent` / `57.40 GB` / `0/0/0/exit=0` |

#### Conservative base (`--kv-fp8`, FP32-GDN, non-speculative) versus Sprint 13D v1.2.0 H2 Turbo (`--kv-nvfp4`, `--gdn-state-bf16`, `--dflash2`) trace-diff (`--seed 42`)

| Tier | Verdict | Task and unittest parity | Tool validity | Wall time (base to v1.2.0 H2 Turbo) | TTFT p50 (base to v1.2.0 H2 Turbo) | Decode tok/s (base to v1.2.0 H2 Turbo) | Agg speedup and active spec (`DF2`/`MTP1`) | `lazy_cap` / peak GPU |
|---|---|---|---|---:|---:|---:|---:|---:|
| `burst` (`c4`+1 cancel) | `PASS (0 reg)` | `100%` to `100%` (`4/4`) | `100%` to `100%` (`37` to `27`, `-2.5/sess`) | `62.42 s` to **`23.86 s` (`2.62x`, `1.89x` vs v1.1)** | `0.277 s` to `0.513 s` | `51.48` to `83.51` (`1.62x`) | `1.44x` (`345` DF2 / `2,505` acc) | `0` / `48.60 GB` (`-0.37 GB` vs base) |
| `128k` (`c1`) | `PASS (0 reg)` | `100%` to `100%` (`1/1`) | `100%` to `100%` (`8` to `9`) | `66.97 s` to **`43.40 s` (`1.54x`, `-13.2 s` vs v1.1)** | `0.235 s` to **`0.187 s` (`1.26x`)** | `76.15` to **`161.81` (`2.12x`)** | `1.63x` (`725` DF2 / `2,807` acc) | `0` / `48.60 GB` (`-0.37 GB` vs base) |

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
make test-serving  # 20/20 serving parity (Tests 1-20 incl. paged MTP-1 CoW, B=16 Batched MTP-1, and paged 23-node DFS tree)
python3 tests/test_tokenizer_parity.py  # 14/14 C++ BPE + Jinja chat template parity
python3 tests/test_server_e2e.py        # 18/18 live HTTP/SSE OpenAI server E2E (incl. Test 18 paged-KV 23-node DFS tree SSE)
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
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu), [`tests/test_serving_engine.cu`](tests/test_serving_engine.cu), [`tests/test_tokenizer_parity.py`](tests/test_tokenizer_parity.py), [`tests/test_server_e2e.py`](tests/test_server_e2e.py): Automated engine parity (`11/11`), serving parity (`20/20`), tokenizer parity (`14/14`), and live E2E (`18/18`) suites, plus `tools/quant_helper.cu` (`5/5` self-tests) and the live Rex 4-tier OpenCode stress suite (`make test-opencode-stress-rex`).
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py) and [`tools/quant_helper.cu`](tools/quant_helper.cu): GPU-accelerated MSE-optimal NVFP4 and `FP8_ROW` quantizer.
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md), [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md), and [`docs/results_full.tsv`](docs/results_full.tsv): Hugging Face model card, multi-model backend guide, `compute-sanitizer` v1.0 and v1.1.0 certification and CompileIQ audit, and full Sprint 1 through 12D autoresearch ledger.

---

## License and credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
