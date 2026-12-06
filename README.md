# Sparkles: standalone Blackwell CUDA engine and OpenAI serving server for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and OpenAI-compatible HTTP/SSE serving server built from scratch for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). It separates model-agnostic serving code in `src/core/` from the model backend in `src/models/qwen4/` behind `SparklesBackend`, `SparklesTokenizer`, and `BackendRegistry` (`--arch qwen4`), with compiler-enforced `-Isrc`-only isolation for the serving shell.

The engine implements the full `qwen4_moe` hybrid architecture with zero-flag flagship defaults (`./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10` or `make serve`) and smart `--max-ctx` / `--max-batch` memory auto-sizing:
- 30 Gated DeltaNet (GDN) layers with default-on `--gdn-state-bf16` recurrent state (opt-out `--gdn-state-fp32`), 256-token L2-resident prefill strips with parallel block-recursive WY inversion (`8x8` to `16x16` to `32x32`) and `ldmatrix` Gram computation, single-launch `gdn_ab_proj_bf16` for `B<=32`, and `T=1` PDL mega-GEMV fusion (`gdn_fused_qkvzab_t1`).
- 10 Qwen Sparse Attention (QSA) layers with an online tiled SM121 FP8 Tensor-Core block-key indexer, native SM121 `E5M2 x E4M3` NVFP4-KV QSA prefill (`1M` prefill at `7,745 tok/s` and `128K` at `8,329 tok/s`), 2-level `G=16` FP8 coarse-to-fine `>128K` indexing, and `T=1` PDL mega-GEMV fusion (`qsa_fused_qkvi_t1`).
- Default-on QAT-native `--kv-nvfp4` KV cache (opt-out `--kv-fp8` or `--no-kv-fp8`) in both standalone and paged `sparkles_server` modes (`1.76x` pure KV savings, `-21.1%` lower KL than FP8), smart memory-aware KV pool auto-sizing (`89,600` pages / `1.43M` tokens in `60.56 GB` at default `max_batch=32, max_ctx=1048576`, shrinking to `18,432` pages / `52.69 GB` [`-7.87 GB`] at `--max-ctx 32768`), and a single universal server process handling `c1..c32` and `1K..1M` mixed-context sessions with zero restarts.
- 256-expert top-8 MoE with a shared expert, short-prompt W4A16 TC prefill routing (`T < 384`, cutting H2 mode-1 KL by `-50.7%` from `0.2774` to `0.1367`), Block=512 double-buffered SM121 `OMMA.SF.16864` W4A4 MoE prefill with `cp.async` `L2::evict_first` and fused per-128-col `CHUNK_GSCALE`, unified `tb+=8` `REG<=96` batched verify MoE, native SM121 `cvt.rn.bf16x2.e2m1x2` + `HMUL2.BF16` unpack with `fp4_quad_dot_reg` (`10` CTAs/SM `c1` MoE occupancy), 4-stream Hyper-Connections (HC) with `HC_L2_STRIP=768` and 256-bit `hc_up_scale_mix_fused`, and a Layer-1 PLE n-gram table with auto-discovered `qwen4_ple_fp8.bin` and fused `T=1` key+val projection (`ple_fused_kv_t1`).
- Activation-Hessian + Block-16 reverse-Cholesky GPTQ quantization (`tools/collect_hessian.py`, `tools/quant_helper.cu` `7/7` self-tests, `tools/quantize_q4gb10.py`) producing canonical flagship checkpoint `qwen4_recipe_b_plus_h2.q4gb10` (`21,727,710,976 B`, `0 B` overhead, `1046/1046` CRC32 PASS; `0.1367` mode-1 KL / `0.0966` mode-2 KL, `95.54%` top-1, `100.0%` top-5; see [`docs/quantization_v2_ablation.md`](docs/quantization_v2_ablation.md)) plus the v3 Block-16 Coordinate Descent and Empirical-Bayes shrunk early-MoE calibration checkpoint `qwen4_recipe_b_plus_h3.q4gb10` (`0.1513` 3,072-tok 6-domain held-out KL; see [`docs/quantization_v3_ablation.md`](docs/quantization_v3_ablation.md)).
- Default-on automatic tiered speculative decoding (`DFlash2` for `B=1..4`, batched `MTP-1` for `B=5..16`, and Fast Path B for `B>16`, opt-out via `--no-dflash2`, `--no-dflash2-tree`, `--no-suffix-spec`, `--no-mtp-tier`) with calibrated GB10 `L(T)` cost-aware tree pruning, fused embed+norm and 32-row NVFP4 TC draft kernels, 23-node lossless inline-fork DFS tree verification on a 16-branch CUDA 13.5 conditional `SWITCH` graph in both standalone CLI and live paged `sparkles_server`, extended `kd<=15` `SuffixIndex`, paged MTP-1 KV cache, lossless greedy, stochastic (`T>0`), and mixed GPU rejection sampling, and pre-captured verify graphs (`lazy_graph_captures == 0`).
- A 2Q pinned shared-prefix cache (`protected_prefix_checkpoints`), backlog-aware SRPT chunked prefill, a dedicated `epoll` and `eventfd` `AsyncSseWorker` with lock-free SPSC token rings, and Rex session orchestration (`TelemetryProxy.wait_quiescent()`, `DF2`/`MTP1`/`2Q`/`KV-NVFP4` headroom dashboard, and OpenCode spotlight TUI via `make test-opencode-stress-rex`).

Verification on the unified v1.3.0 build passes with zero compiler warnings, zero `ptxas` local-memory spills, `0` ABI `CALL.REL` across all 11 Qwen4 object files, `compute-sanitizer` v1.3.0 zero-hazard certification (`0` errors, `0` warnings, `0` bytes leaked across `memcheck`, `initcheck`, and `racecheck`), `7/7` `quant_helper` self-tests, `11/11` engine parity tests, `21/21` serving parity tests, `14/14` tokenizer parity tests, `21/21` live server E2E tests (`exit=0`, including zero-flag default startup, simultaneous `50K+1K` mixed-context wave, and `--max-ctx 32768` RAM reduction), `7/7` NVFP4 needles, `3/3` `32K` DFlash2 needles (`128.63 tok/s`), real `1M` Needle-in-a-Haystack (`M9X4V7KP` at `7,745 tok/s` prefill / `70.43 tok/s` decode), `5/5` bit-exact 8K prefill determinism, `0` `SWITCH` versus eager diffs, a single-server zero-flag all-4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions with zero server restarts across `burst c32`, `128k c8`, `256k c4`, and `1m c1` [`188.93 s` on H2 `seed=42`], `0` 5xx/parse/leaks, `lazy_graph_captures=0`, `fd_delta=0`, `kv_leaked=0`, `SIGTERM exit=0`), and a zero-regression baseline trace-diff (`2.38x` `burst c4` decode at `103.74 tok/s`, `2.29x` `128K c1` decode at `168.27 tok/s`).

- Code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` v1 checkpoints: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- DFlash2 drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Sprint 14D v1.3.0 highlights on NVIDIA DGX Spark GB10 (CUDA 13.5)

- **Zero-flag canonical defaults and smart `--max-ctx` / `--max-batch` auto-sizing (one universal server for `c1..c32` and `1K..1M`).**
  - Launching `./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10` (or `make serve`) now turns on the full flagship stack out of the box: `max_batch=32`, `max_ctx=1048576`, `--kv-nvfp4`, `--indexer-fp8`, `--gdn-state-bf16`, 23-node paged DFS tree, `--dflash2-nvfp4`, `--dflash2-adaptive`, `--suffix-spec`, and automatic `B=5..16` batched MTP-1 tiering, while auto-discovering `qwen4_ple_fp8.bin`, `Qwen4-35B-A3B`, and `Qwen4-35B-A3B-Dflash2` next to `--model` or under `models/`.
  - The memory-aware KV pool auto-sizer (`kv_pool_pages == 0`) provisions `89,600` NVFP4 pages (`1.434M` pooled tokens) in `60.56 GB` out of `119.6 GiB` UMA at default `1M` (`max_batch=32`), and shrinks cleanly to `18,432` pages (`52.69 GB`, `-7.87 GB` saved) when the user passes `--max-ctx 32768`. Explicit opt-out flags (`--kv-fp8`, `--gdn-state-fp32`, `--no-dflash2`, `--no-dflash2-tree`, `--no-suffix-spec`, `--no-ple-fp8`, `--no-indexer-fp8`) remain supported.
  - One single zero-flag server process passed all 4 live Rex `opencode v2.4.5` stress tiers sequentially with zero restarts (`45/45` sessions, `0` 5xx/parse/leaks, `lazy_graph_captures=0`, `fd_delta=0`, `kv_leaked=0`, `SIGTERM exit=0`), including real `1M c1` on H2 `seed=42` in **`188.93 s`** (`131.03 tok/s` decode, `163 tok/s` Turn 2).
- **SM121 `E5M2 x E4M3` NVFP4-KV QSA prefill, `cp.async` L2-evicting prefill, and unified `tb+=8` `REG<=96` verify MoE (`10,132 tok/s` ragged `c4x2K`, `7,745 tok/s` `1M`, Track 14C).**
  - Prefill on canonical H2 (`--kv-nvfp4 --gdn-state-bf16`) reaches **`10,132.4 tok/s`** on ragged `c4x2K` (breaking `10,000 tok/s`), **`9,587.8 tok/s`** on ragged `c4x4K` (`+4.3%` vs v1.2.0), **`9,229` / `9,430` / `8,497` / `8,329` / `8,119` / `7,926 tok/s`** at `4K` / `8K` / `32K` / `128K` / `256K` / `512K`, and **`7,744.8 tok/s`** at real `1M` (`1,047,000` tokens, `135.19 s` prefill, `+3.5%` vs v1.2.0, `M9X4V7KP` PASS, `54.63 GB`).
  - Unified `tb+=8` `REG<=96` batched verify MoE, `M_STAGE=16` `T=17..32` dense verify GEMVs, and `grid.y` shared expert staging compile with `0` spills and `0` ABI `CALL.REL` across all 11 Qwen4 objects.
- **Short-prompt W4A16 TC routing (`-50.7%` mode-1 KL), calibrated GB10 `L(T)` tree pruning, and fused draft kernels (`164.72` `c1` / `444.19` `c4` `400t` code, Track 14A).**
  - Routing short MoE prefills (`T < 384`) to W4A16 TC cuts H2 full-stack mode-1 KL in half from `0.2774` (v1.2.0) to **`0.1367`** (`top1` `86.61%` to `91.07%`, `qsa_boundary_2500` KL `0.0817` with `100.0%` top-1 and `0/16` confident disagreements).
  - Calibrated GB10 `L(T)` cost-aware tree pruning and fused DFlash2 draft kernels lift canonical H2 decode to **`154.60 tok/s`** 6-prompt `256t` mean (`181.33` `code_cuda`, `259.32` `tool_json`), **`164.72 tok/s`** `c1` (`+18.9%` vs v1.2.0 H2 `138.50`) and **`444.19 agg tok/s`** `c4` on `400t code_cuda`, **`784.25 agg tok/s`** `c4` (`+6.1%` vs v1.2.0) on `256t tool_json`, and **`128.63 tok/s`** on `3/3` `32K` DFlash2 needles.
- **v3 Block-16 Coordinate Descent + EB-shrunk early-MoE quantizer (`H3`) and unified H2 versus H3 qualification (Track 14B and 14D).**
  - `tools/quant_helper.cu` (`7/7` self-tests, `0` spills) adds exact monotone Block-16 Joint Scale+Code Coordinate Descent and Empirical-Bayes Ledoit-Wolf shrunk early-MoE GPTQ (`qwen4_recipe_b_plus_h3.q4gb10`, cutting 3,072-token 6-domain held-out KL from `0.1559` to `0.1513`; see [`docs/quantization_v3_ablation.md`](docs/quantization_v3_ablation.md)).
  - Head-to-head qualification on the unified `14A+14C` binary confirmed that `H2` (`qwen4_recipe_b_plus_h2.q4gb10`) beats `H3` across every unified metric (`0.1367` vs `0.1869` mode-1 KL, `0.0966` vs `0.1196` mode-2 KL, `154.60` vs `151.99` 6-prompt `256t` mean, `164.79` vs `163.08` `c1` and `445.39` vs `346.76` `c4` `400t code_cuda`, `128.63` vs `124.65` `32K` DFlash2 needles). `H2` remains the canonical flagship checkpoint for `make serve` and all release defaults.
- **`compute-sanitizer` v1.3.0 zero-hazard certification and single-server live Rex 4-tier gate.**
  - Certified `0` errors, `0` warnings, and `0` bytes leaked across `memcheck` (`test_serving_engine` `21/21`, `test_engine_parity` `11/11`), `initcheck` (`21/21`), and `racecheck` (all 7 families `qsa`/`moe`/`gdn`/`hc_`/`dflash`/`gemv`/`fused`, plus `qwen4_engine` `c1` 23-node tree `--no-graph` and `c1` plain `kns=fused`; see [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md)).
  - Trace-diff (`--seed 42`, `REX=1`) against conservative base passes with zero quality regression (`100%` task, unittest, and tool parity): `burst c4` reaches `103.74 tok/s` decode (`2.38x` vs base, `1.52x` agg, `-7` fewer tool calls), and `128k c1` reaches **`168.27 tok/s` decode (`2.29x` vs base, `1.87x` agg)**.

---

## Verified 3-axis and live server solo benchmarks on NVIDIA DGX Spark (GB10)

All Sprint 14D v1.3.0 measurements below ran uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5, cuBLASLt 13.10) on the unified `autoresearch/gb10-opt` build with the canonical flagship checkpoint `models/qwen4_recipe_b_plus_h2.q4gb10` (`--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`). Full Sprint 1 through 14D history is in [`docs/results_full.tsv`](docs/results_full.tsv).

### Axis 1: single-user (`c1`) decode, prefill, ragged parallel prefill, and `400t` code crown

| Engine / Recipe | Quantization and state | Speculation | `c1` decode (tok/s) | 4K / 8K / 32K / 128K / 1M prefill (tok/s) | Peak RAM | Boot (warm) |
|---|---|---|---:|---:|---:|---:|
| Sparkles `v1.3.0` canonical `H2` (plain) | Dense Block-16 GPTQ NVFP4 (`0.1367` pm1 / `0.0966` pm2 KL) + FP8 PLE/Idx + NVFP4 KV + BF16 GDN | `mtp=0` | `81.63` med (`81.51` mean, `81.4%` DRAM) | **`9,229` / `9,430` / `8,497` / `8,329` / `7,745`** | `44.26 GB` (`54.63 GB` 1M) | `~2.8 s` |
| Sparkles `v1.3.0` canonical `H2` (`DFlash2` 23-node DFS tree) | Zero-flag flagship defaults (`--kv-nvfp4 --gdn-state-bf16`, `64K+512` shortlist, calibrated `L(T)` tree, `SuffixIndex`) | Adaptive tree + `SuffixIndex` | **`154.60`** CLI 6p mean (`164.72` `400t` code, `260.54` JSON, `157.5` E2E Test 18 SSE) | **`10,132`** ragged `c4x2K`, **`9,588`** `c4x4K`, **`7,745`** `1M` | `44.26 GB` (`60.56 GB` 1M universal server) | `~3.1 s` (`3.6 s` server) |
| Sparkles `v1.3.0` `H3` (`V3-F1b` ablation) | 131K Block-16 CD + EB-shrunk `L00..L07` MoE GPTQ (`0.1513` 6-domain held-out KL) | Adaptive tree + `SuffixIndex` | `151.99` CLI 6p mean (`163.08` `400t` code, `346.76` `c4`) | `8,043` `32K` (`7/7` + `3/3` needles PASS) | `44.26 GB` | `~3.1 s` |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | n/a / `~6,110` / `~6,387` / n/a / n/a | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code (`400t`) | n/a / `~1,900` / `~4,300` / n/a / n/a | `~90 GiB` | `~525 s` |

#### Per-prompt `c1` decode (`v1.3.0` canonical `H2` versus `H3`, `--kv-nvfp4 --indexer-fp8 --gdn-state-bf16`)

| Prompt | `H2` plain (`128t`) | `H2` `DFlash2` 23-node tree (`256t`) | `H3` `DFlash2` 23-node tree (`256t`) |
|---|---:|---:|---:|
| `prose` | `81.12` | `96.88` | `101.14` |
| `code_cuda` | `82.42` | **`181.33`** (`164.72` at `400t`) | `150.45` (`163.08` at `400t`) |
| `math_reasoning` | `81.27` | `165.07` | `176.61` |
| `multilingual` | `80.14` | `107.61` | `112.26` |
| `tool_json` | `82.10` | **`259.32`** (`260.54` 3-rep) | `259.13` |
| `multiturn_chat` | `82.00` | `117.38` | `112.36` |
| **6-prompt mean / median** | **`81.51` / `81.63`** (`81.4%` DRAM) | **`154.60` / `141.22`** (`2.745` accept) | `151.99` / `131.41` (`2.613` accept) |

### Axis 2: long-context scaling (`32K` to `1M`, Track 14C `E5M2 x E4M3` QSA prefill and zero-flag universal server)

| Context and mode (canonical `H2`, `--kv-nvfp4 --gdn-state-bf16`) | Prefill (tok/s) | Decode (tok/s) | Delta versus v1.2.0 | Peak GPU alloc | Needle / quality gate |
|---|---:|---:|---:|---:|---|
| `32K` (`32,814` tok, `c8192`) | `8,497.3` (`3.86 s`) | `79.64` (`128.63` DF2 tree) | `+2.9%` DF2 decode | `48.25 GB` | `7/7` NVFP4 needles + `3/3` 32K DF2 PASS |
| `128K` (`130,000` tok, `c8192`) | **`8,328.5`** (`15.61 s`) | `75.56` | **`+3.5%`** prefill | `48.88 GB` | `NV4K128X` PASS + `8/8` `128K` OpenCode PASS |
| `256K` (`260,000` tok, `c8192`) | **`8,119.4`** (`32.02 s`) | `75.70` | **`+4.0%`** prefill | `49.70 GB` | `NV4K256Y` PASS + `4/4` `256K` OpenCode PASS |
| `512K` (`522,000` tok, `c8192`) | **`7,925.8`** (`65.86 s`) | `72.40` | **`+4.6%`** prefill | `51.35 GB` | `NV4K512Z` PASS |
| `1M` (`1,047,000` tok, `c8192` / `c4096`) | **`7,744.8`** (`135.19 s`) / `7,433.7` | `70.43` / `71.03` | **`+3.5%`** prefill (`2.89x` vs 7C) | `54.63 GB` / `52.10 GB` | `1/1` real 1M needle PASS (`M9X4V7KP`) |
| Single zero-flag `sparkles_server` (`89,600` NVFP4 pages, `max_batch=32, max_ctx=1M`) | `1.434M` tok pooled KV | `131.03` live 1M (`163` Turn 2) | `188.93 s` wall on H2 `seed=42` | `60.56 GB` (`52.69 GB` at `--max-ctx 32768`) | `45/45` single-server 4-tier OpenCode PASS (`0` restarts) |

### Axis 3: concurrent scaling (`c4..c32`), batched `c4` DFlash2, and live zero-flag OpenAI SSE

#### Standalone engine batched `c4` DFlash2 (`v1.3.0` canonical `H2`, `--kv-nvfp4 --indexer-fp8 --gdn-state-bf16`)

| Batched `c4` `--dflash2` workload | `v1.2.0` `H2` NVFP4 (`agg` / `user`) | `v1.3.0` `H2` NVFP4 (`agg` / `user`) | Delta versus v1.2.0 |
|---|---:|---:|---:|
| `code_cuda` (`400t` crown) | `431.41` (`107.85`) | **`444.19`** (`111.05`, `c1 = 164.72` [`+18.9%`]) | **`+3.0%`** `c4` / **`+18.9%`** `c1` |
| `tool_json` (`256t`) | `739.35` (`184.84`) | **`784.25`** (`196.06`, `c1 = 260.54`) | **`+6.1%`** `c4` |

#### Live OpenAI serving server (`build/sparkles_server`, zero-flag universal defaults, `21/21` E2E PASS)

| Live serving workload (`/v1/chat/completions` SSE) | Measurement (`v1.3.0` canonical `H2` / `v1` E2E) | Notes |
|---|---|---|
| Zero-flag universal `1M` startup (`--model <path>` only) | `max_batch=32`, `max_ctx=1048576`, `kv_pages=89600`, `60.56 GB`, `lazy_caps=0` | FlashAttention SSE `ttft=26.1..28.2 ms`, `138.95..143.57 dec tok/s` (`E2E Test 19`) |
| Simultaneous mixed-context wave (same zero-flag `1M` server) | `2x~50,472t` needles PASS (`7.2/12.6 s` TTFT) + `2x~678t` short PASS (`1.05 s` TTFT) | Zero head-of-line blocking, `lazy_caps=0` (`E2E Test 20`) |
| Smart `--max-ctx 32768` auto-sizing | `kv_pages` `89,600` to `18,432`, GPU RAM `60.56 GB` to `52.69 GB` (`-7.87 GB`) | Full flagship defaults preserved (`E2E Test 21`) |
| Live paged-KV 23-node DFS tree `c1` SSE (`E2E Test 18`) | `code_256t`: `157.5 tok/s` (`ttft=101.4 ms`, `lazy_caps=0`) | `dflash2_tree=true`, `turn2_cached=304` toks |
| Cold versus warm `c4` `--dflash2` (`E2E Test 13`) | Cold `612.2 dec` (`488.2` wall) vs Warm `617.1 dec` (`560.0` wall) | `99.2%` cold/warm dec parity, `4/4` exact |
| High-concurrency `c32` post-abort SSE (`E2E Test 14`) | Post-abort `c32`: `748.9 agg tok/s`, `12/12` aborts reclaimed, `fds 35->35` | `21/21` E2E PASS (`exit=0`), `0` lingering servers |
| Auto tiering and `B=9..16` paged MTP-1 (`E2E Tests 16-17`) | `c4 T=0.6` cold `330.9` vs warm `306.0 dec`; `c12 mixed = 321.3 agg` (`47.31 GB`, `lazy=0`) | Auto `DFlash2 (B=1..4)` to `MTP-1 (B=5..16)` |

### Axis 4: single-server zero-flag live Rex `opencode v2.4.5` 4-tier gate and trace-diff (Sprint 14D v1.3.0)

All 4 tiers ran sequentially against **one single zero-flag `sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10` process** inside Rex session `sparkles` (`REX=1 --watch-tui`, `max_batch=32`, `max_ctx=1048576`, `89,600` NVFP4 pages, `60.56 GB` GPU, `seed=42`, zero restarts between tiers).

| Tier | Workload on the single universal server | Task / unittest pass | Valid tool calls | Turn-2 `cache.read` avg | TTFT p50 | Decode / agg tok/s | Active `DF2` / `MTP1` steps and acc | `lazy_cap` / drain / peak GPU / hygiene |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tier 1 (`burst`) | `c32` + 4 cancels (`144.45 s` wall) | `32/32` (`100%`) | `251/251` (`100%`) | `4,782` (`2Q=16/16`) | `0.841 s` | `19.52` / `250.70` | `214` DF2 / `463` MTP1 | `0` / `quiescent` / `60.56 GB` / `0/0/0` |
| Tier 2 (`128k`) | `c8` (`270.08 s` wall, same server) | `8/8` (`100%`) | `84/84` (`100%`) | `7,306` (`2Q=15/16`) | `0.641 s` | `37.76` / `116.63` | `522` DF2 / `1,931` MTP1 (`16,284/19,375`, `84.0%`) | `0` / `quiescent` / `60.56 GB` / `0/0/0` |
| Tier 3 (`256k`) | `c4` (`227.42 s` wall, same server) | `4/4` (`100%`) | `42/42` (`100%`) | `12,367` (`2Q=16/16`) | `0.862 s` | `53.66` / `62.01` | `1,169` DF2 / `0` MTP1 (`10,826/19,634`, `55.1%`) | `0` / `quiescent` / `60.56 GB` / `0/0/0` |
| Tier 4 (`1m`) | `c1` (`944K` tok, **`188.93 s`** wall, H2 `s42`, same server) | `1/1` (`100%`) | `8/8` (`100%`) | `7,965` (`2Q=15/16`) | `0.340 s` | `131.03` (`163` T2) / `25.09` | `1,147` DF2 / `0` MTP1 (`3,586/7,250`, `49.5%`) | `0` / `quiescent` / `60.56 GB` / `0/0/0/exit=0` |
| **Combined 4-tier totals** | **1 server, 0 restarts, `4.20M` cached toks** | **`45/45` (`100%`)** | **`385/385` (`100%`)** | **`45/45` T2 cache hits** | - | - | `3,052` DF2 + `2,394` MTP1 (`35,607/52,942`, `67.3%`) | `lazy=0`, `fd_delta=0`, `kv_leaked=0`, `SIGTERM exit=0` |

#### Conservative base (`--kv-fp8 --gdn-state-fp32 --no-dflash2`) versus v1.3.0 zero-flag H2 Turbo (`--max-ctx 131072`) trace-diff (`--seed 42`, `REX=1`)

| Tier | Verdict | Task and unittest parity | Tool validity | Wall time (base to v1.3.0) | Decode tok/s (base to v1.3.0) | Agg speedup and active spec | Peak GPU |
|---|---|---|---|---:|---:|---:|---:|
| `burst` (`c4`) | `PASS (0 reg)` | `100%` to `100%` (`4/4`) | `100%` to `100%` (`38` to `31`, `-1.75/sess`) | `53.88 s` to `45.81 s` | `43.59` to **`103.74` (`2.38x`)** | **`1.52x`** (`991` DF2 / `6,076` acc) | `47.99` to `53.54 GB` (`26,112` auto pages) |
| `128k` (`c1`) | `PASS (0 reg)` | `100%` to `100%` (`1/1`) | `100%` to `100%` (`10` to `15`) | `71.23 s` to `56.37 s` | `73.52` to **`168.27` (`2.29x`)** | **`1.87x`** (`1,059` DF2 / `4,127` acc) | `47.99` to `53.54 GB` (`26,112` auto pages) |

---

## Quick start

### 1. Requirements
- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU.
- CUDA Toolkit 13.5 (`/usr/local/cuda-13.5`, cuBLASLt 13.10+).
- A pre-quantized `.q4gb10` checkpoint from [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles) and the upstream `Qwen/Qwen4-35B-A3B` directory (for tokenizer files and one-time `--save-ple-fp8`), plus [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for `--dflash2`.

### 2. Build and run all parity suites

```bash
make clean && make -j4 all build/test_engine_parity build/test_serving_engine build/quant_helper
./build/quant_helper --self-test        # 7/7 NVFP4, FP8, H-diag, Block-16 GPTQ, Block-16 CD, EB shrinkage
make test                               # 11/11 engine parity (incl. Test 10-11 paged --kv-nvfp4 & 1.76x RAM savings)
make test-serving                       # 21/21 serving parity (Tests 1-21 incl. paged 23-node DFS tree & smart KV auto-sizing)
python3 tests/test_tokenizer_parity.py  # 14/14 C++ BPE + Jinja chat template parity
python3 tests/test_server_e2e.py        # 21/21 live HTTP/SSE E2E (incl. zero-flag startup, 50K+1K mixed-ctx, --max-ctx 32768)
make test-opencode-stress-selftest      # Pure-CPU verification of 4-tier OpenCode stress generators/graders/comparator + Rex round-trip

# Live-Rex single-server 4-tier OpenCode stress gate with zero-flag universal server (watch via: rex attach sparkles)
make test-opencode-stress-quick-rex     # Fast burst c4 + 1 cancel smoke test LIVE inside Rex session `sparkles`
make test-opencode-stress-rex           # Full burst c32, 128k c8, 256k c4, 1m c1 against one zero-flag server
```

Expected build output has 0 compiler warnings, 0 `ptxas` local-memory spills, and 0 ABI `CALL.REL` across all binaries.

### 3. One-time pre-bake `PLEFP8` (`~2.8 s` warm startup)

```bash
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin
```

### 4. Start the OpenAI-compatible serving server (`build/sparkles_server`)

```bash
# Zero-flag canonical universal server: c1..c32, 1K..1M, 89,600 NVFP4 pages (1.43M tok in 60.56 GB), BF16 GDN, DFlash2 23-node tree + auto MTP-1
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10
# Or via Makefile:
make serve

# Leaner RAM footprint for shorter contexts (auto-sizes to 18,432 NVFP4 pages / 52.69 GB, saving 7.87 GB)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10 --max-ctx 32768
```

The server auto-discovers `qwen4_ple_fp8.bin`, `Qwen4-35B-A3B`, and `Qwen4-35B-A3B-Dflash2` next to `--model` or in `models/`, auto-scales `solo_prefill_quantum = min(max_ctx, 4096)` and `periodic_checkpoint_stride = (max_ctx > 262144 ? 8192 : 4096)`, and preserves explicit opt-outs (`--kv-fp8`, `--gdn-state-fp32`, `--no-dflash2`, `--no-dflash2-tree`, `--no-suffix-spec`, `--no-ple-fp8`, `--no-indexer-fp8`, `--no-mtp-tier`). It exposes `/v1/chat/completions` (streaming SSE and non-streaming, `<think>` reasoning separation, streaming partial JSON tool-call deltas, `stream_options.include_usage`), `/v1/completions`, `/v1/models`, and `/health`.

### 5. Runtime activation steering (`.svec`) and generic auto-research (`tools/svec_lab`)

Sparkles supports zero-overhead runtime activation steering via compact BF16 `.svec` binaries (`SVEC0001`, `164 KB` for 40x2048 Rank-1, Rank 1 to 4 orthonormal directional projection and additive steering fused into the Qwen4 Hyper-Connection epilogue with `active_layer_mask` skipping, per-slot OpenAI `extra_body.steering`, `<tool_call>` phase-gating, `decode_only` Radix prefix-cache sharing, and `lazy_graph_captures == 0`):

```bash
# Pack any .npy, .safetensors, or flat f32 direction file into .svec
python3 tools/pack_svec.py --in dir.npy --out vectors/concise.svec --name concise --layers 12:28 --hook ffn

# Preload up to 8 named .svec vectors into sparkles_server (0.0% overhead on unsteered slots)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10 --steering-vec vectors/concise.svec

# Or create and tune any .svec automatically via the generic Pareto auto-research loop (local GB10 or remote Colab G4)
.venv-ref/bin/python -m tools.svec_lab.extract --spec tools/svec_lab/examples/concise.json --model models/Qwen4-35B-A3B --out runs/concise/activations.npz --gpu-lock
# Remote Colab G4 extraction (zero local GB10 contention):
tools/svec_lab/run_colab.sh --spec tools/svec_lab/examples/concise.json --out runs/concise/activations.npz --gpu G4
.venv-ref/bin/python -m tools.svec_lab.autoresearch --spec tools/svec_lab/examples/concise.json --cache runs/concise/activations.npz --out-dir runs/concise_run --server-url http://127.0.0.1:8000
```

See [`docs/SVEC_AUTORESEARCH.md`](docs/SVEC_AUTORESEARCH.md) for the behavior specification schema, all four synthesis methods (`diff_means`, `pca_diff`, `svd_subspace`, OAS `whitened_lda`), utility/KL retention guards, and Pareto frontier selection.

### 6. Run standalone CLI benchmarks (`build/qwen4_engine`)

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

- [`src/core/`](src/core/): Model-agnostic serving interfaces (`sparkles_backend.h`, `sparkles_tokenizer.h`, `sparkles_registry.{h,cpp}`, `sparkles_types.h`, `steering_svec.h`, `sm121_primitives.cuh`, `suffix_draft.h`; see [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md)).
- [`src/models/qwen4/`](src/models/qwen4/): Self-contained `Qwen4-35B-A3B` SM121a backend (`model.mk`, `ENABLE_QWEN4=1`):
  - `q4gb10_format.h`, `qwen4_config.h`, `qwen4_common.cuh`, `qwen4_kernels.h`: `Q4GB10` v1 and `PLEFP8` v1 binary formats, options, and kernel declarations.
  - `kernels_decode.cu`, `kernels_moe.cu`, `kernels_gdn_ple.cu`, `kernels_qsa.cu`, `kernels_prefill_hc.cu`, `kernels_sampler.cu`: SM121a NVFP4/FP8/BF16-TC kernels, tiled FP8-TC indexer, paged `--kv-nvfp4`, GPU radix sampler, and lossless stochastic rejection-sampling verification.
  - `dflash2.{cu,h}`, `qwen4_engine.cu`, `qwen4_backend.{h,cpp}`, `qwen4_bpe.{h,cpp}`, `main.cu`: NVFP4 DFlash2 parallel drafter, CUDA 13.5 `SWITCH` graphs, `Qwen4Backend` adapter, BPE tokenizer, and standalone CLI.
- [`src/sparkles_server.cpp`](src/sparkles_server.cpp), [`src/sparkles_scheduler.{h,cpp}`](src/sparkles_scheduler.cpp), [`src/sparkles_jinja.h`](src/sparkles_jinja.h), [`src/sparkles_json.h`](src/sparkles_json.h): Model-agnostic (`-Isrc`-only, zero model includes) OpenAI HTTP/SSE server, `AsyncSseWorker`, 2Q pinned prefix cache, backlog-aware SRPT ragged scheduler, Jinja engine, and JSON parser.
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu), [`tests/test_serving_engine.cu`](tests/test_serving_engine.cu), [`tests/test_tokenizer_parity.py`](tests/test_tokenizer_parity.py), [`tests/test_server_e2e.py`](tests/test_server_e2e.py): Automated engine parity (`11/11`), serving parity (`21/21`), tokenizer parity (`14/14`), and live E2E (`21/21`) suites, plus `tools/quant_helper.cu` (`7/7` self-tests) and the live Rex 4-tier OpenCode stress suite (`make test-opencode-stress-rex`).
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py), [`tools/quant_helper.cu`](tools/quant_helper.cu), [`tools/pack_svec.py`](tools/pack_svec.py), and [`tools/svec_lab/`](tools/svec_lab/): GPU-accelerated NVFP4/`FP8_ROW` quantizer (`7/7` self-tests), `.svec` packer, and generic `.svec` Pareto auto-research pipeline (`13/13` unit tests; see [`docs/SVEC_AUTORESEARCH.md`](docs/SVEC_AUTORESEARCH.md)).
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md), [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md), [`docs/quantization_v2_ablation.md`](docs/quantization_v2_ablation.md), [`docs/quantization_v3_ablation.md`](docs/quantization_v3_ablation.md), and [`docs/results_full.tsv`](docs/results_full.tsv): Hugging Face model card, multi-model backend guide, `compute-sanitizer` v1.0 through v1.3.0 zero-hazard certifications, v2 and v3 quantization ablations, and full Sprint 1 through 14D autoresearch ledger.

---

## License and credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
