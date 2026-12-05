# Sparkles ✨ — Standalone Blackwell CUDA Engine & OpenAI Serving Server for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

**Sparkles** is a zero-dependency C++17 / CUDA 13.5 inference engine and production OpenAI-compatible HTTP/SSE serving server built from scratch for **`Qwen/Qwen4-35B-A3B`** on the **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X)**. It implements the full `qwen4_moe` hybrid architecture — 30 Gated DeltaNet (GDN) layers (with opt-in `--gdn-state-bf16` recurrent state), 10 Qwen Sparse Attention (QSA) layers with block-key indexer & direct paged-KV GQA-8/FP8-TC kernels, 256-expert top-8 MoE + shared expert, 4-stream Hyper-Connections (HC), Layer-1 PLE n-gram table, built-in Multi-Token Prediction (MTP, single-user & batched `c2..c8`), **NVFP4 DFlash2 block-8 parallel drafting + CUDA 13.5 Conditional `SWITCH` Graph + SuffixIndex hybrid (both `c1` and lossless batched `c2..c4`)**, **ragged multi-request parallel prefill**, and a **speculative continuous-batching paged-KV OpenAI server (`build/sparkles_server`)** — with **zero compiler warnings**, **zero `ptxas` local-memory spills**, **`9/9` engine parity**, **`8/8` serving parity**, **`14/14` tokenizer parity**, **`11/11` live server E2E**, and **`7/7` + `128K` Needle-in-a-Haystack recall**.

- **Code**: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- **Pre-quantized `Q4GB10` v1 checkpoints**: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- **Base model**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **DFlash2 drafter**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Highlights (Sprint 6D Unified Solo Qualification on NVIDIA DGX Spark GB10, CUDA 13.5)

- **Single-User (`c1`) Decode + `--gdn-state-bf16` + NVFP4 DFlash2 + CUDA 13.5 `SWITCH` Graph**:
  - **`Recipe B+`** (`--ple-fp8-file --kv-fp8 --indexer-fp8`, **`43.63 GB`** RAM): **`77.81 tok/s`** plain (FP32 GDN), **`79.21 tok/s`** with opt-in **`--gdn-state-bf16`** (up to **`80.18 tok/s`** on `tool_json` without speculation!), **`98.17 tok/s`** (`--mtp 1`, `80.2%` accept, up to `110.3`), and **`138.77 tok/s` 6-prompt mean** (`0` diffs `SWITCH` vs eager) with `--dflash2 --dflash2-nvfp4 --dflash2-adaptive --suffix-spec` — hitting **`283.85 tok/s` (`8.000` acc) on `tool_json`**, **`132.24 tok/s` on `math_reasoning`**, **`117.66 tok/s` on `code_cuda`**, **`105.22 tok/s` on `multiturn_chat`**, **`100.31 tok/s` on `multilingual`**, and **`93.32 tok/s` on `prose`**!
  - **32K Needle DFlash2**: **`129.80 tok/s`** decode + **`7,579.3 tok/s`** prefill (**`3/3` exact codes**)!
- **>7.7K Single-Seq / >8.2K Ragged Multi-Request Deterministic SOTA Prefill**:
  - **Single-Prompt Warm Prefill**: **`7,615 tok/s`** (`4K`, `538 ms`), **`7,463 tok/s`** (`8K c4096`) / **`7,739 tok/s`** (`8K c8192`, `1.06 s`), **`7,284 tok/s`** (`32K c4096`) / **`7,577 tok/s`** (`32K c8192`, `4.33 s`), and **`6,182 tok/s`** (`128K c4096`, `21.2 s`) — powered by **L2-hot micro-tiled HC & GDN WY recurrence**, **expert-contiguous MoE mid + slice-major packed `2×32b u64` deterministic `int32` atomics + split-N hot-expert worklist** (`5/5` bit-exact identical FP32 logit SHA-256 at `8K`).
  - **Ragged Multi-Request Parallel Prefill**: Packs `B` heterogeneous prompts into one super-batch (`T_tot <= T_cap`): **`8,274 tok/s`** (`c4×2K`, `0.99 s`), **`8,222 tok/s`** (`c8×2K`, `1.99 s`), **`7,942 tok/s`** (`c4×4K`, `2.06 s`), and **`7,892 tok/s`** (`c4×8K`, `4.15 s`)!
- **Flat 128K Long-Context Scaling (Unpaged & Live Paged SSE)**:
  - Unpaged `32K → 128K`: **`75.12 → 72.02 tok/s`** (`mtp=0`), **`73.70 tok/s`** at `128K` with `--gdn-state-bf16` (`46.94 GB`), and **`105.38 → 105.08 tok/s`** (`--mtp 1`) — **`7/7` + `128K` Needle-in-a-Haystack PASS**!
  - Live Paged `sparkles_server` SSE (direct `page_table` GQA-8 QSA decode & FP8 TC sparse prefill): **`32K` = `5,383 tok/s` prefill / `73.28 tok/s` decode (`3/3` needle PASS)**; **`128K` = `4,820 tok/s` prefill / `68.75 tok/s` decode (`1/1` needle PASS)**!
- **Concurrent Scaling (`c1..c32`), `--gdn-state-bf16`, Batched `--mtp 1`, & Lossless Batched `c2–c4` DFlash2**:
  - `mtp=0` (`Recipe B+` FP32 GDN): `c1=76.5`, `c2=112.4`, **`c4=164.2`** (`+2.4%` via `T<=2` SIMT cap + SM121 TC `hc.up+hc_mix` + batch GDN conv+prep), `c8=226.5`, `c16=323.1` (`407+` w/ `c1K`), `c32=546.2` (`589.6 @ 64t`), and **`c4 @ 32K = 181.4 tok/s`** (`7,590 tok/s` prefill).
  - **`--gdn-state-bf16`** (BF16 GDN recurrent state, 100% FP32 register math, `-1.00 GB` RAM at `c32`): **`c1=79.26`**, **`c4=172.28`** (`+4.9%`), **`c16=466.4 / 490.9 @ 64t`** (`-0.50 GB`), and **`c32=649.8 / 702.9 @ 64t`** (`+19.0%`, **`-1.00 GB`** RAM)!
  - **Lossless Batched `--mtp 1`**: `c2=132.4` (`66.2/user`), `c4=200.7` (`50.2/user`), `c8=277.7` (`34.7/user`).
  - **Lossless Batched `c2–c4` `--dflash2` + per-session `SuffixIndex`**: **`c4 tool_json = 733.3 tok/s`** (**`738.1 tok/s`** w/ `--gdn-state-bf16`, `184.5/user`, `0` diffs!), **`c4 code_cuda = 370.6 tok/s`** (**`412.3`** w/ `--gdn-state-bf16`), **`c4 math_reasoning = 274.6` / `352.7`** (`--gdn-state-bf16`), **`c4 prose = 206.9` / `221.8`** (`--gdn-state-bf16`), **`c2 tool_json = 374.2`**, **`c2 math = 207.8`**, **`c2 code = 192.4`**!
- **Speculative Production OpenAI Serving Server (`build/sparkles_server`)**:
  - Live `/v1/chat/completions` SSE with **NVFP4 DFlash2 + `SWITCH` + `SuffixIndex`**: **`136.45 tok/s` 3-domain mean** (`+75.7%` vs `77.67` plain; `prose=96.6`, `code=122.9`, **`json=189.9` / `227.4` structured JSON array**).
  - Live **Lossless Batched `--mtp 1` SSE** (arbitrary non-contiguous slots + paged KV + mixed stochastic fallback): **`c2=135.9`** (`+23.9%` vs `109.7` plain), **`c4=199.5`** (`+29.0%` vs `154.6` plain), and **`c8=277.8 tok/s`** (`+19.6%` vs `232.3` plain)!
  - Bounded prefix-aware batch coalescing, CoW paged KV + hybrid prefix cache (`4.35×–6.98×` TTFT speedup), on-GPU multi-CTA radix sampler, C++17 BPE + Jinja chat templates, streaming partial JSON tool-call deltas, **`~3.28 s`** cold boot to `/health`.

---

## Verified 3-Axis + Live Server Solo Benchmarks on NVIDIA DGX Spark (GB10)

All Sprint 6D measurements below were collected uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5 / cuBLASLt 13.10) on the unified `autoresearch/gb10-opt` build (`e6dd804`, **0 warnings, 0 `ptxas` spills, `9/9` engine parity, `8/8` serving parity, `14/14` tokenizer parity, `11/11` live E2E, `7/7` + `128K` needles, `5/5` bit-exact 8K prefill determinism, `0` diffs `SWITCH` vs eager**). Full history (Sprint 1–6D) is in [`docs/results_full.tsv`](docs/results_full.tsv).

### Axis 1 — Single-User (`c1`) Decode, Prefill & Ragged Parallel Prefill

| Engine / Recipe | Quantization & State | Speculation | `c1` Decode (tok/s) | 4K / 8K / 32K / 128K Prefill (tok/s) | Peak RAM | Boot (Warm) |
|---|---|---|---:|---:|---:|---:|
| **Sparkles — `Recipe B+` (Default)** | NVFP4 exp/mid + FP8 prot/PLE/KV/Idx | `mtp=0` | **`77.81`** *(6p mean)* | **`7,615` / `7,739` (c8K) / `7,577` (c8K) / `6,182`** | **`43.63 GB`** | **`~2.8 s`** |
| **Sparkles — `Recipe B+` (`--gdn-state-bf16`)** | Same + **BF16 GDN state (FP32 math)** | `mtp=0` | **`79.21`** *(up to `80.18`)* | **`7,615` / `7,739` / `7,577` / `6,182`** | **`43.60 GB`** | **`~2.8 s`** |
| **Sparkles — `Recipe B+` (`--mtp 1`)** | Same | **MTP=1** | **`98.17`** *(`80.2%` acc, up to `110.3`)* | **`7,615` / `7,739` / `7,577` / `6,182`** | **`43.65 GB`** | **`~2.8 s`** |
| **Sparkles — `Recipe B+` (`DFlash2 NVFP4+SWITCH`)** | Same + **NVFP4 DFlash2 + `SWITCH` + Suffix** | **Adaptive** | **`138.77` mean** (**`283.85`** JSON, **`132.2`** math) | **`7,615` / `7,739` / `7,577` / `6,182`** | **`44.13 GB`** | **`~3.1 s`** |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | `—` / `~6,110` / `~6,387` / `—` | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code | `—` / `~1,900` / `~4,300` / `—` | `~90 GiB` | `~525 s` |

#### Per-Prompt `c1` Decode (`Recipe B+`, `max_tokens=128`, 3 warm reps)

| Prompt | `mtp=0` FP32 GDN | `mtp=0` `--gdn-state-bf16` | `--mtp 1` (`acc`) | `DFlash2` NVFP4+`SWITCH`+Suffix (`avg_acc`, `0` diffs vs eager) |
|---|---:|---:|---:|---:|
| `prose` | `77.29` | `78.70` | `93.03` (`0.716`) | **`93.32`** (`2.048`) |
| `code_cuda` | `77.56` | `79.09` | `102.52` (`0.853`) | **`117.66`** (`2.702`) |
| `math_reasoning` | `79.23` | `79.88` | `99.00` (`0.800`) | **`132.24`** (`3.024`) |
| `multilingual` | `76.94` | `78.57` | `92.42` (`0.740`) | **`100.31`** (`2.352`) |
| `tool_json` | `78.51` | **`80.18`** | `110.30` (`1.000`) | **`283.85`** (`8.000`) |
| `multiturn_chat` | `77.34` | `78.84` | `91.73` (`0.703`) | **`105.22`** (`2.377`) |
| **6-Prompt Mean** | **`77.81`** | **`79.21`** (`+1.8%`) | **`98.17`** (`0.802`) | **`138.77`** (**`+78.3%`** vs `mtp=0`) |

#### Single-Prompt & Ragged Multi-Request Warm Prefill (`Recipe B+`, 3 warm reps)

| Workload | Total Tokens | Chunk | Sprint 5C (`e48a607`) | **Sprint 6D Unified (`e6dd804`)** | Wall Time | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Single `4K` | `4,096` | `4096` | `7,082 tok/s` | **`7,614.8 tok/s`** | `537.9 ms` | **`+7.5%`** |
| Single `8K` (`c4096` / `c8192`) | `8,199` | `4096` / `8192` | `7,041` / `7,135 tok/s` | **`7,462.5` / `7,739.2 tok/s`** | `1,059.4 ms` | **`+8.5%`** |
| Single `32K` (`c4096` / `c8192`) | `32,814` | `4096` / `8192` | `6,753` / `— tok/s` | **`7,284.4` / `7,576.7 tok/s`** | `4,330.9 ms` | **`+12.2%`** |
| Single `128K` | `130,955` | `4096` | `5,831 tok/s` | **`6,182.0 tok/s`** | `21.18 s` | **`+6.0%`** |
| **Ragged `c4 × 2K`** | `8,192` | `8192` | *(seq only)* | **`8,274.0 tok/s`** | **`990.1 ms`** | **New (sub-1s 8K!)** |
| **Ragged `c8 × 2K`** | `16,384` | `8192` | *(seq only)* | **`8,222.4 tok/s`** | `1,992.6 ms` | **New** |
| **Ragged `c4 × 4K`** | `16,384` | `8192` | *(seq only)* | **`7,941.6 tok/s`** | `2,063.1 ms` | **New** |
| **Ragged `c4 × 8K`** | `32,768` | `8192` | *(seq only)* | **`7,891.5 tok/s`** | `4,152.3 ms` | **New** |

### Axis 2 — Long-Context Scaling (`32K` & `128K`, Unpaged & Live Paged SSE)

| Context & Mode | Prefill (tok/s) | `mtp=0` Decode | `mtp=1` Decode | `DFlash2` NVFP4 / `--gdn-state-bf16` | Peak GPU RAM | Needle Gate |
|---|---:|---:|---:|---:|---:|---|
| **`32K` Unpaged (`c1`, `c8192`)** | **`7,568.5`** | **`75.12 tok/s`** | **`105.38 tok/s`** | **`129.80 tok/s`** (`DFlash2`, `3/3`) | `48.47 GB` | **`3/3` PASS** (**`7/7` total**) |
| **`128K` Unpaged (`c1`, `c4096`)** | **`6,143.9`** | **`72.02 tok/s`** | **`105.08 tok/s`** | **`73.70 tok/s`** (`--gdn-state-bf16`) | `46.97 / 46.94 GB` | **`1/1` PASS** (all 3 modes) |
| **`32K` Live Paged `sparkles_server` SSE** | **`5,383.2`** (`6.10 s` TTFT) | **`73.28 tok/s`** | — | *(direct `page_table` GQA-8 + FP8 TC)* | `2,400` pages | **`3/3` PASS** |
| **`128K` Live Paged `sparkles_server` SSE** | **`4,820.2`** (`27.2 s` TTFT) | **`68.75 tok/s`** | — | *(direct `page_table` GQA-8 + FP8 TC)* | `8,300` pages | **`1/1` PASS** |
| **`1M` (`1,048,576` tok)** | *(ring-buffered FP8 indexer + FP8 KV)* | *(verified alloc & run)* | — | — | **`60.67 GiB`** | — |

### Axis 3 — Concurrent Scaling (`c1..c32`), `--gdn-state-bf16`, Batched Speculation & Live OpenAI SSE

| Concurrency (`Recipe B+`) | `mtp=0` FP32 GDN (`agg` / `user`) | `mtp=0` `--gdn-state-bf16` (`agg`, RAM Δ) | Batched `--mtp 1` (`agg` / `user`) | Peak RAM (FP32 / BF16) |
|---|---:|---:|---:|---:|
| **`c1`** (`128t`) | `76.47` (`76.47`) | **`79.26`** (`-0.03 GB`) | `98.17` (`98.17`) | `43.63 / 43.60 GB` |
| **`c2`** (`128t`) | `112.37` (`56.19`) | — | **`132.40`** (`66.20`) | `43.75 GB` |
| **`c4`** (`128t`) | **`164.16`** (`41.04`) | **`172.28`** (`-0.13 GB`) | **`200.71`** (`50.18`) | `44.00 / 43.87 GB` |
| **`c8`** (`128t`) | `226.47` (`28.31`) | — | **`277.69`** (`34.71`) | `44.50 GB` |
| **`c16`** (`128t` / `64t` `c1K`) | `323.12` *(15/16 uniq)* | **`466.35` / `490.85`** (`-0.50 GB`) | — | `45.52 / 45.02 GB` |
| **`c32`** (`128t` / `64t` `c4K`) | `546.18` / `589.60` | **`649.81` / `702.93`** (**`-1.00 GB`**) | — | `50.43 / 49.43 GB` (`46.55` @ `c1K`) |
| **`c4 @ 32K`** (`131K` KV) | **`181.41`** (`45.35`, prefill `7,590`) | — | — | `50.11 GB` |

#### Lossless Batched `c2` & `c4` `--dflash2` + per-session `SuffixIndex` (`max_tokens=256`, 3 warm reps)

| Domain | `c2` DFlash2 (`agg` / `user`, `avg_acc`) | `c4` DFlash2 FP32-GDN (`agg` / `user`, `avg_acc`) | `c4` DFlash2 `--gdn-state-bf16` (`agg` / `user`) |
|---|---:|---:|---:|
| **`tool_json`** | **`374.16`** (`187.08`, `6.20`) | **`733.26`** (`183.32`, `7.27`, `0` diffs) | **`738.05`** (`184.51`, `44.61 GB`, `0` diffs) |
| **`code_cuda`** | **`192.42`** (`96.21`, `2.88`) | **`370.58`** (`92.65`, `3.28`) | **`412.30`** (`103.08`) |
| **`math_reasoning`** | **`207.78`** (`103.89`, `2.98`) | **`274.57`** (`68.64`, `2.95`) | **`352.70`** (`88.18`) |
| **`prose`** | **`142.38`** (`71.19`, `1.90`) | **`206.91`** (`51.73`, `1.92`) | **`221.80`** (`55.45`) |

#### Live OpenAI Serving Server (`build/sparkles_server`, Paged KV + Speculative Decoding, `Recipe B+`)

| Serving Mode (`/v1/chat/completions` SSE, `128` tok) | Plain SSE (`decode` / `E2E`) | **Speculative SSE (`decode` / `E2E`)** | Speedup / Notes |
|---|---:|---:|---|
| **`c1` 3-Domain Mean (`--dflash2` NVFP4+`SWITCH`+Suffix)** | `77.67` (`71.94`) | **`136.45 tok/s`** (`115.58`) | **`+75.7%`** (`prose=96.6`, `code=122.9`, **`json=189.9` / `227.4`** structured) |
| **`c2` Concurrent (`--mtp 1`)** | `109.71` (`98.65`) | **`135.88 tok/s`** (`114.28`) | **`+23.9%`** decode (`67.9/user`, `75.4%` acc) |
| **`c4` Concurrent (`--mtp 1`)** | `154.63` (`140.23`) | **`199.50 tok/s`** (`163.54`) | **`+29.0%`** decode (`49.9/user`, `76.7%` acc) |
| **`c8` Concurrent (`--mtp 1`)** | `232.25` (`187.58`) | **`277.80 tok/s`** (`213.33`) | **`+19.6%`** decode (`34.7/user`, `77.9%` acc) |
| **Hybrid Prefix Cache & E2E Suite** | `3.28 s` cold boot (`45.22 GB`) | **`11/11` E2E PASS** (`4.35×` visible-key TTFT hit) | Streaming partial JSON tool deltas, strict HTTP 400 validation |

---

## Quick Start

### 1. Requirements
- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU
- **CUDA Toolkit 13.5** (`/usr/local/cuda-13.5`, cuBLASLt 13.10+)
- Pre-quantized `.q4gb10` checkpoint from [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles) + HF `Qwen/Qwen4-35B-A3B` directory (for tokenizer + one-time `--save-ple-fp8`), plus optional [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for `--dflash2`.

### 2. Build & Run All Parity Suites

```bash
make clean && make -j8 all build/test_engine_parity build/sparkles_server build/test_serving_engine
make test          # 9/9 engine parity (incl. Test 7 P0+hygiene, Test 8 batched --mtp 1, Test 9A/9B/9C ragged prefill)
make test-serving  # 8/8 serving parity (incl. Test 6 paged GQA-8/FP8-TC QSA, Test 7 batched MTP-1, Test 8 coalescing+burst)
python3 tests/test_tokenizer_parity.py  # 14/14 C++ BPE + Jinja chat template parity
python3 tests/test_server_e2e.py        # 11/11 live HTTP/SSE OpenAI server E2E (incl. DFlash2+SWITCH & batched MTP-1)
```

Expected build output: **0 compiler warnings** and **0 `ptxas` local-memory spills** across all binaries.

### 3. One-Time Pre-Bake `PLEFP8` (`~2.8 s` Warm Startup!)

```bash
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin
```

### 4. Start the Speculative OpenAI-Compatible Serving Server (`build/sparkles_server`)

```bash
# Single-user NVFP4 DFlash2 + SWITCH + SuffixIndex fast path (136.5 mean / 189.9-227.4 tok/s JSON SSE!)
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-fp8 --indexer-fp8 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec \
  --max-batch 8 --max-ctx 16384 \
  --host 127.0.0.1 --port 8000

# Or multi-user lossless Batched MTP-1 SSE (135.9 c2 / 199.5 c4 / 277.8 c8 tok/s!)
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-fp8 --indexer-fp8 --mtp 1 \
  --max-batch 8 --max-ctx 16384 \
  --host 127.0.0.1 --port 8000
```

Supports `/v1/chat/completions` (streaming SSE & non-streaming, `<think>` reasoning separation, streaming partial JSON tool-call deltas, `stream_options.include_usage`), `/v1/completions`, `/v1/models`, and `/health`.

### 5. Run Standalone CLI Benchmarks (`build/qwen4_engine`)

```bash
# Single-user NVFP4 DFlash2 + Adaptive + SuffixIndex + CUDA 13.5 SWITCH Graph (138.8 mean / 283.9 tok/s JSON!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# Lossless batched c2..c4 DFlash2 + per-session SuffixIndex (up to 738.1 tok/s tool_json / 412.3 code!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --batch 4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench-reps 3 --bench

# High-concurrency batching with --gdn-state-bf16 (c32: 649.8-702.9 tok/s, -1.00 GB RAM!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --batch 32 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench-reps 3 --bench

# Ragged multi-request parallel prefill (c4x2K = 8,274 tok/s, sub-1s 8K!) & 128K single-prompt (6,182 tok/s)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --batch 4 --batch-prompts-file prompts_4x2k.txt --prefill-chunk 8192 \
  --max-tokens 1 --bench-reps 3 --bench
```

---

## Architecture & Engineering Overview

| Subsystem | Key Design in Sparkles |
|---|---|
| **Container (`Q4GB10` v1 + `PLEFP8`)** | 256-byte aligned binary format ([`src/q4gb10_format.h`](src/q4gb10_format.h)) sharing ONE weight layout between decode GEMVs and cuBLASLt/SM121 prefill TCs (`128×4` swizzled UE4M3 NVFP4 scales, row-scaled FP8, full CRC32 verification) + pre-baked `PLEFP8` v1 (`--ple-fp8-file`, `~2.8 s` warm boot). |
| **Decode (`c1`) & `--gdn-state-bf16`** | 128-bit vectorized NVFP4/FP8 GEMVs, `T<=2` SIMT fusions (`hc_up_mix_fp8`, `gdn_conv_silu_prep_decode`, 4-warp coop `moe_router_bf16_topk_fused`) with PDL, SM121 TC `hc.up+hc_mix` (`T=3..32`), fused batch GDN conv+prep, lossless 4-plane pruned `lm_head`, and opt-in **`--gdn-state-bf16`** (BF16 recurrent state with 100% FP32 register math, `-1.00 GB` at `c32`, `c1=79.2`, `c32=650–703 tok/s`). |
| **NVFP4 DFlash2 (`c1` & Batched `c2–c4`)** | Exact `RadixArk/Qwen4-35B-A3B-Dflash2` 5-layer parallel block-8 drafter in **NVFP4 (`2.01 ms/draft`)** with post-MLP `attn_hc` `d_mixed` tap, 3-bit packed draft head, GQA-4×2 shared-KV attention, **CUDA 13.5 Conditional `SWITCH` verify graph (`kd=0..7` on GPU + 1-round-ahead async overlap)**, per-session zero-VRAM `SuffixIndex`, and lossless batched `c2..c4` verify (`738.1 tok/s` `c4 tool_json`, `412.3` `c4 code`). |
| **Long Context (`128K → 1M`, Unpaged & Paged)** | `--kv-fp8` + `--indexer-fp8` (`10.96 KB/tok`), **direct `page_table` GQA-8 shared-KV decode & batch-decode QSA** + **direct paged FP8 TC sparse prefill**, fused-histogram multi-block top-K, Cody-Waite FP64-angle RoPE, and ring-buffered QSA indexer (`73.3` / `68.8 tok/s` live paged SSE @ `32K`/`128K`, `60.67 GiB` @ `1M`). |
| **Deterministic Ragged Prefill (`6.2–8.3K tok/s`)** | Ragged multi-request super-batching (`c4×2K = 8,274 tok/s`), **L2-hot micro-tiled HC (80 blocks) & GDN WY recurrence**, expert-contiguous MoE mid, **slice-major packed `2×32b u64` deterministic `int32` MoE atomics + split-N hot-expert worklist** (`5/5` bit-exact 8K), native SM121 FP8 TC sparse QSA, and selective cuBLASLt 13.10 NVFP4. |
| **OpenAI Serving Engine (`sparkles_server`)** | Continuous batching + chunked prefill interleaving, CoW paged KV (`16` tok/page) + bounded GPU hybrid GDN/PLE prefix cache + `<think>`-stripped visible-key slot affinity, bounded prefix-aware batch coalescing, **live NVFP4 DFlash2+`SWITCH` (`136.5` mean / `227.4` JSON SSE)** & **live lossless batched `--mtp 1` (`199.5` c4 / `277.8` c8 SSE)**, on-GPU multi-CTA radix sampler, C++17 BPE + Jinja, and streaming partial JSON tool-call deltas. |

---

## Repository Layout

- [`src/q4gb10_format.h`](src/q4gb10_format.h) — `Q4GB10` v1 & `PLEFP8` v1 binary container formats and `128×4` NVFP4 scale swizzle
- [`src/qwen4_config.h`](src/qwen4_config.h) — Model configuration, runtime options (`--gdn-state-bf16`, paged KV, speculation), & C++ engine/serving API
- [`src/qwen4_common.cuh`](src/qwen4_common.cuh) & [`src/qwen4_kernels.h`](src/qwen4_kernels.h) — Shared SM121a PTX/PDL helpers & host kernel declarations
- [`src/kernels_decode.cu`](src/kernels_decode.cu) — Single-user & `B ≤ 32` SM121 `hi+lo` BF16-TC / K=256 FP8-TC GEMVs, TC `hc.up+hc_mix`, batched MTP-1 & batched DFlash2 verify, & pruned/TC `lm_head`
- [`src/kernels_moe.cu`](src/kernels_moe.cu) — Fused router+top-K, deduplicated `v8.b32` TC MoE, expert-contiguous MoE mid, slice-major packed `2×32b u64` deterministic `int32` MoE reduce, & split-N hot-expert worklist
- [`src/kernels_gdn_ple.cu`](src/kernels_gdn_ple.cu) — L2-hot micro-tiled `ldmatrix` GDN FP16 WY TC recurrence (single-seq & ragged), fused decode & batch-decode conv+SiLU+prep, BF16/FP32 GDN state kernels, & Layer-1 PLE n-gram kernels
- [`src/kernels_qsa.cu`](src/kernels_qsa.cu) — Direct `page_table` GQA-8 shared-KV QSA decode/batch-decode, fused-hist top-K, SM121 FP8 TC sparse prefill QSA (unpaged, paged & ragged), & CoW paged-KV serving kernels
- [`src/kernels_prefill_hc.cu`](src/kernels_prefill_hc.cu) — Fused HC `up+mix` / PDL decode & L2-hot micro-tiled BF16/FP8/NVFP4 prefill HC pipelines
- [`src/kernels_sampler.cu`](src/kernels_sampler.cu) — On-GPU multi-CTA radix top-k / min-p / top-p / temperature sampler
- [`src/dflash2.cu`](src/dflash2.cu), [`src/dflash2.h`](src/dflash2.h), & [`src/suffix_draft.h`](src/suffix_draft.h) — NVFP4 DFlash2 parallel drafter (`c1` & batched `c2..c4`), verify/rollback, & per-session zero-VRAM `SuffixIndex`
- [`src/qwen4_engine.cu`](src/qwen4_engine.cu) & [`src/main.cu`](src/main.cu) — Engine lifecycle, ragged prefill, CUDA 13.5 `SWITCH` graph, serving batch MTP-1, & CLI
- [`src/sparkles_server.cpp`](src/sparkles_server.cpp), [`src/sparkles_scheduler.cpp`](src/sparkles_scheduler.cpp), [`src/qwen4_bpe.cpp`](src/qwen4_bpe.cpp), [`src/sparkles_jinja.h`](src/sparkles_jinja.h), [`src/sparkles_json.h`](src/sparkles_json.h) — Standalone OpenAI HTTP/SSE server, prefix-coalescing speculative scheduler, BPE tokenizer, Jinja engine, & JSON parser
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu), [`tests/test_serving_engine.cu`](tests/test_serving_engine.cu), [`tests/test_tokenizer_parity.py`](tests/test_tokenizer_parity.py), [`tests/test_server_e2e.py`](tests/test_server_e2e.py) — Full automated correctness (`9/9`), serving (`8/8`), tokenizer (`14/14`), & live E2E (`11/11`) test suites
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py) & [`tools/quant_helper.cu`](tools/quant_helper.cu) — GPU-accelerated MSE-optimal NVFP4 / FP8_ROW quantizer
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) & [`docs/results_full.tsv`](docs/results_full.tsv) — HF model card & full Sprint 1–6D autoresearch ledger

---

## License & Credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
