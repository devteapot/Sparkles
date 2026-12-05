# Sparkles ✨ — Standalone Blackwell CUDA Engine & OpenAI Serving Server for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

**Sparkles** is a zero-dependency C++17 / CUDA 13.5 inference engine and production OpenAI-compatible HTTP/SSE serving server built from scratch for **`Qwen/Qwen4-35B-A3B`** on the **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X)**. It implements the full `qwen4_moe` hybrid architecture — 30 Gated DeltaNet (GDN) layers, 10 Qwen Sparse Attention (QSA) layers with block-key indexer, 256-expert top-8 MoE + shared expert, 4-stream Hyper-Connections (HC), Layer-1 PLE n-gram table, built-in Multi-Token Prediction (MTP, single-user & batched `c2..c8`), **NVFP4 DFlash2 block-8 parallel drafting + CUDA 13.5 Conditional `SWITCH` Graph + SuffixIndex hybrid**, and a **continuous-batching paged-KV OpenAI server (`build/sparkles_server`)** — with **zero compiler warnings**, **zero `ptxas` local-memory spills**, **`8/8` engine parity**, **`5/5` serving parity**, **`14/14` tokenizer parity**, **`9/9` live server E2E**, and **`7/7` Needle-in-a-Haystack recall**.

- **Code**: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- **Pre-quantized `Q4GB10` v1 checkpoints**: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- **Base model**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **DFlash2 drafter**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Highlights (Sprint 5C Unified Solo Qualification on NVIDIA DGX Spark GB10, CUDA 13.5)

- **Single-User (`c1`) Decode + NVFP4 DFlash2 + CUDA 13.5 `SWITCH` Graph**:
  - **`Recipe B+`** (`--ple-fp8-file --kv-fp8 --indexer-fp8`, **`43.6 GB`** RAM): **`77.94 tok/s`** plain (`mtp=0`), **`98.61 tok/s`** (`mtp=1`, `80.2%` accept, up to `110.7`), and **`139.49 tok/s` 6-prompt mean** (`avg_accept=3.474`, `avg_draft_ms=2.01 ms`, **`0` diffs `SWITCH` vs eager**) with `--dflash2 --dflash2-nvfp4 --dflash2-adaptive --suffix-spec` — hitting **`280.97 tok/s` (`282.37` @ `kd=7`, `8.000` acc) on `tool_json`**, **`137.54 tok/s` on `math_reasoning`**, **`116.30 tok/s` on `code_cuda`**, **`107.43 tok/s` on `multilingual`**, **`102.88 tok/s` on `multiturn_chat`**, and **`91.84 tok/s` on `prose`**!
  - **32K Needle DFlash2**: **`134.75 tok/s`** decode (`avg_accept=4.000`, `6,647 tok/s` prefill, **`3/3` exact codes**)!
- **>7.1K tok/s Deterministic SOTA Prefill**: **`7,082 tok/s`** (`4K`, `0.58 s`), **`7,041 tok/s`** (`8K c4096`) / **`7,135 tok/s`** (`8K c8192`), **`6,753 tok/s`** (`32K`, `4.85 s`), and **`5,831 tok/s`** (`128K`, `22.5 s`) via **100% bit-exact deterministic L2-resident `int32` fixed-point MoE reduce** (`5/5` identical FP32 logit SHA-256), hot-first descending expert scheduling, **native SM121 FP8 Tensor-Core sparse prefill QSA (`m16n8k32`)**, hardware `ldmatrix` WY GDN recurrence, and selective cuBLASLt 13.10 NVFP4.
- **Flat 128K Long-Context Scaling (`4K → 32K → 128K → 1M`)**: 128K GQA-8 shared-KV QSA decode + fused-histogram multi-block top-K keeps decode **virtually flat from 32K to 128K**: **`73.85 tok/s` (`32K`) → `73.74 tok/s` (`128K`, `46.96 GB`)** at `mtp=0`, **`77.78–90.29 tok/s` (`32K`) / `82.10–95.16 tok/s` (`128K`, `47.11 GB`)** at `mtp=1`, **`7/7` exact Needle-in-a-Haystack**, and verified **1M (`1,048,576`) context** residency in **`60.67 GiB`**.
- **Concurrent Sessions (`c1..c32`) + Lossless Batched Speculative Decoding (`--batch 2..8 --mtp 1`)**:
  - `mtp=0` (`Recipe B+`): **`112.6` (`c2`)**, **`160.4` (`c4`)**, **`245.0` (`c8`)**, **`407.4` (`c16`, `429.7 @ 64t`)**, **`586.3` (`c32`, `622.2 @ 64t`, `47.55 GB`)**, and **`203.2 tok/s` (`50.8/user`, `6,756 tok/s` prefill, `47.29 GB`) at `c4 @ 32K`**.
  - **Batched `--mtp 1` with Deferred-Commit Fused GDN Verify**: **`140.15 tok/s` (`c2`, `+24.5%`, `70.1/user`)**, **`206.39 tok/s` (`c4`, `+28.7%`, `51.6/user`)**, and **`305.69 tok/s` (`c8`, `+24.8%`, `38.2/user`, `8/8` sessions bit-exact vs `mtp=0`, `44.66 GB`)**!
- **Production OpenAI Serving Server (`build/sparkles_server`)**: Standalone zero-dependency C++17 HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) with continuous batching, chunked prefill interleaving, **CoW paged KV + hybrid GDN/PLE prefix cache (`6.98×` TTFT speedup: `554.7 ms → 79.5 ms`)**, live idle-slot affinity, **on-GPU multi-CTA radix top-k/min-p/top-p/temperature sampler**, native C++17 Qwen4 BPE tokenizer + Jinja chat templates, and **streaming partial JSON tool-call deltas** (`3.03 s` boot, `78.72 tok/s` `c1` SSE, `157.12 tok/s` `c4` concurrent SSE).
- **Instant Startup**: **`2.75–2.97 s` warm boot** (`3.03 s` full HTTP server `/health`) via pre-baked `PLEFP8` (`--ple-fp8-file`) and MemAvailable-guarded parallel async I/O (`~35×` faster than `vLLM` `~110 s` and `~170×` faster than `SGLang` `~525 s`).

---

## Verified 3-Axis Solo Benchmarks on NVIDIA DGX Spark (GB10)

All Sparkles Sprint 5C measurements below were collected uncontested on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5 / cuBLASLt 13.10) on the unified `autoresearch/gb10-opt` build (`6cbbee4`, **0 warnings, 0 `ptxas` spills, `8/8` engine parity, `5/5` serving parity, `14/14` tokenizer parity, `9/9` E2E, `7/7` needles, `5/5` bit-exact prefill determinism, `0` diffs `SWITCH` vs eager**). External `vLLM` and `SGLang` GB10 reference numbers are cited from [`docs/spark_recipes_research.md`](docs/spark_recipes_research.md); `antirez/ds4` roofline is from [`bench/THEORY.md`](bench/THEORY.md). Full optimization history (Sprint 1–5C) is in [`docs/results_full.tsv`](docs/results_full.tsv).

### Axis 1 — Single-User (`c1`) Decode, Prefill & Startup

| Engine / Recipe | Quantization & PLE / KV | Speculation | `c1` Decode (tok/s) | 4K / 8K / 32K / 128K Prefill (tok/s) | Peak RAM | Boot (Warm / Cold) |
|---|---|---|---:|---:|---:|---:|
| **Sparkles — `Recipe B+` (Recommended)** | NVFP4 exp/mid-dense + FP8 protected + **FP8 PLE/KV/Idx** | `mtp=0` | **`77.94`** *(6p mean: `77.0–79.9`)* | **`7,082` / `7,041` (`7,135` c8K) / `6,753` / `5,831`** | **`43.6 GB`** | **`2.8 s`** / `~14 s` |
| **Sparkles — `Recipe B+` (`mtp=1`)** | Same (`43.6 GB` total) | **MTP=1** | **`98.61`** *(`80.2%` acc, up to `110.7`)* | **`7,082` / `7,041` / `6,753` / `5,831`** | **`43.6 GB`** | **`2.8 s`** / `~14 s` |
| **Sparkles — `Recipe B+` (`DFlash2 NVFP4+SWITCH`)** | Same + **NVFP4 DFlash2 (`2.01 ms`) + `SWITCH` + Suffix** | **Adaptive / `kd=7`** | **`139.49` mean** (**`281.0` / `282.4`** JSON, **`137.5`** math) | **`7,082` / `7,041` / `6,753` / `5,831`** | **`44.2 GB`** | **`~3.1 s`** |
| **Sparkles — `Recipe B` (Sprint 4C ref)** | NVFP4 exp/GDN/QSA/shared + FP8 HC/LM + **FP8 PLE/KV/Idx** | `mtp=0` / `mtp=1` | **`86.66`** / **`108.8`** | `—` / `6,550` / `6,369` / `—` | **`43.3 GB`** | **`2.8 s`** |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | `—` / `~6,110` / `~6,387` / `—` | `util=0.68` | `~110 s` |
| `vLLM` NVFP4 (SSD, `tonyd2wild`) | RadixArk NVFP4 exp, BF16 dense, SSD PLE, FP8 KV | MTP=1 | `48.1` prose | `~5,030` (9K) | `~80 GiB` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code | `—` / `~1,900` / `~4,300` / `—` | `~90 GiB` | `~525 s` |
| `vLLM` FP8 (`tonyd2wild`) | Qwen4-FP8 exp, BF16 dense, FP8 KV | `mtp=0` / MTP=1 | `30.6` / `42.8` | `~4,000` (9.6K) | `~81.6 GiB` | `~130 s` |
| `antirez/ds4` Q4 (roofline ref) | Q8_0 dense + MXFP4 exp (`3.20 GB/tok`) | `mtp=0` | `~72.0` *(theoretical roof)* | — | `~66 GB` | — |

#### Per-Prompt Single-User Decode Breakdown (`Recipe B+`, `max_tokens=128`, 3 warm reps)

| Prompt | `mtp=0` (tok/s) | `mtp=1` (tok/s, acc) | `DFlash2` NVFP4+Adaptive+Suffix+`SWITCH` (tok/s, avg_acc, draft_ms) | `DFlash2` Fixed `kd=7` (tok/s, avg_acc) |
|---|---:|---:|---:|---:|
| `prose` | `77.20` | `93.44` (`0.716`) | **`91.84`** (`2.048`, `1.97 ms`, `0` diffs) | — |
| `code_cuda` | `77.94` | `103.08` (`0.853`) | **`116.30`** (`2.702`, `2.00 ms`, `0` diffs) | `101.97` (`2.702`) |
| `math_reasoning` | `78.08` | `99.58` (`0.800`) | **`137.54`** (`3.175`, `1.96 ms`, `0` diffs) | — |
| `multilingual` | `76.99` | `93.00` (`0.740`) | **`107.43`** (`2.540`, `1.98 ms`, `0` diffs) | — |
| `tool_json` | `79.90` | `110.67` (`1.000`) | **`280.97`** (`8.000`, `2.07 ms`, `0` diffs) | **`282.37`** (`8.000`) |
| `multiturn_chat` | `77.54` | `91.92` (`0.703`) | **`102.88`** (`2.377`, `2.08 ms`, `0` diffs) | — |
| **6-Prompt Mean** | **`77.94`** | **`98.61`** (`0.802`) | **`139.49`** (`3.474`, `2.01 ms`, **`+79.0%` vs `mtp=0`**) | — |

### Axis 2 — Long-Context Scaling & Needle Recall (`Recipe B+`, `--ple-fp8-file --kv-fp8 --indexer-fp8`)

| Context Length | Prefill Throughput (ms) | `mtp=0` Decode (`%` of `c1`) | `mtp=1` Decode (`acc`) | `DFlash2` NVFP4 (`avg_acc`) | Peak GPU RAM | Needle Gate |
|---|---:|---:|---:|---:|---:|---|
| **Short (`~100` tok)** | — | **`77.94 tok/s`** (`100%`) | **`98.61 tok/s`** (`0.80`) | **`139.49 tok/s`** (`3.47`) | `43.63 GB` | — |
| **2.5K (`2,503` tok)** | `4,688 tok/s` | `76.30 tok/s` | — | — | `44.2 GB` | **1/1 PASS** |
| **4K (`4,096` tok)** | **`7,082 tok/s`** (`578 ms`) | — | — | — | `45.5 GB` | — |
| **8K (`8,192` tok)** | **`7,041` / `7,135` (c8K)** (`1,148 ms`) | **`77.46 tok/s`** (`99.4%`) | — | — | `45.6 GB` | **3/3 PASS** |
| **32K (`32,768` tok)** | **`6,753 tok/s`** (`4,852 ms`) | **`73.85 tok/s`** *(needle: `76.81`)* (`94.8%`) | **`77.78–90.29 tok/s`** (`0.50–0.80`) | **`134.75 tok/s`** (`4.00`, `3/3` PASS) | **`45.90 GB`** | **3/3 PASS** (**`7/7`**) |
| **128K (`131,072` tok)** | **`5,831 tok/s`** (`22,479 ms`) | **`73.74 tok/s`** (`94.6%`, **flat vs 32K!**) | **`82.10–95.16 tok/s`** (`0.60–0.88`) | — | **`46.96–47.11 GB`** | — |
| **1M (`1,048,576` tok)** | *(1M ring indexer + FP8 KV)* | *(verified clean alloc & run)* | — | — | **`60.67 GiB`** | — |

### Axis 3 — Concurrent Sessions (`c1..c32`), Lossless Batched MTP-1 & Live OpenAI Serving SSE

| Mode / Concurrency | `mtp=0` Agg. (tok/s) | `mtp=0` / User | **Batched `--mtp 1` Agg.** (`Δ`) | **Batched `--mtp 1` / User** (`avg_acc`) | Peak GPU RAM | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`c1`** (`128t`) | **`76.82`** *(77.94 6p)* | `76.82` | **`98.61`** (`+26.5%`) | `98.61` (`1.802`) | `43.63 GB` | `DFlash2 NVFP4`: **`139.49`** (`282.4` peak) |
| **`c2`** (`128t`) | **`112.61`** | `56.30` | **`140.15`** (**`+24.5%`**) | **`70.07`** (`1.771`) | `43.78 GB` | Deferred-Commit Fused GDN Verify |
| **`c4`** (`128t`) | **`160.35`** | `40.09` | **`206.39`** (**`+28.7%`**) | **`51.60`** (`1.793`) | `44.07 GB` | Beats `vLLM` NVFP4 `c4` (`141–153` prose) |
| **`c8`** (`128t`) | **`244.99`** | `30.62` | **`305.69`** (**`+24.8%`**) | **`38.21`** (`1.790`) | `44.66 GB` | **8/8 sessions 100% bit-exact vs `mtp=0`** |
| **`c16`** (`128t` / `64t`) | **`407.44`** / **`429.68`** | `25.46` / `26.86` | — | — | `45.52 GB` | Per-`B` CUDA Graph + `v8.b32` TC MoE |
| **`c32`** (`128t` / `64t`) | **`586.31`** / **`622.16`** | `18.32` / `19.44` | — | — | **`47.55 GB`** | Full `B=32` static-arena isolation |
| **`c4 @ 32K`** (`131K` KV) | **`203.20`** | **`50.80`** | — | — | **`47.29 GB`** | Prefill: **`6,756 tok/s`** |

#### Live OpenAI Serving Server (`build/sparkles_server`, Paged KV + Hybrid Prefix Cache, `Recipe B+`)

| Serving Metric (`127.0.0.1`, `/v1/chat/completions` SSE) | Measured Result |
|---|---|
| **Cold-start to `/health` (`200 OK`)** | **`3.03 s`** (`46.34 GB` unified RAM, `4,096` KV pages, `max_batch=16`) |
| **Single-User (`c1`) Streaming SSE (`128` tok)** | **`78.72 tok/s`** decode (`71.23 tok/s` E2E, `183.5 ms` TTFT) |
| **Concurrent `c4` Streaming SSE (`4 × 128` tok)** | **`157.12 agg tok/s`** (`39.28 tok/s/user`, `262.3 ms` mean TTFT) |
| **Hybrid Prefix Cache (`~2,942`-tok shared system prompt)** | Cold `554.7 ms` → Warm **`79.5 ms`** (`2,917/2,942` cached, **`6.98×` TTFT speedup**) |
| **E2E Verification (`tests/test_server_e2e.py`)** | **`9/9` PASS** (SSE chat, `<think>`-stripped visible-key slot hit `4.12×`, seeded GPU radix sampler, `c4` SSE, strict HTTP 400 validation, streaming partial JSON tool-call deltas) |

---

## Quick Start

### 1. Requirements
- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU
- **CUDA Toolkit 13.5** (`/usr/local/cuda-13.5`, cuBLASLt 13.10+)
- Pre-quantized `.q4gb10` checkpoint from [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles) + HF `Qwen/Qwen4-35B-A3B` directory (for tokenizer + one-time `--save-ple-fp8`), plus optional [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for `--dflash2`.

### 2. Build & Run All Parity Suites

```bash
make clean && make -j8 all build/test_engine_parity build/test_serving_engine
make test          # 8/8 engine parity (incl. Test 7 P0+hygiene & Test 8 batched --mtp 1)
make test-serving  # 5/5 serving engine parity (radix sampler, paged KV, prefix cache, tool deltas, Jinja)
python3 tests/test_tokenizer_parity.py  # 14/14 C++ BPE + Jinja chat template parity
python3 tests/test_server_e2e.py        # 9/9 live HTTP/SSE OpenAI server E2E
```

Expected build output: **0 compiler warnings** and **0 `ptxas` local-memory spills** across `build/qwen4_engine`, `build/sparkles_server`, `build/test_engine_parity`, and `build/test_serving_engine`.

### 3. One-Time Pre-Bake `PLEFP8` (`2.8 s` Warm Startup!)

```bash
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin
```

### 4. Start the OpenAI-Compatible Serving Server (`build/sparkles_server`)

```bash
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-fp8 --indexer-fp8 \
  --max-batch 16 --max-ctx 16384 \
  --host 127.0.0.1 --port 8000
```

Supports `/v1/chat/completions` (streaming SSE & non-streaming, `<think>` reasoning separation, streaming partial JSON tool-call deltas, `stream_options.include_usage`), `/v1/completions`, `/v1/models`, and `/health`.

### 5. Run Standalone CLI Benchmarks (`build/qwen4_engine`)

```bash
# Single-user NVFP4 DFlash2 + Adaptive + SuffixIndex + CUDA 13.5 SWITCH Graph (139.5 mean / 282.4 tok/s JSON!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# Lossless batched speculative decoding (--batch 2..8 --mtp 1: 140.2 c2 / 206.4 c4 / 305.7 c8 tok/s!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --batch 8 --mtp 1 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench-reps 3 --bench

# Long-context (128K context, 47.0 GB RAM, 5,831 tok/s prefill, 73.7 tok/s decode; supports 1M via --max-ctx 1048576)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --max-ctx 131328 --prefill-chunk 4096 --token-ids-file prompt_128k.txt \
  --max-tokens 128 --bench

# High-concurrency batching (B = 1..32, static arena + SM121 BF16-TC + CUDA Graph, 586-622 tok/s @ c32!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --batch 32 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench-reps 3 --bench
```

---

## Architecture & Engineering Overview

| Subsystem | Key Design in Sparkles |
|---|---|
| **Container (`Q4GB10` v1 + `PLEFP8`)** | 256-byte aligned binary format ([`src/q4gb10_format.h`](src/q4gb10_format.h)) sharing ONE weight layout between decode GEMVs and cuBLASLt/SM121 prefill TCs (`128×4` swizzled UE4M3 NVFP4 scales, row-scaled FP8, full CRC32 verification) + pre-baked `PLEFP8` v1 (`--ple-fp8-file`) with MemAvailable-guarded pagecache (`2.8 s` warm boot). |
| **Decode (`c1`)** | 128-bit vectorized NVFP4/FP8 GEMVs, 3 targeted decode fusions (`hc_up_mix_fp8`, `gdn_conv_silu_prep_decode`, 4-warp coop `moe_router_bf16_topk_fused`) with Seppia-style fenced PDL, **lossless 4-plane Cauchy-Schwarz pruned `lm_head`**, and full-cycle CUDA Graph capture (`77.94 tok/s`). |
| **NVFP4 DFlash2 + `SWITCH` Graph** | Exact `RadixArk/Qwen4-35B-A3B-Dflash2` 5-layer parallel block-8 drafter in **NVFP4 (`2.01 ms/draft`)** with post-MLP `attn_hc` `d_mixed` tap, 3-bit packed draft head, GQA-4×2 shared-KV attention, **CUDA 13.5 Conditional `SWITCH` verify graph (`kd=0..7` on GPU with 1-round-ahead async overlap)**, zero-VRAM `SuffixIndex`, and `T=5..8` TC verify synergy (`139.5` mean / `282.4 tok/s` JSON). |
| **Long Context (`128K → 1M`)** | `--kv-fp8` + `--indexer-fp8` (`10.96 KB/tok`), **GQA-8 shared-KV decode attention** + fused-histogram multi-block top-K (`73.85` @ 32K → `73.74 tok/s` @ 128K!), Cody-Waite FP64-angle RoPE, and ring-buffered QSA indexer (`60.67 GiB` @ 1M). |
| **Deterministic Prefill (`5.8–7.1K tok/s`)** | BF16 prefill residual stream (`d_R_bf16` with full `T`-row write-back), **100% deterministic L2-resident `int32` fixed-point MoE reduce** + hot-first descending `exp_meta` bitonic scheduling, **native SM121 FP8 TC sparse prefill QSA (`m16n8k32`)**, hardware `ldmatrix` WY GDN recurrence, and selective native cuBLASLt 13.10 NVFP4. |
| **Multi-Session (`c1..c32`) & Batched MTP-1** | Static-arena state pool (`B ≤ 32`), double-prefetched K=256 FP8 TC, SM121 `hi+lo` BF16-TC dense GEMVs, `v8.b32` deduplicated TC MoE, persistent TC `lm_head`, and **lossless batched `--batch 2..8 --mtp 1` with Deferred-Commit Fused GDN Verify** (`305.7 tok/s` @ `c8 --mtp 1`, `586–622 tok/s` @ `c32`). |
| **OpenAI Serving Engine (`sparkles_server`)** | Continuous batching + chunked prefill interleaving, CoW paged KV (`16` tok/page) + bounded GPU hybrid GDN/PLE prefix cache + `<think>`-stripped visible-key slot affinity (`6.98×` TTFT speedup), on-GPU multi-CTA radix sampler, C++17 Qwen4 BPE + Jinja chat templates, and streaming partial JSON tool-call deltas. |

---

## Repository Layout

- [`src/q4gb10_format.h`](src/q4gb10_format.h) — `Q4GB10` v1 & `PLEFP8` v1 binary container formats and `128×4` NVFP4 scale swizzle
- [`src/qwen4_config.h`](src/qwen4_config.h) — Model configuration, runtime options, & C++ engine/serving API
- [`src/qwen4_common.cuh`](src/qwen4_common.cuh) & [`src/qwen4_kernels.h`](src/qwen4_kernels.h) — Shared SM121a PTX/PDL helpers & host kernel declarations
- [`src/kernels_decode.cu`](src/kernels_decode.cu) — Single-user & `B ≤ 32` SM121 `hi+lo` BF16-TC / K=256 FP8-TC GEMVs, batched MTP-1 Deferred-Commit GDN verify, & pruned/TC `lm_head`
- [`src/kernels_moe.cu`](src/kernels_moe.cu) — Fused router+top-K, deduplicated `v8.b32` TC MoE, deterministic `int32` fixed-point prefill MoE reduce & hot-first `exp_meta` scheduling
- [`src/kernels_gdn_ple.cu`](src/kernels_gdn_ple.cu) — Hardware `ldmatrix` GDN FP16 WY TC recurrence, fused decode conv+SiLU+prep, & Layer-1 PLE n-gram kernels
- [`src/kernels_qsa.cu`](src/kernels_qsa.cu) — 128K GQA-8 shared-KV QSA decode, fused-hist top-K, SM121 FP8 TC sparse prefill QSA, & CoW paged-KV serving kernels
- [`src/kernels_prefill_hc.cu`](src/kernels_prefill_hc.cu) — Fused HC `up+mix` / PDL decode & BF16/FP8/NVFP4 prefill HC pipelines
- [`src/kernels_sampler.cu`](src/kernels_sampler.cu) — On-GPU multi-CTA radix top-k / min-p / top-p / temperature sampler
- [`src/dflash2.cu`](src/dflash2.cu), [`src/dflash2.h`](src/dflash2.h), & [`src/suffix_draft.h`](src/suffix_draft.h) — NVFP4 DFlash2 parallel drafter, `T ≤ 8` verify/rollback, & zero-VRAM `SuffixIndex`
- [`src/qwen4_engine.cu`](src/qwen4_engine.cu) & [`src/main.cu`](src/main.cu) — Engine lifecycle, CUDA 13.5 `SWITCH` graph, continuous-batching hooks, & CLI
- [`src/sparkles_server.cpp`](src/sparkles_server.cpp), [`src/sparkles_scheduler.cpp`](src/sparkles_scheduler.cpp), [`src/qwen4_bpe.cpp`](src/qwen4_bpe.cpp), [`src/sparkles_jinja.h`](src/sparkles_jinja.h), [`src/sparkles_json.h`](src/sparkles_json.h) — Standalone OpenAI HTTP/SSE server, scheduler, BPE tokenizer, Jinja engine, & JSON parser
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu), [`tests/test_serving_engine.cu`](tests/test_serving_engine.cu), [`tests/test_tokenizer_parity.py`](tests/test_tokenizer_parity.py), [`tests/test_server_e2e.py`](tests/test_server_e2e.py) — Full automated correctness, serving, tokenizer, & live E2E test suites
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py) & [`tools/quant_helper.cu`](tools/quant_helper.cu) — GPU-accelerated MSE-optimal NVFP4 / FP8_ROW quantizer
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) & [`docs/results_full.tsv`](docs/results_full.tsv) — HF model card & full Sprint 1–5C autoresearch ledger

---

## License & Credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
