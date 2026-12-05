# Sparkles ✨ — Standalone Blackwell CUDA Engine for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

**Sparkles** is a zero-dependency C++17 / CUDA 13.5 inference engine built from scratch for **`Qwen/Qwen4-35B-A3B`** on the **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X)**. It implements the full `qwen4_moe` hybrid architecture — 30 Gated DeltaNet (GDN) layers, 10 Qwen Sparse Attention (QSA) layers with block-key indexer, 256-expert top-8 MoE + shared expert, 4-stream Hyper-Connections (HC), Layer-1 PLE n-gram table, built-in Multi-Token Prediction (MTP), and **DFlash2 block-8 parallel drafting + SuffixIndex hybrid** — in a modular 5-TU CUDA binary with **zero compiler warnings**, **zero `ptxas` local-memory spills**, and **6/6 automated FP64 & CUDA-Graph parity tests (including `B=32`)**.

- **Code**: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- **Pre-quantized `Q4GB10` v1 checkpoints**: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- **Base model**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **DFlash2 drafter**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Highlights (Solo Qualified on NVIDIA DGX Spark GB10, CUDA 13.5)

- **Single-User (`c1`) Decode + DFlash2×TC-Verify**:
  - **`Recipe B+`** (`--ple-fp8-file --kv-fp8 --indexer-fp8`, **`43.6 GB`** RAM): **`77.5 tok/s`** plain (`mtp=0`), **`93.2 tok/s`** (`mtp=1`, up to `103.9`), **`102.0 tok/s` mean** with `--dflash2 --dflash2-fp8 --dflash2-adaptive --suffix-spec` (**`132.9 tok/s` math**, **`128.4 tok/s` JSON**, **`101.3 tok/s` CUDA code**, **`76.5 tok/s` prose**), and **`144.0 tok/s`** (`avg_accept=4.32`, `0` token diffs) on `tool_json` at fixed `kd=7`!
  - **`Recipe B`** (`43.3 GB` RAM): **`84.6–88.1 tok/s`** plain (`mtp=0`), **`96.5–108.8 tok/s`** (`mtp=1`), **`139.0 tok/s`** adaptive DFlash2 / **`143.6 tok/s`** `kd=7` on `tool_json`.
- **SOTA Prefill Throughput (Beats vLLM 32K SOTA!)**: **`6,808 tok/s`** (`4K`, `0.60 s`), **`6,612 tok/s`** (`8K`, `1.24 s`), **`6,444 tok/s`** (`32K`, `5.09 s` — beating `vLLM` NVFP4 32K `6,387 tok/s`!), and **`5,335 tok/s`** (`128K`, `24.6 s`) via BF16 residual stream (`d_R_bf16`), selective native cuBLASLt 13.10 NVFP4 (`VEC16_UE4M3`), Hybrid Flash-QSA (`MQ4` dense + zero-barrier `ldmatrix` sparse), FP16 WY TC GDN recurrence, and deterministic NVFP4 TC MoE.
- **Long-Context Scaling (`4K → 128K → 1M`)**: **`70.4 tok/s` (`mtp=0`) / `87.6 tok/s` (`mtp=1`) / `84.0 tok/s` (`DFlash2`)** at **32K** (`45.95 GB`), **`65.6 tok/s` (`mtp=0`)** at **128K** (`45.84 GB`), **`7/7` exact Needle-in-a-Haystack** recall across `2.5K / 8K / 32K` (`0` token diffs with DFlash2), and verified **1M (`1,048,576`) context** residency in **`60.7 GiB` RAM**.
- **Concurrent Multi-Session Batching (`--batch 1..32`)**: SM121 lossless `hi+lo` BF16-TC (`m16n8k16`) batched dense GEMVs, 256-bit `v8.b32` deduplicated TC MoE, and persistent TC `lm_head` scale to **`164.1 tok/s` (`c4`)**, **`242.1 tok/s` (`c8`)**, **`404.8 tok/s` (`c16`, `427.7 @ 64t`)**, **`580.9 tok/s` (`c32`, `623.7 @ 64t`, `47.55 GB`)** on `Recipe B+` (**`420.5` `c16` / `585.1` `c32`** on `Recipe B`), and **`217.0 tok/s` (`54.26 tok/s/user`, `6,359 tok/s` prefill, `47.35 GB`) at `c4 @ 32K` (`131,256` live KV tokens)**!
- **Instant Startup**: **`2.7–3.3 s` warm boot** (`~12–14 s` cold) via pre-baked `PLEFP8` (`--ple-fp8-file`) and MemAvailable-guarded parallel async I/O (`~35×` faster than `vLLM` `~110 s` and `~170×` faster than `SGLang` `~525 s`).

---

## Verified 3-Axis Solo Benchmarks on NVIDIA DGX Spark (GB10)

All Sparkles measurements below were collected uncontested on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5 / cuBLASLt 13.10) on commit `92e1bcc` (`build/qwen4_engine`, **0 warnings, 0 `ptxas` spills, 6/6 parity, 7/7 needles**). External `vLLM` and `SGLang` GB10 reference numbers are cited from [`docs/spark_recipes_research.md`](docs/spark_recipes_research.md) (`sojufx` & `tonyd2wild` DGX Spark benchmarks); `antirez/ds4` roofline is from [`bench/THEORY.md`](bench/THEORY.md). Full optimization history is in [`docs/results_full.tsv`](docs/results_full.tsv).

### Axis 1 — Single-User (`c1`) Decode, Prefill & Startup

| Engine / Recipe | Quantization & PLE / KV | Speculation | `c1` Decode (tok/s) | 4K / 8K / 32K / 128K Prefill (tok/s) | Peak RAM | Boot (Warm / Cold) |
|---|---|---|---:|---:|---:|---:|
| **Sparkles — `Recipe B+` (Recommended)** | NVFP4 exp/mid-dense + FP8 protected + **FP8 PLE/KV/Idx** | `mtp=0` | **`77.52`** *(6p mean: `76.0–79.4`)* | **`6,808` / `6,612` / `6,444` / `5,335`** | **`43.6 GB`** | **`2.8 s`** / `~14 s` |
| **Sparkles — `Recipe B+` (`mtp=1`)** | Same (`43.6 GB` total) | **MTP=1** | **`93.15`** *(up to `103.9`)* | **`6,808` / `6,612` / `6,444` / `5,335`** | **`43.6 GB`** | **`2.8 s`** / `~14 s` |
| **Sparkles — `Recipe B+` (`DFlash2+Suffix`)** | Same + **DFlash2 FP8 (`2.8 ms`) + TC Verify + Suffix** | **Adaptive / `kd=7`** | **`101.97` mean** (`132.9` math, **`144.0`** JSON `kd=7`) | **`6,808` / `6,612` / `6,444` / `5,335`** | **`44.2 GB`** | **`~3.1 s`** |
| **Sparkles — `Recipe B`** | NVFP4 exp/GDN/QSA/shared + FP8 HC/LM + **FP8 PLE/KV/Idx** | `mtp=0` / `mtp=1` / `DFlash2` | **`86.66`** / **`108.8`** / **`143.6`** (`tool_json`) | `—` / **`6,550`** / **`6,369`** / `—` | **`43.3 GB`** | **`2.8 s`** |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | `—` / `~6,110` / `~6,387` / `—` | `util=0.68` | `~110 s` |
| `vLLM` NVFP4 (SSD, `tonyd2wild`) | RadixArk NVFP4 exp, BF16 dense, SSD PLE, FP8 KV | MTP=1 | `48.1` prose | `~5,030` (9K) | `~80 GiB` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code | `—` / `~1,900` / `~4,300` / `—` | `~90 GiB` | `~525 s` |
| `vLLM` FP8 (`tonyd2wild`) | Qwen4-FP8 exp, BF16 dense, FP8 KV | `mtp=0` / MTP=1 | `30.6` / `42.8` | `~4,000` (9.6K) | `~81.6 GiB` | `~130 s` |
| `antirez/ds4` Q4 (roofline ref) | Q8_0 dense + MXFP4 exp (`3.20 GB/tok`) | `mtp=0` | `~72.0` *(theoretical roof)* | — | `~66 GB` | — |

#### Per-Prompt Single-User Decode Breakdown (`Recipe B+`, `max_tokens=128`, 2 warm reps)

| Prompt | `mtp=0` (tok/s) | `mtp=1` (tok/s, acc) | `DFlash2` Adaptive+Suffix (tok/s, avg_acc) | `DFlash2` Fixed `kd=7` (tok/s, avg_acc) |
|---|---:|---:|---:|---:|
| `prose` | `75.99` | `88.69` (`0.64`) | `76.51` (`1.67`, `0` diffs) | — |
| `code_cuda` (128t / 256t) | `77.34` / `78.14` | `93.42` / `96.01` | **`101.33`** (`2.40`) / `97.35` (`2.27`) | `97.66` (`2.74`) / `84.89` (`2.36`) |
| `math_reasoning` | `78.59` | `95.42` (`0.73`) | **`132.88`** (`3.07`, `0` diffs) | `125.14` (`3.41`, `0` diffs) |
| `multilingual` | `76.98` | `90.34` (`0.72`) | **`87.53`** (`2.07`, `0` diffs) | — |
| `tool_json` | `79.39` | `103.86` (`0.90`) | **`128.38`** (`3.42`, `0` diffs) | **`143.99`** (`4.32`, `0` diffs) |
| `multiturn_chat` | `76.91` | `87.15` (`0.64`) | **`85.20`** (`1.95`) | — |
| **6-Prompt Mean** | **`77.52`** | **`93.15`** | **`101.97`** (`+31.5%` vs `mtp=0`) | — |

### Axis 2 — Long-Context Scaling & Needle Recall (`Recipe B+`, `--ple-fp8-file --kv-fp8 --indexer-fp8`)

| Context Length | Prefill Throughput (ms) | `mtp=0` Decode (`%` of `c1`) | `mtp=1` Decode (`acc`) | `DFlash2` Adaptive (`avg_acc`) | Peak RAM | Needle Gate |
|---|---:|---:|---:|---:|---:|---|
| **Short (`~100` tok)** | — | **`77.52 tok/s`** (`100%`) | **`93.15 tok/s`** | **`101.97 tok/s`** | `43.64 GB` | — |
| **2.5K (`2,503` tok)** | — | — | — | — | `44.2 GB` | **1/1 PASS** |
| **4K (`4,096` tok)** | **`6,808 tok/s`** (`602 ms`) | **`69.91 tok/s`** (`90.2%`) | **`86.98 tok/s`** (`0.77`) | — | `45.56 GB` | — |
| **8K (`8,199` tok)** | **`6,612 tok/s`** (`1,240 ms`) | **`68.50 tok/s`** (`88.4%`) | **`82.18 tok/s`** (`0.69`) | — | `45.62 GB` | **3/3 PASS** |
| **32K (`32,814` tok)** | **`6,444 tok/s`** (`5,092 ms`) | **`70.44 tok/s`** (`90.9%`) | **`87.61 tok/s`** (`0.81`) | **`83.98 tok/s`** (`2.31`, `0` diffs) | `45.95 GB` | **3/3 PASS** (`7/7`) |
| **128K (`131,072` tok)** | **`5,335 tok/s`** (`24,567 ms`) | **`65.63 tok/s`** (`84.7%`) | `57.99 tok/s` (`0.27`) | — | **`45.84 GB`** | — |
| **1M (`1,048,576` tok)** | *(1M ring indexer + FP8 KV)* | *(verified clean alloc & run)* | — | — | **`60.67 GiB`** | — |

### Axis 3 — Multi-Session Concurrent Throughput (`--batch B`, `--ple-fp8-file --kv-fp8 --indexer-fp8`, `max_tokens=128`, 5 warm reps)

| Concurrency | `Recipe B+` Agg. (tok/s) | `Recipe B+` / User | `Recipe B+` RAM | `Recipe B` Agg. (tok/s) | `Recipe B` / User | `Recipe B` RAM | External Spark SOTA (`c4`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`c1`** (`mtp=0`) | **`76.59`** *(77.52 6p)* | `76.59` | `43.64 GB` | **`86.66`** | `86.66` | `43.33 GB` | `vLLM` MTP=1: `48.1–56.9` |
| **`c2`** (`mtp=0`) | **`112.36`** | `56.18` | `43.76 GB` | — | — | — | `vLLM` MTP=1: `96.3–110.6` |
| **`c4`** (`mtp=0`) | **`164.05`** | `41.01` | `44.00 GB` | **`174.89`** | `43.72` | `43.69 GB` | `vLLM` MTP=1: `140.9–152.5` prose / `189.7` code |
| **`c8`** (`mtp=0`) | **`242.13`** | `30.27` | `44.51 GB` | **`254.76`** | `31.84` | `44.20 GB` | *(untested on Spark)* |
| **`c16`** (`128t` / `64t`) | **`404.79`** / **`427.68`** | `25.30` / `26.73` | `45.52 GB` | **`420.51`** | `26.28` | `45.21 GB` | *(untested on Spark)* |
| **`c32`** (`128t` / `64t`) | **`580.85`** / **`623.70`** | `18.15` / `19.49` | **`47.55 GB`** | **`585.11`** | `18.28` | **`47.24 GB`** | *(untested on Spark)* |
| **`c4 @ 32K`** (`131K` KV) | **`217.03`** | **`54.26`** | **`47.35 GB`** | — | — | — | Prefill: **`6,359 tok/s`** |

> **Isolation & Determinism Verified**: `Test 6` in [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu) verifies `B=4/8` BF16 (`8.0e-06` / `8.2e-06` vs independent `B=1`, `0.000e+00` CUDA Graph vs Eager) and `B=4/8/16/32` Recipe-B NVFP4+FP8 + FP8 KV/Indexer (`7.0e-06` / `7.9e-06` / `3.2e-05` / `5.1e-05`, 100% exact greedy token match across mixed lengths crossing the QSA sparse boundary and PLE EOS resets).

---

## Quick Start

### 1. Requirements
- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU
- **CUDA Toolkit 13.5** (`/usr/local/cuda-13.5`, cuBLASLt 13.10+)
- Pre-quantized `.q4gb10` checkpoint from [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles) + HF `Qwen/Qwen4-35B-A3B` directory (for one-time `--save-ple-fp8` pre-baking into `models/qwen4_ple_fp8.bin`), plus optional [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for `--dflash2`.

### 2. Build & Run Parity Suite

```bash
make clean && make -j8 all build/test_engine_parity && make test
```

Expected output: **~8 s clean build**, **0 compiler warnings**, **0 `ptxas` local-memory spills**, and **`=== ALL PARITY TESTS PASSED ===`** (6/6 tests including `B=32` isolation).

### 3. One-Time Pre-Bake `PLEFP8` (`2.8 s` Warm Startup!)

```bash
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin
```

### 4. Run Inference & Benchmarks

```bash
# Single-user recommended mode (Recipe B+, pre-baked PLEFP8, ~43.6 GB RAM, ~2.8 s warm load)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# Single-user with DFlash2 FP8 + Adaptive TC-Verify + SuffixIndex hybrid (up to 133-144 tok/s!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-fp8 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# Single-user with built-in MTP=1 (zero extra drafter weights, ~93-104 tok/s)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --mtp 1 --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# Long-context (128K context, ~45.8 GB RAM, 5,335 tok/s prefill; supports 1M via --max-ctx 1048576)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --max-ctx 132096 --token-ids-file prompt_128k.txt \
  --max-tokens 128 --bench

# Concurrent multi-session decode (B = 1..32, static arena + SM121 BF16-TC + CUDA Graph, 581-624 tok/s @ c32!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --batch 32 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench-reps 5 --bench
```

---

## Architecture & Engineering Overview

| Subsystem | Key Design in Sparkles |
|---|---|
| **Container (`Q4GB10` v1 + `PLEFP8`)** | 256-byte aligned binary format ([`src/q4gb10_format.h`](src/q4gb10_format.h)) sharing ONE weight layout between decode GEMVs and cuBLASLt/SM121 prefill TCs (`128×4` swizzled UE4M3 NVFP4 scales, row-scaled FP8, CRC32) + pre-baked `PLEFP8` v1 (`--ple-fp8-file`) with MemAvailable-guarded pagecache (`2.8 s` warm boot). |
| **Decode (`c1`)** | 128-bit vectorized 2-row/warp NVFP4 & FP8 GEMVs with `L2::256B` / `L2::evict_first`, fused HC `down+act+inject`, dual-ILP MoE with aux-stream shared overlap, **lossless 4-plane Cauchy-Schwarz pruned `lm_head`** (`509 MB → ~137 MB`, 100% bit-exact greedy for `M=1..5`), and full-cycle CUDA Graph capture. |
| **DFlash2 + SuffixIndex + TC-Verify** | Exact `RadixArk/Qwen4-35B-A3B-Dflash2` 5-layer parallel block-8 drafter in FP8 (`2.79 ms/draft`) with 2-bit pruned draft head, zero-VRAM CPU `SuffixIndex` hybrid, **Track B BF16-TC `T=4..8` verify acceleration** (`29.2 ms/cyc` @ `T=8`), compact rank-one GDN rollback, and recalibrated confidence-adaptive verify width (`--dflash2-adaptive`). |
| **Long Context (`1M`)** | `--kv-fp8` + `--indexer-fp8` (`10.96 KB/tok`), Cody-Waite FP64-angle RoPE (zero precision drift at 1M), and ring-buffered QSA indexer key cache (`60.7 GiB` total at `1,048,576` tokens). |
| **Prefill (`6.4–6.8K tok/s`)** | BF16 prefill residual stream (`d_R_bf16`), selective native cuBLASLt 13.10 NVFP4 (`VEC16_UE4M3`), **Hybrid Flash-QSA** (`MQ4` union-block dense + zero-barrier `ldmatrix` sparse), fused FP16 GDN conv+SiLU+L2-norm + FP16 WY TC recurrence, and deterministic SM121 `m16n8k64` NVFP4 TC MoE (`6,444 tok/s` @ 32K, beating vLLM!). |
| **Multi-Session (`c1..c32`)** | Contiguous strided static-arena state pool (`B ≤ 32`), **SM121 lossless `hi+lo` BF16-TC (`m16n8k16`) batched dense GEMVs** + 256-bit `v8.b32` split-K NVFP4, fused split-K TC HC `down+act+inject`, **deduplicated `v8.b32` TC MoE** (`T ≥ 4`), persistent single-pass FP8 TC `lm_head` (`M ≥ 6`), and per-`B` CUDA Graph capture (`581–624 tok/s` @ `c32`, `47.55 GB`). |

---

## Repository Layout

- [`src/q4gb10_format.h`](src/q4gb10_format.h) — `Q4GB10` v1 & `PLEFP8` v1 binary container formats and `128×4` NVFP4 scale swizzle
- [`src/qwen4_config.h`](src/qwen4_config.h) — Model configuration, runtime options, & C++ engine API
- [`src/qwen4_common.cuh`](src/qwen4_common.cuh) & [`src/qwen4_kernels.h`](src/qwen4_kernels.h) — Shared SM121a PTX helpers & host kernel dispatch declarations
- [`src/kernels_decode.cu`](src/kernels_decode.cu) — Single-user & `B ≤ 32` SM121 `hi+lo` BF16-TC GEMVs, HC `down+act+inject`, pruned & persistent TC `lm_head`
- [`src/kernels_moe.cu`](src/kernels_moe.cu) — Decode/batched deduplicated `v8.b32` TC MoE & SM121 `m16n8k64` NVFP4 prefill TC MoE
- [`src/kernels_gdn_ple.cu`](src/kernels_gdn_ple.cu) — GDN FP16 WY TC recurrence, conv/scan, & Layer-1 PLE n-gram kernels
- [`src/kernels_qsa.cu`](src/kernels_qsa.cu) — Hybrid Flash-QSA (`MQ4` dense + `ldmatrix` sparse), block-key indexer, & split-K decode attention
- [`src/kernels_prefill_hc.cu`](src/kernels_prefill_hc.cu) — Fused BF16/FP8/NVFP4 HC norm-quant-inject prefill pipelines
- [`src/dflash2.cu`](src/dflash2.cu), [`src/dflash2.h`](src/dflash2.h), & [`src/suffix_draft.h`](src/suffix_draft.h) — DFlash2 FP8 parallel drafter, `T ≤ 8` verify/rollback, & zero-VRAM `SuffixIndex`
- [`src/qwen4_engine.cu`](src/qwen4_engine.cu) & [`src/main.cu`](src/main.cu) — Engine lifecycle, async loader, CUDA Graph orchestration, & CLI
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu) — 6-test FP64 CPU reference, Q4GB10 round-trip, MTP rollback, & `B=4/8/16/32` isolation suite
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py) & [`tools/quant_helper.cu`](tools/quant_helper.cu) — GPU-accelerated MSE-optimal NVFP4 / FP8_ROW quantizer
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) & [`docs/results_full.tsv`](docs/results_full.tsv) — HF model card & full Sprint 1–4 autoresearch ledger

---

## License & Credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
