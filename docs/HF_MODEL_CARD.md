---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - qwen4
  - qwen4_moe
  - nvfp4
  - fp8
  - cuda
  - blackwell
  - dgx-spark
  - gb10
  - sm_121a
  - q4gb10
  - dflash2
  - sparkles
---

# Sparkles ✨ — `Q4GB10` v1 NVFP4 + FP8 Checkpoints for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

This repository hosts pre-quantized **`Q4GB10` v1** single-file checkpoints of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) engineered for the standalone Blackwell CUDA 13.5 inference engine and OpenAI serving server **[`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)** on **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X)**.

---

## Available Checkpoints

All checkpoints use `Q4GB10_HFLAG_PLE_EXTERNAL` so the 20.48B-parameter Layer-1 PLE n-gram table is read from the upstream `Qwen/Qwen4-35B-A3B` safetensors shards via `--ple-dir` (or pre-baked once into `qwen4_ple_fp8.bin` via `--save-ple-fp8` and loaded in **`~2.8 s`** warm via `--ple-fp8-file`, saving **20 GiB** of unified RAM with `0.000e+00` parity).

| File | Size | Recipe | Recommended Use | `c1` Decode (`mtp=0` / `NVFP4+BF16` / `mtp=1` / `DFlash2 NVFP4`) | Peak GPU Alloc (`--ple-fp8-file --indexer-fp8`) |
|---|---:|---|---|---:|---:|
| **`qwen4_recipe_b_plus.q4gb10`** | **21 GB** | **`Recipe B+`** *(Recommended)* | Best quality + speed + concurrency (`7/7` FP8 & NVFP4 + `128K` + **real `1M` needle PASS**, `--kv-nvfp4` `-21.1%` KL, `7.5–7.9K` paged prefill, `c1..c32`, `--gdn-state-bf16`, live batched `c2..c4` DFlash2 & `c2..c8` MTP-1 SSE) | **`78.4`** / **`79.4`** / **`97.3`** / **`136.9–143.6 mean`** (`281.8` JSON) | **`43.6 GB`** (`46.3 GB` @ 128K, **`52.1 GB` @ 1M**, `48.7–49.4 GB` @ `c32` BF16-GDN) |
| **`qwen4_recipe_b.q4gb10`** | **20 GB** | **`Recipe B`** | Peak plain decode (`86.7` plain, `108.8` `mtp=1`, `585.1` `c32`) | **`86.7`** / `—` / **`108.8 tok/s`** | **`43.3 GB`** (`47.24 GB` @ `c32`) |
| **`qwen4_recipe_c.q4gb10`** | **21 GB** | **`Recipe C`** | Conservative FP8-all-dense baseline (`KL=0.121`, `ΔNLL=+0.0088`) | `70.0` / `—` / `97.2 tok/s` | `66.4 GB` (BF16 PLE) |

---

## Why `Recipe B+`? Exact Mixed-Precision Breakdown

Unlike external Spark checkpoints (`RadixArk/Qwen4-35B-A3B-NVFP4` and `Qwen/Qwen4-35B-A3B-FP8`) that quantize *only* routed MoE experts and leave all dense GDN, QSA, HC, shared-expert, and `lm_head` layers in BF16 (`5.27–5.71 GB` active/token), **Sparkles `Recipe B+`** quantizes every bandwidth-heavy projection while keeping the exact three quality-critical pathways protected in row-scaled `FP8_ROW` (`2.41 GB` active/token with lossless 4-plane pruned `lm_head` — **2.2× less DRAM traffic per token**):

| Tensor Family (Trunk Params) | `Recipe C` | **`Recipe B+` (Recommended)** | `Recipe B` | Rationale |
|---|---|---|---|---|
| **Routed Experts `R`** (`32.21B`, `1.01B` act) | **NVFP4** | **NVFP4** | **NVFP4** | MSE-optimal block-16 UE4M3 scales (`128×4` cuBLASLt swizzle) |
| **GDN `in_proj_qkv`** (`503.3M`) | **FP8_ROW** | **FP8_ROW** | NVFP4 | Protects Q/K/V writes into 30-layer contractive GDN recurrent state |
| **GDN `in_proj_z`, `out_proj`** (`503.3M`) | **FP8_ROW** | **NVFP4** (`L2–L38`); **FP8_ROW** (`L0, L1`) | NVFP4 | High bandwidth savings; boundary layers protected |
| **QSA `k_proj`, `v_proj`** (`20.97M`) | **FP8_ROW** | **FP8_ROW** | NVFP4 | Only `+9.2 MB/tok`; pairs with `--kv-nvfp4` (`-21.1%` KL!) or `--kv-fp8` |
| **QSA `q_proj`, `o_proj`** (`251.7M`) | **FP8_ROW** | **NVFP4** (`L3–L35`); **FP8_ROW** (`L39`) | NVFP4 | Final pre-`lm_head` QSA layer (`L39`) protected |
| **Shared Experts `S`** (`125.8M`) | **FP8_ROW** | **FP8_ROW** | NVFP4 | Always active on 100% of tokens (`+55.5 MB/tok`) |
| **Hyper-Connections `H`** (`339.7M`) | **FP8_ROW** | **FP8_ROW** | **FP8_ROW** | Preserves 4-stream residual routing |
| **Untied `lm_head` `L`** (`508.6M`) | **FP8_ROW** | **FP8_ROW** *(pruned `M≤5`, TC `M≥6`)* | **FP8_ROW** | Bit-exact greedy argmax (`~137 MB/tok` @ `c1`) |
| **Controls `C` & Token Embed `E`** | **BF16 / F32** | **BF16 / F32** | **BF16 / F32** | Routers, GDN `a/b/conv`, QSA indexer, norms, HC inject |
| **Built-in MTP Layer** (`858.6M`) | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | Single-graph (`c1`) & batched (`c2..c8`) speculative drafting (`--mtp 1`) |
| **PLE N-gram Table** (`20.48B`, external) | BF16 / `--ple-fp8-file` | **`--ple-fp8-file`** (`20.8 GB`) | **`--ple-fp8-file`** | Pre-baked once (`--save-ple-fp8`); loads warm in **`~2.8 s`** |

---

## Verified DGX Spark (GB10, CUDA 13.5) Sprint 7C Solo Performance Summary

Measured uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (unified `autoresearch/gb10-opt` `44014c0`, 0 warnings, 0 `ptxas` spills, **`10/10` engine parity**, **`11/11` serving parity**, **`14/14` tokenizer parity**, **`12/12` live server E2E**, **`7/7` FP8 & `7/7` NVFP4 + `128K` + real `1M` exact needles**, **`0` diffs `c1` SWITCH & `c4` DFlash2 graph vs eager**).

### Single-User (`c1`), QAT-Native `--kv-nvfp4`, Context Scaling (`32K → 1M`) & Needles (`Recipe B+`)

| Benchmark | Prefill (tok/s) | `mtp=0` Decode | `DFlash2` NVFP4+`SWITCH` / `--gdn-state-bf16` | Peak GPU Alloc | Verification |
|---|---:|---:|---:|---:|---|
| **Short (`c1`, 6-prompt mean, `--kv-fp8`)** | — | **`78.38 tok/s`** | **`136.87 tok/s`** (`281.8` JSON) / **`79.22`** (BF16-GDN) | `43.63 / 43.61 GB` | `10/10` parity, `0` diffs `SWITCH` vs eager |
| **Short (`c1`, 6-prompt mean, `--kv-nvfp4`)** | — | **`78.18 tok/s`** | **`143.57 tok/s`** (`162.9` math) / **`79.37`** (BF16-GDN) | **`43.62 / 43.59 GB`** | **`-21.1%` KL vs FP8** (`0.2465` vs `0.3125`) |
| **32K Unpaged (`32,814` tok, `c8192`)** | **`7,429`** FP8 / `6,974` NVFP4 | `75.84` / `75.80 tok/s` | **`78.90`** (`--kv-nvfp4 --gdn-state-bf16`) / **`120.32`** (`DFlash2`) | `48.43 / 48.26 GB` | **`7/7` FP8 & `7/7` NVFP4 needles PASS** |
| **32K Live Paged SSE (`sparkles_server`)** | **`7,535`** (`4.36 s` TTFT, **`+40%`!**) | **`74.16 tok/s`** | Ragged paged: **`7,341` (`c4×2K`) / `7,926` (`c4×4K`)** | `2,600` pages | **`3/3` live paged needles PASS** |
| **128K Unpaged (`131,042` tok, `c4096`)** | **`6,331`** FP8 / `6,128` NVFP4 | `73.28` / `73.43 tok/s` | **`75.35 tok/s`** (`--kv-nvfp4 --gdn-state-bf16`) | **`46.34 GB`** (`-0.62 GB`) | **`1/1` 128K needle PASS** (all 3 modes) |
| **1M (`1,047,975` tok, `--kv-nvfp4 --gdn-state-bf16`)** | **`2,677`** (real 1M prefill!) | **`65.60 tok/s`** (@ 1M!) | *(`-4.70 GB` vs FP8 `56.80 GB`; `~56.97 GiB` RSS)* | **`52.07 GB`** | **`1/1` REAL 1M NEEDLE PASS (`M9X4V7KP`)!** |

### Multi-Session Concurrency, SM121 INT8-TC Batched DFlash2 & Live OpenAI Server (`Recipe B+`)

| Concurrency / Serving Mode | `mtp=0` FP32 GDN (`agg` / `user`) | `mtp=0` `--gdn-state-bf16` (`agg`, RAM Δ) | **Batched Spec (`--mtp 1` / `--dflash2` INT8-TC `2.48 ms`)** | Peak GPU Alloc |
|---|---:|---:|---:|---:|
| **`c4`** (`128t` / `256t` DF) | **`165.51`** (`41.38`) | **`173.29 tok/s`** (`-0.13 GB`) | `DFlash2` BF16: **`773.3` JSON, `440.5` code, `365.2` math, `233.9` prose** | `44.00 / 43.87 GB` |
| **`c8`** (`128t`) | **`226.95`** (`28.37`) | **`243.64 tok/s`** (`-0.24 GB`) | `mtp1`: **`278.49`** / BF16+`mtp1`: **`287.63 tok/s`** (`36.0/user`) | `44.50 / 44.26 GB` |
| **`c16`** (`128t` / `64t` single) | **`323.99`** (`20.25`) | **`360.00`** / **`535.12 tok/s`** (`64t`) | NVFP4+BF16: **`352.77`** (`45.52 GB`) | `46.31 / 45.81 GB` |
| **`c32`** (`128t` / `64t`) | **`553.67`** (`17.30`) | **`661.20`** (`128t`) / **`719.67–728.74`** (`64t`) | NVFP4+BF16: **`657.66`** (`48.84 GB`, **`-1.59 GB`**) | `50.43 / 49.43 GB` (`-1.00 GB`) |
| **`sparkles_server` Live Batched DFlash2 SSE** | Uncached `c2`: `164.7–366.3`; `c4`: `245.2–479.2` | Boot: **`3.0–3.4 s`** (`12/12` E2E PASS) | **Warm `c4` BF16-GDN: `646.1` JSON, `591.3` math, `358.3` code, `344.9` prose** | `47.04 GB` |
| **`sparkles_server` Checkpoint Multi-Turn (`4.26K`)** | Cold TTFT: `744–879 ms` | Warm TTFT: **`101–107 ms` (`6.95×–8.73×`)** | Turn-2 `c1 --dflash2`: **`194.2 tok/s`**; `--mtp 1`: **`104.7` `c1` / `144.6` `c2`** | `45.22–47.04 GB` |
| **`sparkles_server` Live `c16` / `c32` SSE (`128t`)** | `c16: 377.2` / `c32: 509.5–515.6` | **`c16: 392.5–429.9`** / **`c32: 596.9–600.8 tok/s`** | **`+17.9%`** at `c32` via `--gdn-state-bf16` (**`-1.00 GB`** RAM!) | `47.04 / 48.72 GB` |

---

## `Q4GB10` v1 Binary Format Specification

`Q4GB10` v1 is a zero-copy, 256-byte-aligned container designed so custom decode GEMV kernels, SM121 `hi+lo` BF16-TC batched kernels, and cuBLASLt / SM121 `m16n8k64` prefill Tensor-Core kernels read the **exact same single copy** of weights in GPU memory:

- **Header (256 B)**: Magic `"Q4GB10\0\0"`, version `1`, `record_count`, `file_size`, `recipe_id` (`1=A, 2=B, 3=C, 4=BF16, 5=B+, 6=B+_safe`), SHA-256 provenance hashes (`model_revision`, `tokenizer`, `record_table`, `calibration`), and header flags (`PLE_EMBEDDED`, `PLE_EXTERNAL`, `HAS_MTP`).
- **Record Table (`record_count × 256 B`)**: Canonical tensor name, `dtype` (`BF16`, `NVFP4`, `FP8_ROW`, `I64`, `F32`), logical & padded stored dims, absolute byte offsets for `data`, `block_scales` (exact cuBLASLt `128×4` swizzled UE4M3 block-16 scales), `global_or_row_scales`, per-tensor flags (`NORM_FOLDED_1P`, `GDN_VHEAD_TILED`, `A_LOG_NEG_EXP`), and CRC32 checksum.

---

## Quickstart

```bash
# 1. Clone, build engine + OpenAI server, and run all parity suites (CUDA 13.5 on DGX Spark GB10)
git clone https://github.com/devteapot/Sparkles.git
cd Sparkles
make clean && make -j8 all build/test_engine_parity build/sparkles_server build/test_serving_engine
make test && make test-serving

# 2. Download Recipe B+ checkpoint, upstream tokenizer/PLE shards, and optional DFlash2 drafter
hf download carlid/Sparkles qwen4_recipe_b_plus.q4gb10 --local-dir models/
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 3. Pre-bake PLEFP8 once (~2.8 s warm startup thereafter!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin

# 4. Launch turbo speculative OpenAI HTTP/SSE server (c1+c2..c4 NVFP4 DFlash2 + --gdn-state-bf16 + ragged paged prefill!)
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec \
  --max-batch 8 --max-ctx 32768 --prefill-chunk 8192 \
  --host 127.0.0.1 --port 8000

# 5. Standalone CLI: QAT-native --kv-nvfp4 (-21.1% KL vs FP8) real 1M context in 52.07 GB GPU alloc!
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 1048576 --prefill-chunk 4096 \
  --token-ids-file prompt_1m_ids.txt \
  --max-tokens 32 --bench

# 6. Standalone CLI: Lossless batched c4 DFlash2 (2.48 ms INT8-TC drafter: 773.3 JSON / 440.5 code!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --batch 4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench
```

---

## Limitations & Notes

- Target architecture is **NVIDIA Blackwell `sm_121a`** (DGX Spark GB10, CUDA 13.5+); non-SM121 GPUs are not targeted.
- `--kv-nvfp4` currently targets standalone unpaged KV cache (`build/qwen4_engine`); paged `sparkles_server` uses `--kv-fp8`.
- Text-only inference (`model.visual.*` vision encoder weights are omitted from `.q4gb10` files).
- Base model weights remain subject to the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) license (Apache 2.0).
