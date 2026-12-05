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

| File | Size | Recipe | Recommended Use | `c1` Decode (`mtp=0` / `BF16-GDN` / `mtp=1` / `DFlash2 NVFP4`) | Peak RAM (`--ple-fp8-file --kv-fp8 --indexer-fp8`) |
|---|---:|---|---|---:|---:|
| **`qwen4_recipe_b_plus.q4gb10`** | **21 GB** | **`Recipe B+`** *(Recommended)* | Best quality + speed + concurrency (`7/7`+`128K` needles, `7.7K`/`8.3K` prefill, flat `128K` unpaged & paged SSE, `c1..c32`, `--gdn-state-bf16`, batched `--mtp 1` & `c2..c4 --dflash2`, speculative OpenAI server) | **`77.8`** / **`79.2`** / **`98.2`** / **`138.8–283.9 tok/s`** | **`43.6 GB`** (`46.9 GB` @ 128K, `46.55–49.4 GB` @ `c32` BF16-GDN) |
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
| **QSA `k_proj`, `v_proj`** (`20.97M`) | **FP8_ROW** | **FP8_ROW** | NVFP4 | Only `+9.2 MB/tok`; protects persistent KV cache writers |
| **QSA `q_proj`, `o_proj`** (`251.7M`) | **FP8_ROW** | **NVFP4** (`L3–L35`); **FP8_ROW** (`L39`) | NVFP4 | Final pre-`lm_head` QSA layer (`L39`) protected |
| **Shared Experts `S`** (`125.8M`) | **FP8_ROW** | **FP8_ROW** | NVFP4 | Always active on 100% of tokens (`+55.5 MB/tok`) |
| **Hyper-Connections `H`** (`339.7M`) | **FP8_ROW** | **FP8_ROW** | **FP8_ROW** | Preserves 4-stream residual routing |
| **Untied `lm_head` `L`** (`508.6M`) | **FP8_ROW** | **FP8_ROW** *(pruned `M≤5`, TC `M≥6`)* | **FP8_ROW** | Bit-exact greedy argmax (`~137 MB/tok` @ `c1`) |
| **Controls `C` & Token Embed `E`** | **BF16 / F32** | **BF16 / F32** | **BF16 / F32** | Routers, GDN `a/b/conv`, QSA indexer, norms, HC inject |
| **Built-in MTP Layer** (`858.6M`) | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | Single-graph (`c1`) & batched (`c2..c8`) speculative drafting (`--mtp 1`) |
| **PLE N-gram Table** (`20.48B`, external) | BF16 / `--ple-fp8-file` | **`--ple-fp8-file`** (`20.8 GB`) | **`--ple-fp8-file`** | Pre-baked once (`--save-ple-fp8`); loads warm in **`~2.8 s`** |

---

## Verified DGX Spark (GB10, CUDA 13.5) Sprint 6D Solo Performance Summary

Measured uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (unified `autoresearch/gb10-opt` `e6dd804`, 0 warnings, 0 `ptxas` spills, **`9/9` engine parity**, **`8/8` serving parity**, **`14/14` tokenizer parity**, **`11/11` live server E2E**, **`7/7` + `128K` exact needles**, **`5/5` bit-exact 8K prefill determinism**, **`0` diffs `SWITCH` vs eager**).

### Single-User (`c1`), Prefill, Context Scaling & Needles (`Recipe B+`, `--ple-fp8-file --kv-fp8 --indexer-fp8`)

| Benchmark | Prefill (tok/s) | `mtp=0` Decode | `mtp=1` Decode | `DFlash2` NVFP4+`SWITCH` / `--gdn-state-bf16` | Peak GPU RAM | Verification |
|---|---:|---:|---:|---:|---:|---|
| **Short (`c1`, 6-prompt mean)** | — | **`77.81 tok/s`** | **`98.17 tok/s`** (`80.2%`) | **`138.77 tok/s`** (`283.85` JSON) / **`79.21`** (`--gdn-state-bf16`) | **`43.63 / 43.60 GB`** | `9/9` parity, `0` diffs `SWITCH` vs eager |
| **4K (`4,096` tok)** | **`7,615`** (`538 ms`) | — | — | — | `45.60 GB` | L2-hot micro-tiled HC/WY + split-N MoE |
| **8K (`8,199` tok)** | **`7,463` / `7,739` (c8K)** | `76.14 tok/s` | — | — | `45.72 / 48.25 GB` | **`5/5` bit-exact det**, **`3/3` needles** |
| **Ragged Multi-Req Prefill** | **`8,274` (`c4×2K`) / `8,222` (`c8×2K`) / `7,942` (`c4×4K`) / `7,892` (`c4×8K`)** | — | — | — | `~48.5 GB` | Sub-1s 8K batch prefill (`990.1 ms`), Test 9A/9B/9C |
| **32K (`32,814` tok)** | **`7,284` / `7,577` (c8K)** | **`75.12 tok/s`** | **`105.38 tok/s`** | **`129.80 tok/s`** (`DFlash2`, `3/3`) | `45.94 / 48.47 GB` | **`3/3` needles PASS** (**`7/7` total**) |
| **128K (`130,955` tok)** | **`6,182`** (`21.2 s`) | **`72.02 tok/s`** | **`105.08 tok/s`** | **`73.70 tok/s`** (`--gdn-state-bf16`) | **`46.97 / 46.94 GB`** | **`1/1` 128K needle PASS** (all 3 modes) |
| **32K / 128K Live Paged SSE** | **`5,383` / `4,820`** | **`73.28` / `68.75 tok/s`** | — | *(direct `page_table` GQA-8 + FP8 TC)* | `2,400` / `8,300` pages | **`3/3` + `1/1` live paged needles PASS** |
| **1M (`1,048,576` tok)** | *(verified alloc & run)* | — | — | — | **`60.67 GiB`** | Ring-buffered FP8 indexer + FP8 KV |

### Multi-Session Concurrency, `--gdn-state-bf16`, Batched Speculation & Live OpenAI Server (`Recipe B+`)

| Concurrency / Serving Mode | `mtp=0` FP32 GDN (`agg` / `user`) | `mtp=0` `--gdn-state-bf16` (`agg`, RAM Δ) | **Batched Spec (`--mtp 1` / `--dflash2`)** | Peak GPU RAM |
|---|---:|---:|---:|---:|
| **`c1`** (`128t`) | `76.47` (`77.81` 6p) | **`79.26 tok/s`** (`-0.03 GB`) | `mtp1`: **`98.17`** / `DFlash2`: **`138.77`** (`283.9` JSON) | `43.63 / 43.60 GB` |
| **`c2`** (`128t` / `256t` DF) | `112.37` (`56.19`) | — | `mtp1`: **`132.40`** / `DFlash2`: **`374.2` JSON, `207.8` math, `192.4` code** | `43.75 GB` |
| **`c4`** (`128t` / `256t` DF) | **`164.16`** (`41.04`) | **`172.28 tok/s`** (`-0.13 GB`) | `mtp1`: **`200.71`** / `DFlash2`: **`733.3` (`738.1` BF16) JSON, `412.3` code (BF16), `352.7` math (BF16)** | `44.00 / 43.87 GB` |
| **`c8`** (`128t`) | `226.47` (`28.31`) | — | `mtp1`: **`277.69 tok/s`** (`34.7/user`) | `44.50 GB` |
| **`c16`** (`128t` / `64t` `c1K`) | `323.12` | **`466.35` / `490.85 tok/s`** (`-0.50 GB`) | — | `45.52 / 45.02 GB` |
| **`c32`** (`128t` / `64t` `c4K`) | `546.18` / `589.60` | **`649.81` / `702.93 tok/s`** (**`-1.00 GB`**) | — | `50.43 / 49.43 GB` |
| **`c4 @ 32K`** (`131K` KV) | **`181.41 tok/s`** (`45.35/user`) | Prefill: **`7,590 tok/s`** | — | `50.11 GB` |
| **`sparkles_server` Live SSE (`c1` & `c2/c4/c8`)** | `c1: 77.67` / `c4: 154.63` / `c8: 232.25` | Boot: **`3.28 s`** (`11/11` E2E PASS) | `c1 --dflash2`: **`136.45` mean (`189.9`/`227.4` JSON)**; `--mtp 1`: **`135.9` c2 / `199.5` c4 / `277.8` c8** | `45.22 GB` |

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

# 4. Launch speculative OpenAI-compatible HTTP/SSE server (NVFP4 DFlash2+SWITCH or --mtp 1)
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-fp8 --indexer-fp8 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec \
  --max-batch 8 --max-ctx 16384 \
  --host 127.0.0.1 --port 8000

# 5. Standalone CLI: Lossless batched c4 DFlash2 + --gdn-state-bf16 (738.1 tok/s JSON / 412.3 code!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --batch 4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench

# 6. Standalone CLI: High-concurrency c32 with --gdn-state-bf16 (649.8-702.9 tok/s, -1.00 GB RAM!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --batch 32 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench-reps 3 --bench
```

---

## Limitations & Notes

- Target architecture is **NVIDIA Blackwell `sm_121a`** (DGX Spark GB10, CUDA 13.5+); non-SM121 GPUs are not targeted.
- Text-only inference (`model.visual.*` vision encoder weights are omitted from `.q4gb10` files).
- Base model weights remain subject to the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) license (Apache 2.0).
