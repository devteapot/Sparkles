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

| File | Size | Recipe | Recommended Use | `c1` Decode (`mtp=0` / `mtp=1` / `DFlash2 NVFP4`) | Peak RAM (`--ple-fp8-file --kv-fp8 --indexer-fp8`) |
|---|---:|---|---|---:|---:|
| **`qwen4_recipe_b_plus.q4gb10`** | **21 GB** | **`Recipe B+`** *(Recommended)* | Best quality + speed + concurrency (`7/7` needles, `7.1K` prefill, flat `128K` ctx, `c1..c32`, batched `--mtp 1`, OpenAI server) | **`77.9`** / **`98.6`** / **`139.5–282.4 tok/s`** | **`43.6 GB`** (`47.0 GB` @ 128K, `47.55 GB` @ `c32`) |
| **`qwen4_recipe_b.q4gb10`** | **20 GB** | **`Recipe B`** | Peak plain decode (`86.7` plain, `108.8` `mtp=1`, `585.1` `c32`) | **`86.7`** / **`108.8 tok/s`** | **`43.3 GB`** (`47.24 GB` @ `c32`) |
| **`qwen4_recipe_c.q4gb10`** | **21 GB** | **`Recipe C`** | Conservative FP8-all-dense baseline (`KL=0.121`, `ΔNLL=+0.0088`) | `70.0` / `97.2 tok/s` | `66.4 GB` (BF16 PLE) |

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

## Verified DGX Spark (GB10, CUDA 13.5) Sprint 5C Solo Performance Summary

Measured uncontested on `spark-2b4e` (unified `autoresearch/gb10-opt` `6cbbee4`, 0 warnings, 0 `ptxas` spills, **`8/8` engine parity**, **`5/5` serving parity**, **`14/14` tokenizer parity**, **`9/9` live server E2E**, **`7/7` exact needles**, **`5/5` bit-exact prefill determinism**, **`0` diffs `SWITCH` vs eager**).

### Single-User (`c1`), Context Scaling & Needles (`Recipe B+`, `--ple-fp8-file --kv-fp8 --indexer-fp8`)

| Benchmark | Prefill (tok/s) | `mtp=0` Decode | `mtp=1` Decode | `DFlash2` NVFP4+`SWITCH` | Peak GPU RAM | Verification |
|---|---:|---:|---:|---:|---:|---|
| **Short (`c1`, 6-prompt mean)** | — | **`77.94 tok/s`** | **`98.61 tok/s`** (`80.2%`) | **`139.49 tok/s`** (`281.0`/`282.4` JSON, `137.5` math, `116.3` code) | **`43.63 GB`** | `8/8` parity, `0` diffs `SWITCH` vs eager |
| **4K (`4,096` tok)** | **`7,082`** (`0.58 s`) | — | — | — | `45.5 GB` | `5/5` bit-exact prefill determinism |
| **8K (`8,192` tok)** | **`7,041` / `7,135` (c8K)** | **`77.46 tok/s`** | — | — | `45.6 GB` | **`3/3` needles PASS** (+ `1/1` @ 2.5K) |
| **32K (`32,768` tok)** | **`6,753`** (`4.85 s`) | **`73.85 tok/s`** *(needle: `76.81`)* | **`77.78–90.29 tok/s`** | **`134.75 tok/s`** (`avg_acc=4.00`) | **`45.90 GB`** | **`3/3` needles PASS** (**`7/7` total**) |
| **128K (`131,072` tok)** | **`5,831`** (`22.5 s`) | **`73.74 tok/s`** (**flat vs 32K!**) | **`82.10–95.16 tok/s`** | — | **`46.96–47.11 GB`** | `94.6%` retention vs short `c1` |
| **1M (`1,048,576` tok)** | *(verified alloc & run)* | — | — | — | **`60.67 GiB`** | Ring-buffered FP8 indexer + FP8 KV |

### Multi-Session Concurrency, Lossless Batched MTP-1 & OpenAI Serving Server (`Recipe B+`)

| Concurrency / Serving Mode | `mtp=0` Agg. | `mtp=0` / User | **Batched `--mtp 1` Agg.** | **Batched `--mtp 1` / User** | Peak GPU RAM |
|---|---:|---:|---:|---:|---:|
| **`c1`** (`128t`) | `76.82` *(77.94 6p)* | `76.82` | **`98.61 tok/s`** (`+26.5%`) | `98.61` (`1.802` acc) | `43.63 GB` |
| **`c2`** (`128t`) | `112.61 tok/s` | `56.30` | **`140.15 tok/s`** (**`+24.5%`**) | **`70.07`** (`1.771` acc) | `43.78 GB` |
| **`c4`** (`128t`) | **`160.35 tok/s`** | `40.09` | **`206.39 tok/s`** (**`+28.7%`**) | **`51.60`** (`1.793` acc) | `44.07 GB` |
| **`c8`** (`128t`) | **`244.99 tok/s`** | `30.62` | **`305.69 tok/s`** (**`+24.8%`**) | **`38.21`** (`1.790` acc, `8/8` exact) | `44.66 GB` |
| **`c16`** (`128t` / `64t`) | **`407.44`** / **`429.68 tok/s`** | `25.46` / `26.86` | — | — | `45.52 GB` |
| **`c32`** (`128t` / `64t`) | **`586.31`** / **`622.16 tok/s`** | `18.32` / `19.44` | — | — | **`47.55 GB`** |
| **`c4 @ 32K`** (`131K` KV) | **`203.20 tok/s`** | **`50.80`** | — | Prefill: **`6,756 tok/s`** | **`47.29 GB`** |
| **`sparkles_server` OpenAI SSE** | **`c1: 78.72`** / **`c4: 157.12 tok/s`** | `39.28` (`c4`) | **`6.98×` TTFT prefix hit** (`554.7 → 79.5 ms`) | Boot: **`3.03 s`** (`9/9` E2E) | `46.34 GB` |

---

## `Q4GB10` v1 Binary Format Specification

`Q4GB10` v1 is a zero-copy, 256-byte-aligned container designed so custom decode GEMV kernels, SM121 `hi+lo` BF16-TC batched kernels, and cuBLASLt / SM121 `m16n8k64` prefill Tensor-Core kernels read the **exact same single copy** of weights in GPU memory:

- **Header (256 B)**: Magic `"Q4GB10\0\0"`, version `1`, `record_count`, `file_size`, `recipe_id` (`1=A, 2=B, 3=C, 4=BF16, 5=B+, 6=B+_safe`), SHA-256 provenance hashes (`model_revision`, `tokenizer`, `record_table`, `calibration`), and header flags (`PLE_EMBEDDED`, `PLE_EXTERNAL`, `HAS_MTP`).
- **Record Table (`record_count × 256 B`)**: Canonical tensor name, `dtype` (`BF16`, `NVFP4`, `FP8_ROW`, `I64`, `F32`), logical & padded stored dims, absolute byte offsets for `data`, `block_scales` (exact cuBLASLt `128×4` swizzled UE4M3 block-16 scales), `global_or_row_scales`, per-tensor flags (`NORM_FOLDED_1P`, `GDN_VHEAD_TILED`, `A_LOG_NEG_EXP`), and CRC32 checksum.

---

## Quickstart

```bash
# 1. Clone, build engine + OpenAI server, and run parity suites (requires CUDA 13.5 on DGX Spark GB10)
git clone https://github.com/devteapot/Sparkles.git
cd Sparkles
make clean && make -j8 all build/test_engine_parity build/test_serving_engine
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

# 4. Launch OpenAI-compatible HTTP/SSE serving server (continuous batching, paged KV, prefix cache, tool calling)
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-fp8 --indexer-fp8 \
  --max-batch 16 --max-ctx 16384 \
  --host 127.0.0.1 --port 8000

# 5. Standalone CLI: NVFP4 DFlash2 + Adaptive + SuffixIndex + CUDA 13.5 SWITCH (139.5 mean / 282.4 tok/s JSON!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# 6. Standalone CLI: Lossless batched speculative decoding (--batch 8 --mtp 1: 305.7 tok/s, 8/8 bit-exact!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --batch 8 --mtp 1 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench
```

---

## Limitations & Notes

- Target architecture is **NVIDIA Blackwell `sm_121a`** (DGX Spark GB10, CUDA 13.5+); non-SM121 GPUs are not targeted.
- Text-only inference (`model.visual.*` vision encoder weights are omitted from `.q4gb10` files).
- Base model weights remain subject to the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) license (Apache 2.0).
