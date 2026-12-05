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

This repository hosts pre-quantized **`Q4GB10` v1** single-file checkpoints of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) engineered for the standalone Blackwell CUDA 13.5 inference engine **[`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)** on **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X)**.

---

## Available Checkpoints

All checkpoints use `Q4GB10_HFLAG_PLE_EXTERNAL` so the 20.48B-parameter Layer-1 PLE n-gram table is read from the upstream `Qwen/Qwen4-35B-A3B` safetensors shards via `--ple-dir` (or pre-baked once into `qwen4_ple_fp8.bin` via `--save-ple-fp8` and loaded in **`~2.8 s`** warm via `--ple-fp8-file`, saving **20 GiB** of unified RAM with `0.000e+00` parity).

| File | Size | Recipe | Recommended Use | `c1` Decode (`mtp=0` / `mtp=1` / `DFlash2`) | Peak RAM (`--ple-fp8-file --kv-fp8 --indexer-fp8`) |
|---|---:|---|---|---:|---:|
| **`qwen4_recipe_b_plus.q4gb10`** | **21 GB** | **`Recipe B+`** *(Recommended)* | Best quality + speed + concurrency (`7/7` needles, `6.4–6.8K` prefill, `128K`/`1M` ctx, `c1..c32`) | **`77.5`** / **`93.2`** / **`102.0–144.0 tok/s`** | **`43.6 GB`** (`45.8 GB` @ 128K, `47.55 GB` @ `c32`) |
| **`qwen4_recipe_b.q4gb10`** | **20 GB** | **`Recipe B`** | Peak single-user & concurrent decode (`86.7` plain, `143.6` DFlash2, `585.1` `c32`) | **`86.7`** / **`108.8`** / **`143.6 tok/s`** | **`43.3 GB`** (`47.24 GB` @ `c32`) |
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
| **Built-in MTP Layer** (`858.6M`) | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | Single-graph speculative drafting (`--mtp 1..3`) |
| **PLE N-gram Table** (`20.48B`, external) | BF16 / `--ple-fp8-file` | **`--ple-fp8-file`** (`20.8 GB`) | **`--ple-fp8-file`** | Pre-baked once (`--save-ple-fp8`); loads warm in **`~2.8 s`** |

---

## Verified DGX Spark (GB10, CUDA 13.5) Solo Performance Summary

Measured uncontested on `spark-2b4e` (commit `92e1bcc`, 0 warnings, 0 spills, **6/6 parity tests incl. `B=32`**, **7/7 exact needles**).

### Single-User (`c1`), Context Scaling & Needles (`Recipe B+`, `--ple-fp8-file --kv-fp8 --indexer-fp8`)

| Benchmark | Prefill (tok/s) | `mtp=0` Decode | `mtp=1` Decode | `DFlash2` Adaptive+Suffix | Peak RAM | Quality / Verification |
|---|---:|---:|---:|---:|---:|---|
| **Short (`c1`, 6-prompt mean)** | — | **`77.52 tok/s`** | **`93.15 tok/s`** | **`101.97 tok/s`** (`132.9` math, **`144.0`** JSON `kd=7`) | **`43.64 GB`** | `6/6` parity, `0` diffs on prose/math/JSON/multi |
| **4K (`4,096` tok)** | **`6,808`** (`0.60 s`) | **`69.91 tok/s`** | **`86.98 tok/s`** | — | `45.56 GB` | `90.2%` retention |
| **8K (`8,199` tok)** | **`6,612`** (`1.24 s`) | **`68.50 tok/s`** | **`82.18 tok/s`** | — | `45.62 GB` | **`3/3` needles PASS** (+ `1/1` @ 2.5K) |
| **32K (`32,814` tok)** | **`6,444`** (`5.09 s`) | **`70.44 tok/s`** | **`87.61 tok/s`** | **`83.98 tok/s`** (`acc=2.31`, `0` diffs) | `45.95 GB` | **`3/3` needles PASS** (**`7/7` total**, beats vLLM 32K!) |
| **128K (`131,072` tok)** | **`5,335`** (`24.6 s`) | **`65.63 tok/s`** | `57.99 tok/s` | — | **`45.84 GB`** | `84.7%` retention |
| **1M (`1,048,576` tok)** | *(verified alloc & run)* | — | — | — | **`60.67 GiB`** | Ring-buffered FP8 indexer + FP8 KV |

### Multi-Session Concurrency (`--batch B`, `--ple-fp8-file --kv-fp8 --indexer-fp8`, `max_tokens=128`, 5 warm reps)

| Concurrency | `Recipe B+` Agg. | `Recipe B+` / User | RAM | `Recipe B` Agg. | `Recipe B` / User | RAM |
|---|---:|---:|---:|---:|---:|---:|
| **`c1`** | `76.59 tok/s` | `76.59` | `43.64 GB` | `86.66 tok/s` | `86.66` | `43.33 GB` |
| **`c2`** | `112.36 tok/s` | `56.18` | `43.76 GB` | — | — | — |
| **`c4`** | **`164.05 tok/s`** | `41.01` | `44.00 GB` | **`174.89 tok/s`** | `43.72` | `43.69 GB` |
| **`c8`** | **`242.13 tok/s`** | `30.27` | `44.51 GB` | **`254.76 tok/s`** | `31.84` | `44.20 GB` |
| **`c16`** (`128t` / `64t`) | **`404.79`** / **`427.68 tok/s`** | `25.30` / `26.73` | `45.52 GB` | **`420.51 tok/s`** | `26.28` | `45.21 GB` |
| **`c32`** (`128t` / `64t`) | **`580.85`** / **`623.70 tok/s`** | `18.15` / `19.49` | **`47.55 GB`** | **`585.11 tok/s`** | `18.28` | **`47.24 GB`** |
| **`c4 @ 32K`** (`131K` KV) | **`217.03 tok/s`** | **`54.26`** | **`47.35 GB`** | — | — | Prefill: **`6,359 tok/s`** |

---

## `Q4GB10` v1 Binary Format Specification

`Q4GB10` v1 is a zero-copy, 256-byte-aligned container designed so custom decode GEMV kernels, SM121 `hi+lo` BF16-TC batched kernels, and cuBLASLt / SM121 `m16n8k64` prefill Tensor-Core kernels read the **exact same single copy** of weights in GPU memory:

- **Header (256 B)**: Magic `"Q4GB10\0\0"`, version `1`, `record_count`, `file_size`, `recipe_id` (`1=A, 2=B, 3=C, 4=BF16, 5=B+, 6=B+_safe`), SHA-256 provenance hashes (`model_revision`, `tokenizer`, `record_table`, `calibration`), and header flags (`PLE_EMBEDDED`, `PLE_EXTERNAL`, `HAS_MTP`).
- **Record Table (`record_count × 256 B`)**: Canonical tensor name, `dtype` (`BF16`, `NVFP4`, `FP8_ROW`, `I64`, `F32`), logical & padded stored dims, absolute byte offsets for `data`, `block_scales` (exact cuBLASLt `128×4` swizzled UE4M3 block-16 scales), `global_or_row_scales`, per-tensor flags (`NORM_FOLDED_1P`, `GDN_VHEAD_TILED`, `A_LOG_NEG_EXP`), and CRC32 checksum.

---

## Quickstart

```bash
# 1. Clone and build Sparkles (requires CUDA 13.5 on NVIDIA DGX Spark GB10)
git clone https://github.com/devteapot/Sparkles.git
cd Sparkles
make clean && make -j8 all build/test_engine_parity && make test

# 2. Download Recipe B+ checkpoint, upstream PLE shards, and optional DFlash2 drafter
hf download carlid/Sparkles qwen4_recipe_b_plus.q4gb10 --local-dir models/
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 3. Pre-bake PLEFP8 once (~2.8 s warm startup thereafter!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin

# 4. Run single-user DFlash2 + Adaptive TC-Verify + SuffixIndex (up to 133-144 tok/s!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-fp8 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# 5. Run 32 concurrent sessions (581-624 tok/s, 47.55 GB RAM!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 \
  --batch 32 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench
```

---

## Limitations & Notes

- Target architecture is **NVIDIA Blackwell `sm_121a`** (DGX Spark GB10, CUDA 13.5+); non-SM121 GPUs are not targeted.
- Text-only inference (`model.visual.*` vision encoder weights are omitted from `.q4gb10` files).
- Base model weights remain subject to the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) license (Apache 2.0).
