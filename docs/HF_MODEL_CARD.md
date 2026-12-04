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
  - sparkles
---

# Sparkles ✨ — `Q4GB10` v1 NVFP4 + FP8 Checkpoints for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

This repository hosts pre-quantized **`Q4GB10` v1** single-file checkpoints of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) engineered for the standalone Blackwell CUDA 13.5 inference engine **[`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)** on **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X)**.

---

## Available Checkpoints

All checkpoints use `Q4GB10_HFLAG_PLE_EXTERNAL` so the 20.48B-parameter Layer-1 PLE n-gram table is read directly from the upstream `Qwen/Qwen4-35B-A3B` safetensors shards via `--ple-dir` (and optionally quantized on-GPU to FP8 via `--ple-fp8`, saving **20 GiB** of unified RAM at load time with zero quality regressions).

| File | Size | Recipe | Recommended Use | `c1` Decode (`mtp=0` / `mtp=1`) | Peak RAM (`--ple-fp8 --kv-fp8 --indexer-fp8`) |
|---|---:|---|---|---:|---:|
| **`qwen4_recipe_b_plus.q4gb10`** | **21 GB** | **`Recipe B+`** *(Recommended)* | Best quality + speed + concurrency (`7/7` needles up to 32K, `128K`/`1M` context, `c1..c16`) | **`75.6` / `98.7 tok/s`** | **`43.6 GB`** (`45.8 GB` @ 128K, `47.3 GB` @ `c4@32K`) |
| **`qwen4_recipe_b.q4gb10`** | **20 GB** | **`Recipe B`** | Peak single-user decode speed (`101.7–105.7 tok/s` `mtp=1`) | **`83.4` / `101.7 tok/s`** *(84.2 BF16 PLE)* | **`43.3 GB`** (`63.5 GB` BF16 PLE) |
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
| **Untied `lm_head` `L`** (`508.6M`) | **FP8_ROW** | **FP8_ROW** *(lossless 4-plane pruned)* | **FP8_ROW** *(pruned)* | Exact bit-identical greedy argmax at `~137 MB/tok` |
| **Controls `C` & Token Embed `E`** | **BF16 / F32** | **BF16 / F32** | **BF16 / F32** | Routers, GDN `a/b/conv`, QSA indexer, norms, HC inject |
| **Built-in MTP Layer** (`858.6M`) | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | Full-cycle single-graph speculative drafting (`--mtp 1..3`) |
| **PLE N-gram Table** (`20.48B`, external) | BF16 / `--ple-fp8` | BF16 / **`--ple-fp8`** (`20.5 GB`) | BF16 / **`--ple-fp8`** | Loaded from `--ple-dir`; quantized on-GPU in `~0.24 s` |

---

## Verified DGX Spark (GB10, CUDA 13.5) Performance Summary

### Single-User (`c1`), Context Scaling & Needles (`Recipe B+`, `--ple-fp8 --kv-fp8 --indexer-fp8`)

| Benchmark | Prefill (tok/s) | `mtp=0` Decode | `mtp=1` Decode | Peak RAM | Quality / Verification |
|---|---:|---:|---:|---:|---|
| **Short (`c1`, 6-prompt mean)** | `934` | **`75.63 tok/s`** | **`98.72 tok/s`** (`acc=0.822`) | **`43.62 GB`** | `KL=0.2405`, `6/6` parity tests |
| **4K (`4,096` tok)** | **`4,823`** (`0.85 s`) | **`71.24 tok/s`** | **`102.20 tok/s`** | `45.48 GB` | `94.2%` retention |
| **8K (`8,199` tok)** | **`4,781`** (`1.72 s`) | **`70.40 tok/s`** | **`99.53 tok/s`** | `45.54 GB` | **`3/3` needles PASS** (+ `1/1` @ 2.5K) |
| **32K (`32,814` tok)** | **`4,746`** (`6.91 s`) | **`69.84 tok/s`** | **`102.78 tok/s`** | `45.87 GB` | **`3/3` needles PASS** (**`7/7` total**) |
| **128K (`131,072` tok)** | **`4,119`** (`31.8 s`) | **`64.35 tok/s`** | **`89.56 tok/s`** | **`45.80 GB`** | `85.1%` retention |
| **1M (`1,048,576` tok)** | *(verified alloc & run)* | — | — | **`60.67 GiB`** | Ring-buffered FP8 indexer + FP8 KV |

### Multi-Session Concurrency (`--batch B`, `--ple-fp8 --kv-fp8 --indexer-fp8`, `max_tokens=128`, 7 warm reps)

| Concurrency | `Recipe B+` Agg. | `Recipe B+` / User | RAM | `Recipe B` Agg. | `Recipe B` / User | RAM |
|---|---:|---:|---:|---:|---:|---:|
| **`c1`** | `76.24 tok/s` | `76.24` | `43.62 GB` | `84.07 tok/s` | `84.07` | `43.31 GB` |
| **`c2`** | `112.07 tok/s` | `56.04` | `43.74 GB` | `114.92 tok/s` | `57.46` | `43.43 GB` |
| **`c4`** | **`157.59 tok/s`** | `39.40` | `43.98 GB` | `152.39 tok/s` | `38.10` | `43.67 GB` |
| **`c8`** | **`193.78 tok/s`** | `24.22` | `44.49 GB` | `191.53 tok/s` | `23.94` | `44.18 GB` |
| **`c16`** | **`229.53 tok/s`** | `14.35` | `45.50 GB` | `223.05 tok/s` | `13.94` | `45.19 GB` |
| **`c4 @ 32K`** | **`192.03 tok/s`** | **`48.01`** | **`47.26 GB`** | — | — | — |

---

## `Q4GB10` v1 Binary Format Specification

`Q4GB10` v1 is a zero-copy, 256-byte-aligned container designed so custom decode GEMV kernels and cuBLASLt / SM121 `m16n8k64` prefill Tensor-Core kernels read the **exact same single copy** of weights in GPU memory:

- **Header (256 B)**: Magic `"Q4GB10\0\0"`, version `1`, `record_count`, `file_size`, `recipe_id` (`1=A, 2=B, 3=C, 4=BF16, 5=B+, 6=B+_safe`), SHA-256 provenance hashes (`model_revision`, `tokenizer`, `record_table`, `calibration`), and header flags (`PLE_EMBEDDED`, `PLE_EXTERNAL`, `HAS_MTP`).
- **Record Table (`record_count × 256 B`)**: Canonical tensor name, `dtype` (`BF16`, `NVFP4`, `FP8_ROW`, `I64`, `F32`), logical & padded stored dims, absolute byte offsets for `data`, `block_scales` (exact cuBLASLt `128×4` swizzled UE4M3 block-16 scales), `global_or_row_scales`, per-tensor flags (`NORM_FOLDED_1P`, `GDN_VHEAD_TILED`, `A_LOG_NEG_EXP`), and CRC32 checksum.

---

## Quickstart

```bash
# 1. Clone and build Sparkles (requires CUDA 13.5 on NVIDIA DGX Spark GB10)
git clone https://github.com/devteapot/Sparkles.git
cd Sparkles
make clean && make all && make test

# 2. Download Recipe B+ checkpoint & upstream PLE shards
hf download carlid/Sparkles qwen4_recipe_b_plus.q4gb10 --local-dir models/
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B

# 3. Run single-user MTP=1 (~99 tok/s, 43.6 GB RAM)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --ple-fp8 --kv-fp8 --indexer-fp8 \
  --mtp 1 --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# 4. Run 8 concurrent sessions (~194 tok/s, 44.5 GB RAM)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --ple-fp8 --kv-fp8 --indexer-fp8 \
  --batch 8 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench
```

---

## Limitations & Notes

- Target architecture is **NVIDIA Blackwell `sm_121a`** (DGX Spark GB10, CUDA 13.5+); non-SM121 GPUs are not targeted.
- Text-only inference (`model.visual.*` vision encoder weights are omitted from `.q4gb10` files).
- Base model weights remain subject to the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) license (Apache 2.0).
