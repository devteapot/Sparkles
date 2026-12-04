# Sparkles ✨ — Standalone Blackwell CUDA Engine for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

**Sparkles** is a zero-dependency C++17 / CUDA 13.5 inference engine built from scratch for **`Qwen/Qwen4-35B-A3B`** on the **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X)**. It implements the full `qwen4_moe` hybrid architecture — 30 Gated DeltaNet (GDN) layers, 10 Qwen Sparse Attention (QSA) layers with block-key indexer, 256-expert top-8 MoE + shared expert, 4-stream Hyper-Connections (HC), Layer-1 PLE n-gram table, and built-in Multi-Token Prediction (MTP) — in a single static-arena binary with **zero compiler warnings**, **zero `ptxas` local-memory spills**, and **6/6 automated FP64 & CUDA-Graph parity tests**.

- **Code**: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- **Pre-quantized `Q4GB10` v1 checkpoints**: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- **Base model**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)

---

## Highlights (Verified on NVIDIA DGX Spark GB10, CUDA 13.5)

- **Single-User (`c1`) Decode**: **`84.2 tok/s`** plain (`mtp=0`) and **`101.7–105.7 tok/s`** (`mtp=1`, up to `115.9 tok/s`) on `Recipe B`; **`75.6 tok/s`** (`mtp=0`) and **`98.7 tok/s`** (`mtp=1`, up to `110.8 tok/s`) on **`Recipe B+`** (`--ple-fp8 --kv-fp8 --indexer-fp8`) in only **`43.6 GB` unified RAM** — beating `vLLM` NVFP4 `mtp=1` (`48–57 tok/s`) *without* speculation.
- **High-Throughput Prefill**: **`4,823 tok/s`** (`4K`), **`4,781 tok/s`** (`8K`, `1.72 s`), **`4,746 tok/s`** (`32K`, `6.91 s`, faster than `SGLang` 32K `7.61 s`), and **`4,119 tok/s`** (`128K`) via SM121 `m16n8k64` NVFP4 Tensor-Core MoE, zero-barrier warp-parallel Flash-QSA, 32-token WY GDN Tensor-Core recurrence, and fused zero-`d_xn` HC + GDN W4A8/FP8 epilogues.
- **Long-Context Scaling (`4K → 128K → 1M`)**: **`69.8 tok/s` (`mtp=0`, 92.3% retention) / `102.8 tok/s` (`mtp=1`)** at **32K** (`45.9 GB`), **`64.4 tok/s` (`mtp=0`, 85.1% retention) / `89.6 tok/s` (`mtp=1`)** at **128K** (`45.8 GB`), **`7/7` Needle-in-a-Haystack** recall across `2.5K / 8K / 32K`, and clean **1M (`1,048,576`) context** residency in **`60.7 GiB` RAM**.
- **Concurrent Multi-Session Batching (`--batch 1..16`)**: Static-arena, CUDA-Graph-captured multi-session decode scaling to **`157.6 tok/s` (`c4`)**, **`193.8 tok/s` (`c8`)**, **`229.5 tok/s` (`c16`, `45.5 GB`)**, and **`192.0 tok/s` (`48.0 tok/s/user`, `47.3 GB`) at `c4 @ 32K` (`131,256` live KV tokens)** — with per-session isolated GDN state, PLE history, and FP8 KV/indexer caches.
- **Instant Startup**: **`~12 s` cold load** via parallel pinned-ring async I/O (`~9×` faster than `vLLM` `~110 s` and `~44×` faster than `SGLang` `~525 s`).

---

## Verified 3-Axis Benchmarks on NVIDIA DGX Spark (GB10)

All Sparkles measurements below were collected on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5 / cuBLASLt 13.10) on commit `688e908` (`build/qwen4_engine`). External `vLLM` and `SGLang` GB10 reference numbers are cited from [`docs/spark_recipes_research.md`](docs/spark_recipes_research.md) (`sojufx` & `tonyd2wild` DGX Spark benchmarks); `antirez/ds4` Q8-dense/MXFP4-expert ceiling is from [`docs/research.md`](docs/research.md) and [`bench/THEORY.md`](bench/THEORY.md).

### Axis 1 — Single-User (`c1`) Decode, Prefill & Startup

| Engine / Recipe | Quantization & PLE / KV | Speculation | `c1` Decode (tok/s) | 8K / 32K Prefill (tok/s) | Peak RAM | Cold Boot |
|---|---|---|---:|---:|---:|---:|
| **Sparkles — `Recipe B+` (Recommended)** | NVFP4 exp/mid-dense + FP8 protected (`G_qkv, Q_kv, S, H, L, L0/1/39`) + **FP8 PLE/KV/Idx** | `mtp=0` | **`75.63`** *(6-prompt mean)* | **`4,781` / `4,746`** | **`43.6 GB`** | **`~12 s`** |
| **Sparkles — `Recipe B+` (`mtp=1`)** | Same (`43.6 GB` total) | **MTP=1** (`acc=0.822`) | **`98.72`** *(up to `110.8`)* | **`4,781` / `4,746`** | **`43.6 GB`** | **`~12 s`** |
| **Sparkles — `Recipe B` (FP8 PLE/KV/Idx)** | NVFP4 exp/GDN/QSA/shared + FP8 HC/LM + **FP8 PLE/KV/Idx** | `mtp=0` / **MTP=1** | **`83.42`** / **`101.69`** *(peak `115.9`)* | `~4,780` / `~4,740` | **`43.3 GB`** | **`~12 s`** |
| **Sparkles — `Recipe B` (BF16 PLE)** | Same with BF16 PLE | `mtp=0` / **MTP=1** | **`84.17`** / **`101.61`** *(Exp 6: `105.7`)* | — | `63.5 GB` | **`~12 s`** |
| **Sparkles — `Recipe C` (Conservative)** | NVFP4 exp + FP8 all dense/LM (`ΔNLL=+0.0088`) | `mtp=0` / **MTP=1** | `69.95` / `97.15` *(Exp 6)* | — | `66.4 GB` | **`~12 s`** |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | `~6,110` / `~6,387` | `util=0.68` | `~110 s` |
| `vLLM` NVFP4 (SSD, `tonyd2wild`) | RadixArk NVFP4 exp, BF16 dense, SSD PLE, FP8 KV | MTP=1 | `48.1` prose | `~5,030` (9K) | `~80 GiB` used | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code | `~1,900` / `~4,300` | `~90 GiB` used | `~525 s` |
| `vLLM` FP8 (`tonyd2wild`) | Qwen4-FP8 exp, BF16 dense, FP8 KV | `mtp=0` / MTP=1 | `30.6` / `42.8` | `~4,000` (9.6K) | `~81.6 GiB` | `~130 s` |
| `antirez/ds4` Q4 (roofline ref) | Q8_0 dense + MXFP4 exp (`3.20 GB/tok`) | `mtp=0` | `~72.0` *(theoretical roof)* | — | `~66 GB` | — |

### Axis 2 — Long-Context Scaling & Needle Recall (`Recipe B+`, `--ple-fp8 --kv-fp8 --indexer-fp8`)

| Context Length | Prefill Throughput (ms) | `mtp=0` Decode (`%` of `c1`) | `mtp=1` Decode (`acc`) | Peak RAM | Needle Gate |
|---|---:|---:|---:|---:|---|
| **Short (`~100` tok)** | `934 tok/s` | **`75.63 tok/s`** (`100%`) | **`98.72 tok/s`** (`0.822`) | `43.62 GB` | — |
| **2.5K (`2,503` tok)** | `3,841 tok/s` | `69.86 tok/s` (`92.4%`) | — | `44.22 GB` | **1/1 PASS** |
| **4K (`4,096` tok)** | **`4,823 tok/s`** (`849 ms`) | **`71.24 tok/s`** (`94.2%`) | **`102.20 tok/s`** (`1.000`) | `45.48 GB` | — |
| **8K (`8,199` tok)** | **`4,781 tok/s`** (`1,715 ms`) | **`70.40 tok/s`** (`93.1%`) | **`99.53 tok/s`** (`0.950`) | `45.54 GB` | **3/3 PASS** |
| **32K (`32,814` tok)** | **`4,746 tok/s`** (`6,914 ms`) | **`69.84 tok/s`** (`92.3%`) | **`102.78 tok/s`** (`1.000`) | `45.87 GB` | **3/3 PASS** |
| **128K (`131,072` tok)** | **`4,119 tok/s`** (`31,824 ms`) | **`64.35 tok/s`** (`85.1%`) | **`89.56 tok/s`** (`0.875`) | **`45.80 GB`** | — |
| **1M (`1,048,576` tok)** | *(1M ring indexer + FP8 KV)* | *(verified clean alloc & run, Exp 12)* | — | **`60.67 GiB`** | — |

### Axis 3 — Multi-Session Concurrent Throughput (`--batch B`, `--ple-fp8 --kv-fp8 --indexer-fp8`, `max_tokens=128`, 7 warm reps)

| Concurrency | `Recipe B+` Agg. (tok/s) | `Recipe B+` / User | `Recipe B+` RAM | `Recipe B` Agg. (tok/s) | `Recipe B` / User | `Recipe B` RAM | External Spark SOTA (`c4`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`c1`** (`mtp=0`) | **`76.24`** *(75.63 6p)* | `76.24` | `43.62 GB` | **`84.07`** *(83.42 6p)* | `84.07` | `43.31 GB` | `vLLM` MTP=1: `48.1–56.9` |
| **`c2`** (`mtp=0`) | **`112.07`** | `56.04` | `43.74 GB` | **`114.92`** | `57.46` | `43.43 GB` | `vLLM` MTP=1: `96.3–110.6` |
| **`c4`** (`mtp=0`) | **`157.59`** | `39.40` | `43.98 GB` | **`152.39`** | `38.10` | `43.67 GB` | `vLLM` MTP=1: `140.9–152.5` prose / `189.7` code |
| **`c8`** (`mtp=0`) | **`193.78`** | `24.22` | `44.49 GB` | **`191.53`** | `23.94` | `44.18 GB` | *(untested on Spark)* |
| **`c16`** (`mtp=0`) | **`229.53`** | `14.35` | `45.50 GB` | **`223.05`** | `13.94` | `45.19 GB` | *(untested on Spark)* |
| **`c4 @ 32K`** (`131K` KV) | **`192.03`** | **`48.01`** | **`47.26 GB`** | — | — | — | Prefill: **`4,761 tok/s`** |

> **Isolation & Determinism Verified**: `Test 6` in [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu) verifies `B=4/8` BF16 (`0.000e+00` / `2.15e-06` vs independent `B=1`, `0.000e+00` CUDA Graph vs Eager) and `B=4/8/16` Recipe-B NVFP4+FP8 + FP8 KV/Indexer (`4.62e-07` / `4.62e-07` / `3.24e-05`, 100% exact greedy token match across mixed lengths crossing the QSA sparse boundary and PLE EOS resets). Note: `c4 @ 32K` (`192.03 tok/s`) runs 4 concurrent 32,814-token sessions; identical-domain MoE routing boosts deduplicated expert reuse over the 6-domain mixed `c4` workload (`157.59 tok/s`).

---

## Quick Start

### 1. Requirements
- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU
- **CUDA Toolkit 13.5** (`/usr/local/cuda-13.5`, cuBLASLt 13.10+)
- Pre-quantized `.q4gb10` checkpoint from [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles) + HF `Qwen/Qwen4-35B-A3B` directory for external PLE safetensors shards (`--ple-dir`).

### 2. Build & Run Parity Suite

```bash
make clean && make all && make test
```

Expected output: **0 compiler warnings**, **0 `ptxas` local-memory warnings**, and **`=== ALL PARITY TESTS PASSED ===`** (6/6 tests: 128-bit GEMV, 4-layer BF16 FP64 + CUDA Graph, Q4GB10 v1 Recipe B round-trip, MTP rollback `k=1..3`, External PLE + CLI, and Multi-Session Batched `B=4/8/16` isolation).

### 3. Quantize from `Qwen/Qwen4-35B-A3B` (Optional — or Download from HF)

```bash
# Recommended Recipe B+ (21 GB, external PLE shards)
python3 tools/quantize_q4gb10.py \
  --model-dir models/Qwen4-35B-A3B \
  --output models/qwen4_recipe_b_plus.q4gb10 \
  --recipe b_plus --external-ple
```

### 4. Run Inference & Benchmarks

```bash
# Single-user recommended mode (Recipe B+, FP8 PLE/KV/Indexer, ~43.6 GB RAM)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --ple-fp8 --kv-fp8 --indexer-fp8 \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# Single-user with built-in MTP speculative decoding (~99-102 tok/s!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --ple-fp8 --kv-fp8 --indexer-fp8 \
  --mtp 1 --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# Long-context (128K context, ~45.8 GB RAM; supports up to 1M with --max-ctx 1048576)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --ple-fp8 --kv-fp8 --indexer-fp8 \
  --max-ctx 131584 --token-ids-file prompt_128k.txt \
  --max-tokens 128 --bench

# Concurrent multi-session decode (B = 1..16, static arena + CUDA Graph)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --ple-fp8 --kv-fp8 --indexer-fp8 \
  --batch 8 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench-reps 7 --bench
```

---

## Architecture & Engineering Overview

| Subsystem | Key Design in Sparkles |
|---|---|
| **Container (`Q4GB10` v1)** | 256-byte aligned binary format ([`src/q4gb10_format.h`](src/q4gb10_format.h)) sharing ONE weight layout between custom decode GEMVs and cuBLASLt/SM121 prefill TCs (`128×4` swizzled UE4M3 NVFP4 block-16 scales, row-scaled FP8, CRC32 per tensor, external PLE shards). |
| **Async Loader** | Parallel pinned-ring `pread` + `POSIX_FADV_DONTNEED` async H2D pipeline (`51 s → 11.9 s` cold boot) + on-GPU `--ple-fp8` row quantization (`-20 GiB` unified RAM). |
| **Decode (`c1`)** | 128-bit vectorized 2-row/warp NVFP4 & FP8 GEMVs with `L2::256B` / `L2::evict_first`, fused HC `down+act+inject`, dual-ILP MoE with aux-stream shared overlap, **lossless 4-plane Cauchy-Schwarz pruned `lm_head`** (`509 MB → ~137 MB`, 100% bit-exact greedy), and full-cycle CUDA Graph capture. |
| **Speculative Decoding (MTP)** | Single-graph `mtp=1..3` loop with compact rank-one GDN state rollback (zero 63 MB state copies!), deduplicated multi-token MoE verify, and dynamic-SMEM multi-token pruned `lm_head`. |
| **Long Context (`1M`)** | `--kv-fp8` + `--indexer-fp8` (`10.96 KB/tok`), Cody-Waite FP64-angle RoPE (zero precision drift at 1M), and ring-buffered QSA indexer key cache (`60.7 GiB` total at `1,048,576` tokens). |
| **Prefill (`~4.8K tok/s`)** | Native SM121 `mma.sync.m16n8k64` NVFP4 Tensor-Core MoE (`N_TILE=128` 2× weight reuse + coalesced `uint4` writes), **zero-barrier warp-parallel Flash-QSA** (`6` barriers vs `640`), 32-token shared-K WY Tensor-Core GDN, fused zero-`d_xn` FP8 HC path, and fused W4A8/FP8 GDN conv + out-norm-gate-quant + `o_proj` HC combine. |
| **Multi-Session (`c1..c16`)** | Contiguous strided static-arena state pool (`B ≤ 16`), coalesced 8-warp SMEM-staged batched GEMVs (`float4 s_x0/s_x1`, 0 bank conflicts), single-CTA zero-atomic MoE expert deduplication (`moe_pack_active_experts_kernel`), 2-row/warp SMEM-metadata MoE down+reduce+HC, and per-`B` CUDA Graph capture. |

---

## Repository Layout

- [`src/q4gb10_format.h`](src/q4gb10_format.h) — `Q4GB10` v1 container format & exact `128×4` NVFP4 scale swizzle
- [`src/qwen4_config.h`](src/qwen4_config.h) — Model configuration, runtime options, & C++ engine API
- [`src/qwen4_kernels.cuh`](src/qwen4_kernels.cuh) — All SM121a CUDA kernels (decode, MTP, prefill TC, Flash-QSA, WY GDN, multi-session batch)
- [`src/qwen4_engine.cu`](src/qwen4_engine.cu) — Engine lifecycle, async loader, CUDA Graph orchestration, & batched session scheduler
- [`src/main.cu`](src/main.cu) — Standalone CLI (`--bench`, `--batch`, `--mtp`, `--ple-fp8`, `--kv-fp8`, `--indexer-fp8`, `--dump-logits`)
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu) — 6-test FP64 CPU reference, Q4GB10 round-trip, MTP rollback, & batched isolation parity suite
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py) & [`tools/quant_helper.cu`](tools/quant_helper.cu) — GPU-accelerated MSE-optimal NVFP4 / FP8_ROW quantizer
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) — Hugging Face model card for `carlid/Sparkles`
- [`bench/THEORY.md`](bench/THEORY.md), [`docs/hardware_profile.md`](docs/hardware_profile.md), [`docs/quantization_research.md`](docs/quantization_research.md), [`docs/spark_recipes_research.md`](docs/spark_recipes_research.md) — Roofline derivations & research notes

---

## License & Credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
