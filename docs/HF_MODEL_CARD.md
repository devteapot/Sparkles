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
| **`qwen4_recipe_b_plus.q4gb10`** | **21 GB** | **`Recipe B+`** *(Recommended)* | Best quality + speed + concurrency (`7/7` + `128K` + `256K` + `512K` + **real `1M` needle PASS**, **live paged `--kv-nvfp4` `1M` serving**, `5.85K` `1M` prefill, `c1..c32`, `--gdn-state-bf16`, `1.56 ms` INT8-TC DFlash2, **4/4 real-world `opencode-stress` PASS**) | **`78.4`** / **`79.4`** / **`97.3`** / **`147.9–150.0 mean`** (`291.8` JSON) | **`43.6 GB`** (`52.1 GB` @ 1M CLI, **`56.23 GB` @ `1.44M` paged server**, `48.45 GB` @ `c32` NVFP4+BF16) |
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

## Verified DGX Spark (GB10, CUDA 13.5) Sprint 10C Solo & Live-Rex Real-World OpenCode Performance Summary

Measured uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (unified `autoresearch/gb10-opt`, 0 warnings, 0 `ptxas` spills, `-Isrc`-only multi-model serving shell isolation `src/core/` + `src/models/qwen4/` with `--arch qwen4`, **`11/11` engine parity**, **`18/18` serving parity**, **`14/14` tokenizer parity**, **`16/16` live server E2E [`exit=0`, `lazy_graph_captures=0`]**, **`7/7` + `128K` + `256K` + `512K` + real `1M` exact needles**, **`0/6` diffs `SWITCH` vs eager**, and **100% PASS 4-tier Live-Rex `opencode v2.4.5` stress gate (`45/45` sessions, `424/424` valid tools, `lazy_graph_captures=0`, `proxy_drain=quiescent`) with automatic `DFlash2 (B=1..4) → Batched MTP-1 (B=5..8)` tiering, `T=256` TC MTP prefill/flush, EOS-bounded warm-slot preservation, 2Q pinned prefix cache, backlog-aware SRPT, and zero quality regression**).

### Single-User (`c1`), Online Tiled FP8-TC Indexer, QAT-Native `--kv-nvfp4` & Context Scaling (`32K → 1M`) (`Recipe B+`)

| Benchmark | Prefill (tok/s) | `mtp=0` Decode | `DFlash2` (`1.56 ms` INT8-TC+BF16-TC) / `--gdn-state-bf16` | Peak GPU Alloc | Verification |
|---|---:|---:|---:|---:|---|
| **Short (`c1`, 6-prompt mean, `--kv-fp8`)** | — | **`78.38 tok/s`** | **`147.92 tok/s`** (**`291.8`** JSON) / `79.22` (BF16-GDN) | `43.63 GB` | `11/11` parity, `1.562 ms` draft |
| **Short (`c1`, 6-prompt mean, `--kv-nvfp4`)** | — | **`79.37 tok/s`** (BF16) | **`149.95 tok/s`** (`163.3` math, `142.6` code) | **`43.59 GB`** | **`-21.1%` KL vs FP8**, **`0/6` `SWITCH` vs eager diffs** |
| **32K (`32,814` tok, `--kv-nvfp4 --gdn-state-bf16`)** | **`6,771`** (`7,535` paged) | **`77.88 tok/s`** | **`120.32`** (`DFlash2`) | `48.26 GB` | **`7/7` NVFP4 needles PASS** |
| **128K (`130,000` tok, `--kv-nvfp4 --gdn-state-bf16`)** | **`6,868`** | **`76.13 tok/s`** | Tiled SM121 FP8-TC indexer | **`46.34 GB`** | **`1/1` 128K needle PASS (`NV4K128X`)** |
| **256K / 512K (`--kv-nvfp4 --gdn-state-bf16`)** | **`6,606` / `6,287`** | **`73.83` / `70.38 tok/s`** | Tiled SM121 FP8-TC indexer | `47.6 / 49.2 GB` | **`2/2` 256K & 512K needles PASS** |
| **1M (`1,047,000` tok, `--kv-nvfp4 --gdn-state-bf16`)** | **`5,848`** (**`2.18×`** vs 7C!) | **`67.04 tok/s`** (@ 1M!) | *(`-4.70 GB` vs FP8 `56.80 GB`)* | **`52.07 GB`** | **`1/1` REAL 1M NEEDLE PASS (`M9X4V7KP`)!** |

### Live `sparkles_server` (Auto `DF2→MTP1` Tiering + `0`-Lazy Pre-Capture) & Live-Rex 4-Tier `opencode v2.4.5` Stress Gate (`--kv-nvfp4 --gdn-state-bf16`)

| Live Serving / OpenCode Workload | Config & Speculation | Pass / Quality | Throughput & Latency | Peak GPU Alloc |
|---|---|---|---|---:|
| **Auto Tiering & Stochastic Pre-Capture (`Sprint 10A/10C`)** | `--kv-nvfp4 --gdn-state-bf16 --dflash2` (auto `DF2 B=1..4 → MTP1 B=5..8`) | **`lazy_graph_captures=0`**, `max_TV=0.0045`, `100%` seed repro | **`c4 T=0.6` cold `316.1` vs warm `316.7 dec` (`99.8%`)**; **`c8 mixed = 338.1 agg`** (`35` MTP-1 + `14` DF2, `79.4%` acc); **`c1 T=0.6 = 151.0 dec`** | `47.6 GB` |
| **Cold vs Warm `c4` `--dflash2` SSE (Boot Pre-Capture)** | `--kv-nvfp4 --gdn-state-bf16 --dflash2` | **`4/4` bit-exact**, `99.2%–99.8%` cold/warm | Cold **`611.6–624.1`** / Warm **`616.5–626.6 dec`** (JSON); Het `245.7 / 246.1` | `47.60 GB` |
| **Live `c32` SSE (`AsyncSseWorker`, `128t`)** | `--kv-nvfp4 --gdn-state-bf16` | **`16/16` E2E PASS (`exit=0`)**, `fd Δ=0` | **`611.5 dec`** uncached; **`743.4 agg`** post-abort recovery | `48.45 GB` |
| **`opencode-stress` Tier 1 (`burst c32` + 4 cancels, `REX=1`)** | `--max-batch 32 --kv-pages 24576 --kv-nvfp4 --dflash2` (auto `MTP1`) | **`32/32` pass/unittest**, **`301/301` tools**, `lazy=0` | `0.731 s` TTFT p50 (`p95=5.43 s`), **`17.65` / `279.2` agg (`+13.6%`!)**, **`531` DF2 + `209` MTP1 (`4,278` acc, `63.8%`)**, `5,891` T2 cache, `2Q=15/16` | `53.32 GB` |
| **`opencode-stress` Tier 2 (`128k c8`, `REX=1`)** | `--max-batch 8 --max-ctx 1M --kv-pages 90000 --kv-nvfp4` (auto `MTP1`) | **`8/8` pass/unittest**, **`79/79` tools**, `lazy=0` | `0.490 s` TTFT p50, **`46.20` (`+58.1%`!!) / `113.1` agg (`+10.3%`)**, **`7,945` T2 cache**, **`1,605` DF2 + `1,953` MTP1 (`19,874` acc, `76.8%`)**, `2Q=15/16` | `61.66 GB` |
| **`opencode-stress` Tier 3 (`256k c4`, `REX=1`)** | Same `90,000`-page (`1.44M` tok) `--kv-nvfp4` server | **`4/4` pass/unittest**, **`29/29` tools**, `lazy=0` | `0.897 s` TTFT p50, **`64.15` (`+55.6%`!!, `108` T2) / `54.4` agg (`+4.9%`)**, **`1,010` DF2 (`9,823` acc, `58.9%`)**, `2Q=16/16` | `61.66 GB` |
| **`opencode-stress` Tier 4 (`1m c1`, `943,621`-tok prompt, `REX=1`)** | Same `90,000`-page (`1.44M` tok) `--kv-nvfp4` server | **`1/1` pass/unittest**, **`15/15` tools**, `lazy=0` | **`0.226 s` TTFT p50**, **`149.37 tok/s` dec (`+5.5%`!)**, **`9,155` T2 cache (`+29.2%`)**, **`1,478` DF2 (`3,733` acc)**, `2Q=15/16` | **`61.66 GB`** |
| **Base (`--kv-fp8`, FP32, non-spec) vs 10C Turbo Trace-Diff** | `burst c4` + `128k c1` (`--seed 42`, `REX=1`) | **`PASS — Zero Quality Regression`**, `lazy=0` | `burst c4`: **`1.93×` wall (`62.4 → 32.3 s`) / `1.62×` dec (`83.3`) / `1.56×` agg (`3,697` acc)**; `128k`: **`2.09×` dec (`76.2 → 159.4`) / `1.79×` agg (`3,731` acc)** | `48.97 → 49.84 GB` |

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
make test && make test-serving          # 11/11 engine + 18/18 serving parity
python3 tests/test_server_e2e.py        # 16/16 live HTTP/SSE E2E (strict exit=0, lazy_graph_captures=0)
make test-opencode-stress-quick-rex     # Live Rex session + spotlight native OpenCode TUI smoke gate

# 2. Download Recipe B+ checkpoint, upstream tokenizer/PLE shards, and optional DFlash2 drafter
hf download carlid/Sparkles qwen4_recipe_b_plus.q4gb10 --local-dir models/
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 3. Pre-bake PLEFP8 once (~2.8 s warm startup thereafter!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin

# 4. Launch turbo 1M-context OpenAI HTTP/SSE server (paged --kv-nvfp4 + DFlash2 + --gdn-state-bf16!)
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec \
  --max-batch 8 --max-ctx 1048576 --kv-pages 90000 --prefix-cache-slots 16 \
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
- `--kv-nvfp4` is fully supported in BOTH standalone `build/qwen4_engine` and live paged `build/sparkles_server` (`1.76×` pure KV savings, bit-exact paged parity, real `1M`-context serving).
- Text-only inference (`model.visual.*` vision encoder weights are omitted from `.q4gb10` files).
- Base model weights remain subject to the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) license (Apache 2.0).
