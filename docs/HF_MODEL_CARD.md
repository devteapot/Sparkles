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

# Sparkles: `Q4GB10` v1 NVFP4 and FP8 checkpoints for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

This repository hosts pre-quantized `Q4GB10` v1 single-file checkpoints of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) built for the standalone Blackwell CUDA 13.5 inference engine and OpenAI serving server [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles) on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X).

---

## Available checkpoints

All checkpoints set `Q4GB10_HFLAG_PLE_EXTERNAL`. The engine reads the 20.48B-parameter Layer-1 PLE n-gram table from the upstream `Qwen/Qwen4-35B-A3B` safetensors shards via `--ple-dir`, or loads a one-time pre-baked `qwen4_ple_fp8.bin` file (`--save-ple-fp8` then `--ple-fp8-file`) in `~2.8 s` warm, saving 20 GiB of unified RAM with `0.000e+00` parity.

| File | Size | Recipe | Recommended use | `c1` decode (`mtp=0` / `NVFP4+BF16` / `mtp=1` / `DFlash2 NVFP4`) | Peak GPU alloc (`--ple-fp8-file --indexer-fp8`) |
|---|---:|---|---|---:|---:|
| `qwen4_recipe_b_plus_h2.q4gb10` | 21 GB | `Recipe B+ v2 (H2)` *(Canonical flagship)* | Activation-Hessian + Block-16 reverse-Cholesky GPTQ dense NVFP4 (`0.1367` pm1 / `0.0966` pm2 KL, `95.54%` top-1, `100.0%` top-5, `0 B` overhead, `1046/1046` CRC32, `7/7` + `32K` DF2 + real `1M` `M9X4V7KP` PASS, `7.74K` `1M` prefill, `10.13K` ragged `c4x2K`, `164.7` `c1` / `444.2` `c4` `400t` code, `45/45` single-server zero-flag 4-tier OpenCode PASS with `188.9 s` `1M c1`) | `81.6` / `81.5` / n/a / `154.6` CLI 6p (`164.7` `c1` / `444.2` `c4` `400t` code, `784.3` `c4` JSON) | `44.3 GB` (`54.6 GB` at 1M CLI `c8192`, `60.56 GB` at zero-flag `1M`/`c32` server, `52.69 GB` at `--max-ctx 32768`) |
| `qwen4_recipe_b_plus_h3.q4gb10` | 21 GB | `Recipe B+ v3 (H3)` | 131K balanced Hessian + Block-16 Coordinate Descent + EB-shrunk `L00..L07` MoE GPTQ (`0.1513` 3,072-tok 6-domain held-out KL, `0 B` overhead, `1046/1046` CRC32, `7/7` + `3/3` needles PASS) | `81.1` / `81.1` / n/a / `152.0` CLI 6p (`163.1` `c1` / `346.8` `c4` `400t` code) | `44.3 GB` |
| `qwen4_recipe_b_plus.q4gb10` | 21 GB | `Recipe B+ v1` | Unweighted MSE Recipe B+ (`KL 0.2568`, `88.39%` top-1, `7/7` + `1M` needle PASS, `191.9 s` real `1M` `seed=42` OpenCode PASS, `453.4` `c4` NVFP4 `400t` code) | `79.3` / `81.2` / `97.3` / `146.1..164.2` (`291.8` FP8 JSON) | `43.6 GB` (`52.1 GB` at 1M CLI, `57.40 GB` at `1.44M` paged server) |
| `qwen4_recipe_b.q4gb10` | 20 GB | `Recipe B` | Peak plain decode (`86.7` plain, `108.8` `mtp=1`, `585.1` `c32`) | `86.7` / n/a / `108.8 tok/s` | `43.3 GB` (`47.24 GB` at `c32`) |
| `qwen4_recipe_c.q4gb10` | 21 GB | `Recipe C` | Conservative FP8-all-dense baseline (`KL=0.121`, `delta NLL=+0.0088`) | `70.0` / n/a / `97.2 tok/s` | `66.4 GB` (BF16 PLE) |

---

## Why `Recipe B+`: exact mixed-precision breakdown

External Spark checkpoints (`RadixArk/Qwen4-35B-A3B-NVFP4` and `Qwen/Qwen4-35B-A3B-FP8`) quantize only routed MoE experts and keep all dense GDN, QSA, HC, shared-expert, and `lm_head` layers in BF16 (`5.27..5.71 GB` active per token). Sparkles `Recipe B+` quantizes every bandwidth-heavy projection while keeping the three quality-critical pathways in row-scaled `FP8_ROW`. Active DRAM traffic drops to `2.41 GB` per token with the lossless 4-plane pruned `lm_head`, which is `2.2x` less memory traffic per token.

| Tensor family (trunk params) | `Recipe C` | `Recipe B+` (recommended) | `Recipe B` | Rationale |
|---|---|---|---|---|
| Routed experts `R` (`32.21B`, `1.01B` act) | NVFP4 | NVFP4 | NVFP4 | MSE-optimal block-16 UE4M3 scales (`128x4` cuBLASLt swizzle) |
| GDN `in_proj_qkv` (`503.3M`) | FP8_ROW | FP8_ROW | NVFP4 | Protects Q/K/V writes into 30-layer contractive GDN recurrent state |
| GDN `in_proj_z`, `out_proj` (`503.3M`) | FP8_ROW | NVFP4 (`L2..L38`); FP8_ROW (`L0, L1`) | NVFP4 | Saves bandwidth while protecting boundary layers |
| QSA `k_proj`, `v_proj` (`20.97M`) | FP8_ROW | FP8_ROW | NVFP4 | Adds `+9.2 MB/tok` and pairs with `--kv-nvfp4` (`-21.1%` KL) or `--kv-fp8` |
| QSA `q_proj`, `o_proj` (`251.7M`) | FP8_ROW | NVFP4 (`L3..L35`); FP8_ROW (`L39`) | NVFP4 | Protects the final pre-`lm_head` QSA layer (`L39`) |
| Shared experts `S` (`125.8M`) | FP8_ROW | FP8_ROW | NVFP4 | Active on `100%` of tokens (`+55.5 MB/tok`) |
| Hyper-Connections `H` (`339.7M`) | FP8_ROW | FP8_ROW | FP8_ROW | Preserves 4-stream residual routing |
| Untied `lm_head` `L` (`508.6M`) | FP8_ROW | FP8_ROW *(pruned `M<=5`, TC `M>=6`)* | FP8_ROW | Bit-exact greedy argmax (`~137 MB/tok` at `c1`) |
| Controls `C` and token embed `E` | BF16 / F32 | BF16 / F32 | BF16 / F32 | Routers, GDN `a/b/conv`, QSA indexer, norms, HC inject |
| Built-in MTP layer (`858.6M`) | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | NVFP4 exp + FP8 dense | Single-graph (`c1`) and paged batched (`c2..c16`) speculative drafting (`--mtp 1`) |
| PLE n-gram table (`20.48B`, external) | BF16 / `--ple-fp8-file` | `--ple-fp8-file` (`20.8 GB`) | `--ple-fp8-file` | Pre-baked once (`--save-ple-fp8`); loads warm in `~2.8 s` |

---

## Verified DGX Spark (GB10, CUDA 13.5) Sprint 14D v1.3.0 solo and single-server live Rex OpenCode summary

All measurements below ran uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (unified `autoresearch/gb10-opt`, 0 warnings, 0 `ptxas` spills, 0 ABI `CALL.REL`, `-Isrc`-only multi-model serving shell isolation with `src/core/` and `src/models/qwen4/`, `--arch qwen4`). That build is certified zero-error, zero-warning, and zero-leak under `compute-sanitizer` v1.3.0 (`memcheck`, `initcheck`, `racecheck`), and passes `7/7` `quant_helper`, `11/11` engine parity, `21/21` serving parity, `14/14` tokenizer parity, `21/21` live server E2E (`exit=0`, `lazy_graph_captures=0`, zero-flag universal startup, simultaneous `50K+1K` mixed-context wave, and `--max-ctx 32768` `-7.87 GB` RAM reduction), `7/7` NVFP4 needles, `3/3` `32K` DFlash2 needles (`128.63 tok/s`), real `1M` `M9X4V7KP` needle (`7,745 tok/s` prefill), `5/5` bit-exact 8K prefill determinism, `0` `SWITCH` versus eager diffs, and a single-server zero-flag 4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions, zero restarts across all 4 tiers, `0` 5xx/parse/leaks, `lazy_graph_captures=0`, `fd_delta=0`, `kv_leaked=0`, `SIGTERM exit=0`).

### Single-user (`c1`), Track 14C prefill, and context scaling (`32K` to `1M`) (canonical `H2`)

| Benchmark | Prefill (tok/s) | `mtp=0` decode | `DFlash2` 23-node tree / `--gdn-state-bf16` | Peak GPU alloc | Verification |
|---|---:|---:|---:|---:|---|
| Short (`c1`, 6-prompt, `--kv-nvfp4`, H2) | `9,229` (`4K`) / `9,430` (`8K`) | `81.63` med (`81.51` mean) | **`154.60`** CLI mean (`181.3` code, `259.3` JSON) | `44.26 GB` | `0.1367` pm1 / `0.0966` pm2 KL (`95.54%` top-1), `0` `SWITCH` diffs |
| `400t` `code_cuda` and `256t` `tool_json` (`H2`, `--kv-nvfp4`) | **`10,132`** ragged `c4x2K`, **`9,588`** `c4x4K` | n/a | `code_cuda`: **`164.72` `c1` / `444.19` `c4`**; `tool_json`: `260.54` `c1` / **`784.25` `c4`** | `44.26 / 44.79 GB` | `5/5` bit-exact 8K prefill determinism (`a283658bc508`) |
| 32K (`32,814` tok, `--kv-nvfp4 --gdn-state-bf16`) | `8,497` (`3.86 s`) | `79.64 tok/s` | **`128.63`** (`DFlash2` 23-node tree) | `48.25 GB` | `7/7` NVFP4 needles + `3/3` 32K DF2 PASS |
| 128K / 256K / 512K (`c8192`, `--kv-nvfp4 --gdn-state-bf16`) | **`8,329` / `8,119` / `7,926`** | `75.56` / `75.70` / `72.40` | `E5M2 x E4M3` QSA + 2-level `G=16` FP8-TC indexer | `48.9` / `49.7` / `51.4 GB` | `NV4K128X`, `NV4K256Y`, `NV4K512Z` PASS |
| 1M (`1,047,000` tok, `c8192`, `--kv-nvfp4 --gdn-state-bf16`) | **`7,745`** (`+3.5%` vs v1.2, `2.89x` vs 7C) | `70.43 tok/s` (`71.03` `c4096`) | `135.19 s` prefill | `54.63 GB` (`52.10` `c4096`) | `1/1` real 1M needle PASS (`M9X4V7KP`) |

### Single-server zero-flag live Rex 4-tier `opencode v2.4.5` stress gate (canonical `H2`, `seed=42`)

| Live serving / OpenCode workload | Config and speculation | Pass / quality | Throughput and latency | Peak GPU alloc |
|---|---|---|---|---:|
| Zero-flag universal `sparkles_server` (`--model` only) | `max_batch=32`, `max_ctx=1048576`, `89,600` auto NVFP4 pages, BF16 GDN, DFlash2 tree + auto MTP-1 | `21/21` E2E PASS (`exit=0`), `lazy=0` | Mixed `50K+1K` wave PASS (`1.05 s` short TTFT); `--max-ctx 32768` saves `7.87 GB` (`52.69 GB`) | `60.56 GB` |
| `opencode-stress` Tier 1 (`burst c32` + 4 cancels, `REX=1`) | Single zero-flag universal server (no restarts) | `32/32` pass/unittest, `251/251` tools, `lazy=0` | `0.841 s` TTFT p50, `19.52` / `250.7` agg (`144.45 s`), `214` DF2 + `463` MTP1 | `60.56 GB` |
| `opencode-stress` Tier 2 (`128k c8`, `REX=1`) | Same single zero-flag universal server | `8/8` pass/unittest, `84/84` tools, `lazy=0` | `0.641 s` TTFT p50, `37.76` / `116.6` agg (`270.08 s`), `522` DF2 + `1,931` MTP1 (`84.0%` acc) | `60.56 GB` |
| `opencode-stress` Tier 3 (`256k c4`, `REX=1`) | Same single zero-flag universal server | `4/4` pass/unittest, `42/42` tools, `lazy=0` | `0.862 s` TTFT p50, `53.66` / `62.0` agg (`227.42 s`), `1,169` DF2 (`55.1%` acc) | `60.56 GB` |
| `opencode-stress` Tier 4 (`1m c1`, `944K` prompt, `REX=1`) | Same single zero-flag universal server | `1/1` pass/unittest (`H2 s42`), `8/8` tools, `lazy=0` | **`188.93 s`** wall, `0.340 s` TTFT p50, `131.03 dec` (`163` T2), `1,147` DF2 | `60.56 GB` |
| Base (`--kv-fp8 --gdn-state-fp32 --no-dflash2`) versus v1.3.0 H2 Turbo trace-diff | `burst c4` + `128k c1` (`--seed 42`, `--max-ctx 131072`, `REX=1`) | `PASS (0 reg)`, `lazy=0` | `burst c4`: **`2.38x` dec** (`103.74`), `1.52x` agg (`-1.75` tools/sess); `128k`: **`2.29x` dec** (`168.27`), `1.87x` agg | `47.99` to `53.54 GB` |

---

## `Q4GB10` v1 binary format specification

`Q4GB10` v1 is a zero-copy, 256-byte-aligned container so decode GEMV kernels, SM121 `hi+lo` BF16-TC batched kernels, and cuBLASLt or SM121 `m16n8k64` prefill Tensor-Core kernels read the same single copy of weights in GPU memory:

- **Header (256 B).** Stores magic `"Q4GB10\0\0"`, version `1`, `record_count`, `file_size`, `recipe_id` (`1=A, 2=B, 3=C, 4=BF16, 5=B+, 6=B+_safe`), SHA-256 provenance hashes (`model_revision`, `tokenizer`, `record_table`, `calibration`), and header flags (`PLE_EMBEDDED`, `PLE_EXTERNAL`, `HAS_MTP`).
- **Record table (`record_count x 256 B`).** Stores canonical tensor name, `dtype` (`BF16`, `NVFP4`, `FP8_ROW`, `I64`, `F32`), logical and padded stored dims, absolute byte offsets for `data`, `block_scales` (cuBLASLt `128x4` swizzled UE4M3 block-16 scales), `global_or_row_scales`, per-tensor flags (`NORM_FOLDED_1P`, `GDN_VHEAD_TILED`, `A_LOG_NEG_EXP`), and CRC32 checksum.

---

## Quickstart

```bash
# 1. Clone, build engine + OpenAI server, and run all parity suites (CUDA 13.5 on DGX Spark GB10)
git clone https://github.com/devteapot/Sparkles.git
cd Sparkles
make clean && make -j4 all build/test_engine_parity build/test_serving_engine build/quant_helper
make test && make test-serving          # 11/11 engine + 21/21 serving parity
python3 tests/test_server_e2e.py        # 21/21 live HTTP/SSE E2E (strict exit=0, lazy_graph_captures=0)
make test-opencode-stress-quick-rex     # Live Rex session + spotlight native OpenCode TUI smoke gate

# 2. Download canonical Recipe B+ v2 (H2) checkpoint, upstream tokenizer/PLE shards, and DFlash2 drafter
hf download carlid/Sparkles qwen4_recipe_b_plus_h2.q4gb10 --local-dir models/
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 3. Pre-bake PLEFP8 once (~2.8 s warm startup thereafter)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin

# 4. Launch zero-flag universal OpenAI HTTP/SSE server (c1..c32, 1K..1M, 89,600 NVFP4 pages, 60.56 GB)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10
# Or: make serve (pass --max-ctx 32768 to save 7.87 GB RAM for shorter contexts)

# 5. Standalone CLI: real 1M context in 54.63 GB GPU alloc (7,745 pref / 70.43 dec, M9X4V7KP PASS)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 1048576 --prefill-chunk 8192 \
  --token-ids-file prompt_1m_ids.txt \
  --max-tokens 64 --bench

# 6. Standalone CLI: lossless batched c4 DFlash2 (784.3 JSON / 444.2 400t code)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --batch 4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench
```

---

## Limitations and notes

- The target architecture is NVIDIA Blackwell `sm_121a` (DGX Spark GB10, CUDA 13.5+). Non-SM121 GPUs are not targeted.
- `--kv-nvfp4` runs in both standalone `build/qwen4_engine` and live paged `build/sparkles_server` (`1.76x` pure KV savings, bit-exact paged parity, real `1M`-context serving).
- Inference is text-only. `model.visual.*` vision encoder weights are omitted from `.q4gb10` files.
- Base model weights remain subject to the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) Apache 2.0 license.
