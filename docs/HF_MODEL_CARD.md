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
| `qwen4_recipe_b_plus_h2.q4gb10` | 21 GB | `Recipe B+ v2 (H2)` *(Recommended)* | Activation-Hessian + Block-16 reverse-Cholesky GPTQ dense NVFP4 (`KL 0.2568 -> 0.0966` [`-62.4%`], `95.54%` top-1, `100.0%` top-5, `0 B` overhead, `1046/1046` CRC32, `7/7` + `32K` DF2 + real `1M` `M9X4V7KP` PASS, `7.49K` `1M` prefill, `9.91K` ragged `c4x2K`, live paged-KV 23-node DFS tree `165.93 dec tok/s` SSE, `4/4` `opencode-stress` PASS, `2.62x` Trace-Diff wall speedup) | `79.6` / `81.5` / n/a / `151.7` CLI 6p (`165.9` live SSE `400t` code, `494.0` `c4` FP8 `400t` code) | `43.6 GB` (`52.1 GB` at 1M CLI, `57.40 GB` at `1.44M` paged server with MTP-1+DFlash2, `53.36 GB` at `c32` burst) |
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

## Verified DGX Spark (GB10, CUDA 13.5) Sprint 13D v1.2.0 solo and live Rex OpenCode summary

All measurements below ran uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (unified `autoresearch/gb10-opt`, 0 warnings, 0 `ptxas` spills, 0 `CALL.REL`, `-Isrc`-only multi-model serving shell isolation with `src/core/` and `src/models/qwen4/`, `--arch qwen4`). That build is certified zero-error, zero-warning, and zero-leak under `compute-sanitizer` (`memcheck`, `initcheck`, `racecheck`), and passes `5/5` `quant_helper`, `11/11` engine parity, `20/20` serving parity, `14/14` tokenizer parity, `18/18` live server E2E (`exit=0`, `lazy_graph_captures=0`, Test 18 live paged-KV 23-node tree SSE `167.2 tok/s`), `7/7` NVFP4 needles, `3/3` `32K` DFlash2 needles, real `1M` `M9X4V7KP` needle, `5/5` bit-exact 8K prefill determinism, `0/2` H2 `SWITCH` versus eager diffs, and the 4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions, `dflash2_tree=true`, `lazy_graph_captures=0`, `proxy_drain=quiescent`, `fd_delta=0`, `SIGTERM exit=0`) with activation-Hessian Block-16 GPTQ weights (`qwen4_recipe_b_plus_h2.q4gb10`, `KL 0.2568 -> 0.0966`, `-62.4%`), native SM121 `cvt.rn.bf16x2.e2m1x2` unpack, fused `CHUNK_GSCALE` W4A4 MoE prefill, parallel GDN WY inversion, SM121 FP8-TC QSA prefill, `64K+512` L2-resident DFlash2 shortlist (`1.13..1.27 ms` draft), live paged-KV 23-node DFS tree verification, 2-level `G=16` FP8 coarse-to-fine `>128K` indexer, `10` CTAs/SM `c1` MoE occupancy, paged MTP-1 KV cache, automatic `DFlash2 (B=1..4)` to batched `MTP-1 (B=5..16)` tiering, 2Q pinned prefix cache, backlog-aware SRPT, and zero quality regression.

### Single-user (`c1`), Track 13C prefill, Track 13B H2 quality, and context scaling (`32K` to `1M`) (`Recipe B+ v2 (H2)`)

| Benchmark | Prefill (tok/s) | `mtp=0` decode | `DFlash2` 23-node tree (`1.13..1.27 ms`) / `--gdn-state-bf16` | Peak GPU alloc | Verification |
|---|---:|---:|---:|---:|---|
| Short (`c1`, 6-prompt mean, `--kv-nvfp4`, H2) | `9,013` (`4K`) / `8,994` (`8K`) | `79.59` (FP32) / `81.52` (BF16) | `151.74` CLI mean (`186.9` math, `265.9` JSON); **`165.93`** live SSE `400t` code | `43.59 GB` (`45.48` SSE) | `KL=0.0966` (`pm2`, `95.54%` top-1, `100%` top-5), `0/2` `SWITCH` diffs |
| `400t` `code_cuda` crown (`c1` / `c4`, H2 vs v1) | `9,905` ragged `c4x2K`, `9,193` `c4x4K` | n/a | `--kv-nvfp4`: `c4 = 453.44` v1 / `431.41` H2; `--kv-fp8`: **`c4 = 493.96` H2** (`123.5/u`, `+29.9%`) | `44.26 / 44.79 GB` | `5/5` bit-exact 8K prefill determinism (`7e593646`) |
| 32K (`32,768` tok, `--kv-nvfp4 --gdn-state-bf16`) | `8,570` (`+10.6%` vs v1.1) | `79.98 tok/s` | `125.02` (`DFlash2` 23-node tree) | `50.15 GiB` | `7/7` NVFP4 needles + `3/3` 32K DF2 PASS |
| 128K (`131,072` tok, `--kv-nvfp4 --gdn-state-bf16`) | `8,047` (`+12.6%` vs v1.1) | `72.83 tok/s` | 2-level `G=16` FP8-TC indexer + Track 13C prefill | `~46.4 GB` | `8/8` `128K` live OpenCode PASS |
| 256K / 512K (`--kv-nvfp4 --gdn-state-bf16`) | `7,805` / `7,577` (`+12.7%` vs v1.1) | `69.85` / `69.98 tok/s` | 2-level `G=16` FP8-TC indexer + Track 13C prefill | `~47.2 / 48.8 GB` | `4/4` `256K` live OpenCode PASS |
| 1M (`1,047,000` tok, `--kv-nvfp4 --gdn-state-bf16`) | **`7,487`** (`2.80x` vs 7C, `+13.5%` vs v1.1) | **`71.27 tok/s`** (`64t`) | `139.85 s` prefill (`145.6 s` total wall) | `52.10 GB` | `1/1` real 1M needle PASS (`M9X4V7KP`) |

### Live `sparkles_server` (paged 23-node tree, paged MTP-1, auto tiering) and live Rex 4-tier `opencode v2.4.5` stress gate (`--kv-nvfp4 --gdn-state-bf16`, H2)

| Live serving / OpenCode workload | Config and speculation | Pass / quality | Throughput and latency | Peak GPU alloc |
|---|---|---|---|---:|
| Live paged-KV 23-node DFS tree `c1` SSE (v1.2.0, H2) | `--kv-nvfp4 --gdn-state-bf16 --dflash2 --dflash2-adaptive --suffix-spec` | `dflash2_tree=true`, `lazy_graph_captures=0` | `code_256t`: `161.23 dec` (`167.2` E2E Test 18); `code_400t`: **`165.93 dec`** (`59.0 ms` TTFT, `4.11` tok/cycle) | `45.48 GB` |
| Auto tiering, paged MTP-1, and `B=9..16` (v1.2.0) | `--kv-nvfp4 --gdn-state-bf16 --dflash2` (auto `DF2 B=1..4` to `MTP1 B=5..16`) | `lazy_graph_captures=0`, `18/18` E2E PASS (`exit=0`) | `c4 T=0.6` cold `324.5` vs warm `324.3 dec` (`100.0%`); `c12 mixed = 367.1 agg` (`cap=16`); `c32` post-abort `752.1 agg` | `47.31 GB` |
| `opencode-stress` Tier 1 (`burst c32` + 4 cancels, H2, `REX=1`) | `--max-batch 32 --kv-pages 24576 --kv-nvfp4 --dflash2` (auto `MTP1 cap=16`) | `32/32` pass/unittest, `240/240` tools (`-11.5%`), `lazy=0` | `0.879 s` TTFT p50, `18.98` / `282.5` agg (`137.5 s`), `210` DF2 + `433` MTP1 (`4,732` acc, `77.0%`), `2Q=16/16` | `53.36 GB` |
| `opencode-stress` Tier 2 (`128k c8`, H2, `REX=1`) | `--max-batch 8 --max-ctx 1M --kv-pages 90000 --kv-nvfp4` (paged `MTP1` + tree) | `8/8` pass/unittest, `78/78` tools, `lazy=0` | **`0.502 s`** TTFT p50 (`-7.8%`), **`39.35`** (`+3.5%`) / `105.5` agg, `520` DF2 + `1,628` MTP1 (`14,209` acc, `82.0%`), `2Q=16/16` | `57.40 GB` |
| `opencode-stress` Tier 3 (`256k c4`, H2, `REX=1`) | Same `90,000`-page (`1.44M` tok) `--kv-nvfp4` server | `4/4` pass/unittest, `36/36` tools, `lazy=0` | **`0.517 s`** TTFT p50 (`-46.8%`), **`64.67`** (`+3.2%`) / `56.6` agg, `1,050` DF2 (`9,265` acc, `55.7%`), `2Q=16/16` | `57.40 GB` |
| `opencode-stress` Tier 4 (`1m c1`, `943,604`-tok prompt, `REX=1`) | Same `90,000`-page (`1.44M` tok) `--kv-nvfp4` server | `1/1` pass/unittest (`H2 s43` & `v1 s42`), `lazy=0` | v1 `s42`: **`191.9 s`** wall (`-5.5 s` vs v1.1), **`0.196 s`** TTFT p50, `138.97 dec`; H2 `s43`: `0.232 s` TTFT p50, `142.58 dec`, `35/35` tools | `57.40 GB` |
| Base (`--kv-fp8`, FP32, non-spec) versus v1.2.0 H2 Turbo trace-diff | `burst c4` + `128k c1` (`--seed 42`, `REX=1`) | `PASS (0 reg)`, `lazy=0` | `burst c4`: **`2.62x` wall** (`62.4` to **`23.9 s`**), `1.62x` dec (`83.5`), `-2.5` tools/sess; `128k`: **`1.54x` wall** (`67.0` to **`43.4 s`**), **`2.12x` dec** (`161.8`), **`1.26x` TTFT** (`0.187 s`) | `48.97` to `48.60 GB` (`-0.37 GB`) |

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
make clean && make -j8 all build/test_engine_parity build/sparkles_server build/test_serving_engine
make test && make test-serving          # 11/11 engine + 20/20 serving parity
python3 tests/test_server_e2e.py        # 18/18 live HTTP/SSE E2E (strict exit=0, lazy_graph_captures=0)
make test-opencode-stress-quick-rex     # Live Rex session + spotlight native OpenCode TUI smoke gate

# 2. Download Recipe B+ v2 (H2) checkpoint, upstream tokenizer/PLE shards, and optional DFlash2 drafter
hf download carlid/Sparkles qwen4_recipe_b_plus_h2.q4gb10 --local-dir models/
hf download Qwen/Qwen4-35B-A3B --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 3. Pre-bake PLEFP8 once (~2.8 s warm startup thereafter)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin

# 4. Launch turbo 1M-context OpenAI HTTP/SSE server (paged --kv-nvfp4 + DFlash2 + --gdn-state-bf16)
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec \
  --max-batch 8 --max-ctx 1048576 --kv-pages 90000 --prefix-cache-slots 16 \
  --host 127.0.0.1 --port 8000

# 5. Standalone CLI: QAT-native --kv-nvfp4 (-21.1% KL vs FP8) real 1M context in 52.10 GB GPU alloc (6,596 pref / 69.04 dec)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 1048576 --prefill-chunk 4096 \
  --token-ids-file prompt_1m_ids.txt \
  --max-tokens 64 --bench

# 6. Standalone CLI: Lossless batched c4 DFlash2 (2.22-2.35 ms drafter: 849.8 JSON / 419.0 400t code)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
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
