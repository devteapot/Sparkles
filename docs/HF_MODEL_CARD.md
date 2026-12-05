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
| `qwen4_recipe_b_plus.q4gb10` | 21 GB | `Recipe B+` *(Recommended)* | Best quality, speed, and concurrency (`7/7` plus `128K`, `256K`, `512K`, and real `1M` needle PASS, live paged `--kv-nvfp4` plus paged MTP-1 `1M` serving, `5.85K` `1M` prefill, `c1..c32`, `--gdn-state-bf16`, `1.56 ms` INT8-TC DFlash2, `4/4` `opencode-stress` PASS) | `78.4` / `79.4` / `97.3` / `147.9..150.0 mean` (`291.8` JSON) | `43.6 GB` (`52.1 GB` at 1M CLI, `57.32 GB` at `1.44M` paged server with MTP-1+DFlash2, `48.45 GB` at `c32` NVFP4+BF16) |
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

## Verified DGX Spark (GB10, CUDA 13.5) Sprint 11C v1.0 solo and live Rex OpenCode summary

All measurements below ran uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (unified `autoresearch/gb10-opt`, 0 warnings, 0 `ptxas` spills, `-Isrc`-only multi-model serving shell isolation with `src/core/` and `src/models/qwen4/`, `--arch qwen4`). That build is certified zero-error, zero-warning, and zero-leak under `compute-sanitizer` (`memcheck`, `initcheck`, `racecheck`), and passes `11/11` engine parity, `19/19` serving parity, `14/14` tokenizer parity, `17/17` live server E2E (`exit=0`, `lazy_graph_captures=0`), `7/7` plus `128K`, `256K`, `512K`, and real `1M` exact needles, `0/6` diffs (`SWITCH` versus eager), and the 4-tier live Rex `opencode v2.4.5` stress gate (`45/45` sessions, `412/412` valid tools, `lazy_graph_captures=0`, `proxy_drain=quiescent`) with paged MTP-1 KV cache (`-4.34 GB` at `1M`/`90,000` pages), automatic `DFlash2 (B=1..4)` to batched `MTP-1 (B=5..16)` tiering, L2-hot BF16-R MTP prefill, EOS-bounded warm-slot preservation, 2Q pinned prefix cache, backlog-aware SRPT, and zero quality regression.

### Single-user (`c1`), online tiled FP8-TC indexer, QAT-native `--kv-nvfp4`, and context scaling (`32K` to `1M`) (`Recipe B+`)

| Benchmark | Prefill (tok/s) | `mtp=0` decode | `DFlash2` (`1.56 ms` INT8-TC+BF16-TC) / `--gdn-state-bf16` | Peak GPU alloc | Verification |
|---|---:|---:|---:|---:|---|
| Short (`c1`, 6-prompt mean, `--kv-fp8`) | n/a | `78.38 tok/s` | `147.92 tok/s` (`291.8` JSON) / `79.22` (BF16-GDN) | `43.63 GB` | `11/11` parity, `1.562 ms` draft |
| Short (`c1`, 6-prompt mean, `--kv-nvfp4`) | n/a | `79.37 tok/s` (BF16) | `149.95 tok/s` (`163.3` math, `142.6` code) | `43.59 GB` | `-21.1%` KL vs FP8, `0/6` `SWITCH` vs eager diffs |
| 32K (`32,814` tok, `--kv-nvfp4 --gdn-state-bf16`) | `6,771` (`7,535` paged) | `77.88 tok/s` | `120.32` (`DFlash2`) | `48.26 GB` | `7/7` NVFP4 needles PASS |
| 128K (`130,000` tok, `--kv-nvfp4 --gdn-state-bf16`) | `6,868` | `76.13 tok/s` | Tiled SM121 FP8-TC indexer | `46.34 GB` | `1/1` 128K needle PASS (`NV4K128X`) |
| 256K / 512K (`--kv-nvfp4 --gdn-state-bf16`) | `6,606` / `6,287` | `73.83` / `70.38 tok/s` | Tiled SM121 FP8-TC indexer | `47.6 / 49.2 GB` | `2/2` 256K and 512K needles PASS |
| 1M (`1,047,000` tok, `--kv-nvfp4 --gdn-state-bf16`) | `5,848` (`2.18x` vs 7C) | `67.04 tok/s` (at 1M) | `-4.70 GB` vs FP8 (`56.80 GB`) | `52.07 GB` | `1/1` real 1M needle PASS (`M9X4V7KP`) |

### Live `sparkles_server` (paged MTP-1, auto `DF2` to `MTP1 B=5..16` tiering) and live Rex 4-tier `opencode v2.4.5` stress gate (`--kv-nvfp4 --gdn-state-bf16`)

| Live serving / OpenCode workload | Config and speculation | Pass / quality | Throughput and latency | Peak GPU alloc |
|---|---|---|---|---:|
| Auto tiering, paged MTP-1, and `B=9..16` (Sprint 11A/11C) | `--kv-nvfp4 --gdn-state-bf16 --dflash2` (auto `DF2 B=1..4` to `MTP1 B=5..16`) | `lazy_graph_captures=0`, `max_TV=0.0045`, `100%` seed repro | `c4 T=0.6` cold `316.3` vs warm `317.9 dec` (`99.5%`); `c8 mixed = 336.2 agg`; `c12 mixed = 335.9 agg` (`49` MTP-1, `cap=16`) | `47.23 GB` |
| Cold versus warm `c4` `--dflash2` SSE (boot pre-capture) | `--kv-nvfp4 --gdn-state-bf16 --dflash2` | `4/4` bit-exact, `99.2%..99.8%` cold/warm | Cold `611.6..624.1` / warm `616.5..626.6 dec` (JSON); het `245.7 / 246.1` | `47.60 GB` |
| Live `c32` SSE (`AsyncSseWorker`, `128t`) | `--kv-nvfp4 --gdn-state-bf16` | `17/17` E2E PASS (`exit=0`), `fd delta=0` | `611.5 dec` uncached; `745.9 agg` post-abort recovery | `48.45 GB` |
| `opencode-stress` Tier 1 (`burst c32` + 4 cancels, `REX=1`) | `--max-batch 32 --kv-pages 24576 --kv-nvfp4 --dflash2` (auto `MTP1 cap=16`) | `32/32` pass/unittest, `289/289` tools, `lazy=0` | `0.752 s` TTFT p50 (`p95=5.25 s`), `19.05` (`+7.9%`) / `288.7` agg (`+3.4%`), `409` DF2 + `735` MTP1 (`3.52x`, `9,436` acc, `73.9%`), `5,890` T2 cache, `2Q=16/16` | `53.29 GB` |
| `opencode-stress` Tier 2 (`128k c8`, `REX=1`) | `--max-batch 8 --max-ctx 1M --kv-pages 90000 --kv-nvfp4` (paged `MTP1`) | `8/8` pass/unittest, `76/76` tools, `lazy=0` | `0.522 s` TTFT p50, `38.24` / `110.9` agg, `7,308` T2 cache, `485` DF2 + `2,010` MTP1 (`16,454` acc, `83.5%`), `2Q=15/16` | `57.32 GB` (`-4.34 GB`) |
| `opencode-stress` Tier 3 (`256k c4`, `REX=1`) | Same `90,000`-page (`1.44M` tok) `--kv-nvfp4` server | `4/4` pass/unittest, `40/40` tools, `lazy=0` | `0.664 s` TTFT p50 (`-25.9%`), `67.56` (`+5.3%`) / `59.9` agg (`+10.1%`), `1,273` DF2 (`11,040` acc, `55.8%`), `6,478` T2 cache, `2Q=16/16` | `57.32 GB` (`-4.34 GB`) |
| `opencode-stress` Tier 4 (`1m c1`, `944,028`-tok prompt, `REX=1`) | Same `90,000`-page (`1.44M` tok) `--kv-nvfp4` server | `1/1` pass/unittest, `7/7` tools, `lazy=0` | `0.195 s` TTFT p50 (`-13.8%`), `140.35 tok/s` dec (`153` T2), `212.0 s` wall (`-12.8 s`), `1,095` DF2 (`3,049` acc), `2Q=16/16` | `57.32 GB` (`-4.34 GB`) |
| Base (`--kv-fp8`, FP32, non-spec) versus 11C Turbo trace-diff | `burst c4` + `128k c1` (`--seed 42`, `REX=1`) | `PASS (0 reg)`, `lazy=0` | `burst c4`: `1.47x` wall (`62.4` to `42.5 s`), `1.42x` dec (`73.3`), `1.77x` agg (`5,630` acc); `128k`: `1.39x` wall (`48.1 s`), `2.05x` dec (`76.2` to `155.8`), `1.58x` agg (`2,871` acc) | `48.97` to `48.52 GB` (`-0.44 GB`) |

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
make test && make test-serving          # 11/11 engine + 19/19 serving parity
python3 tests/test_server_e2e.py        # 17/17 live HTTP/SSE E2E (strict exit=0, lazy_graph_captures=0)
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

## Limitations and notes

- The target architecture is NVIDIA Blackwell `sm_121a` (DGX Spark GB10, CUDA 13.5+). Non-SM121 GPUs are not targeted.
- `--kv-nvfp4` runs in both standalone `build/qwen4_engine` and live paged `build/sparkles_server` (`1.76x` pure KV savings, bit-exact paged parity, real `1M`-context serving).
- Inference is text-only. `model.visual.*` vision encoder weights are omitted from `.q4gb10` files.
- Base model weights remain subject to the upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) Apache 2.0 license.
