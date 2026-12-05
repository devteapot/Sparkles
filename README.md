# Sparkles ✨ — Standalone Blackwell CUDA Engine & OpenAI Serving Server for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

**Sparkles** is a zero-dependency C++17 / CUDA 13.5 inference engine and production OpenAI-compatible HTTP/SSE serving server built from scratch for **`Qwen/Qwen4-35B-A3B`** on the **NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X)**. It implements the full `qwen4_moe` hybrid architecture — 30 Gated DeltaNet (GDN) layers (with opt-in `--gdn-state-bf16` recurrent state & single-launch `gdn_ab_proj_bf16` for `B<=32`), 10 Qwen Sparse Attention (QSA) layers with block-key indexer, **QAT-native `--kv-nvfp4` KV cache (`VEC16_UE4M3`, `-21.1%` lower KL than FP8, real `1M`-context retrieval in `52.07 GB` GPU / `~57 GiB` RSS)** & direct paged-KV GQA-8/FP8-TC kernels, 256-expert top-8 MoE + shared expert with coalesced 128B-cacheline reduce, 4-stream Hyper-Connections (HC), Layer-1 PLE n-gram table, built-in Multi-Token Prediction (MTP, single-user & batched `c2..c8`), **NVFP4 DFlash2 block-8 parallel drafting + SM121 INT8-TC (`m16n8k32.u8.s8`) batch pass-1 (`2.48 ms` `c4` draft) + CUDA 13.5 Conditional `SWITCH` Graph + per-slot SuffixIndex hybrid (both `c1` and live batched `c2..c4`)**, **ragged multi-request parallel prefill (both standalone and paged `sparkles_server`)**, and a **checkpoint-preserved speculative continuous-batching OpenAI server (`build/sparkles_server`)** — with **zero compiler warnings**, **zero `ptxas` local-memory spills**, **`10/10` engine parity**, **`11/11` serving parity**, **`14/14` tokenizer parity**, **`12/12` live server E2E**, **`7/7` FP8 & `7/7` NVFP4 + `128K` + real `1M` Needle-in-a-Haystack recall**, and **`0` diffs (`SWITCH` & `c4` DFlash2 graph vs eager)**.

- **Code**: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- **Pre-quantized `Q4GB10` v1 checkpoints**: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- **Base model**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **DFlash2 drafter**: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Highlights (Sprint 7C Grand Unification Solo Qualification on NVIDIA DGX Spark GB10, CUDA 13.5)

- **QAT-Native `--kv-nvfp4` KV Cache (`-21.1%` Lower KL than FP8, Real `1M`-Token Needle Recall!)**:
  - Stores QSA K/V in `VEC16_UE4M3` + FP32 per-head scale with SM121 TC `m16n8k16` GQA-8 decode: **`kl_mean = 0.2465` vs `0.3125` FP8 (`-21.1%` KL; `-57.4%` KL at the 2.5K QSA sparse boundary!)** because `Qwen4-35B-A3B` was QAT-trained natively with NVFP4 KV!
  - **`1M` Context (`1,048,576` tokens)**: Allocates **`52.07 GB` GPU (`-4.70 GB` vs FP8's `56.80 GB`, `56.97 GiB` process RSS)**, prefills a real **`1,047,975`-token needle** at `2,677.1 tok/s`, decodes at **`65.60 tok/s` at 1M context**, and retrieves the exact 50%-depth code (**`1/1` PASS**)!
  - **`32K` & `128K` Decode (`--kv-nvfp4 --gdn-state-bf16`)**: **`78.90 tok/s` at `32K`** (`48.26 GB`) and **`75.35 tok/s` at `128K`** (`46.34 GB`, `-0.62 GB` vs FP8, **`1/1` PASS**); **`7/7` needles PASS** for both `--kv-fp8` and `--kv-nvfp4`!
- **Single-User (`c1`) Decode + `--gdn-state-bf16` + NVFP4 DFlash2 `SWITCH` Graph**:
  - **`Recipe B+`** (`--ple-fp8-file --indexer-fp8`, **`43.6 GB`** RAM): **`78.38 tok/s`** plain (`--kv-fp8`), **`79.22 tok/s`** (`--kv-fp8 --gdn-state-bf16`), **`79.37 tok/s`** (`--kv-nvfp4 --gdn-state-bf16`, `43.59 GB`), **`97.31 tok/s`** (`--mtp 1`), **`136.87 tok/s`** (`--kv-fp8 --dflash2` NVFP4+`SWITCH`+Suffix, `tool=281.8`), and **`143.57 tok/s` 6-prompt mean** (`--kv-nvfp4 --dflash2`, `math=162.9`, `multilingual=126.1`, `code=119.5`, `tool=239.4`)!
- **SM121 INT8-TC (`m16n8k32.u8.s8`) Batched DFlash2 (`2.48 ms` `c4` Draft) & Coalesced `c16–c32` Decode**:
  - **2.54× faster batch DFlash2 pass-1 top-K** (`c4` draft **`3.95 ms → 2.48 ms`**): standalone **`c4 tool_json = 773.31 tok/s`** (`193.3/user`), **`c4 code_cuda = 440.53 tok/s`**, **`c4 math = 365.24 tok/s`**, **`c4 prose = 233.92 tok/s`** (`0` diffs graph vs eager)!
  - **Coalesced 128B-cacheline MoE reduce + single-launch `gdn_ab_proj_bf16` (`B<=32`)**: standalone `c32` FP32 = **`553.67 tok/s`**, `c32 --gdn-state-bf16` = **`661.20 tok/s` (`128t`) / `719.67–728.74 tok/s` (`64t`)** (`-1.00 GB` RAM), `c16` `64t` = **`535.12 tok/s`**, and `c8 --mtp 1 --gdn-state-bf16` = **`287.63 tok/s`**!
- **Turbo Production OpenAI Serving Server (`build/sparkles_server`, Sprint 7A × 7B Synergy!)**:
  - **Checkpoint-Preserved Speculative State**: Multi-turn & shared-system prefix hits (`~2.86K–4.26K` prefix) preserve both DFlash2 tap rings and MTP-1 KV/tail states — **`6.95×–8.73×` faster TTFT (`744–879 → 101–107 ms`)** while keeping full Turn-2 speculative speed (**`194.2 tok/s` `c1` DFlash2**, **`104.7` `c1` / `144.6 tok/s` `c2` MTP-1**)!
  - **Ragged Paged Prefill & 32K Recovery**: **`7,341 tok/s` (`c4×2K`)**, **`7,926 tok/s` (`c4×4K`)**, and **`7,535 tok/s` (`32K` single paged prefill, `+40.0%` vs Sprint 6D's `5,383`!)** with `74.16 tok/s` decode and **`3/3` needles PASS**!
  - **Live Batched `c2–c4` DFlash2 SSE (7A × 7B Synergy)**: Uncached `c2` up to **`366.3 tok/s` (`math`) / `259.2` (`json`)**, uncached `c4` up to **`479.2` (`json`) / `451.0` (`math`)**; warm graphs + lockstep `c4 --dflash2 --gdn-state-bf16` hits **`646.13 tok/s` (`json`, `161.5/user`)**, **`591.34 tok/s` (`math`)**, **`358.30 tok/s` (`code`)**, and **`344.85 tok/s` (`prose`)** over live HTTP/SSE!
  - **Live `c16–c32` `--gdn-state-bf16` SSE (7A × 7B Synergy)**: **`c16 = 392.5–429.9 tok/s`** (`47.04 GB`, `-0.50 GB`) and **`c32 = 596.9–600.8 tok/s`** (**`+17.9%`** vs FP32's `509.5–515.6`, `48.72 GB`, **`-1.00 GB`** RAM)!

---

## Verified 3-Axis + Live Server Solo Benchmarks on NVIDIA DGX Spark (GB10)

All Sprint 7C measurements below were collected uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 128 GB unified LPDDR5X, CUDA 13.5 / cuBLASLt 13.10) on the unified `autoresearch/gb10-opt` build (`44014c0`, **0 warnings, 0 `ptxas` spills, `10/10` engine parity, `11/11` serving parity, `14/14` tokenizer parity, `12/12` live E2E, `7/7` FP8 & `7/7` NVFP4 + `128K` + `1M` needles, `0` diffs `c1` SWITCH & `c4` DFlash2 graph vs eager**). Full history (Sprint 1–7C) is in [`docs/results_full.tsv`](docs/results_full.tsv).

### Axis 1 — Single-User (`c1`) Decode, Prefill & Ragged Parallel Prefill

| Engine / Recipe | Quantization & State | Speculation | `c1` Decode (tok/s) | 4K / 8K / 32K / 128K Prefill (tok/s) | Peak RAM | Boot (Warm) |
|---|---|---|---:|---:|---:|---:|
| **Sparkles — `Recipe B+` (`--kv-fp8`)** | NVFP4 exp/mid + FP8 prot/PLE/KV/Idx | `mtp=0` | **`78.38`** *(6p mean)* | **`7,615` / `7,739` / `7,429` / `6,331`** | **`43.63 GB`** | **`~2.8 s`** |
| **Sparkles — `Recipe B+` (`--kv-nvfp4 --gdn-state-bf16`)** | Same + **NVFP4 KV (`-21.1%` KL) + BF16 GDN** | `mtp=0` | **`79.37`** *(up to `80.0`)* | **`—` / `—` / `6,959` / `6,096`** | **`43.59 GB`** | **`~2.8 s`** |
| **Sparkles — `Recipe B+` (`--mtp 1`)** | `--kv-fp8 --indexer-fp8` | **MTP=1** | **`97.31`** *(`1.809` acc, up to `109.9`)* | **`7,615` / `7,739` / `7,429` / `6,331`** | **`43.65 GB`** | **`~2.8 s`** |
| **Sparkles — `Recipe B+` (`DFlash2 NVFP4+SWITCH`)** | `--kv-fp8` / **`--kv-nvfp4`** + **DFlash2 + Suffix** | **Adaptive** | **`136.87` / `143.57` mean** (**`281.8`** JSON, **`162.9`** math) | **`7,615` / `7,739` / `7,377` / `6,331`** | **`44.16 GB`** | **`~3.1 s`** |
| `vLLM` NVFP4 (RAM, `sojufx`) | RadixArk NVFP4 exp, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | `—` / `~6,110` / `~6,387` / `—` | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 exp, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code | `—` / `~1,900` / `~4,300` / `—` | `~90 GiB` | `~525 s` |

#### Per-Prompt `c1` Decode (`Recipe B+`, `max_tokens=128`, warm reps)

| Prompt | `--kv-fp8` FP32 | `--kv-fp8` BF16-GDN | `--kv-nvfp4` BF16-GDN | `--mtp 1` (`--kv-fp8`) | `DFlash2` (`--kv-fp8`) | `DFlash2` (`--kv-nvfp4`) |
|---|---:|---:|---:|---:|---:|---:|
| `prose` | `78.5` | `79.3` | `79.2` | `92.3` | `90.9` | **`96.3`** |
| `code_cuda` | `78.1` | `79.1` | `79.2` | `103.4` | `115.7` | **`119.5`** |
| `math_reasoning` | `79.0` | `79.8` | `79.4` | `97.1` | `131.5` | **`162.9`** |
| `multilingual` | `78.3` | `78.5` | **`80.0`** | `90.0` | `97.3` | **`126.1`** |
| `tool_json` | `78.4` | `79.8` | `79.7` | `109.9` | **`281.8`** | `239.4` |
| `multiturn_chat` | `78.0` | `78.8` | `78.7` | `91.2` | `104.0` | **`117.2`** |
| **6-Prompt Mean** | **`78.38`** | **`79.22`** | **`79.37`** | **`97.31`** | **`136.87`** | **`143.57`** (**`+83.2%`**) |

### Axis 2 — Long-Context Scaling (`32K` → `128K` → Real `1M` Context, Unpaged & Live Paged SSE)

| Context & Mode | Prefill (tok/s) | `mtp=0` Decode | `--gdn-state-bf16` / `DFlash2` | Peak GPU Alloc | Needle / Quality Gate |
|---|---:|---:|---:|---:|---|
| **`32K` Unpaged `--kv-fp8` (`c8192`)** | **`7,429.1`** | `75.84 tok/s` | **`120.32 tok/s`** (`DFlash2`) | `48.43 GB` | **`7/7` PASS** (`kl_mean=0.3125`) |
| **`32K` Unpaged `--kv-nvfp4` (`c8192`)** | `6,973.8` | `75.80 tok/s` | **`78.90 tok/s`** (`--gdn-state-bf16`) | `48.28 / 48.26 GB` | **`7/7` PASS** (**`kl_mean=0.2465`, `-21.1%`!**) |
| **`32K` Live Paged `sparkles_server` SSE (`c8192`)** | **`7,534.9`** (`4.36 s` TTFT, **`+40%`!**) | **`74.16 tok/s`** | *(Ragged `c4×2K=7,341`, `c4×4K=7,926`)* | `2,600` pages | **`3/3` live paged needles PASS** |
| **`128K` Unpaged `--kv-fp8` (`c4096`)** | **`6,331.1`** | `73.28 tok/s` | — | `46.96 GB` | **`1/1` 128K needle PASS** |
| **`128K` Unpaged `--kv-nvfp4` (`c4096`)** | `6,128.3` | `73.43 tok/s` | **`75.35 tok/s`** (`--gdn-state-bf16`) | **`46.37 / 46.34 GB`** (`-0.62 GB`) | **`1/1` 128K needle PASS** (both modes) |
| **`1M` (`1,047,975` tok) `--kv-nvfp4 --gdn-state-bf16`** | **`2,677.1`** (full 1M prefill!) | **`65.60 tok/s`** (@ 1M!) | *(`78.02` @ 1M cap, `-4.70 GB` vs FP8 `56.80 GB`)* | **`52.07 GB`** (`~56.97 GiB` RSS) | **`1/1` REAL 1M NEEDLE PASS (`M9X4V7KP`)!** |

### Axis 3 — Concurrent Scaling (`c4..c32`), Batched Speculation (`2.48 ms` INT8-TC Drafter) & Live OpenAI SSE

#### Standalone Engine Concurrent & Batched `c4` DFlash2 (`Recipe B+`, warm)

| Concurrency (`prompts.json`, `128t` unless noted) | `mtp=0` FP32 GDN (`agg` / `user`) | `mtp=0` `--gdn-state-bf16` (`agg`, RAM Δ) | `--kv-nvfp4 --gdn-state-bf16` / Batched `--mtp 1` | Peak GPU RAM (FP32 / BF16) |
|---|---:|---:|---:|---:|
| **`c4`** (`128t`) | **`165.51`** (`41.38`) | **`173.29`** (`-0.13 GB`) | — | `44.00 / 43.87 GB` |
| **`c8`** (`128t`) | **`226.95`** (`28.37`) | **`243.64`** (`-0.24 GB`) | `mtp1`: **`278.49`** / BF16+`mtp1`: **`287.63`** | `44.50 / 44.26 GB` |
| **`c16`** (`128t` / `64t` single) | **`323.99`** (`20.25`) | **`360.00`** / **`535.12`** (`64t`) | NVFP4+BF16: **`352.77`** (`45.52 GB`) | `46.31 / 45.81 GB` |
| **`c32`** (`128t` / `64t`) | **`553.67`** (`17.30`) | **`661.20`** (`128t`) / **`719.67–728.74`** (`64t`) | NVFP4+BF16: **`657.66`** (`48.84 GB`, **`-1.59 GB`**) | `50.43 / 49.43 GB` (`-1.00 GB`) |

| Batched `c4` `--dflash2` (`256t`, SM121 INT8-TC `2.48–2.53 ms` draft) | `c4` FP32-GDN (`agg` / `user`, `draft_ms`) | **`c4` `--gdn-state-bf16` (`agg` / `user`, `avg_acc`)** | Gain vs Sprint 6D |
|---|---:|---:|---:|
| **`tool_json`** | **`763.14`** (`190.79`, `2.47 ms`) | **`773.31 tok/s`** (`193.33`, `7.455`, `0` diffs) | **`+4.8%`** |
| **`code_cuda`** | **`390.17`** (`97.54`, `2.53 ms`) | **`440.53 tok/s`** (`110.13`, `3.036`, `0` diffs) | **`+6.8%`** |
| **`math_reasoning`** | **`289.09`** (`72.27`, `2.56 ms`) | **`365.24 tok/s`** (`91.31`, `3.543`) | **`+3.6%`** |
| **`prose`** | **`218.36`** (`54.59`, `2.51 ms`) | **`233.92 tok/s`** (`58.48`, `1.945`) | **`+5.5%`** |

#### Live OpenAI Serving Server (`build/sparkles_server`, Paged KV, Sprint 7A × 7B Synergy!)

| Live Serving Workload (`/v1/chat/completions` SSE) | Baseline / Uncached | **Sprint 7C Turbo SSE** | Speedup / Notes |
|---|---:|---:|---|
| **Checkpoint Multi-Turn `~4.26K` (`--dflash2` NVFP4)** | Cold TTFT `744.4 ms` | Warm `c1`: **`107.1 ms` TTFT (`6.95×`)**, **`194.2 tok/s`** dec | Preserved DFlash2 tap ring (`4,237/4,307` cached) |
| **Checkpoint Multi-Turn `~4.26K` (`--mtp 1`)** | Cold TTFT `878.7 ms` | Warm `c1`: **`100.6 ms` (`8.73×`)**, `104.7` dec; `c2`: **`85.6 ms`**, **`144.6 tok/s`** | Preserved MTP-1 KV + `tail_R` (`8,539/8,587` cached) |
| **Ragged Paged Prefill (`--prefill-chunk 8192`)** | Sprint 6D `32K`: `5,383 tok/s` | **`c4×2K = 7,341`**, **`c4×4K = 7,926`**, **`32K = 7,535 tok/s`** (`74.16` dec) | **`+40.0%`** 32K paged recovery, **`3/3` needles PASS** |
| **Live `c2` SSE `--dflash2` (`256t`, uncached)** | FP32: `156.8` / `155.2` / `344.9` / `249.6` | BF16-GDN: **`164.7` prose / `178.1` code / `366.3` math / `259.2` json** | Up to **`183.2 tok/s/user`** over live HTTP/SSE |
| **Live `c4` SSE `--dflash2` (`256t`, uncached / warm)** | Uncached: `250.5` prose / `245.2` code / `451.0` math / `479.2` json | **Warm lockstep BF16-GDN: `344.9` prose / `358.3` code / `591.3` math / `646.1 tok/s` json** | **7A × 7B synergy!** (`161.5 tok/s/user` JSON SSE, `47.04 GB`) |
| **Live `c16` SSE (`128t/user`)** | FP32: `377.2 tok/s` (`47.54 GB`) | **`--gdn-state-bf16`: `392.5–429.9 tok/s`** (`47.04 GB`, **`-0.50 GB`**) | Live continuous-batching SSE |
| **Live `c32` SSE (`128t/user`)** | FP32: `509.5–515.6 tok/s` (`49.72 GB`) | **`--gdn-state-bf16`: `596.9–600.8 tok/s`** (`48.72 GB`, **`-1.00 GB`**) | **`+17.9%`** decode, **`12/12` E2E PASS**, `3.0–3.4 s` boot |

---

## Quick Start

### 1. Requirements
- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU
- **CUDA Toolkit 13.5** (`/usr/local/cuda-13.5`, cuBLASLt 13.10+)
- Pre-quantized `.q4gb10` checkpoint from [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles) + HF `Qwen/Qwen4-35B-A3B` directory (for tokenizer + one-time `--save-ple-fp8`), plus optional [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for `--dflash2`.

### 2. Build & Run All Parity Suites

```bash
make clean && make -j8 all build/test_engine_parity build/sparkles_server build/test_serving_engine
make test          # 10/10 engine parity (incl. Test 8 batched MTP-1, Test 9 ragged prefill, Test 10 --kv-nvfp4)
make test-serving  # 11/11 serving parity (incl. Test 9 ckpt-spec, Test 10 ragged paged prefill, Test 11 c2-c4 DFlash2 + BF16-GDN)
python3 tests/test_tokenizer_parity.py  # 14/14 C++ BPE + Jinja chat template parity
python3 tests/test_server_e2e.py        # 12/12 live HTTP/SSE OpenAI server E2E (incl. c2-c4 DFlash2, ckpt-spec, --gdn-state-bf16)
```

Expected build output: **0 compiler warnings** and **0 `ptxas` local-memory spills** across all binaries.

### 3. One-Time Pre-Bake `PLEFP8` (`~2.8 s` Warm Startup!)

```bash
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B \
  --save-ple-fp8 models/qwen4_ple_fp8.bin
```

### 4. Start the Turbo OpenAI-Compatible Serving Server (`build/sparkles_server`)

```bash
# Speculative NVFP4 DFlash2 (c1 SWITCH + live batched c2..c4) + --gdn-state-bf16 + ragged paged prefill!
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-adaptive --suffix-spec \
  --max-batch 8 --max-ctx 32768 --prefill-chunk 8192 \
  --host 127.0.0.1 --port 8000

# Or high-concurrency c32 serving with --gdn-state-bf16 (600.8 tok/s SSE, 48.72 GB, -1.00 GB RAM!)
./build/sparkles_server \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --tokenizer-dir models/Qwen4-35B-A3B \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --max-batch 32 --max-ctx 4096 --kv-pages 4096 \
  --host 127.0.0.1 --port 8000
```

Supports `/v1/chat/completions` (streaming SSE & non-streaming, `<think>` reasoning separation, streaming partial JSON tool-call deltas, `stream_options.include_usage`), `/v1/completions`, `/v1/models`, and `/health`.

### 5. Run Standalone CLI Benchmarks (`build/qwen4_engine`)

```bash
# QAT-native --kv-nvfp4 (-21.1% KL vs FP8) + --gdn-state-bf16 + NVFP4 DFlash2 SWITCH (143.6 tok/s mean!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench

# Real 1M-context (1,048,576) decode & needle retrieval in 52.07 GB GPU alloc (65.6 tok/s @ 1M!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 1048576 --prefill-chunk 4096 \
  --token-ids-file prompt_1m_ids.txt \
  --max-tokens 32 --bench

# Lossless batched c4 DFlash2 (2.48 ms INT8-TC drafter: 773.3 tok/s JSON / 440.5 code!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --batch 4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench-reps 3 --bench

# High-concurrency c32 with --gdn-state-bf16 (661.2 @ 128t / 719.7-728.7 @ 64t, -1.00 GB RAM!)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-fp8 --indexer-fp8 --gdn-state-bf16 \
  --batch 32 --batch-prompts-file bench/prompts.json \
  --max-tokens 128 --bench-reps 3 --bench
```

---

## Architecture & Engineering Overview

| Subsystem | Key Design in Sparkles |
|---|---|
| **Container (`Q4GB10` v1 + `PLEFP8`)** | 256-byte aligned binary format ([`src/q4gb10_format.h`](src/q4gb10_format.h)) sharing ONE weight layout between decode GEMVs and cuBLASLt/SM121 prefill TCs (`128×4` swizzled UE4M3 NVFP4 scales, row-scaled FP8, full CRC32 verification) + pre-baked `PLEFP8` v1 (`--ple-fp8-file`, `~2.8 s` warm boot). |
| **Decode (`c1..c32`) & `--gdn-state-bf16`** | 128-bit vectorized NVFP4/FP8 GEMVs, `T<=2` SIMT fusions with PDL, SM121 TC `hc.up+hc_mix` (`T=3..32`), **coalesced 128B-cacheline `moe_reduce_shared_hc_tc_batch`**, **single-launch 2D-grid `gdn_ab_proj_bf16` (`B<=32`)**, lossless 4-plane pruned `lm_head`, and opt-in **`--gdn-state-bf16`** (BF16 recurrent state with 100% FP32 register math, `-1.00 GB` at `c32`, `c1=79.4`, `c32=661–729` engine / `601` live SSE). |
| **NVFP4 DFlash2 (`c1` & Batched `c2–c4`)** | Exact `RadixArk/Qwen4-35B-A3B-Dflash2` 5-layer parallel block-8 drafter in **NVFP4** with post-MLP `attn_hc` `d_mixed` tap, **SM121 INT8-TC (`m16n8k32.u8.s8`) 192-CTA batch pass-1 top-K + 2D-grid L2-hot FP8 GEMV (`2.54×` faster pass-1, `c4` draft `2.48 ms`)**, **CUDA 13.5 Conditional `SWITCH` verify graph (`kd=0..7` + 1-round-ahead async overlap)**, per-slot zero-VRAM `SuffixIndex`, and lossless batched `c2..c4` verify (`773.3` engine / `646.1` live SSE JSON). |
| **QAT-Native `--kv-nvfp4` & `1M` Context** | **`--kv-nvfp4`** (`VEC16_UE4M3` + FP32 head scale + SM121 TC `m16n8k16` GQA-8 decode, **`-21.1%` lower KL than FP8**, `75.35 tok/s` @ `128K`, **real `1M`-token needle PASS @ `65.60 tok/s` in `52.07 GB` GPU / `~57 GiB` RSS**), plus `--kv-fp8` + `--indexer-fp8` direct `page_table` GQA-8 & FP8-TC sparse prefill (`7,535 tok/s` 32K paged prefill, `74.16 tok/s` decode). |
| **Deterministic Ragged Prefill (`6.3–8.3K tok/s`)** | Ragged multi-request super-batching in **both standalone engine (`c4×2K = 8,274`) and paged `sparkles_server` (`c4×4K = 7,926`, `32K = 7,535`)**, L2-hot micro-tiled HC & GDN WY recurrence, expert-contiguous MoE mid, slice-major packed `2×32b u64` deterministic `int32` MoE atomics + split-N hot-expert worklist, and native SM121 FP8 TC sparse QSA. |
| **OpenAI Serving Engine (`sparkles_server`)** | Continuous batching + ragged paged chunked prefill, CoW paged KV (`16` tok/page) + **checkpoint-preserved speculative state (DFlash2 tap ring + MTP-1 KV/`tail_R`, `6.95×–8.73×` TTFT)** + `<think>`-stripped visible-key slot affinity, **live batched `c2–c4` DFlash2 + per-slot `SuffixIndex`** & **live batched `--mtp 1` (`c2–c8`)**, opt-in **`--gdn-state-bf16`**, on-GPU multi-CTA radix sampler, C++17 BPE + Jinja, and streaming partial JSON tool-call deltas. |

---

## Repository Layout

- [`src/q4gb10_format.h`](src/q4gb10_format.h) — `Q4GB10` v1 & `PLEFP8` v1 binary container formats and `128×4` NVFP4 scale swizzle
- [`src/qwen4_config.h`](src/qwen4_config.h) — Model configuration, runtime options (`--kv-nvfp4`, `--gdn-state-bf16`, paged KV, speculation), & C++ engine/serving API
- [`src/qwen4_common.cuh`](src/qwen4_common.cuh) & [`src/qwen4_kernels.h`](src/qwen4_kernels.h) — Shared SM121a PTX/PDL helpers & host kernel declarations
- [`src/kernels_decode.cu`](src/kernels_decode.cu) — Single-user & `B ≤ 32` SM121 `hi+lo` BF16-TC / K=256 FP8-TC GEMVs, TC `hc.up+hc_mix`, batched MTP-1 & batched DFlash2 verify, & pruned/TC `lm_head`
- [`src/kernels_moe.cu`](src/kernels_moe.cu) — Fused router+top-K, deduplicated `v8.b32` TC MoE, coalesced 128B-cacheline `moe_reduce_shared_hc_tc_batch`, expert-contiguous MoE mid, slice-major deterministic `int32` MoE reduce, & split-N hot-expert worklist
- [`src/kernels_gdn_ple.cu`](src/kernels_gdn_ple.cu) — L2-hot micro-tiled `ldmatrix` GDN FP16 WY TC recurrence, single-launch 2D-grid `gdn_ab_proj_bf16` (`B<=32`), BF16/FP32 GDN state kernels, & Layer-1 PLE n-gram kernels
- [`src/kernels_qsa.cu`](src/kernels_qsa.cu) — QAT-native `--kv-nvfp4` (`VEC16_UE4M3` + TC `m16n8k16` GQA-8), direct `page_table` GQA-8 QSA decode/batch-decode, fused-hist top-K, SM121 FP8 TC sparse prefill QSA (unpaged, paged & ragged), & CoW paged-KV serving kernels
- [`src/kernels_prefill_hc.cu`](src/kernels_prefill_hc.cu) — Fused HC `up+mix` / PDL decode & L2-hot micro-tiled BF16/FP8/NVFP4 prefill HC pipelines
- [`src/kernels_sampler.cu`](src/kernels_sampler.cu) — On-GPU multi-CTA radix top-k / min-p / top-p / temperature sampler
- [`src/dflash2.cu`](src/dflash2.cu), [`src/dflash2.h`](src/dflash2.h), & [`src/suffix_draft.h`](src/suffix_draft.h) — NVFP4 DFlash2 parallel drafter (`c1` & batched `c2..c4` with SM121 INT8-TC 192-CTA pass-1 + 2D-grid FP8 GEMV), verify/rollback, & per-slot zero-VRAM `SuffixIndex`
- [`src/qwen4_engine.cu`](src/qwen4_engine.cu) & [`src/main.cu`](src/main.cu) — Engine lifecycle, ragged unpaged & paged prefill, CUDA 13.5 `SWITCH` graph, checkpoint-preserved speculative state, serving batch DFlash2/MTP-1, & CLI
- [`src/sparkles_server.cpp`](src/sparkles_server.cpp), [`src/sparkles_scheduler.cpp`](src/sparkles_scheduler.cpp), [`src/qwen4_bpe.cpp`](src/qwen4_bpe.cpp), [`src/sparkles_jinja.h`](src/sparkles_jinja.h), [`src/sparkles_json.h`](src/sparkles_json.h) — Standalone OpenAI HTTP/SSE server, ragged-paged + speculative scheduler, BPE tokenizer, Jinja engine, & JSON parser
- [`tests/test_engine_parity.cu`](tests/test_engine_parity.cu), [`tests/test_serving_engine.cu`](tests/test_serving_engine.cu), [`tests/test_tokenizer_parity.py`](tests/test_tokenizer_parity.py), [`tests/test_server_e2e.py`](tests/test_server_e2e.py) — Full automated correctness (`10/10`), serving (`11/11`), tokenizer (`14/14`), & live E2E (`12/12`) test suites
- [`tools/quantize_q4gb10.py`](tools/quantize_q4gb10.py) & [`tools/quant_helper.cu`](tools/quant_helper.cu) — GPU-accelerated MSE-optimal NVFP4 / FP8_ROW quantizer
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) & [`docs/results_full.tsv`](docs/results_full.tsv) — HF model card & full Sprint 1–7C autoresearch ledger

---

## License & Credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
