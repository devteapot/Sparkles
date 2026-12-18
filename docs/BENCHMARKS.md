# Sparkles benchmarks on NVIDIA DGX Spark (GB10)

## 1. Measurement methodology and GB10 hardware envelope

All benchmarks ran uncontested on a single NVIDIA DGX Spark GB10 host (`sm_121a`, `48` SMs, `24 MiB` L2 cache, `119.6 GiB` unified LPDDR5X, `255` to `259 GB/s` sustained `cudaMalloc` streaming bandwidth, CUDA 13.5, cuBLASLt 13.10). See [`docs/hardware_profile.md`](hardware_profile.md) for the full microbenchmark and roofline profile.

- **Sampling default.** Measurements use deterministic greedy decoding (`temperature = 0.0`) unless a table explicitly specifies a stochastic setting (such as `T=0.7, k=20`).
- **A/B discipline.** Relative speedups come from interleaved A/B runs on the same build environment and warm GPU state.
- **Checkpoints.** Qwen4-35B-A3B numbers use `models/qwen4_recipe_b_plus_h2.q4gb10` (`21.7 GB`, `--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`). Inkling-2-Mini numbers use `models/Inkling-2-Mini` (`--kv-fp8 --dense-int8 --dspark-nvfp4`). Mistral 5 Nano numbers use `models/Mistral-5-Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `--arch m5`, zero-flag default `M5_DENSE_FP8`: native zero-copy `MXFP4` routed experts, native `qscale_weight` `MXFP8` dense projections, Group-32 `FP8` KV cache, native Group-32 `FP8` DSA Lightning Indexer on `VmmSlab` certified up to `1M` context, batched `c1..c8` full-prompt `mtp_history` `MTP-3` with a dedicated 64K Tekken NVFP4 draft `lm_head` and adaptive MLE `p_hat` depth policy, `VmmSlab` GDP checkpoints, Split-K MQA, pre-warmed `B=1..8, K=2..4` Fork-Join CUDA Graphs, and zero-overhead CUDA-Graph-safe `.svec` activation steering; opt-in `R5` adds `--dense-mode nvfp4` with keep-attention `MXFP8` and SM121 `T >= 5` NVFP4 `HMMA`).
- **Historical ledgers.** Per-sprint experiment logs and superseded intermediate ablations live on `autoresearch/qwen4-gb10`, `autoresearch/inkling2-gb10`, and `autoresearch/m5-nano-gb10`.

---

## 2. Qwen4-35B-A3B (`v1.9.0`)

### Cross-engine comparison

| Engine and configuration | Quantization and state | Speculation | `c1` decode (tok/s) | Prefill (tok/s) | Concurrency | Peak RAM | Startup |
|---|---|---|---:|---:|---:|---:|---:|
| Sparkles `v1.9.0` H2 (plain) | Block-16 GPTQ NVFP4, FP8 PLE/Idx, NVFP4 KV, BF16 GDN, VMM KV | Off | `81.61` (`81.3%` DRAM) | `7,535` (`4K`) / `7,665` (`8K`) / `7,227` (`32K`) / `7,115` (`128K`) canonical W4A16; `7,844` / `8,195` / `7,994` / `7,803` opt-in `nvfp4_2term` | `c1` to `c32` | `46.15 GB` (`128K c1`) | `~2.8 s` warm |
| Sparkles `v1.9.0` H2 (zero-flag server) | Same H2 stack, VMM demand-paged KV, Cortex-X925 P-core pinning | Leviathan sampled and chained DFlash2 (`kd=10..14`), SuffixIndex, adaptive `B=32` MTP-1 to MTP-3 | `161.1` greedy 6-domain mean; `151.24` sampled `T=0.7 k=20`; `139.03` sampled `T=1.0 k=0` | Same W4A16 canonical and opt-in `nvfp4_2term` | `c4` `337.70` code / `698.84` JSON; `B=32` `1,809.40` (`4K`) / `1,703.48` (`8K`); `c32` SSE `949.28` `code_json` | `50.88 GB` (`1M c32`), `50.82 GB` (`128K c32`) | `~3.5 s` warm (`18.3 s` cold) |
| Sparkles H2 (`--ple-disk`) | Same H2 stack with disk-paged FP8 PLE | Same tiered DFlash2, SuffixIndex, adaptive MTP | `170.7` code (`0.000e+00` logit diff) | `8,382` warm / `8,302` cold (`8K`, legacy W4A4) | `c1` to `c32` | `40.28 GB` (`1M c32`, `-20.47 GB`) | `9.02 s` cold (`2.03x`) |
| `vLLM` NVFP4 (`sojufx`) | RadixArk NVFP4 experts, BF16 dense, FP8 PLE/KV | MTP-1 | `52.9` prose / `56.9` code | `~6,110` (`8K`) / `~6,387` (`32K`) | Continuous | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 experts, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code (`400t`) | `~1,900` (`8K`) / `~4,300` (`32K`) | Continuous | `~90 GiB` | `~525 s` |
| `antirez/ds4` (`83356ca`) | `Q4_K` routed experts, BF16 dense/LM-head, FP16 KV, disk PLE | MTP-1 (`65K` draft) | `33.9` to `36.7` plain / `44.6` to `66.2` MTP | `1,758` (`8K`) / `1,752` (`16K`) | Single-session | `22.7 GiB` + disk PLE | `<2 s` |

### Single-user and low-concurrency decode (`c1` and `c4`)

Default-on lossless Leviathan sampled DFlash2 (`draft_tau = 1.00`, `slot_tau_slope = +0.02`, opt out with `SPARKLES_DF2_LEVIATHAN_SHAPE=0`) uses exact FP64 residual rejection sampling and adds `0.0%` overhead at `temperature = 0.0`.

| Workload | Baseline (tok/s) | Sparkles `v1.9.0` (tok/s) | Delta | Notes |
|---|---:|---:|---:|---|
| `c1` plain decode (`128t`) | n/a | `81.61` | `81.3%` DRAM | Zero speculative overhead |
| `c1` greedy DFlash2 (6-domain mean) | `161.1` | `161.1` | `0.0%` overhead | `6/6` domains bit-exact |
| `c1` adaptive MTP-3 (`--draft-vocab auto`) | n/a | `93.91` to `168.25` | `+1.5%` to `+10.5%` vs full vocab | `93.91` prose, `128.14` code, `141.90` math, `168.25` JSON, `96.04` multilingual |
| `c1` sampled Leviathan `T=0.7 k=20` (25 rollouts) | `146.43` | `151.24` | `+3.28%` | Mean accept/round `3.344` to `3.452` (`+3.23%`) |
| `c1` sampled Leviathan `T=1.0 k=0` (20 rollouts) | `133.63` | `139.03` | `+4.04%` | Mean accept/round `2.954` to `3.143` (`+6.38%`) |
| `B=2` sampled Leviathan `T=0.7 k=20` (agg) | `148.95` | `171.14` | `+14.90%` | Mean accept/round `2.204` to `2.563` (`+16.28%`) |
| `B=4` sampled Leviathan `T=0.7 k=20` (agg) | `204.64` | `215.59` | `+5.35%` | Mean accept/round `2.214` to `2.321` (`+4.84%`) |
| `c4` greedy Chained DFlash2 (code / JSON) | n/a | `337.70` / `698.84` | `400t`: `461.02` / `772.07` | 1-pass `N_TILE=16, K_TILE=256` batched MoE |
| Live E2E `c4 T=0.6` warm HTTP/SSE (agg) | `309.5` | `328.8` | `+6.2%` | Continuous batching |

### High-concurrency decode (`B=16`, `B=32`, and live `c32` SSE)

Multi-step `K1`-shared QSA verify reduces per-layer QSA launches from `24` to `7` (`0` extra allocations). Live `sparkles_server` pre-captures tiled FP8 `lm_head` online-argmax graphs (`lazy_graph_captures = 0`, warmup `1,919.7 ms`).

| Workload | Configuration | Aggregate (tok/s) | Per-user (tok/s) | Notes |
|---|---|---:|---:|---|
| Long-context `B=16 @ 4K` (`64t`) | `--mtp 3 --draft-vocab 65536` | `1,242.55` | `77.66` | `3.432` avg accepted, `57.38 GB` peak |
| Long-context `B=16 @ 8K` (`64t`) | `--mtp 3 --draft-vocab 65536` | `1,370.79` | `85.67` | `3.611` avg accepted, `57.83 GB` peak |
| Long-context `B=32 @ 4K` (`64t`) | `--mtp 3 --draft-vocab 65536` | `1,809.40` | `56.54` | `3.373` avg accepted, `61.67 GB` peak |
| Long-context `B=32 @ 8K` (`64t`) | `--mtp 3 --draft-vocab 65536` | `1,703.48` | `53.23` | `3.290` avg accepted, `62.57 GB` peak |
| Standalone `B=32` adaptive MTP-3 (`128t`) | `--mtp 3 --mtp-adaptive` | `750.65` prose / `1,450.06` code / `1,035.98` math / `1,996.23` JSON / `1,070.07` multilingual | `23.46` to `62.38` | `95.0%` multilingual auto-escalation to full vocab |
| Live `c32` SSE `code_json` (`256t`, `T=0.0`) | `sparkles_server --mtp 3 --mtp-adaptive` | `949.28` avg (`982.17` peak) | `30.69` peak | `cached=0`, `lazy_graph_captures=0` |
| Live `c32` SSE `mixed6` (`256t`, `T=0.0`) | `sparkles_server --mtp 3 --mtp-adaptive` | `739.28` avg (`743.39` peak) | `23.23` peak | `cached=0`, `lazy_graph_captures=0` |
| Live `c32` SSE `code_json` (`256t`, `T=0.7`) | `sparkles_server --mtp 3 --mtp-adaptive` | `835.02` avg | `26.09` | 1-pass Top-20 GPU sampler (`+3.53%` on `mixed6 T=0.7 k=20`) |

### Prefill (`4K` to `128K`)

Default `--prefill-mode 1` runs W4A8 FP8 dense projections across all 40 layers with the SM121a W4A16 BF16 Tensor Core MoE kernel, `discard.global.L2` dead-buffer eviction, and WY `ldmatrix` ping-pong (`+1.02%` to `+2.19%` bit-exact over `v1.8.0`). Setting `SPARKLES_PREFILL_MOE=nvfp4_2term` opts into 2-term residual NVFP4 (`OMMA.SF.16864`) MoE prefill.

| Prefill MoE mode | `4K` (tok/s) | `8K` (tok/s) | `32K` (tok/s) | `128K` (tok/s) | Quality and vector gate |
|---|---:|---:|---:|---:|---|
| Canonical `w4a16` (`--prefill-mode 1`) | `7,535` | `7,665` | `7,227` | `7,115` | `+1.02%` to `+2.19%` bit-exact in `v1.9.0`; Redis C OOD delta PPL `-0.323%`; `qsa_boundary_2500` KL `0.040584` (`100.00%` Top-1); `4/4` offline vectors PASS |
| Opt-in `SPARKLES_PREFILL_MOE=nvfp4_2term` | `7,844` | `8,195` | `7,994` | `7,803` | `+6.6%` to `+9.3%` prefill; `1.73x` to `2.05x` lower `qsa_boundary_2500` KL than `w4a8`; `4/4` offline vectors PASS |
| Opt-in `SPARKLES_PREFILL_MOE=w4a8` | `7,955` | `8,333` | n/a | n/a | `3/4` offline vectors PASS (higher throughput, looser KL) |

### Long context (`1M`), 4-tier OpenCode stress, memory, and latency

- **`1M` needle and decode.** At `1,047,000` tokens, plain `c1` decode sustains `73.59 tok/s` (`4/4` needles PASS across `128K`, `256K`, `512K`, and `1M`, including `M9X4V7KP` at `1M`).
- **4-tier live OpenCode stress gate.** One zero-flag `sparkles_server` process completed all four tiers (`burst` `c8` + 2 cancels at `32K`, `128k` `c10`, `256k` `c5`, and `1m` `c1` at `136.88 tok/s` live decode) in `951.7 s` with `24/24` `unittest` PASS, `219/219` valid tool calls, `0` restarts, `0` HTTP 5xx, `0` memory leaks, and clean `SIGTERM` exit `0`.
- **VMM demand-paged KV UMA savings (`src/core/vmm_slab.h`).** Startup UMA drops from `61.66` to `50.88 GB` (`-10.78 GB`) at `1M c32`, `54.64` to `50.82 GB` (`-3.82 GB`) at `128K c32`, and `48.19` to `46.15 GB` (`-2.03 GB`) at `128K c1`. Live `128K` prefill expands UMA to `46.85 GB` with `lazy_graph_captures = 0` (`SPARKLES_DISABLE_VMM=1` to opt out). Random 4K paged gather matches `cudaMalloc` bandwidth (`+0.24%`).
- **Low-memory `--ple-disk`, disk KV cache, Sarathi piggybacking, and P-core pinning.** `--ple-disk` lowers `1M c32` UMA by `20.47 GB` (`40.28 GB` on eager KV baseline) and cuts cold startup to `9.02 s` (`2.03x`). `--kv-disk-dir` cuts cold-restart TTFT to `0.51 s` at `32K` (`7.86x`) and `1.09 s` at `128K` (`17.33x`) with exact parity. Mixed `2x58.7K + 4dec` piggybacking lowers short TTFT by `53.3%` (`415.6 ms`) and ITL p99 by `46.2%` (`297.0 ms`). Default-on Cortex-X925 P-core pinning reduces `c1` TTFT jitter by `11.5%` (`3.02` to `2.67 ms` std, `p95` `85.72` to `84.53 ms`).

### Vision encoder (`27`-layer CUDA ViT)

| Resolution | ViT patches / tokens | BF16 ViT (`--bench-vit`) | Opt-in `--vision-fp8` | Speedup |
|---|---:|---:|---:|---:|
| `384x192` | `288` / `72` | `6.53 ms` | `4.07 ms` | `1.60x` |
| `768x768` | `2,304` / `576` | `40.49 ms` | `32.83 ms` | `1.23x` |
| `1024x1024` | `4,096` / `1,024` | `83.62 ms` | `75.02 ms` | `1.11x` |
| `1536x1536` | `9,216` / `2,304` | `277.01 ms` | `257.99 ms` | `1.07x` |

`--vision-fp8` shrinks ViT weight VRAM from `893.4 MB` to `462.2 MB` (`-431.2 MB`) and matches BF16 ViT bit-exact across `85/85` Mode 3 E2E tokens. Live multimodal E2E passes `12/12` checks with `0.0%` text-only overhead.

### Quality baselines (`344` paired and `hard-smoke`)

Exact paired greedy evaluation (non-thinking, unsteered) comparing the `110 GB` BF16 reference (`15.27 tok/s`) against `21.7 GB` Sparkles H2 NVFP4 (`307` to `326 tok/s`, `~20x` faster):

| Suite | Matched N | Exact BF16 | Sparkles H2 NVFP4 | Retention | McNemar `p` |
|---|---:|---:|---:|---:|---:|
| HumanEval | `164` | `92.07%` (`151/164`) | `95.12%` (`156/164`) | `103.31%` | `0.1797` |
| GSM8K | `60` | `98.33%` (`59/60`) | `95.00%` (`57/60`) | `96.61%` | `0.5000` |
| MMLU-Pro (`5`/subject) | `70` | `75.71%` (`53/70`) | `77.14%` (`54/70`) | `101.89%` | `1.0000` |
| IFEval (prompt strict) | `50` | `70.00%` (`35/50`) | `74.00%` (`37/50`) | `105.71%` | `0.7266` |
| **Pooled** | **`344`** | **`86.63%` (`298/344`)** | **`88.37%` (`304/344`)** | **`102.01%`** | **`0.3616`** |

On the curated `hard-smoke` suite (`12` items, greedy), `v1.9.0` scores `11/12` (`91.67%`, `3/3` MMLU-Pro, `2/3` Olympiad math, `3/3` LiveBench, `3/3` Code security, `257.3 agg tok/s`, DFlash2 `6.906` accept/round), matching `bench/baselines/qwen4_v1_8_0_hard_smoke.json`. `make test-vectors-qwen4` passes `4/4` with `0.00000` diff and KL.

### Canonical Qwen4 CLI recipes

```bash
# Universal zero-flag server (c1 to c32, 1K to 1M context, VMM KV, Leviathan DFlash2)
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10

# Adaptive batched MTP-3 with auto 64K draft shortlist and opt-in FP8 ViT
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --mtp 3 --mtp-adaptive --draft-vocab auto --vision-fp8

# Low-memory 1M server with disk PLE and persistent disk KV prefix cache
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-disk --kv-disk-dir /var/cache/sparkles_kv --kv-disk-max-gb 32

# Opt-in 2-term residual NVFP4 MoE prefill and standalone B=32 adaptive MTP-3
SPARKLES_PREFILL_MOE=nvfp4_2term ./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 --prefill-mode 1 \
  --token-ids-file prompt_ids.txt --max-tokens 16 --bench

./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --batch 32 --mtp 3 --mtp-adaptive --draft-vocab auto \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-reps 2 --bench
```

---

## 3. Inkling-2-Mini (Sprint 11)

Measured on `models/Inkling-2-Mini` (`30B-A3B` looped MoE, `--kv-fp8 --dense-int8 --dspark-nvfp4`) with zero-`-lcuda` CUDA VMM demand-paged Full, SWA, and DSpark Layer-1 KV, 256B-aligned `d_phase_arena`, `discard.global.L2` dead-scratch eviction, 1-pass Top-20 GPU sampling, and default-on lossless Leviathan sampled DSpark (`SPARKLES_DSPARK_LEVIATHAN_SHAPE=0` to opt out).

### Decode, concurrency, long context, and memory

| Gate or workload | Measured result | Notes |
|---|---|---|
| `c1` Leviathan sampled DSpark (`T=0.7, k=20, p=0.95`) | `70.0 tok/s` code/JSON (`+13.24%`, `+5.71 pp` acc); `53.2 tok/s` mixed (`+4.61%`) | `0.0%` greedy overhead (`62.43` vs `62.39 tok/s`); 1-pass Top-20 sampler (`97.9 us` at `c16`, `156.1 us` at `c32`, `12.4x` to `19.4x`) |
| `c16` and `c32` live SSE (Leviathan sampled) | `c16` code/JSON `300.9 tok/s` (`+6.14%`), mixed `+2.03%`; `c32` mixed `478.0 tok/s` (`+1.79%`), code/JSON `524.1 tok/s` (`+0.71%`) | `lazy_graph_captures = 0` |
| `c32` live SSE (greedy) | `959.5` agg / `1,122.6` dec_agg `tok/s` | Batched `K=1..3` DSpark graphs and zero-DRAM online-argmax `lm_head` |
| `8K` to `256K` long-context needle gate | `8K` (`2,754` pref / `81.2` dec), `32K` (`2,595` / `68.7`), `128K` (`2,013` / `62.9`): `9/9` PASS; `256K`: `12/12` PASS | Opt-in `SPARKLES_PREFILL_MOE=nvfp4_2term` adds `+1.2%` to `+1.9%` at `chunk=1024` (`9/9` needles) and `+4.2%` at `chunk=2048` |
| Live `opencode_stress --quick` (`16K`) | `4/4` PASS at `116.77` dec `tok/s` (`127/127` valid tools, `60.52%` accept, `316.9 ms` p50 TTFT) | `0` HTTP 5xx, `0` parse failures, `lazy_graph_captures = 0` |
| Zero-`-lcuda` VMM idle UMA (`Full + SWA + DSpark`) | `c32 @ 16K`: `33.49` to `20.37 GB` (`-13.12 GB`); `c32 @ 128K`: `20.37 GB` (`79.16 GiB` VA); `c32 @ 1M`: `20.38 GB` (`614.66 GiB` VA) | `0.0 MiB` idle mapped, `0` `libcuda.so` `DT_NEEDED`, `-77.9 MiB` `d_phase_arena` (`M=1024`), `lazy_graph_captures = 0` on demand expansion |
| Disk prefix cache (`--kv-disk-dir`) | `1,434 ms` cold to `364 ms` warm TTFT (`3.91x` to `3.94x`) | Exact greedy parity across cold server restart (`tests/test_inkling2_serving.py`) |
| Multimodal Vision E2E (`23`-layer ViT) | `100%` PASS (BF16 and `--vision-fp8`, `8/8` agreement, `-195.5 MiB`) | OpenAI and Anthropic endpoints, anti-collision, `640x640` chunk-split parity (`tests/test_inkling2_vision_e2e.py`) |
| Quality, vectors, and sanitizer | `hard-smoke` `11/12` (`91.67%`, `70.6 agg tok/s`); `4/4` vectors PASS (`0.00000` diff/KL) | `3/3` MMLU-Pro, `2/3` Olympiad math, `3/3` LiveBench, `3/3` Code security (`bench/baselines/inkling2_sprint10c_hard_smoke.json`); `546/546` and `1,467/1,467` `STACK:0 LOCAL:0`; `7/7` sanitizer clean |

### Canonical Inkling-2-Mini CLI recipes

```bash
# Production server with VMM FP8 KV, INT8 dense, Leviathan NVFP4 DSpark, and disk prefix cache
./build/sparkles_server --arch inkling2 --model models/Inkling-2-Mini \
  --kv-fp8 --dense-int8 --dspark-nvfp4 --kv-disk-dir /var/cache/sparkles_ink2_kv

# Opt-in 2-term residual NVFP4 MoE prefill
SPARKLES_PREFILL_MOE=nvfp4_2term ./build/inkling2_engine --model models/Inkling-2-Mini \
  --kv-fp8 --dense-int8 --dspark-nvfp4 --token-ids-file prompt_ids.txt --max-tokens 16

# Opt-out toggles for VMM KV or Leviathan draft shaping
SPARKLES_DISABLE_VMM=1 SPARKLES_DSPARK_LEVIATHAN_SHAPE=0 ./build/sparkles_server \
  --arch inkling2 --model models/Inkling-2-Mini --kv-fp8 --dense-int8 --dspark-nvfp4
```

---

## 4. Mistral 5 Nano (Wave 10 certified)

Measured on `models/Mistral-5-Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `95.2B` total and `6.7B` active parameters, `--arch m5`, Tekken V15 tokenizer, and `default_min_p = 0.005`) at Wave 10 (`5a0647e` on `origin/main`). Nano executes 44 merged layers built from 3-stream Wide Residual, 3-Householder GDP, NoPE MQA with a 4-head DSA Lightning Indexer (`topk = 2048`), 512-expert top-10 Shortcut Latent MoE with a shared expert and Clamped Squared-ReLU, batched `c1..c8` `mtp_history` MTP-3, and 30-layer Pixtral Vision.

The zero-flag default server (`M5_DENSE_FP8`, `./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --port 8080`) keeps routed experts in native zero-copy `MXFP4` (`46.22 GiB`), loads dense projections as native `qscale_weight` `MXFP8`, evicts host page cache during load (`POSIX_FADV_DONTNEED` and close-time `MADV_DONTNEED`; `MemFree >= 53 GiB` and `Inactive(file) <= 0.86 GiB` with zero `NV_ERR_NO_MEMORY`), and runs Group-32 `FP8` KV cache (`dsa.fp8_kv_cache`) and the native Group-32 `FP8` DSA Lightning Indexer on zero-`-lcuda` `VmmSlab` demand-paged memory certified up to `1M` (`1,048,576`) context tokens (`5a26aa4`). It enables batched `c1..c8` full-prompt `mtp_history` `MTP-3` with a dedicated 64K Tekken NVFP4 draft `lm_head` and fused online argmax (`5a0647e`, `+108 MiB` VRAM, quantized on-GPU in `2.41 ms`, target `lm_head` 100% lossless), an adaptive MLE `p_hat` depth policy, `VmmSlab`-backed GDP checkpoints, transactional EOS rollback, `ignore_eos` plumbing, Split-K MQA, pre-warmed dense and sparse `B=1..8, K=2..4` Fork-Join CUDA Graphs, zero-overhead CUDA-Graph-safe `.svec` activation steering, and model-agnostic CPU-only `POST /tokenize` (`7a2a062`). Opt-in `R5` (`--dense-mode nvfp4`) quantizes non-attention dense projections to `NVFP4` via `Nvfp4QuantQueue`, keeps full-attention projections in `MXFP8`, leaves native zero-copy `MXFP4` experts untouched, cuts VRAM by `1.29 GiB`, and runs SM121 `T >= 5` NVFP4 `HMMA` (`f64d76e`) to beat `M5_DENSE_FP8` across the full `c1..c32` serving curve while `M5_DENSE_FP8` remains the zero-flag default (`0.00000` KLMax, `6,315.8 tok/s` `4096t` prefill).

### Axis 1: Single-user decode and prefill (`c1`, `--no-vision`)

Wave 10 adds a dedicated 64K Tekken NVFP4 draft `lm_head` with fused online argmax (`5a0647e`). That kernel cuts `T=1, kd=3` draft graph wall time by `-30.0%` (`1.88x` `lm_head`), `B=4` by `-17.2%`, and `B=8` by `-13.4%`. Wave 10 also adds SM121 `T >= 5` NVFP4 `HMMA`, fused `idx.wk+w`, and skinny BF16 `fc1_latent` and `fc2_latent` kernels (`f64d76e`) on top of 256-bit streaming Wide Residual (`98.3%` GB10 DRAM speed-of-light), Shared-Expert Fork-Join overlap with 0-ULP fused dual-input wide-residual write (`0.00 GiB` extra VRAM), 0-ULP register-resident GDP kernels, 256-bit `LDG.E.NA.ENL2.256` `T=1` and `T=4` `MXFP4` down-projection, Early-TMA `128t` `QMMA.SF.16832` `MXFP8` dense prefill (`192` to `198 TF/s`), 256-bit Belady L2 `BM=128` 2-term W4A4 `QMMA.SF.16864` MoE prefill, dense-window SDSA indexer skip, deterministic ascending-index SDSA tie-breaking (`max_abs = 0.000000` run-to-run at `T=4096`), SM121 `HMMA.16816` 2-term FlashAttention-2 MQA, and `HMMA.16816` Group-32 `FP8` DSA indexer scoring (`8.51x`).

| Workload | Measured result | Notes |
|---|---|---|
| Server boot (`B=32, 4K`, `VmmSlab`) | `5.45 s` load / `6.61 s` ready | `MemFree >= 53 GiB` during load, `lazy_graph_captures = 0` |
| Server boot (`--max-ctx 1048576`, `1M`, `VmmSlab`) | `52.93 GiB` GPU alloc | `65,536` `VmmSlab` pages, `d_sdsa_scores <= 256 MiB` (`-15.75 GiB` vs uncapped `1M`), `lazy_graph_captures = 0` |
| Pure AR `c1` (`M5_DENSE_FP8`, `--no-mtp`) | `40.95 tok/s` (`39.97` Wave 10 A/B mean) | `50.57 GiB` GPU alloc, `64/64` exact |
| Standalone greedy `MTP-3` `c1` (`M5_DENSE_FP8`, `math`, `128t`) | `80.85 tok/s` (`+6.0%` vs Sprint 9 `76.26`) | `128/128` bit-exact vs AR; `+108 MiB` 64K NVFP4 draft `lm_head` (`2.41 ms` quant, `-30.0%` `T=1, kd=3` draft wall, `1.88x` `lm_head`) |
| Opt-in `R5` Pure AR `c1` (`--dense-mode nvfp4`, `--no-mtp`) | `52.52 tok/s` | `-1.29 GiB` VRAM, keep-attention `MXFP8`, zero-copy native `MXFP4` experts untouched |
| Opt-in `R5` greedy `MTP-3` `c1` (`--dense-mode nvfp4`) | `93.16 tok/s` | `128/128` bit-exact, `32/32` (`100.0%`) on full `hard-32` |
| `512t` prefill (`--no-mtp`, `M5_DENSE_FP8`) | `2,805.1 tok/s` | Early-TMA `128t` `QMMA.SF.16832` dense GEMM and dense-window SDSA skip |
| `2048t` prefill (`--no-mtp`, `M5_DENSE_FP8`) | `5,737.6 tok/s` | Early-TMA `128t` `MXFP8` dense GEMM and 256-bit Belady L2 `BM=128` MoE prefill |
| `4096t` prefill (`--no-mtp`, `M5_DENSE_FP8`) | `6,315.8 tok/s` | Deterministic sparse prefill (`max_abs = 0.000000` run-to-run) |

### Axis 2: Long-context needles (`32K`, `128K`, `256K`, and `1M`)

Measured with `--max-batch 1 --no-vision` and active `MTP-3`. Both trunk attention and `MTP-3` run the native Group-32 `FP8` DSA Lightning Indexer on `VmmSlab` with `HMMA.16816` scoring (`8.51x`), deterministic ascending-index tie-breaking, and graph-safe multi-CTA 3-pass exact radix Top-K (`11+11+10` bits). Wave 10 (`5a26aa4`) sub-batches `d_sdsa_scores` to `<= 256 MiB` (`-15.75 GiB` vs uncapped `1M`) and hardens 64-bit KV and page offsets to certify full `1M` (`1,048,576`) context on GB10 with `lazy_graph_captures = 0`. At `1M`, prefix-cache hits of `99.995%` (`1,003,166 / 1,003,221`) cut TTFT to `0.373 s` (`1,919x`), and hits of `99.992%` cut TTFT to `0.407 s` (`1,758x`).

| Context length | Prefill throughput (TTFT) | Active `MTP-3` decode | Memory and graph state |
|---|---|---|---|
| `32K` (`31,800t`, Wave 10) | `5,401.2 tok/s` (`5.89 s` TTFT) | `74.40 tok/s` (`+32.4%` vs Sprint 9, `58.9%` accept) | `53.20 GiB` GPU alloc / `72.02 GiB` peak UMA, `lazy_graph_captures = 0`, exact passkey PASS |
| `128K` (`125,923t`, `--max-ctx 131072`) | `4,359.7 tok/s` (`28.88 s` TTFT, `3.99x` vs Sprint 5) | `56.53` to `70.48 tok/s` | `55.47 GiB` GPU alloc (`+0.83 GiB` `VmmSlab`), `lazy_graph_captures = 0`, exact passkey PASS |
| `256K` (`249,906t`, `--max-ctx 262144`) | `3,162.3 tok/s` (`79.03 s` TTFT) | `60.97` to `64.44 tok/s` | `58.28 GiB` GPU alloc / `69.76 GiB` peak UMA (`+42.24 GiB` headroom to `112.0 GiB` ceiling), `lazy_graph_captures = 0`, exact passkey PASS |
| `1M` (`1,002,782t`, Wave 10, `--max-ctx 1048576`) | `1,401.2 tok/s` (`715.68 s` cold); `0.373 s` (`1,919x`) at `99.995%` hit / `0.407 s` (`1,758x`) at `99.992%` hit | `53.33 tok/s` pooled (`51.13` to `57.85 tok/s`, `60.28%` accept; `87.5%` of `256K` speed at `4x` context) | `52.93` to `59.45 GiB` GPU (`+6.52 GiB` `VmmSlab` commit, `65,536` pages), `100.68 / 119.63 GiB` peak UMA (`+11.32 GiB` below `112.0 GiB` ceiling), `lazy_graph_captures = 0`, `3/3` exact needles at `10%`, `50%`, and `90%` depth |

### Axis 3: Live serving concurrency, `/tokenize`, disk KV, and Pixtral vision

Live HTTP/SSE concurrency runs `sparkles_server --arch m5 --model models/Mistral-5-Nano --max-batch 32 --max-ctx 4096 --no-vision` (`0` HTTP 5xx, `lazy_graph_captures = 0`, `cached = 0`). Batched `MTP-3` speculative serving spans `c1..c8` with the 64K NVFP4 draft `lm_head` (`-17.2%` `B=4` and `-13.4%` `B=8` draft graph wall time), a depth-invariant MLE `p_hat` depth policy, `VmmSlab`-backed GDP checkpoints, 256-bit streaming single-launch rollback with true-trunk `mtp_history` refresh, transactional EOS rollback, 0-ULP batched GDP verify, Shared-Expert Fork-Join overlap, and pre-warmed `B=1..8, K=2..4` Fork-Join CUDA Graphs. Higher concurrency (`c9..c32`) switches to batched Fork-Join decode. In Wave 10 (`f64d76e`), SM121 `T >= 5` NVFP4 `HMMA` (`3.52x` faster NVFP4 dense kernels) eliminates the `c4..c32` SIMT cliff for opt-in `R5` (`--dense-mode nvfp4`), so `R5` beats canonical `M5_DENSE_FP8` across the full `c1..c32` curve (`+4.0%` to `+13.6%` unified, `-1.29 GiB` VRAM). Model-agnostic CPU-only `POST /tokenize` (`7a2a062`) handles vLLM and OpenAI `prompt` and `messages` modes across `--arch qwen4|inkling2|m5` without acquiring the GPU scheduler lock.

| Concurrency or subsystem | Canonical `M5_DENSE_FP8` | Opt-in `R5` (`--dense-mode nvfp4`) | Notes |
|---|---|---|---|
| Live HTTP/SSE `c1` (unified `64t` uncached) | `58.96 tok/s` (`75.17` dec) | `61.29 tok/s` (`+4.0%`) | `0` HTTP 5xx, `lazy_graph_captures = 0` |
| Live HTTP/SSE `c2` (unified `64t` uncached) | `80.99 tok/s` | `92.02 tok/s` (`+13.6%`) | Batched `MTP-3` (`c1..c8` tier) |
| Live HTTP/SSE `c4` (unified `64t` uncached) | `130.90 tok/s` | `141.52 tok/s` (`+8.1%`) | Batched `MTP-3` (`-17.2%` `B=4` draft graph wall) |
| Live HTTP/SSE `c8` (unified `64t` uncached) | `191.31 tok/s` | `207.59 tok/s` (`+8.5%`) | Batched `MTP-3` (`-13.4%` `B=8` draft graph wall) |
| Live HTTP/SSE `c16` (unified `64t` uncached) | `241.00 tok/s` | `262.87 tok/s` (`+9.1%`) | Batched Fork-Join decode (`3.52x` NVFP4 dense `HMMA`) |
| Live HTTP/SSE `c32` (unified mixed / burst) | `358.50 tok/s` mixed (`432.9` to `502.1` burst) | `386.13 tok/s` mixed (`+7.7%`) / `645.25 tok/s` burst | `R5` saves `-1.29 GiB` VRAM (`77.76 GiB` vs `78.93 GiB` peak UMA) |
| CPU-only `POST /tokenize` (`qwen4`, `inkling2`, `m5`) | `{"tokens":[...],"count":N,"max_model_len":M}` | Same | Zero GPU scheduler lock; supports `prompt` and `messages` modes |
| Disk prefix cache (`--kv-disk-dir`) | `100%` restart parity (`40.4 ms` restore) | Same | Restored `1,146/1,183` cached tokens across server restart (`2.36x` faster TTFT); v2 checkpoint backward-compatible with v1 |
| Pixtral Vision `504x504` (`30`-layer ViT) | `72.9 ms` | Same | `cuBLASLt`, SM121 `HMMA.16816` `cp.async` tiled FlashAttention, persistent scratch arena |
| Pixtral Vision `1036x1036` (`5,476` patches, `25.28 TFLOP`) | `351.9 ms` (`~72 TFLOPS`) | Same | `test_m5_vision_e2e.py` ALL PASS: BF16 `56.04 GiB`, `--vision-fp8` MXFP8 `54.53 GiB` (`-1.505 GiB`) |

### Quality, stress, and five-tier QA certification

- **Build, SASS, and determinism.** `0` compiler warnings across all 3 backends, `CALL.REL = 0`, `423/423` kernels with `STACK:0 LOCAL:0`, `0` `libcuda.so` `DT_NEEDED` entries, and deterministic `T=4096` sparse prefill (`max_abs = 0.000000` run-to-run).
- **Compute Sanitizer.** `4/4` tools clean (`memcheck --leak-check full`, `initcheck`, `synccheck`, and `racecheck`): `0` errors, `0` B leaked, and `0` shared-memory hazards.
- **Vectors, host, protocol, serving, and vision gates.** Golden logprob vectors pass `4/4` (`0.00000` KLMax, `make test-vectors-m5`). `tests/test_m5_host` passes `11/11` (including Tekken v15 tool argument replay hardening and special-token isolation), `tests/test_protocol_adapters.py` passes all checks (including `POST /tokenize`), `tests/test_m5_serving.py` passes `11/11` (including transactional speculative EOS full-turn prefix cache hit and `ignore_eos=true` full-length generation), and `tests/test_m5_vision_e2e.py` passes all checks in both BF16 and `--vision-fp8` (`-1.505 GiB`).
- **Curated `hard-smoke` and full `hard-32` suites.** On `hard-smoke` ([`bench/baselines/m5_nano_hard_smoke.json`](../bench/baselines/m5_nano_hard_smoke.json)), Wave 10 zero-flag `M5_DENSE_FP8` scores `12/12` (`100.0%`, `3/3` in all four categories, `McNemar p=1.0`). On the full 32-item `hard` suite locked in [`bench/baselines/m5_nano_hard_36.json`](../bench/baselines/m5_nano_hard_36.json), canonical `M5_DENSE_FP8` scores `30/32` (`93.75%`) and opt-in `R5` (`--dense-mode nvfp4`) scores `32/32` (`100.0%`).
- **OpenCode stress gates.** `opencode_stress` `burst` (`c=8`) passes `9/9` HARD-GATE (`8/8` sessions and `unittest`, `86/86` valid tools, `0` HTTP 5xx, `0` parse errors, `0` leaks) at `16.85 tok/s` per-session decode (`+35.5%`), `58.53 tok/s` aggregate, and `8/8` Turn-2 prefix cache hits (`+38.2%` cached tokens). `opencode_stress` `256k` (`c=1`, `~216K` context) passes `1/1` session and `unittest` with `4/4` buried needles and Turn-2 arithmetic exact at `59.63 tok/s` decode (`70.55 GiB` peak UMA).

### Canonical Mistral 5 Nano CLI recipes

```bash
# Zero-flag production server (M5_DENSE_FP8, MXFP4 experts, FP8 KV + FP8 DSA on VmmSlab, batched c1..c8 MTP-3 with 64K NVFP4 draft lm_head, .svec steering, Pixtral vision)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --port 8080

# Opt-in R5 server (--dense-mode nvfp4, keep-attention MXFP8, -1.29 GiB VRAM, 52.52 tok/s AR, 93.16 tok/s MTP-3 c1, leads c1..c32)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --dense-mode nvfp4 --port 8080

# High-concurrency text server (c1..c8 batched MTP-3 and c9..c32 Fork-Join graph tiering)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --max-batch 32 --max-ctx 4096 --no-vision

# 1M (1,048,576) long-context text server with active MTP-3 and sub-batched VmmSlab FP8 DSA
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --max-batch 1 --max-ctx 1048576 --no-vision

# Disk prefix caching and MXFP8 vision (-1.505 GiB VRAM)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --kv-disk-dir /var/cache/sparkles_m5_kv --vision-fp8

# CPU-only POST /tokenize across any architecture (prompt or messages mode, no GPU scheduler lock)
curl -s http://127.0.0.1:8080/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'

# Standalone CLI benchmarks: zero-flag MTP-3, opt-in R5 NVFP4, and plain AR (--no-mtp)
./build/m5_engine --model models/Mistral-5-Nano --no-vision \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_mtp.json
./build/m5_engine --model models/Mistral-5-Nano --no-vision --dense-mode nvfp4 \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_r5.json
./build/m5_engine --model models/Mistral-5-Nano --no-vision --no-mtp \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_ar.json
```
