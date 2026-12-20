# Sparkles benchmarks on NVIDIA DGX Spark (GB10)

## 1. Measurement methodology and GB10 hardware envelope

All benchmarks ran uncontested on a single NVIDIA DGX Spark GB10 host (`sm_121a`, `48` SMs, `24 MiB` L2 cache, `119.6 GiB` unified LPDDR5X, `255` to `259 GB/s` sustained `cudaMalloc` streaming bandwidth, CUDA 13.5, cuBLASLt 13.10). See [`docs/hardware_profile.md`](hardware_profile.md) for the full microbenchmark and roofline profile.

- **Sampling default.** Measurements use deterministic greedy decoding (`temperature = 0.0`) unless a table explicitly specifies a stochastic setting (such as `T=0.7, k=20`).
- **A/B discipline.** Relative speedups come from interleaved A/B runs on the same build environment and warm GPU state.
- **Checkpoints.** Qwen4-35B-A3B numbers use `models/qwen4_recipe_b_plus_h2.q4gb10` (`21.7 GB`, `--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`). Inkling-2-Mini numbers use `models/Inkling-2-Mini` (`--kv-fp8 --dense-int8 --dspark-nvfp4`). Mistral 5 Nano numbers use `models/Mistral-5-Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `--arch m5`, canonical zero-flag default `R5` MSE-NVFP4 where `--dense-mode auto` selects `nvfp4`): native `MXFP4` routed experts with zero-VRAM in-place load-time `w2_col` transpose across trunk and MTP (`+0.000000 GiB` VRAM, `+0.052 s` load delta), ReLU² activation-sparse FC2 decode and verify (`82.19%` empirical zeros across `344M` real neuron evaluations, `T=1` split-K sparse FC2, `T=2..8` pair/singleton sparse FC2, dense col-major `c16/c32`, `SPARKLES_M5_SPARSE_FC2=0` kill switch), persistent `192`-CTA dynamic-M decode kernels (`79/96` regs, atomic work-stealing, `M_TILE=128` 2-pass Up-Proj for `T=5..8`), and Early-TMA MXFP4 prefill pairing 2-CTA TMA64 double-prefetch up-projection with TMA `SWIZZLE_128B` Latin-Square `OMMA.SF.16864` down-projection directly from `w2_col` (`ldmatrix.m8n8.x4.trans` nibble-transpose, fused acc-zero, L2 discard); on-load per-group MSE-optimal NVFP4 dense weights (`k_quantize_bf16_to_nvfp4_blocks_mse` and exact Frobenius norm compensation `k_apply_nvfp4_norm_comp`) with Wave 19.1 selective MXFP8 dense protection (`SPARKLES_M5_NVFP4_PROTECT_MASK=3` canonical default: 4 stem/tail Dense MLPs `L1, L3, L41, L43` and all 35 `gdp_out_proj` stay in `MXFP8` at `+348 MB` total while 35 `gdp_in_proj` and 35 `shared_experts` run MSE block-16 NVFP4 at `-961 MB` vs full FP8, `50.81 GiB` CLI / `52.62 GiB` serving), `k_linear_nvfp4_t1_fast`, `k_linear_nvfp4_tm_smem`, 256-bit `k_linear_nvfp4_hmma_k256`, `192`-CTA `fc1_latent`, `lm_head` `ST_EF` at `T=16`, and Stage-2 fused 0-ULP `Clamped ReLU²` in SM121 Early-TMA NVFP4 `OMMA.SF.16864` prefill running 1-term `k_m5_nvfp4_omma_tma_128t_128x128x128_1term` only for `T >= 1024` (`SPARKLES_M5_PREFILL_1TERM=2`, `SPARKLES_M5_PREFILL_1TERM_MIN_T=1024`, keeping `T < 1024` prompts on exact 2-term NVFP4/`MXFP8`, plus `L43`/`L42` tail skip `SPARKLES_M5_L43_TAIL_SKIP=1` and 0-ULP fused MoE FP32-to-BF16 `k_m5_f32_to_bf16_rmsnorm`); attention, router, DSA indexer, and MTP kept in `MXFP8` or `BF16`, with checkpoint-native `MXFP8` `lm_head` (`output.weight`) using FP32 accumulation (`--dense-mode fp8` and `--dense-mode bf16` remain opt-in fallbacks); fused `WideWrite+WideReadRMSNorm`, fused `Linear + Clamped ReLU²` decode, shared exact 2-stage Q2 greedy `lm_head` screening (`src/core/lm_head_q2.cuh`, `+0.313 GiB` VRAM, `12.7 ms` on-GPU build, `--no-lm-head-q2` / `SPARKLES_M5_LM_HEAD_Q2=0` opt-out), and shared exact `AffQ4-b64` `T > 0` (`min_p = 0.005`) Cauchy-Schwarz `lm_head` screening (`src/core/lm_head_pca32.cuh`, `433 MiB`, `12.31 ms` on-GPU build, `+0.43 GiB` engine VRAM, `SPARKLES_M5_LM_HEAD_PCA32=0` kill switch); split `196K / 65K` Q2 MTP draft head reusing resident `eng->q2_lm_head` (`-108.0 MiB` VRAM, `41 us` O(1) 32-bin histogram Top-64 exact rescore, `SPARKLES_M5_MTP_Q2_DRAFT=0` ablation override); persistent ring WY GDP prefill (`k_gdp_wy_ring_f16`, `3.56 MiB` L2 ring, fused `k_gdp_discard_l2` and `RMSNormGated`); default-on SM121 PDL (`SPARKLES_M5_PDL=0` opt-out); Group-32 `FP8` KV cache and `FP8` DSA Lightning Indexer on `VmmSlab` certified to `1M` context with exact long-context SDSA L2 pinning and discard above `72K` (`SPARKLES_M5_SDSA_L2_OPT=0`), Exact-Partitioned Union-Query `G=2` sparse SDSA auto-gated above `256K` (`SPARKLES_M5_SDSA_UNION_Q=0|1|2`), phase-disjoint 3-pass ragged super-batch attention, and per-lane range-mapped MTP VMM slabs (`5ead7fc`); hybrid `M5ConsensusSuffix` (`Tier-0/1/2`, `--no-suffix` opt-out) with adaptive deep MTP `k=4..7` (`B == 1`) and batched `c1..c8` `MTP-3`; C4 SRPT decoupled batched spec ticks with FIFO tie-break (`e57de3a`), internal exact-direct `N-1` to `N` step-1 replay on `M5StateSnapshot` gated at `start_pos >= 512` (`SPARKLES_M5_EXACT_REPLAY=0`, `SPARKLES_M5_EXACT_REPLAY_MIN_POS=512`) paired with chat `N-1` checkpointing aligned at `>= 1024` tokens (`SPARKLES_CKPT_NMINUS1_CHAT_MIN_TOKENS=1024`), 1-launch GPU snapshots (`k_m5_gdp_snapshot_copy`, `k_m5_copy_kv_page_all_layers`), parallel memoized BPE in `M5Tokenizer`, V15 tokenizer hardening (`7ecf3af`), and zero-overhead CUDA-Graph-safe `.svec` steering. Muse-Glimmer-1.5-30B numbers use Meta's official QAD ModelOpt NVFP4 checkpoint `models/Muse-Glimmer-1.5-30B-NVFP4` (`17.4 GB`) with auto-discovered sibling DFlash-2 assistant `models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`1.87 GB`), exact 2-stage Q2 greedy `lm_head`, 2-term BF16-P `HMMA.16816` FA2 + Early-TMA prefill (`--prefill-chunk 512`), `VmmSlab` KV (BF16 or optional `--kv-nvfp4`), hybrid CPU `SuffixIndex`, and 50-layer ViT-G/14 vision.
- **Historical ledgers.** Per-sprint experiment logs and superseded intermediate ablations live on `autoresearch/qwen4-gb10`, `autoresearch/inkling2-gb10`, `autoresearch/m5-nano-gb10` (Sprint 1 to Wave 19.1), and `autoresearch/glimmer-gb10`.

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

## 3. Inkling-2-Mini (Sprint 12)

Measured on `models/Inkling-2-Mini` (`30B-A3B` looped MoE, `--kv-fp8 --dense-int8 --dspark-nvfp4 --prefill-chunk 4096`) with native SM121 Early-TMA 2-term NVFP4 MoE prefill (`L0` to `L19`, default on, `SPARKLES_PREFILL_MOE=w4a16` opt-out), SM121 MXFP8 `OMMA.SF.16832` dense and `L20` to `L23` MoE prefill (`SPARKLES_INK2_DENSE_PREFILL=bf16` and `SPARKLES_PREFILL_MXFP8_MOE=bf16` opt-outs), bit-exact BF16-rounded on-the-fly `FUSE_REL` attention, Ozaki 2-term fused `MessageGate` + RMSNorm (`M >= 256`), 2D vectorized `sconv` prefill, shared exact 2-stage Q2 greedy `lm_head` (`SPARKLES_DISABLE_Q2_LM_HEAD=1` opt-out), calibrated lossless adaptive `B=1` DSpark depth (`K_ver in {2, 3, 4, 6, 8}`, `SPARKLES_INK2_ADAPTIVE_K=0` opt-out), zero-`-lcuda` CUDA VMM demand-paged Full, SWA, and DSpark Layer-1 KV, 256B-aligned `d_phase_arena`, 1-pass Top-20 GPU sampling, default-on lossless Leviathan sampled DSpark, and C4 SRPT decoupled speculative scheduling (`303037e`).

### Decode, concurrency, long context, and memory

| Gate or workload | Measured result | Notes |
|---|---|---|
| `c1` calibrated decode (`256t`, greedy + Q2 + adaptive `K_ver`) | Prose 3-prompt mean `64.73 tok/s` (`+26.48%`, peak `+49.04%` on `prose_hist`); structured 3-prompt mean `112.43 tok/s` (`+7.35%`); pure AR `K=1` `55.77 tok/s` (`+7.2%`) | `512/512` bit-exact greedy code match (`Q2` ON `75.28` vs OFF `72.73 tok/s`, `0` mismatches); `0` cross-request `K_ver` contamination on `restore_snapshot` |
| `c1` Leviathan sampled DSpark (`T=0.7, k=20, p=0.95`) | `prose_hist` `56.42 tok/s` (`+34.12%`); `code_py` `109.94 tok/s` (`+40.55%`) | Adaptive `K_ver` + 1-pass Top-20 GPU sampler (`97.9 us` at `c16`, `156.1 us` at `c32`, `12.4x` to `19.4x`) |
| Live serving concurrency (`292t` uncached + `c16`/`c32`) | `C1` `80.25`, `C2` `100.63`, `C4` `196.99`, `C8` `226.60 agg tok/s`; `c32` `959.5` greedy / `478.0` sampled mixed / `524.1` sampled code/JSON | 4-turn tool-call + `tool_result` smoke PASS (`0` HTTP 502); `lazy_graph_captures = 0`, `q2_lm_head = true`, `vmm_active = true` |
| Cold prefill and `8K` to `256K` needle gate (`chunk=4096`) | `1K` `4,229`; `8K` `5,166` (`5,068` needle / `84.9` dec, `+84.0%`); `32K` `4,541` (`4,510` / `84.3`, `+73.8%`); `128K` `2,785` / `65.1` (`+38.4%`); `256K` `2,030` / `54.8` (`+30.9%`): `12/12` PASS | Single-boot `--batch-cases` sweep (`peak RAM 44.08 GiB`, `19.63 GB` GPU); `1024t` KL vs W4A16 BF16 `kl_mean = 0.00185`, `16/16` tokens |
| Zero-`-lcuda` VMM UMA (`Full + SWA + DSpark`) | `c1 @ 1M`: `19.64 GB` GPU (`19,672 MiB` reserved, `8 MiB` idle mapped, `79.59 GiB` OS `MemAvailable`); `c32 @ 1M`: `20.38 GB` (`614.66 GiB` VA) | `0` `libcuda.so` `DT_NEEDED`, `-77.9 MiB` `d_phase_arena` (`M=1024`), `lazy_graph_captures = 0`, clean `SIGTERM rc=0` |
| Disk prefix cache (`--kv-disk-dir`) and `.svec` steering | `8.4K` prompt `1,867.3 ms` cold to `459.5 ms` warm TTFT (`4.06x`, `8,192/8,377` cached); `.svec` (`48L, H=2304`) + protocols PASS | Exact cold-restart parity, changed-fingerprint miss, corrupted `.skv` rejection, `initcheck` `0` errors spill+restore (`tests/test_inkling2_serving.py`) |
| Multimodal Vision E2E (`23`-layer ViT) | `100%` PASS (BF16 `19.64 GB` and `--vision-fp8` `19.43 GB`, `8/8` agreement, `-195.4 MiB`) | OpenAI and Anthropic endpoints, anti-collision, `640x640` chunk-split parity (`tests/test_inkling2_vision_e2e.py`) |
| Quality, vectors, and sanitizer | `hard-smoke` (`c=4`) `11/12` (`91.67%`, `98.8 agg tok/s`, `+39.9%` vs Sprint 11 `70.6`, `accept = 4.10`); `4/4` vectors PASS (`0.00000` diff/KL) | `3/3` MMLU-Pro (`155.6`), `2/3` Olympiad math (`142.5`), `3/3` LiveBench (`112.2`), `3/3` Code security (`47.3`); `624/624` and `2,184/2,184` `STACK:0 LOCAL:0`; `0` `CALL.REL`; sanitizer clean (`test_dspark_parity` 4/4 tools, `test_lm_head_q2`, `test_sm121_nvfp4_prefill`, `inkling2_engine` `2100t`+`T=0.7` `memcheck`, serving `initcheck`) |

### Canonical Inkling-2-Mini CLI recipes

```bash
# Production server with VMM FP8 KV, INT8 dense, exact Q2 lm_head, adaptive Leviathan DSpark, and 4096 prefill chunks
./build/sparkles_server --arch inkling2 --model models/Inkling-2-Mini \
  --kv-fp8 --dense-int8 --dspark-nvfp4 --prefill-chunk 4096 --kv-disk-dir /var/cache/sparkles_ink2_kv

# Opt-out toggles for NVFP4/MXFP8 prefill, Q2 greedy lm_head, adaptive K_ver, VMM KV, or Leviathan shaping
SPARKLES_PREFILL_MOE=w4a16 SPARKLES_INK2_DENSE_PREFILL=bf16 SPARKLES_DISABLE_Q2_LM_HEAD=1 \
  SPARKLES_INK2_ADAPTIVE_K=0 ./build/inkling2_engine --model models/Inkling-2-Mini \
  --kv-fp8 --dense-int8 --dspark-nvfp4 --token-ids-file prompt_ids.txt --max-tokens 16
```

---

## 4. Mistral 5 Nano (Wave 19.1 certified)

Measured on `models/Mistral-5-Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `95.2B` total and `6.7B` active parameters, `--arch m5`, Tekken V15 tokenizer, and `default_min_p = 0.005`) at Wave 19.1 (`4f9b68b` on `origin/main`, Sprint 1 to Wave 19.1), built on top of Wave 19 (`40345da`), `e57de3a` (Staggered C4 FIFO tie-break), `39bd5ae` (Wave 18 `w2_col` transpose and ReLU² sparse FC2), `5ead7fc` (multi-slot `128K` hardening), `303037e`, and `906e483` (`v2.0.0`). Nano runs 44 merged layers built from 3-stream Wide Residual, 3-Householder GDP, NoPE MQA with a 4-head DSA Lightning Indexer (`topk = 2048`), 512-expert top-10 Shortcut Latent MoE with a shared expert and Clamped Squared-ReLU, hybrid `M5ConsensusSuffix`, adaptive deep MTP `k=4..7` (`B == 1`) and batched `c1..c8` `mtp_history` MTP-3 with a split `196K / 65K` Q2 draft head, shared exact 2-stage Q2 greedy `lm_head`, shared exact `AffQ4-b64` `T > 0` `lm_head`, and 30-layer Pixtral Vision.

Wave 19.1 (`4f9b68b`) keeps the canonical zero-flag R5 MSE-NVFP4 default (`--dense-mode auto` selects `nvfp4`; `--dense-mode fp8` and `--dense-mode bf16` remain opt-in fallbacks) and lands three targeted precision and serving-overhead fixes on top of Wave 19's four tracks:

- **Selective MXFP8 dense protection (`SPARKLES_M5_NVFP4_PROTECT_MASK=3` canonical default).** Keeps the 4 stem and tail Dense MLPs (`L1, L3, L41, L43` with shipped block-32 `qscale_weight`, `+141.6 MB`) and all 35 un-normalized recurrent `gdp_out_proj` projections (`+206.4 MB`) in `MXFP8` (`+348 MB` total, recovering `80%` of the full-FP8 NLL gap). All 35 `gdp_in_proj` (`-548 MB`) and 35 `shared_experts` (`-413 MB`) stay in MSE-optimal block-16 NVFP4 (`-961 MB` vs full FP8; `50.81 GiB` CLI GPU, `52.62 GiB` serving GPU).
- **`T >= 1024` 1-term NVFP4 prefill gate (`SPARKLES_M5_PREFILL_1TERM_MIN_T=1024`).** Keeps short prompts (`T < 1024`: short fidelity, single-turn chat, concurrency, golden vectors) on exact 2-term NVFP4 or `MXFP8` while preserving 3-stage Early-TMA 1-term `OMMA.SF.16864` prefill for `4K` to `262K` chunks.
- **Short-prompt replay thresholds (`SPARKLES_CKPT_NMINUS1_CHAT_MIN_TOKENS=1024`, `SPARKLES_M5_EXACT_REPLAY_MIN_POS=512`).** Aligns chat `N-1` immediate-replay checkpointing with raw completions (`>= 1024` tokens) and gates M5 internal step-1 exact-replay capture to `start_pos >= 512`. This removes split-prefill and snapshot allocation overhead on short chat prompts (`110` to `140` tokens) while keeping `>= 1024`-token (`8K` to `262K`) raw and chat immediate replay fast (`4.44 ms` median, `4.21 ms` minimum at `32K`).

At Wave 19.1 (`4f9b68b`), exact SparkModelBench `fidelity.py` (BOS enabled, canonical zero-flag default vs strict FP8 reference `1.44870` short and `0.64560` `32K`) measures `1.45710` on short (`22,711` scored tokens, delta NLL `+0.00840`, `0.00660` below the `0.015` threshold, `lossy: null`) and `0.65245` on `32K` (`29,673` scored tokens, delta NLL `+0.00685`, `7.929 s`, `0.00815` below the `0.015` threshold), compared against the opt-in `--dense-mode fp8` reference floor of `1.45518` (`+0.00648`) short and `0.64818` (`+0.00258`) `32K`. Live RigMark serving decode (`effort=default, cap=8192`) delivers `96.85 tok/s` (`142.3 ms` median TTFT) on `prose`, `94.56 tok/s` (`148.4 ms`) on `code`, and `137.60 tok/s` (`130.6 ms`) on `structured`. Live concurrency (`C1/C2/C4/C8`, `output=256`, 3 rounds) scales from `84.61 tok/s` (`144.4 ms` median TTFT) at `C1` to `128.42` (`158.6 ms`) at `C2`, `192.50` (`177.4 ms`) at `C4`, and `283.43 tok/s` (`210.2 ms`) at `C8`. Standalone CLI prefill (`--prefill-chunk 4096 --no-mtp`, `16.17 s` load, `50.81 GiB` GPU) runs `7,804.2 tok/s` at `4K`, `8,158.2 tok/s` at `32K`, and `7,694.1 tok/s` at `128K`. Live `4x128K` simultaneous uncached unique-needle retrieval completes `512,022` tokens in `72.393 s` (`7,072.8 agg tok/s`, `4/4` exact, `0` leakage, `77.11 GiB` peak UMA, `56.00 GiB` peak GPU, `lazy_graph_captures = 0`). Live raw `32K` (`33,251` tokens) drops from `4,251.2 ms` cold (`7,822 tok/s`) to `4.44 ms` median and `4.21 ms` minimum exact `N-1` replay (`cached = 33,250`, `957x`). Canonical `hard-smoke` (`effort=high, 1536t, c=4`) scores `12/12` (`100.00%`) at `153.8 agg tok/s` (`lazy_graph_captures = 0`), `Q2` greedy (`ar_code_512`) runs `64.39` vs `55.93 tok/s` (`+15.1%`, `512/512` bit-exact), and `AffQ4-b64` `T=0.6` (`min_p=0.005`) runs `61.87` vs `55.78 tok/s` (`+10.9%`, `128/128` bit-exact).

### Axis 1: Single-user decode, fidelity, and prefill (`c1`, `--no-vision`)

Wave 19.1 (`4f9b68b`) builds on the four Wave 19 production tracks (`40345da`):

- **Selective MXFP8 protection and `T >= 1024` 1-term `OMMA.SF.16864` prefill.** Keeps the 4 Dense MLPs (`L1, L3, L41, L43`, `+141.6 MB`) and 35 `gdp_out_proj` projections (`+206.4 MB`) in `MXFP8` (`SPARKLES_M5_NVFP4_PROTECT_MASK=3`) while keeping 35 `gdp_in_proj` (`-548 MB`) and 35 `shared_experts` (`-413 MB`) in MSE block-16 NVFP4. Gates 3-stage Early-TMA 2-CTA/SM 1-term NVFP4 GEMM (`k_m5_nvfp4_omma_tma_128t_128x128x128_1term`, `SPARKLES_M5_PREFILL_1TERM=2`) to `T >= 1024` (`SPARKLES_M5_PREFILL_1TERM_MIN_T=1024`) so `T < 1024` prompts use exact 2-term NVFP4 or `MXFP8`, paired with 100% bit-exact `L43`/`L42` tail skip (`SPARKLES_M5_L43_TAIL_SKIP=1`) and 0-ULP fused MoE `fc2_norm` (`k_m5_f32_to_bf16_rmsnorm`).
- **Exact-masked long-context SDSA L2 pinning/discard and Union-Query `G=2`.** Runs 100% bit-exact long-context SDSA L2 pinning (`<= 22 MiB` budget), QMMA grid swizzle, `L2::evict_first`, and `discard.global.L2::128B` above `72K` (`SPARKLES_M5_SDSA_L2_OPT=0`), cutting `k_sdsa_select_topk` by `-39.4%` at `128K` and `-32.0%` at `256K` (total SDSA+MQA `-9.3%` at `128K` and `-14.8%` at `256K`, `0 / 3,670,016` diffs), plus Exact-Partitioned Union-Query `G=2` sparse SDSA (`k_nope_mqa_prefill_hmma_sparse_union_g2_d256`, `SPARKLES_M5_SDSA_UNION_Q=0|1|2`, auto-gated above `256K`).
- **Gated exact-direct fast replay, 1-launch GPU snapshots, and parallel memoized BPE.** Aligns chat `N-1` checkpointing to `>= 1024` tokens (`SPARKLES_CKPT_NMINUS1_CHAT_MIN_TOKENS=1024`) and gates M5 internal step-1 exact-replay capture on `M5StateSnapshot` to `start_pos >= 512` (`SPARKLES_M5_EXACT_REPLAY_MIN_POS=512`, `SPARKLES_M5_EXACT_REPLAY=0` toggle), paired with 1-launch 128-bit `k_m5_gdp_snapshot_copy` (`0.278 ms` save, `0.218 ms` restore), 1-launch 12-layer `k_m5_copy_kv_page_all_layers` (`0.006 ms`), and parallel memoized `BpeThreadPool` (`32K` BPE `0.36 ms` at `4.10x`, `128K` BPE `1.48 ms` at `4.15x`, 100% bit-exact).
- **Certified exact `AffQ4-b64` `T > 0` (`min_p = 0.005`) `lm_head` screening.** Shared header-only SM121 warp-coalesced block-64 affine 4-bit exact Cauchy-Schwarz upper-bound screener ([`src/core/lm_head_pca32.cuh`](../src/core/lm_head_pca32.cuh), `433 MiB`, `12.31 ms` on-GPU build, `SPARKLES_M5_LM_HEAD_PCA32=0` kill switch) prunes `99.98%` to `99.92%` of the `262,144` vocabulary rows with `0.00e+00` KL and certified overflow fallback across `T = 0.6` to `1.0`, cutting `lm_head + sampler` from `3.60` to `1.98 ms` (`1.82x` at `B=1`, `1.99x` at `B=8`) inside pre-warmed CUDA Graphs (`lazy_graph_captures = 0`).

| Workload | Measured result | Notes |
|---|---|---|
| Engine memory and CLI load (`--no-vision`, canonical R5 + `MASK=3`) | `50.81 GiB` CLI GPU / `52.62 GiB` serving GPU; `16.17 s` CLI load | `+348 MB` MXFP8 protection (`L1, L3, L41, L43` MLPs `+141.6 MB` and 35 `gdp_out_proj` `+206.4 MB`); `-961 MB` vs full FP8 from 35 `gdp_in_proj` (`-548 MB`) and 35 `shared_experts` (`-413 MB`); includes `433 MiB` `AffQ4-b64` and `+0.313 GiB` Q2 tables |
| Exact SparkModelBench `fidelity.py` (BOS enabled, canonical default) | Short (`22,711t`): `1.45710` (`+0.00840`); `32K` (`29,673t`): `0.65245` (`+0.00685`, `7.929 s`) | Strict FP8 reference: `1.44870` short / `0.64560` `32K`; `0.00660` (short) and `0.00815` (`32K`) below `0.015` threshold (`lossy: null`); recovers `80%` of full-FP8 NLL gap |
| Exact SparkModelBench `fidelity.py` (opt-in `--dense-mode fp8` floor) | Short: `1.45518` (`+0.00648`); `32K`: `0.64818` (`+0.00258`) | Reference floor for opt-in full MXFP8 dense mode (`53.06 GiB` engine GPU) |
| Server boot (`B=32, 4K`, `VmmSlab`, Wave 16 warm baseline) | `5.45 s` warm load / `6.61 s` ready | `MemFree >= 53 GiB` during load, `lazy_graph_captures = 0` |
| Server boot (`--max-ctx 1048576`, `1M`, `VmmSlab`, Wave 14C) | `53.01 GiB` GPU alloc | `65,536` `VmmSlab` pages, `d_sdsa_scores <= 256 MiB`, `2.87 GiB` peak server `VmRSS`, `87.27 GiB` peak UMA, `lazy_graph_captures = 0` |
| Live serving decode (RigMark workloads, `effort=default, cap=8192`) | `prose`: `96.85 tok/s` (`142.3 ms` med TTFT); `code`: `94.56 tok/s` (`148.4 ms`); `structured`: `137.60 tok/s` (`130.6 ms`) | Canonical zero-flag Wave 19.1 server (`MASK=3`, `T >= 1024` 1-term gate, `>= 1024t` chat `N-1` threshold) |
| Pure AR `c1` `T=0` (`Q2` greedy, `ar_code_512`) | `64.39` vs `55.93 tok/s` (`+15.1%`) | `Q2=1` vs `Q2=0` `512/512` bit-exact; retains `w2_col` ReLU² sparse FC2 (`T=1` FC2 Stage 1 `33.93 us/layer`) |
| Stochastic AR `c1` (`AffQ4-b64`, `T=0.6, min_p=0.005`) | `61.87` vs `55.78 tok/s` (`+10.9%`) | `128/128` bit-exact, `0.00e+00` KL; `lm_head + sampler` `3.60` to `1.98 ms` (`1.82x` at `B=1`, `1.99x` at `B=8`) inside pre-warmed CUDA Graphs |
| Parallel memoized BPE and 1-launch GPU snapshots (`M5Tokenizer`, `M5StateSnapshot`) | `32K` BPE `0.36 ms` (`4.10x`), `128K` BPE `1.48 ms` (`4.15x`); GDP snapshot `0.278 ms` save / `0.218 ms` restore; CoW page `0.006 ms` | `100%` bit-exact BPE (`BpeThreadPool`, open-addressing rank table, L2 piece cache); 1-launch 32-layer GDP copy and 12-layer CoW KV page copy |
| `4,096t` CLI prefill (`--prefill-chunk 4096 --no-mtp`) | `7,804.2 tok/s` | `16.17 s` load, `50.81 GiB` GPU; selective `MXFP8` (`L1, L3, L41, L43` MLPs + 35 `gdp_out_proj`) + 1-term NVFP4 `OMMA.SF.16864` (`T >= 1024`) + `L43`/`L42` tail skip + fused MoE `fc2_norm` |
| `32,768t` CLI prefill (`--prefill-chunk 4096 --no-mtp`) | `8,158.2 tok/s` | `32K` SparkModelBench delta NLL `+0.00685` (`0.65245` vs `0.64560` FP8 reference, `0.00815` below `0.015` threshold) |
| `131,072t` (`128K`) CLI prefill (`--prefill-chunk 4096 --no-mtp`) | `7,694.1 tok/s` | Selective `MXFP8` + 1-term NVFP4 `OMMA.SF.16864` + exact SDSA L2 pinning/discard (`> 72K`, `k_sdsa_select_topk` `-39.4%` at `128K`, `0 / 3,670,016` diffs) |

### Axis 2: Long-context needles (`32K`, `128K`, `256K`, and `1M`)

Measured with `--no-vision` and active MTP. Both trunk attention and MTP run the native Group-32 `FP8` DSA Lightning Indexer on `VmmSlab` (`k_sdsa_score_rows_fp8_d128_qmma` with uniform scale loads, monotonic BF16 scores, 3-CTA/SM exact ascending-index 2-pass `12+4`-bit radix Top-K, and L2 sub-batching). Above `72K`, exact SDSA L2 pinning (`<= 22 MiB` budget), QMMA grid swizzle, `L2::evict_first`, and `discard.global.L2::128B` (`SPARKLES_M5_SDSA_L2_OPT=0`) cut `k_sdsa_select_topk` by `-39.4%` at `128K` and `-32.0%` at `256K` (total SDSA+MQA `-9.3%` at `128K` and `-14.8%` at `256K`, `0 / 3,670,016` diffs), while Exact-Partitioned Union-Query `G=2` sparse SDSA (`k_nope_mqa_prefill_hmma_sparse_union_g2_d256`, `SPARKLES_M5_SDSA_UNION_Q=0|1|2`) auto-gates above `256K`. At Wave 19.1 (`4f9b68b`), live raw `32K` (`33,251` tokens) completes cold prefill in `4,251.2 ms` (`7,822 tok/s`) and drops to `4.44 ms` median and `4.21 ms` minimum on exact `N-1` replay (`cached = 33,250`, `957x`), while short chat prompts stay below the `1024`-token checkpoint threshold (`SPARKLES_CKPT_NMINUS1_CHAT_MIN_TOKENS=1024`) and `512`-token replay capture gate (`SPARKLES_M5_EXACT_REPLAY_MIN_POS=512`). Live `4x128K` simultaneous uncached unique-needle retrieval (`tests/test_m5_concurrent_128k.py`) finishes `512,022` tokens in `72.393 s` (`7,072.8 agg tok/s`) with `4/4` exact passkeys, `0` leakage, `56.00 GiB` peak GPU, and `77.11 GiB` peak UMA (`lazy_graph_captures = 0`, `SIGTERM rc = 0`). Wave 14C full `1M` (`1,048,576`) certification numbers remain retained below: cold `1,003,835`-token prefill runs at `3,079.8 tok/s` (`325.94 s`, `2.20x` faster than Wave 10B `715.68 s`), retrieves `3/3` exact needles at `10%`, `50%`, and `90%` depth, completes `99.997%` cache hits in `0.294 s` (`1,107x`) and `0.318 s` (`1,026x`), and sustains `52.50 tok/s` pooled (peak `58.42 tok/s`) active MTP at `2.87 GiB` peak server `VmRSS` and `87.27 GiB / 119.63 GiB` peak UMA (`+8.67 GiB` net boot-to-`1M` UMA delta).

| Context length | Prefill throughput (TTFT) | Active MTP decode | Memory and graph state |
|---|---|---|---|
| `32K` (Wave 19.1 canonical R5 + `MASK=3`, cold + exact-direct replay) | Live raw cold (`33,251t`) `7,822 tok/s` (`4,251.2 ms`); exact `N-1` replay (`cached = 33,250`) `4.44 ms` median (`4.21 ms` min, `957x`); CLI `32,768t` `8,158.2 tok/s` | `32K` SparkModelBench `fidelity.py` `0.65245` (`+0.00685` vs `0.64560` FP8 ref, `7.929 s`) | `52.62 GiB` serving GPU (`50.81 GiB` CLI GPU), `lazy_graph_captures = 0`, `SIGTERM rc = 0` |
| `128K` (`--max-ctx 131072`) and live `4x128K` (Wave 19.1) | CLI `131,072t` `7,694.1 tok/s`; live `4x128K` simultaneous uncached unique-needle retrieval (`512,022t`, `tests/test_m5_concurrent_128k.py`) `7,072.8 agg tok/s` (`72.393 s`) | `4/4` exact passkeys (`0` leakage) on `4x128K`; `56.53` to `70.48 tok/s` single-slot live needle | `4x128K`: `56.00 GiB` peak GPU, `77.11 GiB` peak UMA, `lazy_graph_captures = 0`, `SIGTERM rc = 0`; SDSA Top-K `-39.4%` and SDSA+MQA `-9.3%` at `128K` |
| `256K` (`249,906t`, `--max-ctx 262144`) | `3,162.3 tok/s` (`79.03 s` TTFT, pre-W19 baseline); SDSA L2 opt cuts Top-K by `-32.0%` and total SDSA+MQA by `-14.8%` (`0 / 3,670,016` diffs); Union-Query `G=2` auto-gates above `256K` | `60.97` to `64.44 tok/s` | `58.28 GiB` GPU alloc / `69.76 GiB` peak UMA (`+42.24 GiB` headroom to `112.0 GiB` ceiling), `lazy_graph_captures = 0`, exact passkey PASS |
| `1M` (`1,048,576t`, `1,003,835t` prompt, Wave 14C retained) | `3,079.8 tok/s` (`325.94 s` cold, `2.20x` faster vs Wave 10B `715.68 s`); `99.997%` cache hits `0.294 s` (`1,107x`) and `0.318 s` (`1,026x`) TTFT | `52.50 tok/s` pooled (peak `58.42 tok/s`, `54.12%` accept) | `53.01` to `59.64 GiB` GPU (`+6.63 GiB` `VmmSlab`, `65,536` pages), peak server `VmRSS` `2.87 GiB` (`6.34x` smaller / `-15.34 GiB` vs Wave 10B `18.21 GiB`), peak UMA `87.27 / 119.63 GiB` (`+24.73 GiB` below `112.0 GiB` ceiling, `+8.67 GiB` net boot-to-`1M` UMA delta), `lazy_graph_captures = 0`, `3/3` exact needles at `10%`, `50%`, and `90%` depth |

### Axis 3: Live serving concurrency, `/tokenize`, disk KV, and Pixtral vision

Live HTTP/SSE concurrency runs zero-flag canonical R5 MSE-NVFP4 with selective MXFP8 dense protection (`sparkles_server --arch m5 --model models/Mistral-5-Nano --max-batch 32 --max-ctx 4096 --no-vision`, `0` HTTP 5xx, `lazy_graph_captures = 0`, `SIGTERM rc = 0`). Single-stream `B == 1` pairs `Tier-0/1` hybrid `M5ConsensusSuffix` with adaptive deep MTP `k=4..7` (`width <= 8`, `--mtp-depth <0..7>`, default `7` adaptive), ReLU² activation-sparse FC2 on `w2_col`, the split `196K / 65K` Q2 MTP draft head, exact 2-stage Q2 greedy `lm_head`, and exact `AffQ4-b64` `T > 0` `lm_head` over pre-warmed `K in {2, 3, 4, 6, 8}` graphs and demand-paged `VmmSlab` deep GDP checkpoints. Batched `c2..c8` serving clamps MTP depth `<= 3` (`B=1..8, K=2..4` Fork-Join CUDA Graphs) alongside `T=2..8` pair/singleton sparse FC2, `Tier-2` batched all-hit suffix bypass, SM121 PDL, C4 SRPT decoupled batched speculation ticks with FIFO tie-break (`e57de3a`), fused `WideWrite+WideReadRMSNorm`, fused `Linear + Clamped ReLU²`, transactional EOS rollback, `T=2..8` 2-CTA register-resident GDP verify, and Shared-Expert Fork-Join overlap. Higher concurrency (`c9..c32`) switches to batched Fork-Join decode using the dense column-major `c16/c32` path on `w2_col` and the shared exact Q2 greedy and `AffQ4-b64` `T > 0` `lm_head` screeners.

On Wave 19.1 (`4f9b68b`), aligning chat `N-1` checkpointing to `>= 1024` tokens (`SPARKLES_CKPT_NMINUS1_CHAT_MIN_TOKENS=1024`) and gating M5 internal replay capture to `start_pos >= 512` (`SPARKLES_M5_EXACT_REPLAY_MIN_POS=512`) removes short-prompt split-prefill and snapshot overhead on single-turn chat and concurrency workloads. Live RigMark decode (`effort=default, cap=8192`) delivers `96.85 tok/s` (`142.3 ms` median TTFT) on `prose`, `94.56 tok/s` (`148.4 ms`) on `code`, and `137.60 tok/s` (`130.6 ms`) on `structured`. Live concurrency (`C1/C2/C4/C8`, `output=256`, 3 rounds) reaches `84.61 tok/s` (`144.4 ms` median TTFT) at `C1`, `128.42 tok/s` (`158.6 ms`) at `C2`, `192.50 tok/s` (`177.4 ms`) at `C4`, and `283.43 tok/s` (`210.2 ms`) at `C8`. Wave 19 `64t` warm `c32` (`960.1 agg tok/s`) and Staggered C4 SRPT (`worst_gap = 0.185 s`, `max_ttft = 0.002 s`, `wall = 6.297 s`, `163.26 agg tok/s`) remain retained, and opt-in `--dense-mode fp8` stays verified (`53.06 GiB` engine GPU). Model-agnostic CPU-only `POST /tokenize` (`7a2a062`) handles vLLM and OpenAI `prompt` and `messages` modes across `--arch qwen4|inkling2|m5` without acquiring the GPU scheduler lock.

| Concurrency or subsystem | Wave 19.1 canonical R5 + `MASK=3` (`--dense-mode auto`) | Notes |
|---|---|---|
| Live HTTP/SSE RigMark decode (`effort=default, cap=8192`) | `prose`: `96.85 tok/s` (`142.3 ms`); `code`: `94.56 tok/s` (`148.4 ms`); `structured`: `137.60 tok/s` (`130.6 ms`) | Median TTFT shown; `52.62 GiB` serving GPU, `0` HTTP 5xx, `lazy_graph_captures = 0`, `SIGTERM rc = 0` |
| Live HTTP/SSE `C1/C2/C4/C8` (`output=256`, 3 rounds) | `C1`: `84.61` (`144.4 ms`), `C2`: `128.42` (`158.6 ms`), `C4`: `192.50` (`177.4 ms`), `C8`: `283.43 tok/s` (`210.2 ms`) | Median TTFT shown; `>= 1024t` chat `N-1` threshold + `start_pos >= 512` replay gate + `M5ConsensusSuffix` + MTP (`c1` `k=4..7`, `c2..c8` `MTP-3`) |
| Live HTTP/SSE `64t` warm `c32` (Wave 19 retained) | `960.1 agg tok/s` | `84.1 GiB` UMA, `lazy_graph_captures = 0`, `SIGTERM rc = 0`, dense col-major `c16/c32` `w2_col` MoE + `k_linear_nvfp4_hmma_k256` |
| Staggered C4 SRPT (`e57de3a` FIFO tie-break, Wave 19 retained) | `worst_gap = 0.185 s`, `max_ttft = 0.002 s`, `wall = 6.297 s`, `163.26 agg tok/s` | Decoupled batched spec tick with FIFO tie-break |
| CPU-only `POST /tokenize` (`qwen4`, `inkling2`, `m5`) | `{"tokens":[...],"count":N,"max_model_len":M}` | Zero GPU scheduler lock; supports `prompt` and `messages` modes |
| Disk prefix cache (`--kv-disk-dir`) | `100%` restart parity (`40.4 ms` restore) | Restored `1,146/1,183` cached tokens across server restart (`2.36x` faster TTFT); v2 checkpoint backward-compatible with v1 |
| Pixtral Vision `504x504` (`30`-layer ViT) | `72.9 ms` | `cuBLASLt`, SM121 `HMMA.16816` `cp.async` tiled FlashAttention, persistent scratch arena |
| Pixtral Vision `1036x1036` (`5,476` patches, `25.28 TFLOP`) | `351.9 ms` (`~72 TFLOPS`) | `test_m5_vision_e2e.py` ALL PASS: BF16 `54.94 GiB` total (`3.110 GiB` ViT), `--vision-fp8` `53.44 GiB` total (`1.605 GiB` ViT, `-1.505 GiB`) |

### Quality, stress, and five-tier QA certification

- **Build, SASS, and determinism.** Clean 4-backend rebuild (`Qwen4 + Inkling2 + M5 + Glimmer`) at `4f9b68b` passes with `0` compiler warnings, `0` `-lcuda` (`libcuda.so` `DT_NEEDED`), `702/702` (`100%`) SM121 SASS kernels at `STACK:0 LOCAL:0`, and `CALL.REL == 0`. `make test-cpu` passes all checks (including `test_docs_hygiene.py`, `test_m5_host` `14/14`, and `test_protocol_adapters.py`), `test_serving_engine` passes `32/32`, `512/512` `Q2=1` vs `Q2=0` greedy code AR tokens match bit-exact (`64.39` vs `55.93 tok/s`, `+15.1%`), and `AffQ4-b64` `T=0.6, min_p=0.005` AR matches `128/128` bit-exact (`61.87` vs `55.78 tok/s`, `+10.9%`, `0.00e+00` KL).
- **Compute Sanitizer.** `4/4` tools clean (`memcheck`, `initcheck`, `racecheck`, and `synccheck`): `0` errors, `0 B` leaked, and `0` shared-memory hazards.
- **Vectors, SparkModelBench fidelity, host, protocol, serving, `4x128K`, and vision gates.** Refreshed canonical golden logprob vectors (`tests/test_logprob_vectors.py --verify --arch m5`) pass `4/4` (`32/32=`, `0.00000` KLMax / ChosenMax / TopKMax). Exact SparkModelBench `fidelity.py` (BOS enabled, canonical zero-flag default vs strict FP8 reference `1.44870` short / `0.64560` `32K`) measures `1.45710` (`+0.00840`, `22,711t`, `lossy: null`) on short and `0.65245` (`+0.00685`, `29,673t`, `7.929 s`) on `32K`, both well below the `0.015` threshold (opt-in `--dense-mode fp8` reference floor: `1.45518` / `+0.00648` short and `0.64818` / `+0.00258` `32K`). `tests/test_m5_host` passes `14/14`, `test_serving_engine` passes `32/32`, `tests/test_protocol_adapters.py` passes all checks (including `POST /tokenize`), `tests/test_m5_serving.py` passes `11/11`, `tests/test_m5_concurrent_128k.py` passes live `4x128K` simultaneous retrieval (`512,022t` in `72.393 s`, `7,072.8 agg tok/s`, `4/4` exact, `0` leakage, `56.00 GiB` peak GPU, `77.11 GiB` peak UMA, `lazy_graph_captures = 0`, `SIGTERM rc = 0`), and `tests/test_m5_vision_e2e.py` passes in both BF16 (`54.94 GiB` total) and `--vision-fp8` (`53.44 GiB` total, `-1.505 GiB`).
- **Curated `hard-smoke` and full `hard-32` suites.** On Wave 19.1 (`4f9b68b`) canonical zero-flag `hard-smoke` (`12` items, `effort=high, max_tokens=1536, c=4`, [`bench/baselines/m5_nano_hard_smoke.json`](../bench/baselines/m5_nano_hard_smoke.json)), R5 MSE-NVFP4 + `MASK=3` scores `12/12` (`100.00%`) at `153.8 agg tok/s` (`lazy_graph_captures = 0`). Full `hard-32` (`32/32`, Wave 14C, locked in [`bench/baselines/m5_nano_hard_36.json`](../bench/baselines/m5_nano_hard_36.json)) remains certified.
- **OpenCode stress gates.** `opencode_stress` `burst` (`c=8`) passes `9/9` HARD-GATE (`8/8` sessions and `unittest`, `86/86` valid tools, `0` HTTP 5xx, `0` parse errors, `0` leaks) at `16.85 tok/s` per-session decode (`+35.5%`), `58.53 tok/s` aggregate, and `8/8` Turn-2 prefix cache hits (`+38.2%` cached tokens). `opencode_stress` `256k` (`c=1`, `~216K` context) passes `1/1` session and `unittest` with `4/4` buried needles and Turn-2 arithmetic exact at `59.63 tok/s` decode (`70.55 GiB` peak UMA).

### Canonical Mistral 5 Nano CLI recipes

```bash
# Zero-flag production server (canonical R5 MSE-NVFP4 via --dense-mode auto + selective MXFP8 protection SPARKLES_M5_NVFP4_PROTECT_MASK=3, T>=1024 1-term OMMA.SF.16864 prefill + L43/L42 tail skip + 0-ULP fused MoE fc2_norm, zero-VRAM w2_col transpose + ReLU2 sparse FC2, exact SDSA L2 pin/discard >72K + Union-Query G=2 >256K, >=1024t chat N-1 and start_pos>=512 exact replay + 1-launch GPU snapshots + parallel memoized BPE, exact 2-stage Q2 greedy and exact AffQ4-b64 T>0 lm_head, split 196K/65K Q2 MTP draft head, hybrid M5ConsensusSuffix + adaptive MTP-7 and c1..c8 batched MTP-3, SM121 PDL ON, FP8 KV + FP8 DSA on VmmSlab, .svec steering, Pixtral vision)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --port 8080

# Opt-in MXFP8 or BF16 dense fallback (retains native MXFP4 experts and exact Q2 greedy lm_head)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --dense-mode fp8 --port 8080

# Opt-out toggles for Wave 19.1 and prior subsystems (selective MXFP8 mask, 1-term prefill & min-T gate, L43 tail skip, SDSA L2/Union-Q, replay thresholds & exact replay, AffQ4 T>0 lm_head, ReLU2 sparse FC2, PDL, MTP Q2 draft, suffix, Q2 greedy lm_head)
SPARKLES_M5_NVFP4_PROTECT_MASK=0 SPARKLES_M5_PREFILL_1TERM=0 SPARKLES_M5_PREFILL_1TERM_MIN_T=64 \
  SPARKLES_M5_L43_TAIL_SKIP=0 SPARKLES_M5_SDSA_L2_OPT=0 SPARKLES_M5_SDSA_UNION_Q=0 \
  SPARKLES_CKPT_NMINUS1_CHAT_MIN_TOKENS=64 SPARKLES_M5_EXACT_REPLAY_MIN_POS=0 \
  SPARKLES_M5_EXACT_REPLAY=0 SPARKLES_M5_LM_HEAD_PCA32=0 SPARKLES_M5_SPARSE_FC2=0 \
  SPARKLES_M5_PDL=0 SPARKLES_M5_MTP_Q2_DRAFT=0 \
  ./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --mtp-depth 3 --no-suffix --no-lm-head-q2 --port 8080

# High-concurrency text server (c1..c8 batched MTP + Tier-2 suffix and c9..c32 Fork-Join graph tiering)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --max-batch 32 --max-ctx 4096 --no-vision

# 1M (1,048,576) long-context text server with active MTP, CoW 4096-token checkpoints, and sub-batched VmmSlab FP8 DSA
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --max-batch 1 --max-ctx 1048576 --no-vision

# Disk prefix caching and MXFP8 vision (-1.505 GiB VRAM; 53.44 GiB total)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --kv-disk-dir /var/cache/sparkles_m5_kv --vision-fp8

# CPU-only POST /tokenize across any architecture (prompt or messages mode, no GPU scheduler lock)
curl -s http://127.0.0.1:8080/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'

# Standalone CLI benchmarks: zero-flag canonical R5 adaptive MTP-7 + hybrid suffix, opt-in FP8 dense, and plain AR (--no-mtp)
./build/m5_engine --model models/Mistral-5-Nano --no-vision \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_mtp.json
./build/m5_engine --model models/Mistral-5-Nano --no-vision --dense-mode fp8 \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_fp8.json
./build/m5_engine --model models/Mistral-5-Nano --no-vision --no-mtp \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_ar.json
```

---

## 5. Muse-Glimmer-1.5-30B (`v3.0.0`)

Measured on `models/Muse-Glimmer-1.5-30B-NVFP4` (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, `29.78B` total parameters = `27.85B` 52-layer dense text trunk + `1.92B` 50-layer ViT-G/14, `26.51B` active parameters/token = `14.91 GB` active NVFP4 weights, `17.03 tok/s` raw GB10 LPDDR5X AR bandwidth roof) with auto-discovered `models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`1.87 GB` 5-layer NVFP4 DFlash-2, `block_size = 16`, `K <= 15`), exact 2-stage Q2 greedy `lm_head`, pre-warmed decode (`B = 1..8`) and greedy verify (`W <= 16`) CUDA Graphs, 2Nx2K `HMMA.16816` `M <= 16` W4A16 verify GEMMs, 2-term BF16-P `HMMA.16816` FA2 prefill (`D = 128` Full BF16, Full `--kv-nvfp4`, and SWA-2048), SM121 2-term NVFP4 Early-TMA prefill (`--prefill-chunk 512`), hybrid CPU `SuffixIndex`, and C4 SRPT decoupled batched speculation (`303037e`).

### Single-user decode, prefill sweep, concurrency, and serving gates

| Gate or workload | Measured result | Notes |
|---|---|---|
| Pure AR `c1` (`--no-dflash2 --no-vision`) | `14.87 tok/s` (`87.3%` GB10 SOL) | `15.56 GiB` GPU, `512/512` bit-exact `no_lm_head_q2: true` vs `false` (`0` Q2 fallbacks) |
| `c1` DFlash-2 + `SuffixIndex` (`--no-vision`, greedy) | `38.5` factual, `48.7` code, `83.2` math, `84.6` JSON (`63.8 tok/s` 4-prompt mean = `4.32x` AR) | `17.48 GiB` GPU, `5.47 s` cold load, pre-warmed `verify_q2[W<=16]` CUDA Graph, `0` Q2 fallbacks, `lazy_graph_captures = 0` |
| Prefill sweep (`--prefill-chunk 512`, BF16 KV, `16.02 GiB`) | `512`: `2,601.9`; `2K`: `2,526.7` (`1.70x` vs SIMT); `4K`: `2,457.3` (`2.10x`); `8K`: `2,372.0`; `32K`: `2,001.4 tok/s` | 2-term BF16-P `HMMA.16816` FA2 + Early-TMA NVFP4 (`33.7 W / 63 C`), `548 MiB` VMM KV at `32K` |
| Prefill sweep (`--prefill-chunk 512`, `--kv-nvfp4`, `15.69 GiB`) | `512`: `2,460.0`; `2K`: `2,321.5`; `4K`: `2,237.2`; `8K`: `2,151.3`; `32K`: `1,805.0 tok/s` | `208 MiB` VMM KV at `32K` (`2.63x` smaller KV than BF16), `0` token drift on `32K` needle |
| Live serving concurrency (`~380t` uncached, `128` out, `--kv-nvfp4`) | `C1` `44.0`, `C2` `51.0`, `C4` `69.1`, `C8` `82.7`, `C16` `98.6 agg tok/s` | DFlash-2 + Suffix ON, `0` HTTP 5xx, `lazy_graph_captures = 0`, `SIGTERM rc = 0` |
| `32K` needle and `--kv-disk-dir` `8.4K` cold restart | `32K` (`32,683t`, `--kv-nvfp4`): exact `ZQ7-4918-KX` in `18.87 s`; `8.4K` disk KV (`8,438t`): `5.663 s` cold to `2.114 s` warm (`2.68x`, `210.3 ms` restore, exact match) | `6` `.skv` files (`1.03 GiB`), `kv_disk_hits = 1`, `lazy_graph_captures = 0` |
| Serving E2E, ATEM tools, and ViT-G/14 Vision E2E | `9/9` `test_glimmer_serving.py` PASS (4-turn chained `<atem:function_calls>` + `tool_result`, `0` HTTP 502; prefix cache `661.8 ms -> 106.1 ms`); `test_glimmer_vision_e2e.py` ALL PASS (`1.65 GiB` mixed NVFP4/MXFP8 ViT-G/14) | PNG/JPEG colors, non-square checkerboard, 4-window `560x560`, OCR `"42"`, prefix-cache collision safety, text-only non-regression |
| Quality, vectors, and Compute Sanitizer | `hard-smoke` (`12` items, `c = 4`, `--kv-nvfp4`): `12/12` (`100.00%`, `56.0 agg tok/s`, DFlash-2 `6.14 a/r`, `McNemar p = 1.0000`); `4/4` golden vectors PASS (`0.00000` diff/KL) | `3/3` MMLU-Pro (`58.8`), `3/3` Olympiad math (`67.1`), `3/3` LiveBench (`51.8`), `3/3` Code security (`40.2`); `STACK:0 LOCAL:0`, `CALL.REL == 0`, `0` `libcuda.so`; synthetic FA2 `4/4` sanitizer tools + real-30B `memcheck` (`0` errors) and filtered FA2 `racecheck` (`0` hazards) |

### Canonical Muse-Glimmer-1.5-30B CLI recipes

```bash
# Zero-flag production server (NVFP4, auto-discovered DFlash-2 + SuffixIndex, Q2 greedy lm_head, 2-term FA2 + Early-TMA, ViT-G/14, prefill_chunk capped at 512)
./build/sparkles_server --arch glimmer --model models/Muse-Glimmer-1.5-30B-NVFP4 --port 8080

# Long-context text server with QAD unit-scale NVFP4 KV (2.63x smaller KV) and persistent disk prefix cache
./build/sparkles_server --arch glimmer --model models/Muse-Glimmer-1.5-30B-NVFP4 \
  --no-vision --kv-nvfp4 --kv-disk-dir /var/cache/sparkles_glimmer_kv --max-ctx 32768 --port 8080

# Standalone single-boot batch benchmark (loads weights once via core/batch_cases.h)
./build/glimmer_engine --model models/Muse-Glimmer-1.5-30B-NVFP4 --no-vision \
  --batch-cases manifest.json
```
