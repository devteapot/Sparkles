# Sparkles benchmarks on NVIDIA DGX Spark (GB10)

## 1. Measurement methodology and GB10 hardware envelope

All benchmarks ran uncontested on a single NVIDIA DGX Spark GB10 host (`sm_121a`, `48` SMs, `24 MiB` L2 cache, `119.6 GiB` unified LPDDR5X, `255` to `259 GB/s` sustained `cudaMalloc` streaming bandwidth, CUDA 13.5, cuBLASLt 13.10). See [`docs/hardware_profile.md`](hardware_profile.md) for the full microbenchmark and roofline profile.

- **Sampling default.** Measurements use deterministic greedy decoding (`temperature = 0.0`) unless a table explicitly specifies a stochastic setting (such as `T=0.7, k=20`).
- **A/B discipline.** Relative speedups come from interleaved A/B runs on the same build environment and warm GPU state.
- **Checkpoints.** Qwen4-35B-A3B numbers use `models/qwen4_recipe_b_plus_h2.q4gb10` (`21.7 GB`, `--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`). Inkling-2-Mini numbers use `models/Inkling-2-Mini` (`--kv-fp8 --dense-int8 --dspark-nvfp4`). Mistral 5 Nano numbers use `models/Mistral-5-Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `--arch m5`, zero-flag default `M5_DENSE_FP8`: native zero-copy `MXFP4` routed experts with register-lean `79/96`-register persistent `192`-CTA dynamic-M decode kernels, dynamic atomic work-stealing, `M_TILE=128` 2-pass Up-Proj for `T=5..8`, and Early-TMA MXFP4 prefill with fused MoE acc-zero, 2-CTA TMA64 double-prefetch, and L2 discard; native `qscale_weight` `MXFP8` dense projections with Stage-2 fused 0-ULP `Clamped ReLU²` and zero-barrier last-CTA `d_x_e4m3` L2 discard in TMA prefill, skinny-M BF16 TMA `BK=64`, fused `WideWrite+WideReadRMSNorm`, fused `Linear + Clamped ReLU²` decode, shared exact 2-stage Q2 greedy `lm_head` (`src/core/lm_head_q2.cuh`, `+0.313 GiB` VRAM, `12.7 ms` on-GPU build, gated by `can_use_q2_greedy_screen(...)` with per-token `fallback_flags` exact rescoring and `--no-lm-head-q2` / `SPARKLES_M5_LM_HEAD_Q2=0` opt-out), single-kernel persistent ring WY GDP prefill (`k_gdp_wy_ring_f16`, `3.56 MiB` L2-resident ring, FP32 ring-decay, `L2::evict_last` pinning, relaxed-spin plus single-acquire sync, and fused `k_gdp_discard_l2` cutting `36` launches/chunk) with fused exact FP32 `RMSNormGated`, default-on SM121 PDL across Core, MoE, GDP (`B <= 4`), Attention, Prefill, and all MTP draft graphs (`ACQBULK=63 / PREEXIT=67`, `SPARKLES_M5_PDL=0` to opt out), Group-32 `FP8` KV cache, direct `cp.async.cg.16` raw E4M3 K/V MQA FlashAttention-2 prefill (`2-CTA/SM` sparse, `3-CTA/SM` `LDG.256` for `ctx > 49,152`, `BQ=8` `512t` dense), and native Group-32 `FP8` DSA Lightning Indexer on `VmmSlab` with SM121 `FP8 x FP8` `QMMA.16832` uniform-scale scoring, monotonic BF16 scores with 3-CTA/SM exact ascending-index 2-pass `12+4`-bit radix Top-K, and L2 sub-batching certified up to `1M` context, hybrid `M5ConsensusSuffix` (`Tier-0/1/2`, decoupled per-slot EMAs and cooldowns, `--no-suffix` / `SPARKLES_M5_NO_SUFFIX=1` opt-out) paired with adaptive deep MTP `k=4..7` (`width <= 8`, `--mtp-depth <0..7>`, default `7` adaptive for `B == 1`, strictly clamped `<= 3` for `B >= 2`) and batched `c1..c8` full-prompt `mtp_history` `MTP-3` with NVFP4 draft `lm_head` and body, CoW 4096-token host checkpoints, deterministic ascending-index MTP SDSA ties, demand-paged `VmmSlab` deep GDP checkpoints, `T=2..8` 2-CTA register-resident GDP verify, Split-K MQA, pre-warmed `K in {2, 3, 4, 6, 8}` (`B == 1`) and `B=1..8, K=2..4` Fork-Join CUDA Graphs, and zero-overhead CUDA-Graph-safe `.svec` activation steering; opt-in `R5` adds `--dense-mode nvfp4` with keep-attention `MXFP8`, Stage-2 fused 0-ULP `Clamped ReLU²` in native SM121 2-term NVFP4 `OMMA.SF.16864` Early-TMA prefill, dedicated `k_linear_nvfp4_t1_fast`, `k_linear_nvfp4_tm_smem`, 256-bit `k_linear_nvfp4_hmma_k256`, `192`-CTA `fc1_latent`, and `lm_head` `ST_EF` at `T=16`).
- **Historical ledgers.** Per-sprint experiment logs and superseded intermediate ablations live on `autoresearch/qwen4-gb10`, `autoresearch/inkling2-gb10`, and `autoresearch/m5-nano-gb10` (Sprint 1 to Wave 16).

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

## 4. Mistral 5 Nano (Wave 16 certified)

Measured on `models/Mistral-5-Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `95.2B` total and `6.7B` active parameters, `--arch m5`, Tekken V15 tokenizer, and `default_min_p = 0.005`) at Wave 16 (`94b0aa8` on `origin/main`, ledger `113da3d`, Sprint 1 to Wave 16). Nano executes 44 merged layers built from 3-stream Wide Residual, 3-Householder GDP, NoPE MQA with a 4-head DSA Lightning Indexer (`topk = 2048`), 512-expert top-10 Shortcut Latent MoE with a shared expert and Clamped Squared-ReLU, hybrid `M5ConsensusSuffix` plus adaptive deep MTP `k=4..7` (`B == 1`) and batched `c1..c8` `mtp_history` MTP-3, shared exact 2-stage Q2 greedy `lm_head`, and 30-layer Pixtral Vision.

The zero-flag default server (`M5_DENSE_FP8`, `./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --port 8080`) keeps routed experts in native zero-copy `MXFP4` (`46.22 GiB`), loads dense projections as native `qscale_weight` `MXFP8`, evicts host page cache during load (`POSIX_FADV_DONTNEED` and close-time `MADV_DONTNEED`; `MemFree >= 53 GiB` and `Inactive(file) <= 0.86 GiB` with zero `NV_ERR_NO_MEMORY`), and runs Group-32 `FP8` KV cache (`dsa.fp8_kv_cache`) and the native Group-32 `FP8` DSA Lightning Indexer on zero-`-lcuda` `VmmSlab` demand-paged memory certified up to `1M` (`1,048,576`) context tokens. Wave 16 (`b44eb06`, `94b0aa8`) adds hybrid `M5ConsensusSuffix` across three tiers (`Tier-0` `B == 1` roofline bypass skipping the `2.6` to `6.0 ms` MTP draft graph with strict true-trunk `h_final` MTP KV contiguity, `Tier-1` `MTP-3` plus unanimous suffix tail extension to `kd=5` or `kd=7`, and `Tier-2` `B=2..8` batched all-hit bypass) and wires the shared exact 2-stage Q2 greedy `lm_head` ([`src/core/lm_head_q2.cuh`](../src/core/lm_head_q2.cuh), `0416fff`, `+0.313 GiB` VRAM, `12.7 ms` on-GPU build) into greedy `c1` AR, greedy batched `c2..c32` decode, and greedy MTP verify inside pre-warmed CUDA Graphs (`lazy_graph_captures = 0`, `0 / 71,522 = 0.0000%` real-model fallbacks across Tiers 3 and 4, `0.0000` NLL loss).

At Wave 16, canonical `M5_DENSE_FP8` (`55.12 GiB` GPU, `77.96 GiB` peak UMA) remains the zero-flag `0.00000` KLMax default at `45.87 tok/s` pure AR `c1` (`+10.60%` vs Wave 15), `132.14 tok/s` `code_raw` (`+21.48%`) / `88.44` `json_clean` (`+8.16%`) / `83.18` `math_short` (`+7.62%`) / `71.56` `prose_greedy` (`+4.28%`) adaptive MTP-7 + hybrid suffix, `7,876.6 tok/s` `4,096t` prefill (peak `7,925.8`, zero prefill regression; Wave 15 certified `32K` `7,654.0` and `128K` `6,883.9` retained), `6,861.6 tok/s` live unified `32K` cold server prefill (`+2.25%` vs Wave 15), and live serving `c32` `517.17 tok/s` (`16.16`/stream on `256t` uncached code) / `565.01 tok/s` `64t` warm `c32` (`520.39` `--no-mtp`). Opt-in `R5` (`--dense-mode nvfp4`, `53.83 GiB` GPU, `-1.29 GiB` live serving GPU memory vs FP8, `76.52 GiB` peak UMA, keep-attention `MXFP8`, zero-copy `MXFP4` experts untouched) reaches `62.43 tok/s` pure AR `c1` (`+14.91%`, `code_raw` AR `61.54` `+15.34%`), `145.07 tok/s` `code_raw` (`+20.05%`) / `104.79` `math_short` (`+8.79%`) / `94.45` `json_clean` (`+8.99%`) / `89.72` `prose_greedy` (`+4.80%`) adaptive MTP-7 + hybrid suffix, `8,065.2 tok/s` `4,096t` prefill (peak `8,104.1`; Wave 15 certified `32K` `7,856.6` and `128K` `7,055.3` retained), and live serving `c32` `574.97 tok/s` (`17.97`/stream on `256t` uncached code) / `564.78 tok/s` `64t` warm `c32` (`542.97` `--no-mtp`). Both canonical FP8 (`97.8 agg tok/s`, `+12.8%` vs Wave 15) and opt-in `R5` (`123.9 agg tok/s`, `+4.0%` vs Wave 15) score `12/12` (`100.00%`) on Wave 16 paired `hard-smoke` (`c=4`), while Wave 14C full `hard-32` (`c=4`) holds `32/32` (`100.00%`) on both FP8 (`78.86 agg tok/s`) and `R5` (`106.52 agg tok/s`, `+35.1%`).

### Axis 1: Single-user decode and prefill (`c1`, `--no-vision`)

Wave 16 production commits on `origin/main` (`318a697..94b0aa8`):

- **Wave 16B (`b44eb06`), hybrid `M5ConsensusSuffix` and adaptive MTP-7.** Adds `Tier-0` (`B == 1`) roofline consensus-suffix bypass skipping the `2.6` to `6.0 ms` MTP draft graph with strict true-trunk `h_final` MTP KV contiguity, `Tier-1` hybrid `MTP-3` plus unanimous suffix tail extension to `kd=5` or `kd=7` inside pre-warmed verify graphs, `Tier-2` `B=2..8` batched all-hit bypass, decoupled per-slot EMAs and cooldowns, and clean disable via `--no-suffix` or `SPARKLES_M5_NO_SUFFIX=1` (`m5_engine_internal.h`, `m5_mtp.cu`, `m5_engine.cu`).
- **Wave 16C (`94b0aa8`, shared header `0416fff`), shared exact 2-stage Q2 greedy `lm_head`.** Wires [`src/core/lm_head_q2.cuh`](../src/core/lm_head_q2.cuh) (`+0.313 GiB` VRAM, `12.7 ms` on-GPU build) into M5 greedy `c1` AR, greedy batched `c2..c32` decode, and greedy MTP verify (`B=1, K=2..8` and `B=2..8, K=2..4`) inside pre-warmed CUDA Graphs (`lazy_graph_captures = 0`). `can_use_q2_greedy_screen(...)` gates execution and bypasses on `temperature > 0`, `logprobs`, `echo`, logit bias, penalties, or `--no-lm-head-q2` (`SPARKLES_M5_LM_HEAD_Q2=0`), while per-token `fallback_flags` trigger exact rescoring (`0 / 71,522 = 0.0000%` real-model fallbacks across Tiers 3 and 4, `0.0000` NLL and fidelity loss).

| Workload | Measured result | Notes |
|---|---|---|
| Server boot (`B=32, 4K`, `VmmSlab`) | `5.45 s` load / `6.61 s` ready | `MemFree >= 53 GiB` during load, `+0.313 GiB` / `12.7 ms` Q2 `lm_head` on-GPU build, `lazy_graph_captures = 0`, `0.0000 GiB` deep GDP checkpoint overhead |
| Server boot (`--max-ctx 1048576`, `1M`, `VmmSlab`, Wave 14C) | `53.01 GiB` GPU alloc | `65,536` `VmmSlab` pages, `d_sdsa_scores <= 256 MiB`, `2.87 GiB` peak server `VmRSS`, `87.27 GiB` peak UMA, `lazy_graph_captures = 0` |
| Pure AR `c1` (`M5_DENSE_FP8`, `--no-mtp`) | `45.87 tok/s` (`+10.60%` vs Wave 15) | Wave 16C exact 2-stage Q2 greedy `lm_head` (`0.00000` KLMax), SM121 PDL ON, fused `WideWrite+WideReadRMSNorm`, fused `Linear + Clamped ReLU²` |
| Adaptive MTP-7 + Hybrid Suffix `c1` (`M5_DENSE_FP8`) | `132.14` `code_raw` (`+21.48%`), `88.44` `json_clean` (`+8.16%`), `83.18` `math_short` (`+7.62%`), `71.56` `prose_greedy` (`+4.28%`), `61.47` `prose_stoch` (`T=0.6`) | Wave 16B `Tier-0/1` `M5ConsensusSuffix` + Wave 16C Q2 greedy `lm_head` (Q2 bypassed on `prose_stoch` `T=0.6`) |
| RigMark-style long decode `c1` (`M5_DENSE_FP8`) | `109.53` `rm_structured` (`969t`, `+12.64%`, `969/969` exact), `66.60` `rm_code` (`1024t`, `+6.33%`), `57.88` `rm_prose` (`1024t`, `+7.52%`), `78.21` `code_edit_512` (`+16.05%`, `512/512` exact) | Bit-exact long greedy decode with `0` Q2 fallbacks |
| Opt-in `R5` Pure AR `c1` (`--dense-mode nvfp4`, `--no-mtp`) | `62.43 tok/s` (`+14.91%` vs Wave 15; `code_raw` AR `61.54`, `+15.34%`) | Wave 16C Q2 greedy `lm_head` + `k_linear_nvfp4_t1_fast`, SM121 PDL ON, keep-attention `MXFP8`, zero-copy native `MXFP4` experts untouched |
| Opt-in `R5` Adaptive MTP-7 + Hybrid Suffix `c1` (`--dense-mode nvfp4`) | `145.07` `code_raw` (`+20.05%`), `104.79` `math_short` (`+8.79%`), `94.45` `json_clean` (`+8.99%`), `89.72` `prose_greedy` (`+4.80%`), `71.55` `prose_stoch` (`T=0.6`) | Wave 16B `Tier-0/1` `M5ConsensusSuffix` + Wave 16C Q2 greedy `lm_head` (Q2 bypassed on `prose_stoch` `T=0.6`) |
| Opt-in `R5` RigMark-style long decode `c1` (`--dense-mode nvfp4`) | `130.36` `rm_structured` (`961t`, `+14.52%`, `961/961` exact), `78.62` `rm_code` (`1024t`, `+10.36%`), `75.62` `rm_prose` (`1024t`, `+10.45%`), `93.96` `code_edit_512` (`+13.58%`) | Bit-exact long greedy decode with `0` Q2 fallbacks |
| `4,096t` prefill (`--prefill-chunk 4096`, FP8 / opt-in `R5`, Wave 16) | `7,876.6` (peak `7,925.8`) / `8,065.2 tok/s` (peak `8,104.1`) | Zero prefill regression vs Wave 15; Stage-2 fused `Clamped ReLU²` TMA prefill, direct E4M3 `cp.async` MQA + 3-CTA/SM SDSA, persistent ring WY GDP |
| `32,768t` raw prefill (`--prefill-chunk 4096`, FP8 / opt-in `R5`, Wave 15 certified) | `7,654.0` / `7,856.6 tok/s` (peak `7,870.0`) | Retained Wave 15 certified raw `32K` prefill (`40%` lower MQA KL vs exact FP32 attention than Wave 14) |
| `131,072t` (`128K`) raw prefill (`--prefill-chunk 4096`, FP8 / opt-in `R5`, Wave 15 certified) | `6,883.9` / `7,055.3 tok/s` | Retained Wave 15 certified raw `128K` prefill (3-CTA/SM `LDG.256` sparse MQA for `ctx > 49,152` and 3-CTA/SM SDSA Top-K) |

### Axis 2: Long-context needles (`32K`, `128K`, `256K`, and `1M`)

Measured with `--no-vision` and active MTP. Both trunk attention and MTP run the native Group-32 `FP8` DSA Lightning Indexer on `VmmSlab` (`k_sdsa_score_rows_fp8_d128_qmma` with uniform scale loads, monotonic BF16 scores, 3-CTA/SM exact ascending-index 2-pass `12+4`-bit radix Top-K, and L2 sub-batching). At Wave 16, unified `32K` (`31,796t`, Canonical FP8, `--max-batch 4 --max-ctx 32768`) runs cold server prefill at `6,861.6 tok/s` (`4.634 s` TTFT, `+2.25%` vs Wave 15), completes CoW prefix-cache hits in `0.137 s` and `0.134 s` (`33.8x` to `34.5x`, `99.92%` cached), sustains `55.59 tok/s` cold and `91.82` to `105.97 tok/s` warm active MTP decode, and passes `3/3` exact needles at `1.739 GiB` peak `VmRSS` and `74.76 GiB` peak system UMA (`Q2 = 0/160`, `lazy_graph_captures = 0`, `SIGTERM rc = 0`). Wave 14C full `1M` (`1,048,576`) certification numbers remain retained below: cold `1,003,835`-token prefill runs at `3,079.80 tok/s` (`325.94 s`, `2.20x` faster than Wave 10B `715.68 s`), retrieves `3/3` exact needles at `10%`, `50%`, and `90%` depth, completes `99.997%` cache hits in `0.294 s` (`1,107x`) and `0.318 s` (`1,026x`), and sustains `52.50 tok/s` pooled (peak `58.42 tok/s`) active MTP at `2.87 GiB` peak server `VmRSS` and `87.27 GiB / 119.63 GiB` peak UMA (`+8.67 GiB` net boot-to-`1M` UMA delta).

| Context length | Prefill throughput (TTFT) | Active MTP decode | Memory and graph state |
|---|---|---|---|
| `32K` (`31,796t`, `--max-batch 4 --max-ctx 32768`, Wave 16) | `6,861.6 tok/s` live cold (`4.634 s` TTFT, `+2.25%` vs W15); Wave 15 raw `32,768t` `7,654.0` (FP8) / `7,856.6 tok/s` (`R5`, peak `7,870.0`); CoW hits `0.137 s` and `0.134 s` (`33.8x` to `34.5x`, `99.92%` cached) | `55.59` cold / `91.82` to `105.97 tok/s` warm (`3/3` exact needles PASS) | `1.739 GiB` peak `VmRSS`, `74.76 GiB` peak system UMA, `Q2 = 0/160`, `lazy_graph_captures = 0`, `SIGTERM rc = 0` |
| `128K` (`--max-ctx 131072`) | Wave 15 certified raw `128K` `6,883.9` (FP8) / `7,055.3 tok/s` (`R5`); certified live needle (`125,923t`) `4,359.7 tok/s` (`28.88 s` TTFT) | `56.53` to `70.48 tok/s` (live needle) | `55.47 GiB` GPU alloc (`+0.83 GiB` `VmmSlab`), `lazy_graph_captures = 0`, exact passkey PASS |
| `256K` (`249,906t`, `--max-ctx 262144`) | `3,162.3 tok/s` (`79.03 s` TTFT) | `60.97` to `64.44 tok/s` | `58.28 GiB` GPU alloc / `69.76 GiB` peak UMA (`+42.24 GiB` headroom to `112.0 GiB` ceiling), `lazy_graph_captures = 0`, exact passkey PASS |
| `1M` (`1,003,835t`, `--max-ctx 1048576`, Wave 14C) | `3,079.80 tok/s` (`325.94 s` cold, `2.20x` faster vs Wave 10B `715.68 s`); `99.997%` cache hits `0.294 s` (`1,107x`) and `0.318 s` (`1,026x`) TTFT | `52.50 tok/s` pooled (peak `58.42 tok/s`, `54.12%` accept) | `53.01` to `59.64 GiB` GPU (`+6.63 GiB` `VmmSlab`, `65,536` pages), peak server `VmRSS` `2.87 GiB` (`6.34x` smaller / `-15.34 GiB` vs Wave 10B `18.21 GiB`), peak UMA `87.27 / 119.63 GiB` (`+24.73 GiB` below `112.0 GiB` ceiling, `+8.67 GiB` net boot-to-`1M` UMA delta), `lazy_graph_captures = 0`, `3/3` exact needles at `10%`, `50%`, and `90%` depth |

### Axis 3: Live serving concurrency, `/tokenize`, disk KV, and Pixtral vision

Live HTTP/SSE concurrency runs `sparkles_server --arch m5 --model models/Mistral-5-Nano --max-batch 32 --max-ctx 4096 --no-vision` (`256t` uncached code prompts plus `struct_c1` and `64t` warm `c32`, `0` HTTP 5xx, `lazy_graph_captures = 0`, `SIGTERM rc = 0`). Single-stream `B == 1` pairs `Tier-0/1` hybrid `M5ConsensusSuffix` (`b44eb06`) with adaptive deep MTP `k=4..7` (`width <= 8`, `--mtp-depth <0..7>`, default `7` adaptive) over pre-warmed `K in {2, 3, 4, 6, 8}` graphs and demand-paged `VmmSlab` deep GDP checkpoints (`0.0000 GiB` boot, prose, and `c=4` overhead). Batched `c2..c8` serving clamps MTP depth `<= 3` (`B=1..8, K=2..4` Fork-Join CUDA Graphs) alongside `Tier-2` batched all-hit suffix bypass, 64K NVFP4 draft `lm_head`, SM121 PDL across draft graphs, fused `WideWrite+WideReadRMSNorm`, fused `Linear + Clamped ReLU²`, transactional EOS rollback, `T=2..8` 2-CTA register-resident GDP verify, and Shared-Expert Fork-Join overlap. Higher concurrency (`c9..c32`) switches to batched Fork-Join decode. Wave 16C (`94b0aa8`) wires the shared exact 2-stage Q2 greedy `lm_head` across greedy `c1` AR, greedy batched `c2..c32` decode, and greedy MTP verify inside pre-warmed graphs with `0` fallbacks (`Q2 = 0/20,595` on FP8 and `Q2 = 0/20,412` on R5).

On the Wave 16 live serving concurrency sweep (`c1` to `c32`, `max-batch=32`, `max-ctx=4096`, `256t` uncached code prompts plus `struct_c1` and `64t` warm `c32`), canonical `M5_DENSE_FP8` (`55.12 GiB` GPU, `77.96 GiB` peak UMA, `Q2 = 0/20,595`) runs `67.16 tok/s` at `c1` (`115.48` `struct_c1`), `111.05` at `c2`, `159.65` at `c4`, `268.90` at `c8`, `329.66` at `c16`, and `517.17 tok/s` at `c32` (`16.16`/stream), with `565.01 tok/s` on `64t` warm `c32` (`520.39` `--no-mtp`). Opt-in `R5` (`--dense-mode nvfp4`, `53.83 GiB` GPU, `-1.29 GiB` GPU memory vs FP8, `76.52 GiB` peak UMA, `Q2 = 0/20,412`) runs `91.14 tok/s` at `c1` (`139.66` `struct_c1`), `141.88` at `c2`, `182.27` at `c4`, `300.58` at `c8`, `385.40` at `c16`, and `574.97 tok/s` at `c32` (`17.97`/stream), with `564.78 tok/s` on `64t` warm `c32` (`542.97` `--no-mtp`). Model-agnostic CPU-only `POST /tokenize` (`7a2a062`) handles vLLM and OpenAI `prompt` and `messages` modes across `--arch qwen4|inkling2|m5` without acquiring the GPU scheduler lock.

| Concurrency or subsystem | Canonical `M5_DENSE_FP8` | Opt-in `R5` (`--dense-mode nvfp4`) | Notes |
|---|---|---|---|
| Live HTTP/SSE `c1` (`256t` uncached code / `struct_c1`) | `67.16 tok/s` (`115.48` `struct_c1`) | `91.14 tok/s` (`139.66` `struct_c1`) | `0` HTTP 5xx, `lazy_graph_captures = 0`, `Tier-0/1` `M5ConsensusSuffix` + deep MTP `k=4..7` + Q2 greedy `lm_head` |
| Live HTTP/SSE `c2` (`256t` uncached code) | `111.05 tok/s` | `141.88 tok/s` | `Tier-2` batched all-hit suffix bypass + batched `MTP-3` (`<= 3` clamp) + Q2 greedy `lm_head` |
| Live HTTP/SSE `c4` (`256t` uncached code) | `159.65 tok/s` | `182.27 tok/s` | Batched `MTP-3` + `Tier-2` suffix bypass + SM121 PDL + Q2 greedy `lm_head` |
| Live HTTP/SSE `c8` (`256t` uncached code) | `268.90 tok/s` | `300.58 tok/s` | Batched `MTP-3` + `79/96`-reg persistent MoE with work-stealing + Q2 greedy `lm_head` |
| Live HTTP/SSE `c16` (`256t` uncached code) | `329.66 tok/s` | `385.40 tok/s` | Batched Fork-Join decode (`79/96`-reg persistent MoE + `k_linear_nvfp4_hmma_k256` + Q2 greedy `lm_head`) |
| Live HTTP/SSE `c32` (`256t` uncached code / `64t` warm) | `517.17` (`16.16`/stream) / `565.01` `64t` warm (`520.39` `--no-mtp`) | `574.97` (`17.97`/stream) / `564.78` `64t` warm (`542.97` `--no-mtp`) | FP8 `55.12 GiB` GPU (`77.96 GiB` peak UMA, `Q2 = 0/20,595`); `R5` `53.83 GiB` GPU (`76.52 GiB` peak UMA, `Q2 = 0/20,412`); `lazy_graph_captures = 0`, `SIGTERM rc = 0` |
| CPU-only `POST /tokenize` (`qwen4`, `inkling2`, `m5`) | `{"tokens":[...],"count":N,"max_model_len":M}` | Same | Zero GPU scheduler lock; supports `prompt` and `messages` modes |
| Disk prefix cache (`--kv-disk-dir`) | `100%` restart parity (`40.4 ms` restore) | Same | Restored `1,146/1,183` cached tokens across server restart (`2.36x` faster TTFT); v2 checkpoint backward-compatible with v1 |
| Pixtral Vision `504x504` (`30`-layer ViT) | `72.9 ms` | Same | `cuBLASLt`, SM121 `HMMA.16816` `cp.async` tiled FlashAttention, persistent scratch arena |
| Pixtral Vision `1036x1036` (`5,476` patches, `25.28 TFLOP`) | `351.9 ms` (`~72 TFLOPS`) | Same | `test_m5_vision_e2e.py` ALL PASS: BF16 `3.110 GiB` ViT (`56.04 GiB` total), `--vision-fp8` MXFP8 `1.605 GiB` ViT (`-1.505 GiB`) |

### Quality, stress, and five-tier QA certification

- **Build, SASS, and determinism.** Clean 3-backend rebuild passes with `0` compiler warnings, `0` `libcuda.so` `DT_NEEDED` entries, `638/638` (`100%`) kernels with `STACK:0 LOCAL:0`, and `CALL.REL = 0` across `1,264,956` M5 SASS lines. `make test-cpu` passes all checks (including `test_docs_hygiene.py`, `test_m5_host` `11/11`, and `test_protocol_adapters.py`), `SPARKLES_M5_PDL=1 make test-m5` passes (`cosine = 0.999967`), and Q2 greedy screening logs `0 / 71,522` (`0.0000%`) real-model fallbacks across Tiers 3 and 4 (`0.0000` NLL and fidelity loss).
- **Compute Sanitizer.** `4/4` tools clean (`memcheck --leak-check full --track-stream-ordered-races all`, `initcheck`, `synccheck`, and `racecheck --racecheck-report analysis`): `0` errors, `0` B leaked, and `0` shared-memory hazards.
- **Vectors, host, protocol, serving, and vision gates.** Golden logprob vectors pass `4/4` (`0.00000` KLMax, ChosenMax, and TopKMax; `32/32=` exact; `make test-vectors-m5`). `tests/test_m5_host` passes `11/11` (including Tekken v15 tool argument replay hardening and special-token isolation), `tests/test_protocol_adapters.py` passes all checks (including `POST /tokenize`), `tests/test_m5_serving.py` passes `11/11` on both Canonical FP8 and Opt-in `R5` (including transactional speculative EOS full-turn prefix cache hit and `ignore_eos=true` full-length generation), and `tests/test_m5_vision_e2e.py` passes all checks in both BF16 (`3.110 GiB`) and `--vision-fp8` (`1.605 GiB`, `-1.505 GiB`).
- **Curated `hard-smoke` and full `hard-32` suites.** On Wave 16 paired `hard-smoke` (`12` items, `c=4`, [`bench/baselines/m5_nano_hard_smoke.json`](../bench/baselines/m5_nano_hard_smoke.json)), both canonical `M5_DENSE_FP8` (`97.8 agg tok/s`, `+12.8%` vs Wave 15) and opt-in `R5` `--dense-mode nvfp4` (`123.9 agg tok/s`, `+4.0%` vs Wave 15) score `12/12` (`100.00%`, `3/3` in all four categories, `McNemar p=1.0`). On Wave 14C full `hard-32` (`32` items, `c=4`, locked in [`bench/baselines/m5_nano_hard_36.json`](../bench/baselines/m5_nano_hard_36.json)), both canonical `M5_DENSE_FP8` (`78.86 agg tok/s`) and opt-in `R5` `--dense-mode nvfp4` (`106.52 agg tok/s`, `+35.1%` vs FP8) score `32/32` (`100.00%`).
- **OpenCode stress gates.** `opencode_stress` `burst` (`c=8`) passes `9/9` HARD-GATE (`8/8` sessions and `unittest`, `86/86` valid tools, `0` HTTP 5xx, `0` parse errors, `0` leaks) at `16.85 tok/s` per-session decode (`+35.5%`), `58.53 tok/s` aggregate, and `8/8` Turn-2 prefix cache hits (`+38.2%` cached tokens). `opencode_stress` `256k` (`c=1`, `~216K` context) passes `1/1` session and `unittest` with `4/4` buried needles and Turn-2 arithmetic exact at `59.63 tok/s` decode (`70.55 GiB` peak UMA).

### Canonical Mistral 5 Nano CLI recipes

```bash
# Zero-flag production server (M5_DENSE_FP8, exact 2-stage Q2 greedy lm_head, hybrid M5ConsensusSuffix + adaptive MTP-7 and c1..c8 batched MTP-3, SM121 PDL ON, FP8 KV + FP8 DSA on VmmSlab, CoW checkpoints, .svec steering, Pixtral vision)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --port 8080

# Opt-in R5 server (--dense-mode nvfp4, keep-attention MXFP8, -1.29 GiB GPU vs FP8, 8,065.2 tok/s 4096t prefill, 62.43 tok/s AR, 145.07 tok/s code_raw / 104.79 tok/s math_short MTP+suffix, 574.97 tok/s c32)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --dense-mode nvfp4 --port 8080

# Opt-out toggles for adaptive MTP depth, hybrid consensus-suffix, exact Q2 greedy lm_head, or SM121 PDL
SPARKLES_M5_PDL=0 ./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --mtp-depth 3 --no-suffix --no-lm-head-q2 --port 8080

# High-concurrency text server (c1..c8 batched MTP + Tier-2 suffix and c9..c32 Fork-Join graph tiering)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --max-batch 32 --max-ctx 4096 --no-vision

# 1M (1,048,576) long-context text server with active MTP, CoW 4096-token checkpoints, and sub-batched VmmSlab FP8 DSA
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --max-batch 1 --max-ctx 1048576 --no-vision

# Disk prefix caching and MXFP8 vision (-1.505 GiB VRAM)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --kv-disk-dir /var/cache/sparkles_m5_kv --vision-fp8

# CPU-only POST /tokenize across any architecture (prompt or messages mode, no GPU scheduler lock)
curl -s http://127.0.0.1:8080/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'

# Standalone CLI benchmarks: zero-flag adaptive MTP-7 + hybrid suffix, opt-in R5 NVFP4, and plain AR (--no-mtp)
./build/m5_engine --model models/Mistral-5-Nano --no-vision \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_mtp.json
./build/m5_engine --model models/Mistral-5-Nano --no-vision --dense-mode nvfp4 \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_r5.json
./build/m5_engine --model models/Mistral-5-Nano --no-vision --no-mtp \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_ar.json
```
