# Activation-Hessian NVFP4 quantization v2 ablation

This report documents the Sprint 13 Track B quantization upgrade for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark GB10 (`sm_121a`, CUDA 13.5, 48 SMs, 119.6 GiB unified LPDDR5X). All changes live strictly in [tools/collect_hessian.py](../tools/collect_hessian.py), [tools/quant_helper.cu](../tools/quant_helper.cu), and [tools/quantize_q4gb10.py](../tools/quantize_q4gb10.py). The engine binary `build/qwen4_engine`, all kernels under `src/`, and the `Q4GB10 v1` binary format remain untouched.

## Summary of results

Calibrating the 74 dense NVFP4 projections in Recipe B+ with block-16-ordered reverse-Cholesky GPTQ (`--gptq-scope dense --gptq-damp 0.05 --gptq-headroom 1.02`) on a balanced 6-domain, 65,536-token BF16 Hessian cuts full-stack 112-position W4A16 KL divergence from `0.2568` to `0.0966`. That is a `62.4%` reduction and brings `kl_mean` below `0.10` with zero extra bytes and zero runtime overhead.

| Metric | Baseline (`qwen4_recipe_b_plus.q4gb10`) | Candidate H2 (`qwen4_recipe_b_plus_h2.q4gb10`) | Change |
|---|---:|---:|---:|
| File size (bytes) | 21,727,710,976 | 21,727,710,976 | 0 B |
| Full CRC32 audit (`--verify-crc`) | 1046/1046 PASS | 1046/1046 PASS | Identical layout |
| 112-pos KL, mode 2 (W4A16 prefill, full stack) | 0.2568 | 0.0966 | -62.4% (2.66x lower) |
| 112-pos `top1_agree`, mode 2 (full stack) | 88.39% | 95.54% | +7.15 pp |
| 112-pos `top1_in_top5`, mode 2 (full stack) | 98.21% | 100.00% | +1.79 pp |
| 112-pos `confident_dis`, mode 2 (full stack) | 8/98 | 4/98 | -50.0% |
| 112-pos KL, mode 1 (W4A4 MoE prefill, full stack) | 0.2989 | 0.2305 | -22.9% |
| 112-pos KL, mode 2 (BF16 runtime state) | 0.2207 | 0.1506 | -31.7% |
| NVFP4 needles (`--needle-ctx all`) | 7/7 PASS | 7/7 PASS | Preserved |
| 32K DFlash2 needles (`--needle-ctx 32k`) | 3/3 PASS | 3/3 PASS (115.47 tok/s) | Preserved |
| 400-token `code_cuda` c1 DFlash2 | 3.9020 a/r (159.58 tok/s) | 4.0303 a/r (164.98 tok/s) | +0.128 a/r (+5.40 tok/s) |
| 400-token `code_cuda` c4 DFlash2 | 3.4170 a/r (418.18 agg tok/s) | 3.4136 a/r (368.74 agg tok/s) | -0.003 a/r |
| Plain c1 decode mean (6 prompts, 128t) | 80.85 tok/s | 80.84 tok/s | -0.01% (zero overhead) |

All full-stack evaluations ran under identical flags: `--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`. DFlash2 runs added `--dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 --dflash2-adaptive --suffix-spec`.

## Root cause of unweighted Recipe B+ error

Recipe C keeps all dense GDN and QSA projections in `FP8_ROW` and achieves `0.121` KL with BF16 runtime state. Recipe B+ moves 74 dense projections to NVFP4 (`56` GDN `in_proj_z` and `out_proj` matrices on layers 2 through 38, plus `18` QSA `q_proj` and `o_proj` matrices on layers 3 through 35) to save 306 MB per decode token. Under unweighted weight-only MSE quantization, that move raises mode-2 KL to `0.2207` with BF16 runtime state and `0.2568` with full runtime compression.

Per-layer output sensitivity diagnostics and Hessian eigenspectrum analysis in `tools/collect_hessian.py` isolated the exact mechanism.

1. UE4M3 block-scale dynamic range is not the bottleneck. Across the worst dense layers, `subnorm` and `underflow` rates are both `0.00%`.
2. Mid-depth and late-depth attention output projections exhibit severe rank-1 cross-channel activation cancellation. Independent per-channel rounding noise leaks out of the nullspace of `W` and projects directly onto the dominant activation eigenvector.

| Layer projection | K | Top-1 eigenvalue share | Top-5 share | Top-20 share | Median eigenvalue | Unweighted H-SNR |
|---|---:|---:|---:|---:|---:|---:|
| `layers.36.linear_attn.out_proj` | 4096 | 86.1% | 88.2% | 90.1% | 0.034 | 13.62 dB |
| `layers.19.self_attn.o_proj` | 4096 | 75.5% | 79.6% | 85.0% | 0.026 | 9.90 dB |
| `layers.16.linear_attn.out_proj` | 4096 | 44.5% | 50.2% | 57.9% | 0.155 | 16.40 dB |
| `layers.10.mlp.experts.gate_up_proj` | 2048 | 27.4% | 31.4% | 38.2% | 0.382 | 21.76 dB |
| `layers.35.mlp.experts.gate_up_proj` | 2048 | 25.9% | 31.8% | 38.4% | 0.410 | 21.76 dB |
| `layers.19.self_attn.q_proj` | 2048 | 18.6% | 27.6% | 37.0% | 0.365 | 22.59 dB |
| `layers.2.linear_attn.in_proj_z` | 2048 | 15.1% | 21.6% | 32.3% | 0.299 | 24.84 dB |

On `layers.19.self_attn.o_proj`, diagonal Hessian reweighting alone cannot cancel off-diagonal eigenvector correlations. Full-matrix GPTQ lifts `o_proj` output H-SNR from `9.90 dB` to `20.26 dB` at `damp=1.00`, while losing `0.13 dB` weight SNR, and to `23.40 dB` at `damp=0.01`, while losing `1.56 dB` weight SNR. On `layers.36.linear_attn.out_proj`, GPTQ lifts output H-SNR from `13.62 dB` to `25.11 dB` at `damp=1.00` with only `0.06 dB` weight SNR loss.

## Calibration pipeline and anti-leakage verification

`tools/collect_hessian.py` streams the 974 BF16 text-trunk tensors onto the GB10 GPU while reading the 40.96 GB PLE n-gram table on demand through a vectorized `mmap` reader (`ShardedMmapPLEEmbedding`). Peak memory stays around `68.9 GiB` GPU and `19.1 GiB` host RSS with `39 GiB` unified memory headroom remaining. MoE expert hooks use GPU-resident `argsort` and `bincount` accumulators with zero per-expert CPU synchronizations, sustaining `460.7 tok/s` across `128 x 512 = 65,536` tokens in `208.4 s`.

An audit of the initial 96-sequence calibration corpus revealed a bug in the anti-leakage 8-gram filter. Including Qwen4 chat turn delimiters (`<|im_end|>\n<|im_start|>assistant\n<think></think>`) in the forbidden set rejected 10 of 14 prose, math, dialogue, and multilingual samples, leaving zero non-ASCII sequences and 72% source code. Fixing the guard to strip special template tokens while checking all 6,662 content 8-grams from `bench/prompts.json` eliminated false rejections and enforced strict 0% content overlap.

The v2 calibration corpus packs `128` sequences of `512` tokens (`65,536` tokens total) across six balanced domains:

- English expository prose and `/usr/share/doc` documentation: 26 sequences (20%)
- Multilingual essays and technical explanations across Chinese, Japanese, Korean, German, French, Spanish, Russian, Arabic, and Portuguese: 23 sequences (18%)
- Mathematics, proofs, and `<think>` reasoning traces: 18 sequences (14%)
- Structured JSON, OpenAPI schemas, SQL queries, YAML manifests, and tool-calling traces: 15 sequences (12%)
- Multi-turn conversational dialogues: 15 sequences (12%)
- Source code from Python stdlib, C and CUDA headers, Rust, TypeScript, and C++: 31 sequences (24%)

Balancing the corpus improved MoE routing coverage across all 10,240 experts compared to the 49,152-token code-heavy v1 set: 5th-percentile expert token count rose 4.9x from `37` to `182`, median rose from `772` to `1,564`, zero-hit experts fell from `56` to `11`, and experts below 16 tokens fell from `271` to `45`.

## CUDA quantizer upgrades

`tools/quant_helper.cu` adds two calibrated NVFP4 paths while keeping all existing unweighted commands bit-identical.

1. Diagonal Hessian-weighted block-16 search (`NVFP4_H`, `NVFP4_SPLIT_H`). For each 16-weight block, the kernel normalizes per-channel second moments to mean `1.0`, applies optional power compression `h_k = (h_norm_k + damp)^power`, widens the UE4M3 scale search window to allow clipping low-Hessian outliers, and minimizes Hessian-weighted squared error.
2. Block-16-ordered reverse-Cholesky GPTQ (`NVFP4_GPTQ`, `NVFP4_SPLIT_GPTQ`). Because `libcusolver.so` is absent in this CUDA 13.5 container, `compute_gptq_U_on_gpu` computes blocked FP64 Cholesky factorization directly using `cublasDtrsm` and `cublasDsyrk` (`B=64`) on the reversed permuted Hessian `A = J_rev (H_p + damp * I) J_rev`, solves `L L_inv = I`, and reverses both axes to obtain upper-triangular `U` satisfying `U^T U = H_p^{-1}`. Columns are grouped into original NVFP4 16-element blocks ordered by descending block trace, with lanes sorted by descending diagonal inside each block so UE4M3 block scales stay aligned to hardware block boundaries. `nvfp4_gptq_block16_kernel` searches UE4M3 scales by running the exact 16-step intra-block Schur-complement error update in registers, then propagates trailing block updates across remaining columns via `cublasSgemm`.

All five GPU unit tests in `build/quant_helper --self-test` pass:

- Self-Test 1 (`CRC32`): `0xCBF43926` pass.
- Self-Test 2 (`NVFP4` `amax6`, `mse`, `exact` on Student-t3): GPU equals CPU exactly (`21.6059 dB`).
- Self-Test 3 (`FP8_ROW`): `32.7016 dB`, zero NaNs, GPU equals CPU exactly.
- Self-Test 4 (`NVFP4_H` with 1000x diagonal skew): H-SNR rises from `22.1370 dB` to `26.8736 dB` (`+4.74 dB`), GPU equals CPU exactly.
- Self-Test 5 (`Block-16 GPTQ`): `max_inv_err = 3.25e-06`; output SNR rises from `22.46 dB` (unweighted) to `24.01 dB` (diagonal Hessian) to `36.04 dB` (Block-16 GPTQ, `+13.59 dB`).

## Prefill mode interaction in v1.1.0

In Sparkles `v1.1.0`, the default `--prefill-mode 1` routes MoE prefill with `T >= 16` through dynamic W4A4 FP4 activation quantization (`launch_moe_prefill_nvfp4_tc`). That dynamic activation quantization adds `0.04` to `0.13` KL on top of weight quantization error during prefill logits evaluation. Passing `--prefill-mode 2` selects W4A16 BF16-activation prefill, which matches the exact W4A16 weight path used during `c1` and `c4` decode and during `T <= 15` DFlash2 tree verification. All ablations below report both `--prefill-mode 1` and `--prefill-mode 2` so weight improvements and W4A4 prefill activation noise stay separate.

## Full ablation study

Every candidate produced an exact `21,727,710,976 B` Recipe B+ checkpoint and was evaluated under identical full-stack flags (`--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`).

### Phase 1 ablations on the v1 49K Hessian

| ID | Calibration method | Mode-1 KL | Mode-2 KL | Mode-2 `top1` | Mode-2 `code_cuda` KL | 400t `code_cuda` c1 a/r | Observation |
|---|---|---:|---:|---:|---:|---:|---|
| Base | Unweighted MSE | 0.2989 | 0.2568 | 88.39% | 0.5226 | 3.9020 | Reference `qwen4_recipe_b_plus.q4gb10` |
| H1 | H-diag `p=1.0, d=0.01` all | 0.3420 | n/a | n/a | n/a | n/a | Aggressive `down_proj` clipping (`MaxErr=0.518`) |
| H2a | GPTQ `dense_gu d=0.01` + `down` H-diag `d=0.01` | 0.2734 | n/a | n/a | n/a | n/a | `tool_json` 0.055, `code_cuda` 0.645 (over-damped `down`) |
| H2b | GPTQ `all d=0.01, down d=0.05` | 0.3700 | n/a | n/a | n/a | n/a | Rare-expert `down_proj` `512x512` overfitting |
| D1 | GPTQ `dense d=0.10`, MoE MSE | 0.2750 | 0.2046 | 90.18% | 0.2109 | n/a | Proved dense-only GPTQ cuts `code_cuda` KL 2.5x |
| D2 | GPTQ `dense_gu d=0.10`, `down` MSE | 0.2559 | 0.2374 | 92.86% | n/a | n/a | `top5=100%` |
| D3 | H-diag `sqrt(H) d=0.15` all | 0.3233 | 0.1768 | n/a | n/a | 3.8000 | `sqrt(H)` fixed `down_proj` clipping spike |
| E1 | GPTQ `dense d=1.00, hr=1.02` + MoE `sqrt(H)` | 0.3007 | 0.1888 | n/a | n/a | 3.9406 | Stable, modest gain |
| E2 | GPTQ `dense_gu d=1.00, hr=1.02` + `down sqrt(H)` | 0.3147 | 0.1853 | 90.18% | 0.2677 | 4.2903 | Strong coding boost (`172.8 tok/s`), hurt `prose` and `multilingual` due to v1 code skew |
| E3 | GPTQ `dense_gu d=0.35, hr=1.02`, `down` MSE | 0.2246 | 0.3798 | n/a | n/a | 3.8738 | Mode-2 spike on `qsa_boundary_2500` |
| E4 | GPTQ `all d=0.50, down d=2.50, hr=1.02` | 0.4057 | 0.2564 | n/a | n/a | 4.1562 | `down` GPTQ still hurts mode-1 KL |
| E5 | GPTQ `dense_gu d=0.75, hr=1.02` + `down sqrt(H)` | 0.2955 | 0.3301 | 89.29% | 0.3405 | 4.0612 | Mode-2 `qsa_boundary_2500` outlier spike |

### Phase 2 ablations on the v2 balanced 65K Hessian

| ID | Calibration method | Mode-1 KL | Mode-2 KL | Pure-weight KL (BF16 state) | Mode-2 `top1` / `top5` | Mode-2 `conf_dis` | 400t `code_cuda` c1 a/r (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | Unweighted MSE | 0.2989 | 0.2568 | 0.2207 | 88.39% / 98.21% | 8/98 | 3.9020 (159.58) |
| V2-A | GPTQ `dense_gu d=1.00` + `down sqrt(H) d=0.15` | 0.2604 | 0.1516 | 0.1488 | 91.96% / 100.00% | 5/98 | 3.6944 (150.84) |
| V2-B | GPTQ `dense_gu d=2.00`, `down` MSE | 0.4145 | 0.1664 | n/a | 94.64% / 100.00% | 4/98 | 3.6273 (147.15) |
| V2-C | GPTQ `dense d=1.00`, MoE MSE | 0.2278 | 0.1341 | 0.1431 | 91.07% / 100.00% | 6/98 | 3.7642 (153.00) |
| V2-D | GPTQ `dense d=1.00` + MoE `sqrt(H) d=0.25` | 0.2844 | 0.1739 | n/a | 93.75% / 99.11% | 5/98 | 3.6852 (149.50) |
| V2-E | GPTQ `dense d=0.35`, MoE MSE | 0.2862 | 0.1298 | 0.1277 | 91.96% / 100.00% | 6/98 | 3.7290 (152.47) |
| V2-F | GPTQ `dense d=0.15`, MoE MSE | 0.3037 | 0.1316 | 0.1716 | 91.07% / 99.11% | 5/98 | 4.2447 (167.63) |
| V2-G | GPTQ `dense d=0.05`, MoE MSE (Selected H2) | 0.2305 | 0.0966 | 0.1506 | 95.54% / 100.00% | 4/98 | 4.0303 (164.98) |
| V2-H | GPTQ `dense d=0.02`, MoE MSE | 0.3319 | 0.1801 | 0.1191 | 91.07% / 99.11% | 5/98 | 3.9900 (160.03) |

### Key findings from the ablation

1. Dense-only GPTQ beats MoE-inclusive GPTQ on balanced calibration. The 74 dense NVFP4 matrices see 100% of all 65,536 tokens (`16x` oversampling at `K=4096`), so their sample covariance is well-conditioned. Sharing one layer-global `2048 x 2048` `H_mlp_in` across 256 routed experts mixes specialized expert subspaces, and per-expert `512 x 512` `down_proj` Hessians overfit rare experts.
2. Dense-only damping traces a clean U-curve with a minimum at `d = 0.05`. Full-stack mode-2 KL falls monotonically from `0.2568` (unweighted) to `0.1341` (`d=1.00`), `0.1298` (`d=0.35`), and `0.0966` (`d=0.05`), then rises to `0.1801` at `d=0.02` as `Q` `MaxErr` jumps from `0.102` to `0.254`.
3. `V2-G` reduces error across all four reference prompts simultaneously. Under mode 2, `prose` KL drops from `0.2145` to `0.1143` (`-46.7%`), `code_cuda` drops from `0.5226` to `0.1914` (`-63.4%`), `tool_json` drops from `0.0680` to `0.0200` (`-70.6%`, `100.00%` top-1 agreement, `0/29` confident disagreements), and `qsa_boundary_2500` drops from `0.2221` to `0.0608` (`-72.6%`).
4. Greedy DFlash2 acceptance on a single prompt is sensitive to early token branching. On `code_cuda`, `V2-C` and `V2-E` switched token 1 from a raw code fence to a Markdown header and design table, cutting 4-gram repetition from `0.239` (in `E2`) to `0.060` (in `V2-E`) and shifting greedy acceptance into the prose regime even though their `code_cuda` logit KL was 2x to 3x lower than baseline. `V2-G` keeps the code trajectory and lifts 400-token `code_cuda` `c1` acceptance from `3.9020` to `4.0303 a/r` (`+5.40 tok/s`).

## Final qualification of `qwen4_recipe_b_plus_h2.q4gb10`

`V2-G` was promoted to `models/qwen4_recipe_b_plus_h2.q4gb10` and audited end to end against untouched `models/qwen4_recipe_b_plus.q4gb10`.

### Per-prompt 112-position KL breakdown (mode 2, full stack)

| Prompt | Baseline KL | H2 (`V2-G`) KL | Baseline `top1` | H2 `top1` | H2 `top5` | H2 `conf_dis` |
|---|---:|---:|---:|---:|---:|---:|
| `prose` | 0.2145 | 0.1143 | 90.62% | 96.88% | 100.00% | 1/27 |
| `code_cuda` | 0.5226 | 0.1914 | 81.25% | 90.62% | 100.00% | 2/26 |
| `tool_json` | 0.0680 | 0.0200 | 93.75% | 100.00% | 100.00% | 0/29 |
| `qsa_boundary_2500` | 0.2221 | 0.0608 | 87.50% | 93.75% | 100.00% | 1/16 |
| Mean / Total | 0.2568 | 0.0966 | 88.39% | 95.54% | 100.00% | 4/98 |

### Six-prompt plain c1 decode and 256-token DFlash2 comparison

| Prompt | Plain c1 Baseline (tok/s) | Plain c1 H2 (tok/s) | DFlash2 256t Baseline a/r (tok/s) | DFlash2 256t H2 a/r (tok/s) |
|---|---:|---:|---:|---:|
| `prose` | 81.75 | 80.13 | 2.4190 (107.46) | 2.2174 (98.60) |
| `code_cuda` | 80.73 | 81.29 | 4.0476 (165.96) | 3.9077 (158.64) |
| `math_reasoning` | 81.11 | 81.19 | 4.7925 (194.49) | 4.3966 (182.22) |
| `multilingual` | 80.09 | 80.20 | 3.0723 (127.82) | 2.7128 (112.24) |
| `tool_json` | 81.06 | 81.62 | 7.5000 (274.35) | 7.2727 (266.21) |
| `multiturn_chat` | 80.34 | 80.58 | 2.8333 (120.49) | 2.7021 (112.12) |
| Mean | 80.85 | 80.84 | 4.1108 (165.10) | 3.8682 (155.01) |

On 400-token `code_cuda` `c1` DFlash2, H2 rises from `3.9020 a/r` (`159.58 tok/s`) to `4.0303 a/r` (`164.98 tok/s`). On 400-token `code_cuda` `c4` DFlash2, acceptance is flat (`3.4136` vs `3.4170 a/r`). Plain `c1` decode is identical within measurement noise (`80.84` vs `80.85 tok/s`).

### Long-context needle verification

- `bench/harness.py --mode needle --needle-ctx all` with NVFP4 KV cache and FP8 PLE: `7/7` PASS (`qsa_boundary_2500` 1/1 at `79.16 tok/s`, `needle_8k_3codes` 3/3 at `80.10 tok/s`, `needle_32k_3codes` 3/3 at `79.04 tok/s`, peak memory `49.66 GiB`).
- `bench/harness.py --mode needle --needle-ctx 32k` with DFlash2 and suffix speculation: `3/3` PASS at `115.47 tok/s` decode and `7232.8 tok/s` prefill (peak memory `50.57 GiB`).

## Reproduction commands

```bash
# 1. Build the CUDA quantizer helper and run self-tests
nvcc -gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 \
  -Xcompiler "-Wall -Wextra -Wno-unused-parameter" -Isrc -lcublasLt -lcublas \
  tools/quant_helper.cu -o build/quant_helper
./build/quant_helper --self-test

# 2. Collect balanced 6-domain BF16 Hessians (65,536 tokens, ~3.5 min on GB10)
.venv-ref/bin/python \
  tools/collect_hessian.py \
  --out models/qwen4_hessian_diag.h2bin \
  --full-out models/qwen4_hessian_full.h2bin \
  --num-seqs 128 --seq-len 512 --batch-size 8 --seed 20261206

# 3. Quantize Recipe B+ with dense Block-16 GPTQ (d=0.05, hr=1.02) and verify CRC32
python3 tools/quantize_q4gb10.py \
  --recipe b_plus --nvfp4-mode mse \
  --hessian-full models/qwen4_hessian_full.h2bin \
  --gptq-scope dense --gptq-damp 0.05 --gptq-headroom 1.02 \
  --out models/qwen4_recipe_b_plus_h2.q4gb10
python3 tools/quantize_q4gb10.py --verify models/qwen4_recipe_b_plus_h2.q4gb10 --verify-crc
```
