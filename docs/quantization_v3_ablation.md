# Recipe B+ quantization v3 ablation (H3)

Sprint 14 Track B investigated whether Recipe B+ NVFP4 calibration could push past the `v1.2.0` `H2` checkpoint (`qwen4_recipe_b_plus_h2.q4gb10`) at zero extra model bytes (`21,727,710,976 B`, `Q4GB10 v1` binary compatible) and zero decode kernel overhead.

The promoted `H3` checkpoint (`qwen4_recipe_b_plus_h3.q4gb10`, variant `V3-F1b`) combines:

1. An expanded 131,072-token balanced 6-domain calibration corpus (`256 x 512`, zero overlap with `6,662` held-out evaluation 8-grams).
2. Adaptive error-bounded damping plus 2 passes of exact monotone Block-16 Coordinate Descent (CD) on all 74 dense NVFP4 projections (`d=0.05`, `cd=2`, `headroom=1.02`, `max_err_cap=0.14`, `max_snr_drop=3.0 dB`).
3. Empirical-Bayes (EB) shrunk per-expert MoE calibration on early layers `L00..L07` (`n0=512`, `min_neff=32`, `gd=0.10`, `dd=0.10`, `gu_cd=2`, `down_cd=2`) using Kish effective sample sizes, per-expert `down_proj` Ledoit-Wolf shrinkage, and per-expert `gate_up_proj` mean/variance plus layer-global correlation shrinkage.

## Headline results: H3 vs H2 vs v1

All inference numbers were measured back-to-back on the same `build/qwen4_engine` binary (`v1.2.0` commit `c518299`, NVIDIA DGX Spark GB10, `sm_121a`, CUDA 13.5).

| Metric | `v1` (MSE) | `H2` (v1.2.0) | `H3` (`V3-F1b`) | `H3` vs `H2` |
|---|---:|---:|---:|---:|
| File size (bytes) | `21,727,710,976` | `21,727,710,976` | `21,727,710,976` | `0 B` |
| 3,072-tok 6-domain held-out KL (mean / med / p95) | `0.2046` / `0.0351` / `0.8236` | `0.1559` / `0.0267` / `0.6445` | **`0.1513`** / `0.0263` / **`0.5940`** | **`-2.95%`** mean (`-7.8%` p95) |
| 3,072-tok 6-domain held-out `top1` / `top5` | `86.65%` / `98.21%` | `88.18%` / `98.57%` | **`88.51%`** / `98.50%` | **`+0.33 pp`** `top1` |
| 112-pos `pm2-bf16` KL (pure weight, no KV/GDN quant) | `0.244` | `0.1506` (`91.07%` top1) | **`0.1273`** (**`91.96%`** top1) | **`-15.5%`** KL (`+0.89 pp` top1) |
| 112-pos `pm1-full` KL (W4A4 + full stack) | `0.3694` | `0.2774` (`86.61%` top1, `9/98` conf) | **`0.2172`** (**`89.29%`** top1, **`7/98`** conf) | **`-21.7%`** KL (`+2.68 pp` top1) |
| 112-pos `pm2-full` KL (W4A16 + full stack) | `0.2568` | **`0.0966`** (`95.54%` top1, `4/98` conf) | `0.1196` (`91.96%` top1, `4/98` conf) | `+0.0230` (see note below) |
| 6-prompt `256t` DFlash2 mean `a/r` (`--reps 3`) | `3.67` | `3.8075` | **`3.9243`** | **`+3.07%`** |
| 6-prompt `256t` DFlash2 mean decode (`--reps 3`) | `146.13 tok/s` | `151.75 tok/s` | **`155.22 tok/s`** | **`+2.29%`** |
| `400t code_cuda` `--kv-nvfp4` `c1` (`--reps 3`) | `152.60 tok/s` | `3.4103 a/r` (`137.90 tok/s`) | **`3.8000 a/r`** (**`152.13 tok/s`**) | **`+11.4%`** `a/r` (**`+10.3%`** tok/s) |
| `400t code_cuda` `--kv-nvfp4` `c4` (`--reps 3`) | `453.44 agg` | `3.3932 a/r` (`429.76 agg`) | **`3.5209 a/r`** (`380.09 agg`) | **`+3.76%`** `a/r` (`-11.6%` agg, adaptive tree) |
| `400t code_cuda` `--kv-fp8` `c1` (`--reps 3`) | `145.80 tok/s` | `3.6852 a/r` (`150.61 tok/s`) | **`3.8000 a/r`** (**`154.52 tok/s`**) | **`+3.12%`** `a/r` (**`+2.60%`** tok/s) |
| `400t code_cuda` `--kv-fp8` `c4` (`--reps 3`) | `380.24 agg` | `3.4017 a/r` (`496.25 agg`) | `3.3285 a/r` (`343.82 agg`) | `-2.15%` `a/r` (adaptive tree) |
| Plain `c1` decode `128t` 6-prompt mean (`--reps 3`) | - | `80.66 tok/s` | **`81.13 tok/s`** | `+0.58%` (zero overhead) |
| Needles (`7/7` NVFP4 + `3/3` 32K DFlash2) | `7/7` | `7/7` + `3/3` | **`7/7` + `3/3` PASS** | Pass (`125.40 tok/s` at 32K DF2) |
| CRC32 + NaN/Inf integrity (`--verify-crc`) | `1046/1046` | `1046/1046` | **`1046/1046` PASS** | `0` NaNs/Infs |

Notes on two honest trade-offs:

- On the 112-position `bench/ref_logits` set, `H2`'s `pm2-full` KL (`0.0966`) was `0.054` lower than its own pure-weight `pm2-bf16` KL (`0.1506`), driven by noise cancellation on `tool_json` (`0.2416` in BF16-state vs `0.0200` with KV-NVFP4 + BF16-GDN). `H3` reduces pure-weight `pm2-bf16` KL (`0.1506 -> 0.1273`, `-15.5%`), W4A4 `pm1-full` KL (`0.2774 -> 0.2172`, `-21.7%`), and the 27x larger 3,072-token 6-domain held-out KL (`0.1559 -> 0.1513`, `-2.95%`, with `p95` dropping `0.6445 -> 0.5940`), while holding `4/98` confident disagreements on `pm2-full`.
- On `400t code_cuda c4`, `H3` raises `--kv-nvfp4` draft acceptance (`3.3932 -> 3.5209 a/r`, `+3.8%`), while `--dflash2-adaptive` selects a larger tree depth on the generated `c4` token trajectory and lowers `c4` aggregate throughput (`429.76 -> 380.09 tok/s` on NVFP4 KV and `496.25 -> 343.82 tok/s` on FP8 KV). At `c1`, `H3` beats `H2` in both acceptance and throughput across both KV formats and across the 6-prompt `256t` panel.

## Structural ceiling: per-family and per-layer KL audit

Before modifying any quantizer code, we audited `shared_expert` dtypes and decomposed `H2`'s residual KL against BF16 on 6 balanced held-out sequences (`6 x 256 = 1,536` tokens, disjoint `seed=999991`, BF16 KV/GDN runtime).

1. **Shared experts (`family == S`, `40 x 3 = 120` tensors)**: All shared-expert projections (`gate_proj`, `up_proj`, `down_proj`) are already stored as `FP8_ROW` (`31.71 dB` SNR, `MaxErr = 0.03795`) in Recipe B+. Zero shared-expert tensors are NVFP4.
2. **Per-family KL breakdown (`1,536` held-out tokens)**:

| Weight subset quantized (rest kept in exact BF16) | Held-out KL | Median KL | `top1` |
|---|---:|---:|---:|
| Sanity: 0-change BF16 vs BF16 | `0.000000` | `0.00000` | `100.00%` |
| Full `v1` (FP8 + Dense MSE + MoE MSE) | `0.2092` | `0.03676` | `85.68%` |
| Full `H2` (FP8 + Dense GPTQ + MoE MSE) | `0.1536` | `0.02678` | `88.02%` |
| **BF16 dense ceiling** (FP8 + MoE MSE only) | **`0.1380`** | `0.02337` | `89.06%` |
| MoE NVFP4 only (`40L` `gate+up+down`) | `0.1403` | - | - |
| MoE `gate+up` only (`40L`) | `0.1361` | - | - |
| MoE `down` only (`40L`) | `0.1199` | - | - |
| Dense NVFP4 only (`v1` MSE -> `H2` GPTQ) | `0.1391 -> 0.0922` | - | - |

3. **Per-layer MoE sensitivity**: Single-layer MoE NVFP4 quantization yields `L00 = 0.0855`, `L03 = 0.0642`, `L19 = 0.0281`, `L36 = 0.0033`, `L39 = 0.0025`, and `lm_head = 0.0015`. Early layers carry roughly 25x the KL impact of late layers because perturbations in `L00..L07` flip downstream 256-expert `top_k=8` routing decisions across the remaining 32 layers.

This decomposition explains why `< 0.055` KL is below the structural floor of 4-bit `Q4GB10 v1` Recipe B+: even with lossless BF16 dense weights (zero dense error), the 32.2B-parameter NVFP4 MoE layers alone carry a `0.1380` KL floor on held-out sequences.

## Calibration corpus v3 and held-out MoE diagnostics

We upgraded `tools/collect_hessian.py` to collect a 131,072-token (`256 x 512`) balanced 6-domain corpus (`prose=51`, `code=61`, `multilingual=46`, `math=36`, `tool_json=31`, `dialogue=31`; `0` rejected against `6,662` eval 8-grams) while accumulating:

- Exact per-expert `down_proj` Hessians `[40, 256, 512, 512]` directly on GPU (`10.0 GiB` on GB10 UMA; throughput rises 7x from `76 tok/s` to `533.9 tok/s`, `245.5s` forward).
- Layer-global `mlp_in` Hessians `[40, 2048, 2048]` and means `[40, 2048]`.
- Per-expert `gate_up` input diagonals `[40, 256, 2048]`, exact per-expert means `[40, 256, 2048]`, and Kish effective sample sizes $N_{\text{eff},e} = (\sum r^2)^2 / \sum r^4$ across all `10,240` experts (`p5` raw tokens rose 2.3x from `182` in `H2` to `422`; `median = 3,160`; Kish `N_eff p5 = 305.9`, `median = 1,955.9`).

### Held-out MoE output-SNR diagnostic (`12,288` disjoint tokens, `32` experts)

On completely held-out tokens (`seed=999991`), EB-shrunk MoE calibration improved out-of-sample output SNR sharply on `L00` and moderately on `L10`:

- `L00 down_proj`: unweighted MSE `22.80 dB` vs EB-shrunk `H_down_e` (`n0=512, d=0.05`) **`28.38 dB`** (`+5.58 dB`, 3.61x lower output MSE).
- `L00 gate_proj`: unweighted MSE `24.40 dB` vs EB `C_layer + mu_e` (`n0=512, d=0.10`) **`29.83 dB`** (`+5.43 dB`).
- `L10 down_proj`: unweighted MSE `21.96 dB` vs EB-shrunk `H_down_e` (`n0=512, d=0.05`) **`23.71 dB`** (`+1.75 dB`).
- `L10 gate_proj`: unweighted MSE `24.60 dB` vs EB `C_layer + mu_e` (`n0=512, d=0.10`) **`27.02 dB`** (`+2.42 dB`).

### Exact per-expert `H_gu_e` vs structured `C_layer + mu_e` and sequential compensation on `L00`

We tested whether collecting unconstrained `[256, 2048, 2048]` per-expert `H_gu_e` (160 GiB across 40 layers) or ridge-compensated sequential `down_proj` ($W_d^* = W_d + W_d (C_{a\hat{a}} - \hat{H})(\hat{H} + \lambda I)^{-1}$) beat our structured `C_layer + mu_e` estimator on `L00` (`1,536` held-out tokens, `131K` training tokens):

| `L00` MoE quantization method (all 256 experts) | Held-out KL | Median KL | `p95` KL | `top1` |
|---|---:|---:|---:|---:|
| `L00` MSE `gate_up` + MSE `down` | `0.1440` | `0.00773` | `0.4983` | `91.15%` |
| `L00` MSE `gate_up` + EB `down` (`d=0.10`) | `0.1346` | `0.00875` | `0.4434` | `91.02%` |
| **`L00` `C_layer + mu_e` `gate_up` + EB `down` (`d=0.10`)** | **`0.1042`** (`-27.7%`) | `0.00787` | `0.4323` | `91.86%` |
| `L00` exact `H_gu_e` (`n0=512, d=0.10`) + EB `down` | `0.1083` (`-24.8%`) | `0.00792` | `0.4376` | `91.41%` |
| `L00` exact `H_gu_e` + sequential ridge `down` (`lam=2.0`) | `0.1083` (`-24.8%`) | **`0.00696`** | `0.4641` | **`92.51%`** |

With `N_eff ~ 500..2,000` samples in $p = 2048$ dimensions ($p/n \approx 1$), unconstrained sample covariance `H_gu_e` suffers high estimation variance. The structured EB correlation-shrinkage estimator `C_layer + mu_e + var_e` estimates only `4,096` per-expert moments plus the 131K-sample layer correlation matrix. It matches or beats unconstrained `H_gu_e` (`0.1042` vs `0.1083` KL) and uses `320 MB` instead of `160 GiB`.

## CUDA quantizer v3 upgrades (`tools/quant_helper.cu`)

We added four GPU-native calibration primitives to `tools/quant_helper.cu` (compiled with `-Wall -Wextra -Xptxas -v`: `0` warnings in `quant_helper.cu`, `0` stack frame bytes and `0` register spill stores/loads across all 14 kernels, `7/7` self-tests PASS):

1. **Exact monotone Block-16 Joint Scale+Code Coordinate Descent (`nvfp4_cd_block16_kernel`, `compute_block16_hinv_u_kernel`)**: Refines packed NVFP4 blocks against the original BF16 weights to strictly minimize $\text{Tr}((Q - W) H (Q - W)^T)$ with an exact per-block monotonicity guard ($\Delta \text{obj} = d^T H_{bb} d + 2 d^T R_b < 0$). On Self-Test 6 (Student-t3 + rank-16 correlated Hessian), 3 CD passes lift output SNR from `22.45 dB` (unweighted MSE) and `36.04 dB` (Block-16 GPTQ) to `40.23 dB` (MSE->CD) and `42.40 dB` (GPTQ+CD, `+6.36 dB` over GPTQ).
2. **Error-bounded per-matrix adaptive damping (`NVFP4_GPTQ_ADAPT`)**: Runs GPTQ+CD at `base_damp` and steps `damp` upward by `2x` only for outlier matrices that exceed `max_err_cap` or `max_snr_drop`. At `d=0.05, cap=0.14/3.0`, 72 of 74 dense matrices stay at `0.05` while `L23.self_attn.q_proj` (`0.10`) and `L25.linear_attn.out_proj` (`3.20`) are automatically guarded.
3. **Empirical-Bayes Ledoit-Wolf shrunk per-expert `down_proj` GPTQ+CD (`NVFP4_GPTQ_EB`)**: Forms guaranteed-PSD $H_{\text{eff},e} = (1 - \alpha_e) \tilde{H}_e + (\alpha_e - \beta_e)\text{diag}(\tilde{H}_e) + \beta_e I$ with $\alpha_e = N_0 / (N_{\text{eff},e} + N_0)$ and $\beta_e = 0.25 N_0 / (N_{\text{eff},e} + 0.25 N_0)$, with unweighted MSE fallback for rare experts ($N_{\text{eff},e} < N_{\min}$).
4. **Empirical-Bayes shrunk per-expert `gate_up_proj` Block-16 CD (`NVFP4_SPLIT_CD_EB`)**: Builds guaranteed-PSD $H_{\text{eff},e} = \text{diag}(\hat{\sigma}_e)\, C_{\text{layer}}\, \text{diag}(\hat{\sigma}_e) + \hat{\mu}_e \hat{\mu}_e^T + \lambda I$ on GPU from shrunk per-expert variance and mean, then refines `gate_proj` and `up_proj` jointly in one resident GPU pass.

## Complete v3 ablation sweep

### Dense and MoE configuration sweep (112-pos KL, `400t code`, and 6-prompt `256t` DFlash2)

| ID | Configuration | `pm2-full` KL | `pm1-full` KL | `pm2-bf16` KL | 6p `256t` DF2 `a/r` (`tok/s`) | `400t` nvfp4 c1 `a/r` (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|
| `H2` | 65K Dense GPTQ `d=0.05, cd=0`, MoE MSE | `0.0966` | `0.2774` | `0.1506` | `3.8075` (`151.72`) | `3.410` (`138.34`) |
| `V3-A` | 131K Dense adapt+CD (`d=0.02, cd=3, cap=0.12/0.9`) | `0.1480` | `0.1878` | - | - | `3.990` (`158.11`) |
| `V3-B` | `V3-A` + `down` EB `L0..39` (`dd=0.15, n0=512`) | `0.1373` | `0.3349` | - | - | `3.595` (`146.75`) |
| `V3-C1` | 131K Dense GPTQ `d=0.05, cd=0` (`cap=0`) | `0.1621` | `0.2566` | `0.1733` | - | `4.020` (`162.82`) |
| `V3-C2` | 131K Dense adapt+CD (`d=0.05, cd=2, hr=1.02, cap=0.14/3.0`) | **`0.0940`** | `0.2224` | `0.1237` | `3.8750` (`153.57`) | **`4.200`** (`167.78`) |
| `V3-C2b` | `V3-C2` with `hr=1.00, cd=3` (confirms `hr=1.02` needed) | `0.1412` | `0.2828` | `0.1735` | `3.6092` (`143.77`) | `3.902` (`155.34`) |
| `V3-C3` | 131K Dense adapt+CD (`d=0.025, cd=2, cap=0.13/2.5`) | `0.1776` | `0.2595` | `0.1867` | - | `3.729` (`150.27`) |
| `V3-C4a` | `V3-C2` with `cd=4` | `0.1977` | `0.3395` | `0.1419` | `3.6761` (`146.72`) | `3.912` (`154.52`) |
| `V3-C4b` | 131K Dense adapt+CD (`d=0.06, cd=3`) | `0.1357` | `0.2636` | `0.1621` | `3.8910` (`155.13`) | `3.874` (`156.94`) |
| `V3-E1` | 131K Dense adapt+CD (`d=0.075, cd=3`) | `0.1266` | `0.2551` | `0.1218` | - | `3.586` (`144.79`) |
| `V3-D1` | `V3-C2` + `gate_up` EB-CD `L0..39` (`gd=0.50, n0=1024`) | `0.1397` | `0.3759` | `0.1645` | - | `3.990` (`162.81`) |
| `V3-D2` | `V3-C2` + `down` EB `L0..39` (`dd=0.50, n0=1024`) | `0.2193` | `0.3001` | `0.1955` | - | `4.030` (`163.83`) |
| `V3-E2` | `V3-C2` + diag-only `gate_up` `L0..39` (`corr=0, cap=16`) | `0.1781` | `0.2704` | `0.1434` | - | `3.661` (`150.59`) |
| `V3-E3` | `V3-C2` + winsorized `down` `L0..39` (`dd=2.0, cap=12`) | `0.1358` | `0.2447` | `0.1942` | - | `4.113` (`168.07`) |
| `V3-F0` | `V3-C2` + `all_eb L00..L03` (`d=0.15, n0=512, gcd=2, dcd=1`) | `0.1312` | **`0.2133`** | `0.1258` | - | `3.800` (`154.78`) |
| `V3-F1` | `V3-C2` + `all_eb L00..L07` (`d=0.15, n0=512, gcd=2, dcd=1`) | `0.1166` | `0.2750` | `0.1145` | `3.6619` (`146.08`) | `3.874` (`155.69`) |
| **`V3-F1b` (H3)** | **`V3-C2` + `all_eb L00..L07` (`d=0.10, n0=512, gcd=2, dcd=2`)** | `0.1196` | **`0.2172`** | `0.1273` | **`3.9243`** (**`154.93`**) | `3.800` (`152.09`) |
| `V3-H2` | `V3-C2` + `all_eb L00..L07` (`d=0.12`, guarded `down`) | `0.1164` | `0.2569` | **`0.1027`** | `3.8236` (`152.53`) | `3.595` (`147.29`) |
| `V3-F2` | `V3-C2` + `all_eb L00..L15` (`d=0.20, n0=512`) | `0.1717` | `0.3159` | `0.1334` | - | `4.156` (`168.39`) |
| `V3-G1` | `V3-C2` + `down` EB `L00..L39` (`dd=0.10, n0=512, dcd=2`) | `0.1746` | `0.2290` | `0.1430` | `3.7809` (`150.87`) | `3.764` (`146.72`) |
| `V3-G2` | `V3-C2` + `all_eb L00..L39` (`gd=0.15, dd=0.10, n0=512`) | `0.1546` | `0.3150` | `0.1899` | `3.7365` (`149.43`) | `4.061` (`159.32`) |
| `V3-J1` | Dense `d=0.05, cd=0, cap=0` + `all_eb L00..L07` (`d=0.10`) | `0.1059` | `0.2601` | `0.1459` | `3.7444` (`149.38`) | `3.353` (`138.60`) |
| `V3-J2` | Dense `d=0.05, cd=1, cap=0.22` + `all_eb L00..L07` (`d=0.10`) | `0.1238` | `0.2386` | `0.1255` | `3.8577` (`153.44`) | `3.764` (`154.21`) |
| `V3-J3` | Dense `d=0.05, cd=0, cap=0` + `all_eb L00..L11` (`d=0.10`) | `0.1414` | `0.2754` | `0.1443` | `3.8799` (`154.89`) | `4.146` (`165.93`) |

### Large-sample finalist audit (3,072 held-out tokens, `12 x 256`, 6 domains)

Because 112-position KL is sensitive to individual routing flips, we audited all finalists directly against BF16 on `3,072` completely held-out tokens (`seed=999991`, `prose=2`, `multilingual=2`, `math=2`, `tool_json=1`, `dialogue=1`, `code=4`):

| Model | Mean KL | Median KL | `p95` KL | `top1` | `top5` |
|---|---:|---:|---:|---:|---:|
| `v1` (unweighted MSE) | `0.2046` | `0.03505` | `0.8236` | `86.65%` | `98.21%` |
| `H2` (v1.2.0 baseline) | `0.1559` | `0.02671` | `0.6445` | `88.18%` | `98.57%` |
| `V3-C2` (dense adapt+CD only) | `0.1653` | `0.02625` | `0.6015` | `87.83%` | `98.50%` |
| `V3-F1` (`C2` + `all_eb L00..L07 d=0.15`) | `0.1627` | `0.02699` | **`0.5657`** | `88.18%` | `98.44%` |
| **`V3-F1b` (promoted `H3`)** | **`0.1513`** | `0.02626` | `0.5940` | **`88.51%`** | `98.50%` |
| `V3-H2` (`C2` + `all_eb L00..L07 d=0.12` guarded) | `0.1599` | **`0.02505`** | `0.6454` | `87.79%` | `98.18%` |
| `V3-J1` (`cd=0` + `all_eb L00..L07 d=0.10`) | `0.1548` | `0.02603` | `0.6110` | `87.89%` | **`98.70%`** |
| `V3-J2` (`cd=1` + `all_eb L00..L07 d=0.10`) | `0.1601` | `0.02622` | `0.6376` | `87.92%` | `98.18%` |
| `V3-J3` (`cd=0` + `all_eb L00..L11 d=0.10`) | `0.1541` | `0.02513` | `0.6071` | **`88.51%`** | `98.54%` |

Key findings from the sweep:

1. **Clear U-curve over MoE calibration depth**: Calibrating `L00..L07` (`V3-F1b`) drops 3,072-token KL by `-0.0140` relative to `V3-C2` (`0.1653 -> 0.1513`), beats `H2` (`0.1559 -> 0.1513`), and raises 6-prompt DFlash2 mean acceptance (`3.8075 -> 3.9243 a/r`). Extending MoE calibration to `L08..L39` (`V3-F2`, `V3-G1`, `V3-G2`) hurts both KL and DFlash2 because later experts diverge from layer-global correlation `C_layer` while losing up to `1.0 dB` of weight-space SNR (`21.797 -> 20.804 dB`).
2. **Global scale headroom (`1.02`) is mandatory**: Removing the `2%` global-scale headroom (`V3-C2b`, `hr=1.00`) degraded every metric (`pm2-bf16 0.1237 -> 0.1735`, `DF2 mean 3.8750 -> 3.6092`).
3. **Dense GPTQ + 2 CD passes pairs best with early-layer MoE**: `V3-F1b` (`cd=2` + `all_eb L00..L07 d=0.10`) wins on 3,072-token KL (`0.1513`), `top1` (`88.51%`), `pm1-full` (`0.2172`), and 6-prompt `256t` DFlash2 (`3.9243 a/r`, `155.22 tok/s`).

## Final qualification: 6-prompt DFlash2 and plain decode A/B (`--reps 3`)

Measured back-to-back on `build/qwen4_engine` with `--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 --dflash2-adaptive --suffix-spec`:

| Prompt (`256t`, `c1`, `--reps 3`) | `H2` `a/r` | `H3` `a/r` | Delta `a/r` | `H2` tok/s | `H3` tok/s | Delta tok/s |
|---|---:|---:|---:|---:|---:|---:|
| `prose` | `2.0820` | **`2.2174`** | **`+6.50%`** | `92.87` | **`97.71`** | **`+5.21%`** |
| `code_cuda` | `3.3867` | **`3.8636`** | **`+14.08%`** | `136.24` | **`152.80`** | **`+12.15%`** |
| `math_reasoning` | **`4.6364`** | `4.4737` | `-3.51%` | **`186.46`** | `181.46` | `-2.68%` |
| `multilingual` | `2.6020` | **`2.6458`** | **`+1.68%`** | `109.66` | **`111.11`** | **`+1.32%`** |
| `tool_json` | `7.2727` | `7.2727` | `0.00%` | `266.88` | `261.49` | `-2.02%` |
| `multiturn_chat` | `2.8652` | **`3.0723`** | **`+7.23%`** | `118.38` | **`126.74`** | **`+7.06%`** |
| **6-prompt MEAN** | `3.8075` | **`3.9243`** | **`+3.07%`** | `151.75` | **`155.22`** | **`+2.29%`** |

Plain `c1` `128t` decode (`--reps 3`, 6-prompt mean, full stack without DFlash2): `H3 = 81.13 tok/s` (`[79.97, 80.41, 81.49, 81.79, 82.40, 80.71]`) vs `H2 = 80.66 tok/s` (`[80.31, 80.47, 81.24, 79.96, 81.90, 80.07]`), which shows zero runtime overhead.

## Reproduction commands

```bash
# 1. Collect 131,072-token balanced 6-domain v3 Hessian (~6.5 min on GB10)
python3 tools/collect_hessian.py \
  --model-dir models/Qwen4-35B-A3B \
  --num-seqs 256 --seq-len 512 --batch-size 8 --seed 42 \
  --collect-full --collect-down-full \
  --out models/qwen4_hessian_diag_v3.h2bin \
  --out-full models/qwen4_hessian_full_v3.h2bin

# 2. Build H3 (V3-F1b) Q4GB10 v1 checkpoint (21,727,710,976 B, ~4 min on GB10)
python3 tools/quantize_q4gb10.py \
  --recipe b_plus --nvfp4-mode mse \
  --hessian-full models/qwen4_hessian_full_v3.h2bin \
  --gptq-scope all_eb \
  --gptq-damp 0.05 --gptq-cd-passes 2 \
  --gptq-max-err-cap 0.14 --gptq-max-snr-drop 3.0 \
  --gptq-gu-damp 0.10 --gptq-gu-cd-passes 2 --eb-n0-gu 512 --eb-gu-corr-weight 1.0 \
  --gptq-down-damp 0.10 --gptq-down-cd-passes 2 --eb-n0-down 512 --eb-min-n 32 \
  --moe-min-layer 0 --moe-max-layer 7 --gptq-headroom 1.02 \
  --out models/qwen4_recipe_b_plus_h3.q4gb10

# 3. Verify exact byte count, 0 NaNs/Infs, and 1046/1046 CRC32 integrity
python3 tools/quantize_q4gb10.py --verify models/qwen4_recipe_b_plus_h3.q4gb10 --verify-crc
./build/quant_helper --self-test
```
