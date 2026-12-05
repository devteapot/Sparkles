# Sprint 5A — Quality Audit, Decode Re-Baseline, `kd=1..7` Sweep, `nsys` Profiles & DFlash2 Tap A/B

**Branch:** `autoresearch/gb10-opt` | **Hardware:** NVIDIA DGX Spark (GB10, `sm_121a`, CUDA 13.5)
**Standard runtime flags:** `--ple-fp8-file models/qwen4_ple_fp8.bin --kv-fp8 --indexer-fp8`

---

## 1. P0 Stale-Residual Fix + 4 Hygiene Fixes (Commit `504c851`)

- **P0 Fix (`src/qwen4_engine.cu:2323-2333`)**: Removed the `all_logit_rows` conditional when `r_bf16_active == true` (`T > 32`) so all `T` rows of `d_R_bf16` are always converted back to FP32 `d_R` (`< 1 ms` per 4K chunk). Previously rows `0..T-2` retained stale layer-1 residuals, corrupting both MTP KV warm-up and `--eval-positions` quality evaluation. Also guarded `moe_nvfp4_elig` (`NE > 8`) and `attn_can_skip_f32` (`is_full_attn || (Hv == 32 && Dl == 128)`) for general synthetic configs.
- **Hygiene #1 (`src/main.cu`)**: When `--batch > 1` is combined with `--mtp`, `--dflash2`, or `--suffix-spec`, emits a clear warning to `stderr` and disables them *before* `qwen4_engine_load` so zero VRAM is wasted loading DFlash2.
- **Hygiene #2 (`src/qwen4_engine.cu`)**: Added explicit `if (P > eng->opts.max_ctx)` bounds guard in `qwen4_engine_generate`.
- **Hygiene #3 (`src/qwen4_engine.cu`, `src/qwen4_config.h`, `src/main.cu`)**: Added `fstat().st_size == hdr.file_size` validation, record table + per-record `data/block_scale/global_or_row_scale/transform` bounds checks, diagnostic `strerror(errno)` / short-read EOF logging in `pread_exact`, and opt-in `--verify-checksum` (multi-threaded slice-by-8 IEEE CRC32: verifies all 1,046 records of 21.7 GB Recipe B+ in `1.33s`; OFF by default so `2.76–3.03s` warm boot is unchanged).
- **Hygiene #4 (`Makefile`)**: Made `test: $(TEST_BIN) $(ENGINE)` and added `Makefile` as a prerequisite to all `.o` rules.
- **Validation**: `0` warnings, `0` `ptxas` local-memory spills, **7/7 parity tests PASS** (including new Test 7 exercising `T=40, E=2048, r_bf16_active=true` eval-positions + MTP warm-up + Hygiene #2/#3), **7/7 needles PASS**, 4K/8K/32K warm prefill = **`6,726.0 / 6,614.6 / 6,412.4 tok/s`** (within `-1.2% / +0.04% / -0.5%` of Sprint 4C `6,808 / 6,612 / 6,444`), and **`--mtp 1` recovered from `93.15` → `99.14 tok/s`** (+6.4%, `avg_accept = 1.825`, `128K mtp=1 = 95.13 tok/s` with exact token match vs `mtp=0`).

---

## 2. Official 112-Position Quality Gate: Recipe B+ vs Recipe B (Step 2 Decision)

Evaluated via `.venv-ref/bin/python bench/harness.py --mode quality` against `bench/ref_logits/` (full 248,320-vocab FP64 comparison against authoritative HF BF16 oracle):

### 2A. Production Default (`--prefill-mode 1`, 6,615 tok/s W4A8/NVFP4 prefill)

| Prompt (pos) | B+ KL | B KL | B+ ΔNLL / PPL | B ΔNLL / PPL | B+ Top-1 | B Top-1 | B+ Top-1∈5 | B Top-1∈5 | B+ Conf.Dis | B Conf.Dis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prose` (32) | 0.2853 | 0.2563 | -0.1212 / 0.8859 | -0.1776 / 0.8373 | 87.50% | 87.50% | **100.00%** | 93.75% | 2/27 | 0/27 |
| `code_cuda` (32) | **0.4536** | 0.5082 | +0.3205 / 1.3778 | +0.1647 / 1.1791 | **87.50%** | 75.00% | 100.00% | 100.00% | 4/26 | 4/26 |
| `tool_json` (32) | **0.1193** | 0.1955 | -0.3657 / 0.6937 | +0.0359 / 1.0366 | 90.62% | 90.62% | 100.00% | 100.00% | 1/29 | 1/29 |
| `qsa_boundary_2500` (16) | **0.1515** | 0.3362 | **-0.0088 / 0.9913** | +0.2601 / 1.2971 | **100.00%** | 93.75% | 100.00% | 100.00% | **0/16** | 1/16 |
| **Aggregate (112)** | **0.2524** | 0.3241 | **-0.0438 / 0.9571** | +0.0708 / 1.0734 | **90.18%** | 85.71% | **100.00%** | 98.21% | 7/98 | 6/98 |

### 2B. Diagnostic Comparison (`--prefill-mode 2`, exact BF16/FP32 prefill)

| Recipe | Mode-2 KL | Mode-1 KL | Fast-Prefill ΔKL | Mode-2 Top-1 | Mode-1 Top-1 | Mode-2 Top-1∈5 | Mode-2 Conf.Dis |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Recipe B+** | 0.2400 | **0.2524** | **+0.0124** | 90.18% | **90.18%** (0.0% drop) | 99.11% | 4/98 |
| **Recipe B** | 0.2248 | 0.3241 | +0.0993 | 90.18% | 85.71% (-4.5% drop) | 100.00% | 5/98 |

### Verdict: **Keep `Recipe B+` (`models/qwen4_recipe_b_plus.q4gb10`) as the default production model**
1. Under production `--prefill-mode 1`, Recipe B+ achieves **-22.1% lower KL** (`0.2524` vs `0.3241`), **+4.47 pts higher Top-1** (`90.18%` vs `85.71%`, including `100%` on `qsa_boundary_2500` and `+12.5 pts` on `code_cuda`), and **100.0% Top-1-in-Top-5 (112/112)**.
2. Recipe B+'s FP8 protection of `G_qkv`, `Q_kv`, shared experts, and boundary layers `L0/L1/L39` makes it virtually immune to fast W4A8/NVFP4 prefill quantization (`+0.0124` KL, `0.00%` top-1 drop), whereas Recipe B degrades by `+0.0993` KL and `-4.47%` top-1.
3. Under speculative decoding, Recipe B+'s cleaner activations yield higher MTP acceptance (`82.5%` vs `77.8%`, narrowing `mtp=1` speed to `99.14` vs `100.27 tok/s` — just 1.1%) and **higher DFlash2 speed on math & code** (`math_reasoning 132.68` vs `117.05 tok/s`). Offer Recipe B only as an optional `--fast-nvfp4` profile (+10% raw `mtp=0` decode).

---

## 3. 6-Prompt Decode Re-Baseline (`max_tokens=128`, 3 warm reps, Commit `504c851`)

| Prompt | B+ `mtp=0` | B+ `mtp=1` (`acc`) | B+ `df_adap+suf` (4-mean) | B `mtp=0` | B `mtp=1` (`acc`) | B `df_adap+suf` (4-mean) |
|---|---:|---:|---:|---:|---:|---:|
| `prose` | 77.28 | 90.92 (1.680) | 76.48 (1.671) | 84.62 | 93.66 (1.649) | 81.22 (1.775) |
| `code_cuda` | 77.42 | 100.25 (1.841) | 102.04 (2.396) | 86.28 | 100.28 (1.764) | 98.90 (2.190) |
| `math_reasoning` | 78.20 | 101.72 (1.853) | 132.68 (3.073) | 85.25 | 101.50 (1.775) | 117.05 (2.625) |
| `multilingual` | 77.95 | 96.09 (1.814) | 88.05 (2.066) | 84.22 | 101.82 (1.853) | 92.52 (2.100) |
| `tool_json` | 78.02 | 110.70 (2.000) | 127.87 (3.417) | 86.22 | 114.50 (2.000) | 139.06 (3.636) |
| `multiturn_chat` | 76.70 | 95.16 (1.764) | 86.60 (1.954) | 85.77 | 89.84 (1.628) | 91.46 (2.048) |
| **6-Prompt MEAN** | **77.59** | **99.14 (1.825)** | **102.29 (2.429)** | **85.39** | **100.27 (1.778)** | **103.37 (2.396)** |
| **128K Context (B+)** | **66.20** | **95.13 (2.000, EXACT)** | — | — | — | — |

---

## 4. Non-Adaptive DFlash2 `kd=1..7` Sweep (Recipe B+, `max_tokens=128`, 3 warm reps)

### 4A. Pre-Step-3 Baseline (`4-stream mean` tap, Commit `504c851`)

| `kd` | Mean `ms/cyc` | `prose` (`tok/s` / `acc` / `ms`) | `code_cuda` (`tok/s` / `acc` / `ms`) | `math_reasoning` (`tok/s` / `acc` / `ms`) | `tool_json` (`tok/s` / `acc` / `ms`) | 4-Prompt Mean |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.06 | 74.58 / 1.482 / 20.03 | 82.49 / 1.658 / 20.26 | 92.29 / 1.826 / 19.94 | 90.92 / 1.818 / 20.00 | 85.07 |
| 2 | 21.54 | **80.12** / 1.716 / 21.42 | 98.71 / 2.136 / 21.81 | 106.41 / 2.250 / 21.31 | 119.35 / 2.581 / 21.62 | 101.15 |
| 3 | 23.11 | 77.33 / 1.775 / 23.13 | 99.74 / 2.333 / 23.58 | 119.56 / 2.681 / 22.60 | 128.03 / 3.037 / 23.14 | 106.17 |
| 4 | 24.93 | 67.94 / 1.693 / 24.92 | **102.05** / 2.571 / 25.40 | 126.50 / 3.073 / 24.49 | 123.51 / 3.154 / 24.91 | 105.00 |
| 5 | 25.82 | 69.84 / 1.740 / 24.91 | 99.46 / 2.571 / 26.06 | **130.59** / 3.316 / 25.59 | 130.16 / 3.478 / 26.72 | 107.51 |
| 6 | 27.11 | 67.39 / 1.740 / 25.82 | 96.73 / 2.681 / 27.94 | 129.75 / 3.405 / 26.45 | **141.73** / 4.050 / 28.22 | **108.90** |
| 7 | 28.36 | 64.04 / 1.740 / 27.17 | 95.36 / 2.739 / 28.95 | 125.22 / 3.405 / 27.41 | 140.87 / 4.316 / 29.89 | 106.37 |

### 4B. Post-Step-3 (`post-MLP attn_hc d_mixed` tap — Calibration Data for Sprint 5B Step 4!)

| `kd` | Mean `ms/cyc` | `prose` (`tok/s` / `acc` / `ms`) | `code_cuda` (`tok/s` / `acc` / `ms`) | `math_reasoning` (`tok/s` / `acc` / `ms`) | `tool_json` (`tok/s` / `acc` / `ms`) | 4-Prompt Mean |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.90 | 79.82 / 1.587 / 19.89 | 90.29 / 1.800 / 20.10 | 91.16 / 1.800 / 19.90 | 101.53 / 2.000 / 19.70 | 90.70 |
| 2 | 21.41 | **86.19** / 1.841 / 21.36 | 111.29 / 2.396 / 21.53 | 114.69 / 2.423 / 21.30 | 138.12 / 3.000 / 21.45 | 112.57 |
| 3 | 23.09 | 78.48 / 1.800 / 23.12 | 132.95 / 3.073 / 23.30 | 123.97 / 2.800 / 22.77 | 172.53 / 4.000 / 23.18 | 126.98 |
| 4 | 24.69 | 78.75 / 1.954 / 24.81 | 132.39 / 3.256 / 24.60 | 136.83 / 3.316 / 24.43 | 188.77 / 4.824 / 24.93 | 134.19 |
| 5 | 25.76 | 77.92 / 1.954 / 25.08 | 142.01 / 3.629 / 25.55 | **138.53** / 3.500 / 25.47 | 212.09 / 5.857 / 26.94 | 142.64 |
| 6 | 26.97 | 74.96 / 1.954 / 26.07 | 137.22 / 3.706 / 27.22 | 138.32 / 3.600 / 26.23 | 235.00 / 6.833 / 28.37 | 146.38 |
| 7 | 27.86 | 73.20 / 1.954 / 26.69 | **145.11** / 4.064 / 28.23 | 136.60 / 3.706 / 27.34 | **274.28** / 8.000 / 29.17 | **157.30** |

*Measured cost curve for Sprint 5B Step 4 (`cost_ms[0..7]`): `{12.89, 19.90, 21.41, 23.09, 24.69, 25.76, 26.97, 27.86}` ms (note: `kd=5..7` are `0.8–1.3 ms` cheaper than the old `{..., 26.6, 28.1, 29.2}` table, and oracle per-prompt `kd` ceiling is `161.03 tok/s` across the 4 prompts!).*

---

## 5. `nsys` Profiles & Sprint 5B Gate Verdicts (Recipe B+, `mtp=0`)

### 5A. Short-Context 256-Step Decode CUDA Graph (`prose`, 927 graph nodes/step)
- **Uninstrumented `--cuda-graph-trace=graph` (253 steady steps)**: `gpu_wall = 13.019 ms`, `inter_step_gap = 0.063 ms`, `total = 13.081 ms` (`76.44 tok/s`).
- **Per-node `--cuda-graph-trace=node` (253 steady steps)**: `gpu_wall = 13.301 ms`, `active_gpu = 13.219 ms` (`sum_kernels = 14.727 ms`, `aux_stream overlap = 1.508 ms`), **`in_graph_gaps = 0.083 ms` (0.62%)**.

| Category / Kernel | Calls/Step | Short-256 (`ms/step`) | % Wall | 128K-32 (`ms/step`) | % Wall | Δ (128K − Short) |
|---|---:|---:|---:|---:|---:|---:|
| Dense Linear GEMVs (`gemv_kernel`, `gemv_nvfp4_2row`, `gemv_coop_row`) | 222 | 5.819 | 43.7% | 6.073 | 37.7% | +0.254 ms |
| MoE Routed + Shared (`gate_up`, `shared_gate_up`, `down_reduce_hc`) | 120 | 4.565 | 34.3% | 4.896 | 30.4% | +0.331 ms |
| Hyper-Connections (`hc_down_act_inject`, `gemv_shortk_fp8`) | 162 | 2.054 | 15.4% | 2.141 | 13.3% | +0.087 ms |
| Pruned LM Head (exact 4-plane Cauchy-Schwarz) | 7 | 0.943 | 7.1% | 0.857 | 5.3% | -0.086 ms |
| GDN Scan + `ab_proj_bf16` | 60 | 0.369 | 2.8% | 0.426 | 2.6% | +0.057 ms |
| **QSA Sparse Attention (`qsa_attention_kernel` + `merge`)** | **20** | **0.158** | **1.2%** | **1.172** | **7.3%** | **+1.014 ms** |
| **QSA Indexer Top-K (`qsa_idx_select_expand_kernel`)** | **10** | **0.008** | **0.1%** | **0.710** | **4.4%** | **+0.702 ms** |
| **QSA Indexer Score (`qsa_idx_score_decode_kernel`)** | **10** | **0.008** | **0.1%** | **0.333** | **2.1%** | **+0.324 ms** |
| **Weightless / Tiny Kernels (non-QSA-idx)** | **316** | **0.803** | **6.0%** | **0.967** | **6.0%** | **+0.164 ms** |
| — `moe_router_topk_warp_kernel` | 40 | 0.217 | 1.6% | 0.241 | 1.5% | +0.024 ms |
| — `hc_mix_rows_kernel` | 81 | 0.170 | 1.3% | 0.195 | 1.2% | +0.025 ms |
| — `hc_combine_and_norm_kernel` + `hc_norm_kernel` | 81 | 0.137 | 1.0% | 0.189 | 1.2% | +0.052 ms |
| — `gdn_conv_silu` + `gdn_prep` + `gdn_out_norm_gate` | 90 | 0.178 | 1.3% | 0.212 | 1.3% | +0.034 ms |
| — `qsa_attn_prep` + `qsa_block_key` + `ple_*` + `embed` | 24 | 0.101 | 0.8% | 0.130 | 0.8% | +0.029 ms |
| **In-graph inter-kernel gaps** | — | **0.083** | **0.6%** | **0.084** | **0.5%** | +0.001 ms |
| **Uninstrumented inter-step host/sync gap** | — | **0.063** | — | — | — | — |
| **GPU Step Wall (active + in-graph gaps)** | **927** | **13.301** | **100%** | **16.098** | **100%** | **+2.797 ms** |

*(Note: sum of individual kernels exceeds GPU wall by `1.51–1.56 ms` due to `aux_stream` overlap of shared MoE expert.)*

### 5B. Explicit Sprint 5B Gate Verdicts
1. **Sprint 5B Step 5 Gate (Short-Ctx Fusion — fuse ONLY if `>= 0.5 ms`)**:
   - **PASS (targeted fusion only)**: Total weightless kernels (`0.820 ms` incl. short QSA idx) + in-graph gaps (`0.083 ms`) = **`0.903 ms/step`** (`>= 0.5 ms` threshold!).
   - **Critical caveat**: CUDA Graph launch/sync overhead itself is negligible (`0.083 ms` in-graph + `0.063 ms` inter-step = `0.146 ms`). Do **not** chase graph gaps; instead fuse ONLY the top 3 high-ROI weightless pairs: `router GEMV + top-k` (`0.217 ms`), `HC up GEMV + hc_mix_rows` (`0.170 ms`), and `gdn_conv_silu + gdn_prep` (`0.131 ms`) = **`0.518 ms` directly addressable** (+2.5% to +4% decode!).
2. **Sprint 5B Step 6 Gate (128K Decode Optimization)**:
   - **STRONG GREEN LIGHT**: Combined QSA (`attention 1.172 ms` + `idx_select_expand 0.710 ms` + `idx_score 0.333 ms` + `prep/blkkey 0.075 ms`) = **`2.290 ms/step` (14.2% of 128K decode, 76% of the entire short→128K slowdown)**.
   - `qsa_attention_kernel` (`1.130 ms`) reads only `20 MB` of FP8 KV data across 10 layers (roofline = `0.080 ms` @ 250 GB/s → **14× below roofline** due to 8× redundant GQA K/V loads across 16 Q heads + scattered 128K gathers).
   - `qsa_idx_select_expand_kernel` (`0.710 ms`) is **2.1× slower than indexer scoring (`0.333 ms`)** due to single-CTA top-512 over 32,768 blocks.
   - Fixing GQA-8 shared K/V loading + multi-stage/threshold top-k directly targets **`1.84 ms/step`** (~+6–8 tok/s at 128K `mtp=0`, +10+ tok/s at 128K `mtp=1`).

---

## 6. Step 3 — DFlash2 Tap A/B Test (`d_mixed` vs 4-Stream Mean) — **MASSIVE KEEP!**

Tested 3 tap definitions on `Qwen4-35B-A3B-Dflash2` (`target_layer_ids = [19, 23, 27, 31, 35]`, Recipe B+, `max_tokens=128`, 3 warm reps):
- **Mode 0 (Baseline, matching `refs/seppia` & `refs/hyperflare-inference`)**: Post-MLP raw 4-stream mean `mean_s(R_cur[t, s, d])` at layer `il`.
- **Mode 1 (NEW — KEPT!)**: Post-MLP HC-mixed `d_mixed` (layer `il+1`'s `attn_hc` output, applying `hc_norm` + learned Hyper-Connection gating across the 4 streams of layer `il`'s output).
- **Mode 2 (Ablation — rejected)**: Post-attention HC-mixed `d_mixed` (layer `il`'s own `mlp_hc` output, before MoE).

### 6A. Initial 2-Prompt A/B (`kd=7`)
- `math_reasoning`: Mode 0 = `125.62 tok/s` (`avg_acc = 3.405`) | **Mode 1 = `137.37 tok/s` (`3.706`, +9.4%, EXACT)** | Mode 2 = `114.26 tok/s` (`3.073`, -9.0%, EXACT)
- `code_cuda`: Mode 0 = `97.99 tok/s` (`avg_acc = 2.739`) | **Mode 1 = `146.16 tok/s` (`4.064`, +49.2%, EXACT)** | Mode 2 = `63.81 tok/s` (`1.775`, -34.9%, EXACT)

### 6B. Full 6-Prompt Verification (Mode 1 vs Mode 0, Recipe B+, `max_tokens=128`, 3 warm reps)

| Prompt | `kd=7` Mode 0 (`tok/s` / `acc`) | **`kd=7` Mode 1 (`tok/s` / `acc`)** | `kd=7` Δ | `adap+suf` Mode 0 | **`adap+suf` Mode 1** | `adap+suf` Δ |
|---|---:|---:|---:|---:|---:|---:|
| `prose` | 65.63 / 1.740 | **73.31 / 1.954** | +11.7% | 76.47 / 1.671 | **85.94 / 1.954** | **+12.4%** |
| `code_cuda` | 98.34 / 2.739 | **145.01 / 4.064** | **+47.5%** | 102.22 / 2.396 | **142.67 / 3.528** | **+39.6%** |
| `math_reasoning` | 125.81 / 3.405 | **136.95 / 3.706** | +8.9% | 132.26 / 3.073 | **141.10 / 3.405** | **+6.7%** |
| `multilingual` | 77.20 / 2.100 | **100.66 / 2.739** | **+30.4%** | 87.97 / 2.066 | **109.28 / 2.739** | **+24.2%** |
| `tool_json` | 144.74 / 4.316 | **275.66 / 8.000** | **+90.5%** | 128.29 / 3.417 | **253.32 / 7.364** | **+97.5%** |
| `multiturn_chat` | 70.26 / 1.954 | **90.49 / 2.540** | **+28.8%** | 85.50 / 1.954 | **102.92 / 2.377** | **+20.4%** |
| **6-Prompt MEAN** | **97.00 / 2.709** | **137.01 / 3.834** | **+41.2%** | **102.12 / 2.429** | **139.20 / 3.561** | **+36.3%** |

- **32K Needle (`needle_32k_3codes`, `adap+suf`, Mode 1)**: **3/3 PASS**, `prefill = 6,272.8 tok/s`, **`decode = 93.42 tok/s`** (vs `83.98` before, **+11.2%**!).
- **Verdict: KEEP Mode 1!** Every single prompt (6/6) improved massively (`+6.7%` to `+97.5%`), `tool_json` achieved **literal 8.000/8.000 (100% draft acceptance on every cycle at `275.66 tok/s`)**, and `d_mixed` at layer `il+1`'s `attn_hc` is demonstrably the true normalized single-stream hidden state that `Qwen4-35B-A3B-Dflash2` was trained on (unlike the raw 4-stream mean used in `refs/seppia` and `refs/hyperflare-inference`).
