# Qwen4-35B-A3B GB10 Autoresearch Protocol

Autonomous optimization loop for single-host inference of `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10, `sm_121a`, 119.6 GiB unified LPDDR5X), combining `karpathy/autoresearch` discipline with `inference-optimisation-skill` measurement ground rules.

---

## 1. Setup & Scope

Read these files before running your first experiment:
- [`bench/THEORY.md`](bench/THEORY.md) — exact measured GB10 rooflines (`254.9 GB/s` `cudaMalloc` read, `223.2 GB/s` D2D copy, `368.6 TF` NVFP4, `0.53 µs/node` CUDA Graph) and Recipe C/B/A ceilings.
- [`bench/hf_math_audit.md`](bench/hf_math_audit.md) — verified HF `transformers==5.26.0` mathematical gotchas (`1+w` norms vs plain `linear_attn.norm`, GDN `j // 2` V-head pairing, QSA interleaved `[Q, gate]`, PLE `eos=248044`, QSA boundary at `pos=2051`).
- [`bench/harness.py`](bench/harness.py) — immutable verification & benchmark harness (**READ-ONLY**).
- [`docs/results_full.tsv`](docs/results_full.tsv) — tracked Qwen4 GB10 optimization ledger (and local untracked `results.tsv` for active runs).
- `src/models/qwen4/` (`qwen4_engine.cu`, `kernels_*.cu`, `dflash2.cu`, `qwen4_vision.cu`, `qwen4_kernels.h`) — your **mutable optimization targets**.

Create a fresh experiment branch (e.g., `git checkout -b autoresearch/<tag>`) and verify `bench/ref_logits/manifest.json` exists.

---

## 2. Hard Rules (Mutable vs. Immutable)

**What you CAN modify:**
- `src/models/qwen4/` (`qwen4_engine.cu`, `kernels_*.cu`, `dflash2.cu`, `qwen4_vision.cu`, `qwen4_kernels.h`) and `Makefile` compile flags if justified; always keep `-gencode arch=compute_121a,code=sm_121a` for SM121 block-scaled MMA!
- Everything inside the engine is fair game: CUDA Graph capture, vectorized 128-bit NVFP4/FP8 GEMV kernels, fused MoE gate+up+SwiGLU and down+reduce+HC-inject kernels, fused QKV/Z/A/B projections, L2 persisting cache pinning (up to 18 MiB), chunkwise parallel GDN prefill, cuBLASLt FP4/FP8 prefill, built-in MTP speculative decoding (`k=1..3` with 32K pruned draft head), FP8 KV cache, and SASS/register tuning for 48 SMs.

**What you CANNOT modify:**
- `bench/harness.py`, `bench/prompts.json`, `bench/oracle_bf16.py`, `bench/ref_logits/`, `bench/THEORY.md`.
- Never bypass `flock /tmp/qwen4_gpu.lock` or disable the unified-RAM watchdog (`112.0 GiB` cap).
- Never report a speed win without passing the quality gate for your active recipe (`C`/`B`/`A`).

---

## 3. Target Metric & Admission Gates

**3-Axis Scorecard (User-Approved):**
1. **`tok/s`**: Single-stream decode (`c1_decode_tok_s` as `% of Split-BW + Graph ceiling`), prefill throughput (`prefill_tok_s`), and cold startup (`load_s`).
2. **`context scaling`**: Long-context decode + prefill + exact retrieval (`32K` / `128K` needle pass).
3. **`concurrent sessions`**: Multi-session serving throughput (`c4` / `c8` / `c16`).

**Primary objective:** Maximize **median `c1_decode_tok_s`** (as `% of Split-BW + Graph ceiling` in `bench/THEORY.md`) without regressing prefill by >3% and while strictly passing quality & long-context gates:

| Recipe | No-MTP Split-BW+Graph Roof | MTP `k=1` (32K Draft) Roof | Max Forward KL | Max `|ΔNLL|` | Min Top-1 Agree | Needle Gate |
|---|---:|---:|---:|---:|---:|---|
| **C** (NVFP4 exp, FP8 dense/LM) | `80.72 tok/s` | `115.91 tok/s` | `≤ 0.005` | `≤ 0.005` | `≥ 98.0%` | `4/4` (boundary + 8K) |
| **B** (Primary: NVFP4 exp/GDN/QSA/S, FP8 HC/LM) | `100.34 tok/s` | `138.06 tok/s` | `≤ 0.010` | `≤ 0.010` | `≥ 97.0%` | `4/4` (boundary + 8K) |
| **A** (All NVFP4) | `117.71 tok/s` | `157.80 tok/s` | `≤ 0.030` | `≤ 0.030` | `≥ 95.0%` | `4/4` (boundary + 8K) |

**Simplicity criterion:** All else equal, simpler code wins. Reject +0.5% hacks that add 100 lines of brittle code; keep equal-speed simplifications that delete code.

---

## 4. Standard Commands

Redirect verbose output to `run.log` so you never flood context, then extract the `key: value` block with `grep`:

```bash
# 1. Build (must use -gencode arch=compute_121a,code=sm_121a)
make -j > run.log 2>&1

# 2. Quality parity gate vs BF16 HF oracle (full 248,320 vocab FP64 KL / dNLL / top-1)
.venv-ref/bin/python bench/harness.py --mode quality \
  --engine build/qwen4_engine --model models/qwen4_recipe_B.q4gb10 \
  --recipe B > run.log 2>&1
grep -E "^(quality_pass|kl_mean|delta_nll|ppl_ratio|top1_agree|confident_dis|flags):" run.log

# 3. Serialized benchmark (single or interleaved A/B control -> candidate -> control)
.venv-ref/bin/python bench/harness.py --mode bench \
  --engine build/qwen4_engine --model models/qwen4_recipe_B.q4gb10 \
  --recipe B --reps 6 --compare-control build/qwen4_engine.best \
  --log-tsv --kl-label "0.0042" --description "fused MoE gate+up+SwiGLU" > run.log 2>&1
grep -E "^(bench_ok|c1_decode_tok_s|prefill_tok_s|ceiling_pct|mem_peak_gib|ab_verdict|flags):" run.log

# 4. Long-context QSA sparse-attention needle gate (after major attention/KV/MTP changes)
.venv-ref/bin/python bench/harness.py --mode needle \
  --engine build/qwen4_engine --model models/qwen4_recipe_B.q4gb10 \
  --needle-ctx 8k > run.log 2>&1
grep -E "^(needle_pass|needle_score|mem_peak_gib):" run.log
```

---

## 5. `results.tsv` Format (Untracked by Git)

```tsv
commit	c1_tok_s	prefill_tok_s	kl_or_ppl	mem_gb	ceiling_pct	status	description
a1b2c3d	42.10	1850.0	0.0031	65.4	42.0%	keep	baseline Recipe B eager decode
b2c3d4e	74.85	1845.2	0.0031	65.4	74.6%	keep	full-step CUDA Graph + on-GPU PLE gather
c3d4e5f	74.60	1840.1	0.0031	65.4	74.3%	discard	split-K=4 on small HC down (overhead)
d4e5f6g	0.00	0.0	NAN	0.0	0.0%	crash	broken NVFP4 scale swizzle index
```

---

## 6. The Experiment Loop (LOOP FOREVER)

1. **Inspect state:** Check `git log -n 5`, `results.tsv`, and latest per-stage profile (`nsys profile --stats=true` or CUDA event breakdown).
2. **Pick ONE lever** with the highest `(ceiling_gap × likelihood)`:
   - Tier 1: `cudaMalloc` weight residency (`255` vs `165 GB/s`), full-step CUDA Graph, on-GPU PLE gather, on-GPU argmax/sampling.
   - Tier 2: 128-bit coalesced NVFP4/FP8 decode GEMV (`F2FP.F16.E2M1`), fused MoE gate+up+SwiGLU, fused MoE down+reduce+shared+HC-inject, fused QKV+Z+A+B.
   - Tier 3: Built-in MTP speculative decoding (`k=1..3`) with 32K pruned draft head, deduplicated verify experts, decode-style verify attention, O(1) recurrent rollback.
   - Tier 4: `cuBLASLt` NVFP4/FP8 prefill, grouped MoE prefill (`C=2048..4096`), chunkwise parallel GDN prefill.
   - Tier 5: SM121 tile/register/occupancy tuning (48 SMs, ≤64 regs/thread, 0 local spills, L2 persisting cache window).
3. **Edit** the target file under `src/models/qwen4/` with that single hypothesis.
4. **`git commit`** the candidate change.
5. **Build & Gate:**
   - Run `make -j`, then `--mode quality`. Fast-fail immediately on compile error, crash, NaN, looping, or gate failure (fix trivial typos, or log `crash` and `git reset --hard HEAD~1`).
   - Run `--mode bench --compare-control build/qwen4_engine.best`.
6. **Decide (`keep` vs `discard`):**
   - **Keep & advance branch** ONLY if `quality_pass == true`, `ab_verdict == PASS` (beats BOTH neighbouring controls `ctl_a` and `ctl_b` with no >3% prefill regression), and simplicity criterion holds. Copy `build/qwen4_engine` → `build/qwen4_engine.best`.
   - **Otherwise discard:** `git reset --hard HEAD~1` (leaving the untracked `results.tsv` row as permanent negative evidence!).
7. **Plateau escalation:** If 3 consecutive experiments land inside noise, run `nsys profile` + `cuobjdump -sass` on the hottest kernel to find the real DRAM-sector / register-spill / launch bottleneck before making the next edit.
8. **NEVER STOP** until manually interrupted or all levers within scope reach ≥85–90% of the measured GB10 roofline and pass the full 32K needle qualification gate (`--needle-ctx 32k`).

---

## 7. Sprint 28 Certified Milestone Summary

- **Locked Defaults:**
  - `PLEQ4LM1` 4-bit Block-32 Gaussian Lloyd-Max PLE (`10.13 GiB`, `-9.24 GiB` vs FP8).
  - `MOEI3GU1` Hybrid `3.67 bpw` `INT3-G128` Gate/Up on trunk `L2..L38` (`7.52 GiB`, FP32-acc `max_abs=4.65e-6`, `204–227 GB/s` GB10 BW, with `L0/L1/L39` protected on native `NVFP4 H2-GPTQ`).
- **Opt-In Levers:**
  - Clean-room MIT `Q4-DSpark-16` drafter (`1.30 GiB`, `1.27 ms/rd` single-pass `block_size=16`, zero PDL).
  - Phase-routed `<think>` Top-12 Eq. 4 (`SPARKLES_THINK_TOPK_MODE={1,2}`) + always-active `</think>` spec truncation.
  - `PCA-32` L2 exact-certificate greedy `lm_head` (`SPARKLES_LM_HEAD_PCA32=1`, `1024/1024` exact).
- **Certified Numbers:**
  - `128K c32` GPU alloc **`48.47 GiB`** (`-1.76 GiB` vs `v3.4.0` `50.23 GiB`), cold load `5.23s`.
  - SMB 55.7K Fidelity: **`1.323062` short** (`-0.0033` better than `v3.4.0`) / **`0.616859` 32K** (`nf=0`).
  - **`hard` n=32 `32/32` (`100.0%`, `+4` vs `v3.4.0` `28/32`)**, `hard-smoke c4/1536 12/12`, Vision E2E **`12/12`**, `512/512` code `Q2=0 vs 1`.
  - Speedups & thermals: `c1 code +16.3%..+19.9%`, `math +9.2%`, `json +8.7%`, `prose +4.0%..+7.8%`, `C2 +20.0%`, `C8 +6.8%..+10.3%`, Staggered C4 wall `-6.8%`, peak `70.3–80.2W / 81–82°C`.

### Sprint 28.1 Pre-Tag SMB Blocker Fix

- **Root Cause:** Compounding quantization drift from `PLEQ4LM1 + MOEI3GU1` on long greedy `<think>` rollouts and `B=4` DFlash2 acceptance.
- **Fix:** Restore exact `PLE_FP8` as default alongside `MOEI3GU1 L2..L38` (`max_t=32`, `SPARKLES_MOE_INT3_{FIRST_LAYER,END_LAYER,MAX_T}` controls); keep `PLE_Q4` (`PLEQ4LM1`) opt-in via `--ple-q4-file` / `SPARKLES_PLE_Q4=1` and automatic fallback when `qwen4_ple_fp8.bin` is absent.
- **Verified SMB 3-Lane Gate (`15/15` gates, ZERO regressions):** `code 189.43`, `prose 117.42 (+8.3%)`, `struct 293.88 (+3.2%)`, `C1 144.62 (+4.9%)`, `C2 212.16 (+8.9%)`, **`C4 320.64 (+8.9%..+10.3%)`**, **`C8 418.38 (+10.1%..+12.3%)`**, Fidelity `20.0/20` (`0.0000` delta), `71.0W / 83°C / 79.2 GiB` UMA.

---

## 8. Sprint 29 Certified Milestone Summary

- **Locked ON Defaults (100% Lossless / Fidelity-Improving):**
  - `HC_UP_V2=1` (`launch_hc_up_mix_prefill_fp8_tc_v2`), `MOE_DOWN_BN256=1` (`BM=128` adaptive), `QSA_SPARSE_OMMA=2` (`Q2T` all layers).
  - `AffQ4-b64` exact `top_k <= 64` sampled `lm_head` (`SPARKLES_LM_HEAD_AFFQ4=1`, `512/512` bit-exact `0.00e+00`, `-0.43 ms/step`).
  - `T=64` Suffix Big-Jump (`SPARKLES_DF2_SUFFIX_BIGJUMP=1`, `+11.9%` verbatim JSON copy, `lazy=0`).
- **Verified Opt-In / Negative Evidence:**
  - `Q4-DSpark-16` (`0.337 GiB`, `1.248 ms/rd`, all 4 acceptance bugs fixed, `15/15` gates, `+6.6%` structured `315.2`; kept opt-in while DFlash2 wins prose/concurrency).
  - `DENSE_1TERM` (`L8..31` / `L12..27` breached `32K` Fidelity cap `0.625` → opt-in `=0`).
  - `SPARKLES_DF2_COST_PROBE=0` & `CAL8=0` (startup cold-clock probe over-drafted `+24.8%`).
  - `SPARKLES_THINK_TOPK_MODE=0` (29D HARD NO-GO: `0/32` flips, `14/15` gates, `-3.2%..-16.8%`).
- **Certified 4-Lane SMB Gate vs Same-Day `v3.6.0`:**
  - `15/15` decode gates: `prose 118.74 (+2.43%)`, `struct 296.07 (+1.51%)`, `code 186.74` (parity), `C4 305.93`, `C8 405.93 (+0.90%)`.
  - Fidelity: **`Short 1.323035 (-0.0033 better)` / `32K 0.615661 (-0.0007 better)`** (`20.0/20`, `lossy: null`).
  - Cold Prefill: **`8K 9,202 (+2.23%) / 32K 8,932 (+2.33%) / 64K 8,712 (+2.80%) / 128K 8,500 (+2.61%) / 262K 8,258 (+2.75%)`**.
  - Thermals & stability: peak `81.7W / 85°C / 83.2 GiB` UMA, `lazy_caps=0`.

---

## 9. Sprint 30 Certified Milestone Summary

- **Locked ON Defaults (Zero Env Overrides):**
  - **Prefill Dispatch & Pre-Warmed Segmented Chunk CUDA Graphs** (`prefill_dispatch_opt.h`): `24` pre-warmed `pos0`-invariant graph segments (`8,951` nodes in `281.6 ms` startup warmup, `lazy_graph_captures == 0`), upfront VMM hoist, 7-bucket tail-`Tp` ladder, and zero inter-chunk sync via `PrefillControlRing`.
  - **4-Stream HC In-Place Fusion** (`kernels_prefill_hc.cu`, `kernels_nvfp4_prefill_2term.cu`): 256-bit `LDG/STG` + `L2::evict_first`/`evict_last`, `MUFU.TANH` sigmoid, bank-conflict-free SMEM; opt-in `SPARKLES_HC_L2_FUSED=1` 2-stream `T_strip=256` fusion.
  - **Fixed 1-Term MoE `down`** (`SPARKLES_MOE_1TERM_MODE=2`, `L2..L38`, `mid_scale2=0.125`, `BM=128`, `sm121_nvfp4_prefill.cuh`): resolved Blackwell TMA `CU_TENSOR_MAP_SWIZZLE_64B` 512B alignment bug in `Sm::p`, added opt-in clip-free `one_term_mid_scale2` & adaptive `1.0x-term` kernel.
- **Opt-In Levers:**
  - Clean-room SM121 TMA + `QMMA.16832` FP8 Dense Prefill GEMMs (`kernels_fp8_prefill_tc.{h,cu}`, `SPARKLES_FP8_TC_PREFILL=1`, `14/14` shapes up to `174.9 TFLOPS`).
- **Certified 4-Lane SMB Pre-Push Gate (`--effort low`, zero env overrides) vs Same-Day `v3.7.0`:**
  - **Cold Prefill (`+5.5%..+6.6%` across ALL 5 depths):** `8K` **`9,847 tok/s`** (`+6.57%`), `32K` **`9,537 tok/s`** (`+6.40%`), `64K` **`9,289 tok/s`** (`+6.32%`), `128K` **`9,087 tok/s`** (`+6.08%`), `262K` **`8,781 tok/s`** (`+5.51%`); Warm Replay TTFT `18/23/30/43/72 ms`.
  - **Decode (`15/15` gates, `0` `<think>` loops):** `code` **`192.2 tok/s`** (`+2.89%`), `prose` **`119.5 tok/s`** (`+0.93%`), `structured` **`294.9 tok/s`** (parity).
  - **Concurrency:** `C1 142.2`, `C2 212.8`, `C4 285.2–297.6` (`+3.6%..+8.1%`), `C8 407.7`.
  - **Fidelity:** **`20.0/20`, `lossy: null`, `0` non-finite** (`Short 1.325332`, `32K 0.618851`, both safely below `+0.012` / `0.015` cliff).
  - **Boot & Host Safety:** `8.13s` boot (`-2.02s`), mean `62.6W` / `85°C` / `83.75 GiB` UMA (`lazy_graph_captures == 0`, `term_rc == 0`).

---

## 10. Sprint 31 Certified Milestone Summary

- **Locked ON Defaults (100% Clean-Room MIT, Strictly `src/models/qwen4/*`, Zero Env Overrides):**
  - **Full `3.250 bpw` Routed MoE Decode (`MOEI3DN1`, `qwen4_moe_int3_down.bin`, `3.758 GiB`, `L2..L38`, decode/verify `T <= 32` only):** Streaming per-expert `H_down[e]` + Ledoit-Wolf shrinkage GPTQ (`tools/pack_moe_int3_down.py`, `-46.4%` H-MSE vs RTN across 37/37 layers, `cos = 0.99182`) paired with FP32-accumulated `INT3-G128` `exp_down` kernels (`kernels_moe_int3.cu`, `220.7–223.7 GB/s`, `1.34x–1.50x` vs NVFP4 `exp_down`, `-1.83 ms/37L` @ `T=16`).
  - **`C4` Solo-Tail & Serving Batch-DFlash2 Fixes (`qwen4_engine.cu`, `dflash2.cu`, zero scheduler edits):** `SPARKLES_SERVING_DF_SOLO_SWITCH=1` (`B >= 1` zero-sync `LM_HEAD_Q2` SWITCH eliminates `71–99 tok/s` solo straggler cliff on `slot > 0`), `SPARKLES_SERVING_BATCH_OVERLAP_RELAX=1` (preserves 1-round-ahead overlap through `4->3->2->1` drain), and `SPARKLES_SERVING_BATCH_PROBCAL=1` (online EWMA `batch_prob_cal in [0.82, 1.00]`).
  - **4-Stage Pipelined `MQ1-OMMA` Sparse QSA with 3-Bit-Mantissa `E4M3` V Unpack (`kernels_qsa.cu`, adaptive `pos0+t_off >= 4096`):** Zero union bloat (`1.00x` exact work), zero `__syncthreads()` in the main loop, `1.39 TB/s` sustained L2, scaling `1.20x–1.93x` from `32K` to `262K` while keeping exact `lossy: null` Fidelity.
  - **5 Lossless Decode Kernels + Block-64 Affine `Qwen4LmHeadQ2` (`kernels_decode.cu`, `kernels_lm_head_q2.{h,cu}`):** `gemv_fp8_tc_v8_n64_k128_splitk` (`+20.1%` live), `gemv_bf16_tc_v8_evict` (`2.01x`, `214 GB/s`), `gemv_skinny_bf16_parT` (`4.00x`), `gemv_fp8_tc_v8_n16_kw4_m1`, and Block-64 Q2 `lm_head` (`233.8 GB/s`, `-30.3 MiB` VRAM, `512/512` bit-exact, `fallback = 0`).
- **Opt-In / Negative Evidence Kept OFF:**
  - `SPARKLES_GDN_QKV_NVFP4_DECODE=0` (RTN NVFP4 on GDN `in_proj_qkv` tripped `14/15` decode gate).
- **Certified 4-Lane SMB Pre-Push Gate (`--effort low`, zero env overrides) vs Same-Day `v3.8.0`:**
  - **Decode (`15/15` gates, `0` `<think>` loops):** `code` **`203.33 tok/s`** (`+5.43%`), `prose` **`122.85 tok/s`** (`+3.35%`), `structured` **`321.22 tok/s`** (`+8.92%`).
  - **Concurrency:** `C1` **`154.93`** (`+9.50%`), `C2` **`235.50`** (`+9.33%`), **`C4` `324.50`** (`+11.69%, 0 tail drop`), **`C8` `421.31`** (`+5.81%`).
  - **Cold Prefill:** `8K` **`9,816`** (`+1.05%`), `32K` **`9,834`** (`+4.15%`), `64K` **`9,692`** (`+5.08%`), `128K` **`9,515`** (`+5.54%`), `262K` **`9,281`** (`+6.41%, -1.81 s`); Warm Replay TTFT `18/22/29/43/70 ms`.
  - **Fidelity:** **`20.0/20`, `lossy: null`, `0` non-finite** (`Short 1.325332`, `32K 0.620107 <= 0.6203`).
  - **Host Safety:** mean `63.0W / 85°C / 87.53 GiB` UMA (`lazy_graph_captures = 0`, `term_rc = 0`).


---

## 11. Sprint 32 Certified Milestone Summary

- **Locked ON Defaults (100% Clean-Room MIT, Zero Env Overrides):**
  - **`DENSEW4R1` (`B16-RHT` + `H2-GPTQ` `NVFP4` Dense Sidecar, `qwen4_dense_rht_nvfp4.bin`, `854 MiB`, `361` entries across `L2..L38`, auto-discovered next to `--model`):** `tools/pack_dense_rht_nvfp4.py` + `src/models/qwen4/kernels_dense_rht_nvfp4.{h,cu}` (`54/54` kernels `STACK:0 LOCAL:0`, `CALL.REL == 0`): ALL 12 dense families hit `cos = 0.99834–0.99991` W4A16.
    - **Decode/Verify (`SPARKLES_DENSE_RHT_DECODE_MASK=0xFE1`, uniform `T <= 32`):** `gdn_qkv`, `sh_gate/up` (fused `shared_gu_swiglu_rht16`), `sh_down`, and all 4 `hc_attn/mlp_down/up` projections across `L2..L38` (`209–237 GB/s`, `0.92 us` graphed `rht16`).
    - **Selective 1-Term `WHT-16` `OMMA.SF` Prefill (`SPARKLES_DENSE_RHT_PREFILL_MASK=0x003`, `L10..L38`, `33 MiB` `W_sf_T`):** `gdn_qkv | gdn_z` sharing ONE `launch_rht16_bf16_to_nvfp4_1term` quantizer per layer (`226.3 TFLOPS` `BN=128`, `0` extra CUDA Graph nodes: `8,951`).
  - **32K NLL Headroom Recovery & Lossless Prefill Compression (`kernels_qsa.cu`, `kernels_gdn_ple.cu`, `sm121_nvfp4_prefill.cuh`):** `MQ1-OMMA-P2T` (2-term FP8 `P` in `PV`, `35x` lower PV error -> cut `32K` NLL `-0.0040` before selective 1-term prefill), `qsa_idx_score_select_tiled16_v2_fp8_tc_kernel` (`1.87x`, `-58.6 ms` @ `32K`, bit-exact), 3-CTA `gdn_wy_gram_prep_wu_fused_f16`, `ple_gate`/`ple_conv_vec4`, `st_cs_zero_256b`.
  - **Lossless `DFlash2` + `T=2` Decode Shave (`dflash2.{h,cu}`, `kernels_decode.cu`, zero PDL):** Lowered TC batch routing `ROWS >= 4 -> ROWS >= 2` (`-1.32 ms` per `T=2` round) + `FP8 sk=2` (`269.4 GB/s`) + `T >= 2` HC TC fallback + 7 lossless `dflash2.cu` upgrades + calibrated `SPARKLES_DF2_COST_V39=1` default.
- **Certified 4-Lane SMB Pre-Push Gate (`--effort low`, zero env overrides) vs Same-Day `v3.9.0`:**
  - **Decode (`15/15` gates, `0` loops/caps):** `code` **`220.23 tok/s`** (`+6.35%`), `prose` **`134.10 tok/s`** (`+8.08%`), `structured` **`338.45 tok/s`** (`+4.95%`).
  - **Concurrency:** `C1` **`175.50`** (`+12.35%`, stream `192.69`), `C2` **`243.91`** (`+7.62%`), **`C4` `324.36`** (`+1.73%`), `C8` **`428.83`** (`stream 59.33 +3.3%`, peak `440.6`).
  - **Cold Prefill (breaks `10K+ tok/s`!):** `8K` **`10,005`** (`+1.59%`), `32K` **`10,069`** (`+2.31%`), `64K` **`9,997`** (`+3.80%`), `128K` **`9,814`** (`+2.81%`), `256K` **`9,670`** (`+4.03%`); Warm Replay TTFT `17/21/29/43/70 ms`.
  - **Fidelity:** **`20.0/20`, `lossy: null`, `0` non-finite** — **`32K 0.618406`** (`-0.0017` BETTER than `v3.9.0`!), `Short 1.326967`, `Overall 0.926479` (BETTER than `v3.9.0`!).
  - **Host Safety:** mean `64.2W` / peak `83.7W` (`-0.2W` lower peak than `v3.9.0`) / `86°C` / `89.42 GiB` UMA (`lazy_graph_captures = 0`, `term_rc = 0`).

---

## 12. Sprint 33 Certified Milestone Summary

- **Locked ON Defaults (100% Clean-Room, Zero Env Overrides):**
  - **33A (Prefill):** Bit-exact L2-hot `8 MiB` H-band-zero + exact `evict_w` MoE 1-term Down (`SPARKLES_S33A_MOE_OPT=1`, `1.19–1.30x` at `M=4096`), auto-`BN=256` WHT-16 prefill (`N >= 8192, M >= 3072`), `moe_router_topk_warp4_kernel`, plus wired per-family WHT-16 prefill min-layer controls & fused `GDN_OUT`/`QSA_O`/`SH_DOWN` RHT-16 quantizers (opt-in; `0x003 L10` locked default for strict Fidelity headroom).
  - **33B (GDN/QSA):** Bit-exact hardware-roof `gdn_scan_batch_decode_d128_{opt,smallb}` (`205–214.6 GB/s`, `L2::evict_first` preventing `240 MiB` GDN state from thrashing `24 MiB` L2 at `C4`/`C8`), `gdn_conv_silu_prep_f16_scaled_strip_w1` (`-23..27%`), `qsa_idx_score_batch_decode` (`-25..37%`), 4-warp `qsa_attn_prep`, `qsa_attn_merge_d256_vec4`, `MQ1-OMMA-P2T` untouched bit-exact.
  - **33C (Decode & DFlash2):** `MOEI3GU1`/`MOEI3DN1` raised from `T <= 32` to **`T <= 64`** (`C4`/`C8` batched verify stays on `220 GB/s` INT3 MoE), bit-exact `batch_df_gdn_{scan_verify,commit_recovery}_d128` (`-303 us/rd` @ `B=4`), 2-stage ping-pong `dflash2_pruned_pass1_topk_batch_1bit_kernel`, `v9` NVFP4 (`+5–12%`), `FP8 sk=2` (`+21–25%`), `lm_head_q2 MT=3` (`512/512` bit-exact), `single_damp` ON, `SPARKLES_DF2_BATCH_COST_V311` opt-in (`V39` batch table default).
  - **33D (Opt-in `Q4-DSpark-24` & OOB Clamp):** Clean-room Apache-2.0 `Q4-DSpark-24` (`98K` vocab, `block_size=24`, `photon_sink_pins=32`, bit-exact weight-shared batched `B=2..8` drafting) in `dspark16.{h,cu}`, plus `df_max_draft` OOB clamp in `qwen4_engine_generate`/`qwen4_engine_generate_batch` (`32/32` bit-exact, `0` OOB; `DFlash2` remains default).
- **Certified 4-Lane SMB Pre-Push Gate (`s33e2_final_4lane`, exact `v3.10.0` production server flags, zero env overrides) vs Official `v3.10.0` PR #157 (`d665603`):**
  - **Cold Prefill (`+2.9%..+4.0%`, breaking `10K` @ `256K`!):** `8K` **`10,220`** (`16 ms` replay), `32K` **`10,418`** (`10,476` cool, `22 ms`), `64K` **`10,301`** (`10,371` cool, `29 ms`), `128K` **`10,217`** (`10,297` cool, `43 ms`), `256K` **`9,997`** (`10,004–10,080` cool, `69 ms`).
  - **Fidelity (`20.0/20`, `lossy: null`, `0` non-finite — STRICTLY IMPROVED!):** `Short 1.32648` (`-0.0005` vs `v3.10.0`), `32K 0.61761` (`-0.0008` vs `v3.10.0`), `Overall 0.92582` (`-0.0007` vs `v3.10.0`).
  - **Decode (`15/15` gates, `0` `<think>` loops/caps):** `prose` **`134.80`** (`135.30` in `FINAL_S33_V3`, beating `#1` `134.7`), `structured` **`333.61`** (`338.13` cert, peak `342.3`), `code` **`210.78`** (`217.61` cert, peak `235.9`, med `5947t`).
  - **Concurrency:** `C1` **`175.23`** (stream `189.20`), **`C2` `234.72`** (`+14.7` vs official `v3.10.0` `220.0`, `235.73` cool), **`C4` `329.28`** (`333.21` cool, peak `340.0`), **`C8` `437.69`** (`445.66` cool, `462.85` peak in `FINAL_S33_V3`).
  - **Host Safety & QA Receipts:** mean `64.1W` / p95 `84.2W` / peak `85.1W` / `86°C` / `92.19 GiB` UMA, `lazy_graph_captures = 0 -> 0`, `prefill graph_segs=24, nodes=9469`, `SIGTERM rc = 0`, `0` stray procs; `0` warnings, `0` `libcuda.so`, `100% STACK:0 LOCAL:0`, `CALL.REL == 0`, `0` PDL in `dflash2.cu`/`dspark16.cu`, `test_qwen4_bpe` PASS, `test_m5_host 15/15`, `test_serving_engine 33/33`, `test_engine_parity 16/16`, `test_vision_server_e2e 12/12`, `512/512` Q2 bit-exact, `memcheck` 0 errors, `racecheck` 0 hazards (including 21-kns lean 35B).


---

## 13. Sprint 34 Certified Milestone Summary

- **Official `v3.11.0` PR #159 Baseline (`de8a5cd`):** `86.3` SparkIndex (`86.3282`, `0.0096` off `#3`), Cold Prefill `10,418 / 10,443 / 10,297 / 10,244 / 10,024`, Concurrency `C2 228.1 / C4 336.2 / C8 445.9`, Decode `212.38` GM (`prose 136.2`, `15/15` gates), Staggered C4 `14.18s`, Needles `24/24` in `169.92s`, Fidelity `20.0/20` (`Short 1.3265 / 32K 0.6176`).
- **Locked ON Defaults (100% Clean-Room, Zero Custom `SPARKLES_*` Env Overrides):**
  - **34A (Batched Lazy GDN & Sampled Suffix):** Bit-exact batched per-session ping-pong lazy GDN commit (`DFlash2BatchLazyGdnState`, `B=1..4`, CLI + Serving, eliminating `batch_df_gdn_commit_recovery` `-0.93..-1.25 ms/rd`), lossless sampled (`temp > 0`) suffix (`dflash2_suffix_lookup_sampled` + `dflash2_clear_draft_dists_session`); opt-in 4-Split-K draft attn / `V312` cost / `cal_sqrt` / scaled suffix (`V39` stays default after ablation showed `15/15` gates & higher GM).
  - **34B (Fused PLE & Batched QSA Verify):** 1-pass fused `launch_ple_gate_conv_fused_prefill` (`2.48x`, `-24.2 ms` @ `32K`, `-3.5W`), bit-exact `MQ1-OMMA-P2T` ping-pong + streaming hints & vectorized `ple_gather_batch`, `c1` `tree_single_session=true` QSA indexer fusion (`6.39x`) + batched `B=2..4, W<=8` QSA verify fusion (`idx_score` + `select_union` + `attention_batch_verify`, `attn_part_slots` raised `256 -> 512` un-clamping `splits_w=16` at `C4 W=8`).
  - **34C (2-Stream HC Overlap & Prescaled-FP16 MoE Down):** 2-stream CUDA-Graph-safe HC overlap (`T >= 1024`, `strip=512`, `+120..230 tok/s` @ `32K`), MoE `gate_up` `L2_PROMOTION_NONE` + prescaled-FP16 2-band MoE Down (`+295..345 tok/s` @ `32K`), bit-exact 16-warp/SM Dense 1-term `STG.256` (`267 TF`) + 2-term streaming store (`400 eff-TF`), fused single-pass `launch_gdn_ab_bf16_prefill_tc` (`HMMA.16816`).
  - **34D (Decode Trunk Compression, `-2.57..-3.17 ms/step` across `T=16..32`):** `MOEI3` zero-stack exact-FP32 `HMMA.16816` Down (`cnt>=3`) + hoisted hot-expert GU (`T>32`) + `float4` `reduce_hc_batch`, zero-splitK `FP8 v9_n32_kw2`, single-launch `BF16_32x2048` parT-block, `MT=4` fixes, coalesced `STG.E.U32` `Qwen4LmHeadQ2` + vectorized `uint4` fast-reject + single-pass `T=33..64` (`max_T=64`, `512/512` bit-exact).
- **Certified 4-Lane SMB Pre-Push Gate (`s34e_final_4lane`, zero custom `SPARKLES_*` env overrides, exact `v3.11.0` production server flags):**
  - **Decode (`15/15` gates, `0` caps/loops):** **`code 222.52`** (`+5.57%`, peak `236.2`), **`prose 136.96`** (`+1.60%`, beating `#1 ALDRISE 134.7`), **`structured 349.06`** (`+4.63%`, peak `354.3`), **Geomean `219.94`** (`+3.94%` vs `v3.11.0`, `+2.1%` vs `v3.10.0`).
  - **Concurrency:** `C1 170.42` (`+3.1%` vs same-day `v3.11.0`, R3 `177.4`), **`C2 246.65`** (`+5.08%`, R1 `253.8`), **`C4 345.80`** (`+5.02%`, **`103.22` stream `+13.3%`**, R3 `384.5`), **`C8 439.19`** (`59.91` stream, R3 `462.0`).
  - **Cold Prefill (`+3.4%..+5.8%`, `~11K` @ `32K`):** `8K 10,667` (`17ms` replay), `32K 10,940` (`11,082` isolated, `22ms`), `64K 10,649` (R1 `10,899`, `29ms`), `128K 10,813` (`43ms`), `256K 10,576` (`66ms` replay).
  - **Fidelity (`20.0/20`, `lossy: null`, `0` non-finite):** `Short 1.32687`, `32K 0.61932` (`<= 0.6200`), `Overall 0.92695`.
  - **Host Safety & QA Receipts:** `mean 65.2W`, `peak_temp 85°C`, `peak_uma 94.23 GiB`, `lazy_graph_captures = 0 -> 0`, `SIGTERM rc = 0`, `0` stray procs; `0` warnings, `0` `libcuda.so`, `100% STACK:0 LOCAL:0`, `0` PDL in `dflash2`/`dspark16`, `0` `CALL.REL` violations across 56 new kernels, `test_qwen4_bpe` PASS, `test_m5_host 15/15` PASS, `test_serving_engine 33/33` PASS, `test_engine_parity 16/16` PASS, `test_lm_head_q2` PASS, `512/512` bit-exact `T=1..64`, `test_vision_server_e2e 12/12` PASS, `memcheck` 0 errors, `racecheck` 0 hazards (unit tests + lean 35B `B=1` & `B=2`).


---

## 14. Sprint 35 Certified Milestone Summary

- **Official `v3.12.0` PR #162 Baseline (`fcdcfad`):** `87.7` SparkIndex (`#3` overall, `+1.4`, `0.2` behind `#2 Flux`), Staggered C4 `13.04s`, Decode `218.20` GM (`code 223.6 / prose 135.2 / struct 343.7`, `15/15` gates), Cold Prefill `10,623 / 10,521 / 10,639 / 10,685 / 10,464`, Concurrency `C2 228.6 / C4 338.4 / C8 439.0`, Fidelity `20.0/20` (`Short 1.3269 / 32K 0.6197`), Needles `24/24` in `163.44s`, Quality `10/12` in `197.7s`.
- **Locked ON Defaults (100% Clean-Room, Zero Custom `SPARKLES_*` Env Overrides):**
  - **35A (32K NLL Recovery, `ldmatrix` HC 2-Stream & L2 GDN Quant):** Layer-selective FP32 (`L2..L3`) + 4× tighter `prescale=0.5f` FP16 (`L4..L38`) MoE Down (fixing `v3.12.0`'s `±0.0026` 32K NLL swing & recovering `-0.00055` 32K NLL), `ldmatrix`-interleaved HC 2-stream, and L2-optimized `k_gdn_out_norm_gate_quant_nvfp4_2term` (exact `fast_sigmoid_f32` preserving `0.000000` token-0 parity).
  - **35B (Fast DFlash2 Split-K BF16-TC Attention & Draft Pipeline):** Single-kernel adaptive split-K + 8-token shared-KV SM121 BF16-TC DFlash2 attention (`SPARKLES_DF2_ATTN_FAST=1`, `3.70×` attn speedup -> `-0.437 ms` / `-28.6%` 1-step & `-0.744 ms` / `-24.9%` 2-step draft @ `ctx=2048`, `-0.44 ms` @ `B=2`, `-0.36 ms` @ `B=4`), BF16-TC `dflash2_supp_exact_fp8_kernel` (`2.30×`), `pass1_batch_1bit` unroll, pipelined `gate_up_swiglu` (`0` PDL).
  - **35C (QSA `C4`/`C8` `ldmatrix` Verify Overhaul & In-Register Prep):** QSA `C4`/`C8` verify overhaul (`ldmatrix.x4`/`.trans`, `ld_evict_first`, 128-bit `k1` indexer, exact 48-SM wave-quantized split-K -> `-24.0%` `C4-B4-W8`, `-21.1%` `C8-B8-K1=2`, `-41.5%` `C8-B8-W4`), single-pass in-register `qsa_attn_prep_prefill_f16`, plus opt-in `k_gdn_out_norm_gate_quant_nvfp4_2term_v2`.
  - **35D (`T=2..12` Trunk BW & Q2 CTA-Chunk Fast-Skip):** `T=2..12` zero-splitK `NVFP4 v10_n16_kw_m1` & `FP8 n16_kw4_m1`, `MT=3/4` split-K tuning, `Qwen4LmHeadQ2` CTA-chunk fast-skip (`-187 us` @ `T=64`, `512/512` bit-exact `T=1..64`), plus opt-in `launch_moe_int3_g128_down_reduce_hc_batch` (and offline sub-3 bpw analysis tool `tools/pack_moe_int3_g256_pilot.py` on `autoresearch/qwen4-gb10`).
- **Certified 4-Lane SMB Pre-Push Gate (`s35e_cert_v3_4lane` + isolated `s35e_cert_v3_pf`, zero custom `SPARKLES_*` env overrides, exact `v3.12.0` production server flags):**
  - **Decode (`15/15` gates, `0` loops/caps):** **`code 227.29`** (`+4.77` / `+2.14%`), **`prose 135.26`** (beats `#1 ALDRISE 134.7`), **`structured 347.37`** (`5/5`), **Geomean `220.21`** (`+0.27` vs `v3.12.0` local `219.94`, `+2.01` vs official `218.20`).
  - **Concurrency (ALL-TIME RECORDS):** `C1 161.62` (`172.8` str), `C2 241.23` (`132.0` str), **`C4 352.27`** (`+6.47` vs `v3.12.0`, `+19.73` / `+5.93%` vs same-day, `100.3` str), **`C8 461.34`** (**`+22.15` / `+5.04%`**, `62.23` str — beats `#1 ALDRISE 412.7`, `#2 Flux 440.8`, `#3 SparkQwen 447.5`!).
  - **Cold Prefill (`s35e_cert_v3_pf` uncontested / `4lane`):** `8K 10,882` (`10,711` 4lane, `16ms` replay), **`32K 11,178`** (`+238`, `21ms`), **`64K 11,093`** (`10,965` 4lane, `+444`, `27ms`), **`128K 10,954`** (`10,846` 4lane, `+141`, `41ms`), **`256K 10,702`** (`10,613` 4lane, `+126`, `67ms`).
  - **Fidelity (`20.0/20`, `lossy: null`, `0` non-finite — STRICTLY IMPROVED):** `Short 1.32687` (bit-exact), **`32K 0.61877`** (`-0.00055` better than `v3.12.0` `0.61932`), **`Overall 0.92665`** (`-0.00031` better).
  - **Host Safety & QA Receipts:** `mean 65.8W` (`<= 66W`), `peak_temp 85°C` (`<= 88°C`), `peak_uma 93.28 GiB` (`<= 105 GiB`), `lazy_graph_captures = 0 -> 0`, `SIGTERM rc = 0`, `0` stray procs; `0` warnings, `0` `libcuda.so`, `100% STACK:0 LOCAL:0` (1,110/1,110 kernels), `CALL.REL == 0` on all new kernels, `0` PDL in `dflash2`/`dspark16`, `test_qwen4_bpe` PASS, `test_m5_host 15/15` PASS, `test_serving_engine 33/33` PASS, `test_engine_parity 16/16` PASS, `test_lm_head_q2` PASS, `512/512` bit-exact `T=1..64`, `test_vision_server_e2e 12/12` PASS, `memcheck` 0 errors, `racecheck` 0 hazards (unit tests + lean 35B `B=1` & `B=2`).


---

## 15. Sprint 36 Certified Milestone Summary

- **Locked ON Defaults (100% Clean-Room, Zero Custom `SPARKLES_*` Env Overrides):**
  - **36A (`MOETRL1`, `2.675 bpw`):** Clean-room MIT 16×16 EXL3/QTIP trellis MoE decode (`trellis_format.h`, `kernels_moe_trellis.{h,cu}`, `tools/pack_moe_trellis.py`, `GU=2.5 bpw / DN=3.0 bpw`, `pmcgx-f16` codebook, shared per-layer hidden-side Hadamard sign vector, `H = XX^T` Block-16 Schur LDLQ, `-17.7%` bytes / `-2.0 GiB` VRAM vs `MOEI3`, auto-discovered `<model_dir>/qwen4_moe_trellis_{gu,dn}.bin` on `L2..L38` with clean fallback to `MOEI3`).
  - **36B (Fast `Q4-DSpark-24` + 100% Lossless Online-EWMA Dual-Drafter):** 8-token shared-KV adaptive Split-K BF16-TC attention + 2-stage 1-bit INT8-TC pruned 98K `lm_head` in `dspark16.cu` (`-0.840 ms` / `+35.4%`, `2.370 -> 1.530 ms @ ctx=2048`, `0` PDL); unclamped `kd <= 23` (`T <= 24`, pre-warmed `ds_verify` graphs), auto-discovered `<model_dir>/qwen4_dspark24` (`0.443 GiB`, `engram=0`), zero-prefill-overhead lazy tap sync, and per-session Online-EWMA promotion/demotion (`4.5/3`, `3.2/4`, `B>=2` stays on `DFlash2`).
  - **36C + 36D (Zero-NLL Prefill & `C4`/`C8` Polish):** `evict_first` `dst_fp8` + boundary-uncapped HC (`kernels_prefill_hc.cu`), GDN 2-token `conv_strip` prefetch + XOR-swizzled Gram/WU + `-25%` upper-tri MMA skip + `discard.global.L2` WY scratch (`kernels_gdn_ple.cu`), QSA 16-phase CTA block rotation + interleaved `Q2T`/`P2T` MMAs + `M=8192` split bugfix + extended `C4`/`C8` wave-quantized split-K (`kernels_qsa.cu`), keeping `QSA_OMMA=2` & `S35A_MOE_OPT=0` for `32K NLL = 0.61733`.
- **Certified 4-Lane SMB Pre-Push Gate (`cert_4lane` + isolated prefill, zero custom `SPARKLES_*` env overrides, exact `v3.13.0` production server flags):**
  - **Decode (`15/15` gates, `0` caps/loops — `+21.5%` GM jump!):** **`code 254.38`** (`+11.9%`), **`prose 148.94`** (`+10.1%`, beats `#1 ALDRISE 134.69` by `+14.25`), **`structured 505.37`** (`+45.5%`, beats `#1 ALDRISE 412.71` by `+92.66`), **Geomean `267.53`** (`+47.32` / `+21.5%` vs `v3.13.0` `220.21`).
  - **Concurrency (`+7.0%..+15.7%`, new `#1` anchor `8.00/8.00`!):** **`C1 180.87`** (`197.3` str, `+11.9%`), **`C2 273.42`** (`147.8` str, `+13.3%`), **`C4 407.42`** (`110.7` str, `+15.7%`), **`C8 493.75`** (`65.77` str, `+7.0%`).
  - **Cold Prefill (`cert_4lane` / isolated):** `8K 10,912` (`11,013` iso, `17ms` replay), `32K 11,004` (**`11,362` iso**, `20ms`), `64K 11,202` (`11,288` iso, `29ms`), `128K 11,108` (`11,120` iso, `42ms`), `256K 10,868` (`10,876` iso, `69ms`).
  - **Fidelity (`20.0/20`, `lossy: null`, `0` non-finite — STRICTLY IMPROVED!):** `Short 1.32687` (bit-exact), **`32K 0.61733`** (`-0.00144` better than `v3.13.0` `0.61877`), **`Overall 0.92583`** (`-0.00082` better).
  - **VRAM, Host Safety & Projected SparkIndex:** GPU alloc `59.92 -> 62.99 GB` (`-1.56 GiB` net vs `v3.13.0` even with Dual-Drafter loaded!), `peak_temp 85°C`, `peak_uma 91.36 GiB`, `decode+conc+fid mean 61.04W`, `lazy_graph_captures = 0 -> 0`, `SIGTERM rc = 0`, `0` stray procs; projected 7-lane SparkIndex 2.1 **`93.3–94.1`** vs `#1 ALDRISE V8.1` (`93.2` re-anchored).
  - **QA Receipts:** `0` warnings, `0` `libcuda.so`, `100% STACK:0 LOCAL:0` (1,072/1,072 kernels), `0` PDL in `dflash2`/`dspark16`, `test_qwen4_bpe` PASS, `test_m5_host 15/15` PASS, `test_serving_engine 33/33` PASS, `test_engine_parity 16/16` PASS, `test_lm_head_q2` PASS, `512/512` Q2 bit-exact, `64/64` cross-mode `MOETRL1` greedy parity, `memcheck` 0 errors, `racecheck` 0 hazards (unit tests + lean 35B `B=1` DFlash2/DSpark24 & `B=2`).

---

## 16. Sprint 37 Certified Milestone Summary (`origin/main`: `727151a` + `3502bd7`)

- **Locked ON Defaults (100% Clean-Room, Zero Custom `SPARKLES_*` Env Overrides):**
  - **37A (HC/MoE/Router/Shared-GU Prefill Fusion):** Default-ON double-buffered HC NQI v2 (`SPARKLES_HC_NQI_V2=1`, 3 barriers/tok vs 4, bit-exact, `-17 ms/32K`), 3-stage bit-exact MoE `gate_up_1term_3s<128u>` (`SPARKLES_S35A_MOE_OPT=2`) + fast `E<=256` bitonic build+scatter (`SPARKLES_S37A_MOE_BUILD_V2=1`), default-ON fused FP8 Shared Gate+Up+SwiGLU+Quant TC (`SPARKLES_SH_GU_TC_PREFILL=1`, `-10..-12.4 ms/32K`), and default-ON fused BF16 Router GEMM+Softmax+Top-K TC (`SPARKLES_ROUTER_TC_PREFILL=1`, exact Top-8, `0` NLL), plus opt-in single-kernel grid-stride TMA fused HC Down (`SPARKLES_HC_DOWN_TMA_FUSED`), fused HC Up+Post (`SPARKLES_HC_UP_POST_FUSED`), and outlier-clipped 1-term RHT-16 (`SPARKLES_RHT_1T_CLIP_RATIO`).
  - **37B (GDN Epilogue Discard & QSA Prefill Polish):** Fused epilogue L2 discard of dead WY scratch inside GDN recurrence (`kernels_gdn_ple.cu`, eliminating `3,840` standalone discard launches and cutting `-1,206` CUDA graph nodes `12,849 -> 11,643`), QSA gate `LDG.128` overlap behind Q RMSNorm/RoPE + paired NVFP4->E4M3/E5M2 unpack + zero-SMEM warp-shuffle/PRMT P-matrix transpose (`kernels_qsa.cu`), plus opt-in shared-KV exact-mask `MQ4-OMMA-P2T` (`SPARKLES_QSA_MQ4_P2T`) and `SPARKLES_GDN_CONV_V2`.
  - **37C (Zero-Sync `Q4-DSpark-24` Overlap & Fused/Graphed Batched `DFlash2` Commit):** Default-ON CUDA 13.5 Conditional `SWITCH` verify graph + 1-round-ahead async overlap for `Q4-DSpark-24` (`SPARKLES_DSPARK16_OVERLAP=1`, `0` PDL), fused 5-layer `dspark16` commit (`23 -> 4` launches, `SPARKLES_DSPARK16_COMMIT_FUSED=1`), fast 4-byte pinned `recommended_kd` readback, and default-ON fused + CUDA-Graphed batched `B=2..4` `DFlash2` commit (`SPARKLES_DF2_BATCH_COMMIT_{FUSED,GRAPH}=1`), plus opt-in Trellis-calibrated cost curves (`SPARKLES_DSPARK16_COST_TRELLIS`, `SPARKLES_DF2_BATCH_COST_TRELLIS`).
  - **37D (`MOETRL1` Decode/Prefill Polish, `LMHeadQ2` `T>8` CTA-Skip, & Cliff-Free `M=8192` Ladder):** `MOETRL1` decode polish + opt-in grouped-expert `MOETRL1` prefill pilot (`kernels_moe_trellis.{h,cu}`), `Qwen4LmHeadQ2` CTA-chunk fast-skip extended to `T > 8` (`512/512` bit-exact), and cliff-free `--prefill-chunk 8192` canonical tail ladder (`prefill_dispatch_opt.h`).
- **Certified 5-Lane SMB Pre-Push Gate (zero custom `SPARKLES_*` env overrides, exact production server flags, vs `v3.14.0` `ff34115`):**
  - **Decode (`15/15` gates, `0` caps/loops — NEW RECORD GM & structured!):** `code 253.52`, `prose 148.81`, **`structured 512.45`** (NEW RECORD vs `505.37`), **Geomean `268.39 tok/s`** (NEW RECORD vs `267.53`).
  - **Concurrency:** **`C1 181.28`** (`197.88` str, NEW RECORD), **`C2 276.79`** (NEW RECORD), **`C4 405.44`** (`112.64` str, `+29.81` same-day vs `375.63`), **`C8 492.36`** (`65.69` str).
  - **Staggered C4 (`3/3`, gap `0.60 s`):** **`12.32 s`** (`[12.22, 12.79, 12.32]`, `-0.32 s` vs `v3.14.0` `12.64 s`, `-0.72 s` same-day vs `13.04 s`).
  - **Cold Prefill (`--prefill-chunk 4096`):** `8K 11,016` (`17 ms` replay, `+104`), `32K 11,268` (`21 ms` replay, `+264`; isolated `11,296` @ `-4.4 W` / `-3°C`), `64K 11,188` (`29 ms`), `128K 11,089` (`42 ms`), `256K 10,869` (`70 ms`); `-1,206` CUDA graph nodes (`12,849 -> 11,643`). Plus cliff-free `--prefill-chunk 8192` verified via `prefill_dispatch_opt.h` ladder (`8K 11,252`, `32K 11,745`, `64K 11,690`, `128K 11,581`, `256K 11,323`, `32K NLL 0.618267`, `85°C`, `90.63 GiB`, `lazy=0`).
  - **Fidelity (`20.0/20`, `lossy: null`, `nf=0`):** **`Short 1.326873`** (bit-exact), **`32K 0.617997`**, **`Overall 0.926207`**.
  - **Host Safety & QA Receipts:** `boot 18.75 s`, GPU alloc `59.92 -> 62.99 GB`, `dec+conc+c4+fid mean 58.28 W` (`-2.76 W` vs `61.04 W`), `peak_temp 85°C`, `peak_uma 89.69 GiB`, `lazy_graph_captures = 0`, `SIGTERM rc = 0`, `0` stray procs; 8 cross-model targets `0` warnings, `0` `libcuda.so`, `100% STACK:0 LOCAL:0`, `CALL.REL == 0`, `0` PDL in `dflash2`/`dspark16`, `test_qwen4_bpe` PASS, `test_m5_host 15/15` PASS, `test_engine_parity 16/16` PASS, `test_serving_engine 34/34` PASS, `test_lm_head_q2` PASS, `512/512` Q2 bit-exact, `64/64` cross-mode `MOETRL1` greedy parity, `memcheck` 0 errors, `racecheck` 0 hazards (unit tests + lean 35B `B=1` & `B=2`).
- **GB10 TDP Ceiling Insight (Guidance for Sprint 38+):**
  - Sustained long-context cold prefill on GB10 operates near the board's thermal/TDP equilibrium (`85°C` ceiling). At `--prefill-chunk 4096`, Sprint 37's kernel fusions and graph-node reductions (`-1,206` nodes) convert largely into **energy/thermal headroom** (`-4.4 W` / `-3°C` on isolated `32K` and `-2.76 W` mean across decode+conc+c4+fid to `58.28 W`), limiting wall-clock prefill gains on already-saturated `4K` chunks unless **bytes-per-token or energy-per-token** drops significantly (e.g., higher arithmetic intensity via cliff-free `--prefill-chunk 8192` reaching `11,745 tok/s` @ `32K` within the same `85°C` envelope, or DRAM/L2 traffic compression in prefill). Future prefill sprints should target **energy/DRAM-byte reduction** (fewer bytes moved per token) and **chunk-8192 / compute-efficiency wins**, rather than micro-shaving already-TDP-throttled `4K` compute kernels.


---

## 17. Sprint 38 Certified Milestone Summary (`origin/main`: `c97d2c3` + `8f1f410`)

- **Locked ON Defaults (100% Clean-Room, Zero Custom `SPARKLES_*` Env Overrides):**
  - **38A (MoE `bn128_16w` + Co-Scheduled Build-and-Quant & Opt-In `MOETRL1` Prefill):** Default-ON `SPARKLES_S35A_MOE_OPT=8` (`bn128_16w` 2-CTA/SM) + co-scheduled `k_qwen4_moe_build_and_quant_x_1term_e256` (`SPARKLES_S38A_FUSED_BUILD_QUANT=1`, bit-exact `0` bit-diff, `-13.6 ms/32K` @ `M=4096`, `-27.3 ms/32K` @ `M=8192`); opt-in `MOETRL1` FP8-TC V7 prefill launcher (`SPARKLES_MOE_TRELLIS_PREFILL=0`).
  - **38B + 38E (Single-Buffered FIFO HC TC Scratch & TMA HC Fusion):** Default-ON single-buffered FIFO TC scratch (`SPARKLES_HC_SHARED_TC_BUF=1`, bit-exact) across both Attn-HC (`kernels_prefill_hc.cu`) and MoE-HC (`kernels_nvfp4_prefill_2term.cu`), plus opt-in TMA fused HC-Down (`SPARKLES_HC_DOWN_TMA_FUSED=4/5/6`), HC-Up+Post (`SPARKLES_HC_UP_POST_FUSED=2/3/4`), and MaxL1 NQI v3–v5.
  - **38C (Upgraded 1-Term NVFP4 Dense GEMMs & Per-Layer `DenseRhtPrefillLayerPolicy`):** Upgraded 1-term NVFP4 Dense GEMMs (`BN256-3S` + `16W-v2` + empirical `AUTO` dispatch, `1.45–1.57×` vs 2-term, `-24..-32%` Joules/GEMM, `100%` bit-exact) + coalesced tiled WHT-16 quantizers + per-layer `DenseRhtPrefillLayerPolicy` (`legacy` 44t default for `6/6 <= 0.6190` 32K NLL safety, opt-in `pareto` / `pareto_61` / `pareto_hi`).
  - **38D + 38E (Fused GDN `Conv+Gram+WY Prep` & L2-Hot QSA `MQ1`):** Default-ON transparent fused GDN `Conv1D+SiLU+L2Norm + Gram + WY Prep` (`SPARKLES_GDN_FUSE_PREP_WY=1`, `-1,034` CUDA graph nodes `11,643 -> 10,609`, `-36.4 ms / -1.64 J/32K`, `0.00e+00` bit-exact; exact 4-barrier FP32 PLE accumulation preserved) + adaptive L2-hot QSA `MQ1` (`SPARKLES_QSA_MQ1_SCHED=3`), plus opt-in exact-intersection `MQ2-OMMA-P2T` (`SPARKLES_QSA_MQ2_P2T=0`) and fixed `MQ4-P2T`.
  - **38E Bonus (Constrained JSON Schema Vocab Bitmask):** Wired `Qwen4Backend::set_slot_vocab_mask` (`caps_.has_vocab_mask = true`, `k_qwen4_apply_vocab_bitmask`, zero-overhead unmasked fast path, `lazy = 0`, verified on `test_serving_engine 34/34` and live 35B `response_format: json_schema`).
- **Certified 5-Lane SMB Pre-Push Gate (zero custom `SPARKLES_*` env overrides, exact production server flags, vs `v3.15.0` `3502bd7`):**
  - **Decode (`15/15` gates, `0` caps/loops):** `GM 266.59` (`code 252.52 / prose 148.27 / structured 506.07`).
  - **Concurrency:** `C1 179.02` (`195.57` str), `C2 275.14`, **`C4 405.69`** (NEW RECORD, `+18.51` same-day), **`C8 491.98`** (`r1` **`496.52`** NEW RECORD).
  - **Staggered C4 (`3/3`):** **`12.75 s`** (`r1` **`12.58 s`**, R1 `12.10 s`, beats same-day `S37E` `12.98 s` by `-0.23..-0.40 s`).
  - **Cold Prefill (`--prefill-chunk 4096`, strict win on ALL 5 depths vs `v3.15.0`):** **`8K 11,057`** (`17 ms`, `+41` / `+149` same-day), **`32K 11,360`** (`21 ms`, `+92` / `+170` same-day), **`64K 11,250`** (`30 ms`, `+62` / `+449` same-day), **`128K 11,157`** (`43 ms`, `+68` / `+102` same-day), **`256K 10,909`** (`67 ms` `-3 ms`, `+40` / `+71` same-day); **`-1,034` CUDA graph nodes** (`11,643 -> 10,609`). Plus `--prefill-chunk 8192` probe: **`11,420 / 11,813 (R3) / 11,774 / 11,627 / 11,399 tok/s`** (`85°C`, `92.0 GiB`, `lazy = 0`).
  - **Fidelity (`20.0/20`, `lossy: null`, `nf = 0`):** **`Short 1.326873`** (bit-exact), **`32K 0.618959`** (`r1: 0.617952`, `6/6` reps `<= 0.6190`), **`Overall 0.926751`**.
  - **Host Safety & QA Receipts:** `62.33 W` mean (`dec+conc+c4+fid`), `85°C` peak, `89.25 GiB` peak UMA, `lazy = 0 -> 0 -> 0`, `SIGTERM rc = 0`, `0` stray procs; 8 cross-model targets `0` warnings, `0` `libcuda.so`, `1,848/1,848 STACK:0 LOCAL:0` (`3,370/3,370` across all 4 models), `CALL.REL == 0`, `0` PDL in `dflash2`/`dspark16`, `test_qwen4_bpe` PASS, `test_m5_host 15/15` PASS, `test_engine_parity 16/16` PASS, `test_serving_engine 34/34` PASS, `test_lm_head_q2` PASS, `512/512` Q2 bit-exact, `64/64` cross-mode `MOETRL1` parity, `memcheck` 0 errors, `racecheck` 0 hazards (unit + lean 35B `B=1` & `B=2`).
- **GB10 Prefill Floor Physics (Guidance for Sprint 39+):**
  - After Sprint 38's kernel/graph compression (`-1,034` more graph nodes to `10,609`), sustained `32K` cold prefill on GB10 is now bounded by three exact physical floors:
    1. **MoE weight-streaming DRAM floor:** **`708 ms`** @ `--prefill-chunk 4096` -> **`476 ms`** @ `--prefill-chunk 8192` -> **`~310 ms`** @ `--prefill-chunk 16384` (amortizing routed MoE expert weight reads across larger chunk sizes).
    2. **4-stream Hyper-Connections residual `R` BF16 bandwidth floor:** **`522 ms`** at BF16 -> **`~265 ms`** if the 4-stream residual `R` is compressed to FP8/MXFP8 (subject to strict `32K` Fidelity `<= 0.6190` gating).
    3. **Inter-chunk synchronization floor:** **`128 ms`** across chunks.
  - Breaking decisively past `12K+ tok/s` on GB10 therefore requires attacking those three physical byte/sync floors directly (chunk-size scaling `8K -> 16K`, HC `R` bandwidth compression, and eliminating inter-chunk sync) rather than further micro-optimizing already-floor-bound compute kernels.


---

## 18. Sprint 39 Certified Milestone Summary (`origin/main`: `3a18a82` + `7e64a79`)

- **Locked ON Defaults (100% Clean-Room, ZERO Custom `SPARKLES_*` Env Overrides, NO `--prefill-chunk` CLI Flag):**
  - **39A (Authorized Qwen4-Only `8192u` Solo Prefill Default & `T = 8191` Segment Graphs):** Added `BackendCapabilities::default_solo_prefill_chunk` (`4096u` default) and `BackendFactory::default_solo_prefill_chunk()` with `!prefill_chunk_explicit` resolution in `src/sparkles_server.cpp` so Qwen4 defaults to solo prefill chunk `8192u` (`SPARKLES_QWEN4_DEFAULT_PREFILL_CHUNK` override; `+470..+531 tok/s` across `32K..256K`, `-1.56 W`; `m5`/`inkling2`/`glimmer` remain `4096u` and `mixed_prefill_quantum` remains `256`), expanded canonical `Tp` ladder to 9 buckets (`64..16384`), and pre-warmed `T = T_cap - 1 = 8191` segment CUDA Graphs (`SPARKLES_PREFILL_GRAPH_TM1=1`, `48` segs / `40,334` nodes, `0` extra VRAM, `lazy = 0`).
  - **39B (Zero-VRAM Compressed `B32-INT8` HC Residual `R`, `L4..L36`):** Compressed the 4-stream Hyper-Connections residual stream `R` to Block-32 INT8 (`1.0625 B/elem`, `-46.9%` R DRAM traffic, sliced inside idle `eng->d_R` at zero extra VRAM) across interior trunk layers `L4..L36` (`66/78` BF16 HC passes; `L0..L3` & `L37..L39` remain exact BF16), saving `-123..-154 ms/32K` & `-6.9..-10.0 J` (`10/10` isolated `32K` NLL reps `<= 0.6196`, mean `0.61828`; `18/18` `32K` 2-hop needles PASS).
  - **39C (Race-Free Async Inter-Chunk Handoff & QSA Prefill Upgrades):** Default-ON race-free 4-hunk async inter-chunk handoff (`ev_pt_h2d_done[MAX_BATCH_SESSIONS]` page-table H2D guard + `PrefillControlRing` drain + `!want_head` sync elision, `SPARKLES_ASYNC_PREFILL_CHUNK=1`, `+89..+190 tok/s` across `32K..256K`) + bit-exact QSA `tiled16_v2` `OPT_V3` (`-6.6 ms`) & `qsa_attn_prep_prefill_f16` `WARPS_CTA=8` (`-1.3 ms`), plus opt-in 2-tile interleaved `MQ2-P2T` (`SPARKLES_QSA_MQ2_P2T=0`).
- **Certified 5-Lane SMB Pre-Push Gate (ZERO custom `SPARKLES_*` env overrides, NO `--prefill-chunk` CLI flag, vs `v3.16.0` `8f1f410`):**
  - **Cold Prefill (`+700 to +957 tok/s` across ALL 5 depths — breaks `12.0–12.2K`!):** **`8K 11,969`** (`r2` **`12,014`**, `16 ms` warm `-1 ms`, **`+912..+957`**), **`32K 12,132`** (`r2` **`12,176`**, `20–21 ms` warm, **`+772..+816`**), **`64K 12,042`** (`r2` `11,950`, `27 ms` warm `-3 ms`, **`+700..+792`**), **`128K 11,905`** (`r2` **`11,912`**, `42–44 ms`, **`+748..+755`**), **`256K 11,645`** (`r2` **`11,667`**, `69–70 ms`, **`+736..+758`**).
  - **Staggered C4 (`3/3`, gap `0.584 s`):** **`12.60 s`** (`r2` **`12.52 s`**, `-0.15..-0.23 s` vs `v3.16.0` `12.75 s`).
  - **Decode (`15/15` gates, `0` caps/loops):** `GM 261.24` (`r2` **`265.49`**, `250.5 / 146.4 / 510.3`).
  - **Concurrency:** `C1 176.44` (`r2` `180.38`), `C2 271.66` (`r2` `273.00`), **`C4 403.81`**, **`C8 489.84`**.
  - **Fidelity (`20.0/20`, `lossy: null`, `nf = 0`):** **`Short 1.326873`** (bit-exact), **`32K 0.618163`** (`-0.00080` better than `v3.16.0`, `10/10` iso reps `<= 0.6196`, mean `0.61828`), **`Overall 0.926301`**.
  - **Needles 32K (2-hop):** **`6/6` in `10.0 s`** (`18/18` across 3 cert runs).
  - **Projected 7-Lane SparkIndex 2.1 (`leaderboard/build.py`):** **`91.6–91.8` @ `10/12` Quality** (Prefill pillar jumps **`12.5 -> 13.0`**), **`93.3–93.5` @ `11/12` Quality (`+0.5..+0.7` above `#1 ALDRISE V8.1 92.8`)**.
  - **Host Safety & QA Receipts:** `61.81 W` (`-0.52 W` vs `v3.16.0`), `86°C` peak (`r2 85°C`), `92.96–97.25 GiB` UMA (`<= 102 GiB`), `lazy = 0 -> 0 -> 0`, `SIGTERM rc = 0`, `0` stray procs; 8 cross-model targets `0` warnings, `0` `libcuda.so`, `3,400/3,400` `sparkles_server` & `1,878/1,878` `qwen4_engine` `STACK:0 LOCAL:0`, `CALL.REL == 0`, `0` PDL in `dflash2`/`dspark16`, `test_qwen4_bpe` PASS, `test_m5_host 15/15` PASS, `test_engine_parity 16/16` PASS, `test_serving_engine 34/34` PASS, `test_lm_head_q2` PASS, `512/512` Q2 bit-exact, `64/64` `MOETRL1` parity, live 35B `json_schema` PASS, `memcheck` 0 errors, `racecheck` 0 hazards (unit + lean 35B `B=1` & `B=2`).


---

## 19. Sprint 40 Certified Milestone Summary (`origin/main`: `3ab32eb` + `230eb30`)

- **Locked ON Defaults (100% Clean-Room, ZERO Custom `SPARKLES_*` Env Overrides, NO `--prefill-chunk` CLI Flag):**
  - **40A (`M = 8192` Fallback Elimination):** Bit-exact `W4_WSTAT` 2-term `gdn_out/qsa_o` (`388.6` raw FP4 TF), bit-exact `vec8` `L0` FP32 `R` reducer (`204.3 GB/s`), `d_attn_o` L2 discard, and `SPARKLES_MOE_DOWN_ACC_F16_END_LAYER=38` (keeping `L2..L38` 1-term MoE for bit-exact `Short 1.326873` and `16/16` parity).
  - **40B + 40E (HC TC Floor & Shared-Expert TC):** Default-ON `BM128_256T_S3` HC-Down (`SPARKLES_HC_DOWN_TMA_FUSED=11`, `1.34–1.77×` solo, `-6.4 ms`, `-1.44 W` across all 78 Attn-HC + MoE-HC sublayers, `exact_diff=0`) + double-buffered `hc_down_red`/`hc_post_pdl` + Shared-Expert 2-Pass SwiGLU `BM=96, 384T` (`mode=5` auto at `T >= 4096`) + default-ON `SPARKLES_SH_DN_TC_PREFILL=1` (`shared_down` FP8 TC replacing `nvjet`, `-5.67 ms/32K`).
  - **40C + 40E (GDN v2/v3 & `PAIRED_KV` QSA `MQ2-P2T`):** Default-ON 256T Dual-V-Head `gdn_conv_wy_gram_prep_wu_fused_f16_v3` (`SPARKLES_GDN_CONV_WY_MODE=3`, barriers `35 -> 11`, V-row L2 prefetch) + XOR-swizzled `3 CTAs/SM` 2-tile `S`-sharing `gdn_wy_recurrence_tc_f16_v2` (`SPARKLES_GDN_REC_V2=1`, **`-38.03 ms/32K`, `-3.17 J`**, `0.00e+00` bit-exact) + `MQ1` V-row prefetch (`-3.42 ms` @ `64K`) + default-ON `PAIRED_KV` `SPARKLES_QSA_MQ2_P2T=2` (**`-24.4 ms/32K`, `-5.31 J`**, auto `>40K` `MQ1` fallback, `5/5` iso `32K` reps `<= 0.6190`, mean **`0.61753`**).
  - **40D (Staggered C4 & `B = 4` Decode):** Default-ON `B=4` zero-barrier coalesced 1-bit INT8-TC `pass1_v2` (`SPARKLES_S40D_DF2_PASS1_V2=1`) + `B=4` zero-K-barrier `kw2_b4` (`SPARKLES_S40D_DF2_B4_KW2=1`, **`-28..-30%` `B=4` draft**, **`+8.6..+10.8%` `B=4` decode**, `0` PDL, `0` extra VRAM) + `MOETRL1` `GU` `cnt in [3..4]` 4-block staging + `dspark16` `stage2` software prefetch.
- **Certified 5-Lane SMB Pre-Push Gate (ZERO custom `SPARKLES_*` env overrides, NO `--prefill-chunk` CLI flag, 3 consecutive runs vs `v3.17.0` `7e64a79`):**
  - **Cold Prefill (`+252 to +470 tok/s` across ALL 5 depths!):**
    - `8K`: **`12,289–12,439`** (`16 ms` warm, **`+320..+470`**)
    - `32K`: **`12,444–12,501`** (`20–21 ms` warm, **`+312..+369`**)
    - `64K`: **`12,294–12,395`** (`28–30 ms` warm, **`+252..+353`**)
    - `128K`: **`12,177–12,229`** (`41–43 ms` warm, **`+272..+324`**)
    - `256K`: **`11,915–11,965`** (`68–69 ms` warm, **`+270..+320`**)
  - **Staggered C4 (`9/9` across 3 runs, ALL 3 medians beat `v3.17.0`):** **`12.165 s`** (best **`12.057 s`**, `r1 12.389 s`, `r3 12.308 s`, gap `0.577–0.587 s`, **`-0.36 to -0.44 s` faster**).
  - **Concurrency:** **`C4 417.81`** (`r1`, NEW ALL-TIME RECORD, `+14.0` vs `v3.17.0`, `112.74` str, peak rd `426.5`), **`C8 490.19`** (`r2`), `C2 273.18`.
  - **Decode (`45/45` gates = `15/15` × 3, `0` loops/caps):** `GM 262.0–264.0` (`struct 507.1`).
  - **Fidelity (`20.0/20`, `lossy: null`, `nf = 0`):** **`Short 1.326873`** (bit-exact), `5/5` iso `32K` reps `<= 0.6190` (**mean `0.61753`**), 8-rep combined mean `0.61844` (`r2 0.61916`, `r3 0.61990`).
  - **4-Depth 2-Hop Needles (`16K / 32K / 64K / 128K`):** **`24/24` (`100%`)** in **`138.5 s`** (`16K 5.77 s`, `32K 20.0 s`, `64K 39.17 s`, `128K 73.52 s`, `lazy = 0 -> 0`).
  - **Projected 7-Lane SparkIndex 2.1 (`leaderboard/build.py`):** **`91.8–91.9` @ `10/12` Quality** (only `-0.6` behind `#1 ALDRISE V8.1` re-anchored `92.5`; Prefill `13.2`, C4 `19.3`) / **`93.5–93.6` @ `11/12` Quality (`+0.8` static / `+1.1` re-anchored `#1 OVERALL`)**.
  - **Host Safety & QA Receipts:** `61.82–62.06 W`, `85–86°C`, `91.9–94.6 GiB` UMA, `lazy = 0`, `SIGTERM rc = 0`, `0` stray procs; 8 cross-model targets `0` warnings, `0` `libcuda.so`, `3,452/3,452` `sparkles_server` & `1,930/1,930` `qwen4_engine` & `726/726` `m5_engine` `STACK:0 LOCAL:0`, `CALL.REL == 0`, `0` PDL in `dflash2`/`dspark16`, `test_qwen4_bpe` PASS, `test_m5_host 15/15` PASS, `test_engine_parity 16/16` PASS, `test_serving_engine 34/34` PASS, `test_lm_head_q2` PASS, `512/512` Q2 bit-exact, `64/64` `MOETRL1` parity, live 35B `json_schema` PASS, `memcheck` 0 errors, `racecheck` 0 hazards (unit + lean 35B `B=1`, `B=2`, `B=4`).


---

## 20. Sprint 41 Certified Milestone Summary (`origin/main`: `1cefc9b` + `34c275d`)

- **Locked ON Defaults (100% Clean-Room, ZERO Custom `SPARKLES_*` Env Overrides, NO `--prefill-chunk` CLI Flag):**
  - **41A (Zero-NLL MoE Overhaul):** Default-ON `OPT_1T_STREAM_PP` on `L2..L38` (streaming non-tail `mid` + Ping-Pong `8 MiB` bands, `-15.9 ms`) + 2-CTA/SM 16w/SM 2-term `OPT_2T_3S16W_B8` on `L0/L1/L39` (`1.283×` faster / `-18.8 ms`, Test 9C bit-exact -> **`-34.7 ms/32K, -3.10 J`** Zipf); `44T` legacy dense RHT policy preserved for strict `Short 1.326873` bit-exactness & `<= 0.6190` `32K` NLL safety.
  - **41B + 41E (48-SM HC Co-Residency & FP8 TC Tuning):** 48-SM HC co-residency partition (`DRAM=36, TC=96` vs `32/64`) across BOTH Attn-HC (`kernels_prefill_hc.cu`) and MoE-HC (`kernels_nvfp4_prefill_2term.cu`), cutting `80L×32K` `B32-INT8` HC by **`-18.4..-21.2 ms`** (`0` bit-diff) + PDL `__syncthreads()` race fix + tuned FP8 TC `select_auto_tile` (active on `shared_down`).
  - **41C (GDN `conv_wy_v4`/`rec_v3` & Unified QSA `MQ2-P2T v2`):** GDN `conv_wy_v4` (`11 -> 9` barriers, warp-shuffle triangular inv) + `rec_v3` (`4 -> 3` barriers/chunk, in-reg `s_U` scaling -> **`-9.9..-11.4 ms/32K`**, `0.00e+00` bit-exact) + Unified QSA `MQ2-P2T v2` (`SPARKLES_QSA_MQ2_P2T=5`, `2K..256K+`: **`-13.2..-14.9 ms/32K`** + Head-Major `L2::256B` extending `MQ2` across `64K..256K` for **`~-50 ms` @ `64K`, `~-95 ms` @ `128K`, `~-250 ms` & `-2.86 J/ch` @ `256K`**).
  - **41D (Staggered C4 & `B=4`/`B=1` Decode Push):** `dflash2` `B=4` wave-balanced FP8 `split_k=4` (`-45.6 us/rd` draft, bit-exact, `0` PDL), `dspark16` 2-CTA/SM `s_max=16` (`-78.6 us/rd` draft, `0` PDL), `kernels_decode` bit-exact weight prefetch (`392.2 GB/s`), and `MOETRL1` `GU` `cnt in [5..8]` fast path (`-20 us` @ `T=20`).
- **Certified 5-Lane SMB Pre-Push Gate (ZERO custom `SPARKLES_*` env overrides, NO `--prefill-chunk` CLI flag, 2 consecutive runs vs `v3.18.0` `230eb30`):**
  - **Cold Prefill (`+235 to +336 tok/s` across ALL 5 depths!):**
    - `8K`: **`12,618 / 12,715`** (`15 ms` warm `-1 ms`; cold **`12,933`**)
    - `32K`: **`12,778 / 12,736`** (`20–21 ms` warm; cold **`12,953`**)
    - `64K`: **`12,684 / 12,644`** (`29 ms` warm; cold **`12,817`**)
    - `128K`: **`12,514 / 12,524`** (`42–43 ms` warm; cold **`12,550`**)
    - `256K`: **`12,262 / 12,234`** (`68 ms` warm; cold **`12,296`**)
  - **Staggered C4 (`3/3` × 2, gap `0.570–0.574 s`):** **`12.086 s / 12.100 s`** (`-0.21..-0.22 s` vs `v3.18.0` 5-lane `12.308 s`; isolated **`11.677 s`** beating `#1 ALDRISE 11.78 s`).
  - **Concurrency:** **NEW `C2` RECORD `278.53`** (`+5.4`), **`C4 413.78 / 413.13`** (`114.1` str), **`C8 490.25`**.
  - **Decode (`30/30` = `15/15` × 2, `0` loops/caps):** `GM 261.97 / 262.49`.
  - **Fidelity (`20.0/20`, `lossy: null`, `nf = 0`):** **`Short 1.326873`** (bit-exact!), 12-rep locked `32K` mean **`0.619013`** (`r2: 0.619997`, 5-rep iso `<= 0.6194` mean **`0.61798`**).
  - **4-Depth 2-Hop Needles (`16K / 32K / 64K / 128K`):** **`24/24` (`100%`)** in **`135.7 s`** (`-2.8 s` faster than `v3.18.0`, `lazy = 0 -> 0`).
  - **Projected 7-Lane SparkIndex 2.1 (`leaderboard/build.py`):** **`92.4` @ `10/12`** on hot 5-lane (`+0.5..+0.6` over Sprint 40's `91.8–91.9`, `-0.1` off re-anchored ALDRISE `92.5`; **`~93.3–93.5+` projected in cooler 7-lane cert**) / **`94.1` @ `11/12` (`+1.6` `#1`!)**.
  - **Host Safety & QA Receipts:** `61.94–62.01 W`, `85–86°C`, `92.9–96.2 GiB` UMA, `lazy = 0`, `SIGTERM rc = 0`, `0` stray procs; 8 cross-model targets `0` warnings, `0` `libcuda.so`, `3,477/3,477` `sparkles_server`, `1,955/1,955` `qwen4_engine`, & `726/726` `m5_engine` `STACK:0 LOCAL:0`, `CALL.REL == 0`, `0` PDL in `dflash2`/`dspark16`, `test_qwen4_bpe` PASS, `test_m5_host 15/15` PASS, `test_engine_parity 16/16` PASS, `test_serving_engine 34/34` PASS, `test_lm_head_q2` PASS, `512/512` Q2 bit-exact, `64/64` `MOETRL1` parity, live 35B `json_schema` PASS, `memcheck` 0 errors, `racecheck` 0 hazards (unit + lean 35B `B=1`, `B=2`, `B=4`).


---

## 21. Sprint 42 Certified Milestone Summary (`origin/main`: `a06c721` + `69f6e0f`)

- **Locked ON Defaults (100% Clean-Room, ZERO Custom `SPARKLES_*` Env Overrides, NO `--prefill-chunk` CLI Flag):**
  - **42A (C4 & `B=1`/`B=4` Decode Polish):** `dflash2.cu` `B=4` double-buffered SwiGLU + MT-interleaved MMA + coalesced 32B epilogues; `dspark16.cu` context-adaptive `active_splits` short-ctx fix + L2-preserving KV loads + bank-conflict-free XOR-swizzled `K_WARPS=4` FP8 GEMMs + coalesced 32B epilogues (`0` PDL in both drafters); `kernels_moe_trellis.cu` compact unified `cnt <= 8` SM121 `mma.m16n8k16` TC path for `GU`/`DN` with cross-`nt` prefetch (`gu_w2_max_t=8`, `dn_m8_max_t=12`).
  - **42B (Dense RHT, 2-Term NVFP4 & GDN Quant Prefill):** `kernels_dense_rht_nvfp4.{h,cu}` narrow 2D row-major snake swizzle `W4_3S` + `L2_PROMOTION_L2_128B` + `STG.256 L2::evict_first` (bit-exact); `kernels_nvfp4_prefill_2term.{h,cu}` narrow 2D snake swizzle `W4_SNKX` + `REG:64` `4 CTAs/SM` coalesced `STG.128` `k_gdn_out_norm_gate_quant_nvfp4_2term` (bit-exact).
  - **42C (TMA Router TC & HC Prefill):** Default-ON `launch_moe_router_bf16_topk_prefill_tma_tc` (`m10`, 4-stage TMA X / 2-stage TMA W fusing Softmax+Top-8, `0/8192` index diffs, wired in `qwen4_engine.cu` with clean fallback) + opt-in `hc_up_v4c` & `hc_nqi_l2_fused_v4` in `kernels_prefill_hc.cu` (steady-state optimal defaults preserved).
  - **42D (QSA Prefill & `B=4` Verify):** `kernels_qsa.cu` 0-hazard epoch-padded pair-independent `MQ2-P2T v2 m7`, CTA-coordinated parallel compaction + in-register warp-shuffle 512-elem bitonic sort in `tiled16_v2`, and warp-per-step `batch_verify_v2_nvfp4` + coalesced `merge_d256_split_u4` gated to `W > 4u` (**`2.09×` `B=4` QSA verify** while preserving `C8` `k1_kernel`).
- **Certified 5-Lane SMB Pre-Push Gate (ZERO custom `SPARKLES_*` env overrides, NO `--prefill-chunk` CLI flag, 2 consecutive runs vs `v3.19.0` `34c275d`):**
  - **Cold Prefill (`+251 to +431 tok/s` across ALL 5 depths, `16–70 ms` warm replay):**
    - `8K`: **`12,932 / 12,991`** (cool **`13,051`**)
    - `32K`: **`13,049 / 13,127`** (cool **`13,232`**)
    - `64K`: **`13,045 / 13,069`** (cool **`13,121`**)
    - `128K`: **`12,901 / 12,918`** (cool **`12,972`**)
    - `256K`: **`12,603 / 12,631`** (cool **`12,644`**)
  - **Staggered C4 (`3/3` × 2):** Run 1 **`12.017 s`** (gap `0.575 s`), Run 2 **`11.819 s`** (gap `0.560 s`, **`20.0/20.0`**!), cool **`11.763 s`** (vs `v3.19.0` `12.09 s` hot / `12.02 s` official).
  - **Decode (`30/30` = `15/15` × 2, `0` caps/loops):** Run 1 **`262.72` GM** (`242.0 / 146.8 / 510.6`), Run 2 `258.01` GM (`241.6 / 143.9 / 494.1`).
  - **Concurrency:** Run 1 `C4 382.56` / **`C8 493.38`**, Run 2 **`C4 409.34`** / `C8 479.42`.
  - **Fidelity (`20.0/20`, `lossy: null`, `nf = 0`):** **`Short 1.326873`** (bit-exact!), `32K` **`0.617866`** (R1) / **`0.619458`** (R2) (10-rep mean **`0.618964`**, strictly better than `#1 ALDRISE 0.6205`).
  - **4-Depth 2-Hop Needles (`16K / 32K / 64K / 128K`):** **`24/24` (`100%`)** in **`132.4 s`** (`-3.3 s` vs `v3.19.0`).
  - **Projected 7-Lane SparkIndex 2.1 (`leaderboard/build.py`):** **`92.7566` (`92.8`, R1) / `92.8560` (`92.9`, R2)** @ `10/12` Quality (**already surpassing `#1 ALDRISE V8.1` `92.7719` / `92.8` in hot 5-lane!**), **`94.42–94.52`** @ `11/12` Quality.
  - **Host Safety & QA Receipts:** `dec+conc+c4+fid` mean power **`60.72–60.99 W`** (**`-0.95..-1.22 W` cooler** vs `v3.19.0`), `85°C` peak, `92.41–98.12 GiB` UMA, `lazy_graph_captures = 0`, `SIGTERM rc = 0`, `0` stray procs; 8 cross-model targets `0` warnings, `0` `libcuda.so`, **`3,528/3,528` `sparkles_server`, `2,006/2,006` `qwen4_engine`, & `726/726` `m5_engine` `STACK:0 LOCAL:0`**, `CALL.REL == 0`, `0` PDL in `dflash2`/`dspark16`, `test_qwen4_bpe` PASS, `test_m5_host 15/15` PASS, `test_engine_parity 16/16` PASS, `test_serving_engine 34/34` PASS, `test_lm_head_q2` PASS (`512/512` Q2 bit-exact), `64/64` `MOETRL1` parity, live 35B `json_schema` PASS, `memcheck` `0` errors, `racecheck` `0` hazards (unit + lean 35B `B=1`, `B=2`, `B=4`).
  - **`.best` sha256s:** `qwen4_engine.best = b6c2a975938b886e1e2fe137cdf11a31e7cffbbe757317d39c93c0a1d7522ee5`, `sparkles_server.best = a4e4b81cb3092057a3b91e7d1a66be96798574e7482993ce533e0bbb7edcb994`.


---

## 22. Stage 3C Certified Milestone Summary (`origin/main`: `cad99d6` + `a06a833`)

- **Locked ON Defaults (100% Clean-Room, ZERO Custom `SPARKLES_*` Env Overrides, NO `--prefill-chunk` CLI Flag):**
  - **Boot UMA, Live `trim_kv_vmm()`, & `512K`/`1M` VMM KV Pool (`qwen4_engine.cu`, `qwen4_backend.cpp`, `qwen4_config.h`, `kernels_qsa.{h,cu}`):** Bit-exact tiny-ring `d_ik_cache` tail staging (`-2.74 GiB`), `VmmSlab`-backed per-slot states (`-2.33 GiB`), live `Qwen4Backend::trim_kv_vmm()` physical page reclamation (`63.2164 -> 59.8253 GB`, `-3.39 GB` GPU / `-3.19 GiB` host UMA after `512K`, exact return to boot), `-113` pruned redundant boot graphs (`warmup = 2.25 s`, `lazy = 0`), unconditional `POSIX_FADV_DONTNEED` (`+33..35 GiB` boot `MemFree`: `<10 -> 45.36 GiB`), and `139,264`-page `512K`/`1M` VMM KV pool (`32x1M` boot UMA `89.80 -> 80.49 GiB`, `-9.3 GiB`; net server `63.20 GiB` over `17.29 GiB` OS floor; `gpu_allocated_gb = 59.83 GB`).
  - **1M/C32 QSA & `MOETRL1` Scaling (`kernels_qsa.{h,cu}`, `kernels_moe_trellis.{h,cu}`):** `1M` 64-bit QSA audit + bin-0 guard fix + `uint4` `B=16/32` batch decode indexer (`-8%..-16%`); `MOETRL1` `T <= 256` cap + `T >= 32` 4-bucket LPT + `M_CHUNK = 32` `GU`/`DN` (`-8%` @ `T=32`, `-23.7%` @ `T=64`, `-16%` @ `T=96/128`, beating `pf_fp8` through `T=128`; `MOE_TRELLIS_MAX_BATCH_T = 128`).
  - **Exact `0`-KL `top_p`-Only `AffQ4-b64` + Zero-Sync Sampled Overlap (`kernels_lm_head_q2.{h,cu}`, `dflash2.{h,cu}`, `dspark16.cu`):** Exact `0`-KL `top_p`-only `AffQ4-b64` gate + `QWEN4_AFFQ4_FLAG_*` + `(V & 3u)` alignment guard (`64/64` exact live 35B `T=0.7, top_p=0.95`, `max_KL = 0.0000000`); zero-sync sampled `SWITCH` helpers + `preserve_lev = true` + 3 zero-sync sampled async overlap paths + lossless suffix `k_eff = 0` guard + FP64 RoPE (`2.99e-7` at `1M`) + `-87` net `CALL.REL` + `dspark16_commit_taps_session` `rows > 2048` WAW fix.
- **Single-Boot `32x1M` 2D Matrix (`--max-batch 32 --max-ctx 1048576 --prefix-cache-slots 8`, zero env overrides, peak UMA `<= 99.8 GiB`, peak temp `<= 85.0°C`, `lazy = 0`):**
  - `1M x C1`: `10,507–11,107 tok/s` cold prefill, `163.9 ms` (`6.36M tok/s`, `100%` hit @ `1,042,466` tok) warm replay, `102.1` greedy / `93.4` sampled (`91.5%` parity).
  - `512K x C1..C4`: `512K x C1` `11,585 tok/s` / `60.7 ms` warm / `172.7` greedy; `512K x C4` `11,206 tok/s` / `108.2 ms` (`19.03M tok/s`) warm / `260.1` greedy / `265.4` sampled (`102.0%` parity).
  - `short(256)` `C8 / C16 / C32`: `C8 510.5 / 481.9` (`94.4%`), `C16 714.1 / 687.0` (`96.2%`), **`C32 1,089.0 / 968.4 tok/s`** (`88.9%` steady / `97.1%` agg).
- **Zero-Regression Canonical 5-Lane SMB Pre-Push Gate (`16x270K`, zero env overrides) vs `v3.20.0` (`69f6e0f`, `#1` `93.2`):**
  - **Decode (`15/15` gates, `0` caps/loops):** `GM 262.49` (Run 1 `263.14`, `251.0 / 142.7 / 504.9`).
  - **Concurrency:** `C8 493.4` (peak `502.8`), `C4` peak `428.5`.
  - **Staggered C4:** `11.905 s` median (Run 1 `11.834 s`, max gap `0.550 s`).
  - **Cold Prefill (`8K..256K`):** **`13,203 / 13,288 / 13,256 / 13,099 / 12,825 tok/s`** (`15–73 ms` warm replay).
  - **Fidelity (`20.0/20`, `lossy: null`, `nf = 0`):** **`Short = 1.326873`**, **`32K = 0.617779`** (`-0.0018` better than `v3.20.0`).
  - **Host Safety & QA Receipts:** `16x270K` Boot UMA `79.78 GiB`, peak UMA `86.34 GiB`, peak temp `85.0°C`, `lazy = 0`, `SIGTERM rc = 0`, `0` stray procs; 4-backend `0` warnings, `0` `libcuda.so`, **`2,035/2,035` `qwen4_engine` & `3,708/3,708` `sparkles_server` `STACK:0 LOCAL:0`**, `0` PDL in drafters, `0` `CALL.REL` on new/modified kernels, `test_qwen4_bpe`, `test_m5_host`, `test_lm_head_q2` (19 gate + 9 `(temp, top_p)` exact 0-KL `AffQ4` + `512/512` Q2 bit-exact), `test_engine_parity 16/16`, `64/64` AffQ4 exact, live 35B `json_schema` PASS, 4-tool sanitizer (`memcheck` `0` errors, `racecheck` `0` hazards `B=1/2/4` lean 35B + unit, `synccheck`/`initcheck` `0` errors).
  - **`.best` sha256s:** `qwen4_engine.best = d9ea92760c9dc384a5622847e4a5fefb04c2fb7e839d7142286bccadec532456`, `sparkles_server.best = c17622d2b85ba95f49e1a819eb84c812dc84bc6e4b9e51207355e3ccdd142e64`.
