# Native `sm_121a` CompileIQ `PtxasSearchSpace` Search & Validation Report (Inkling-2-Mini)

## Summary

We ran native `sm_121a` CompileIQ PTXAS compiler searches on `src/models/inkling2/kernels_moe.cu` — Inkling-2-Mini's hottest translation unit (~74% of `M=8` speculative `verify_ms`) — on an NVIDIA DGX Spark GB10 GPU (`sm_121a`, 48 SMs, 24 MiB L2, CUDA `13.5` `V13.5.37`, driver `580.173.02`) against `models/Inkling-2-Mini` at base commit `afce2db`.

- **Mandatory Debug-pack O0/O3 canary**: **PASSED** on `kernels_moe.cu` (`verify_ms`: baseline `44.524 ms`, `ptxas_opt0.acf` `62.019 ms` = `1.393x`, `ptxas_opt3.acf` `45.744 ms` = `2.74%` diff, distinct `.o` SHA256s, zero spills/warnings/ABI `CALL.REL`, and 100% exact token + microbench bit-hash parity). On `kernels_dense_quant.cu`, distinct `.o` SHA256s confirmed ACF injection, while O0 slowed end-to-end `verify_ms` by only `1.026x` (`44.371 ms` -> `45.510 ms`) because dense quantized projections are ~8% of total `M=8` `verify_ms`.
- **Native `sm_121a` search (`96` unique `PtxasSearchSpace(version="13.5")` evaluations: `48` `default` + `48` `att`)**: **0/96** candidates passed the strict zero-spill compile gate (`STACK:0 LOCAL:0`, zero compiler/ptxas warnings, zero ABI `CALL.REL`). Every candidate either spilled local stack memory (`79/96 = 82.3%`) or hit the CPU compile timeout (`17/96 = 17.7%`).
- **Statistical validation (`N=40` alternating AB/BA pairs, Welch's t-test + Cohen's `d`)**: Zero search candidates survived to ship. Validating the sole zero-spill Debug-pack reference ACF (`ptxas_opt3.acf`, SHA256 `1517b34c136d56fb`) across `N=40` alternating pairs confirmed statistical equivalence to native `-O3` (`+0.228%`, Welch `t = 1.644`, `p = 0.1042 >= 0.05`, Cohen's `d = 0.368`, CV `0.60%` vs `0.64%`, `REJECTED:p>=0.05`).
- **Recommendation**: **Do not ship any `.acf` file for `kernels_moe.cu`**. Native CUDA `13.5` `-O3` on `sm_121a` remains the production compiler configuration. The reusable harness lives at [`bench/inkling2/compileiq_inkling2.py`](../bench/inkling2/compileiq_inkling2.py).

## Environment & Toolchain Bootstrap

- **GPU**: `NVIDIA GB10`, compute capability `12.1`, driver `580.173.02`, 48 SMs, 24 MiB L2, 119.6 GiB LPDDR5X-8533 (clocks unlocked on shared host; alternating AB/BA ordering cancels thermal/DVFS drift).
- **Toolchain**: `/usr/local/cuda-13.5/bin/nvcc` and `/usr/local/cuda-13.5/bin/ptxas`, `release 13.5, V13.5.37`.
- **Search space catalog**: `NVIDIA/CompileIQ` release `search-spaces-2026.11.10`:
  - `PtxasSearchSpace(version="13.5", variant="default")`: `ptxas13.5_search_space.bin` (13,392 bytes, SHA256 prefix `e2de6b73e08b`).
  - `PtxasSearchSpace(version="13.5", variant="att")`: `ptxas13.5_att_search_space.bin` (9,712 bytes, SHA256 prefix `f3e626d09997`).
- **Self-test**: `/tmp/venv-compileiq/bin/python bench/inkling2/compileiq_inkling2.py --self-test` passed CUDA 13.3+ checks, both `13.5` search-space retrievals, Welch's t-test + Cohen's `d` + variance-trap synthetic assertions, and a 2-generation smoke `Search()`.
- **Hygiene**: CPU `nvcc` compiles and `cuobjdump` screening ran under `nice -n 19 ionice -c 3` with zero GPU lock; every GPU evaluation ran inside `/tmp/sparkles_gpu_ctl.py acquire --track inkling2 ... -- timeout --kill-after=10 <secs>`; all `/tmp/ciq_ink2_*` temp directories were removed in `finally` blocks.

## Mandatory Debug-Pack O0/O3 ACF-Injection Canary

We downloaded `booster-pack-debug.zip` (`booster-packs-2026.11.10`), verified its SHA256 against `SHA256SUMS.txt`, and ran `bench/inkling2/compileiq_inkling2.py --canary-only --target all` on `code_cuda` (`--dense-int8 --kv-fp8 --dspark-nvfp4 --no-suffix --greedy --max-tokens 64`).

| Target | Translation unit | Workload & metric | Baseline `-O3` | `ptxas_opt0.acf` | O0 ratio | `ptxas_opt3.acf` | O3 rel diff | O3 `STACK`/`LOCAL` | O3 `CALL.REL` | Distinct `.o` SHA256 | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `moe` | `src/models/inkling2/kernels_moe.cu` | `code_cuda` `M=8` `verify_ms` | `44.524 ms` | `62.019 ms` | `1.393x` | `45.744 ms` | `2.74%` | `0 / 0` | `0` | Yes (`913bb91d` / `96f0564f` / `75e74745`) | **PASS** |
| `dense_quant` | `src/models/inkling2/kernels_dense_quant.cu` | `code_cuda` `M=8` `verify_ms` | `44.371 ms` | `45.510 ms` | `1.026x` | `44.370 ms` | `0.00%` | `0 / 0` | `0` | Yes (`94876b46` / `9c29671e` / `71be308c`) | FAIL (`<1.05x` share of total) |

Isolated MoE microbenchmark (`44` NVFP4 + `4` MXFP8 layers) during the `moe` canary also confirmed direct PTXAS impact on both `M=8` and `M=1`:
- Baseline `-O3`: `M=8` NVFP4 `1.089 ms`, MXFP8 `1.886 ms` (`48L = 55.461 ms`) | `M=1` NVFP4 `0.136 ms`, MXFP8 `0.277 ms` (`48L = 7.073 ms`).
- `ptxas_opt0.acf`: `M=8` NVFP4 `1.283 ms` (`1.178x`), MXFP8 `2.088 ms` (`1.107x`) (`48L = 64.818 ms`, `1.169x`) | `M=1` NVFP4 `0.155 ms` (`1.143x`), MXFP8 `0.277 ms` (`48L = 7.927 ms`, `1.121x`).
- `ptxas_opt3.acf`: `M=8` NVFP4 `1.121 ms`, MXFP8 `1.927 ms` (`48L = 57.038 ms`) | `M=1` NVFP4 `0.150 ms`, MXFP8 `0.285 ms` (`48L = 7.731 ms`), with 100% exact token-ID and FNV-1a output hash parity.

## Native `sm_121a` Search Results (`kernels_moe.cu`)

Both `default` and `att` variants of `PtxasSearchSpace(version="13.5")` were searched with `IsoMultiProcessWorker` (`pool_size=24`, `max_evals=48`, 3 CPU compile workers). Any candidate emitting a compiler/ptxas warning, non-zero `STACK`/`LOCAL` in `cuobjdump -res-usage`, non-zero ABI `CALL.REL` in `cuobjdump --dump-sass`, or parity mismatch returned `INVALID_SCORE` immediately.

| Target | Variant (`13.5`) | Baseline `verify_ms` | Total evals | Zero-spill valid | Spill rejects | Compile timeouts | `CALL.REL` rejects | Parity rejects | Elapsed | Best valid score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `moe` | `default` | `44.339 ms` | `48` | `0` (`0.0%`) | `43` (`89.6%`) | `5` (`10.4%`) | `0` | `0` | `314.8 s` | none |
| `moe` | `att` | `44.432 ms` | `48` | `0` (`0.0%`) | `36` (`75.0%`) | `12` (`25.0%`) | `0` | `0` | `328.5 s` | none |
| **Total** | `default` + `att` | — | **`96`** | **`0` (`0.0%`)** | **`79` (`82.3%`)** | **`17` (`17.7%`)** | **`0`** | **`0`** | **`643.3 s`** | **none** |

### Root Cause of 0% Zero-Spill Survival (`cuobjdump -res-usage`)

Auditing the baseline `-O3` object (`build/models/inkling2/kernels_moe.o`) explains why TU-wide ACFs fail on `kernels_moe.cu` (mirroring Qwen4's `97.7%` spill-rejection finding in `docs/compileiq_sm121a_search_v1_4.md`):

- `kernels_moe.cu` packs >40 kernel instantiations into one translation unit with explicit `__launch_bounds__(128)` and inline `sm_121a` PTX (`mma.sync.aligned.m16n8k16`, `ld.global.nc.L1::no_allocate.L2::evict_first`, E2M1/E4M3 register unpack).
- Four hot kernels already sit at the exact **`REG:128`** ceiling with zero headroom:
  - `k_moe_nvfp4_w13_multitok<8>`: `REG:128 STACK:0 LOCAL:0`
  - `k_moe_nvfp4_w2_multitok<8, true>`: `REG:128 STACK:0 LOCAL:0`
  - `k_moe_mxfp8_w2_multitok<8, true>`: `REG:128 STACK:0 LOCAL:0`
  - `k_moe_mxfp8_w2_tc<64, false, false>`: `REG:128 STACK:0 LOCAL:0`
- Three additional `BM=64` kernels sit near the ceiling (`k_moe_mxfp8_w13_tc<64>` at `REG:118`, `k_moe_nvfp4_w13_tc_k128<64>` at `REG:110`, `k_moe_nvfp4_w2_tc_k128<64>` at `REG:107`).
- Applying a single TU-wide ACF forces any schedule, rematerialization, or unroll perturbation across all 40+ kernels simultaneously; adding even 1 live register to any of the four `REG:128` kernels immediately triggers a local-memory stack spill and fails the compile gate before touching the GPU.

## Alternating AB/BA Welch's t-Test Validation (`N=40` pairs)

Running `bench/inkling2/compileiq_inkling2.py --validate --target moe --results-csv /tmp/ciq_ink2_runs/moe_default_results.csv` confirmed `0/48` valid search candidates. To exercise and document the full alternating AB/BA Welch validation pipeline end-to-end against a zero-spill ACF, we also validated the Debug-pack `ptxas_opt3.acf` (`SHA256 1517b34c136d56fb`, `0` spills, `0` warnings, `0` ABI `CALL.REL`, 100% exact token-ID & FNV-1a output hash parity) across `N=40` alternating pairs (`warmup=3`, `alpha=0.05`) on the 48-layer `M=8` MoE workload (`m8_48l_ms`):

| Candidate | ACF SHA256 prefix | Trials (`N` pairs) | Baseline mean ± std (CV%) | Candidate mean ± std (CV%) | Mean gain | Welch `t` | Welch `p` | Cohen's `d` | Spread ratio | Spills / `CALL.REL` | Parity | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `ptxas_opt3.acf` | `1517b34c136d` | `40` | `55.187 ± 0.334 ms` (`0.60%`) | `55.061 ± 0.351 ms` (`0.64%`) | `+0.228%` | `1.644` | `0.1042` | `0.368` | `0.97x` | `0 / 0` | exact 100% | **REJECTED** (`p >= 0.05`) |

## Conclusion & Recommendations

1. **No `.acf` shipped**: Zero candidates passed the strict ship gate (`optimized.mean < baseline.mean`, Welch `p < 0.05`, Cohen's `d > 0.2`, spread ratio `<= 1.25x`, `STACK:0 LOCAL:0`, `0` warnings, `0` ABI `CALL.REL`, exact parity). Native CUDA `13.5` `-O3` on `sm_121a` stands as the verified baseline.
2. **Future per-kernel isolation**: Any future CompileIQ campaign on Inkling2 should split a single compute-heavy kernel (e.g., `k_moe_nvfp4_w13_tc_k256<8>` alone, which sits at `REG:72` with 56 registers of headroom) into its own `.cu` translation unit rather than applying a TU-wide ACF across `REG:128` sibling kernels.
3. **Tooling ready**: `bench/inkling2/compileiq_inkling2.py` supports `--self-test`, `--canary-only`, `--search`, `--validate`, and `--validate-acf` for future per-kernel or CUDA-toolkit-upgrade searches.
