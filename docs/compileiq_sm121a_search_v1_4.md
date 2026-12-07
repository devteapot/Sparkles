# Native sm_121a CompileIQ PtxasSearchSpace search report

## Summary

We ran native sm_121a CompileIQ compiler searches across three compute-bound CUDA translation units in Sparkles (`src/models/qwen4/kernels_moe.cu`, `src/models/qwen4/kernels_qsa.cu`, and `src/models/qwen4/dflash2.cu`) on an NVIDIA GB10 GPU with CUDA 13.5 (`V13.5.37`, driver `580.173.02`) against `models/qwen4_recipe_b_plus_h2.q4gb10`, `models/qwen4_ple_fp8.bin`, and `models/Qwen4-35B-A3B-Dflash2` at base commit `d991d28`. Across 660 unique `PtxasSearchSpace(version="13.5")` evaluations, zero candidates passed the statistical ship gate (`optimized.mean < baseline.mean`, Welch `p < 0.05`, Cohen's `d > 0.2`, at most 25% `p5` to `p95` spread inflation, zero local-memory spills, zero warnings, zero ABI `CALL.REL`, and exact token-ID parity).

No `.acf` files were committed to `acfs/`, and `src/models/qwen4/model.mk` remains unchanged. The reusable search and validation script lives at `tools/compileiq_search.py`.

## Environment and toolchain bootstrap

We installed `compileiq 1.1.0`, `numpy`, `pandas`, and `scipy` into an isolated virtual environment at `/tmp/venv-compileiq` and verified all imports, CUDA toolkit versions, and release-backed search-space blobs.

- Host GPU: `NVIDIA GB10`, compute capability `12.1`, driver `580.173.02`.
- Compiler toolchain: `/usr/local/cuda-13.5/bin/nvcc` and `/usr/local/cuda-13.5/bin/ptxas`, `release 13.5, V13.5.37`.
- Release catalog: `search-spaces-2026.11.10` from `NVIDIA/CompileIQ`.
- Version pinning finding: `ptxas 13.5` rejects `.acf` blobs sampled from `ptxas13.3_search_space.bin` with `ptxas fatal : Invalid compiler controls file`. Matching the minor version with `PtxasSearchSpace(version="13.5", variant="default")` (`ptxas13.5_search_space.bin`, 13,392 bytes, SHA256 `e2de6b73e08b6dafc84d80ee00a4efe3c803d3991de6d6ff49cd161da078805f`) and `PtxasSearchSpace(version="13.5", variant="att")` (`ptxas13.5_att_search_space.bin`, 9,712 bytes, SHA256 `f3e626d0999747502900dbcc432b825558a0d76b7f7f82c1066bea08dc2746fe`) compiles cleanly on `sm_121a`.
- Script self-test: `tools/compileiq_search.py --self-test` passed CUDA 13.3+ version checks, both `13.5` search-space retrievals, Welch's t-test synthetic pass/fail/variance-trap assertions, and a two-generation smoke `Search()`.

## Mandatory Debug-pack O0 and O3 canary

Before starting any search, we downloaded `booster-pack-debug.zip` from `booster-packs-2026.11.10`, verified its SHA256 against `SHA256SUMS.txt`, and applied `ptxas_opt0.acf` and `ptxas_opt3.acf` to each target translation unit individually through `tools/compileiq_search.py --canary-only`. Every candidate object compiled into a unique temporary directory under `/tmp/ciq_spark_*` and linked against the unmodified sibling objects into a fresh `qwen4_engine` binary. GPU execution ran under an exclusive `flock` on `/tmp/qwen4_gpu.lock`, while `nvcc` compilation and linking ran outside the lock.

Because `ptxas_opt0.acf` disables PTXAS register optimization and FMA contraction, the O0 check allows local-memory spills and relaxed token-parity checking solely to verify the `> 1.05x` timing slowdown. The O3 check and all search evaluations enforce zero local-memory spills, zero compiler warnings, zero ABI `CALL.REL` instructions (excluding non-ABI `CALL.REL.NOINC` local subroutines), and bit-for-bit token-ID parity against the `-O3` baseline.

| Target | Translation unit | Workload and metric | Baseline `-O3` | `ptxas_opt0.acf` | O0 ratio | `ptxas_opt3.acf` | O3 diff | O3 spills | Distinct `.o` SHA256 | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `moe` | `kernels_moe.cu` | 8K prefill `prefill_ms` | `945.650 ms` | `1101.795 ms` | `1.165x` | `949.003 ms` | `0.35%` | `0` | Yes | PASS |
| `qsa` | `kernels_qsa.cu` | 32K prefill `prefill_ms` | `3999.560 ms` | `5012.779 ms` | `1.253x` | `3971.217 ms` | `0.71%` | `0` | Yes | PASS |
| `dflash2` | `dflash2.cu` | c1 `code_cuda` `dflash2_avg_draft_ms` | `1.0583 ms` | `1.5325 ms` | `1.448x` | `1.0683 ms` | `0.94%` | `0` | Yes | PASS |

All three translation units satisfied `T_O0 > 1.05 * T_BASE` and `|T_O3 - T_BASE| / T_BASE < 0.05`. This proves `-Xptxas --apply-controls=<acf>` reaches `ptxas` without build-cache interference.

## Native sm_121a search results

Each search used `IsoMultiProcessWorker` with three CPU compile workers and strict `/tmp/qwen4_gpu.lock` serialization around GPU execution. Any candidate that returned a non-zero `nvcc` exit code, emitted local-memory spill or compiler warnings, introduced an ABI `CALL.REL`, or failed exact token-ID parity returned `INVALID_SCORE` immediately.

| Target | Translation unit | Search space (`13.5`) | Metric | Baseline `-O3` | Total evals | Zero-spill valid | Spill rejects | Compile timeouts | Parity rejects | Best valid score | Delta vs `-O3` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `moe` | `kernels_moe.cu` | `default` | 8K `prefill_ms` | `943.282 ms` | `477` | `2` (`0.4%`) | `466` (`97.7%`) | `9` (`1.9%`) | `0` | `955.793 ms` | `-1.33%` |
| `qsa` | `kernels_qsa.cu` | `att` | 32K `prefill_ms` | `3981.682 ms` | `61` | `48` (`78.7%`) | `13` (`21.3%`) | `0` | `0` | `3969.821 ms` | `+0.30%` |
| `dflash2` | `dflash2.cu` | `default` | c1 `dflash2_avg_draft_ms` | `1.0837 ms` | `60` | `5` (`8.3%`) | `44` (`73.3%`) | `11` (`18.3%`) | `0` | `1.1256 ms` | `-3.87%` |
| `dflash2` | `dflash2.cu` | `att` | c1 `dflash2_avg_draft_ms` | `1.0840 ms` | `62` | `9` (`14.5%`) | `40` (`64.5%`) | `12` (`19.4%`) | `1` (`1.6%`) | `1.0830 ms` | `+0.09%` |

### Per-generation behavior on kernels_qsa.cu

`kernels_qsa.cu` under `PtxasSearchSpace(version="13.5", variant="att")` completed all six generations (`pool_size=8`). The Amber optimizer lowered the population median from `4087.51 ms` in generation 0 to `4019.93 ms` in generation 3 and reduced the spill rate from 50% in generation 0 to 0% in generation 5.

| Generation | Total evals | Valid evals | Spill rejects | Best `prefill_ms` | Median `prefill_ms` |
|---:|---:|---:|---:|---:|---:|
| `0` | `16` | `8` | `8` | `3990.590 ms` | `4087.512 ms` |
| `1` | `8` | `8` | `0` | `4025.783 ms` | `4151.573 ms` |
| `2` | `10` | `8` | `2` | `3969.821 ms` | `4107.710 ms` |
| `3` | `10` | `8` | `2` | `3974.714 ms` | `4019.932 ms` |
| `4` | `9` | `8` | `1` | `3997.474 ms` | `4020.782 ms` |
| `5` | `8` | `8` | `0` | `3989.965 ms` | `4034.958 ms` |

### Why kernels_moe.cu and dflash2.cu reject most random ACFs

`kernels_moe.cu` rejected 466 of 477 `default` configurations (`97.7%`) at the zero-spill compile gate. `dflash2.cu` rejected 44 of 60 `default` configurations (`73.3%`) for spills and 11 of 60 (`18.3%`) for 60-second compile timeouts. Under `att`, `dflash2.cu` improved zero-spill survival from 8.3% to 14.5%, and the token-parity gate caught one configuration that altered greedy output.

Both translation units pack multiple kernels with explicit `__launch_bounds__` and inline `sm_121a` PTX (`m16n8k64` NVFP4, `m16n8k16` FP8/BF16, and register-resident quant/dequant paths) tuned close to the per-CTA register ceiling. Any PTXAS knob that alters instruction scheduling, live-range splitting, or loop unrolling in a single register-tight kernel forces local-memory stack spills and fails the zero-spill gate before reaching the GPU.

## Interleaved Welch's t-test validation

No candidate cleared the `>= 0.5%` search gain threshold (`moe` best `-1.33%`, `qsa` best `+0.30%`, `dflash2` `default` best `-3.87%`, `dflash2` `att` best `+0.09%`). To verify whether the two nominally positive search candidates (`qsa_rank1_gen2` at `+0.30%` and `dflash2_rank1_gen0` at `+0.09%`) held real gains or represented multiple-comparisons noise, we validated both on freshly compiled binaries with `N=50` alternating AB/BA pairs (`warmup=3`, `--bench-reps 2`) under `/tmp/qwen4_gpu.lock` and asserted 100% exact token-ID parity on every trial.

GPU clocks were unlocked on this shared GB10 host, so alternating AB/BA ordering canceled thermal and DVFS drift between arms. Both baseline and candidate distributions maintained low coefficients of variation (`0.47%` to `1.42%`).

| Candidate | ACF SHA256 prefix | Workload (`N=50` pairs) | Baseline mean +- std (`p5`/`p50`/`p95`) | Candidate mean +- std (`p5`/`p50`/`p95`) | Mean gain | Welch `t` | `p_value` | Cohen's `d` | Spread ratio | False-positive flags | Decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `qsa_rank1_gen2` | `c7971c009135` | 32K prefill `prefill_ms` | `4079.560 +- 20.542 ms` (`4049.70`/`4079.33`/`4114.66`) | `4078.881 +- 19.302 ms` (`4054.58`/`4077.44`/`4112.07`) | `+0.017%` | `0.171` | `0.8650` | `0.034` | `0.88x` | multiple-comparisons-of-N | REJECTED (`p >= 0.05`, `d <= 0.2`) |
| `dflash2_rank1_gen0` | `d72c3d6dcf52` | c1 `code_cuda` `dflash2_avg_draft_ms` | `1.0887 +- 0.0155 ms` (`1.0679`/`1.0856`/`1.1176`) | `1.0937 +- 0.0123 ms` (`1.0761`/`1.0914`/`1.1131`) | `-0.459%` | `-1.789` | `0.0769` | `-0.358` | `0.74x` | multiple-comparisons-of-N | REJECTED (`no_mean_improvement`, `p >= 0.05`, `d <= 0.2`) |

Neither candidate met the ship gate. Both nominal search-time wins collapsed under interleaved re-measurement (`+0.30%` became `+0.017%` with `p = 0.865`, and `+0.09%` became `-0.459%` slower than `-O3`).

## Conclusion and next steps

1. Sparkles keeps `src/models/qwen4/model.mk` untouched with zero `.acf` files shipped. Native CUDA 13.5 `-O3` on `sm_121a` already matches or beats every zero-spill configuration found across 660 `PtxasSearchSpace(version="13.5")` evaluations on `kernels_moe.cu`, `kernels_qsa.cu`, and `dflash2.cu`.
2. Future CompileIQ tuning on Sparkles should isolate a single compute-bound kernel into its own `.cu` translation unit rather than applying one TU-wide ACF across 10 to 20 kernels with heterogeneous register ceilings. That avoids rejecting a valid schedule for a prefill Tensor Core kernel because a sibling decode GEMV in the same translation unit spilled eight bytes of local memory.
3. `tools/compileiq_search.py` remains available for future per-kernel or future-CTK searches (`--self-test`, `--canary-only`, `--search`, `--validate`, and `--validate-acf`).
