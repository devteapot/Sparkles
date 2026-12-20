# Sparkles testing and pre-release QA guide

Sparkles validates changes across five tiers before merge or release. Start at Tier 1 on CPU, then run the GPU tiers covering the backends and files you changed.

## Tier 1: Model-free CPU unit tests

Run the CPU gate after every edit. It requires no GPU and no model weights.

```bash
make test-cpu
```

`make test-cpu` builds and runs nine checks:

- `build/test_sparkles_image`: RFC 4648 base64, data URI, PNG, baseline and progressive JPEG, BMP, and PPM decoding with zip-bomb and SOS-bomb limits.
- `build/test_m5_host`: `14/14` checks covering Mistral 5 Nano and Flash hybrid pattern parsing, sharded safetensors reader, Tekken V15 tokenizer, parallel memoized BPE (`BpeThreadPool`, open-addressing rank table, L2 piece cache), chat template, V15 protocol hardening (`!in_think_` gating on `id_tool_calls`, strict JSON object validation with UTF-8 plain-content fallback, empty and reasoning-only turn normalization with prefix-cache isolation, collision-free `call_<seed>_<index>` IDs), CPU Pixtral image preprocessing, `.svec` Wide Residual parity, and FP64 math invariants (built when `ENABLE_M5=1`).
- `build/test_glimmer_host`: `4/4` checks covering Muse-Glimmer-1.5-30B `config.json` and 3:1 layer-schedule parsing, sharded safetensors reader, o200k BPE tokenizer, ATEM tool-call streaming decoder, and ViT-G/14 CPU image preprocessing (built when `ENABLE_GLIMMER=1`).
- `tools/test_rex_board.py`: Rex live telemetry board layout, event parsing, and JSONL replay.
- `tools/svec_lab/test_svec_lab.py`: Activation steering spec parsing, synthesis math, and `.svec` binary serialization.
- `tools/eval_suite.py --self-test`: Evaluation prompt formatting, grading, architecture detection (`qwen4`, `inkling2`, `m5`, `glimmer`), and McNemar comparison math.
- `tests/test_logprob_vectors.py --self-test`: Compact logprob vector parser, comparator, and tolerance checks across `qwen4`, `inkling2`, `m5`, and `glimmer`.
- `.agents/skills/sparkles-model-bootstrap/scripts/bootstrap_model.py --self-test`: Model bootstrap generator checks.
- `make test-opencode-stress-selftest`: OpenCode stress driver and Rex orchestration self-tests.

Run the tokenizer parity suite whenever you touch `qwen4_bpe.{h,cpp}`, `inkling2_tokenizer.{h,cpp}`, `m5_tokenizer.{h,cpp}`, `glimmer_tokenizer.{h,cpp}`, or `src/sparkles_jinja.h`:

```bash
python3 tests/test_tokenizer_parity.py
```

## Tier 2: Isolated CUDA kernel parity and Compute Sanitizer

Build all targets cleanly and confirm zero compiler warnings, zero `libcuda.so` `DT_NEEDED` entries (`readelf -d`), zero `ptxas` local-memory spills (`STACK:0 LOCAL:0`), and zero ABI `CALL.REL` instructions.

```bash
make clean && make -j$(nproc) all \
  build/test_engine_parity \
  build/test_serving_engine \
  build/test_qwen4_vision \
  build/test_dspark_parity \
  build/test_inkling2_vision \
  build/test_m5_parity \
  build/test_glimmer_parity \
  build/quant_helper
readelf -d build/sparkles_server build/qwen4_engine build/inkling2_engine build/m5_engine build/glimmer_engine | grep -c libcuda.so || true
```

Run the standalone CUDA parity suites:

```bash
./build/quant_helper --self-test
make test                        # build/test_engine_parity (16/16: Qwen4 kernels, MTP, DFlash2, .svec, --ple-disk)
make test-serving                # build/test_serving_engine (28/28: scheduler, VMM KV, Top-20 & Leviathan samplers, K1-shared QSA, adaptive MTP, --kv-disk-dir)
./build/test_qwen4_vision        # Qwen4 BF16 and --vision-fp8 ViT parity and VisionEmbedCache
./build/test_dspark_parity       # Inkling-2-Mini DSpark parity
./build/test_inkling2_vision     # Inkling-2-Mini BF16 and --vision-fp8 ViT parity
make test-m5                     # build/test_m5_host (14/14) + tests/test_m5_reference.py FP64 oracle + build/test_m5_parity (Wave 19 certified, SPARKLES_M5_PREFILL_1TERM=2, SPARKLES_M5_L43_TAIL_SKIP=1, SPARKLES_M5_SPARSE_FC2=1, SPARKLES_M5_PDL=1)
make test-glimmer                # build/test_glimmer_host (4/4) + tests/test_glimmer_reference.py FP64 oracle + build/test_glimmer_parity (BF16, NVFP4, FA2 D=128)
```

Run NVIDIA Compute Sanitizer on every touched CUDA kernel before release. When running CUDA 13.0 `compute-sanitizer` on CUDA 13.5 binaries on DGX Spark GB10, set `LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64`.

```bash
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build/test_engine_parity
compute-sanitizer --tool initcheck --error-exitcode 1 ./build/test_engine_parity
compute-sanitizer --tool synccheck --error-exitcode 1 ./build/test_engine_parity
compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 1 ./build/test_serving_engine
```

### UMA-safe `racecheck` rule on 119.6 GiB GB10

Never run unfiltered `compute-sanitizer --tool racecheck` on full resident 30B to 95B model weights on 119.6 GiB unified memory. Shadow tracking tables allocate 75+ GiB on top of resident weights and trigger the Linux OOM killer.

Always bound `racecheck` memory well below `80 GiB` using one of two methods:

1. Run `racecheck` on synthetic `< 2 GiB` unit tests (`./build/test_engine_parity`, `./build/test_serving_engine`, `./build/test_dspark_parity`, or `./build/test_m5_parity` on a synthetic checkpoint from `tests/test_m5_reference.py`).
2. When targeting a specific kernel inside a full engine binary, filter with `--kernel-name kns=<target_substring>` and cap model residency (for example `--ple-disk --max-ctx 2048 --prefill-chunk 512 --max-tokens 16` on `qwen4_engine`):

```bash
compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 1 \
  --kernel-name kns=<target_substring> \
  ./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --ple-disk \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 2048 --prefill-chunk 512 --max-tokens 16 --token-ids 1,2,3,4
```

A release requires `0` errors, `0` leaked bytes, and `0` shared-memory race hazards.

## Tier 3: Compact offline logprob vectors

Compact reference fixtures live under `tests/test-vectors/<model>/local-golden.vec.json`. Each fixture locks top-20 next-token log-probability distributions across four prompts (factual prose, Python code, short math, and JSON output) without loading a 100 GB PyTorch reference model during routine QA.

Verify one or all architectures:

```bash
make test-vectors-qwen4
make test-vectors-inkling2
make test-vectors-m5
make test-vectors-glimmer
# Or parameterize ARCH, MODEL, and VECTOR_ARGS:
make test-vectors ARCH=qwen4 MODEL=models/qwen4_recipe_b_plus_h2.q4gb10
```

- `make test-vectors-qwen4` checks `build/qwen4_engine` (`--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`) against `tests/test-vectors/qwen4/local-golden.vec.json` (`4/4` PASS, `0.00000` diff and KL).
- `make test-vectors-inkling2` checks `build/inkling2_engine` (`--dense-int8 --kv-fp8`) against `tests/test-vectors/inkling2/local-golden.vec.json` (`4/4` PASS, `0.00000` diff and KL).
- `make test-vectors-m5` checks `build/m5_engine` (`--no-vision` zero-flag R5 MSE-NVFP4 default `M5_VEC_FLAGS`) against `tests/test-vectors/m5/local-golden.vec.json` (`4/4` PASS, `32/32=`, `0.00000` KLMax / ChosenMax / TopKMax; short and `32K` delta NLL `+0.00501` and `+0.00932 <= +0.012` vs FP8 reference; opt-in `--dense-mode fp8` retains `4/4` PASS at `0.000000` KLMax against pre-Wave 17 FP8 golden vectors). Recapture when intentionally changing numerics with `python3 tests/test_logprob_vectors.py --capture --arch m5 --model models/Mistral-5-Nano --extra-args "--no-vision" --out tests/test-vectors/m5/local-golden.vec.json`.
- `make test-vectors-glimmer` checks `build/glimmer_engine` (`--no-vision`) against `tests/test-vectors/glimmer/local-golden.vec.json` (`4/4` PASS, `0.00000` diff and KL in a single boot).

## Tier 4: Curated hard capability evaluation

Run the curated hard suite against a live `build/sparkles_server` process to catch numerical, template, or sampler regressions that pass short token parity checks.

Fast pre-merge smoke gate:

```bash
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=qwen4
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=inkling2
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=m5
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=glimmer
```

Full curated hard gate before tagging a release:

```bash
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=qwen4
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=inkling2
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=m5
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=glimmer
```

Locked GB10 `hard-smoke` baselines (`12` items, greedy `temperature = 0.0`, `--retry-incomplete`):

| Model and baseline file | `mmlu_pro` | `olympiad_math` | `livebench_reasoning` | `code_security` | Pooled | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B `v1.9.0` (`bench/baselines/qwen4_v1_8_0_hard_smoke.json`) | `3/3` | `2/3` | `3/3` | `3/3` | `11/12` (`91.67%`) | `257.3 agg tok/s` (`6.906 a/r`) |
| Inkling-2-Mini Sprint 11 (`bench/baselines/inkling2_sprint10c_hard_smoke.json`) | `3/3` | `2/3` | `3/3` | `3/3` | `11/12` (`91.67%`) | `70.6 agg tok/s` |
| Mistral 5 Nano Sprint 4E reference ([`bench/baselines/m5_nano_hard_smoke.json`](../bench/baselines/m5_nano_hard_smoke.json)) | `3/3` | `3/3` | `2/3` | `3/3` | `11/12` (`91.67%`) | `38.94 agg tok/s` |
| Mistral 5 Nano Wave 19 canonical zero-flag R5 (`--dense-mode auto`, MSE-NVFP4, 1-term prefill + `L43`/`L42` skip, exact SDSA L2, exact replay/BPE, Q2 greedy + `AffQ4-b64` `T > 0` `lm_head`, `effort=high, max_tokens=1536, c=4`) | `3/3` | `3/3` | `3/3` | `3/3` | `12/12` (`100.00%`) | `152.3 agg tok/s` (`+7.7%` vs W18 `141.4`, `77.52 GiB` UMA) |
| Muse-Glimmer-1.5-30B `v3.0.0` ([`bench/baselines/glimmer_hard_smoke.json`](../bench/baselines/glimmer_hard_smoke.json), NVFP4, DFlash-2 + suffix, `--kv-nvfp4`) | `3/3` | `3/3` | `3/3` | `3/3` | `12/12` (`100.00%`) | `56.0 agg tok/s` (`6.14 a/r`, `McNemar p = 1.0000`) |

At Wave 19 (`40345da` on `origin/main`), canonical zero-flag `hard-smoke` (`12` items, `effort=high, max_tokens=1536, c=4`) scores `12/12` (`100.00%`) at `152.3 agg tok/s` (`+7.7%` vs Wave 18 `141.4`, `77.52 GiB` UMA, `lazy_graph_captures = 0`). Wave 14C full `hard-32` (`32` items, `c=4`, locked in [`bench/baselines/m5_nano_hard_36.json`](../bench/baselines/m5_nano_hard_36.json)) retains `32/32` (`100.00%`), and short and `32K` delta NLL vs FP8 reference stay at `+0.00501` and `+0.00932` (`<= +0.012`). For full paired comparisons against locked baselines in `bench/baselines/`, run `tools/eval_suite.py` with `--compare-baseline` and `--rex`.

## Tier 5: Live serving, vision, and stress E2E

Verify the full HTTP/SSE stack, OpenAI and Anthropic protocol adapters, multimodal vision, disk prefix caching, and long-context concurrency.

### Fast pre-promotion live regression gate (~45 s)

Run three fast checks against one already-running `build/sparkles_server` instance before promoting any optimization wave to `main`. Together they take about `45 s` and replace slow full `opencode_stress.py` per-wave runs. Reserve full `opencode_stress.py` suites for major releases (`vX.0.0`) or scheduler refactors.

1. **Multi-turn tool-call smoke (`10` to `15 s` inside existing serving E2E).** Run `3` to `4` multi-turn tool-call and `tool_result` exchanges against the live server. Confirm HTTP `200`, valid parsed `tool_calls`, and `0` HTTP `502` `tool_call_error` responses.
2. **Short-prompt `c1`, `c2`, `c4`, and `c8` concurrency check (`~20 s` on the same live server).** Send short (`~256t`) decode-bound requests across `c1`, `c2`, `c4`, and `c8`. This catches decode-bound `c2` and `c4` throughput regressions that prefill-heavy `4K` sweeps hide.
3. **Long-horizon `512t` greedy exactness check (`~10 s` inside `--batch-cases`).** Run one `512`-token greedy code prompt in a single loaded engine boot. Compare `no_lm_head_q2: true` against `no_lm_head_q2: false` (or compare baseline against candidate speculative decoding or prefill). This catches long-horizon `lm_head` argmax drift that `32`-token golden logprob checks miss.

**Post-merge re-check rule.** Whenever a branch merges a shared `src/sparkles_scheduler.*` or `src/core/*` change, re-run this `45 s` live gate before pushing to `origin/main`.

Qwen4-35B-A3B live suites:

```bash
python3 tests/test_server_e2e.py       # 22/22 live HTTP/SSE serving, VMM KV, and sampler checks
python3 tests/test_protocol_adapters.py # OpenAI, Anthropic, and CPU-only POST /tokenize checks across all architectures
make test-vision ARCH=qwen4
make test-opencode-stress-quick-rex    # Fast burst c4 + cancel smoke gate
make test-opencode-stress-rex          # Full 4-tier gate: burst, 128k, 256k, 1m
```

Inkling-2-Mini live suites:

```bash
make test-inkling2 INKLING2_MODEL=models/Inkling-2-Mini
make test-vision ARCH=inkling2 INKLING2_MODEL=models/Inkling-2-Mini
```

Mistral 5 Nano live suites:

```bash
# 11/11 live serving certification: /health, [THINK] separation, SSE, prefix cache, batched MTP, Mistral V15 tools, transactional EOS cache hit, ignore_eos=true
python3 tests/test_m5_serving.py --server build/sparkles_server --model models/Mistral-5-Nano

# Multi-slot 4x128K simultaneous retrieval (512,022t in 72.201 s, 7,091.6 agg tok/s, +7.7%, 4/4 exact, 0 leakage, 55.85 GiB GPU, 81.06 GiB UMA, lazy=0, SIGTERM rc=0)
python3 tests/test_m5_concurrent_128k.py --server build/sparkles_server --model models/Mistral-5-Nano

# Multimodal Pixtral vision E2E in both BF16 (54.94 GiB total, 3.110 GiB ViT) and --vision-fp8 MXFP8 (53.44 GiB total, 1.605 GiB ViT, -1.505 GiB) modes
python3 tests/test_m5_vision_e2e.py --server-bin build/sparkles_server --model models/Mistral-5-Nano
```

Muse-Glimmer-1.5-30B live suites:

```bash
# 9/9 live serving certification: /health, to=self reasoning, SSE, prefix cache, 4-turn ATEM tool calls, DFlash-2 + suffix, SIGTERM rc=0
python3 tests/test_glimmer_serving.py --server build/sparkles_server --model models/Muse-Glimmer-1.5-30B-NVFP4

# Multimodal 50-layer ViT-G/14 vision E2E (PNG/JPEG, non-square checkerboard, 560x560, OCR "42", prefix-cache collision safety, text-only non-regression)
python3 tests/test_glimmer_vision_e2e.py --server-bin build/sparkles_server --model models/Muse-Glimmer-1.5-30B-NVFP4
```

Mistral 5 Nano Wave 19 certification summary (`40345da` on `origin/main`, ledger `3944235`, `Sprint 1 to Wave 19`):

- **Build, sanitizer, and determinism.** Clean 4-backend rebuild (`Qwen4 + Inkling2 + M5 + Glimmer`) passes with `0` compiler warnings, `702/702` (`100%`) SM121 SASS kernels at `STACK:0 LOCAL:0`, `CALL.REL == 0`, and `0` `-lcuda` (`libcuda.so` `DT_NEEDED`) entries. `make test-cpu` passes all checks (including `test_docs_hygiene.py`, `test_m5_host` `14/14`, and `test_protocol_adapters.py` with CPU-only `POST /tokenize`), and `4/4` `compute-sanitizer` tools are clean (`memcheck`, `initcheck`, `racecheck`, and `synccheck`: `0` errors, `0 B` leaked, `0` hazards). Canonical golden logprob vectors (`tests/test_logprob_vectors.py --verify --arch m5`) pass `4/4` (`32/32=`, `0.00000` KLMax / ChosenMax / TopKMax), short and `32K` delta NLL vs FP8 reference stay at `+0.00501` and `+0.00932` (`<= +0.012`), `512/512` `Q2=1` vs `Q2=0` greedy code AR tokens match bit-exact, `AffQ4-b64` `T=0.6, min_p=0.005` AR matches `128/128` bit-exact (`0.00e+00` KL), `11/11` `tests/test_m5_serving.py` pass alongside opt-in `--dense-mode fp8` smoke, and Pixtral Vision E2E passes in both BF16 (`54.94 GiB` total) and `--vision-fp8` (`53.44 GiB` total, `-1.505 GiB`).
- **Prefill, long-context needles, and exact-direct replay (`32K`, `4x128K`, `256K`, and `1M`, `lazy_graph_captures == 0`).** Direct A/B prefill (`--prefill-chunk 4096 --no-mtp` vs Wave 18 `.best`) reaches `8,897.4 tok/s` at `4,096t` (`+8.8%` vs W18 `8,178.7`; 19A peak `9,048.0`), `8,497.5 tok/s` at `32,768t` (`+8.6%` vs W18 `7,823.3`; 19A peak `8,621.5`), and `7,675.3 tok/s` at `131,072t` (`+10.4%` vs W18 `6,950.0`) with Track 19A 1-term `OMMA.SF.16864` on `L0..L42`, `L43`/`L42` tail skip, 0-ULP fused MoE `fc2_norm`, and Track 19B exact SDSA L2 pinning/discard (`> 72K`, `k_sdsa_select_topk` `-39.4%` at `128K` and `-32.0%` at `256K`, total SDSA+MQA `-9.3%` at `128K` and `-14.8%` at `256K`, `0 / 3,670,016` diffs; Union-Query `G=2` auto-gated `> 256K`). Live `32K` raw cold prefill (`32,308t`) reaches `8,206.4 tok/s` (`3.937 s`), chat `32K` passes `3/3` needles at `7,954.2 tok/s` cold / `99.1 tok/s` decode (`79.58 GiB` UMA), and internal exact-direct `N-1` to `N` replay (`cached = N - 1`, `SPARKLES_M5_EXACT_REPLAY=0`) drops raw `32K` greedy replay TTFT to `4.16 ms` median (`4.10 ms` min, `946x` vs cold, `7.0x` vs W18 `29.35 ms`) and stochastic `T=0.7` replay TTFT to `6.56` to `7.79 ms`. Live multi-slot `4x128K` simultaneous retrieval (`tests/test_m5_concurrent_128k.py`) completes `512,022t` in `72.201 s` (`7,091.6 agg tok/s`, `+7.7%` vs `6,584`) with `4/4` exact passkeys, `0` leakage, `55.85 GiB` peak GPU, `81.06 GiB` peak UMA, `lazy_graph_captures = 0`, and `SIGTERM rc = 0`. Wave 14C full `1M` (`1,048,576t`, `3,079.8 tok/s` cold, `2.87 GiB` `VmRSS`, `3/3` needles) remains certified.
- **Decode, stochastic `AffQ4-b64`, live concurrency, C4 SRPT, and BPE/snapshots (`--max-batch 32 --max-ctx 4096 --no-vision`).** Live runs finish with `0` HTTP 5xx, `lazy_graph_captures == 0`, and `SIGTERM rc = 0`. Pure AR `T=0` (`ar_code_512`) runs `68.1` to `69.6 tok/s` (`+16.1%` vs `Q2=0` `58.6`, `512/512` exact), and Adaptive MTP-7 `T=0` retains Wave 18's `111.2 math`, `133.1 code`, `110.4 JSON`, `100.2 prose`, and `146.6 rm_structured`. Certified exact `AffQ4-b64` `T > 0` (`min_p = 0.005`) screening (`src/core/lm_head_pca32.cuh`, `433 MiB`, `12.31 ms` build, `+0.43 GiB` VRAM, `SPARKLES_M5_LM_HEAD_PCA32=0`) cuts `lm_head + sampler` from `3.60` to `1.98 ms` (`1.82x` at `B=1`, `1.99x` at `B=8`) and raises stochastic `T=0.6, min_p=0.005` AR from `58.24` to `64.89 tok/s` (`+11.4%`, `128/128` bit-exact, `0.00e+00` KL) and Adaptive MTP-7 `T=0.6` from `96.2` to `102.1 tok/s` (`+6.1%`). Parallel memoized BPE runs `32K` in `0.36 ms` (`4.10x`) and `128K` in `1.48 ms` (`4.15x`), 1-launch `k_m5_gdp_snapshot_copy` runs in `0.278 ms` save / `0.218 ms` restore, and 1-launch `k_m5_copy_kv_page_all_layers` runs in `0.006 ms`. Live concurrency (`84.1 GiB` UMA) delivers `960.1 agg tok/s` on `64t` warm `c32` and `80.3` to `495.2 tok/s` on `c1..c32` uncached code (Wave 18 RigMark `82.8` to `586.8`), and Staggered C4 SRPT (with `e57de3a` FIFO tie-break + Wave 19) achieves `worst_gap = 0.185 s` (`2x` lower vs W18 `0.362 s`), `max_ttft = 0.002 s`, `wall = 6.297 s`, and `163.26 agg tok/s`. CPU-only `POST /tokenize` verifies `prompt` and `messages` modes without acquiring the GPU scheduler lock across `--arch qwen4|inkling2|m5`, and disk prefix caching (`--kv-disk-dir`) certifies `100%` cold-restart parity (`40.4 ms` restore, v2 backward-compatible with v1).
- **OpenCode stress gates.** `burst` (`c=8`) passes `9/9` HARD-GATE (`8/8` sessions and `unittest`, `86/86` valid tools, `0` HTTP 5xx, `0` parse errors, `0` leaks) at `16.85 tok/s` per-session decode (`+35.5%`), `58.53 tok/s` aggregate, and `8/8` Turn-2 prefix cache hits (`+38.2%` cached tokens). `256k` (`c=1`, `~216K` context) passes `1/1` session and `unittest` with `4/4` buried needles and Turn-2 arithmetic exact at `59.63 tok/s` decode (`70.55 GiB` peak UMA).

Every live serving test must finish with `lazy_graph_captures == 0`, `0` HTTP 5xx errors, `0` tool-call JSON parse errors, and clean `SIGTERM` shutdown with exit code `0`.

## Pre-release checklist

1. `make test-cpu` passes on a clean tree.
2. `make clean && make -j$(nproc) all` finishes with `0` warnings, `0` `libcuda.so` `DT_NEEDED` entries, `0` SASS `CALL.REL` instructions, and `0` `ptxas` local-memory spills (`STACK:0 LOCAL:0`).
3. Tier 2 CUDA parity tests (`make test`, `make test-serving`, `make test-m5`, `make test-glimmer`, and vision/DSpark parity binaries) and `compute-sanitizer` (`memcheck --leak-check full`, `initcheck`, `synccheck`, and UMA-safe `racecheck`) report `0` errors, `0` leaks, and `0` shared-memory hazards.
4. `make test-vectors-qwen4`, `make test-vectors-inkling2`, `make test-vectors-m5`, and `make test-vectors-glimmer` pass `4/4` with `0.00000` diff and KL.
5. `make test-quality-hard` passes for each affected model architecture.
6. Live serving, protocol adapter, vision (`tests/test_m5_serving.py`, `tests/test_m5_vision_e2e.py`, Qwen4, and Inkling-2-Mini suites), and the fast `45 s` pre-promotion live regression gate pass with `lazy_graph_captures == 0` (plus full `opencode_stress.py` for major `vX.0.0` releases or scheduler refactors).
7. Repository hygiene checks pass: zero broken markdown links and zero host-local filesystem paths or internal URI schemes in tracked files.

### Release tagging cadence

Publish releases from `origin/main` on a strict `Major.Minor.Patch` cadence:

- **Major (`vX.0.0`).** Every new model architecture promoted to `main` (for example, `v1.0.0` Qwen4-35B-A3B, `v2.0.0` Mistral 5 Nano, `v3.0.0` Muse-Glimmer-1.5-30B).
- **Minor (`vX.Y.0`).** Every complete certified optimization wave or sprint landed on `main` in any engine (`qwen4`, `inkling2`, `m5`, `glimmer`, and future backends).
- **Patch (`vX.Y.Z`).** Standalone CLI, serving or scheduler, protocol, or bugfix releases between waves.

Every release tag must sit on `origin/main` after passing `make test-cpu` (including `make test-cli` and `tests/test_docs_hygiene.py`), `0` compiler warnings, `0` `libcuda.so` `DT_NEEDED` entries, `STACK:0 LOCAL:0`, and `0` local path leaks. Publish each release as both an annotated git tag (`git tag -a vX.Y.Z <sha>`) and a GitHub Release (`gh release create`). When multiple model threads run in parallel, each model thread reports its final `origin/main` commit SHA and certified summary to the central orchestrator instead of creating tags concurrently, so version numbers increment sequentially without tag collisions.

## Branch split for model autoresearch

Production engine code, unified serving tests, and locked evaluation baselines live on `main`. Per-model optimization logs, full Hugging Face BF16 oracle scripts, and autoresearch ledgers live on dedicated branches:

- `autoresearch/qwen4-gb10`
- `autoresearch/inkling2-gb10`
- `autoresearch/m5-nano-gb10` (Sprint 1 to Wave 19)
- `autoresearch/glimmer-gb10`
