# Sparkles testing and pre-release QA guide

Sparkles validates changes across five tiers before merge or release. Start at Tier 1 on CPU, then run the GPU tiers covering the backends and files you changed.

## Tier 1: Model-free CPU unit tests

Run the CPU gate after every edit. It requires no GPU and no model weights.

```bash
make test-cpu
```

`make test-cpu` builds and runs eight checks:

- `build/test_sparkles_image`: RFC 4648 base64, data URI, PNG, baseline and progressive JPEG, BMP, and PPM decoding with zip-bomb and SOS-bomb limits.
- `build/test_m5_host`: `11/11` checks covering Mistral 5 Nano and Flash hybrid pattern parsing, sharded safetensors reader, Tekken V15 tokenizer, chat template, tool argument replay hardening and special-token isolation, CPU Pixtral image preprocessing, `.svec` Wide Residual parity, and FP64 math invariants (built when `ENABLE_M5=1`).
- `tools/test_rex_board.py`: Rex live telemetry board layout, event parsing, and JSONL replay.
- `tools/svec_lab/test_svec_lab.py`: Activation steering spec parsing, synthesis math, and `.svec` binary serialization.
- `tools/eval_suite.py --self-test`: Evaluation prompt formatting, grading, architecture detection (`qwen4`, `inkling2`, `m5`), and McNemar comparison math.
- `tests/test_logprob_vectors.py --self-test`: Compact logprob vector parser, comparator, and tolerance checks across `qwen4`, `inkling2`, and `m5`.
- `.agents/skills/sparkles-model-bootstrap/scripts/bootstrap_model.py --self-test`: Model bootstrap generator checks.
- `make test-opencode-stress-selftest`: OpenCode stress driver and Rex orchestration self-tests.

Run the tokenizer parity suite whenever you touch `qwen4_bpe.{h,cpp}`, `inkling2_tokenizer.{h,cpp}`, `m5_tokenizer.{h,cpp}`, or `src/sparkles_jinja.h`:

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
  build/quant_helper
readelf -d build/sparkles_server build/qwen4_engine build/inkling2_engine build/m5_engine | grep -c libcuda.so || true
```

Run the standalone CUDA parity suites:

```bash
./build/quant_helper --self-test
make test                        # build/test_engine_parity (16/16: Qwen4 kernels, MTP, DFlash2, .svec, --ple-disk)
make test-serving                # build/test_serving_engine (28/28: scheduler, VMM KV, Top-20 & Leviathan samplers, K1-shared QSA, adaptive MTP, --kv-disk-dir)
./build/test_qwen4_vision        # Qwen4 BF16 and --vision-fp8 ViT parity and VisionEmbedCache
./build/test_dspark_parity       # Inkling-2-Mini DSpark parity
./build/test_inkling2_vision     # Inkling-2-Mini BF16 and --vision-fp8 ViT parity
make test-m5                     # build/test_m5_host (11/11) + tests/test_m5_reference.py FP64 oracle + build/test_m5_parity (Wave 13 certified)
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
# Or parameterize ARCH, MODEL, and VECTOR_ARGS:
make test-vectors ARCH=qwen4 MODEL=models/qwen4_recipe_b_plus_h2.q4gb10
```

- `make test-vectors-qwen4` checks `build/qwen4_engine` (`--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`) against `tests/test-vectors/qwen4/local-golden.vec.json` (`4/4` PASS, `0.00000` diff and KL).
- `make test-vectors-inkling2` checks `build/inkling2_engine` (`--dense-int8 --kv-fp8`) against `tests/test-vectors/inkling2/local-golden.vec.json` (`4/4` PASS, `0.00000` diff and KL).
- `make test-vectors-m5` checks `build/m5_engine` (`--no-vision` default `M5_VEC_FLAGS`) against `tests/test-vectors/m5/local-golden.vec.json` (`4/4` PASS, `0.00000` KLMax). Recapture when intentionally changing numerics with `python3 tests/test_logprob_vectors.py --capture --arch m5 --model models/Mistral-5-Nano --extra-args "--no-vision" --out tests/test-vectors/m5/local-golden.vec.json`.

## Tier 4: Curated hard capability evaluation

Run the curated hard suite against a live `build/sparkles_server` process to catch numerical, template, or sampler regressions that pass short token parity checks.

Fast pre-merge smoke gate:

```bash
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=qwen4
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=inkling2
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=m5
```

Full curated hard gate before tagging a release:

```bash
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=qwen4
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=inkling2
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=m5
```

Locked GB10 `hard-smoke` baselines (`12` items, greedy `temperature = 0.0`, `--retry-incomplete`):

| Model and baseline file | `mmlu_pro` | `olympiad_math` | `livebench_reasoning` | `code_security` | Pooled | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B `v1.9.0` (`bench/baselines/qwen4_v1_8_0_hard_smoke.json`) | `3/3` | `2/3` | `3/3` | `3/3` | `11/12` (`91.67%`) | `257.3 agg tok/s` (`6.906 a/r`) |
| Inkling-2-Mini Sprint 11 (`bench/baselines/inkling2_sprint10c_hard_smoke.json`) | `3/3` | `2/3` | `3/3` | `3/3` | `11/12` (`91.67%`) | `70.6 agg tok/s` |
| Mistral 5 Nano Sprint 4E reference ([`bench/baselines/m5_nano_hard_smoke.json`](../bench/baselines/m5_nano_hard_smoke.json)) | `3/3` | `3/3` | `2/3` | `3/3` | `11/12` (`91.67%`) | `38.94 agg tok/s` |
| Mistral 5 Nano Wave 13 (`M5_DENSE_FP8`, PDL ON, adaptive deep MTP) | `3/3` | `2/3` | `3/3` | `3/3` | `11/12` (`91.67%`) | `86.2 agg tok/s` (`McNemar p=1.0`) |
| Mistral 5 Nano Wave 13 opt-in `R5` (`--dense-mode nvfp4`, PDL ON, adaptive deep MTP) | `3/3` | `3/3` | `3/3` | `3/3` | `12/12` (`100.00%`) | `109.6 agg tok/s` (`McNemar p=1.0`) |

At Wave 13 (`3d5d75b` on `origin/main`), zero-flag Mistral 5 Nano (`M5_DENSE_FP8`) scores `11/12` (`91.67%`, `McNemar p=1.0` vs the Sprint 4E reference) at `86.2 agg tok/s` on paired `hard-smoke`, and opt-in `R5` (`--dense-mode nvfp4`) scores `12/12` (`100.00%`, `McNemar p=1.0`) at `109.6 agg tok/s`. On the full 32-item `hard` suite locked in [`bench/baselines/m5_nano_hard_36.json`](../bench/baselines/m5_nano_hard_36.json), canonical `M5_DENSE_FP8` scores `30/32` (`93.75%`) and opt-in `R5` (`--dense-mode nvfp4`) scores `32/32` (`100.0%`). For full paired comparisons against locked baselines in `bench/baselines/`, run `tools/eval_suite.py` with `--compare-baseline` and `--rex`.

## Tier 5: Live serving, vision, and stress E2E

Verify the full HTTP/SSE stack, OpenAI and Anthropic protocol adapters, multimodal vision, disk prefix caching, and long-context concurrency.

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

# Multimodal Pixtral vision E2E in both BF16 (56.04 GiB) and --vision-fp8 MXFP8 (54.53 GiB, -1.505 GiB) modes
python3 tests/test_m5_vision_e2e.py --server-bin build/sparkles_server --model models/Mistral-5-Nano
```

Mistral 5 Nano Wave 13 certification summary (`3d5d75b` on `origin/main`):

- **Build, sanitizer, and determinism.** `0` warnings across all 3 backends, `492/492` kernels with `STACK:0 LOCAL:0`, `CALL.REL = 0`, `0` `libcuda.so` `DT_NEEDED` entries, `4/4` `compute-sanitizer` tools clean (`memcheck --leak-check full --track-stream-ordered-races all` with `SPARKLES_M5_PDL=1`, `initcheck`, `synccheck`, and `racecheck`: `0` errors, `0` B leaked, `0` hazards), `11/11` `test_m5_host`, `tests/test_protocol_adapters.py` ALL PASS (including CPU-only `POST /tokenize` `prompt` and `messages` modes), `4/4` golden logprob vectors (`0.00000` KLMax), `11/11` `tests/test_m5_serving.py`, Pixtral Vision E2E PASS (BF16 and `--vision-fp8`, `-1.505 GiB`), `128/128` bit-exact `AR == MTP` across adaptive deep MTP `k=4..7`, `0-ULP` bit-exact fused `WideWrite+WideReadRMSNorm` (automatic unfused fallback when `.svec` steering is active), and deterministic `T=4096` sparse prefill (`max_abs = 0.000000` run-to-run) plus deterministic ascending-index MTP SDSA tie-breaking.
- **Long-context active MTP needles (`32K` to `1M`, `100%` exact retrieval, `lazy_graph_captures == 0`).** `32K` (`31,383t`) runs `6,775.2 tok/s` live cold prefill (`4.63 s` TTFT; raw `32K` `7,239.6 tok/s` in `4.526 s` FP8 and `7,387.9 tok/s` in `4.435 s` `R5` via single-kernel persistent ring WY GDP prefill cutting overlapped GDP GPU wall by `-44.5%` or `1.80x`, SM121 `FP8 x FP8` `QMMA.16832` SDSA with 2-pass BF16 radix Top-K and L2 sub-batching at `1.62x` faster SDSA and `-89 ms`, and fused `WideWrite+WideReadRMSNorm`) and `69.7` to `91.5 tok/s` active MTP with reference-counted 4096-token CoW host checkpoints (`0.167 s` cache-hit TTFT, `+6.7` to `+7.8 MiB` RSS per turn, `4.5x` less host RAM at `32K` and `~16x` or `-17 GiB` at `1M`). Raw `128K` prefill reaches `6,574.2 tok/s` (`19.94 s`, `+18.4%`, `-3.68 s`, `1.83x` SDSA saving `-1.875 s`); certified live `128K` needle (`125,923t`) runs `4,359.7 tok/s` prefill (`28.88 s` TTFT) and `56.53` to `70.48 tok/s` active MTP. `256K` (`249,906t`, `--max-ctx 262144`) runs `3,162.3 tok/s` prefill (`79.03 s` TTFT) and `60.97` to `64.44 tok/s` active MTP. Full `1M` (`1,002,782t`, `--max-ctx 1048576`, `52.93 GiB` GPU boot, `65,536` `VmmSlab` pages, sub-batched `d_sdsa_scores <= 256 MiB` cutting `-15.75 GiB`) runs `1,401.2 tok/s` cold prefill (`715.68 s`), passes `3/3` exact needles at `10%`, `50%`, and `90%` depth, hits `0.373 s` TTFT (`1,919x`) at `99.995%` prefix-cache hit (`1,003,166 / 1,003,221`) and `0.407 s` (`1,758x`) at `99.992%`, and sustains `53.33 tok/s` pooled active `MTP-3` (`51.13` to `57.85 tok/s`, `60.28%` acceptance, `87.5%` of `256K` speed at `4x` context) with `+6.52 GiB` `VmmSlab` commit (`52.93` to `59.45 GiB`) and `100.68 / 119.63 GiB` peak UMA (`+11.32 GiB` below the `112.0 GiB` ceiling).
- **Live HTTP/SSE concurrency, `POST /tokenize`, and disk prefix cache (`--max-batch 32 --max-ctx 4096 --no-vision`).** Live runs finish with `0` HTTP 5xx, `lazy_graph_captures == 0`, `0.0000 GiB` deep GDP checkpoint overhead at boot, prose, and `c=4`, and `MemFree >= 53 GiB` during load (`5.45 s` load / `6.61 s` ready). With default-on SM121 PDL across trunk and all MTP draft graphs (`ACQBULK=63 / PREEXIT=67`, `-2.0%` to `-6.4%` draft wall, `SPARKLES_M5_PDL=0/false/off` opt-out), fused `WideWrite+WideReadRMSNorm` (`-116` launches per step on decode and verify, `-8.35 GB` LPDDR5X on `4096t`), and recalibrated `B == 1` adaptive deep MTP `k=4..7` (`FP8: 1.195x / 1.309x`, `NVFP4: 1.214x / 1.380x`), canonical `M5_DENSE_FP8` delivers `41.00 tok/s` pure AR `c1`, `81.38 tok/s` `json_clean`, `77.03 tok/s` `code_raw`, and `52.35 tok/s` `prose_greedy` adaptive MTP (`128/128` bit-exact `AR == MTP`), `7,573.9 tok/s` `4096t` prefill (`7,347.7` natural), `7,239.6 tok/s` `32K` raw prefill (`4.526 s`), and `6,574.2 tok/s` `128K` raw prefill (`19.94 s`). Opt-in `R5` (`--dense-mode nvfp4`, `-1.34 GiB` live serving VRAM, direct zero-scratch `T` in `[5, 63]` `HMMA` routing cutting `c=1` TTFT `-23.2%` and lifting `27t` `+61.7%`) delivers `7,722.0 tok/s` `4096t` prefill (peak `7,744.9`, `7,539.8` natural), `7,387.9 tok/s` `32K` raw prefill (`4.435 s`), `6,726.8 tok/s` `2048t`, `3,377.3 tok/s` `512t`, `53.56 tok/s` AR `c1`, `93.53 tok/s` `math_short`, up to `128.19 tok/s` `json_clean` (`code_raw` up to `110.93`), and leads canonical FP8 at every live serving concurrency `c1..c32` by `+6.3%` to `+22.0%` (`c1` `66.38`, `c4` `171.52`, `c16` `295.25`, `c32` `427.8` to `505.9 tok/s`). CPU-only `POST /tokenize` verifies `prompt` and `messages` modes without acquiring the GPU scheduler lock across `--arch qwen4|inkling2|m5`, and disk prefix caching (`--kv-disk-dir`) certifies `100%` cold-restart parity (`40.4 ms` restore, v2 backward-compatible with v1).
- **OpenCode stress gates.** `burst` (`c=8`) passes `9/9` HARD-GATE (`8/8` sessions and `unittest`, `86/86` valid tools, `0` HTTP 5xx, `0` parse errors, `0` leaks) at `16.85 tok/s` per-session decode (`+35.5%`), `58.53 tok/s` aggregate, and `8/8` Turn-2 prefix cache hits (`+38.2%` cached tokens). `256k` (`c=1`, `~216K` context) passes `1/1` session and `unittest` with `4/4` buried needles and Turn-2 arithmetic exact at `59.63 tok/s` decode (`70.55 GiB` peak UMA).

Every live serving test must finish with `lazy_graph_captures == 0`, `0` HTTP 5xx errors, `0` tool-call JSON parse errors, and clean `SIGTERM` shutdown with exit code `0`.

## Pre-release checklist

1. `make test-cpu` passes on a clean tree.
2. `make clean && make -j$(nproc) all` finishes with `0` warnings, `0` `libcuda.so` `DT_NEEDED` entries, `0` SASS `CALL.REL` instructions, and `0` `ptxas` local-memory spills (`STACK:0 LOCAL:0`).
3. Tier 2 CUDA parity tests (`make test`, `make test-serving`, `make test-m5`, and vision/DSpark parity binaries) and `compute-sanitizer` (`memcheck --leak-check full`, `initcheck`, `synccheck`, and UMA-safe `racecheck`) report `0` errors, `0` leaks, and `0` shared-memory hazards.
4. `make test-vectors-qwen4`, `make test-vectors-inkling2`, and `make test-vectors-m5` pass `4/4` with `0.00000` diff and KL.
5. `make test-quality-hard` passes for each affected model architecture.
6. Live serving, protocol adapter, vision (`tests/test_m5_serving.py`, `tests/test_m5_vision_e2e.py`, Qwen4, and Inkling-2-Mini suites), and OpenCode stress E2E gates pass with `lazy_graph_captures == 0`.
7. Repository hygiene checks pass: zero broken markdown links and zero host-local filesystem paths or internal URI schemes in tracked files.

## Branch split for model autoresearch

Production engine code, unified serving tests, and locked evaluation baselines live on `main`. Per-model optimization logs, full Hugging Face BF16 oracle scripts, and autoresearch ledgers live on dedicated branches:

- `autoresearch/qwen4-gb10`
- `autoresearch/inkling2-gb10`
- `autoresearch/m5-nano-gb10`
