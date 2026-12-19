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
make test-m5                     # build/test_m5_host (11/11) + tests/test_m5_reference.py FP64 oracle + build/test_m5_parity (Wave 14 certified)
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
| Mistral 5 Nano Wave 14 (`M5_DENSE_FP8`, PDL ON, adaptive deep MTP) | `3/3` | `3/3` | `3/3` | `3/3` | `12/12` (`100.00%`) | `103.5 agg tok/s` (`McNemar p=1.0`) |
| Mistral 5 Nano Wave 14 opt-in `R5` (`--dense-mode nvfp4`, PDL ON, adaptive deep MTP) | `3/3` | `3/3` | `3/3` | `3/3` | `12/12` (`100.00%`) | `88.0 agg tok/s` (`McNemar p=1.0`) |

At Wave 14 (`04f4766` on `origin/main`), paired `hard-smoke` (`12` items, `c=4`) scores `12/12` (`100.00%`, `McNemar p=1.0` vs the Sprint 4E reference) on both canonical `M5_DENSE_FP8` (`103.5 agg tok/s`) and opt-in `R5` `--dense-mode nvfp4` (`88.0 agg tok/s`). On full `hard-32` (`32` items, `c=4`, locked in [`bench/baselines/m5_nano_hard_36.json`](../bench/baselines/m5_nano_hard_36.json)), both canonical `M5_DENSE_FP8` (`78.86 agg tok/s`) and opt-in `R5` `--dense-mode nvfp4` (`106.52 agg tok/s`, `+35.1%` vs FP8) score `32/32` (`100.00%`). For full paired comparisons against locked baselines in `bench/baselines/`, run `tools/eval_suite.py` with `--compare-baseline` and `--rex`.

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

Mistral 5 Nano Wave 14 certification summary (`04f4766` on `origin/main`):

- **Build, sanitizer, and determinism.** `0` warnings across all 3 backends, `609/609` kernels with `STACK:0 LOCAL:0`, `CALL.REL = 0`, `0` `libcuda.so` `DT_NEEDED` entries, `4/4` `compute-sanitizer` tools clean (`memcheck --leak-check full --track-stream-ordered-races all` with `SPARKLES_M5_PDL=1`, `initcheck`, `synccheck`, and `racecheck`: `0` errors, `0` B leaked, `0` hazards), `11/11` `test_m5_host`, `tests/test_protocol_adapters.py` ALL PASS (including CPU-only `POST /tokenize` `prompt` and `messages` modes), `4/4` golden logprob vectors (`0.00000` KLMax), `11/11` `tests/test_m5_serving.py`, Pixtral Vision E2E PASS (BF16 and `--vision-fp8`, `-1.505 GiB`), `128/128` bit-exact `AR == MTP` across adaptive deep MTP `k=4..7`, `0-ULP` bit-exact fused `WideWrite+WideReadRMSNorm` and fused `Linear + Clamped ReLU²` decode (`33a6b82`), `max_abs = 0.0000` bit-exact Wave 14A prefill (`b843a07`), and deterministic `T=4096` sparse prefill (`max_abs = 0.000000` run-to-run) plus deterministic ascending-index MTP SDSA tie-breaking.
- **Long-context active MTP needles (`32K` to `1M`, `100%` exact retrieval, `lazy_graph_captures == 0`).** `32K` (`31,703t`) runs `6,445.5 tok/s` live cold prefill (`4.919 s` TTFT; raw `32K` `7,270.3 tok/s` FP8 and `7,496.3 tok/s` `R5`) and `59.50` to `75.71 tok/s` active MTP with CoW cache hits (`0.175 s` and `0.182 s`, `1.985 GiB` peak `VmRSS`, `78.63 GiB` peak UMA). Raw `128K` prefill reaches `6,574.2 tok/s` (`19.94 s`, `1.83x` SDSA saving `-1.875 s`); certified live `128K` needle (`125,923t`) runs `4,359.7 tok/s` prefill (`28.88 s` TTFT) and `56.53` to `70.48 tok/s` active MTP. `256K` (`249,906t`, `--max-ctx 262144`) runs `3,162.3 tok/s` prefill (`79.03 s` TTFT) and `60.97` to `64.44 tok/s` active MTP. Wave 14C full `1M` (`1,003,835t`, `--max-ctx 1048576`, `53.01 GiB` GPU boot, `65,536` `VmmSlab` pages, sub-batched `d_sdsa_scores <= 256 MiB`) runs `3,079.80 tok/s` cold prefill (`325.94 s`, `2.20x` faster than Wave 10B `715.68 s`), passes `3/3` exact needles at `10%`, `50%`, and `90%` depth, hits `0.294 s` (`1,107x`) and `0.318 s` (`1,026x`) TTFT at `99.997%` prefix-cache hits, and sustains `52.50 tok/s` pooled active MTP (peak `58.42 tok/s`, `54.12%` acceptance). Reference-counted 4096-token CoW host chunks hold peak server `VmRSS` to `2.87 GiB` (`6.34x` smaller vs Wave 10B `18.21 GiB`, `-15.34 GiB`) and peak system UMA to `87.27 / 119.63 GiB` (`+24.73 GiB` below the `112.0 GiB` ceiling, `+8.67 GiB` net boot-to-`1M` UMA delta).
- **Live HTTP/SSE concurrency, `POST /tokenize`, and disk prefix cache (`--max-batch 32 --max-ctx 4096 --no-vision`).** Live runs finish with `0` HTTP 5xx, `lazy_graph_captures == 0`, `SIGTERM rc = 0`, `0.0000 GiB` deep GDP checkpoint overhead at boot, prose, and `c=4`, and `MemFree >= 53 GiB` during load (`5.45 s` load / `6.61 s` ready). With fused `Linear + Clamped ReLU²` decode (`-32` launches/step, `33a6b82`), fused MoE acc-zero, 2-CTA TMA64 double-prefetch, BF16 TMA `BK=64`, and L2 discard (`b843a07`), and register-lean (`79/96` regs) persistent `192`-CTA MoE occupancy with dynamic atomic work-stealing and `M_TILE=128` 2-pass Up-Proj for `T=5..8` (`04f4766`, `-11.37%` steady-state `c32` step time), canonical `M5_DENSE_FP8` delivers `41.02 tok/s` pure AR `c1`, `7,656.1 tok/s` `4096t` prefill (peak `7,664.8`), `7,270.3 tok/s` `32K` raw prefill, `6,574.2 tok/s` `128K` raw prefill, and live concurrency `c1` `62.80`, `c2` `124.20`, `c4` `211.02` (`+50.0%`), `c8` `323.20` (`+55.5%`), `c16` `326.50`, and `c32` `556.40 tok/s` (`559.79` matched `--no-mtp`, `+42.3%` vs Wave 13). Opt-in `R5` (`--dense-mode nvfp4`, `-1.29 GiB` live serving VRAM) delivers `54.22 tok/s` AR `c1`, `103.67 tok/s` `code_raw` MTP, `95.96 tok/s` `k=3` `math_short`, `7,854.1 tok/s` `4096t` prefill (peak `7,875.8`), `7,496.3 tok/s` `32K` raw prefill, and live concurrency `c1` `86.53` (`106.12` dec/req), `c4` `212.65`, `c8` `357.31`, `c16` `452.66`, and `c32` `643.37 tok/s` (`616.20` matched `--no-mtp`, `+50.4%` vs Wave 13, `+15.6%` vs FP8). CPU-only `POST /tokenize` verifies `prompt` and `messages` modes without acquiring the GPU scheduler lock across `--arch qwen4|inkling2|m5`, and disk prefix caching (`--kv-disk-dir`) certifies `100%` cold-restart parity (`40.4 ms` restore, v2 backward-compatible with v1).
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
