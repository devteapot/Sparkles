# Sparkles

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and HTTP/SSE serving server built from scratch for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). It runs 1M-context serving, native CUDA 27-layer vision encoding with 3D M-RoPE, chained speculative decoding, continuous batching, disk-persisted prefix caching, and OpenAI plus Anthropic APIs in a single binary with zero runtime flags required.

- Source code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` checkpoints and quality baselines: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Base weights: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Speculative drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Metrics at a glance (`v1.5.0` on DGX Spark GB10)

Measured uncontested on NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 119.6 GiB unified LPDDR5X, `255 to 259 GB/s` DRAM, CUDA 13.5) with canonical Block-16 GPTQ checkpoint `qwen4_recipe_b_plus_h2.q4gb10` (`21.7 GB`, `2.60 GB` active/token, `~100.3 tok/s` DRAM ceiling) and zero-flag defaults (`temperature = 0.0` unless noted).

### Throughput and scaling (`tok/s`)

| Workload | Plain | Speculative (`DFlash2` / `MTP-1..3`) | Reference or notes |
|---|---:|---:|---|
| `c1` decode (`128t` to `400t`) | `81.3` (`81.1%` DRAM) | `98.0` prose / `175.4` code / `182.6` math / `261.9` JSON | `52.9` vLLM, `178.7` SGLang, `33.9 to 66.2` `ds4` |
| `c4` concurrent decode (`400t`) | - | `216` prose / `461` code / `776` JSON | Chained 2-step DFlash2 (`B=1..4`) |
| `c4` / `c8` at `128K` context | `232.6` / `352.6` agg | - | Multi-block parallel QSA top-K (`3.4x` kernel) |
| `c32` live HTTP/SSE (`128t`, `1207`) | - | `701.0` `mixed6` / `703.5` `code_json` (`MTP-2`) | Batched `MTP-1..3` (`B=5..32`), `+8.3%` vs Dec-4 `MTP-1` (`647.4`), `0` lazy captures |
| `B=32` engine (`128t`, `1207`) | `671` to `912` | `916.2` math (`MTP-2`) / `1,303.6` code / `1,665.9` JSON (`MTP-3`) | `1.43x` code and `1.87x` JSON vs plain (`+0.17` to `+0.33 GB` RAM) |
| Prefill (`4K` / `8K` / `128K`, mode 1) | `7,090` / `6,954` / `5,815` | - | W4A8 dense + SM121 W4A16 BF16 MoE (`256t` TTFT `104.4 ms`); `w4a8` `7,751` / `7,538` / `6,258`; mode 2 `3,145` / `3,095` / `2,731` |
| `1M` decode (`c1`) | `73.6` | `136.9` (live OpenCode) | `4/4` needles PASS (`M9X4V7KP` at `1M`) |

### Latency, memory, and startup

| Metric | Sparkles `v1.5.0` | Baseline or trade-off |
|---|---|---|
| Mixed prefill + decode (`2x58.7K + 4dec`) | `415.6 ms` short TTFT / `297.0 ms` ITL p99 | `-53.3%` TTFT and `-46.2%` ITL p99 (Sarathi piggybacking) |
| Disk prefix cache restart (`--kv-disk-dir`) | `0.51 s` (`32K`) / `1.09 s` (`128K`) TTFT | `7.86x` / `17.33x` faster than cold prefill (`100%` exact) |
| Resident server UMA (`1M` / `32K`, `c32`) | `60.75 GB` / `52.88 GB`, `~3.5 s` warm (`18.3 s` cold) | SGLang `~90 GiB` / `~525 s`, vLLM `~110 s` |
| Low-memory `--ple-disk` (`1M`, `c32`) | `40.28 GB`, `9.02 s` cold boot (`2.03x`) | `-20.47 GB` UMA, `170.7` code DFlash2 (`0.000e+00` logit diff) |
| Qwen4 ViT encode (`384x192` / `768x768` / `1024x1024` / `1536x1536`) | `6.54` / `40.32` / `82.59` / `278.24 ms` (`+0.89 GB` UMA) | `2.32x` to `29.57x` vs naive CUDA, `0.0%` text-only overhead (`--no-vision`) |

### Quality and reliability

| Gate | Sparkles `v1.5.0` (H2 NVFP4) | Reference or requirement |
|---|---|---|
| Paired quality (`344` items, greedy) | `88.37%` pooled (`304/344`) | `86.63%` 110 GB BF16 (`p = 0.3616`, `~20x` faster) |
| Per-suite parity (HumanEval / GSM8K / MMLU-Pro / IFEval) | `95.1%` / `95.0%` / `77.1%` / `74.0%` | BF16: `92.1%` / `98.3%` / `75.7%` / `70.0%` |
| 4-tier live OpenCode gate (`burst`, `128k`, `256k`, `1m`) | `24/24` `unittest`, `219/219` valid tools | Single zero-flag server, `0` restarts, `0` 5xx, `0` leaks |
| OOD Redis C prefill fidelity (`1,536` tok) | `0.78403` (`+0.54%` delta PPL), `94.08%` Top-1 | BF16 `0.77869`; `5.7x` less PPL loss vs old mode 1 (`+3.06%`), `100.0%` Top-1 at `qsa_boundary_2500` (mode 2 `+0.30%`) |
| Qwen4 vision parity (`BF16` ViT + 35B E2E) | `0.995` to `0.9996` ViT cos, `1.000000` preprocess | Exact `mrope_delta` (`-60`, `-12`, `-70`), `10/10` OCR MTP-1, `max_err = 0` decode |
| Build and `compute-sanitizer` certification | `0` warnings, `0` spills, `0` ABI `CALL.REL` | `16/16` engine, `26/26` serving; `0` sanitizer errors/leaks across v1.0 to v1.5.0 (mode-1 MoE audit in Section 12) |

Full cross-engine tables, near-BF16 mode-1 prefill quality and throughput comparisons, per-prompt breakdowns, Qwen `1207` Batched `MTP-2/3` evaluations, Qwen4 ViT latency and parity tables, Sprint 16 micro-benchmarks, and reproducible CLI commands are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Quick start

### 1. Requirements

- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU
- CUDA Toolkit 13.5 (`/usr/local/cuda-13.5`, cuBLASLt 13.10+) and `g++` (C++17)

### 2. Get the weights

Place the pre-quantized checkpoint, tokenizer files, and DFlash2 drafter under `models/`:

```bash
mkdir -p models
hf download carlid/Sparkles qwen4_recipe_b_plus_h2.q4gb10 qwen4_ple_fp8.bin --local-dir models
hf download Qwen/Qwen4-35B-A3B --include "tiktoken.model" --include "*.json" --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
```

If you downloaded the full BF16 `Qwen/Qwen4-35B-A3B` shards instead of `qwen4_ple_fp8.bin`, run the one-time FP8 PLE pre-bake (`~2.8 s` warm startup afterward), and optionally pack the `Q4VIS1` BF16 vision sidecar (`851.81 MiB`, `333/333` CRC32 verified) for image serving:

```bash
./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B --save-ple-fp8 models/qwen4_ple_fp8.bin

python3 tools/pack_qwen4_vision.py --src models/Qwen4-35B-A3B \
  --out models/qwen4_vision.bin --verify
```

### 3. Build

```bash
make clean && make -j8 all
```

Clean builds compile with `0` warnings, `0` `ptxas` local-memory spills, and `0` ABI `CALL.REL` instructions.

### 4. Start serving

```bash
# Zero-flag universal server: c1..c32, 1K..1M context (89,600 NVFP4 KV pages in 60.75 GB)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10
# Or:
make serve

# Leaner resident footprint for shorter contexts (18,432 NVFP4 pages in 52.88 GB)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10 --max-ctx 32768

# Low-memory 1M server with persistent disk KV cache and Qwen4 card sampling defaults (40.28 GB UMA)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-disk --kv-disk-dir /var/cache/sparkles_kv --kv-disk-max-gb 32 --qwen4-card-defaults

# Qwen 1207 batched MTP-2 for mixed serving (--mtp 3 for structured code/JSON; default is --mtp 1)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10 --mtp 2
```

`sparkles_server` auto-discovers `qwen4_ple_fp8.bin`, `qwen4_vision.bin`, `Qwen4-35B-A3B`, and `Qwen4-35B-A3B-Dflash2` next to `--model` or under `models/` (override with `--vision-weights <path>` or disable with `--no-vision` for `0` extra RAM). It exposes OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, Anthropic `/v1/messages`, and `/health` (including `batch_mtp_depth`).

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Write a CUDA warp reduction in 10 lines."}],
    "max_tokens": 256,
    "temperature": 0.0
  }'
```

Explicit opt-out flags (`--kv-fp8`, `--gdn-state-fp32`, `--no-dflash2`, `--no-dflash2-tree`, `--no-suffix-spec`, `--no-ple-fp8`, `--no-indexer-fp8`, `--no-mtp-tier`, `--no-vision`) remain available for debugging and ablations.

---

## Core capabilities

- **One universal server for `c1..c32` and `1K..1M`.** Continuous batching, Sarathi-style mixed prefill and decode piggybacking, CoW paged NVFP4 KV cache with smart `--max-ctx` auto-sizing, 2Q pinned Radix prefix caching, and `epoll`/`eventfd` lock-free SSE streaming run inside a single `-Isrc`-isolated serving shell.
- **Persistent disk prefix cache and opt-in disk PLE.** `--kv-disk-dir` spills and restores full hybrid checkpoints (paged KV, FP8 indexer, GDN recurrent state, PLE conv history, MTP-1, and DFlash2 taps) with CRC32 integrity, model fingerprinting, and time-decayed budget eviction (`--kv-disk-max-gb`). Opt-in `--ple-disk` streams FP8 PLE rows on demand with 16-thread sorted `pread` and Layer-0 overlap to save `20.47 GB` UMA while keeping resident FP8 PLE as default.
- **Near-BF16 mode-1 prefill.** Default `--prefill-mode 1` runs W4A8 FP8 dense across all 40 layers, a bit-exact 256-token L2-hot FP8 GDN output strip, and the SM121a `Block=512` W4A16 BF16 routed MoE kernel (`0.0000%` weight error, `0` extra VRAM), cutting OOD Redis C delta PPL from `+3.06%` to `+0.54%` at `7,090` / `6,954` / `5,815 tok/s` (`4K` / `8K` / `128K`). Set `SPARKLES_PREFILL_MOE=w4a8` for peak SM121a W4A8 FP8 MoE prefill (`7,751` / `7,538` / `6,258 tok/s`), or `--prefill-mode 2` for BF16 dense plus W4A16 BF16 MoE (`+0.30%` delta PPL at `3,145` / `3,095` / `2,731 tok/s`, `+17.6%` faster than old mode 2).
- **Lossless tiered speculation.** Solo and small-batch waves (`B=1..4`) run chained 2-step adaptive NVFP4 DFlash2 (`kd=10..14`) with 37-node inline-fork DFS tree verification on CUDA 13.5 conditional `SWITCH` and `IF` graphs plus zero-VRAM `SuffixIndex`. Larger waves (`B=5..32`, or `B=2..32` in standalone `qwen4_engine`) tier automatically to unified Batched `MTP-1/2/3` (`--mtp 1` default, `--mtp 2` recommended for Qwen `1207` mixed serving, `--mtp 3` for structured code and JSON) using single-pass `T = kd * B` KV absorb, tiled direct cuBLASLt FP8 `lm_head`, exact greedy and stochastic rejection sampling, GPU `presence_penalty` with in-step draft tracking, `.svec` steering, `--ple-disk`, DFlash2 tap ring sync, and `lazy_graph_captures == 0`.
- **Native CUDA Qwen4 vision and zero-dependency image serving.** Load the standalone `Q4VIS1` BF16 sidecar (`851.81 MiB`, `+0.89 GB` UMA, auto-discovered or `--no-vision`) to run a 27-layer SM121 BF16 Tensor Core ViT (`6.54 ms` at `384x192`, `82.59 ms` at `1024x1024`), an 8-entry shape-keyed CUDA Graph cache, GPU LRU `VisionEmbedCache`, and exact interleaved 3D M-RoPE (`mrope_section=[11, 11, 10]`) on main QSA and 4-token compressed indexer keys with `0.0%` text-only decode overhead. A pure C++17 RFC 4648 base64 and image decoder (`src/core/sparkles_image.h`, `max_err = 0` vs PIL/libjpeg-turbo across PNG, baseline and progressive JPEG, BMP, and PPM) serves images on OpenAI `/v1/chat/completions`, `/v1/responses`, and Anthropic `/v1/messages` with collision-free 2Q Radix (`PageKey::media_hash`) and `.skv` (`SKV_FLAG_HAS_MEDIA`) prefix caching.
- **OpenAI and Anthropic API compatibility.** Serve `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (with `previous_response_id` chaining), and Anthropic `/v1/messages` (streaming SSE, thinking blocks, tool-use deltas, image blocks, and CORS) from one process, plus `--qwen4-card-defaults` and per-request `sampling_preset: "qwen4_card"`.
- **Zero-overhead runtime activation steering (`.svec`).** Preload up to 8 compact BF16 `.svec` files (`164 KB` Rank-1, Rank `1..4`) fused into the Hyper-Connection epilogue with per-slot `extra_body.steering`, `<tool_call>` phase-gating, and `0.0%` unsteered overhead. Create and tune custom `.svec` files with `tools/pack_svec.py` and `tools/svec_lab/`.
- **Live Rex telemetry and sanitizer-certified reliability.** Monitor concurrent serving (`make test-opencode-stress-rex`, `TUI_MODE=grid`) and quality evaluations (`tools/eval_suite.py --rex`) on native multi-pane Rex boards (`tools/rex_board.py`). Every release passes `compute-sanitizer` (`memcheck`, `initcheck`, and `racecheck`) with `0` errors, `0` warnings, and `0` leaked bytes.

---

## Verification and test suites

```bash
make -j8 all build/test_engine_parity build/test_serving_engine build/test_qwen4_vision build/quant_helper
./build/quant_helper --self-test          # 7/7 NVFP4, FP8, Hessian, Block-16 GPTQ/CD self-tests
make test                                 # 16/16 engine parity (W4A8/W4A16 BF16 MoE prefill, Batched MTP-2/3, DFlash2, .svec, --ple-disk)
make test-serving                         # 26/26 serving parity (piggybacking, B=32 MTP-1..3, --kv-disk-dir)
./build/test_qwen4_vision                 # Unit + synthetic ViT parity + VisionEmbedCache LRU tests
python3 tests/test_tokenizer_parity.py    # 14/14 C++ BPE and Jinja chat template parity
python3 tests/test_server_e2e.py          # 22/22 live HTTP/SSE integration tests
python3 tests/test_protocol_adapters.py   # /v1/messages, /v1/responses, presence_penalty, card defaults
python3 tests/test_vision_server_e2e.py   # Live multimodal E2E (OpenAI/Anthropic images, prefix cache, --no-vision)
make test-opencode-stress-quick-rex       # Fast live Rex grid smoke test (burst c4 + cancel)
make test-opencode-stress-rex             # Full single-server 4-tier live Rex gate (burst, 128k, 256k, 1m)
```

---

## Documentation map

| Topic | Document |
|---|---|
| Full `v1.5.0` benchmarks, Qwen `1207` Batched `MTP-2/3`, Qwen4 ViT latency and parity, cross-engine tables, and CLI recipes | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| Engine architecture, SM121a kernel overview, and repository map | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Locked BF16 versus Sparkles H2 quality baseline (`344` paired + `844` full) | [`docs/quality_baseline_v1_3_1.md`](docs/quality_baseline_v1_3_1.md) |
| Block-16 reverse-Cholesky GPTQ (`H2`) and Coordinate Descent (`H3`) ablations | [`docs/quantization_v2_ablation.md`](docs/quantization_v2_ablation.md), [`docs/quantization_v3_ablation.md`](docs/quantization_v3_ablation.md) |
| Multi-model backend registry and `-Isrc` serving shell contract | [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md) |
| Runtime `.svec` activation steering and Pareto auto-research pipeline | [`docs/SVEC_AUTORESEARCH.md`](docs/SVEC_AUTORESEARCH.md) |
| `compute-sanitizer` v1.0 through v1.5.0, Batched `MTP-2/3`, Qwen4 vision, and mode-1 W4A8/W4A16 BF16 MoE prefill certifications | [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md) |
| Native CUDA 13.5 `sm_121a` CompileIQ PTXAS search (`660` evals) | [`docs/compileiq_sm121a_search_v1_4.md`](docs/compileiq_sm121a_search_v1_4.md) |
| Composable native Rex live telemetry boards (`tools/rex_board.py`) | [`.agents/skills/rex-live-board/SKILL.md`](.agents/skills/rex-live-board/SKILL.md) |
| Hugging Face model card and full Sprint 1 through 16E ledger | [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/results_full.tsv`](docs/results_full.tsv) |

---

## License and credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
