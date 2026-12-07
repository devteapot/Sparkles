# Sparkles

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and HTTP/SSE serving server built from scratch for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). It runs 1M-context serving, chained speculative decoding, continuous batching, disk-persisted prefix caching, and OpenAI plus Anthropic APIs in a single binary with zero runtime flags required.

- Source code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` checkpoints and quality baselines: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Base weights: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Speculative drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Performance at a glance (`v1.5.0` on DGX Spark GB10)

### Measurement conditions

- **Hardware**: NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2, 119.6 GiB unified LPDDR5X, measured `255 to 259 GB/s` `cudaMalloc` DRAM bandwidth, CUDA 13.5, cuBLASLt 13.10).
- **Checkpoint and active bytes**: Canonical Block-16 reverse-Cholesky GPTQ checkpoint `qwen4_recipe_b_plus_h2.q4gb10` (`21.7 GB`) with zero-flag defaults (`--kv-nvfp4 --indexer-fp8 --gdn-state-bf16`, FP8 PLE, chained 2-step DFlash2, `B=32` Batched MTP-1). Active weights and state read per decoded token total `2.60 GB`, placing the GB10 physical DRAM bandwidth ceiling at `~100.3 tok/s`.
- **Protocol**: Uncontested single-process measurements with greedy decoding (`temperature = 0.0`) unless noted, exact prompt and output lengths listed per row, plus live multi-turn HTTP/SSE agentic runs (`seed = 42`).

### Headline metrics

| Dimension | Sparkles `v1.5.0` | Context and reference comparison |
|---|---|---|
| Plain decode (`c1`, `128t`, spec off) | `81.3 tok/s` (`81.1%` physical DRAM) | `52.9` vLLM (MTP-1), `33.9 to 36.7` `ds4` |
| Speculative decode (`c1`, chained DFlash2) | `98.0` prose, `108.2` multilingual, `112.7` chat, `175.4` code (`400t`), `182.6` math (`256t`), `261.9` JSON | Full domain range (not JSON only); `56.9` vLLM, `178.7` SGLang, `44.6 to 66.2` `ds4` |
| Concurrent decode (`c4` to `c32`, 1 server) | `c4` `216` prose / `461` code / `776` JSON; `128K` `c4` `232.6` / `c8` `352.6`; `c32` `627.2` live HTTP / `700.3` engine / `753.4` E2E | Single server with automatic `DFlash2` (`B=1..4`) and `MTP-1` (`B=5..32`), `lazy_graph_captures = 0` |
| Long-context prefill (`128K` to `1M`, `c8192`) | `8,767` (`128K`), `8,682` (`256K`), `8,620` (`512K`), `8,604 tok/s` (`1,047,000` tok in `121.69 s`) | Only `1.86%` drop across `8x` context; `73.6 tok/s` `1M` plain decode; `4/4` needles PASS (`M9X4V7KP` at `1M`) |
| Mixed prefill and decode (`2x58.7K + 4dec + 1 short`) | `415.6 ms` short TTFT, `297.0 ms` ITL p99 | `-53.3%` TTFT and `-46.2%` ITL p99 via Sarathi-style piggybacking |
| Disk prefix cache (`--kv-disk-dir`) across restart | `32K` TTFT `4.01 s` to `0.51 s` (`7.86x`); `128K` TTFT `18.83 s` to `1.09 s` (`17.33x`) | Full server restart with CRC32 verification and `100%` exact output parity |
| Memory footprint and startup (resident vs `--ple-disk`) | Resident: `60.75 GB` (`1M`, `c32`) / `52.88 GB` (`32K`), `~3.5 s` warm (`18.31 s` cold). `--ple-disk`: `40.28 GB` (`-20.47 GB`), `9.02 s` cold (`2.03x`) | `--ple-disk` stays within `0.7%` prefill and `2.6%` DFlash2 decode (`170.7` code, `0.000e+00` max logit diff); SGLang `~90 GiB` / `~525 s`, vLLM `~110 s` |
| Paired quality vs 110 GB BF16 (`344` items, greedy) | `88.37%` pooled (`304/344`): HumanEval `95.12%`, GSM8K `95.00%`, MMLU-Pro `77.14%`, IFEval `74.00%` | BF16 reference: `86.63%` (`298/344`: `92.07%`, `98.33%`, `75.71%`, `70.00%`), McNemar `p = 0.3616`, `~20x` faster (`307 to 326` vs `15.27 tok/s`) |
| Real 4-tier OpenCode agentic gate (`seed = 42`) | `24/24` coding tasks pass `unittest`, `219/219` valid tool calls, `136.9 tok/s` `1M` decode (`179.4 s` wall) | Single zero-flag server across `burst c8`, `128k c10`, `256k c5`, `1m c1` with `0` restarts, `0` HTTP 5xx, and `0` leaks |

Full cross-engine tables, per-prompt breakdowns, Sprint 16 micro-benchmarks, and reproducible CLI commands are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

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
hf download Qwen/Qwen4-35B-A3B --include "tokenizer*" "*.json" --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
```

If you downloaded the full BF16 `Qwen/Qwen4-35B-A3B` shards instead of `qwen4_ple_fp8.bin`, run the one-time FP8 PLE pre-bake (`~2.8 s` warm startup afterward):

```bash
./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B --save-ple-fp8 models/qwen4_ple_fp8.bin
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
```

`sparkles_server` auto-discovers `qwen4_ple_fp8.bin`, `Qwen4-35B-A3B`, and `Qwen4-35B-A3B-Dflash2` next to `--model` or under `models/`. It exposes OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, Anthropic `/v1/messages`, and `/health`.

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

Explicit opt-out flags (`--kv-fp8`, `--gdn-state-fp32`, `--no-dflash2`, `--no-dflash2-tree`, `--no-suffix-spec`, `--no-ple-fp8`, `--no-indexer-fp8`, `--no-mtp-tier`) remain available for debugging and ablations.

---

## Core capabilities

- **One universal server for `c1..c32` and `1K..1M`.** Continuous batching, Sarathi-style mixed prefill and decode piggybacking, CoW paged NVFP4 KV cache with smart `--max-ctx` auto-sizing, 2Q pinned Radix prefix caching, and `epoll`/`eventfd` lock-free SSE streaming run inside a single `-Isrc`-isolated serving shell.
- **Persistent disk prefix cache and opt-in disk PLE.** `--kv-disk-dir` spills and restores full hybrid checkpoints (paged KV, FP8 indexer, GDN recurrent state, PLE conv history, MTP-1, and DFlash2 taps) with CRC32 integrity, model fingerprinting, and time-decayed budget eviction (`--kv-disk-max-gb`). Opt-in `--ple-disk` streams FP8 PLE rows on demand with 16-thread sorted `pread` and Layer-0 overlap to save `20.47 GB` UMA while keeping resident FP8 PLE as default.
- **Lossless tiered speculation.** Solo and small-batch waves (`B=1..4`) run chained 2-step adaptive NVFP4 DFlash2 (`kd=10..14`) with 37-node inline-fork DFS tree verification on CUDA 13.5 conditional `SWITCH` and `IF` graphs plus zero-VRAM `SuffixIndex`. Larger waves (`B=5..32`) tier automatically to Batched MTP-1 with exact greedy and stochastic rejection sampling, GPU `presence_penalty` with in-step draft tracking, and `lazy_graph_captures == 0`.
- **OpenAI and Anthropic API compatibility.** Serve `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (with `previous_response_id` chaining), and Anthropic `/v1/messages` (streaming SSE, thinking blocks, tool-use deltas, and CORS) from one process, plus `--qwen4-card-defaults` and per-request `sampling_preset: "qwen4_card"`.
- **Zero-overhead runtime activation steering (`.svec`).** Preload up to 8 compact BF16 `.svec` files (`164 KB` Rank-1, Rank `1..4`) fused into the Hyper-Connection epilogue with per-slot `extra_body.steering`, `<tool_call>` phase-gating, and `0.0%` unsteered overhead. Create and tune custom `.svec` files with `tools/pack_svec.py` and `tools/svec_lab/`.
- **Live Rex telemetry and sanitizer-certified reliability.** Monitor concurrent serving (`make test-opencode-stress-rex`, `TUI_MODE=grid`) and quality evaluations (`tools/eval_suite.py --rex`) on native multi-pane Rex boards (`tools/rex_board.py`). Every release passes `compute-sanitizer` (`memcheck`, `initcheck`, and `racecheck`) with `0` errors, `0` warnings, and `0` leaked bytes.

---

## Verification and test suites

```bash
make -j8 all build/test_engine_parity build/test_serving_engine build/quant_helper
./build/quant_helper --self-test          # 7/7 NVFP4, FP8, Hessian, Block-16 GPTQ/CD self-tests
make test                                 # 14/14 engine parity (chained DFlash2, .svec, --ple-disk)
make test-serving                         # 25/25 serving parity (piggybacking, B=32 MTP-1, --kv-disk-dir)
python3 tests/test_tokenizer_parity.py    # 14/14 C++ BPE and Jinja chat template parity
python3 tests/test_server_e2e.py          # 22/22 live HTTP/SSE integration tests
python3 tests/test_protocol_adapters.py   # /v1/messages, /v1/responses, presence_penalty, card defaults
make test-opencode-stress-quick-rex       # Fast live Rex grid smoke test (burst c4 + cancel)
make test-opencode-stress-rex             # Full single-server 4-tier live Rex gate (burst, 128k, 256k, 1m)
```

---

## Documentation map

| Topic | Document |
|---|---|
| Full `v1.5.0` benchmarks, cross-engine tables, and CLI recipes | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| Engine architecture, SM121a kernel overview, and repository map | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Locked BF16 versus Sparkles H2 quality baseline (`344` paired + `844` full) | [`docs/quality_baseline_v1_3_1.md`](docs/quality_baseline_v1_3_1.md) |
| Block-16 reverse-Cholesky GPTQ (`H2`) and Coordinate Descent (`H3`) ablations | [`docs/quantization_v2_ablation.md`](docs/quantization_v2_ablation.md), [`docs/quantization_v3_ablation.md`](docs/quantization_v3_ablation.md) |
| Multi-model backend registry and `-Isrc` serving shell contract | [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md) |
| Runtime `.svec` activation steering and Pareto auto-research pipeline | [`docs/SVEC_AUTORESEARCH.md`](docs/SVEC_AUTORESEARCH.md) |
| `compute-sanitizer` v1.0 through v1.5.0 zero-hazard certifications | [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md) |
| Native CUDA 13.5 `sm_121a` CompileIQ PTXAS search (`660` evals) | [`docs/compileiq_sm121a_search_v1_4.md`](docs/compileiq_sm121a_search_v1_4.md) |
| Composable native Rex live telemetry boards (`tools/rex_board.py`) | [`.agents/skills/rex-live-board/SKILL.md`](.agents/skills/rex-live-board/SKILL.md) |
| Hugging Face model card and full Sprint 1 through 16E ledger | [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/results_full.tsv`](docs/results_full.tsv) |

---

## License and credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
