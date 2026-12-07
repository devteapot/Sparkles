# Sparkles

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and OpenAI-compatible HTTP/SSE server built from scratch for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). It delivers 1M-context serving, chained speculative decoding, continuous batching, and exact BF16-equivalent accuracy in a single binary with zero runtime flags required.

- Source code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` checkpoints and quality baselines: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Base weights: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Speculative drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Performance at a glance (`v1.4.0` on DGX Spark GB10)

All Sparkles numbers use the canonical Block-16 GPTQ checkpoint (`qwen4_recipe_b_plus_h2.q4gb10`, `21.7 GB`) with default zero-flag settings (`--kv-nvfp4 --indexer-fp8 --gdn-state-bf16`, chained 2-step DFlash2, `B=32` Batched MTP-1).

| Metric (DGX Spark GB10, `sm_121a`) | Sparkles `v1.4.0` | Reference comparison |
|---|---|---|
| Single-user plain decode (`c1`) | `81.3 tok/s` (`81.1%` DRAM) | `52.9` vLLM (MTP-1) / `33.9..36.7` `ds4` |
| Single-user speculative decode (`c1`, chained DFlash2) | `175.4` code / `182.6` math / `261.9` JSON | `56.9` vLLM / `178.7` SGLang / `44.6..66.2` `ds4` |
| Concurrent decode (`c4` DFlash2 / `c32` Batched MTP-1) | `461..776` (`c4`) / `627..753` (`c32`) | Single-server `c1..c32` with `lazy_graph_captures = 0` |
| Long-context prefill (`128K` / `256K` / `512K` / `1M`) | `8,767` / `8,682` / `8,620` / `8,604 tok/s` | `1,047,000` tokens in `121.69 s` (`M9X4V7KP` PASS) |
| Mixed prefill + decode latency (`2x58.7K + 4dec`) | `415.6 ms` short TTFT / `297.0 ms` ITL p99 | `-53.3%` TTFT and `-46.2%` ITL p99 via Sarathi piggybacking |
| Quality versus 110 GB exact BF16 (`344` paired items) | `88.37%` pooled (`102.01%` BF16 retention) | `86.63%` BF16 (`p = 0.3616`, ~20x faster than BF16) |
| Server footprint and warm startup | `60.75 GB` (`1M`, `c32`) / `52.88 GB` (`32K`), `~3.5 s` | `~90 GiB` / `~525 s` SGLang, `~110 s` vLLM |

Full cross-engine tables, per-prompt breakdowns, and 4-tier OpenCode stress results are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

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

# Leaner footprint for shorter contexts (18,432 NVFP4 pages in 52.88 GB, saving 7.87 GB)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10 --max-ctx 32768
```

`sparkles_server` auto-discovers `qwen4_ple_fp8.bin`, `Qwen4-35B-A3B`, and `Qwen4-35B-A3B-Dflash2` next to `--model` or under `models/`. It exposes `/v1/chat/completions` (streaming SSE, `<think>` separation, partial JSON tool-call deltas), `/v1/completions`, `/v1/models`, and `/health`.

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
- **Lossless tiered speculation.** Solo and small-batch waves (`B=1..4`) run chained 2-step adaptive NVFP4 DFlash2 (`kd=10..14`) with 37-node inline-fork DFS tree verification on CUDA 13.5 conditional `SWITCH` and `IF` graphs plus zero-VRAM `SuffixIndex`. Larger waves (`B=5..32`) tier automatically to Batched MTP-1 with exact greedy and stochastic rejection sampling and `lazy_graph_captures == 0`.
- **Zero-overhead runtime activation steering (`.svec`).** Preload up to 8 compact BF16 `.svec` files (`164 KB` Rank-1, Rank `1..4`) fused into the Hyper-Connection epilogue with per-slot `extra_body.steering`, `<tool_call>` phase-gating, and `0.0%` unsteered overhead. Create and tune custom vectors with `tools/pack_svec.py` and `tools/svec_lab/`.
- **Live Rex telemetry and evaluation tooling.** Monitor concurrent serving (`make test-opencode-stress-rex`, `TUI_MODE=grid`), benchmark sweeps, and quality evaluations (`tools/eval_suite.py --rex`) on native multi-pane Rex boards with deterministic JSONL replay (`tools/rex_board.py`).
- **Sanitizer-certified reliability.** Every release passes `compute-sanitizer` (`memcheck`, `initcheck`, and `racecheck`) with `0` errors, `0` warnings, and `0` leaked bytes, plus a single-server 4-tier live OpenCode stress gate (`24/24` sessions, `219/219` valid tool calls, `0` restarts).

---

## Verification and test suites

```bash
make -j8 all build/test_engine_parity build/test_serving_engine build/quant_helper
./build/quant_helper --self-test          # 7/7 NVFP4, FP8, Hessian, Block-16 GPTQ/CD self-tests
make test                                 # 13/13 engine parity (incl. chained DFlash2 & .svec)
make test-serving                         # 24/24 serving parity (incl. mixed piggybacking & B=32 MTP-1)
python3 tests/test_tokenizer_parity.py    # 14/14 C++ BPE and Jinja chat template parity
python3 tests/test_server_e2e.py          # 22/22 live HTTP/SSE integration tests
make test-opencode-stress-quick-rex       # Fast live Rex grid smoke test (burst c4 + cancel)
make test-opencode-stress-rex             # Full single-server 4-tier live Rex gate (burst, 128k, 256k, 1m)
```

---

## Documentation map

| Topic | Document |
|---|---|
| Full `v1.4.0` benchmarks, cross-engine tables, and CLI recipes | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| Engine architecture, SM121a kernel overview, and repository map | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Locked BF16 versus Sparkles H2 quality baseline (`344` paired + `844` full) | [`docs/quality_baseline_v1_3_1.md`](docs/quality_baseline_v1_3_1.md) |
| Block-16 reverse-Cholesky GPTQ (`H2`) and Coordinate Descent (`H3`) ablations | [`docs/quantization_v2_ablation.md`](docs/quantization_v2_ablation.md), [`docs/quantization_v3_ablation.md`](docs/quantization_v3_ablation.md) |
| Multi-model backend registry and `-Isrc` serving shell contract | [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md) |
| Runtime `.svec` activation steering and Pareto auto-research pipeline | [`docs/SVEC_AUTORESEARCH.md`](docs/SVEC_AUTORESEARCH.md) |
| `compute-sanitizer` v1.0 through v1.4.0 zero-hazard certifications | [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md) |
| Native CUDA 13.5 `sm_121a` CompileIQ PTXAS search (`660` evals) | [`docs/compileiq_sm121a_search_v1_4.md`](docs/compileiq_sm121a_search_v1_4.md) |
| Composable native Rex live telemetry boards (`tools/rex_board.py`) | [`.agents/skills/rex-live-board/SKILL.md`](.agents/skills/rex-live-board/SKILL.md) |
| Hugging Face model card and full Sprint 1 through 15E ledger | [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/results_full.tsv`](docs/results_full.tsv) |

---

## License and credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
