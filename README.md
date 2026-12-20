# Sparkles

Sparkles is a C++17 and CUDA 13.5 inference engine, HTTP/SSE server (`build/sparkles_server`), and C11 monitor CLI (`build/sparkles`) for NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). Each backend compiles its own SM121 kernels with no shared hot-path abstractions.

- Source: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized Qwen4 checkpoints: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)

## Supported models

- **Qwen4-35B-A3B (`--arch qwen4`).** 40-layer hybrid GDN/QSA MoE (21.7 GB NVFP4), 1M VMM KV, 27-layer CUDA ViT, Leviathan DFlash2 and MTP, `.svec` steering. Weights: [`Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- **Inkling-2-Mini (`--arch inkling2`).** 30B-A3B looped hybrid SWA/Full MoE (24 physical, 48 logical layers), native SM121 NVFP4 and MXFP8 prefill, exact 2-stage Q2 greedy `lm_head`, 1M VMM FP8 KV, 23-layer CUDA ViT, adaptive Leviathan DSpark NVFP4. Weights: `thinkingmachines/Inkling-2-Mini`.
- **Mistral 5 Nano and Flash (`--arch m5`).** 95.2B-A6.7B Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) and 422B-A24B Flash (`NemotronShortcut`). Native MXFP4 experts, MXFP8 default (`--dense-mode nvfp4` opt-in), exact 2-stage Q2 greedy `lm_head`, 1M VMM FP8 KV and DSA indexer, hybrid consensus-suffix and adaptive MTP (`k=4..7`, `c1..c8`), 30-layer Pixtral ViT (`--vision-fp8`), `.svec` steering.

## Headline performance on DGX Spark GB10

Measured uncontested on GB10 (`sm_121a`, 48 SMs, 119.6 GiB UMA, CUDA 13.5) at `temperature = 0.0` unless noted. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full sweeps, cross-engine tables, and methodology.

| Model | `c1` decode (tok/s) | Concurrent (tok/s) | Prefill (tok/s) | Memory / load | Quality and context |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (Q4GB10 H2) | 81.6 AR; 161.1 greedy / 151.2 sampled | c4 337.7 code / 698.8 JSON; c32 949.3 SSE | 7,535 (4K), 7,665 (8K), 7,115 (128K) | 50.9 GB (1M c32), 3.5 s warm | 88.4% (304/344), 11/12 smoke, 1M 4/4 needles |
| **Inkling-2-Mini** (FP8 KV, INT8, DSpark) | 55.8 AR; 112.4 code/JSON, 64.7 prose (109.9/56.4 sampled) | c4 197.0, c8 226.6, c32 959.5 greedy / 478.0 sampled | 5,166 (8K), 4,541 (32K), 2,785 (128K), 2,030 (256K) | 19.6 GB (1M VMM, 79.6 GiB free) | 11/12 smoke (98.8), 12/12 needles (8K to 256K) |
| **M5 Nano** (FP8 default) | 45.9 AR; MTP+suffix 132.1 code, 88.4 JSON, 71.6 prose | c1 67.2, c8 268.9, c32 517.2 (565.0 warm) | 7,877 (4K), 7,654 (32K), 6,884 (128K), 3,080 (1M) | 55.1 GiB GPU, 78.0 GiB UMA (87.3 GiB 1M) | 12/12 smoke (97.8), 32/32 hard-32, 1M 3/3 needles |
| **M5 Nano** (R5 `--dense-mode nvfp4`) | 62.4 AR; MTP+suffix 145.1 code, 104.8 math, 89.7 prose | c1 91.1, c8 300.6, c32 575.0 (564.8 warm) | 8,065 (4K), 7,857 (32K), 7,055 (128K) | 53.8 GiB GPU, 76.5 GiB peak UMA | 12/12 smoke (123.9), 32/32 hard-32 (106.5) |

## Quickstart

### Build

Sparkles requires DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x, CUDA 13.5, `g++` (C++17), and `gcc` (C11).

```bash
make -j$(nproc) all
make -j$(nproc) all ENABLE_QWEN4=1 ENABLE_INKLING2=0 ENABLE_M5=0
nix build .#sparkles
```

### Get weights

```bash
mkdir -p models
hf download carlid/Sparkles qwen4_recipe_b_plus_h2.q4gb10 qwen4_ple_fp8.bin --local-dir models
hf download Qwen/Qwen4-35B-A3B --include "tiktoken.model" --include "*.json" --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
```

Place Inkling-2-Mini or Mistral 5 Nano safetensors under `models/` and pass that path to `--model`.

### Serve and monitor

`build/sparkles` launches `sparkles_server`, lists live instances, and attaches the terminal monitor (`--arch auto` detects the backend from `--model`).

```bash
./build/sparkles serve --arch m5 --model models/Mistral-5-Nano --port 8080
./build/sparkles top --attach
./build/sparkles ps
./build/sparkles health --json
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Mistral-5-Nano","messages":[{"role":"user","content":"Write a CUDA warp reduction."}],"max_tokens":256,"temperature":0.0}'
```

Endpoints include OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), CPU-only `POST /tokenize`, `/stats`, and `/health`.

## Key capabilities

- **Zero-`-lcuda` VMM KV and disk prefix cache.** `src/core/vmm_slab.h` commits physical KV pages on demand without graph recaptures, paired with CoW paged KV and `--kv-disk-dir` `.skv` caching.
- **Lossless speculative decoding.** Runs Leviathan sampled DFlash2 (`qwen4`), DSpark NVFP4 (`inkling2`), adaptive single-stream and batched MTP (`qwen4`, `m5`), hybrid consensus-suffix drafting (`m5`), and a CPU `SuffixIndex` drafter.
- **Native CUDA vision encoders.** Runs a 27-layer 3D M-RoPE ViT (`qwen4`), a 23-layer ViT (`inkling2`), and a 30-layer Pixtral ViT (`m5`, `--vision-fp8`), fed by a C++17 image decoder.
- **OpenAI and Anthropic serving plus `sparkles` CLI.** Pairs Sarathi batching, `epoll`/`eventfd` SSE streaming, tool calling, and GB10 P-core pinning with the pure-C11 `build/sparkles` CLI.
- **Runtime `.svec` steering and Rex telemetry.** Runs rank 1 to 4 `.svec` steering with zero unsteered overhead ([SVEC_AUTORESEARCH.md](docs/SVEC_AUTORESEARCH.md)) and Rex boards (`tools/rex_board.py`).

## Quality and testing

Sparkles validates changes across five tiers. See [TESTING.md](docs/TESTING.md) for Compute Sanitizer rules and release checklists.

```bash
make test-cpu && make test-cli                 # Tier 1: CPU, docs, CLI
make test && make test-serving && make test-m5 # Tier 2: CUDA parity
make test-vectors-qwen4 && make test-vectors-inkling2 && make test-vectors-m5 # Tier 3
make test-quality-smoke BASE_URL=http://127.0.0.1:8080 ARCH=m5 # Tier 4
```

## Branch model

- **`main`.** Production backends (`qwen4`, `inkling2`, `m5`), `sparkles_server`, `sparkles` CLI, shared tools, locked baselines, and the 5-tier QA suite.
- **`autoresearch/qwen4-gb10`.** Qwen4-35B-A3B protocol, BF16 oracle logs, and ledgers (`v1.9.0`).
- **`autoresearch/inkling2-gb10`.** Inkling-2-Mini protocol, HF oracle scripts, and ledgers.
- **`autoresearch/m5-nano-gb10`.** Mistral 5 Nano protocol, profiling scripts, and `results_m5.tsv`.

## Documentation map

| Topic | Document |
|---|---|
| Architecture, serving shell, CLI, and file maps | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Verified GB10 benchmarks across all models | [BENCHMARKS.md](docs/BENCHMARKS.md) |
| 5-tier QA, UMA-safe `racecheck`, and release checks | [TESTING.md](docs/TESTING.md) |
| Empirical GB10 (`sm_121a`) hardware roofline | [hardware_profile.md](docs/hardware_profile.md) |
| Runtime `.svec` steering and Pareto search | [SVEC_AUTORESEARCH.md](docs/SVEC_AUTORESEARCH.md) |
| Native Rex telemetry boards (`tools/rex_board.py`) | [rex-live-board](.agents/skills/rex-live-board/SKILL.md) |
| New model integration and bootstrap workflow | [sparkles-model-bootstrap](.agents/skills/sparkles-model-bootstrap/SKILL.md) |
| Contributor policy and pull request rules | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request. Sparkles does not accept contributions written, modified, reviewed, or generated with Claude, Claude Code, or any Anthropic model. This policy covers contributor tooling and models only. The server keeps its `/v1/messages` compatibility endpoint.

## License and credits

Licensed under the [MIT License](LICENSE). Built for Qwen4-35B-A3B, Inkling-2-Mini, and Mistral 5 Nano, informed by `antirez/ds4` and DGX Spark (`sm_121a`) roofline analysis.
