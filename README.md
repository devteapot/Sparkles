# Sparkles

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and unified HTTP/SSE server for NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). One serving binary (`build/sparkles_server --arch <qwen4|inkling2|m5>`) exposes OpenAI and Anthropic endpoints over three compile-time specialized SM121 model backends with zero shared hot-path abstractions.

- Source repository: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized Qwen4 checkpoints: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)

## Supported models

- **Qwen4-35B-A3B (`--arch qwen4`).** 40-layer hybrid Gated DeltaNet and Qwen Sparse Attention MoE (`21.7 GB` Block-16 GPTQ NVFP4 checkpoint), 1M context on zero-`-lcuda` CUDA VMM demand-paged KV, 27-layer CUDA vision encoder with 3D M-RoPE, lossless Leviathan sampled and chained DFlash2, adaptive batched MTP-1 to MTP-3, 1-pass Top-20 GPU sampler, disk-persisted prefix caching, and runtime `.svec` activation steering. Weights: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- **Inkling-2-Mini (`--arch inkling2`).** 30B-A3B looped hybrid Sliding-Window and Full Attention MoE (`24` physical layers run as `48` logical layers with NVFP4 and MXFP8 experts), 1M-ready CUDA VMM demand-paged Full, SWA, and DSpark KV, 23-layer CUDA vision encoder, lossless Leviathan sampled DSpark NVFP4 drafter, Group-32 FP8 KV cache, 1-pass Top-20 GPU sampler, and disk-persisted prefix caching. Weights: `thinkingmachines/Inkling-2-Mini`.
- **Mistral 5 Nano and Flash (`--arch m5`).** 95.2B-A6.7B Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) and 422B-A24B Flash (`NemotronShortcut` architecture). Nano runs 44 merged layers with 3-stream Wide Residual and fused `WideWrite+WideReadRMSNorm` (`0-ULP` bit-exact, automatic unfused fallback when `.svec` steering is active), 3-Householder Gated DeltaProduct (GDP) with single-kernel persistent ring WY prefill (`k_gdp_wy_ring_f16`, `3.56 MiB` L2-resident ring, FP32 ring-decay, `L2::evict_last` ring and conv-tail pinning, relaxed-spin plus single-acquire sync, fused `k_gdp_discard_l2` cutting `36` launches/chunk, 7-barrier `Prep`, fused exact FP32 `RMSNormGated`) and `T=2..8` 2-CTA register-resident GDP verify, NoPE MQA FlashAttention-2 with direct double-buffered `cp.async.cg.16` raw E4M3 K/V and exact FP32 Group-32 scales (`2-CTA/SM` sparse, `3-CTA/SM` `LDG.256` for `ctx > 49,152`, `BQ=8` `512t` dense) paired with a native Group-32 FP8 4-head DSA Lightning Indexer (`topk = 2048`, SM121 `FP8 x FP8` `QMMA.16832` scoring with uniform scale loads, monotonic BF16 scores with 3-CTA/SM exact ascending-index 2-pass `12+4`-bit radix Top-K, and L2 sub-batching) on `VmmSlab`, full `1M` (`1,048,576`) context with sub-batched `d_sdsa_scores` (`<= 256 MiB`) and 64-bit KV offsets, 512-expert top-10 Shortcut Latent MoE with a shared expert, fused `Linear + Clamped ReLU²` decode (`-32` launches/step across `T <= 63`, `0-ULP` bit-exact), register-lean (`79/96` regs, `STACK:0 LOCAL:0`) persistent `192`-CTA dynamic-M MXFP4 decode kernels with dynamic atomic work-stealing (`g_m5_dedup_work_ctr[2]`) and `M_TILE=128` 2-pass Up-Proj for `T=5..8`, and Early-TMA MXFP4 prefill (`46.22 GiB` zero-copy weights) with fused MoE acc-zero (`-28` `cudaMemsetAsync` calls/chunk), 2-CTA TMA64 double-prefetch, skinny-M BF16 TMA `BK=64` (`k_m5_bf16_tma_64x128x64`), and L2 discard (`l2_discard_128b`), native `qscale_weight` MXFP8 dense projections (`M5_DENSE_FP8`, with opt-in `R5` `--dense-mode nvfp4` using native SM121 2-term NVFP4 `OMMA.SF.16864` Early-TMA prefill, dedicated `k_linear_nvfp4_t1_fast`, `k_linear_nvfp4_tm_smem`, 256-bit `k_linear_nvfp4_hmma_k256`, `192`-CTA `fc1_latent`, and `lm_head` `ST_EF` at `T=16`), Stage-2 fused 0-ULP `Clamped ReLU²` inside both `MXFP8` (`REG:210`) and `NVFP4` (`REG:240`) Early-TMA prefill epilogues (`-32` launches and `-2.68 GB` DRAM R/W on `4096t`, plus zero-barrier last-CTA `l2_discard_128b` of `d_x_e4m3`), default-on SM121 Programmatic Dependent Launch (`griddepcontrol`, `ACQBULK=63 / PREEXIT=67` in MTP draft graphs, `SPARKLES_M5_PDL=0` to opt out), Group-32 FP8 KV cache (`dsa.fp8_kv_cache`) on `VmmSlab`, adaptive deep MTP `k=4..7` (`width <= 8`, `--mtp-depth <0..7>`, default `7` adaptive for `B == 1` with measured Wave 14+15D `T_round(1,2,3,5,7)` calibration, 10-round warmup, and exponential backoff, strictly clamped `<= 3` for `B >= 2`) and batched `c1..c8` full-prompt `mtp_history` greedy and Leviathan stochastic MTP-3 with fused `Clamped ReLU²` in `shared_up_proj`, 4-CTA/SM `T=1` and swizzled-SMEM `B=2..8` 64K Tekken NVFP4 draft `lm_head`, fused `mtp_dual_rmsnorm_u4_kernel`, zero-copy strided batched QKV (`-6` to `-14` graph nodes), fused online argmax, lossless on-GPU NVFP4 MTP dense body, CoW 4096-token host checkpoints, deterministic ascending-index MTP SDSA tie-breaking, demand-paged `VmmSlab` deep GDP checkpoints, transactional EOS rollback, `ignore_eos` support, Split-K MQA, pre-warmed `K in {2, 3, 4, 6, 8}` (`B == 1`) and dense and sparse `B=1..8, K=2..4` Fork-Join CUDA Graphs (`lazy_graph_captures = 0`), zero-overhead CUDA-Graph-safe `.svec` activation steering, SuffixIndex, a 30-layer Pixtral vision encoder, Tekken V15 tokenizer, and `default_min_p = 0.005`.

## Headline performance on DGX Spark GB10

Measured uncontested on NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 119.6 GiB unified LPDDR5X, 255 to 259 GB/s DRAM, CUDA 13.5, cuBLASLt 13.10) at `temperature = 0.0` unless noted. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full sweeps, cross-engine comparisons, and CLI recipes.

| Model | `c1` decode (tok/s) | Concurrent decode (tok/s) | Prefill (tok/s) | Startup UMA / load | Quality and context gate |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (`Q4GB10 H2`, `21.7 GB`) | `81.61` plain (`81.3%` DRAM); `161.1` greedy DFlash2 (6-domain mean); `151.24` sampled `T=0.7 k=20` | `c4` `337.70` code / `698.84` JSON; `B=32` `1,809.40` (`4K`) / `1,703.48` (`8K`); `c32` SSE `949.28` `code_json` / `739.28` `mixed6` | `7,535` (`4K`) / `7,665` (`8K`) / `7,115` (`128K`) W4A16; `7,844` / `8,195` / `7,803` opt-in `nvfp4_2term` | `50.88 GB` (`1M c32`), `46.15 GB` (`128K c1`), `~3.5 s` warm (`18.3 s` cold) | `88.37%` (`304/344`) paired vs `86.63%` BF16; `11/12` `hard-smoke`; `1M` `4/4` needles PASS |
| **Inkling-2-Mini** (`--kv-fp8 --dense-int8 --dspark-nvfp4`) | `70.0` code/JSON, `53.2` mixed (Leviathan sampled `T=0.7 k=20`); `81.2` at `8K` | `c32` greedy `959.5` agg (`1,122.6` dec_agg); `c16` sampled `300.9` code/JSON; `c32` sampled `478.0` mixed | `2,754` (`8K`) / `2,595` (`32K`) / `2,013` (`128K`) | `20.37 GB` (`c32 @ 16K`, `-13.12 GB` VMM); `20.38 GB` (`c32 @ 1M`, `614.66 GiB` VA) | `11/12` (`91.67%`) `hard-smoke`; `12/12` needles (`8K` to `256K`); `4/4` `opencode_stress` |
| **Mistral 5 Nano** (`95.2B-A6.7B`, zero-flag default + opt-in `R5`) | `41.0` AR (`50.57 GiB`, PDL ON, `0.00000` KLMax); adaptive MTP (`a7`, `100%` `AR == k3 == a7` across 4 greedy prompts): `89.54` `code_raw`, `81.47` `json_clean`, `77.06` `math_short`, `54.49` `prose_greedy`, `59.06` `prose_stoch`; opt-in `R5` (`--dense-mode nvfp4`): `53.9` to `54.1` AR, `106.08` `code_raw`, `95.60` `math_short`, `86.17` `json_clean`, `65.50` `prose_greedy`, `62.12` `prose_stoch` | Canonical `M5_DENSE_FP8` (`53.84 GiB` GPU, `75.62 GiB` peak UMA): `c1` `70.09` (`89.95` dec/req), `c2` `96.05`, `c4` `147.17`, `c8` `240.86`, `c16` `279.90`, `c32` `458.14` mixed 4-domain / `494.62` warm short-prompt (`504.82` matched `--no-mtp`); opt-in `R5` (`--dense-mode nvfp4`, `52.55 GiB` GPU, `-1.29 GiB` VRAM, `74.18 GiB` peak UMA): `c1` `87.35` (`108.94` dec/req), `c2` `117.72`, `c4` `155.50`, `c8` `249.19`, `c16` `304.03`, `c32` `487.90` mixed 4-domain / `551.46` warm short-prompt (`481.74` matched `--no-mtp`) (`lazy_graph_captures = 0`) | Opt-in `R5`: `8,083.3` (`4,096t`, peak `8,100.9`, `+5.45%`), `7,856.6` (`32,768t`, peak `7,870.0`, `+4.48%`), `7,055.3` (`128K`, `+3.85%`); canonical `M5_DENSE_FP8`: `7,896.0` (`4,096t`, peak `7,896.9`, `+2.80%`), `7,654.0` (`32,768t`, `+4.83%`), `6,883.9` (`128K`, `+4.16%`), `3,162.3` (`256K`), Wave 14C `1M` cold `3,079.80` (`325.94 s`, `2.20x` faster) | `5.45 s` load / `6.61 s` ready (`B=32, 4K` `VmmSlab`); `32K` unified `1.879 GiB` peak `VmRSS` / `73.37 GiB` peak UMA; Wave 14C `1M` `53.01 GiB` GPU boot / `87.27 GiB` peak UMA / `2.87 GiB` peak server `VmRSS` (`6.34x` smaller / `-15.34 GiB` via CoW); `0.0000 GiB` deep GDP checkpoint overhead at boot, prose, and `c=4`; `MemFree >= 53 GiB` during load | Paired `hard-smoke` (`c=4`): `12/12` (`100.00%`) on both FP8 (`86.7 agg tok/s`) and opt-in `R5` (`119.1 agg tok/s`, `+37.4%` vs FP8); Wave 14C `hard-32` (`c=4`): `32/32` (`100.00%`) on both FP8 (`78.86`) and `R5` (`106.52 agg tok/s`, `+35.1%`); `32K` unified (`31,645t`, `6,710.7 tok/s` cold, `3/3` needles, `0.176 s` / `0.175 s` hits, `69.29` to `72.71 tok/s` MTP); Wave 14C `1M` (`1,003,835t`, `3/3` needles, `0.294 s` / `0.318 s` hits, `52.50` pooled / `58.42` peak MTP); `4/4` vectors (`0.00000` KLMax, `32/32=` exact) |

## Quickstart

### Requirements and build

Sparkles requires an NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU, CUDA Toolkit 13.5 (`/usr/local/cuda-13.5`, cuBLASLt 13.10+), and `g++` with C++17 support.

```bash
# Native build (builds sparkles_server, qwen4_engine, inkling2_engine, m5_engine)
make -j$(nproc) all

# Disable individual backends at compile time if needed
make -j$(nproc) all ENABLE_QWEN4=1 ENABLE_INKLING2=0 ENABLE_M5=0

# Or build / enter a dev shell with the Nix flake (aarch64-linux, sm_121a)
nix build .#sparkles
nix develop
```

Clean builds produce `0` compiler warnings, `0` `libcuda.so` `DT_NEEDED` entries, and `0` `ptxas` local-memory spills.

### Get weights

```bash
# Qwen4-35B-A3B pre-quantized checkpoint, tokenizer, and DFlash2 drafter
mkdir -p models
hf download carlid/Sparkles qwen4_recipe_b_plus_h2.q4gb10 qwen4_ple_fp8.bin --local-dir models
hf download Qwen/Qwen4-35B-A3B --include "tiktoken.model" --include "*.json" --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
```

For Inkling-2-Mini (`models/Inkling-2-Mini`) and Mistral 5 Nano (`models/Mistral-5-Nano`), place the downloaded safetensors directory under `models/` and pass it to `--model`. Optional Qwen4 vision sidecar packing (`tools/pack_qwen4_vision.py`) is documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### Serve

```bash
# Qwen4-35B-A3B universal server (c1 to c32, 1K to 1M context, 50.88 GB startup UMA)
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10

# Inkling-2-Mini production server (FP8 KV, INT8 dense, NVFP4 DSpark, disk prefix cache)
./build/sparkles_server --arch inkling2 --model models/Inkling-2-Mini \
  --kv-fp8 --dense-int8 --dspark-nvfp4 --kv-disk-dir /var/cache/sparkles_ink2_kv

# Mistral 5 Nano zero-flag server (MXFP4 experts, MXFP8 dense, SM121 PDL, FP8 KV + FP8 DSA indexer on VmmSlab, B==1 deep MTP k=4..7 and c1..c8 batched MTP-3, .svec steering, Pixtral vision)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --port 8080
```

`--arch auto` (default) inspects the `--model` path and selects the matching backend. The server exposes OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, Anthropic `/v1/messages`, model-agnostic CPU-only `POST /tokenize` (`prompt` and `messages` modes without acquiring the GPU scheduler lock), and `/health`.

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

## Key capabilities

- **Bespoke SM121a kernels.** Each model backend compiles its own dimensions, weight formats (NVFP4, MXFP4, MXFP8, FP8, INT8, BF16), and CUDA Graphs inside `src/models/<arch>/`, while the serving shell compiles with `-Isrc` only.
- **Zero-`-lcuda` CUDA VMM demand-paged KV.** `src/core/vmm_slab.h` resolves `cuMem*` driver symbols at runtime, commits physical memory on demand at fixed virtual addresses with zero CUDA Graph recaptures (`lazy_graph_captures = 0`), and pairs with CoW paged KV and `--kv-disk-dir` `.skv` disk prefix caching.
- **Lossless speculative decoding.** Includes default-on Leviathan sampled and chained DFlash2 (`qwen4`), Leviathan sampled DSpark (`inkling2`), adaptive batched MTP-1 to MTP-3 (`qwen4`, `m5`, with `B == 1` adaptive deep MTP `k=4..7` on `m5`), and a zero-VRAM CPU `SuffixIndex` n-gram drafter.
- **Native CUDA vision encoders.** Runs a 27-layer ViT with 3D M-RoPE for Qwen4, a 23-layer ViT for Inkling-2-Mini, and a 30-layer Pixtral ViT for Mistral 5 Nano (`--vision-fp8` MXFP8 opt-in), fed by a zero-dependency C++17 PNG, JPEG, BMP, and PPM decoder (`src/core/sparkles_image.h`).
- **OpenAI and Anthropic serving stack.** Continuous batching with Sarathi mixed prefill and decode piggybacking, `epoll`/`eventfd` lock-free SSE streaming, tool calling, `presence_penalty`, model-agnostic CPU-only `POST /tokenize` (`prompt` and `messages` chat-template modes returning `{"tokens":[...],"count":N,"max_model_len":M}` across `qwen4`, `inkling2`, and `m5` without touching the GPU scheduler lock), and default-on GB10 Cortex-X925 P-core pinning (`--no-pin-pcores` to opt out).
- **Runtime `.svec` steering and Rex telemetry.** Supports rank 1 to 4 `.svec` activation steering with zero unsteered overhead ([`docs/SVEC_AUTORESEARCH.md`](docs/SVEC_AUTORESEARCH.md)) and live multi-pane terminal boards (`tools/rex_board.py`).

## Quality and testing

Sparkles validates changes across five tiers before merge or release. Full procedures, Compute Sanitizer rules, and pre-release criteria are in [`docs/TESTING.md`](docs/TESTING.md).

```bash
# Tier 1: Model-free CPU unit tests (no GPU or weights required)
make test-cpu

# Tier 2: Isolated CUDA kernel parity and serving unit tests
make test && make test-serving && make test-m5

# Tier 3: Compact offline logprob reference vectors
make test-vectors-qwen4
make test-vectors-inkling2
make test-vectors-m5

# Tier 4: Curated hard capability smoke gate against a live server
make test-quality-smoke BASE_URL=http://127.0.0.1:8080 ARCH=qwen4
```

## Branch model

- `main`: Production CUDA backends (`qwen4`, `inkling2`, `m5`), unified `sparkles_server`, shared tools (`tools/`), locked evaluation baselines (`bench/baselines/`), and the 5-tier QA suite (`tests/`, `docs/TESTING.md`).
- `autoresearch/qwen4-gb10`: Qwen4-35B-A3B autoresearch protocol, full BF16 oracle and quantization research logs, CompileIQ tuning reports, and historical sprint ledgers (`v1.9.0` tag).
- `autoresearch/inkling2-gb10`: Inkling-2-Mini autoresearch protocol, Hugging Face oracle scripts, long-context benchmark scripts, and sprint ledgers.
- `autoresearch/m5-nano-gb10`: Mistral 5 Nano autoresearch protocol, profiling scripts, and Sprint 1 to Wave 15 experiment ledger (`results_m5.tsv`).

## Documentation map

| Topic | Document |
|---|---|
| Engine architecture, serving shell contract, and per-model file maps | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Verified GB10 benchmarks across Qwen4, Inkling-2-Mini, and Mistral 5 Nano | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| 5-tier QA workflow, UMA-safe `racecheck`, and pre-release checklist | [`docs/TESTING.md`](docs/TESTING.md) |
| Empirical NVIDIA DGX Spark GB10 (`sm_121a`) hardware roofline profile | [`docs/hardware_profile.md`](docs/hardware_profile.md) |
| Runtime `.svec` activation steering and Pareto search pipeline | [`docs/SVEC_AUTORESEARCH.md`](docs/SVEC_AUTORESEARCH.md) |
| Composable native Rex live telemetry boards (`tools/rex_board.py`) | [`.agents/skills/rex-live-board/SKILL.md`](.agents/skills/rex-live-board/SKILL.md) |
| New model backend integration and autoresearch bootstrap workflow | [`.agents/skills/sparkles-model-bootstrap/SKILL.md`](.agents/skills/sparkles-model-bootstrap/SKILL.md) |
| Contributor policy and pull request requirements | [`CONTRIBUTING.md`](CONTRIBUTING.md) |

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request. Sparkles does not accept contributions written, modified, reviewed, or generated with Claude, Claude Code, or any Anthropic model. This policy covers contributor tooling and models only. The server keeps its `/v1/messages` compatibility endpoint.

## License and credits

Licensed under the [MIT License](LICENSE). Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), `thinkingmachines/Inkling-2-Mini`, and `mistralai/NemoChonk-Nano-95B-A7B-Preview`. Informed by hardware roofline methodology, `antirez/ds4` architectural audits and testing workflows, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
