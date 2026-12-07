# Sparkles v1.5.0 benchmarks on NVIDIA DGX Spark (GB10)

All measurements below ran uncontested under `/tmp/qwen4_gpu.lock` on `spark-2b4e` (NVIDIA DGX Spark GB10, `sm_121a`, 48 SMs, 24 MiB L2, 119.6 GiB unified LPDDR5X, ~255 to 259 GB/s `cudaMalloc` bandwidth, CUDA 13.5, cuBLASLt 13.10) with the canonical checkpoint `models/qwen4_recipe_b_plus_h2.q4gb10` (`--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`). The complete historical ledger across Sprints 1 through 16E is in [`docs/results_full.tsv`](results_full.tsv).

## Cross-engine comparison on DGX Spark GB10

| Engine and recipe | Quantization and state | Speculation | `c1` decode (tok/s) | Prefill (tok/s) | Concurrency | Peak RAM | Startup |
|---|---|---|---:|---:|---:|---:|---:|
| Sparkles `v1.5.0` H2 (plain) | Block-16 GPTQ NVFP4 + FP8 PLE/Idx + NVFP4 KV + BF16 GDN | off | `81.33` (`81.1%` DRAM) | `8,359` (8K) / `8,767` (128K) / `8,604` (1M) | `c1..c32` | `47.2 GB` (`54.6 GB` 1M) | `~2.8 s` warm |
| Sparkles `v1.5.0` H2 (zero-flag server) | Same canonical H2 stack (`89,600` NVFP4 pages) | Chained DFlash2 (`kd=10..14`) + 37-node tree + Suffix + `B=32` `MTP-1..3` | `98.0` prose / `175.4` code / `182.6` math / `261.9` JSON | `10,132` (`c4x2K` ragged) / `8,604` (1M) | `c4` `461` code, `776` JSON; `128K` `c8` `352.6`; `c32` `701.0` mixed6 / `703.5` code_json (`1207` `MTP-2`) | `60.75 GB` (`52.88 GB` at `--max-ctx 32768`) | `~3.5 s` warm (`18.3 s` cold) |
| Sparkles `v1.5.0` H2 (`--ple-disk`) | Same canonical H2 stack + demand-paged disk FP8 PLE | Same tiered DFlash2 + Suffix + `B=32` `MTP-1..3` | `170.7` code (`-2.6%`, `0.000e+00` logit diff) | `8,382` warm / `8,302` cold (8K) | `c1..c32` (`B=4` `161.4` agg) | `40.28 GB` (`1M`, `c32`, `-20.47 GB`) | `9.02 s` cold (`2.03x`) |
| `vLLM` NVFP4 (`sojufx`) | RadixArk NVFP4 experts, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | `~6,110` (8K) / `~6,387` (32K) | continuous | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 experts, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code (400t) | `~1,900` (8K) / `~4,300` (32K) | continuous | `~90 GiB` | `~525 s` |
| `antirez/ds4` (`83356ca`) | `Q4_K` routed experts, BF16 dense/shared/LM-head, FP16 KV, disk PLE | MTP-1 (65K draft) | `33.9..36.7` plain / `44.6..66.2` MTP | `1,758` (8K) / `1,752` (16K) | single-session CUDA | `22.7 GiB` + disk PLE | `<2 s` |

## Batched MTP-2 and MTP-3 benchmarks on Qwen 1207

Unified Batched `MTP-1/2/3` (`B = 2..32`, `kd = 1..3`) runs in both `sparkles_server` (`B = 5..32` serving tier, `--mtp 1|2|3`, paged KV, mixed greedy and stochastic sampling, `presence_penalty`, `.svec` steering, `--ple-disk`, and DFlash2 tap ring sync) and standalone `qwen4_engine` (`--batch 2..32 --mtp 1..3`). Two kernel updates drive scaling at `kd > 1`: single-pass `T = kd * B` batched MTP KV absorb (`enqueue_batch_mtp_absorb_device`) and tiled direct cuBLASLt FP8 `lm_head` (`<= 65536` rows per tile, eliminating FP8-to-BF16 DRAM bounce for `Tv > 32`). Both `BackendCapabilities` and `/health` expose `batch_mtp_depth`.

The default stays `--mtp 1` for zero regression on Dec-4 prose and zero extra VRAM. Use `--mtp 2` for Qwen `1207` mixed serving and `--mtp 3` for structured, code, and JSON workloads.

### Upstream Qwen 1207 MTP weights and `c1` solo MTP-3 (`256t`)

Upstream `Qwen/Qwen4-35B-A3B` commit `e45bb952` ("Update MTP weights (1207)") keeps `1,207/1,207` non-MTP tensors byte-identical and updates `31/31` `mtp.*` tensors. Hot-patching `32/32` `Q4GB10` `mtp.*` records passes `1046/1046` CRC32 checks.

| Prompt (`c1`, `256t`, `MTP-3`) | Dec-4 (`tok/s`) | Qwen `1207` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `prose` | `76.05` | `84.58` | `+11.2%` |
| `multilingual` | `82.77` | `92.36` | `+11.6%` |
| `multiturn_chat` | `84.77` | `101.28` | `+19.5%` |
| `math_reasoning` | `121.89` | `152.93` | `+25.5%` |
| `code_cuda` | `101.35` | `132.70` | `+30.9%` |
| `tool_json` | `111.54` | `164.24` | `+47.2%` (`3.905` tok/cyc) |

### Standalone `qwen4_engine` batched MTP-1/2/3 (`128t`, Dec-4 vs `1207`)

Measured on homogeneous single-domain batches (`128t`, 2 warm reps, `--kv-nvfp4 --indexer-fp8 --gdn-state-bf16`). Values report aggregate `tok/s` with per-user `tok/s` in parentheses.

#### `B = 32` aggregate (per-user) `tok/s`

| Domain | Plain | Dec-4 `MTP-1` | `1207 MTP-1` | `1207 MTP-2` | `1207 MTP-3` | Highlights |
|---|---:|---:|---:|---:|---:|---|
| `prose` | `671.2` (`21.0`) | `721.2` (`22.5`) | `724.4` (`22.6`) | `706.0` (`22.1`) | `599.4` (`18.7`) | `--mtp 1` remains fastest on prose |
| `math_reasoning` | `706.5` (`22.1`) | `827.2` (`25.9`) | `839.9` (`26.3`) | `916.2` (`28.6`) | `902.7` (`28.2`) | `MTP-2`: `2.47` tok/cyc (`+10.8%` vs Dec-4 `MTP-1`); `MTP-3`: `2.98` tok/cyc |
| `code_cuda` | `912.1` (`28.5`) | `1,146.7` (`35.8`) | `1,112.8` (`34.8`) | `1,157.4` (`36.2`) | `1,303.6` (`40.7`) | `MTP-2`: `2.35` tok/cyc; `MTP-3`: `2.89` tok/cyc (`+13.7%` vs Dec-4 `MTP-1`, `1.43x` vs plain) |
| `tool_json` | `892.0` (`27.9`) | `1,255.1` (`39.2`) | `1,207.8` (`37.7`) | `1,481.2` (`46.3`) | `1,665.9` (`52.1`) | `MTP-2`: `2.95` tok/cyc; `MTP-3`: `3.92` tok/cyc (`97.5%` acc, `+32.7%` vs Dec-4 `MTP-1`, `+40.9%` vs Dec-4 `MTP-3`, `1.87x` vs plain) |

Peak GPU RAM at `B = 32` (`prose` and `math`): `47.46 GB` (`MTP-1`), `47.63 GB` (`MTP-2`, `+0.17 GB`), and `47.79 GB` (`MTP-3`, `+0.33 GB`).

#### `B = 8` aggregate (per-user) `tok/s`

| Domain | Plain | Dec-4 `MTP-1` | `1207 MTP-1` | `1207 MTP-2` | `1207 MTP-3` | Highlights |
|---|---:|---:|---:|---:|---:|---|
| `prose` | `449.9` (`56.2`) | - | `500.0` (`62.5`) | `492.2` (`61.5`) | - | `1207 MTP-1` leads on prose |
| `math_reasoning` | `449.0` (`56.1`) | `561.4` (`70.2`) | - | `605.4` (`75.7`) | - | `1207 MTP-2` peaks at `75.7` tok/s per user |
| `code_cuda` | `350.0` (`43.8`) | `409.4` (`51.2`) | `428.9` (`53.6`) | `422.9` (`52.9`) | `413.6` (`51.7`) | `1207 MTP-3` is `+16.9%` vs Dec-4 `MTP-3` (`353.9`) |
| `tool_json` | `409.3` (`51.2`) | `558.3` (`69.8`) | - | `585.8` (`73.2`) | `657.4` (`82.2`) | `1207 MTP-3`: `3.83` tok/cyc (`+62.7%` vs Dec-4 `MTP-3` `404.0`) |

### Live `sparkles_server` HTTP/SSE continuous batching (`128t`, Dec-4 vs `1207`)

Measured on `sparkles_server --max-ctx 8192 --max-batch 32 --no-dflash2` (`128t`, `temperature = 0.0`). Values report aggregate HTTP/SSE `tok/s`.

| Workload | Concurrency | Dec-4 `MTP-1` | `1207 MTP-1` | `1207 MTP-2` | `1207 MTP-3` | Highlights |
|---|---|---:|---:|---:|---:|---|
| `mixed6` | `c8` | `299.9` | `293.2` | `308.8` | `297.4` | `MTP-2`: `+3.0%` vs Dec-4 `MTP-1` (`66.7%` acc) |
| `mixed6` | `c16` | `445.8` | `445.0` | `481.6` | `486.4` | `MTP-2`: `+8.0%`; `MTP-3`: `+9.1%` (`60.2%` acc) |
| `mixed6` | `c32` | `647.4` | `623.9` | `701.0` | `683.9` | `MTP-2`: `+8.3%` vs Dec-4 `MTP-1`, `+12.4%` vs `1207 MTP-1` (`67.6%` acc) |
| `code_json` | `c8` | `323.5` | `319.6` | `329.5` | `317.4` | `MTP-2`: `+1.9%` (`68.2%` acc) |
| `code_json` | `c16` | `468.4` | `462.5` | `502.0` | `505.7` | `MTP-2`: `+7.2%`; `MTP-3`: `+8.0%` (`55.1%` acc) |
| `code_json` | `c32` | `683.9` | `674.9` | `703.5` | `699.0` | `MTP-2`: `+2.9%` (`65.7%` acc) |

## Qwen4 vision and multimodal benchmarks

Sparkles runs native CUDA Qwen4 vision encoding from a standalone `Q4VIS1` BF16 sidecar (`models/qwen4_vision.bin`, `851.81 MiB`, `333/333` CRC32 verified, packed from `models/Qwen4-35B-A3B` via `tools/pack_qwen4_vision.py`). Loading the sidecar adds `+0.89 GB` UMA (`47.97 GB` to `48.87 GB`). Passing `--no-vision` disables vision with `0` extra RAM and `0.0%` text-only overhead.

The 27-layer CUDA ViT (`hidden=1152`, `heads=16`, `head_dim=72`, `depth=27`, `MLP=4304` `gelu_pytorch_tanh`, pre-concat `LayerNorm` plus exact erf `GELU` 2x2 spatial merger projecting to `2048` hidden) pairs SM121 BF16 Tensor Core MMA FlashAttention (`BR=64, BC=64, HD_PAD=80`, `mma_m16n8k16_bf16_f32`, software-pipelined `cp.async`, `0` spills) with `cublasLt` BF16-out fused epilogues (`BIAS`, `GELU_BIAS`, `beta=1.0` residual fusion), 1-pass `uint4` vectorized LayerNorm, packed 288-thread 2D RoPE, an 8-entry LRU shape-keyed CUDA Graph cache, and GPU LRU `VisionEmbedCache`.

### GB10 (`sm_121a`) ViT encode latency (`--bench-vit`, 100% BF16 lossless)

Measured with CUDA events as the median of 5 warm repetitions on `models/qwen4_vision.bin`.

| Resolution | ViT patches | Output tokens | Naive CUDA baseline | SM121 optimized CUDA | Speedup |
|---|---:|---:|---:|---:|---:|
| `384x192` | `288` | `72` | `15.19 ms` | `6.54 ms` | `2.32x` |
| `768x768` | `2,304` | `576` | `539.49 ms` | `40.32 ms` | `13.38x` |
| `1024x1024` | `4,096` | `1,024` | `1,654.31 ms` | `82.59 ms` | `20.03x` |
| `1536x1536` | `9,216` | `2,304` | `8,227.44 ms` | `278.24 ms` | `29.57x` |

### HF PyTorch BF16 reference parity and 35B E2E validation

Verified in `tests/test_qwen4_vision.cu` (Mode 2 and Mode 3) against HF PyTorch BF16 and full 35B multimodal generation (`--kv-nvfp4 --indexer-fp8 --gdn-state-bf16 --mtp 1`) with exact interleaved 3D M-RoPE (`mrope_section=[11, 11, 10]`, `axis = lane % 3` across `64` rotary dims) on both QSA main `Q/K` and QSA indexer `idx_q` plus group-start 4-token compressed `idx_k` (with cross-chunk `pending_ik_pos3d` tracking).

| Check | Result | Notes |
|---|---|---|
| CPU RGB preprocessor (`smart_resize` + PIL antialiased bicubic) | `cos = 1.000000`, `max_abs = 0.000000` | Bit-exact on all 4 images (including `275x197` to `320x224`) |
| 27-layer CUDA ViT + 2x2 merger (`small_grid`) | `cos = 0.999640`, `0` NaNs | vs HF PyTorch BF16 |
| 27-layer CUDA ViT + 2x2 merger (`ocr_banner`) | `cos = 0.995256`, `0` NaNs | vs HF PyTorch BF16 |
| 27-layer CUDA ViT + 2x2 merger (`non_multiple`) | `cos = 0.999597`, `0` NaNs | `275x197` resized to `320x224`, vs HF PyTorch BF16 |
| 27-layer CUDA ViT + 2x2 merger (`chart_bars`) | `cos = 0.998741`, `0` NaNs | vs HF PyTorch BF16 |
| 35B E2E `ocr_banner` (`--mtp 1`) | Reads `SPARKLES 2026 GB10 CODE: 48291` | Exact `mrope_delta` (`-60`, `-12`, `-70`), `10/10` MTP-1 lossless |
| 35B E2E `chart_bars` (`--mtp 1`) | Matches HF `#1` token (`1919`) | `15/16` MTP-1 lossless |
| 35B E2E `small_grid` (`--mtp 1`) | Identifies all 4 colored quadrants | `14/17` MTP-1 lossless |
| Mid-image non-4-aligned chunked prefill | `cos = 1.000000` | Cross-chunk `pending_ik_pos3d` tracking |
| Text-only regression gate | `80.91 tok/s` `c1` plain (`0.0%` regression) | `test_engine_parity` `14/14`, `test_serving_engine` `26/26`, `lazy_graph_captures = 0` |
| Zero-dep C++17 image decoder (`src/core/sparkles_image.h`) | `max_err = 0` vs PIL/libjpeg-turbo | PNG, Baseline and Progressive JPEG, BMP, PPM; `8192x8192` progressive JPEG SOS bombs rejected in `0.011 ms` |
| Live multimodal E2E (`tests/test_vision_server_e2e.py`) | All suites PASS | OpenAI `/v1/chat/completions`, `/v1/responses`, Anthropic `/v1/messages`, Turn-2 RAM and `--kv-disk-dir` prefix hits, same-resolution anti-collision, mixed `c4`, HTTP 400 validation, `--no-vision`, `lazy_graph_captures = 0` |

## Sprint 16 (`v1.5.0`) additions on canonical H2

| Feature or kernel benchmark | Baseline (`v1.4.0` / cold) | Sparkles `v1.5.0` | Delta |
|---|---:|---:|---:|
| `--ple-disk` 1M `sparkles_server` UMA footprint | `60.75 GB` (resident FP8 PLE) | `40.28 GB` (`--ple-disk`) | `-20.47 GB` (`-33.7%`) |
| `--ple-disk` cold page-cache server startup | `18.31 s` | `9.02 s` | `2.03x` faster |
| `--ple-disk` 8K prefill / `c1` code DFlash2 (`256t`) | `8,359 tok/s` / `175.3 tok/s` | `8,382` warm (`8,302` cold) / `170.7 tok/s` | `+0.27%` (`-0.68%` cold) / `-2.6%`, `0.000e+00` diff |
| `--kv-disk-dir` cold-restart `32K` TTFT (`271.2 MB` `.skv`) | `4,010.1 ms` | `510.4 ms` | `7.86x` faster (`100%` exact parity) |
| `--kv-disk-dir` cold-restart `128K` TTFT (`865.3 MB` `.skv`) | `18,832.3 ms` | `1,086.6 ms` | `17.33x` faster (`100%` exact parity) |
| Parallel batched QSA decode `B=4 @ 128K` end-to-end | `225.49 agg tok/s` (`70.16 us` select) | `232.61 agg tok/s` (`20.61 us` select) | `+3.16%` (`3.40x` kernel; `5.79x` at `256K`) |
| Parallel batched QSA decode `B=8 @ 128K` end-to-end | `344.89 agg tok/s` | `352.64 agg tok/s` | `+2.25%` (`2.50x` kernel at `B=8 32K`) |
| `qsa_idx_select_blocks_kernel` / 2D-tiled `ple_conv` | Serial `tid==0` / 1D channel launch | Warp-shuffle prefix / `(T_tile=64, C)` tiled | `3.35x to 3.59x` / `1.30x to 1.98x` (`~213 GB/s`) |
| GPU `presence_penalty` + `/v1/messages` + `/v1/responses` | Not available | `<1 MB` bitset (`B=32`), `0.0%` overhead at `0.0f` | `lazy_graph_captures = 0`, in-step DFlash2/MTP tracking |

## Sprint 15 (`v1.4.0`) versus `v1.3.0` on canonical H2

| Benchmark | `v1.3.0` | `v1.4.0` | Delta |
|---|---:|---:|---:|
| `1M` prefill (`1,047,000` tok, `c8192`, `M9X4V7KP` PASS) | `7,744.8 tok/s` (`135.19 s`) | `8,603.9 tok/s` (`121.69 s`) | `+11.1%` (`-13.50 s`) |
| `512K` prefill (`524,000` tok, `NV4K512Z` PASS) | `7,925.8 tok/s` | `8,619.9 tok/s` | `+8.8%` |
| `256K` prefill (`262,000` tok, `NV4K256Y` PASS) | `8,119.4 tok/s` | `8,681.9 tok/s` | `+6.9%` |
| `128K` prefill (`131,000` tok, `NV4K128X` PASS) | `8,328.5 tok/s` | `8,767.3 tok/s` | `+5.3%` |
| `1M` decode (`c1` plain) | `70.43 tok/s` | `73.59 tok/s` (`74.89` solo 15C) | `+4.5%` |
| `c1` `math_reasoning` `256t` (Chained DFlash2) | `165.97 tok/s` | `182.62 tok/s` | `+10.0%` |
| `c1` `400t code_cuda` (Chained DFlash2) | `164.72 tok/s` | `175.43 tok/s` | `+6.5%` |
| `c4` `400t code_cuda` (Chained DFlash2) | `444.19 tok/s` | `461.02 tok/s` | `+3.8%` |
| `32K` DFlash2 needles (`3/3` PASS) | `128.63 tok/s` | `134.23 tok/s` | `+4.4%` |
| Mixed `2x58.7K + 4dec + 1 short` TTFT / ITL p99 | `889.4 ms` / `552.4 ms` | `415.6 ms` / `297.0 ms` | `-53.3%` / `-46.2%` |
| Mixed `4x4K + 4dec + 1 short` TTFT / ITL p99 | `479.6 ms` / `309.3 ms` | `218.5 ms` / `178.9 ms` | `-54.4%` / `-42.2%` |
| `c24` / `c32` live HTTP/SSE Batched MTP-1 (`64t`) | `498.1` / `576.5 tok/s` | `535.8` / `627.2 tok/s` (`753.4` E2E) | `+7.6%` / `+8.8%` |
| Steady-state engine `B=24` / `B=32` Batched MTP-1 | `493.7` / `559.3 tok/s` | `651.9` / `700.3 tok/s` | `1.32x` / `1.25x` |
| `1M` OpenCode `c1` wall time / decode (`seed=42`) | `188.93 s` / `131.03 tok/s` | `179.42 s` / `136.88 tok/s` | `-9.51 s` / `+4.5%` |

## Per-prompt `c1` and `c4` decode (canonical H2 NVFP4)

| Prompt | `c1` plain (`128t`) | `c1` Chained DFlash2 (`256t`) | `c1` Chained DFlash2 (`400t`) | `c4` Chained DFlash2 (`400t` agg) |
|---|---:|---:|---:|---:|
| `prose` | `80.34` | `97.96` | `97.84` | `216.44` |
| `code_cuda` | `81.81` | `177.77` | `175.43` | `461.02` |
| `math_reasoning` | `81.40` | `182.62` | `175.47` | `334.63` |
| `multilingual` | `80.32` | `107.73` | `108.18` | `281.71` |
| `tool_json` | `81.75` | `261.90` | `261.52` | `772.07` (`775.65` at `256t`) |
| `multiturn_chat` | `81.25` | `112.73` | `108.63` | `378.86` |

## Long-context scaling (`8K` to `1M`, canonical H2)

| Context | Tokens | Prefill (tok/s) | Prefill wall | Decode (tok/s) | Needle verification |
|---|---:|---:|---:|---:|---|
| `8K` (`c8192`) | `8,199` | `8,359.3` | `0.98 s` | `80.62` | `4/4` PASS (`8LOTACUD`, `T4ON3JF4`, `9JGEHNIT`, `NWVIAR4G`) |
| `32K` DFlash2 (`c8192`) | `32,814` | `7,920.5` | `4.14 s` | `134.23` | `3/3` PASS (`S9C0YWQX`, `THAOXPOE`, `5KJWE0W7`) |
| `128K` (`c8192`) | `131,000` | `8,767.3` | `14.94 s` | `77.15` (`232.6` `c4`, `352.6` `c8`) | `1/1` PASS (`NV4K128X`) |
| `256K` (`c8192`) | `262,000` | `8,681.9` | `30.18 s` | `76.13` | `1/1` PASS (`NV4K256Y`) |
| `512K` (`c8192`) | `524,000` | `8,619.9` | `60.79 s` | `74.94` | `1/1` PASS (`NV4K512Z`) |
| `1M` (`c8192`) | `1,047,000` | `8,603.9` | `121.69 s` | `73.59` | `1/1` PASS (`M9X4V7KP`) |

Prefill throughput drops by only `1.86%` across an `8x` context expansion from `128K` (`8,767 tok/s`) to `1,047,000` tokens (`8,604 tok/s`).

## Single-server zero-flag 4-tier live Rex OpenCode stress gate

All 4 tiers ran sequentially against one zero-flag `./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10` process (`max_batch=32`, `batch_mtp_cap=32`, `max_ctx=1048576`, `89,600` NVFP4 pages, `60.75 GB` GPU, `seed=42`, `TUI_MODE=grid`, zero restarts between tiers).

| Tier | Concurrency and context | Wall time | Pass and unittest | Valid tool calls | TTFT p50 | Decode tok/s | Active spec (`DF2` / `MTP1`, acc) | Errors / leaks |
|---|---|---:|---:|---:|---:|---:|---|---|
| `burst` | `c8` + 2 cancels (`32K`) | `50.03 s` | `8/8` | `56/56` | `0.434 s` | `40.6` | `127` DF2 / `477` MTP1 (`4,073/5,190`) | `0` / `0` |
| `128k` | `c10` (`131,072`) | `396.04 s` | `10/10` | `102/102` | `0.590 s` | `33.17` | `579` DF2 / `1,378` MTP1 (`15,574/19,829`) | `0` / `0` |
| `256k` | `c5` (`262,144`) | `326.23 s` | `5/5` | `50/50` | `0.717 s` | `45.87` | `345` DF2 / `1,079` MTP1 (`8,078/10,744`) | `0` / `0` |
| `1m` | `c1` (`1,048,576`) | `179.42 s` | `1/1` | `11/11` | `0.222 s` | `136.88` | `872` DF2 / `0` MTP1 (`3,014/5,879`) | `0` / `0` |
| **Total** | **1 server, 0 restarts** | **951.7 s** | **`24/24` (`100%`)** | **`219/219` (`100%`)** | - | - | `1,923` DF2 + `2,934` MTP1 | `0` 5xx, `0` parse, `0` leaks, `SIGTERM exit=0` |

## Paired exact BF16 versus Sparkles H2 quality baseline

Exact paired evaluation across 344 items (non-thinking, unsteered, greedy) comparing the 110 GB BF16 reference (`15.27 tok/s`) against 21.7 GB Sparkles NVFP4 H2 (`307 to 326 tok/s`, ~20x faster). Full methodology, full 844-item and thinking-low baselines, and McNemar flip tables are in [`docs/quality_baseline_v1_3_1.md`](quality_baseline_v1_3_1.md).

| Suite | Matched N | Exact BF16 | Sparkles H2 NVFP4 | Retention | McNemar `p` |
|---|---:|---:|---:|---:|---:|
| HumanEval | `164` | `92.07%` (`151/164`) | `95.12%` (`156/164`) | `103.31%` | `0.1797` |
| GSM8K | `60` | `98.33%` (`59/60`) | `95.00%` (`57/60`) | `96.61%` | `0.5000` |
| MMLU-Pro (5/subject) | `70` | `75.71%` (`53/70`) | `77.14%` (`54/70`) | `101.89%` | `1.0000` |
| IFEval (prompt strict) | `50` | `70.00%` (`35/50`) | `74.00%` (`37/50`) | `105.71%` | `0.7266` |
| **Pooled** | **`344`** | **`86.63%` (`298/344`)** | **`88.37%` (`304/344`)** | **`102.01%`** | **`0.3616`** |

## Standalone CLI benchmark commands

```bash
# Single-user Chained 2-Step DFlash2 (256t)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench

# Low-memory demand-paged FP8 PLE (-20.47 GB UMA)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --ple-disk \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench

# Real 1M-context (1,047,000 tok) prefill and decode
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 1048576 --prefill-chunk 8192 \
  --token-ids-file prompt_1m_ids.txt \
  --max-tokens 24 --bench

# Batched c4 Chained DFlash2
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --batch 4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 400 --bench-reps 3 --bench

# Batched B=32 MTP-2 / MTP-3 standalone decode (128t)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --batch 32 --mtp 3 \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench-reps 2 --bench

# Native CUDA Qwen4 27-layer ViT encode latency benchmark (5 warm reps)
./build/test_qwen4_vision --vision-weights models/qwen4_vision.bin --bench-vit
```
