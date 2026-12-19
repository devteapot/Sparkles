# Sparkles architecture and repository guide

## 1. Design philosophy

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine, HTTP/SSE server, and pure-C11 CLI for NVIDIA DGX Spark (`GB10`, `sm_121a`), modeled on `antirez/ds4`. Each model architecture owns its compile-time specialized CUDA kernels, weight formats, memory layout, CUDA Graphs, and speculative drafter inside `src/models/<arch>/`.

- **Zero generic abstractions on the hot path.** No virtual dispatch, dynamic tensor descriptors, or generic `Linear`, `Attention`, `MoE`, or `Layer` classes run inside any model forward pass. Every CUDA translation unit compiles with `-gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage` (`-rdc=false`), targeting `0` compiler warnings and `0` local-memory spills (`STACK:0 LOCAL:0`).
- **Compiler-enforced serving isolation.** In the root [`Makefile`](../Makefile), `build/sparkles_scheduler.o` and `build/sparkles_server.o` compile with `-Isrc` only (never `-Isrc/models/*`). Any accidental `#include` of a model header inside the serving shell fails compilation immediately.
- **Modular compile-time backends.** Each backend defines `src/models/<arch>/model.mk`, places object files under `build/models/<arch>/*.o` to prevent filename collisions, and toggles via `ENABLE_QWEN4`, `ENABLE_INKLING2`, and `ENABLE_M5` (default `1`).

---

## 2. Serving shell, `src/core/`, and CLI

Sparkles shares two C++/CUDA layers across models (header-only utilities under [`src/core/`](../src/core/) and the model-agnostic HTTP/SSE serving shell) plus a standalone pure-C11 operator CLI under [`src/cli/`](../src/cli/).

### Coarse-grained interfaces

| Interface | File | Role |
|---|---|---|
| `SparklesBackend` | [`src/core/sparkles_backend.h`](../src/core/sparkles_backend.h) | Invoked at most once per scheduler tick (never per layer). Covers capabilities, GPU memory and health fields, graph warmup (`warmup_serving_graphs()`, `lazy_graph_captures()`), paged KV (`reset_session()`, `set_session_pages()`, `copy_kv_page()`), recurrent snapshots (`alloc_snapshot()`, `save_snapshot()`, `restore_snapshot()`), `--kv-disk-dir` checkpoints, chunked and ragged prefill, batched decode, vision, and speculation (`spec_step_slot0_ex()`, `spec_step_batch_ex()` with `ignore_eos` control). |
| `SparklesTokenizer` and `SparklesStreamDecoder` | [`src/core/sparkles_tokenizer.h`](../src/core/sparkles_tokenizer.h) | Decouples the server from Tiktoken, Hugging Face BPE, and Tekken tokenizers. Handles bounded encoding, Jinja and native chat templates with `ProtocolBoundary` offsets, completed-turn `<think>` stripping, strict RFC 3629 UTF-8 streaming, reasoning separation, stop sequences, and incremental tool-call JSON emission. |
| `BackendRegistry` and `BackendFactory` | [`src/core/sparkles_registry.h`](../src/core/sparkles_registry.h), [`src/core/sparkles_registry.cpp`](../src/core/sparkles_registry.cpp) | Registers compile-time enabled backends, runs `--arch auto` probing via `can_load_model()`, dispatches explicit `--arch <qwen4|inkling2|m5>`, forwards backend-specific CLI arguments, and validates options before weight loading. |

Hybrid recurrent models (`qwen4` and `m5`) set `uses_state_snapshots = true` to checkpoint recurrent state alongside KV pages. Pure paged-KV transformers (`inkling2`) set `uses_state_snapshots = false`, skipping GPU snapshot allocations and updating only `pos[sess] = restored_pos` on prefix restore.

### Shared `src/core/` headers

- [`src/core/vmm_slab.h`](../src/core/vmm_slab.h): Zero-`-lcuda` CUDA VMM demand-paged memory pool. Resolves 8 `cuMem*` Driver API symbols at runtime via `cudaGetDriverEntryPointByVersion(..., 12000, ...)` (`0` `libcuda.so` `DT_NEEDED`), maps physical pages on demand at fixed virtual addresses (`lazy_graph_captures = 0`, `SPARKLES_DISABLE_VMM=1` opt-out).
- [`src/core/sm121_primitives.cuh`](../src/core/sm121_primitives.cuh): Header-only `__device__ __forceinline__` SM121 PTX helpers for PDL, reductions, `L2::256B` and `evict_first` loads, `discard.global.L2`, BF16/FP8/NVFP4 conversions, and `mma.sync.aligned` Tensor Core MMA.
- [`src/core/sparkles_image.h`](../src/core/sparkles_image.h): Zero-dependency C++17 RFC 4648 base64, data URI, PNG, Baseline and Progressive JPEG (SOS-bomb hardened), BMP, and PPM decoder (`max_err = 0` vs PIL and libjpeg-turbo).
- [`src/core/sparkles_cpu_affinity.h`](../src/core/sparkles_cpu_affinity.h): Default-on GB10 Cortex-X925 P-core pinning (`cpuinfo_max_freq` detection of `10x` P-cores vs `10x` E-cores). Pins scheduler to `pcores[0]` and HTTP/SSE workers to `pcores[1..N-1]`, leaves spill I/O unpinned, and no-ops on homogeneous CPUs (`--no-pin-pcores` opt-out).
- [`src/core/steering_svec.h`](../src/core/steering_svec.h): Compact BF16 `SVEC0001` activation steering format (Rank 1 to 4, CRC32 verified) with active-layer mask skipping (`0.0%` overhead on unsteered slots) and `<tool_call>` phase gating.
- [`src/core/kv_disk_store.h`](../src/core/kv_disk_store.h): Persistent `.skv` (`SKV00001`) disk prefix cache (`--kv-disk-dir`) with CRC32 checks, model and dtype fingerprinting, `SKV_FLAG_HAS_MEDIA` anti-collision, async atomic spill, and time-decayed eviction.
- [`src/core/suffix_draft.h`](../src/core/suffix_draft.h) and [`src/core/sparkles_types.h`](../src/core/sparkles_types.h): Zero-VRAM CPU `SuffixIndex` n-gram drafter and POD types (`SamplingParams`, `RaggedChunkItem`, `HealthField`).

### Serving shell

[`src/sparkles_server.cpp`](../src/sparkles_server.cpp), [`src/sparkles_scheduler.h`](../src/sparkles_scheduler.h), [`src/sparkles_scheduler.cpp`](../src/sparkles_scheduler.cpp), [`src/sparkles_protocol_adapters.h`](../src/sparkles_protocol_adapters.h), [`src/sparkles_jinja.h`](../src/sparkles_jinja.h), and [`src/sparkles_json.h`](../src/sparkles_json.h) implement:

- Continuous batching with Sarathi-style mixed prefill and decode piggybacking and backlog-aware SRPT chunked prefill.
- Copy-on-write paged KV pools (`16` tokens/page) paired with a 2Q pinned Radix prefix cache (`PageKey::media_hash` prevents same-resolution image collisions) and optional `--kv-disk-dir` persistence.
- `epoll`/`eventfd` `AsyncSseWorker` with lock-free SPSC token rings over POSIX sockets.
- OpenAI `/v1/chat/completions`, `/v1/completions` (including chunked prompt logprobs), `/v1/responses` (with `previous_response_id` chaining), and `/v1/models`.
- Anthropic `/v1/messages` (streaming SSE, thinking blocks, tool use, and base64 images) and `/v1/messages/count_tokens`.
- Model-agnostic CPU-only `POST /tokenize` (`prompt` and `messages` chat-template modes returning `{"tokens":[...],"count":N,"max_model_len":M}` without acquiring the GPU scheduler lock), live telemetry `GET /stats` (`/v1/stats`), and `GET /health` (`/healthz`).

### Pure-C11 monitor CLI (`src/cli/`)

`build/sparkles` is a zero-dependency C11 and POSIX.1-2008 binary compiled by `make cli` (`-std=c11 -Wall -Wextra -Wpedantic`). It wraps server launch (`sparkles serve`), discovers running `sparkles_server` instances (`sparkles ps`), prints one-shot status (`sparkles health`), and renders a live interactive terminal monitor or JSON/JSONL stream (`sparkles top`) from `/health` and `/stats`.

- **File map.** `sparkles_main.c` (subcommand dispatch and `sparkles-top` argv0 alias), `sparkles_cli.h`, `discovery.c` (registry and `/proc` session discovery), `http_client.c` (non-blocking POSIX socket HTTP client), `json_mini.{h,c}` (zero-allocation JSON parser), `metrics.c` (throughput, KV, and UMA rate derivation), and `tui.c` (ANSI and ASCII terminal renderer).

---

## 3. Bespoke SM121 model backends

### Backend comparison

| Dimension | `qwen4` (`Qwen4-35B-A3B`) | `inkling2` (`Inkling-2-Mini`) | `m5` (`Mistral 5 Nano` / `Flash`) |
|---|---|---|---|
| Parameters | `35B` total / `3B` active | `30B` total / `3B` active | Nano: `95.2B` / `6.7B` active; Flash: `422.2B` / `24.2B` active |
| Layers and mixing | `40` layers (`30` GDN + `10` QSA), 4-stream Hyper-Connections, Layer-1 PLE | `24` physical layers run as `48` logical layers (`40` SWA + `8` Full Attention), Rank-64 `MessageGate` | Nano: `44` merged blocks (`32` GDP, `8` Full/DSA Attn, `28` MoE, `4` MLP); Flash: `56` blocks; 3-stream Wide Residual |
| MoE layout | `256` routed (`top_k = 8`) + shared expert | `128` routed (`top_k = 8`) | `512` Shortcut Latent routed (`top_k = 10`) + shared expert |
| Weight and KV formats | `Q4GB10` v1 NVFP4 + `PLEFP8` (`--ple-disk` opt-in); NVFP4 KV, FP8 indexer, BF16 GDN state | Native safetensors (NVFP4 `L0..19`, MXFP8 `L20..23`), `--dense-int8` / `--dense-fp8`, Group-32 `--kv-fp8` | Native zero-copy `MXFP4` experts, native `MXFP8` dense (opt-in `R5` `--dense-mode nvfp4`), Group-32 FP8 KV and FP8 DSA indexer on `VmmSlab` up to `1M` |
| Speculation | Leviathan sampled and chained DFlash2 (`B=1..4`), batched MTP-1 to MTP-3 (`B=5..32`), `SuffixIndex` | Leviathan sampled DSpark NVFP4 (`B=1..32`) with ASCII shortlist, `SuffixIndex` | Adaptive deep MTP `k=4..7` (`B == 1`) and batched `c1..c8` transactional MTP-3 with NVFP4 draft `lm_head` and body, `SuffixIndex` |
| Vision encoder | `27`-layer ViT (`Q4VIS1` sidecar, 3D M-RoPE, `--vision-fp8` opt-in) | `23`-layer ViT (`--vision-fp8` opt-in) | `30`-layer Pixtral ViT (`24`-layer default) with `cuBLASLt`, `HMMA.16816` FA, spatial merger, `--vision-fp8` opt-in |
| Tokenizer and defaults | Tiktoken BPE + Jinja | Native BPE (`200,058` vocab) | Tekken n4-v6 (`262,144` vocab) + Mistral V15 chat template, `default_min_p = 0.005` |

### `src/models/qwen4/` (`Qwen4-35B-A3B`)

- **Container and quantization.** 256-byte aligned `Q4GB10` v1 (`q4gb10_format.h`, `128x4` swizzled UE4M3 NVFP4 scales, row-scaled FP8, full CRC32), pre-baked `PLEFP8`, and opt-in `--ple-disk` (`ple_disk.h`, 16-thread sorted `pread` with Layer-0 overlap). Quantization tooling lives in [`tools/collect_hessian.py`](../tools/collect_hessian.py), [`tools/quant_helper.cu`](../tools/quant_helper.cu), and [`tools/quantize_q4gb10.py`](../tools/quantize_q4gb10.py).
- **Attention, recurrence, and MoE.** 30 GDN layers use default-on BF16 recurrent state, lazy double-buffered commits across batched MTP and `c1` DFlash2 graphs, coarsened `DV_PER_CTA = 16` `uint4` prefetch, and 256-token WY `ldmatrix` ping-pong prefill. 10 QSA layers use QAT-native NVFP4 KV cache, 2-level FP8 indexing, and `K1`-shared multi-step verify (`7` launches/layer vs `24`). Canonical `--prefill-mode 1` pairs W4A8 FP8 dense projections with SM121a W4A16 BF16 Tensor Core MoE (`SPARKLES_PREFILL_MOE=nvfp4_2term` or `w4a8` opt-in), VMM KV, `d_phase_arena`, `discard.global.L2`, and `T in (64, 512]` `aux_stream` overlap.
- **Speculation, sampling, vision, and steering.** Includes default-on lossless Leviathan sampled and chained 2-step DFlash2 (`dflash2.{h,cu}`), adaptive batched MTP-1 to MTP-3 with `--draft-vocab auto` (`65536` to `248320`) and tiled FP8 `lm_head` online argmax, 1-pass Top-20 sampler (`kernels_sampler.cu`), 27-layer CUDA ViT (`qwen4_vision.{h,cu}`, packed via [`tools/pack_qwen4_vision.py`](../tools/pack_qwen4_vision.py)), and HC-fused `.svec` steering.
- **File map.** `model.mk`, `q4gb10_format.h`, `qwen4_config.h`, `qwen4_common.cuh`, `qwen4_kernels.h`, `ple_disk.h`, `kernels_decode.cu`, `kernels_moe.cu`, `kernels_gdn_ple.cu`, `kernels_qsa.cu`, `kernels_prefill_hc.cu`, `kernels_sampler.cu`, `dflash2.{h,cu}`, `qwen4_vision.{h,cu}`, `qwen4_engine.cu`, `qwen4_backend.{h,cpp}`, `qwen4_bpe.{h,cpp}`, `qwen4_tokenizer.h`, `qwen4_unicode_tables.h`, `main.cu`.

### `src/models/inkling2/` (`Inkling-2-Mini`)

- **Looped hybrid execution.** Runs 24 physical layers (`H = 2304`, `I = 1152`, `24` Q heads, `8` KV heads, `D = 128`) as 48 logical layers (`40` SWA with `W = 1024`, `8` Full Attention), backed by VMM demand-paged Target Full, Target SWA, and DSpark Layer-1 KV plus a 256B-aligned `d_phase_arena` aliasing 29 disjoint scratch buffers.
- **Kernels and speculation.** Runs SM121 BF16-TC FlashAttention-2 SWA prefill with `L2::256B` relative-logit prefetch and `discard.global.L2`, W4A16 BF16-TC MoE prefill (opt-in `SPARKLES_PREFILL_MOE=nvfp4_2term`), 48-SM split-K fused `MessageGate`, on-load `--dense-int8` and `--dense-fp8` (`inkling2_dense_quant.h`, `kernels_dense_quant.cu`), Group-32 `--kv-fp8`, Leviathan sampled DSpark NVFP4 (`dspark.{h,cu}`) with permuted `103,343`-token ASCII shortlist (`--draft-vocab auto`), 1-pass Top-20 GPU sampler, zero-DRAM online-argmax `lm_head`, 23-layer CUDA ViT (`inkling2_vision.{h,cu}`), and `.svec` steering (`num_layers = 48, H = 2304`).
- **File map.** `model.mk`, `inkling2_config.h`, `inkling2_common.cuh`, `inkling2_kernels.h`, `inkling2_dense_quant.h`, `kernels_dense_quant.cu`, `kernels_core.cu`, `kernels_moe.cu`, `dspark.{h,cu}`, `inkling2_vision.{h,cu}`, `inkling2_engine.cu`, `inkling2_backend.{h,cpp}`, `inkling2_tokenizer.{h,cpp}`, `inkling2_unicode_tables.h`, `test_dspark_parity.cu`, `test_inkling2_vision.cu`, `main.cu`.

### `src/models/m5/` (`Mistral 5 Nano` and `Flash`)

#### Architecture and loader

- **Checkpoint formats and UMA-safe loading.** `m5_loader.cu` and `m5_safetensors.h` load both Hugging Face (`config.json`) and Mistral-native (`params.json`, `consolidated*.safetensors`, `tekken.json`) checkpoints through an offset-sorted multi-threaded reader (`5.45 s` load / `6.61 s` ready at `B=32, 4K`). Per-chunk `POSIX_FADV_DONTNEED` during `pread` and close-time `MADV_DONTNEED` evict host page cache so `MemFree >= 53 GiB` and `Inactive(file) <= 0.86 GiB` hold across GB10 UMA load.
- **Precision recipes.** Zero-flag default loading (`M5_DENSE_FP8`) keeps routed experts in native zero-copy `MXFP4` (`46.22 GiB`), loads dense projections as native `qscale_weight` `MXFP8`, and places the Group-32 FP8 KV cache (`dsa.fp8_kv_cache`) and FP8 DSA Lightning Indexer on zero-`-lcuda` `VmmSlab` memory certified up to `1M` (`1,048,576` tokens, `65,536` pages, 64-bit KV offsets, sub-batched `d_sdsa_scores <= 256 MiB`). Opt-in `R5` (`--dense-mode nvfp4`) quantizes non-attention dense weights on load via `Nvfp4QuantQueue`, keeps full-attention projections in `MXFP8`, leaves `MXFP4` experts untouched, and reduces live serving VRAM by `1.29 GiB` (`52.55 GiB` vs `53.84 GiB`). Multi-GPU NVLink P2P expert sharding is also supported for Flash.
- **Block topology.** Nano runs `44` merged blocks built from 3-stream Wide Residual with learned retention discount, 3-Householder Gated DeltaProduct (`kernels_gdp.cu`), NoPE MQA (`H_kv = 1`, `D = 256`) with a 4-head Nano (`topk = 2048`) or 8-head Flash DSA Lightning Indexer (`kernels_attn.cu`), Clamped Squared-ReLU MLP, and 512-expert top-10 Shortcut Latent MoE with a shared expert (`kernels_moe.cu`).

#### Core, Wide Residual, and dense linear kernels

- **Wide Residual and activation fusion (`kernels_core.cu`).** Uses 256-bit streaming Wide Residual (`k_wide_write_r3_bf16_v8`, reverse-order L2-resident `k_wide_read_rmsnorm_r3_bf16_v8_1pass`) and 0-ULP fused `WideWrite+WideReadRMSNorm` (`k_wide_write_and_read_rmsnorm_r3_bf16_exact`), which merges layer-boundary and intra-layer `R=3` writes with 1 or 2 RMSNorm reads (`-116` launches/step in decode and verify, automatic unfused fallback when `.svec` steering is active). Fused `Linear + Clamped ReLU²` eliminates all 32 standalone activation launches per step across `T <= 63` (`BF16`, `MXFP8`, `NVFP4`, `MXFP4`, `FP8`, and `HMMA`).
- **Dense decode and `R5` NVFP4 projections.** Default `MXFP8` pairs vectorized GEMV at `T=1` with software-pipelined `c16/c32` `HMMA.16816` dense projections and `lm_head`. Opt-in `R5` (`--dense-mode nvfp4`) runs dedicated `k_linear_nvfp4_t1_fast`, `k_linear_nvfp4_tm_smem`, `192`-CTA `fc1_latent`, `lm_head` `ST_EF` at `T=16`, and zero-scratch graph-safe 256-bit `HMMA.16816` (`k_linear_nvfp4_hmma_k256`) for `T in [5, 63]`. `kernels_core.cu` also fuses the DSA `wk` and `weights_proj` dual projection (`launch_idx_wk_w_bf16`) and runs skinny BF16 `fc1_latent`/`fc2_latent` kernels.
- **SM121 Programmatic Dependent Launch and Fork-Join graphs.** Default-on SM121 PDL (`griddepcontrol`, `SPARKLES_M5_PDL=0` to opt out) wires `ACQBULK` and `PREEXIT` with pre-`ACQBULK` weight prefetches across Core, MoE, GDP (`B <= 4`), Attention, Prefill, and MTP draft graphs at zero extra VRAM. Decode and verify Fork-Join CUDA Graphs overlap Shared-Expert projections concurrently with the routed MoE tail via disjoint `d_phase_arena` scratch and merge through a 0-ULP fused dual-input wide-residual write (`k_wide_write_r3_bf16_v8_add_f32`). Pre-warmed graphs cover `K in {2, 3, 4, 6, 8}` (`B == 1`) and `B=1..8, K=2..4` (`lazy_graph_captures = 0`) and switch dynamically between `c1..c8` MTP and `c9..c32` batched decode tiers.

#### Gated DeltaProduct (GDP) and MoE kernels

- **GDP decode, verify, and persistent ring WY prefill (`kernels_gdp.cu`).** Decode and verify run 0-ULP register-resident kernels (`k_gdp_decode_t1_reg64`, `k_gdp_rec_2cta_reg32`, batched `k_m5_gdp_verify_batch_reg32` across `T=2..8` with PDL, and warp-only `k_gdp_rms_norm_gated`). Prefill runs single-kernel persistent ring WY (`k_gdp_wy_ring_f16`) with a `3.56 MiB` L2-resident ring, FP32 ring-decay, `L2::evict_last` ring and conv-tail pinning, relaxed-spin plus single-acquire synchronization, fused `k_gdp_discard_l2` inside `k_gdp_finish_prefill` (`-36` launches/chunk, `REG:128 STACK:0 LOCAL:0`), 7-barrier `Prep`, and fused FP32 `RMSNormGated`.
- **Decode and verify MoE (`kernels_moe.cu`).** Single-token and verify MoE run 256-bit `LDG.E.NA.ENL2.256` `T=1` and `T=4` `MXFP4` down-projection, unrolled `T=4` deduplication, sub-warp and Split-R `T=1` `MXFP4` MoE (`LD_gen = 0`), and a single-pass `HMMA.16816` `c8..c32` router with warp32 top-k finalization. For batched `T=5..32` decode, two persistent `192`-CTA dynamic-M `MXFP4` kernels (`k_m5_expert_up_mxfp4_persist`, `k_m5_expert_down_mxfp4_persist`, `79/96` regs, `STACK:0 LOCAL:0`) consolidate all token-count buckets (`cnt == 1`, `cnt == 2..4`, and `HMMA` `cnt >= 5`) with atomic work-stealing (`g_m5_dedup_work_ctr[2]`) and `M_TILE=128` 2-pass Up-Proj for `T=5..8`.

#### Attention, DSA Lightning Indexer, and prefill

- **MQA FlashAttention-2 and FP8 DSA indexer (`kernels_attn.cu`).** Decode runs MQA Split-K KV sharing and prefill skips SDSA inside dense windows. Prefill FlashAttention-2 loads raw E4M3 K/V directly via double-buffered `cp.async.cg.16` with exact FP32 Group-32 scales across `2`-CTA/SM sparse (`k_nope_mqa_prefill_hmma_sparse_d256`), `3`-CTA/SM `LDG.256` long-context (`ctx > 49,152`), and `BQ=8` `512t` dense kernels. SDSA scores `d_idx = 128` via 4 Group-32 `FP8 x FP8` `QMMA.16832` MMAs (`k_sdsa_score_rows_fp8_d128_qmma`) into monotonic BF16 scores paired with 3-CTA/SM exact ascending-index 2-pass `12+4`-bit radix Top-K (`k_sdsa_select_topk_rows_bf16`) and L2 sub-batching, alongside graph-safe 3-pass exact radix Top-K (`11+11+10` bits) for deterministic tie-breaking.
- **Early-TMA dense and MoE prefill (`kernels_prefill.cu`).** Pairs a 2D-grid coalesced `MXFP8` activation quantizer with zero-`-lcuda` Early-TMA (`UTMALDG`) 3-stage `128t` `QMMA.SF.16832` `MXFP8` prefill (`k_m5_mxfp8_omma_tma_128t_128x128x64`, `REG:210`) and native SM121 2-term NVFP4 `OMMA.SF.16864` Early-TMA prefill for opt-in `R5` (`k_m5_nvfp4_omma_tma_128t_128x128x128`, `REG:240`). Both fuse 0-ULP `Clamped ReLU²` directly into Stage-2 epilogues (`-32` launches and `-2.68 GB` DRAM traffic at `4096t`), and MXFP8 TMA discards dead dirty `d_x_e4m3` via zero-barrier last-CTA `l2_discard_128b`. Early-TMA `MXFP4` MoE prefill (`k_m5_moe_mxfp4_up_tma64_2cta_bm128`, `k_m5_moe_mxfp4_down_tma_bn256_bm128`) sustains over `97%` GB10 LPDDR5X bandwidth, paired with fused MoE acc-zero (`-28` `cudaMemsetAsync` calls/chunk), skinny-M BF16 TMA (`k_m5_bf16_tma_64x128x64`), warp-parallel routing, and ragged prefill super-batching.

#### Speculative decoding (MTP and SuffixIndex)

- **Adaptive single-stream and batched MTP (`m5_mtp.{h,cu}`).** Populates full-prompt `mtp_history` KV and FP8 indexer state during chunked and ragged prefill, persisted in a v2 disk checkpoint format compatible with v1. For `B == 1`, a three-stage controller `(p_base, p_d5, p_d7)` configured by `--mtp-depth <0..7>` (default `7` adaptive for `B == 1`, clamped `<= 3` for `B >= 2`) uses calibrated round timings, 10-round warmup, and exponential backoff to scale verification width up to `8` with exact `AR == k3 == a7` greedy equivalence. Batched `c1..c8` serving runs a depth-invariant MLE `p_hat` policy over pre-warmed Fork-Join `B=1..8, K=2..4` verify and `B=1..8, kd=1..3` draft CUDA Graphs (`lazy_graph_captures = 0`).
- **NVFP4 draft head, CoW checkpoints, and transactional EOS.** `m5_mtp_create_from_engine` quantizes the first `65,536` Tekken rows of the draft `lm_head` (`+108 MiB`, `2.41 ms`) and the 1-layer MTP dense body (`-31 MiB`) to block-16 NVFP4 on-GPU while keeping the target trunk and target `lm_head` untouched. Draft graphs fuse `Clamped ReLU²` in `shared_up_proj`, run 4-CTA/SM `T=1` online argmax (`mtp_nvfp4_lmhead_t1_fast_kernel`) and swizzled-SMEM BF16 `HMMA` (`B=2..8`), fuse `mtp_dual_rmsnorm_u4_kernel`, and use zero-copy strided batched QKV under SM121 PDL. Reference-counted 4096-token CoW host chunks (`M5MtpModule::kv_cow`) keep `1M` server `VmRSS` at `2.87 GiB`, paired with demand-paged `VmmSlab` GDP checkpoints, deterministic ascending-index MTP SDSA tie-breaking, 256-bit single-launch rollback, and transactional EOS rollback (`spec_step_slot0_ex`, `spec_step_batch_ex`) with `ignore_eos` support. Supports greedy and lossless Leviathan stochastic verification alongside CPU `SuffixIndex` and `default_min_p = 0.005`.

#### Steering, vision, tokenization, and file map

- **Steering, vision, and tokenizer.** Zero-overhead CUDA-Graph-safe `.svec` steering acts across `R=3` Wide Residual via `--steering-vec`, `--steering-proj`, `--steering-add`, and `--steering-prefill`. The 30-layer CUDA Pixtral vision encoder (`m5_vision.{h,cu}`, `m5_vision_cpu.cpp`) runs `cuBLASLt` GEMMs, SM121 `HMMA.16816` `cp.async` tiled FlashAttention, persistent scratch, 2D RoPE, `VisionEmbedCache`, and opt-in `--vision-fp8` MXFP8 weights (`1.605 GiB` vs `3.110 GiB` BF16). Tekken n4-v6 tokenization and the Mistral V15 chat template live in `m5_tokenizer.{h,cpp}`, paired with `--kv-disk-dir` `.skv` prefix caching.
- **File map.** `model.mk`, `m5_config.{h,cpp}`, `m5_common.cuh`, `m5_kernels.h`, `m5_engine_internal.h`, `m5_safetensors.h`, `m5_loader.cu`, `m5_engine.cu`, `kernels_core.cu`, `kernels_gdp.cu`, `kernels_attn.cu`, `kernels_moe.cu`, `kernels_prefill.cu`, `m5_mtp.{h,cu}`, `m5_vision.{h,cu}`, `m5_vision_cpu.cpp`, `m5_tokenizer.{h,cpp}`, `m5_unicode_tables.h`, `m5_backend.{h,cpp}`, `main.cu`.

### Repository layout outside `src/`

- [`tests/`](../tests/): 5-tier CPU, CLI, docs hygiene, CUDA parity, logprob vector, protocol adapter, vision, and live serving suites (see [`docs/TESTING.md`](TESTING.md)).
- [`bench/baselines/`](../bench/baselines/): Locked evaluation baselines (`bf16_reference.json`, `v1_3_1_h2_unsteered.json`, `v1_3_1_h2_unsteered_thinking_low.json`, `qwen4_v1_8_0_hard_smoke.json`, `inkling2_sprint10c_hard_smoke.json`, `m5_nano_hard_smoke.json`, `m5_nano_hard_36.json`) and [`bench/hw/`](../bench/hw/) GB10 microbenchmarks.
- [`tools/`](../tools/): Quantization (`collect_hessian.py`, `quant_helper.cu`, `quantize_q4gb10.py`), Qwen4 vision packer (`pack_qwen4_vision.py`), quality evaluation (`eval_suite.py`), `.svec` steering (`pack_svec.py`, `svec_lab/`), native Rex telemetry boards (`rex_board.py`, `test_rex_board.py`, `rex_showcase.py`, `render_showcase_video.py`), CompileIQ tuning (`compileiq_search.py`), and DFlash2 on-policy rollout scripts (`collect_dflash2_rollouts.py`, `train_dflash2_onpolicy.py`).

---

## 4. Adding a new model backend

Adding a new architecture `<slug>` requires zero edits to `src/sparkles_scheduler.{h,cpp}` or `src/sparkles_server.cpp`:

1. Create `src/models/<slug>/` containing `model.mk`, `<slug>_config.h`, `<slug>_kernels.h`, `<slug>_common.cuh`, kernel `.cu` files, `<slug>_engine.cu`, `<slug>_tokenizer.{h,cpp}`, `<slug>_backend.{h,cpp}`, and `main.cu`.
2. Wire `ENABLE_<SLUG_UPPER> ?= 1` into the root [`Makefile`](../Makefile) and [`nix/package.nix`](../nix/package.nix), and register `make_<slug>_backend_factory()` in [`src/core/sparkles_registry.cpp`](../src/core/sparkles_registry.cpp).
3. Support the standard standalone CLI flags in `build/<slug>_engine` (`--model`, `--token-ids`, `--token-ids-file`, `--max-tokens`, `--greedy`, `--dump-tokens`, `--dump-logprobs`, `--eval-positions`, `--dump-logits`, `--debug-layers`, `--bench-json`) and add `<slug>` to [`tests/test_logprob_vectors.py`](../tests/test_logprob_vectors.py) and [`tools/eval_suite.py`](../tools/eval_suite.py).
4. Follow [`.agents/skills/sparkles-model-bootstrap/SKILL.md`](../.agents/skills/sparkles-model-bootstrap/SKILL.md) and run `python3 .agents/skills/sparkles-model-bootstrap/scripts/bootstrap_model.py --slug <slug> --display-name "<Name>" --hf-id "<org/model>" --create-branch` to generate the autoresearch branch and starter files.
