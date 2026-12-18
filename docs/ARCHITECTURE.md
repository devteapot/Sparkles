# Sparkles architecture and repository guide

## 1. Design philosophy

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and HTTP/SSE server for NVIDIA DGX Spark (`GB10`, `sm_121a`), modeled on `antirez/ds4`. Each model architecture owns its compile-time specialized CUDA kernels, weight formats, memory layout, CUDA Graphs, and speculative drafter inside `src/models/<arch>/`.

- **Zero generic abstractions on the hot path.** No virtual dispatch, dynamic tensor descriptors, or generic `Linear`, `Attention`, `MoE`, or `Layer` classes run inside any model forward pass. Every CUDA translation unit compiles with `-gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage` (`-rdc=false`), targeting `0` compiler warnings and `0` local-memory spills (`STACK:0 LOCAL:0`).
- **Compiler-enforced serving isolation.** In the root [`Makefile`](../Makefile), `build/sparkles_scheduler.o` and `build/sparkles_server.o` compile with `-Isrc` only (never `-Isrc/models/*`). Any accidental `#include` of a model header inside the serving shell fails compilation immediately.
- **Modular compile-time backends.** Each backend defines `src/models/<arch>/model.mk`, places object files under `build/models/<arch>/*.o` to prevent filename collisions, and toggles via `ENABLE_QWEN4`, `ENABLE_INKLING2`, and `ENABLE_M5` (default `1`).

---

## 2. Serving shell and shared `src/core/` components

Sparkles shares only two layers across models: header-only CUDA and C++ utilities under [`src/core/`](../src/core/), and the model-agnostic HTTP/SSE serving shell.

### Coarse-grained interfaces

| Interface | File | Role |
|---|---|---|
| `SparklesBackend` | [`src/core/sparkles_backend.h`](../src/core/sparkles_backend.h) | Invoked at most once per scheduler tick (never per layer). Covers `caps()`, `gpu_allocated_gb()`, `extra_health_fields()`, graph warmup (`warmup_serving_graphs()`, `lazy_graph_captures()`, `sync_stream()`), paged KV (`reset_session()`, `session_pos()`, `set_session_pages()`, `copy_kv_page()`), recurrent snapshots (`uses_state_snapshots`, `alloc_snapshot()`, `save_snapshot()`, `restore_snapshot()`), `--kv-disk-dir` checkpoints (`snapshot_fingerprint()`, `serialize_checkpoint()`, `deserialize_checkpoint()`), execution (`prefill_chunk()`, `prefill_ragged_chunks()`, `decode_batch()`, `prepare_image()`, `prefill_chunk_multimodal()`), and optional speculation (`spec_step_slot0()`, `spec_step_batch()`). |
| `SparklesTokenizer` and `SparklesStreamDecoder` | [`src/core/sparkles_tokenizer.h`](../src/core/sparkles_tokenizer.h) | Decouples the server from Tiktoken, Hugging Face BPE, and Tekken tokenizers. Handles bounded encoding, Jinja and native chat templates with `ProtocolBoundary` offsets, completed-turn `<think>` stripping, strict RFC 3629 UTF-8 streaming, reasoning separation, stop sequences, and incremental tool-call JSON emission. |
| `BackendRegistry` and `BackendFactory` | [`src/core/sparkles_registry.h`](../src/core/sparkles_registry.h), [`src/core/sparkles_registry.cpp`](../src/core/sparkles_registry.cpp) | Registers compile-time enabled backends, runs `--arch auto` probing via `can_load_model()`, dispatches explicit `--arch <qwen4|inkling2|m5>`, forwards backend-specific CLI arguments, and validates options before weight loading. |

Hybrid recurrent models (`qwen4` and `m5`) set `uses_state_snapshots = true` to checkpoint recurrent state alongside KV pages. Pure paged-KV transformers (`inkling2`) set `uses_state_snapshots = false`, skipping GPU snapshot allocations and updating only `pos[sess] = restored_pos` on prefix restore.

### Shared `src/core/` headers

- [`src/core/vmm_slab.h`](../src/core/vmm_slab.h): Zero-`-lcuda` CUDA VMM demand-paged memory pool. Resolves 8 `cuMem*` Driver API symbols at runtime via `cudaGetDriverEntryPointByVersion(..., 12000, ...)` (`0` `libcuda.so` `DT_NEEDED`), maps physical pages on demand at fixed virtual addresses (`lazy_graph_captures = 0`, `SPARKLES_DISABLE_VMM=1` opt-out).
- [`src/core/sm121_primitives.cuh`](../src/core/sm121_primitives.cuh): Header-only `__device__ __forceinline__` SM121 PTX helpers for PDL, reductions, `L2::256B` and `evict_first` loads, `discard.global.L2`, BF16/FP8/NVFP4 conversions, and `mma.sync.aligned` Tensor Core MMA.
- [`src/core/sparkles_image.h`](../src/core/sparkles_image.h): Zero-dependency C++17 RFC 4648 base64, data URI, PNG, Baseline and Progressive JPEG (SOS-bomb hardened), BMP, and PPM decoder (`max_err = 0` vs PIL and libjpeg-turbo).
- [`src/core/sparkles_cpu_affinity.h`](../src/core/sparkles_cpu_affinity.h): Default-on GB10 Cortex-X925 P-core pinning (`cpuinfo_max_freq` detection of `10x` P-cores vs `10x` E-cores). Pins scheduler to `pcores[0]` and HTTP/SSE workers to `pcores[1..N-1]`, leaves spill I/O unpinned, no-ops on homogeneous CPUs (`--no-pin-pcores` opt-out).
- [`src/core/steering_svec.h`](../src/core/steering_svec.h): Compact BF16 `SVEC0001` activation steering format (Rank 1 to 4, CRC32 verified) with active-layer mask skipping (`0.0%` overhead on unsteered slots) and `<tool_call>` phase gating.
- [`src/core/kv_disk_store.h`](../src/core/kv_disk_store.h): Persistent `.skv` (`SKV00001`) disk prefix cache (`--kv-disk-dir`) with CRC32 checks, model and dtype fingerprinting, `SKV_FLAG_HAS_MEDIA` anti-collision, async atomic spill, and time-decayed eviction.
- [`src/core/suffix_draft.h`](../src/core/suffix_draft.h) and [`src/core/sparkles_types.h`](../src/core/sparkles_types.h): Zero-VRAM CPU `SuffixIndex` n-gram drafter and POD types (`SamplingParams`, `RaggedChunkItem`, `HealthField`).

### Serving shell

[`src/sparkles_server.cpp`](../src/sparkles_server.cpp), [`src/sparkles_scheduler.h`](../src/sparkles_scheduler.h), [`src/sparkles_scheduler.cpp`](../src/sparkles_scheduler.cpp), [`src/sparkles_protocol_adapters.h`](../src/sparkles_protocol_adapters.h), [`src/sparkles_jinja.h`](../src/sparkles_jinja.h), and [`src/sparkles_json.h`](../src/sparkles_json.h) implement:

- Continuous batching with Sarathi-style mixed prefill and decode piggybacking and backlog-aware SRPT chunked prefill.
- Copy-on-write paged KV pools (`16` tokens/page) paired with a 2Q pinned Radix prefix cache (`PageKey::media_hash` prevents same-resolution image collisions) and optional `--kv-disk-dir` persistence.
- `epoll`/`eventfd` `AsyncSseWorker` with lock-free SPSC token rings over POSIX sockets.
- OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (with `previous_response_id` chaining), `/v1/models`, Anthropic `/v1/messages` (streaming SSE, thinking blocks, tool use, and base64 images), and `/health`.

---

## 3. Bespoke SM121 model backends

### Backend comparison

| Dimension | `qwen4` (`Qwen4-35B-A3B`) | `inkling2` (`Inkling-2-Mini`) | `m5` (`Mistral 5 Nano` / `Flash`) |
|---|---|---|---|
| Parameters | `35B` total / `3B` active | `30B` total / `3B` active | Nano: `95.2B` / `6.7B` active; Flash: `422.2B` / `24.2B` active |
| Layers and mixing | `40` layers (`30` Gated DeltaNet + `10` Qwen Sparse Attention), 4-stream Hyper-Connections, Layer-1 PLE | `24` physical layers run as `48` logical layers (`6` stem + `3x12` loop + `6` tail; `40` SWA + `8` Full Attention), Rank-64 `MessageGate` | Nano: `44` merged blocks (`32` GDP, `8` Full/DSA Attn, `28` MoE, `4` MLP); Flash: `56` blocks (`40` GDP, `12` Attn, `36` MoE, `4` MLP); 3-stream Wide Residual |
| MoE layout | `256` routed (`top_k = 8`) + shared expert | `128` routed (`top_k = 8`) | `512` Shortcut Latent routed (`top_k = 10`) + shared expert |
| Weight and KV formats | `Q4GB10` v1 Block-16 GPTQ NVFP4 + `PLEFP8` (`--ple-disk` opt-in); NVFP4 KV, FP8 indexer, BF16 GDN state | Native safetensors (NVFP4 `L0..19`, MXFP8 `L20..23`), on-load `--dense-int8` / `--dense-fp8`, Group-32 `--kv-fp8` | Native HF and Mistral safetensors (zero-copy `MXFP4` experts, native `qscale_weight` `MXFP8` dense, NVFP4, FP8, BF16), default Group-32 FP8 KV (`dsa.fp8_kv_cache`) and native Group-32 FP8 DSA Lightning Indexer on `VmmSlab`, multi-GPU NVLink P2P expert sharding |
| Speculation | Leviathan sampled and chained DFlash2 (`B=1..4`), adaptive batched MTP-1 to MTP-3 (`B=5..32`), `SuffixIndex` | Leviathan sampled DSpark NVFP4 (`B=1..32`) with ASCII shortlist, `SuffixIndex` | Pre-warmed dense and sparse Fork-Join graphed transactional MTP-3 with 16-head MQA Split-K KV sharing and FP8 DSA indexer (bit-exact greedy and lossless Leviathan stochastic, dynamic `c1` MTP-3 to `c2..c32` batched graph tiering), `SuffixIndex` |
| Vision encoder | `27`-layer ViT (`Q4VIS1` sidecar, 3D M-RoPE, `--vision-fp8` opt-in) | `23`-layer ViT (`--vision-fp8` opt-in) | `30`-layer Pixtral ViT for Nano (`24`-layer default) with `cuBLASLt`, SM121 `HMMA.16816` `cp.async` tiled FA, Mistral3 spatial merger, and `--vision-fp8` MXFP8 opt-in |
| Tokenizer and defaults | Tiktoken BPE + Jinja | Native BPE (`200,058` vocab) | Tekken n4-v6 (`262,144` vocab) + Mistral V15 chat template, `default_min_p = 0.005` |

### `src/models/qwen4/` (`Qwen4-35B-A3B`)

- **Container and quantization.** 256-byte aligned `Q4GB10` v1 (`q4gb10_format.h`, `128x4` swizzled UE4M3 NVFP4 scales, row-scaled FP8, full CRC32), pre-baked `PLEFP8`, and opt-in `--ple-disk` (`ple_disk.h`, 16-thread sorted `pread` with Layer-0 overlap). Quantization tooling lives in [`tools/collect_hessian.py`](../tools/collect_hessian.py), [`tools/quant_helper.cu`](../tools/quant_helper.cu), and [`tools/quantize_q4gb10.py`](../tools/quantize_q4gb10.py).
- **Attention, recurrence, and MoE.** 30 GDN layers use default-on BF16 recurrent state, lazy double-buffered commits across batched MTP and `c1` DFlash2 graphs, coarsened `DV_PER_CTA = 16` `uint4` prefetch, and 256-token WY `ldmatrix` ping-pong prefill. 10 QSA layers use QAT-native NVFP4 KV cache, 2-level FP8 indexing, and `K1`-shared multi-step verify (`7` launches/layer vs `24`). Canonical `--prefill-mode 1` pairs W4A8 FP8 dense projections with SM121a W4A16 BF16 Tensor Core MoE (`SPARKLES_PREFILL_MOE=nvfp4_2term` or `w4a8` opt-in), VMM KV, `d_phase_arena`, `discard.global.L2`, and `T in (64, 512]` `aux_stream` overlap.
- **Speculation, sampling, vision, and steering.** Includes default-on lossless Leviathan sampled and chained 2-step DFlash2 (`dflash2.{h,cu}`), adaptive batched MTP-1 to MTP-3 with `--draft-vocab auto` (`65536` to `248320`) and tiled FP8 `lm_head` online argmax, 1-pass Top-20 sampler (`kernels_sampler.cu`), 27-layer CUDA ViT (`qwen4_vision.{h,cu}`, packed via [`tools/pack_qwen4_vision.py`](../tools/pack_qwen4_vision.py)), and HC-fused `.svec` steering.
- **File map.** `model.mk`, `q4gb10_format.h`, `qwen4_config.h`, `qwen4_common.cuh`, `qwen4_kernels.h`, `ple_disk.h`, `kernels_decode.cu`, `kernels_moe.cu`, `kernels_gdn_ple.cu`, `kernels_qsa.cu`, `kernels_prefill_hc.cu`, `kernels_sampler.cu`, `dflash2.{h,cu}`, `qwen4_vision.{h,cu}`, `qwen4_engine.cu`, `qwen4_backend.{h,cpp}`, `qwen4_bpe.{h,cpp}`, `qwen4_tokenizer.h`, `qwen4_unicode_tables.h`, `main.cu`.

### `src/models/inkling2/` (`Inkling-2-Mini`)

- **Looped hybrid execution.** Runs 24 physical layers (`H = 2304`, `I = 1152`, `24` Q heads, `8` KV heads, `D = 128`) as 48 logical layers (`40` SWA with `W = 1024`, `8` Full Attention), backed by VMM demand-paged Target Full, Target SWA, and DSpark Layer-1 KV plus a 256B-aligned `d_phase_arena` aliasing 29 disjoint scratch buffers.
- **Kernels and speculation.** SM121 BF16-TC FlashAttention-2 SWA prefill with `L2::256B` relative-logit prefetch and `discard.global.L2`, W4A16 BF16-TC MoE prefill (opt-in `SPARKLES_PREFILL_MOE=nvfp4_2term`), 48-SM split-K fused `MessageGate`, on-load `--dense-int8` / `--dense-fp8` (`inkling2_dense_quant.h`, `kernels_dense_quant.cu`), Group-32 `--kv-fp8`, Leviathan sampled DSpark NVFP4 (`dspark.{h,cu}`) with permuted `103,343`-token ASCII shortlist (`--draft-vocab auto`), 1-pass Top-20 GPU sampler, zero-DRAM online-argmax `lm_head`, 23-layer CUDA ViT (`inkling2_vision.{h,cu}`), and `.svec` steering (`num_layers = 48, H = 2304`).
- **File map.** `model.mk`, `inkling2_config.h`, `inkling2_common.cuh`, `inkling2_kernels.h`, `inkling2_dense_quant.h`, `kernels_dense_quant.cu`, `kernels_core.cu`, `kernels_moe.cu`, `dspark.{h,cu}`, `inkling2_vision.{h,cu}`, `inkling2_engine.cu`, `inkling2_backend.{h,cpp}`, `inkling2_tokenizer.{h,cpp}`, `inkling2_unicode_tables.h`, `test_dspark_parity.cu`, `test_inkling2_vision.cu`, `main.cu`.

### `src/models/m5/` (`Mistral 5 Nano` and `Flash`)

- **Architecture and loader.** Supports both Hugging Face (`config.json`) and Mistral-native (`params.json`, `consolidated*.safetensors`, and `tekken.json`) checkpoints through an offset-sorted multi-threaded safetensors loader (`m5_loader.cu`, `m5_safetensors.h`, `~5.3 s` warm boot at `53.78 GiB` for `B=32, 4K` on `VmmSlab`). Zero-flag default loading keeps routed experts in native zero-copy `MXFP4` (`46.22 GiB`), loads dense projections as native `qscale_weight` `MXFP8`, and auto-enables Group-32 `FP8` KV cache (`dsa.fp8_kv_cache`) and the native Group-32 `FP8` DSA Lightning Indexer on zero-`-lcuda` `VmmSlab` demand-paged memory. Nano runs 44 merged layers: 3-stream Wide Residual with vectorized norms and learned retention discount, 3-Householder Gated DeltaProduct (`kernels_gdp.cu`), NoPE MQA (`H_kv = 1`, `D = 256`) with 4-head Nano (`topk = 2048`) or 8-head Flash DSA Lightning Indexer sparse attention (`kernels_attn.cu`), Clamped Squared-ReLU MLP, and 512-expert top-10 Shortcut Latent MoE plus a shared expert (`kernels_moe.cu`).
- **Decode, prefill, and CUDA Graphs.** Single-token decode runs MQA Split-K KV-sharing attention (`kernels_attn.cu`), sub-warp and Split-R `T=1` `MXFP4` MoE (`LD_gen = 0`), a K-tiled single-pass router (`kernels_moe.cu`), and vectorized `MXFP8` GEMV kernels (`kernels_core.cu`). Batched decode (`c5..c32`) executes single-pass graph-safe `HMMA.16816` `MXFP8` and `BF16` dense projections and `lm_head` (`kernels_core.cu`), single-pass graph-safe `HMMA.16816` `MXFP4` MoE with `T <= 32` expert deduplication (`kernels_moe.cu`), and Fork-Join CUDA Graphs (`lazy_graph_captures = 0`) with dynamic `c1` MTP-3 to `c2..c32` batched graph tiering. Above `2048` context tokens, trunk attention runs the native Group-32 `FP8` DSA Lightning Indexer on `VmmSlab` with a graph-safe multi-CTA 3-pass exact radix Top-K (`11+11+10` bits) in `kernels_attn.cu`. Prefill (`kernels_prefill.cu`, `kernels_gdp.cu`) pairs zero-global-scratch fused WY-GDP TF32 and FP64 (`k_gdp_wy_fused_tc`, `2.74x`), a coalesced warp-cooperative `MXFP8` activation quantizer (`2.10x`), native SM121 `QMMA.SF.16832` `MXFP8` dense GEMMs, `BM=128` 2-term `OMMA.SF.16864` `MXFP4` MoE prefill, warp-parallel routing, and ragged prefill super-batching.
- **Speculation, vision, and serving.** Transactional MTP-3 (`m5_mtp.{h,cu}`) supports bit-exact greedy and lossless Leviathan stochastic verification alongside CPU `SuffixIndex` and `BackendCapabilities::default_min_p = 0.005` when requests omit `min_p`. MTP-3 uses 16-head MQA Split-K KV sharing, the native Group-32 `FP8` DSA Lightning Indexer on `VmmSlab` with graph-safe multi-CTA 3-pass exact radix Top-K (`11+11+10` bits), and pre-warmed dense and sparse Fork-Join draft CUDA Graphs that save `1.15` to `4.56 GiB` of boot UMA. The 30-layer CUDA Pixtral vision encoder (`m5_vision.{h,cu}`, `m5_vision_cpu.cpp`) runs `cuBLASLt` GEMMs, SM121 `HMMA.16816` `cp.async` tiled FlashAttention, a persistent scratch arena, complex-interleaved and half-split 2D RoPE, `VisionEmbedCache`, and opt-in `--vision-fp8` MXFP8 weights (`-1.505 GiB`). Tekken n4-v6 tokenization and the Mistral V15 chat template live in `m5_tokenizer.{h,cpp}`, paired with `--kv-disk-dir` `.skv` disk prefix caching.
- **File map.** `model.mk`, `m5_config.{h,cpp}`, `m5_common.cuh`, `m5_kernels.h`, `m5_engine_internal.h`, `m5_safetensors.h`, `m5_loader.cu`, `m5_engine.cu`, `kernels_core.cu`, `kernels_gdp.cu`, `kernels_attn.cu`, `kernels_moe.cu`, `kernels_prefill.cu`, `m5_mtp.{h,cu}`, `m5_vision.{h,cu}`, `m5_vision_cpu.cpp`, `m5_tokenizer.{h,cpp}`, `m5_unicode_tables.h`, `m5_backend.{h,cpp}`, `main.cu`.

### Repository layout outside `src/`

- [`tests/`](../tests/): 5-tier CPU, CUDA parity, logprob vector, protocol adapter, vision, and live serving suites (see [`docs/TESTING.md`](TESTING.md)).
- [`bench/baselines/`](../bench/baselines/): Locked evaluation baselines (`bf16_reference.json`, `v1_3_1_h2_unsteered.json`, `v1_3_1_h2_unsteered_thinking_low.json`, `qwen4_v1_8_0_hard_smoke.json`, `inkling2_sprint10c_hard_smoke.json`, `m5_nano_hard_smoke.json`) and [`bench/hw/`](../bench/hw/) GB10 microbenchmarks.
- [`tools/`](../tools/): Quantization (`collect_hessian.py`, `quant_helper.cu`, `quantize_q4gb10.py`), Qwen4 vision packer (`pack_qwen4_vision.py`), quality evaluation (`eval_suite.py`), `.svec` steering (`pack_svec.py`, `svec_lab/`), native Rex telemetry boards (`rex_board.py`, `test_rex_board.py`, `rex_showcase.py`, `render_showcase_video.py`), CompileIQ tuning (`compileiq_search.py`), and DFlash2 on-policy rollout scripts (`collect_dflash2_rollouts.py`, `train_dflash2_onpolicy.py`).

---

## 4. Adding a new model backend

Adding a new architecture `<slug>` requires zero edits to `src/sparkles_scheduler.{h,cpp}` or `src/sparkles_server.cpp`:

1. Create `src/models/<slug>/` containing `model.mk`, `<slug>_config.h`, `<slug>_kernels.h`, `<slug>_common.cuh`, kernel `.cu` files, `<slug>_engine.cu`, `<slug>_tokenizer.{h,cpp}`, `<slug>_backend.{h,cpp}`, and `main.cu`.
2. Wire `ENABLE_<SLUG_UPPER> ?= 1` into the root [`Makefile`](../Makefile) and [`nix/package.nix`](../nix/package.nix), and register `make_<slug>_backend_factory()` in [`src/core/sparkles_registry.cpp`](../src/core/sparkles_registry.cpp).
3. Support the standard standalone CLI flags in `build/<slug>_engine` (`--model`, `--token-ids`, `--token-ids-file`, `--max-tokens`, `--greedy`, `--dump-tokens`, `--dump-logprobs`, `--eval-positions`, `--dump-logits`, `--debug-layers`, `--bench-json`) and add `<slug>` to [`tests/test_logprob_vectors.py`](../tests/test_logprob_vectors.py) and [`tools/eval_suite.py`](../tools/eval_suite.py).
4. Follow [`.agents/skills/sparkles-model-bootstrap/SKILL.md`](../.agents/skills/sparkles-model-bootstrap/SKILL.md) and run `python3 .agents/skills/sparkles-model-bootstrap/scripts/bootstrap_model.py --slug <slug> --display-name "<Name>" --hf-id "<org/model>" --create-branch` to generate the autoresearch branch and starter files.
