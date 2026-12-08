# Sparkles

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and HTTP/SSE serving server built from scratch for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). It runs 1M-context serving, native CUDA 27-layer vision encoding with 3D M-RoPE, chained speculative decoding, continuous batching, disk-persisted prefix caching, and OpenAI plus Anthropic APIs in a single binary with zero runtime flags required.

- Source code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` checkpoints and quality baselines: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Base weights: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- Speculative drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Metrics at a glance (`v1.8.0` on DGX Spark GB10)

Measured uncontested on NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 119.6 GiB unified LPDDR5X, `255 to 259 GB/s` DRAM, CUDA 13.5) with canonical Block-16 GPTQ checkpoint `qwen4_recipe_b_plus_h2.q4gb10` (`21.7 GB`, `2.60 GB` active/token, `~100.3 tok/s` DRAM ceiling) and zero-flag defaults (`temperature = 0.0` unless noted).

### Throughput and scaling (`tok/s`)

| Workload | Plain | Speculative (`DFlash2` / `MTP-1..3`) | Reference or notes |
|---|---:|---:|---|
| `c1` decode (`128t` to `400t`) | `81.61` (`81.3%` DRAM) | `155.74` 6-domain mean (`99.64` prose / `130.33` code / `183.07` math / `127.23` multilingual / `268.92` JSON / `125.22` chat, DFlash2); `93.91` to `168.25` adaptive MTP-3 | `+7.5%` 6-domain DFlash2 mean vs `144.92` (`N_TILE=16, K_TILE=256` 1-pass MoE); `52.9` vLLM, `178.7` SGLang, `33.9 to 66.2` `ds4` |
| `c4` concurrent decode | - | `337.70` code / `698.84` JSON (1-pass `B=4` DFlash2); `216` prose / `461` code / `776` JSON (`400t` chained) | Chained 2-step DFlash2 (`B=1..4`) with 1-pass `N_TILE=16` MoE |
| `c4` / `c8` at `128K` context | `232.6` / `352.6` agg | - | Multi-block parallel QSA top-K (`3.4x` kernel) |
| `B=16` / `B=32` long-context (`4K` / `8K`, `64t`, `1207`) | - | `B=16`: `1,242.55` (`4K`) / `1,370.79` (`8K`); `B=32`: `1,809.40` (`4K`) / `1,703.48` (`8K`) agg (`--mtp 3 --draft-vocab 65536`) | `K1`-shared QSA verify (`7` vs `24` launches/layer, `0` extra allocs, `57.38` to `62.57 GB`) |
| `c32` live HTTP/SSE (`256t`, `1207`) | - | `949.28` avg / `982.17` peak `code_json` (`T=0.0`), `739.28` avg / `743.39` peak `mixed6` (`T=0.0`), `835.02` `code_json` (`T=0.7`) (`--mtp 3 --mtp-adaptive`) | `+11.9%` to `+14.0%` `code_json` and `+6.9%` to `+8.1%` `mixed6` vs `v1.6.0`; pre-captured tiled FP8 `lm_head`, `cached=0`, `lazy_graph_captures=0`, `1,919.7 ms` warmup, `58.76 GB` |
| `B=32` engine (`1207`, `128t`) | `671` to `912` | `750.65` prose / `1,035.98` math / `1,450.06` code / `1,996.23` JSON / `1,070.07` multilingual (`--mtp 3 --mtp-adaptive`); up to `2,131.48` JSON (fixed `k=3`) | Adaptive-`k` unfreezing: `+9.1%` prose, `+17.3%` code (vs `v1.7.0`), `+2.7%` math, `+14.2%` JSON, `+7.6%` multilingual (`95.0%` auto-escalated) |
| Prefill (`4K` / `8K` / `32K` / `128K`, mode 1) | `7,534.6` (`7,583.3` warm) / `7,665.1` (`7,698.0` warm) / `7,226.9` / `7,115.1` | - | Opt-in `w4a8`: `7,955.4` (`4K`) / `8,333.0` (`8K`); auto `8192` chunk, v4 W4A16 BF16 MoE, coarsened `gdn_conv_silu_prep`, L1-cached `inj_w` |
| `1M` decode (`c1`) | `73.6` | `136.9` (live OpenCode) | `4/4` needles PASS (`M9X4V7KP` at `1M`) |

### Latency, memory, and startup

| Metric | Sparkles `v1.8.0` | Baseline or trade-off |
|---|---|---|
| Mixed prefill + decode (`2x58.7K + 4dec`) | `415.6 ms` short TTFT / `297.0 ms` ITL p99 | `-53.3%` TTFT and `-46.2%` ITL p99 (Sarathi piggybacking) |
| GB10 Cortex-X925 P-core affinity (default on) | `c1` TTFT jitter `-11.5%` (`std 3.02` to `2.67 ms`) | `p95 85.72` to `84.53 ms`, `c1` DF2 floor `89.82` to `90.94 tok/s`, `c32 mixed6` `682.9` to `688.0 tok/s` (`--no-pin-pcores` opt-out) |
| Disk prefix cache restart (`--kv-disk-dir`) | `0.51 s` (`32K`) / `1.09 s` (`128K`) TTFT | `7.86x` / `17.33x` faster than cold prefill (`100%` exact) |
| Resident server UMA (`1M` / `32K`, `c32`) | `60.75 GB` / `52.88 GB`, `~3.5 s` warm (`18.3 s` cold) | SGLang `~90 GiB` / `~525 s`, vLLM `~110 s` |
| Low-memory `--ple-disk` (`1M`, `c32`) | `40.28 GB`, `9.02 s` cold boot (`2.03x`) | `-20.47 GB` UMA, `170.7` code DFlash2 (`0.000e+00` logit diff) |
| Qwen4 ViT encode (`384x192` / `768x768` / `1024x1024` / `1536x1536`) | BF16: `6.53` / `40.49` / `83.62` / `277.01 ms`; `--vision-fp8`: `4.07` / `32.83` / `75.02` / `257.99 ms` | Opt-in `--vision-fp8`: up to `1.60x` faster ViT, `-431.2 MB` VRAM (`893.4` to `462.2 MB`); `0.0%` text-only overhead (`--no-vision`) |

### Quality and reliability

| Gate | Sparkles `v1.8.0` (H2 NVFP4) | Reference or requirement |
|---|---|---|
| Paired quality (`344` items, greedy) | `88.37%` pooled (`304/344`) | `86.63%` 110 GB BF16 (`p = 0.3616`, `~20x` faster) |
| Per-suite parity (HumanEval / GSM8K / MMLU-Pro / IFEval) | `95.1%` / `95.0%` / `77.1%` / `74.0%` | BF16: `92.1%` / `98.3%` / `75.7%` / `70.0%` |
| 4-tier live OpenCode gate (`burst`, `128k`, `256k`, `1m`) | `24/24` `unittest`, `219/219` valid tools | Single zero-flag server, `0` restarts, `0` 5xx, `0` leaks |
| OOD Redis C prefill fidelity (`1,536` tok) | `0.77545` (`c1024`, `-0.32%`) / `0.78354` (`c2048`, `+0.49%`) | HF BF16 `0.77869`; `qsa_boundary_2500` KL `0.040584` (`100.00%` Top-1, `0/16` conf_dis) |
| Qwen4 vision parity (`BF16` ViT and `--vision-fp8`) | BF16: `0.995` to `0.9996` ViT cos; `--vision-fp8`: `85/85` Mode 3 E2E tokens bit-exact vs BF16 | Mode 2 `--vision-fp8` HF ViT cos `0.974` to `0.996` (opt-in); exact `mrope_delta` (`-60`, `-12`, `-70`) |
| Build and `compute-sanitizer` certification | `0` warnings, `0` spills (`STACK:0 LOCAL:0` across `864` `qwen4_engine` and `1,313` `sparkles_server` device functions), `0` ABI `CALL.REL` | `16/16` engine, `28/28` serving (with `[Test 28]`), `22/22` text E2E, `12/12` vision E2E; `compute-sanitizer` (`memcheck --leak-check full`, `initcheck`, `racecheck` across all Sprint 19 and 20 kernels) clean (`0` errors, `0` leaks, `0` hazards) |

Full cross-engine tables, `v1.8.0` `K1`-shared QSA verify, adaptive-`k` unfreezing, pre-captured greedy tiled FP8 `lm_head`, 1-pass `N_TILE=16, K_TILE=256` batched MoE, Track 16E 3,000-rollout DFlash2 pilot findings, `v1.7.0` batched MTP trunk fusion, SM121 INT8-TC pruned `lm_head` parity, BF16 and `--vision-fp8` ViT benchmarks, GB10 P-core affinity A/B results, and reproducible CLI commands are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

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

# Adaptive batched MTP-3 with auto-gated 64K draft shortlist (and optional --vision-fp8 for -431 MB ViT VRAM)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --mtp 3 --mtp-adaptive --draft-vocab auto
```

`sparkles_server` auto-discovers `qwen4_ple_fp8.bin`, `qwen4_vision.bin`, `Qwen4-35B-A3B`, and `Qwen4-35B-A3B-Dflash2` next to `--model` or under `models/` (override with `--vision-weights <path>`, opt into W8A8 FP8 ViT with `--vision-fp8`, or disable with `--no-vision` for `0` extra RAM). It exposes OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, Anthropic `/v1/messages`, and `/health` (including `batch_mtp_depth` and `pcore_affinity`).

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

Explicit opt-out flags (`--kv-fp8`, `--gdn-state-fp32`, `--no-dflash2`, `--no-dflash2-tree`, `--no-suffix-spec`, `--no-ple-fp8`, `--no-indexer-fp8`, `--no-mtp-tier`, `--no-vision`, `--no-pin-pcores`) remain available for debugging and ablations.

---

## Core capabilities

- **One universal server for `c1..c32` and `1K..1M`.** Continuous batching, Sarathi-style mixed prefill and decode piggybacking, CoW paged NVFP4 KV cache with smart `--max-ctx` auto-sizing, 2Q pinned Radix prefix caching, and `epoll`/`eventfd` lock-free SSE streaming run inside a single `-Isrc`-isolated serving shell. Default-on Cortex-X925 P-core affinity (`src/core/sparkles_cpu_affinity.h`, `--no-pin-pcores` opt-out) auto-detects heterogeneous CPUs via `cpuinfo_max_freq`, pins the scheduler to `cpu5` and HTTP/SSE workers to `cpus 6-9,15-19`, leaves `--kv-disk-dir` spill I/O unpinned, and cuts short-prompt `c1` TTFT jitter by `-11.5%`.
- **Persistent disk prefix cache and opt-in disk PLE.** `--kv-disk-dir` spills and restores full hybrid checkpoints (paged KV, FP8 indexer, GDN recurrent state, PLE conv history, MTP-1, and DFlash2 taps) with CRC32 integrity, model fingerprinting, and time-decayed budget eviction (`--kv-disk-max-gb`). Opt-in `--ple-disk` streams FP8 PLE rows on demand with 16-thread sorted `pread` and Layer-0 overlap to save `20.47 GB` UMA while keeping resident FP8 PLE as default.
- **Zero-quality-loss mode-1 prefill and memory-system tuning (`v1.6.0` through `v1.8.0`).** Default `--prefill-mode 1` raises auto-chunk to `8192` up to `256K` (`4096` above `256K`) with a `w4a8` `T<=4096` `slice_group` guard, runs `moe_prefill_w4a16_bf16_tc` v4 (`Block=256`, `2 CTAs/SM`, `K_TILE=64`, `N_TILE=128` with 16-token tail skip, on-the-fly NVFP4-to-BF16 unpack, `slice_group=4` for `T<=8192`, `cp_async_ca` on `mid_bf16`), fuses `QMMA.16832` `hc_up_mix_prefill_fp8_tc` with `hc_post_mix_quant_shgate` (`HC_L2_STRIP=1024`, `0 / 2,097,152` byte diffs, `cos = 1.0000000`, `STACK:0 LOCAL:0`), coarsens `gdn_conv_silu_prep` to `Block=128` and `64` tok/CTA with `__ldg` (keeping `dev_silu`), and uses L1-cached `__ldg` `uint4` `inj_w` loads. Mode-1 prefill measures `7,534.6` (`7,583.3` warm) at `4K`, `7,665.1` (`7,698.0` warm) at `8K`, `7,226.9` at `32K`, and `7,115.1 tok/s` at `128K` (opt-in `w4a8`: `7,955.4` at `4K` and `8,333.0 tok/s` at `8K`) while keeping exact `v1.6.0` quality parity (Redis C `0.77545` at `c1024` and `0.78354` at `c2048` vs HF BF16 `0.77869`; `qsa_boundary_2500` KL `0.040584`, `100.00%` Top-1, `0/16` conf_dis).
- **Lossless tiered speculation, `K1`-shared QSA verify, adaptive-`k` unfreezing, and 1-pass `N_TILE=16` MoE (`v1.8.0`).** Solo and small-batch waves (`B=1..4`) run chained 2-step adaptive NVFP4 DFlash2 (`kd=10..14`) with 37-node inline-fork DFS tree verification on CUDA 13.5 conditional `SWITCH` and `IF` graphs, SM121 INT8-TC lossless pruned `lm_head` argmax (`0 / 721` diffs across 6 domains), pure-CUDA `--dflash2-fp8` CUDA Graph capture, and zero-VRAM `SuffixIndex`. Sprint 20 upgrades batched verify MoE (`kernels_moe.cu`) to 1-pass `N_TILE=16, K_TILE=256` (`256-bit` loads, `ld_evict_first` gated on final pass `tb + 16 >= cnt`, `REG:120/116`, `17.9 KiB` SMEM, `4` CTAs/SM, `STACK:0 LOCAL:0`), eliminating `cnt in [9..16]` weight double-sweeps on `T=5..16` DFlash2 verify and lifting the 6-domain `c1` DFlash2 mean from `144.92` to `155.74 tok/s` (`+7.5%`, `tool_json` `268.92`, `math_reasoning` `183.07`, `multiturn_chat` `125.22` `+26.5%`) and `B=4` DFlash2 to `337.70` (`code_cuda`) and `698.84 agg tok/s` (`tool_json`). Larger waves (`B=5..32`, or `B=2..32` in `qwen4_engine`) run unified Batched `MTP-1/2/3` with lazy double-buffered GDN state commits (`-2,013 MB/cyc` eliminated at `B=32`, `DV_PER_CTA=16`), 1-pass multi-row shared expert, and Sprint 19A multi-step `K1`-shared QSA verify (`7` launches/layer instead of `24`, `1x` `block_key` and `1x` exact union-bitmask KV stream across `K1 in {2, 3, 4}`, `0` extra allocs, `REG:64`, reaching `1,809.40` at `B=32 4K` and `1,703.48 agg tok/s` at `B=32 8K`). Sprint 19B unfreezes adaptive `k` via upward-only censored-survival floors (`STALE_C2/C3_CYCLES=4`, `BETA_CENSOR=0.12`), `S1_JUMP_THRESH=0.08`, adaptive probe backoff (`16` to `32`, `BETA_PROBE=0.35`, direct `k=3` probe at `s1 >= 0.75`), and pre-captures greedy tiled FP8 `lm_head` graphs (`+0.19 s` warmup, `1,919.7 ms` total, `lazy_graph_captures = 0`, removing `254 MB` FP32 `d_logits` R/W), lifting standalone `B=32` adaptive MTP-3 to `1,450.06` (`code_cuda`, `+17.3%` vs `v1.7.0`) and `1,996.23` (`tool_json`, `+14.2%` vs `v1.6.0`), and live `c32` `code_json` to `949.28` avg / `982.17` peak (`T=0.0`, `+11.9%` to `+14.0%` vs `v1.6.0`) and `mixed6` to `739.28` avg / `743.39` peak (`+6.9%` to `+8.1%`). Stock `RadixArk/Dflash2` stays the default drafter after the Track 16E 3,000-rollout local GB10 pilot (`~54 min` E2E, `1.46M` tokens, `0 / 721` fixed-width diffs) gained `+4.73%` in-domain but regressed `-3.75%` on 6 held-out OOD prompts (`+0.11%` net).
- **Native CUDA Qwen4 vision and opt-in `--vision-fp8`.** Load the standalone `Q4VIS1` BF16 sidecar (`851.81 MiB`, `+0.89 GB` UMA, auto-discovered or `--no-vision`) to run a 27-layer SM121 BF16 Tensor Core ViT (`6.53 ms` at `384x192`, `83.62 ms` at `1024x1024`), an 8-entry shape-keyed CUDA Graph cache, GPU LRU `VisionEmbedCache`, and exact interleaved 3D M-RoPE (`mrope_section=[11, 11, 10]`) on main QSA and 4-token compressed indexer keys with `0.0%` text-only decode overhead. Opt-in `--vision-fp8` quantizes 108 ViT block GEMMs and `merger.fc1` to per-row W8A8 FP8-E4M3 on GPU (`-431.2 MB` VRAM, `4.07 ms` at `384x192`, `1.60x` faster, `85/85` Mode 3 35B E2E tokens bit-exact vs BF16 ViT). A pure C++17 RFC 4648 base64 and image decoder (`src/core/sparkles_image.h`, `max_err = 0` vs PIL/libjpeg-turbo across PNG, baseline and progressive JPEG, BMP, and PPM) serves images on OpenAI `/v1/chat/completions`, `/v1/responses`, and Anthropic `/v1/messages` with collision-free 2Q Radix (`PageKey::media_hash`) and `.skv` (`SKV_FLAG_HAS_MEDIA`) prefix caching.
- **OpenAI and Anthropic API compatibility.** Serve `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (with `previous_response_id` chaining), and Anthropic `/v1/messages` (streaming SSE, thinking blocks, tool-use deltas, image blocks, and CORS) from one process, plus `--qwen4-card-defaults` and per-request `sampling_preset: "qwen4_card"`.
- **Zero-overhead runtime activation steering (`.svec`).** Preload up to 8 compact BF16 `.svec` files (`164 KB` Rank-1, Rank `1..4`) fused into the Hyper-Connection epilogue with per-slot `extra_body.steering`, `<tool_call>` phase-gating, and `0.0%` unsteered overhead. Create and tune custom `.svec` files with `tools/pack_svec.py` and `tools/svec_lab/`.
- **Live Rex telemetry and sanitizer-certified reliability.** Monitor concurrent serving (`make test-opencode-stress-rex`, `TUI_MODE=grid`) and quality evaluations (`tools/eval_suite.py --rex`) on native multi-pane Rex boards (`tools/rex_board.py`). Every release passes `compute-sanitizer` (`memcheck`, `initcheck`, and `racecheck`) with `0` errors, `0` warnings, and `0` leaked bytes.

---

## Verification and test suites

```bash
make -j8 all build/test_engine_parity build/test_serving_engine build/test_qwen4_vision build/quant_helper
./build/quant_helper --self-test          # 7/7 NVFP4, FP8, Hessian, Block-16 GPTQ/CD self-tests
make test                                 # 16/16 engine parity (v4 W4A16 BF16 MoE, FP8-TC HC, Batched MTP-2/3, DFlash2, .svec, --ple-disk)
make test-serving                         # 28/28 serving parity (piggybacking, K1-shared QSA verify, adaptive B=32 MTP-1..3, auto draft shortlist, --kv-disk-dir)
./build/test_qwen4_vision                 # Modes 1-3 BF16 and --vision-fp8 ViT parity + VisionEmbedCache LRU tests
python3 tests/test_tokenizer_parity.py    # 14/14 C++ BPE and Jinja chat template parity
python3 tests/test_server_e2e.py          # 22/22 live HTTP/SSE integration tests
python3 tests/test_protocol_adapters.py   # /v1/messages, /v1/responses, presence_penalty, card defaults
python3 tests/test_vision_server_e2e.py   # 12/12 live multimodal E2E (OpenAI/Anthropic images, prefix cache, --no-vision, --vision-fp8)
make test-opencode-stress-quick-rex       # Fast live Rex grid smoke test (burst c4 + cancel)
make test-opencode-stress-rex             # Full single-server 4-tier live Rex gate (burst, 128k, 256k, 1m)
```

---

## Documentation map

| Topic | Document |
|---|---|
| Full `v1.8.0` benchmarks, `K1`-shared QSA verify, adaptive-`k` unfreezing, 1-pass `N_TILE=16` MoE, Track 16E pilot, `v1.7.0` trunk fusion, `--vision-fp8`, P-core affinity, and CLI recipes | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| Engine architecture, SM121a kernel overview, and repository map | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Locked BF16 versus Sparkles H2 quality baseline (`344` paired + `844` full) | [`docs/quality_baseline_v1_3_1.md`](docs/quality_baseline_v1_3_1.md) |
| Block-16 reverse-Cholesky GPTQ (`H2`) and Coordinate Descent (`H3`) ablations | [`docs/quantization_v2_ablation.md`](docs/quantization_v2_ablation.md), [`docs/quantization_v3_ablation.md`](docs/quantization_v3_ablation.md) |
| Multi-model backend registry and `-Isrc` serving shell contract | [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md) |
| Runtime `.svec` activation steering and Pareto auto-research pipeline | [`docs/SVEC_AUTORESEARCH.md`](docs/SVEC_AUTORESEARCH.md) |
| `compute-sanitizer` v1.0 through v1.8.0 certifications (Sprint 19 and 20 `v1.8.0` clean matrix in Section 15) | [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md) |
| Native CUDA 13.5 `sm_121a` CompileIQ PTXAS search (`660` evals) | [`docs/compileiq_sm121a_search_v1_4.md`](docs/compileiq_sm121a_search_v1_4.md) |
| Composable native Rex live telemetry boards (`tools/rex_board.py`) | [`.agents/skills/rex-live-board/SKILL.md`](.agents/skills/rex-live-board/SKILL.md) |
| Hugging Face model card and full Sprint 1 through 20 ledger | [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md), [`docs/results_full.tsv`](docs/results_full.tsv) |

---

## License and credits

Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights) with support for [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). Informed by hardware roofline methodology, `antirez/ds4` architectural audits, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
