# `sfumato-ai/seppia` Research & GB10 (SM121) Optimization Delta

> **Scope**: Deep analysis of [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) (cloned at `refs/seppia/`, commit `628511a`) relative to our `Qwen/Qwen4-35B-A3B` standalone CUDA engine on **NVIDIA DGX Spark / GB10 (`sm_121a`, 48 SMs, 100 KiB SMEM/SM, 24 MiB L2, 255–259 GB/s `cudaMalloc` LPDDR5x, CUDA 13.0.3)**.
>
> **Strict Delta Filter**: Techniques already covered by `ds4` or extracted from `NVIDIA/hyperflare-inference` (see [hyperflare_research.md](docs/hyperflare_research.md)) — such as NVFP4 `m16n8k64` TC-GEMV, single-launch self-clearing split-K, single-graph MTP, compact rank-one GDN recovery, QSA FP8 split-K GQA, and `O_DIRECT` + `io_uring` loading — are **omitted** unless `seppia` introduces a strictly superior variant, a critical bug fix, or a genuinely new mechanism.

---

## 1. Architecture & Benchmark Context

`seppia` is a zero-Python, single-binary C++20/CUDA inference engine supporting **Qwen4-35B-A3B** (native GDN + QSA + HC + PLE + MoE) and **Inkling-2-Mini** on `sm_86` (RTX 3090), `sm_89` (RTX 4090), and `sm_120a` (RTX 5090).
- **No GB10 / `sm_121` preset or benchmarks exist in `seppia` yet**: `src/gpu/cuda/device.cpp:96-98` checks `cc == 120` strictly (`SEPPIA_HAS_SM120A`), and its serving presets (`DESIGN.md:68`) target 24–32 GiB discrete GPUs.
- **Zero-Spill Enforcement**: Every Release `.cu` target compiles with `--ptxas-options=--warn-on-local-memory-usage` (`refs/seppia/CMakeLists.txt:68-70`) and verifies `STACK:0 LOCAL:0` via `cuobjdump`.

### Recorded Qwen4-35B-A3B Benchmarks in `seppia` (`refs/seppia/README.md:103-146`)
Measured on RTX 4090 (`sm_89`, ~1 TB/s) and RTX 3090 (`sm_86`, 300 W) with `UD-IQ4_XS` weights, `kv=seal2`, `--embed-host`, `0.00 GiB` PLE VRAM, `tokens=256`, `temp=0.0`, CUDA Graphs:

| Hardware | Mode | VRAM | Boot | `mt_bench` | `translation` | `code` (HumanEval) | `math_reasoning` |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 4090 | Plain (`--drafter none`) | 18.9 GiB | 8.4 s | 183.1 tok/s | 184.3 tok/s | 182.3 tok/s | 182.8 tok/s |
| RTX 4090 | `DFlash2` (`--effort none`) | 19.9 GiB | 9.2 s | 154.9 (1.90×) | 173.6 (2.25×) | **280.7** (3.60×) | **307.3** (3.86×) |
| RTX 4090 | `DFlash2` (`--effort low`) | 19.9 GiB | 9.7 s | **185.2** (2.28×) | 177.7 (2.22×) | — | **338.9** (4.23×) |
| RTX 4090 | **1M ctx** (`1,048,576`, `seal2`) | 22.0–23.0 GiB | 7.8 s | **97.5–100.9 tok/s @ 1M depth**; **2/2 needle recall** @ 1,009,499 tokens (25% & 75% depth) | | | |
| RTX 3090 | Plain (`--drafter none`) | 19.2 GiB | 4.8 s | 123.3 tok/s | 122.1 tok/s | 121.0 tok/s | 120.5 tok/s |
| RTX 3090 | `DFlash2` (`--effort none`) | 20.2 GiB | 5.0 s | 71.8 (1.91×) | 80.1 (2.26×) | **129.0** (3.53×) | **130.7** (3.59×) |

**SealKV Quality (`refs/seppia/README.md:103-112`, `refs/seppia/docs/sealkv.md:50-81`)** — Inkling-2-Mini vs BF16 @ 4K ctx (>90% sealed):
- `seal2` (2.41 bits/val, 4.82 GiB @ 1M): `0.004645` mean KL, `97.06%` top-1, **0 speculative verify violations**.
- `seal4` (4.41 bits/val, 8.82 GiB @ 1M): `0.001062` mean KL, `100.00%` top-1, **0 speculative verify violations**.

---

## 2. Genuinely NEW & Superior Techniques (vs `ds4` and `hyperflare-inference`)

### 2.1 Exact Lossless Bit-Plane Cauchy-Schwarz Pruned LM Head *(Highest-Impact Single-Token GB10 Win)*
- **Citations**:
  - `refs/seppia/src/kernels/head/pruned_unembed.h:13-143`
  - `refs/seppia/src/kernels/head/pruned_unembed.cu:79-144, 207-484, 664-1325`
  - `refs/seppia/tests/l0/kernels_pruned_unembed.cpp:154-358`
- **Mechanism**:
  1. **Offline build at weight load (`build`)**: Mean-centers every `lm_head` row ($w'_r = w_r - \mu$) and fits a 4-plane binary OLS decomposition $w'_r \approx \sum_{p=0}^3 a_{r,p} b_{r,p}$ (`plane01` packed 2-bit per weight, `plane2`, `plane3`) plus exact L2 residual norms $r_2, r_3, r_4$ for each truncation level (`pruned_unembed.cu:207-484`).
  2. **Decode (`argmax`, $M \in [1, 8]$, CUDA-Graph safe)**:
     - `prep_query_kernel`: Decomposes hidden state $h \in \mathbb{R}^D$ into 16 binary bit-planes (`bplanes`) and computes $\|h\|$, $\|\hat{h}\|$, $\|h - \hat{h}\|$, and $\mu \cdot h$.
     - **Pass 1 (`plane01` scan)**: Scans **only 2 bits/weight** across the entire vocabulary using 1-bit binary tensor cores (`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc`, `pruned_unembed.cu:122-144`). Computes top-4 exact seed dots to establish a lower bound $\tau_{\text{raw}}$, then prunes >99% of vocabulary rows via the **provably exact Cauchy-Schwarz upper bound**:
       $$\hat{y}_r + r_k \|\hat{h}\| + \|w'_r\| \|h - \hat{h}\| \ge \tau_{\text{raw}}$$
     - **Passes 2–4 (`plane2` → `plane3` → `verify_finalize_kernel`)**: Refines only surviving rows through higher bit-planes and evaluates exact FP8/BF16 dot products on the tiny survivor set (typically tens of rows out of 248,320).
- **Why It's Huge on GB10 for Qwen4-35B-A3B**:
  - In Q4GB10 Recipe B ([quantization_research.md](docs/quantization_research.md)), FP8 `lm_head [248320, 2048]` reads **509 MB/token — 20.6% of total decode DRAM traffic (~2.0 ms/tok at 255 GB/s)**!
  - Pass 1 of `pruned_unembed` reads only `248320 × 2048 × 2 bits = 127.1 MB` (+ ~10 MB metadata) — **~3.7× less bandwidth (~375 MB/tok saved → ~1.47 ms/tok saved, +15–20% plain decode tok/s)** with **100% bit-exact greedy argmax** (zero perplexity/KL loss, zero draft approximation error!).
  - **Porting Notes for Qwen4 / SM121**:
    - `seppia` currently hardcodes `k_hidden = 2304` (`k_k_tiles = 9`) for Inkling-2-Mini (`pruned_unembed.h:13-21`); Qwen4's `D = 2048` is an exact multiple of 256 (`k_k_tiles = 8`, `k_words_per_plane = 64`), making it even cleaner.
    - **SM121 Verification Required**: Check `cuobjdump -sass` for `mma.sync.aligned.m16n8k256...b1.b1.s32.xor.popc` on `sm_121a`. Even if `b1` MMA is absent or emulated on Blackwell, replacing it with warp `^` + `__popc` on 64 `uint32_t` words per row is still 100% DRAM-bound on GB10's 255 GB/s bus.
    - Extends naturally to exact Top-K (`seed_k = K`) for low-temperature sampling and speculative greedy verification (`M = 1..8`).

---

### 2.2 Zero-Kernel Warp-Ballot & `__match_any_sync` MoE Expert Deduplication ($M = 1..8$)
- **Citations**:
  - `refs/seppia/src/kernels/moe/moe_device.cuh:480-484, 685-701, 746-760, 885-908, 1132-1188, 1205-1361`
  - `refs/seppia/src/kernels/moe/up_120a.cu:55-62`, `refs/seppia/src/kernels/moe/down_120a.cu:62-65`
- **Mechanism**:
  - Hyperflare's speculative MoE deduplication launches a separate `_pack_topk_routes_sorted_kernel` (bitonic sort + run-length grouping + intermediate `unique_experts` / `token_slots` buffers in global memory).
  - For speculative verify widths $M \le 8$ with `top_k = 8` ($M \cdot K \le 64$ total routing slots), `seppia` **eliminates the separate routing/sort kernel and all intermediate buffers completely**:
    1. Each warp loads all $M \cdot K \le 64$ expert IDs directly into two register arrays (`lo`/`hi`) inside `moe_up` and `moe_down`.
    2. `compact_unique_warp0` (`moe_device.cuh:685-701`) and `slot_mask` / `for_each_unique_slot` (`moe_device.cuh:746-760, 885-908`) use `__match_any_sync` + `__ballot_sync` + `__ffsll` to find unique expert IDs and a 64-bit bitmask of all `(token, k)` slots sharing each expert — all in registers in ~20 cycles!
    3. Each unique expert's weight tiles are loaded from DRAM **once** (`mma_m16n8k16_bf16` / NVFP4 block-scaled MMA) and multiplied against all active tokens in that expert's bitmask, scattering SwiGLU outputs (`moe_up`) or accumulating weighted outputs (`moe_down`) directly to each matching slot.
  - Also includes both `moe_down_fused_compact_kernel` (low-M fused) and `moe_down_split_fast_kernel` (single-launch self-clearing `arrived[tile]` atomic reduction, `moe_device.cuh:1205-1361`), already templated for Qwen4's exact `<2048, 512, 256>` geometry (`up_120a.cu:55-62`, `down_120a.cu:62-65`).
- **GB10 Impact**: Saves 40 kernel launches/verify-step + eliminates global-memory routing round-trips across all 40 Qwen4 layers, directly upgrading our Hyperflare speculative MoE deduplication plan.

---

### 2.3 DFlash2 Block-Diffusion + Hybrid Suffix-Tree Speculation & Fused `gemv_topk_kernel`
- **Citations**:
  - `refs/seppia/src/models/common/dflash2.cpp:94-338, 459-578`
  - `refs/seppia/src/models/common/dflash2_kernels.cu:132-574`
  - `refs/seppia/src/models/common/suffix.cpp:18-376`
  - `refs/seppia/src/kernels/dense/gemv.cu:520-673` (`gemv_topk_kernel`)
  - `refs/seppia/src/models/qwen4/qwen4_kernels.cu:712-769` (`hc_contract_to_tap_vec8_kernel`)
- **Mechanism**:
  - **DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, 754 MB)** drafts an entire block of candidate tokens in **a single forward pass** (parallel block diffusion, vs sequential 1-token-at-a-time MTP):
    - Taps selected target layers via `hc_contract_to_tap_vec8_kernel` (contracting Qwen4's 4-stream HC state to a single hidden tap in 128-bit vector loads).
    - Runs lightweight grouped dynamic convolutions + **fused `gemv_topk_kernel`** (`dense/gemv.cu:520-673`) that computes the draft LM head GEMV and performs CTA-level Top-K selection **in registers/SMEM without ever writing the 248K-element logit tensor to DRAM**.
    - Chains block candidates with a tiny low-rank predecessor/successor Markov `selector_walk_kernel` (`dflash2_kernels.cu:460-574`).
    - Achieves **3.60–4.23 accepted tok/verify** on Qwen4 code & math (`README.md:133-134`), more than doubling 1-step MTP's typical ~1.75 tok/verify!
  - **Model-Free `SuffixIndex` + `HybridDFlash2` (`suffix.cpp:18-376`, `dflash2.cpp:459-578`)**:
    - Zero-VRAM, zero-weight CPU suffix-tree drafter: Tier-1 live 3-gram hash table over the current conversation + optional Tier-2 `mmap`'d sorted reverse suffix array corpus.
    - When a strong suffix match occurs (`match_len >= 7` live / `>= 8` corpus), `HybridDFlash2` **bypasses the neural drafter entirely**, giving free 4–8 token drafts on code edits, JSON schemas, diffs, and repetitive tool calls.
- **GB10 Impact**:
  - **Suffix-tree drafting** can be layered onto *any* speculative setup (including our Qwen4 MTP or standalone with zero extra weights!) in <300 LOC for immediate free speedups on code/editing benchmarks.
  - **DFlash2** is an already-trained, drop-in Qwen4-35B-A3B drafter that can push GB10 decode well past the 1-step MTP ceiling once multi-token verification (`M=4..8`) is in place.
  - **Fused `gemv_topk_kernel`** is directly reusable for our MTP draft head / top-K sampling to avoid materializing `248320 × 4B = 993 KB` logits per verify slot.

---

### 2.4 CRITICAL CUDA 13.0–13.1 `L2::cache_hint` PTXAS Bug + `.L2::256B` Streaming Loads + Opaque-Zero PDL Fence
- **Citations**:
  - `refs/seppia/src/kernels/common/l2.cuh:7-15, 46-85`
  - `refs/seppia/src/gpu/cuda/device.cpp:73-78`
  - `refs/seppia/src/kernels/common/pdl.cuh:27-59`
  - `refs/seppia/src/kernels/attn/decode_seal.cuh:415, 487`
- **Critical Toolkit Hazard (Direct Match to Our GB10 Host!)**:
  - Our DGX Spark GB10 runs **CUDA 13.0.3 / `nvcc 13.0.88`** ([hardware_profile.md](docs/hardware_profile.md)).
  - `seppia` discovered that **`ptxas` in CUDA < 13.4 (explicitly including 13.1) can leave `L2::cache_hint` register operands uninitialized on some register fills**, causing silent corruption or faults (`l2.cuh:7`: `// Requires CUDA 13.4+ ptxas (13.1 left cache_hint operands uninitialized on some fills)`).
  - `seppia` gates `createpolicy.fractional.L2::evict_first` strictly to `CUDART_VERSION >= 13040` (`l2.cuh:9-15`, `device.cpp:73-78`) and falls back to:
    ```cpp
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    ```
    (`l2.cuh:76`) — safe on CUDA 13.0.3, avoids L1 thrashing, and requests 256B L2 sector prefetching for sequential weight streams!
  - **Action**: Do **NOT** blindly emit `L2::cache_hint` from our Hyperflare backlog on CUDA 13.0.3 without checking generated SASS for uninitialized policy registers; use `.L1::no_allocate.L2::256B` immediately instead.
- **Compiler-Proof Opaque-Zero PDL Fence (`pdl.cuh:27-59`)**:
  - Plain `asm volatile("griddepcontrol.wait;" ::: "memory")` still allows `ptxas` to sink independent weight `LDG`s *past* `wait` (defeating weight prefetch overlap) or hoist dependent activation loads *above* `wait` (race condition!).
  - `seppia` solves both cleanly:
    1. `pdl_wait_fenced(uint32_t zero_opaque)`: Wraps `griddepcontrol.wait` in a `#pragma unroll 1` loop `for (uint32_t i = 0; i <= zero_opaque; ++i)` with a runtime `0` kernel parameter — `ptxas` cannot sink non-volatile/volatile weight loads across the unknown-trip loop boundary.
    2. `pdl_load_dep_u4` / `pdl_load_dep_i32` / `pdl_load_dep_i64`: `asm volatile` loads with `"memory"` clobber so `ptxas` cannot hoist dependent activation/router/state reads above `pdl_wait_fenced`.
    3. **Early `pdl_launch_dependents()` before state writeback** (`decode_seal.cuh:415, 487`): Triggers dependent downstream kernels *before* writing KV ring/conv state that only the *next* step reads.

---

### 2.5 SealKV 2–4 Bit Trellis-Coded KV Compression + FP8 QSA Indexer Pool + Cody-Waite 1M-Ctx RoPE
- **Citations**:
  - `refs/seppia/docs/sealkv.md:1-81`
  - `refs/seppia/src/kernels/attn/seal_codec.cuh:25-119, 358-362, 500-712`
  - `refs/seppia/src/kernels/attn/gqa_decode.cu:103-495`
  - `refs/seppia/src/kernels/attn/decode_seal.cuh:20-489`
  - `refs/seppia/src/kernels/attn/qsa_indexer.cu:79-175`
- **Three Distinct Attention Innovations**:
  1. **FP8 E4M3 QSA Indexer Key Pool (`qsa_indexer.cu:105-107, 163-174`)**:
     - Qwen4 QSA stores a pooled key vector per block for top-K block selection. Storing this pool in **FP8 E4M3** (instead of BF16/FP16) cuts 1M-context indexer scan bandwidth in **half** (`~671 MB → ~335 MB/tok`), saving >1.3 ms/tok at 1M context on GB10 with negligible selection impact.
  2. **Cody-Waite $2\pi$ RoPE Range Reduction (`qsa_indexer.cu:79-90`)**:
     - Calling CUDA libm `sincosf(pos * inv_freq)` at long context ($10^5$–$10^6$ tokens) triggers Payne-Hanek range reduction, which **spills to local memory**! `seppia` performs an inline Cody-Waite $2\pi$ reduction before `sincosf`, keeping `STACK:0 LOCAL:0` at 1M context.
  3. **SealKV (`arXiv:2612.02036`) Trellis-Coded KV Compression (`seal_codec.cuh`, `decode_seal.cuh`)**:
     - 3-region KV architecture: (a) 128-token rotated BF16 prefix sink; (b) 16-token blocks encoded via CPTC ($L=10$ Viterbi trellis) with 4-bit block-mean subtraction; (c) 256-slot **speculative-rollback-proof BF16 ring** (`W_eff=240, Delta=208`, keeping 10 untouched guard slots so `m=8` verify rollback never corrupts sealed blocks!).
     - Decodes using a **0%-bank-conflict 64 KiB paired LUT in SMEM** (`seal_codec.cuh:94-119` — fits comfortably inside GB10's 100 KiB SMEM/SM!) and **`movmatrix.sync.aligned.m8n8.trans.b16`** (`seal_codec.cuh:358-362`) to transpose V fragments in registers with zero SMEM round-trip.
     - Shrinks 1M-ctx QSA KV cache from 22.1 GB (FP16) / 11.5 GB (FP8) → **~5–6 GB (`seal2`)** with 0 spec violations and 2/2 1M needle recall.

---

### 2.6 CUDA 12.8+ Conditional `SWITCH` Graphs & 1-Round-Ahead Speculative Overlap
- **Citations**:
  - `refs/seppia/src/core/cuda/graph.cpp:78-145`
  - `refs/seppia/src/models/inkling2/spec.cpp:76-150, 297-327`
- **Mechanism**:
  - Uses CUDA 12.8+ `cudaGraphNodeTypeConditional` (`cudaGraphCondTypeSwitch`, with CUDA 13.0 `cudaGraphEdgeData` API compatibility guarded at `graph.cpp:112-136`) to dispatch variable verify widths $M \in \{2, 4, 8\}$ (or tree vs linear verify) **purely on GPU inside a single graph launch** based on draft confidence / suffix match length — avoiding wasted $M=8$ MoE expert weight reads on low-confidence steps without CPU-GPU syncs.
  - **1-Round-Ahead Speculative Overlap (`spec.cpp:300-321`)**: Enqueues the next speculative round (`advance_device(pos, stream)`) asynchronously on the GPU *before* syncing `chain_done_[0].sync()` to read out the previous round's accepted tokens to host — completely hiding host loop and PCIe/unified-memory readout latency behind GPU execution.

---

### 2.7 Pure-CUDA 32-Token Chunkwise WY GDN Prefill (48 KiB SMEM) + 2D Conv1d + Spill-Free PLE Conv
- **Citations**:
  - `refs/seppia/src/kernels/gdn/prefill.cu:15-266`
  - `refs/seppia/src/kernels/gdn/conv1d.cu:103-196`
  - `refs/seppia/src/models/qwen4/qwen4_kernels.cu:576-658`
- **Mechanism**:
  - **Pure-CUDA 32-Token Chunkwise WY GDN Prefill (`gdn/prefill.cu:15-266`)**: Zero CuTe/CUTLASS/Python dependency (unlike Hyperflare's CuTe-DSL 16-tok kernel!). Fits in **48 KiB SMEM** → achieves **2 active CTAs/SM on GB10's 100 KiB SMEM**! Uses symmetric load-balancing for the lower-triangular inverse/WY steps (`pair_rows = {hw, 31-hw}`, `inv_cols = {wid, 31-wid, wid+8, 23-wid}`), eliminating warp tail imbalance.
  - **2D Parallel Conv1d Prefill (`gdn/conv1d.cu:103-196`)**: Parallelizes over `(channels, tokens/32)` instead of serializing along sequence length.
  - **Spill-Free Dilated PLE Conv (`qwen4_kernels.cu:576-658`)**: Holds the 9-element dilated history in **9 explicit scalar registers (`s0..s8`)** shifted by register moves. Direct immediate fix for our `src/qwen4_kernels.cuh:590` which uses an indexed `float hist[12]` array that risks local-memory register spills!

---

### 2.8 W4A8 NVFP4→E4M3 Register-`prmt` MoE Prefill Fallback & Bit-Level Unpack Primitives
- **Citations**:
  - `refs/seppia/src/kernels/moe/moe_device.cuh:128-135, 164-205, 349-359`
  - `refs/seppia/src/kernels/moe/wgemm.cu:435-709`
  - `refs/seppia/src/kernels/common/convert.cuh:58-82`
  - `refs/seppia/src/kernels/common/fp8x.cuh:26-44`
- **Mechanism**:
  - **W4A8 NVFP4→E4M3 Prefill MoE (`wgemm_fp8_kernel`, `wgemm.cu:435-709`)**: If W4A4 NVFP4 prefill activation quantization hurts accuracy on long/adversarial prompts, `seppia` unpacks NVFP4 weights via a single-instruction `prmt.b32` LUT (`e2m1x4_lut_e4m3x4`, `moe_device.cuh:128-135`) directly into FP8 `mma.sync.m16n8k32.f32.e4m3.e4m3.f32` (**246.8 TFLOPS on GB10 — 2× faster than BF16 W4A16!**) with per-K-block rescaling (`accum_scaled_mma`) and `k_expert_loop` L2 expert reuse.
  - **Zero-XU Bit-Level Unpack Primitives**:
    - `e4m3_pos_to_f32` (`fp8x.cuh:26-44`): Pure INT32 shift+add decode for positive E4M3 NVFP4 block scales (zero special-function/HMUL2 contention).
    - `mxfp8_pair_bf16x2` (`convert.cuh:58-70`): Multiplies by `2^120` in BF16x2 to unpack E4M3 pairs without branching.
    - `i8_sm_lo_to_bf16x2` (`convert.cuh:72-82`): Sign-magnitude INT8 → BF16 in a single `fma.rn.bf16x2`.

---

### 2.9 Fused HC + Shared-Gate + Next-RMSNorm, Async 0-VRAM PLE, Radix Sampler & Engineering Hygiene
- **Fused HC Post-Combine + Shared-Expert Gate + Next-Layer Grouped RMSNorm (`refs/seppia/src/models/qwen4/qwen4_kernels.cu:256-338`, `qwen4_forward.cpp:131-142, 709-711, 796-798`)**:
  - Combines the 4-stream HyperConnection residual writeback, shared-expert sigmoid gating, and next sub-block's RMSNorm into **one 128-bit `Bf16x8` vectorized kernel**, eliminating ~80 norm launches and ~80 intermediate DRAM round-trips per decode token.
- **0-VRAM Hugepage-`mmap` PLE + Async Stream Overlap Behind Layer 0 (`refs/seppia/src/models/qwen4/ple.cpp:291-411`, `qwen4_forward.cpp:144-163, 858-978`)**:
  - Maps the ~41 GB PLE table via `mmap` + `MADV_HUGEPAGE`, gathers 16 token rows on CPU with 8-ahead `prefetch_read`, and copies them on a dedicated `ple_copy_stream` **overlapped completely behind Layer 0** (splitting the decode CUDA Graph into `part0` [layer 0] and `part1` [layers 1–39] synchronized by `ple_ready_event`).
  - On GB10's 128 GB unified RAM, keeping PLE in `cudaMalloc` is fast, *but* `seppia`'s split-graph async mmap trick is a zero-latency escape hatch if we ever need to reclaim 41 GB for multi-session KV caches or concurrent models (adds only ~5 µs GPU overhead!).
- **On-GPU Multi-CTA Radix Top-K / Top-P + Gumbel-Max Sampler (`refs/seppia/src/kernels/head/radix.cu:88-664`)**:
  - Zero-sort 4-pass 8-bit radix threshold finder using run-length coalesced SMEM histograms (`radix_run_add`) and 64-bit fixed-point cumulative probability mass for deterministic top-P — keeps the entire sampling loop on GPU with no 248K-logit D2H copy.
- **Pinned cuBLASLt Algo Cache & Heuristic Pinning (`refs/seppia/src/kernels/blas/blas.cpp:145-378`)**:
  - Thread-local `AlgoKey` cache plus explicit tile/stage pinning to avoid cuBLASLt `#0` heuristic regressions (which can drop 20–40% TFLOPS on non-square prefill shapes).
- **Startup, Memory & Regression Discipline**:
  - `cudaDeviceSetLimit(cudaLimitStackSize, 0)` before memory queries (`DESIGN.md:57`): frees ~123 MiB of idle per-thread stack reservation immediately.
  - `--ptxas-options=--warn-on-local-memory-usage` (`CMakeLists.txt:69`) + zero-exemption static `perf_lint` + `[seppia:perf]` fast-path drop counters (`docs/PERF_ENGINEERING.md`).
  - Single-source `nn::Ctx::measure()` scratch arena sizing (`dflash2.cpp:582-656`, `DESIGN.md:51`) replacing ad-hoc `cudaMalloc`s and static `__device__` mailboxes.

---

## 3. Delta Summary: `ds4` / `hyperflare-inference` vs `seppia`

| Subsystem | `ds4` / `hyperflare-inference` (Existing Plan) | `seppia` (New / Superior Contribution) | Winner / Action for Our GB10 Engine |
|---|---|---|---|
| **LM Head (`[248320, 2048]`)** | Dense FP8/NVFP4 TC-GEMV (**509 MB/tok**) | **Exact Bit-Plane Cauchy-Schwarz Pruned Unembed (~127 MB/tok, 0 error)** + fused `gemv_topk_kernel` | **Adopt `seppia`** (huge ~1.47 ms/tok win!) |
| **Speculative MoE Dedup ($M \le 8$)** | Separate `_pack_topk_routes_sorted_kernel` + global buffers | **Zero-kernel warp `__match_any_sync` / `__ballot_sync` dedup inside `moe_up`/`moe_down`** | **Adopt `seppia`** (saves 40 launches + buffers) |
| **Speculative Drafting** | Native 1-layer Qwen4 MTP (~1.75 tok/verify) | **DFlash2 (3.6–4.23 tok/verify on Qwen4)** + **zero-VRAM Suffix-Tree hybrid drafter** + CUDA 12.8+ `SWITCH` graph + 1-round-ahead overlap | **Combine**: Add Suffix-Tree + 1-round overlap to MTP now; add DFlash2 + `SWITCH` graph next |
| **GDN Rollback** | **Hyperflare rank-one linear recovery** (0 extra copies) | Full state snapshot copy (`qwen4_spec.cpp:82-102`) | **Keep Hyperflare** (strictly better) |
| **GDN Prefill** | CuTe-DSL 16-tok chunkwise WY | **Pure-CUDA 32-tok chunkwise WY (48 KiB SMEM, 2 blocks/SM)** + 2D parallel Conv1d | **Adopt `seppia`** (pure C++ CUDA, higher occupancy) |
| **L2 Policy & PDL** | `L2::evict_first` + raw `griddepcontrol.wait` | **CUDA <13.4 `L2::cache_hint` ptxas bug guard** + `.L2::256B` + **opaque-zero `pdl_wait_fenced` + volatile dep loads** | **Adopt `seppia` IMMEDIATELY** (prevents silent CUDA 13.0.3 bug + real PDL overlap) |
| **Long-Context QSA & KV** | FP8 KV + BF16/FP16 indexer pool | **FP8 E4M3 indexer pool (2× less scan)** + **Cody-Waite RoPE (0 spill @ 1M)** + **SealKV 2–4 bit trellis KV** | **Adopt FP8 indexer + Cody-Waite now; SealKV for 512K–1M ctx** |
| **MoE Prefill Precision** | W4A4 NVFP4 (risks accuracy on hard prompts) | **W4A8 NVFP4→E4M3 `prmt` LUT (`m16n8k32`, 247 TFLOPS)** | **Keep as W4A8 accuracy fallback** |
| **Weight Loader** | **Hyperflare `O_DIRECT` + `io_uring`** (zero page-cache bloat on unified RAM) | Multi-threaded `pread` + 2× pinned bounce buffers (`uploader.cpp`) | **Keep Hyperflare** (better for GB10 unified RAM) |
| **HC + Norm + PLE Conv** | Separate kernels; `float hist[12]` in PLE conv | **Fused HC post-combine + shared-gate + next-RMSNorm (`Bf16x8`)**; **9 scalar regs `s0..s8`** in PLE conv | **Adopt `seppia`** |

---

## 4. Prioritized `autoresearch` Optimization Backlog Mapping

### P0 — Immediate Safety Guardrails & Highest-ROI Plain Decode Wins
1. **Guard `L2::cache_hint` on CUDA 13.0.3 & Adopt `.L1::no_allocate.L2::256B` + `pdl_wait_fenced`** (`refs/seppia/src/kernels/common/l2.cuh:7-85`, `pdl.cuh:27-59`)
   - Prevent silent `ptxas` uninitialized-register bugs when landing Hyperflare's streaming loads; add `--ptxas-options=--warn-on-local-memory-usage` (`CMakeLists.txt:69`) and `cudaDeviceSetLimit(cudaLimitStackSize, 0)` (`DESIGN.md:57`) to our build/startup immediately.
2. **Exact Lossless Bit-Plane Cauchy-Schwarz Pruned LM Head for `D = 2048` (`k_k_tiles = 8`)** (`refs/seppia/src/kernels/head/pruned_unembed.{h,cu}`)
   - Cuts `lm_head` DRAM traffic from **509 MB → ~137 MB/tok (~1.47 ms/tok saved, +15–20% plain decode tok/s)** with **0 quality loss**. Verify `b1.b1.xor.popc` SASS on `sm_121a` (use warp `^` + `__popc` fallback if emulated).
3. **Fused HC Post-Combine + Shared-Expert Gate + Next-Layer RMSNorm (`Bf16x8`) + Spill-Free Scalar-Reg PLE Conv** (`refs/seppia/src/models/qwen4/qwen4_kernels.cu:256-338, 576-658`)
   - Eliminates ~80 launches/token + replaces `float hist[12]` local-memory risk in `src/qwen4_kernels.cuh:590`.

### P1 — Speculative Decoding & Prefill Multipliers
4. **Zero-Kernel Warp-Ballot / `__match_any_sync` MoE Expert Deduplication ($M = 1..8$)** (`refs/seppia/src/kernels/moe/moe_device.cuh:685-908, 1132-1361`)
   - Supersedes Hyperflare's separate route-pack sort kernel in our multi-token verify path.
5. **Pure-CUDA 32-Token Chunkwise WY GDN Prefill (48 KiB SMEM) + 2D Parallel Conv1d** (`refs/seppia/src/kernels/gdn/{prefill,conv1d}.cu`)
   - Drop-in pure C++ CUDA prefill upgrade with 2 blocks/SM occupancy on GB10 (no CuTe-DSL toolchain needed).
6. **Zero-VRAM `SuffixIndex` Hybrid Drafter + 1-Round-Ahead Speculative Overlap + Fused `gemv_topk_kernel`** (`refs/seppia/src/models/common/suffix.cpp`, `inkling2/spec.cpp:297-327`, `dense/gemv.cu:520-673`)
   - Immediate free multi-token drafting on code/JSON/tool workloads + hides host loop latency behind GPU execution.
7. **FP8 E4M3 QSA Indexer Pool + Cody-Waite $2\pi$ RoPE** (`refs/seppia/src/kernels/attn/qsa_indexer.cu:79-175`)
   - Halves long-context indexer scan traffic and prevents `sincosf` local-memory spills up to 1M context.

### P2 — High-Ceiling Speculation, Extreme Context & Tuning Polish
8. **DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) + CUDA 12.8+ Conditional `SWITCH` Graph** (`refs/seppia/src/models/common/dflash2*.{cpp,cu}`, `core/cuda/graph.cpp:78-145`)
   - Pushes speculative acceptance to **3.6–4.2+ tok/verify** on Qwen4 code/math with dynamic GPU-side verify width $M \in \{2, 4, 8\}$.
9. **SealKV 2–4 Bit Trellis KV Compression** (`refs/seppia/src/kernels/attn/{seal_codec.cuh,decode_seal.cuh}`)
   - Unlocks 1M+ context in ~5–6 GB KV with rollback-safe ring and 0 speculative violations (64 KiB paired LUT fits inside GB10's 100 KiB SMEM).
10. **W4A8 NVFP4→E4M3 `prmt` MoE Prefill Fallback, On-GPU Radix Top-K/Top-P Sampler & Pinned cuBLASLt Algo Cache** (`refs/seppia/src/kernels/{moe/wgemm.cu,head/radix.cu,blas/blas.cpp}`)
    - Accuracy-safe 247 TFLOPS prefill fallback, zero-D2H stochastic sampling, and consistent prefill cuBLASLt tile selection.
11. *(Optional Memory Mode)* **0-VRAM Hugepage-`mmap` Async PLE Stream** (`refs/seppia/src/models/qwen4/ple.cpp:291-411`) — available if we ever want to reclaim 41 GB unified RAM for massive multi-session KV caches.
