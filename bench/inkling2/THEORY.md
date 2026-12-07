# Theoretical Rooflines & Performance Ceilings: `thinkingmachines/Inkling-2-Mini` on NVIDIA DGX Spark (GB10)

> **Host**: NVIDIA DGX Spark (`spark-2b4e`, GB10, `sm_121a`, 48 SMs, 24 MiB L2, 119.63 GiB LPDDR5X-8533)
> **Hardware Anchor**: [`docs/hardware_profile.md`](../../docs/hardware_profile.md) (`BW_read = 254.92 GB/s`, `BW_rw = 223.23 GB/s`, `Practical = 230.0 GB/s`, `NVFP4 = 368.6 TF`, `FP8 = 212.3 TF`, `BF16 = 110.4 TF`, `CUDA Graph = 0.53 µs/node`, `mmap/managed cliff = 165 GB/s`).
> **Units**: SI decimal GB (`1e9 B`) and MB (`1e6 B`) unless explicitly labeled GiB (`2^30 B`).

---

## 1. Exact Resident & Active Per-Token Byte Accounting (Native Shipped Checkpoint)

Verified directly from `models/Inkling-2-Mini/model-00001-of-00001.safetensors` (`18.885 GB` text LLM; `0.637 GB` vision excluded for text-only Phase 0–1) and `mtp.safetensors` (`0.636 GB` DSpark drafter):

| Component | Precision (Shipped) | Physical Layers | Logical Visits / Token | Resident Bytes | Active Read / `c1` Token | Share of `c1` |
|---|---|---:|---:|---:|---:|---:|
| Dense Attention (`wq,wk,wv,wr,gate,wo,sink`) | **BF16** | 24 | 48 | `1,290.83 MB` | **`2,581.66 MB`** | **47.00%** |
| Routed Experts `L0..19` (`8 / 128` active) | **NVFP4** (`blk-16 UE4M3`) | 20 | 44 | `11,466.20 MB` | **`1,576.60 MB`** | **28.70%** |
| Unembed LM Head (`200058 × 2304` unpadded) | **BF16** | 1 | 1 | `921.87 MB` | **`921.87 MB`** | **16.78%** |
| Routed Experts `L20..23` (`8 / 128` active) | **MXFP8** (`blk-32 UE8M0`) | 4 | 4 | `4,204.27 MB` | **`262.77 MB`** | **4.78%** |
| Loop Message Controllers (`L6..17`, pass 1 & 2) | **BF16** | 12 | 24 | `56.62 MB` | **`113.25 MB`** | **2.06%** |
| MoE Router (`128 × 2304` + bias) | **BF16+F32** | 24 | 48 | `14.17 MB` | **`28.34 MB`** | **0.52%** |
| Norms, `sconv`, `attn_res`, `rel_proj` | **BF16+F32** | 24 | 48 | `4.64 MB` | **`8.30 MB`** | **0.15%** |
| Token Embedding (`201024 × 2304`, 1-row gather) | **BF16** | 1 | 1 | `926.32 MB` | `0.005 MB` | `0.00%` |
| **LLM Weight Subtotal** | **Native Mixed** | **24** | **48** | **`18.885 GB`** | **`5.4928 GB`** | **100.0%** |
| `sconv` Causal State (48L × 6656 ch × 3 × FP32) | **FP32** | — | 48 | `3.83 MB / slot` | **`7.67 MB`** (R+W) | — |
| DSpark RNN Speculator (`mtp.safetensors`) | **BF16** | 3 + RNN | 1 / block | `635.80 MB` | `532.87 MB` (excl. `w1` gather) | — |

> **First-Principles Discovery #1 (Dense BF16 Dominance)**: Unlike Qwen4 (where experts dominated), in Inkling-2-Mini's native checkpoint **63.8% (`3.504 GB`) of `c1` decode traffic is BF16 dense attention + BF16 LM head**, while all 48 logical MoE layers combined are only **33.5% (`1.839 GB`)**!

---

## 2. Axis 1: Single-Stream (`c1`) Decode & Speculative Ceilings (Short Context)

Using GB10 Split-BW (`254.92 GB/s` read + `223.23 GB/s` R/W) and `T_graph ≈ 0.30 ms` (~560 fused CUDA Graph nodes across 48 logical layers):

### 2.1 Raw `c1` Decode (No Speculation)

| Recipe (Load-Time Weight Mode) | Active Read `W` | Split-BW Roof | **Split-BW + Graph** | **Practical (`230 GB/s + G`)** | ATS/`mmap` Cliff (`165 GB/s`) |
|---|---:|---:|---:|---:|---:|
| **Native** (BF16 dense/LM + NVFP4/MXFP8 MoE) | `5.493 GB` | `46.34 tok/s` | **`45.70 tok/s`** (`21.88 ms`) | **`41.30 tok/s`** | `29.97 tok/s` |
| **FP8-Dense** (on-load FP8 attn + FP8 LM) | `3.741 GB` | `67.98 tok/s` | **`66.62 tok/s`** (`15.01 ms`) | **`60.25 tok/s`** | `43.92 tok/s` |
| **NVFP4-Attn + FP8-LM** (on-load) | `3.176 GB` | `80.04 tok/s` | **`78.16 tok/s`** (`12.79 ms`) | **`70.71 tok/s`** | `51.70 tok/s` |
| **All-NVFP4** (on-load attn + LM, MX8 L20–23 kept) | `2.975 GB` | `85.45 tok/s` | **`83.31 tok/s`** (`12.00 ms`) | **`75.38 tok/s`** | `55.16 tok/s` |

*(Phase 0B baseline targets **Native** for exact `KL < 0.0005` HF parity; Phase 1+ unlocks optional on-load FP8/NVFP4 dense recipes gated by `KL ≤ 0.005 / 0.010` against the immutable Native HF oracle!)*

### 2.2 DSpark RNN Speculative Decoding (`block_size = 8`, `mtp.safetensors`)

Verifying $M \in \{4, 6, 8\}$ tokens in parallel reads dense attention & LM head **ONCE** (GB10 GEMM latency is flat up to `M=64`), while unique MoE experts scale as $u_M = 1 - (120/128)^M$ (`22.8%`, `32.1%`, `40.3%` for `M = 4, 6, 8`).
**Critical GB10 DSpark insight**: Running the full BF16 `200058×2304` LM head (`922 MB`) serially `M-1` times inside the RNN head would cost `6.45 GB` (`25 ms`!) per cycle. Using a **100% lossless 32K pruned NVFP4 draft head** (`42.5 MB/step`) + FP8 3-layer drafter (`266 MB`) slashes draft cycle cost to `~2.2 ms` total:

| Mode | Verify `M` | `u_M` | Cycle Time (`Native` / `FP8-Dense`) | At `a = 0.65 M` (General) | At `a = 0.85 M` (Code / Tool JSON) |
|---|---:|---:|---:|---:|---:|
| DSpark `M=4` | 4 | 22.8% | `42.7 ms` / `35.8 ms` | `60.9` / `72.6 tok/s` | `79.6` / `95.0 tok/s` |
| DSpark `M=6` | 6 | 32.1% | `53.8 ms` / `46.9 ms` | `72.5` / `83.1 tok/s` | `94.8` / `108.7 tok/s` |
| **DSpark `M=8`** | **8** | **40.3%** | **`63.6 ms` / `56.8 ms`** | **`81.7` / `91.6 tok/s`** | **`106.9` / `119.7 tok/s`** |

*(Adding `SuffixIndex` n-gram zero-VRAM drafting boosts repetitive tool/code traces even higher with zero draft-model traffic!)*

---

## 3. Axis 2: Context-Length Scaling (`8K / 32K / 128K / 1M`)

Inkling-2-Mini's hybrid 5:1 sliding/full schedule makes long-context scaling dramatically cheaper than pure full-attention models:
- **40 Sliding-Window Logical Layers (`W = 1024`)**: KV traffic **caps permanently at `T = 1024`**:
  - BF16 KV: `40 × 1024 × 8 × 128 × 2 × 2 B = 167.77 MB` max (`83.89 MB` FP8 KV, `47.19 MB` NVFP4 KV).
- **8 Full-Attention Logical Layers (`L5, L11×3, L17×3, L23`)**:
  - `32,768 B/tok` (BF16), `16,512 B/tok` (FP8 + scale), `9,216 B/tok` (NVFP4 + UE4M3 scale).

| Context `T` | Resident KV (`BF16` / `FP8` / `NVFP4`) | KV Read / tok (`BF16` / `FP8` / `NVFP4`) | Native `c1` Roof (`BF16` / `FP8` / `NVFP4` KV) |
|---|---:|---:|---:|
| **8K** | `0.44` / `0.22` / `0.12 GB` | `0.44` / `0.22` / `0.12 GB` | `42.4` / `44.0` / `44.7 tok/s` |
| **32K** | `1.24` / `0.62` / `0.35 GB` | `1.24` / `0.62` / `0.35 GB` | `37.4` / `41.1` / `43.0 tok/s` |
| **128K** | `4.46` / `2.25` / `1.26 GB` | `4.46` / `2.25` / `1.26 GB` | `25.4` / `32.7` / `37.3 tok/s` |
| **256K** | `8.76` / `4.41` / `2.47 GB` | `8.76` / `4.41` / `2.47 GB` | `17.8` / `25.5` / `31.7 tok/s` |
| **1M** | `34.53` / `17.40` / **`9.71 GB`** | `34.53` / `17.40` / `9.71 GB` | `6.4` / `11.1` / **`16.7 tok/s`** |

---

## 4. Axis 3: Concurrent Serving (`c4 / c8 / c16 / c32`) & The 3-Wave Cross-Pass Loop Pipeline

### 4.1 Standard Synchronous Batching (Reads `L6..17` 3× per Step)

At batch size `B`, dense weights (`2.58 + 0.92 GB`) are shared across all `B` slots while MoE experts scale as $u_B = 1 - (120/128)^B$. However, because physical layers `L6..17` exceed L2 (`6.88 GB >> 24 MiB`), running all `B` slots synchronously through Pass 0 → Pass 1 → Pass 2 reads `L6..17` weights **3 times from LPDDR5X**:

| Concurrency `B` | `u_B` | Synchronous Native Bytes / Step | Sync Roof (`agg` / `per-user`) | **3-Wave Cross-Pass Pipeline Bytes** | **3-Wave Pipeline Roof (`Native`)** | **3-Wave + FP8-Dense Roof** |
|---:|---:|---:|---:|---:|---:|---:|
| **c4** | 22.8% | `10.35 GB` | `97.5 tok/s` (`24.4/u`) | `~8.0 GB` | `~126 tok/s` (`31.5/u`) | `~155 tok/s` |
| **c8** | 40.3% | `15.52 GB` | `130.2 tok/s` (`16.3/u`) | `~10.5 GB` | `~191 tok/s` (`23.9/u`) | `~228 tok/s` |
| **c16** | 64.4% | `22.60 GB` | `178.7 tok/s` (`11.2/u`) | **`~13.8 GB`** | **`~291 tok/s`** (`18.2/u`) | **`~335 tok/s`** |
| **c32** | 87.3% | `29.35 GB` | `274.6 tok/s` (`8.6/u`) | **`~16.7 GB`** | **`~474 tok/s`** (`14.8/u`) | **`~535 tok/s`** |

> **First-Principles Discovery #2 (Bespoke Looped-Transformer 3-Wave Cross-Pass Pipeline)**:
> Different concurrent requests are 100% independent! By partitioning `B` active decode slots into 3 staggered waves `(G0 @ Pass 2, G1 @ Pass 1, G2 @ Pass 0)` and fusing their physical-layer `L6..17` GEMMs & MoE expert dispatches into a **single pass over physical weights `L6..17`**, we eliminate **~2/3 of the `L6..17` weight DRAM reads** — lifting `c16` from `179 → ~291–335 tok/s` and `c32` from `275 → ~474–535 tok/s` with **zero accuracy loss**!

---

## 5. Prefill Compute & MoE Bandwidth Rooflines

- **Active linear FLOPs per prefill token** (48 logical layers, excl. LM head): **`8.833 GFLOPs/tok`**:
  - BF16 (attention + router + controllers): `2.718 GFLOPs/tok` → `24.6 µs/tok` @ `110.4 TF`
  - NVFP4 (44 logical MoE layers): `5.606 GFLOPs/tok` → `15.2 µs/tok` @ `368.6 TF`
  - MXFP8 (4 logical MoE layers): `0.510 GFLOPs/tok` → `2.4 µs/tok` @ `212.3 TF`
  - **Short-context compute-only peak**: **`23,681 tok/s`** (practical 50%-util target: **`~11.8K tok/s`**).
- **MoE bandwidth amortization floor**: Reading all 128 experts across 48 logical layers = `25.22 GB` NVFP4 (`44 × 573 MB`) + `4.20 GB` MXFP8 = `29.42 GB` (`115.4 ms` @ `255 GB/s`):
  - Chunk `C = 512`: bandwidth-capped at **`~4,400 tok/s`**
  - Chunk `C = 1024`: **`~8,800 tok/s`**
  - Chunk `C = 2048`: **`~14,000+ tok/s`** (compute-bound transition!).
  - **Key implication**: Use `C = 1024..2048` prefill chunks with native SM121 `OMMA.SF.16864` (NVFP4) / `QMMA.SF.16832` (MXFP8) / `cuBLASLt` Tensor-Core GEMMs!
