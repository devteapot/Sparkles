# Theoretical Rooflines & Performance Ceilings: `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10)

> **Host**: NVIDIA DGX Spark (`spark-2b4e`, GB10, `sm_121a`, CUDA 13.0.3, cuBLASLt 13.1.1.3)
> **Model**: `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, 40 trunk layers = 30 GDN + 10 QSA, 256 routed experts top-8 + 1 shared, 4-stream Hyper-Connections, Layer-1 PLE n-gram table, 1-layer built-in MTP, 1M native context)
> **Units**: SI decimal GB (`1e9 B`) and MB (`1e6 B`) unless explicitly labeled GiB (`2^30 B`).
> **Authority**: Empirically anchored to [`docs/hardware_profile.md`](../docs/hardware_profile.md) and exact tensor byte accounting in [`docs/quantization_research.md`](../docs/quantization_research.md).

---

## 1. Measured NVIDIA GB10 Hardware Rooflines (Ground Truth)

Do not use datasheet peak numbers (e.g., 1 PFLOP sparse FP4 or 273.06 GB/s LPDDR5X) as practical ceilings. All ceilings below use the empirically measured GB10 rooflines from [`bench/hw/`](hw/):

| Hardware Metric | Measured Value | Notes / Microbenchmark Source |
|---|---:|---|
| **`cudaMalloc` Streaming Read (`ld.global.cs`)** | **254.92 GB/s** (`255 GB/s`) | 512 MiB (>21× L2), 93.4% of 273.06 GB/s LPDDR5X-8533 peak (`cudaMallocAsync`: `258.86 GB/s`) |
| **Streaming D2D Copy (R+W traffic)** | **223.23 GB/s** (`223 GB/s`) | 256→256 MiB (`cudaMemcpy` D2D: `242.16 GB/s`; pure streaming write: `194.65 GB/s`) |
| **Realistic Decode GEMV Kernel Target** | **230.0 GB/s** | ~90% of `cudaMalloc` read roof (cuBLASLt cold-L2 NVFP4 `1×4096×4096`: `222.8 GB/s`, `1×14336×4096`: `249.1 GB/s`) |
| **ATS / `mmap` / `cudaMallocManaged` Read Cliff** | **162–170 GB/s** | **~35% slower** even with `MADV_HUGEPAGE` + `cudaHostRegister` + `Prefetch`. Hot weights MUST use `cudaMalloc`! |
| **L2 Cache Capacity / Bandwidth** | **24.0 MiB / 2,250 GB/s** | 18 MiB persisting window max; 8.8× DRAM bandwidth |
| **NVFP4 GEMM (`cuBLASLt` 4096³, FP32 accum)** | **368.57 TFLOPS** | Raw PTX `OMMA.SF.16864` dense peak: `491.82 TFLOPS`; sustained 20 s: `365.4 TFLOPS` @ 81 W / 67 °C |
| **FP8 E4M3 GEMM (`cuBLASLt` 4096³, FP32 accum)** | **212.34 TFLOPS** | Raw PTX `QMMA.16832` dense peak: `246.84 TFLOPS` |
| **BF16 GEMM (`cuBLASLt` warm 1024×4096², FP32 accum)** | **110.39 TFLOPS** | 4096³: `95.87 TFLOPS`; raw PTX `HMMA.16816` peak: `124.34 TFLOPS` |
| **CUDA Graph Node Replay Overhead** | **0.53 µs / node** | 400 `48×256` nodes = `211.7 µs` (`0.212 ms`), vs `2.02 µs/kernel` (`0.81 ms`) eager stream |
| **Host–Device Sync (`cudaStreamSynchronize`)** | **4.80 µs** | Mapped host-flag spin-wait: `4.51 µs`; 4-byte token D2H readback: `6.70 µs` |
| **Unified System Memory Capacity** | **119.63 GiB (`128.45 GB`)** | Keep ≥8 GB OS + ≥4 GB runtime/workspace headroom (`~116 GB` hard cap) |
| **Compute-to-Bandwidth Ridge Point** | **~400–430 FLOPs/byte** | Batch/verify latency flat from `M=1` to `M=64` (`0.0424 ms → 0.0408 ms` NVFP4 `M×4096×4096`) |

---

## 2. Exact `Qwen/Qwen4-35B-A3B` Parameter & Quantization Accounting

Verified to the exact single parameter against `model.safetensors.index.json` (1,466 tensors; `56,823,261,808` BF16 + `35` I64 = `56,823,261,843` total parameters):

### 2.1 Trunk Parameter Breakdown (`35,037,607,040` total / `3,323,425,920` active per decode token)

| Tensor Family | Symbol | Total Params | Active / Decode Token | Share of Active | Recipe C | Recipe B (Primary) | Recipe A (Max Speed) |
|---|---:|---:|---:|---:|---|---|---|
| Routed MoE Experts (`40×256×3×512×2048`) | `R` | 32,212,254,720 | 1,006,632,960 (`8/256`) | 30.29% | **NVFP4** | **NVFP4** | **NVFP4** |
| GDN Large Linears (`30×(qkv,z,out)`) | `G` | 1,006,632,960 | 1,006,632,960 | 30.29% | **FP8** | **NVFP4** | **NVFP4** |
| Untied LM Head (`248320×2048`) | `L` | 508,559,360 | 508,559,360 | 15.30% | **FP8** | **FP8** | **NVFP4** |
| HC `down` + `up` (`81×2×256×8192`) | `H` | 339,738,624 | 339,738,624 | 10.22% | **FP8** | **FP8** | **NVFP4** |
| QSA Large Linears (`10×(q,k,v,o)`) | `Q` | 272,629,760 | 272,629,760 | 8.20% | **FP8** | **NVFP4** | **NVFP4** |
| MoE Shared Experts (`40×3×512×2048`) | `S` | 125,829,120 | 125,829,120 | 3.79% | **FP8** | **NVFP4** | **NVFP4** |
| Trunk Controls (`PLE dense`, `idx_qk`, `router`, `GDN a/b/conv`, `HC inj/norm`, `shared_gate`) | `C` | 63,403,136 | 63,403,136 | 1.91% | **BF16** | **BF16** | **BF16** |
| Token Embedding (`248320×2048`) | `E` | 508,559,360 | 1-row gather (`4,096 B`) | — | **BF16** | **BF16** | **BF16** |
| **Trunk Subtotal** | | **35,037,607,040** | **3,323,425,920** | **100.0%** | | | |

Non-trunk components:
- **PLE N-gram Table** (`160,003,584 × 128` BF16): `20,480,458,752` params = **`40,960,917,504 B` (`40.961 GB`)** resident; only **16 rows (`4,096 B`)** gathered per decode token. Hash metadata: `35` I64 (`280 B`).
- **Built-in MTP Layer** (1 full-attn QSA + MoE + HC + `fc_embedding`/`fc_hidden`): `858,624,768` params (`805,306,368` NVFP4 experts + `51,380,224` FP8 dense + `1,938,176` BF16 controls) = **`508,419,584 B` (`0.508 GB`)** resident, **`69,587,552 B` (`69.59 MB`)** active per draft step (excluding shared LM head).
- **Vision Encoder** (`model.visual.*`, 27L ViT): `446,571,248` BF16 params (`893.14 MB`, omitted for text-only inference).

### 2.2 Storage Format Byte Factors & Fixed State Traffic

- **NVFP4 (`Q4GB10_DTYPE_NVFP4`)**: `0.5625 B/weight` (`0.5 B` adjacent E2M1 nibbles + `1/16 B` swizzled `128×4` UE4M3 block-16 scales) + `4 B` FP32 global scale per matrix (`30,720` routed expert matrices, `90` GDN, `40` QSA, `162` HC, `120` shared, `1` LM head).
- **Row-scaled FP8 (`Q4GB10_DTYPE_FP8_ROW`)**: `1.0 B/weight` + `4 B` FP32 multiplier per output row (`G`: 430,080 rows; `Q`: 112,640; `H`: 684,288; `S`: 122,880; `L`: 248,320; `32K draft head`: 32,768 rows = `67,239,936 B` in FP8 vs `37,748,740 B` in NVFP4).
- **FP32 Recurrent State & Conv History (per stream, fixed)**:
  - GDN state (`30 × 32 × 128 × 128 × 4 B`): `62,914,560 B`
  - GDN conv1d history (`30 × 3 × 8192 × 4 B`): `2,949,120 B`
  - PLE dilated conv1d history (`9 × 8192 × 4 B`): `294,912 B`
  - Total live state: **`66,158,592 B` (`66.16 MB`)** → compulsory read + write per decode step = **`132,317,184 B` (`132.32 MB`)**.
- **Lookup traffic (embedding + 16 PLE rows)**: **`8,192 B`**.

### 2.3 Exact Resident & Per-Token Compulsory Bytes (Recipes C, B, A, BF16)

| Quantity (exact bytes / GB) | BF16 Ref | Recipe C (Safe Baseline) | Recipe B (Primary) | Recipe A (Max Speed) |
|---|---:|---:|---:|---:|
| Resident trunk weights + scales (incl. BF16 `E`) | `70.075 GB` | `21.523 GB` (`21,523,223,808 B`) | `20.906 GB` (`20,905,834,728 B`) | `20.531 GB` (`20,530,974,580 B`) |
| Resident text + BF16 PLE + MTP (+ hash meta) | `111.545 GB`* | **`62.993 GB`** (`62,992,561,176 B`) | **`62.375 GB`** (`62,375,172,096 B`) | **`62.000 GB`** (`62,000,311,948 B`) |
| Active trunk weights + scales / target step (`W_act`) | `6.6469 GB` | **`2.9528 GB`** (`2,952,823,808 B`) | **`2.3354 GB`** (`2,335,434,728 B`) | **`1.9606 GB`** (`1,960,574,580 B`) |
| FP32 recurrent state + conv R+W (`S_rw`) | `0.1323 GB` | `0.1323 GB` (`132,317,184 B`) | `0.1323 GB` (`132,317,184 B`) | `0.1323 GB` (`132,317,184 B`) |
| **Total baseline bytes / step (`B_base = W_act + S_rw + 8 KB`)** | **`6.7792 GB`** | **`3.0851 GB`** (`3,085,149,184 B`) | **`2.4678 GB`** (`2,467,760,104 B`) | **`2.0929 GB`** (`2,092,899,956 B`) |

*\*BF16 text + PLE + BF16 MTP (`1.717 GB`) is `112.75 GB` (with FP8/NVFP4 MTP: `111.55 GB`), leaving almost zero headroom on 119.6 GiB unified RAM without streaming PLE.*

---

## 3. Single-User (`c1`) Decode Ceilings — No MTP (Short Context)

Refined split-bandwidth hardware ceiling separates read-only weight streaming (`BW_read = 254.92 GB/s`) from read-modify-write recurrent state traffic (`BW_rw = 223.23 GB/s`), and adds the measured 400-node CUDA Graph replay floor (`T_graph = 400 × 0.53 µs = 0.212 ms`):

$$T_{\text{split}} = \frac{W_{\text{act}} + 8192}{254.92\text{ GB/s}} + \frac{S_{\text{rw}}}{223.23\text{ GB/s}}, \qquad T_{\text{practical}} = \frac{B_{\text{base}}}{230.0\text{ GB/s}} + 0.212\text{ ms}$$

| Recipe | `B_base` | Hardware Roof (`255 GB/s` pure) | **Split-BW Roof (`255 R` + `223 R/W`)** | **Split-BW + Graph (`+0.212 ms`)** | **Practical Target (`230 GB/s + Graph`)** | LPDDR5X Spec (`273.1 GB/s`) | ATS/`mmap` Penalty (`165 GB/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16 Ref** | `6.779 GB` | `37.60 tok/s` | `37.50 tok/s` | `37.20 tok/s` | `33.69 tok/s` | `40.28 tok/s` | `24.34 tok/s` |
| **Recipe C** | `3.085 GB` | `82.63 tok/s` | **`82.13 tok/s`** | **`80.72 tok/s`** | **`73.39 tok/s`** | `88.51 tok/s` | `53.48 tok/s` |
| **Recipe B** | `2.468 GB` | `103.30 tok/s` | **`102.52 tok/s`** | **`100.34 tok/s`** | **`91.40 tok/s`** | `110.65 tok/s` | `66.86 tok/s` |
| **Recipe A** | `2.093 GB` | `121.80 tok/s` | **`120.72 tok/s`** | **`117.71 tok/s`** | **`107.39 tok/s`** | `130.47 tok/s` | `78.84 tok/s` |

> **Key Roofline Insight:** Moving dense GDN/QSA/Shared projections from FP8 (Recipe C) to NVFP4 (Recipe B) lifts the split-BW decode ceiling by **+24.8%** (`82.1 → 102.5 tok/s`) while keeping LM head & HC mixers in FP8. Keeping hot weights in `cudaMalloc` instead of `mmap`/managed saves **+35.7 tok/s** on Recipe B alone!

---

## 4. Context-Length Scaling Ceilings (Short, 32K, 128K, 1M — No MTP)

Because QSA caps sparse attention at `indexer_budget = 2048` tokens across 10 full-attention layers, **KV read traffic saturates at `T = 2048`**, while **FP16 indexer block-key scans grow linearly with `T`**:
- **QSA KV read**: `min(T, 2048) × 20,480 B` (FP16 KV → max **`41.94 MB/tok`**) or `min(T, 2048) × 10,320 B` (FP8 KV + FP16 per-head scale → max **`21.14 MB/tok`**).
- **QSA Indexer block-key scan**: `floor(T / 4) × 10 × 128 × 2 B = floor(T / 4) × 2,560 B` (`20.97 MB` @ 32K, `83.89 MB` @ 128K, **`671.09 MB`** @ 1M).
- **Resident KV + Indexer pool (10 trunk QSA layers)**: `21,120 B/tok` (FP16 KV → `0.69 GB` @ 32K, `2.77 GB` @ 128K, `22.15 GB` @ 1M) or `10,960 B/tok` (FP8 KV + scale → `0.36 GB` @ 32K, `1.44 GB` @ 128K, `11.49 GB` @ 1M). Add +10% if MTP retains full context.

### 4.1 Decode Throughput vs. Context Length (`Split-BW 255R/223RW` | `Practical 230 GB/s`)

| Context `T` | KV Mode | Context Read / tok | Recipe C (tok/s) | **Recipe B (tok/s)** | Recipe A (tok/s) |
|---|---|---:|---:|---:|---:|
| **Short (`512`)** | FP16 KV | `10.81 MB` | `81.84` \| `74.29` | **`102.08` \| `92.80`** | `120.10` \| `109.33` |
| **32K (`32,768`)** | FP16 KV | `62.91 MB` | `80.50` \| `73.06` | **`99.99` \| `90.88`** | `117.23` \| `106.69` |
| **128K (`131,072`)** | FP16 KV | `125.83 MB` | `78.93` \| `71.63` | **`97.58` \| `88.68`** | `113.93` \| `103.66` |
| **1M (`1,048,576`)** | FP16 KV | `713.03 MB` | `66.79` \| `60.56` | **`79.67` \| `72.31`** | `90.25` \| `81.97` |
| **Short (`512`)** | FP8 KV | `5.61 MB` | `81.98` \| `74.42` | **`102.29` \| `92.99`** | `120.40` \| `109.60` |
| **32K (`32,768`)** | FP8 KV | `42.11 MB` | `81.03` \| `73.55` | **`100.81` \| `91.64`** | `118.36` \| `107.73` |
| **128K (`131,072`)** | FP8 KV | `105.02 MB` | `79.44` \| `72.10` | **`98.37` \| `89.40`** | `115.00` \| `104.64` |
| **1M (`1,048,576`)** | FP8 KV | `692.22 MB` | `67.15` \| `60.89` | **`80.19` \| `72.79`** | `90.92` \| `82.58` |

*(At 1M context, 94% of context traffic is the protected FP16 indexer scan `671 MB/tok`; FP8 KV primarily buys 10.65 GB of unified-RAM capacity for concurrency rather than decode speed.)*

---

## 5. Speculative Decoding (MTP `k = 1..3`) Ceilings with 32K Pruned Draft Head

Let $m = k + 1$ verify tokens, expected routed-expert union fraction $u_m = 1 - (31/32)^m$ (`6.152%`, `9.085%`, `11.926%` for `k=1,2,3`), dense + LM head + control bytes $D = W_{\text{act}} - R_{\text{act}}$, and illustrative expected emitted tokens per cycle $a \in \{1.75, 2.30, 2.80\}$ (including the bonus target token). Pruning the draft LM head to the top 32,768 tokens is **100% lossless** (target verifies against full 248,320 vocab) and cuts draft head bytes from `509.55 MB → 67.24 MB` (FP8) or `286.06 MB → 37.75 MB` (NVFP4).

$$B_{\text{reads}}(k) = D + R_{\text{res}} \cdot u_m + m \cdot 8192 + k \cdot (69{,}587{,}552 + 4096 + B_{\text{draft\_head}})$$
$$T_{\text{cycle}}(k) = \frac{B_{\text{reads}}(k)}{254.92\text{ GB/s}} + \frac{132{,}317{,}184}{223.23\text{ GB/s}} + T_{\text{graph}}(k), \qquad \text{tok/s} = \frac{a}{T_{\text{cycle}}(k)}$$

### 5.1 Short-Context MTP Ceilings (`k = 1, 2, 3`, Ideal Expert/Weight Reuse)

| Recipe | Draft Depth `k` (Assumed `a`) | Draft Head | Cycle Bytes | Bytes / Emitted Tok | **Split-BW Roof (`255R/223RW`)** | **Split-BW + Graph** | **Practical (`230 GB/s`)** | Break-Even `a` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Recipe C** | `k=1` (`a=1.75`) | Full 248K | `4.213 GB` | `2.407 GB` | `105.42 tok/s` | `103.96 tok/s` | `95.54 tok/s` | `1.37` |
| **Recipe C** | `k=1` (`a=1.75`) | **32K Pruned** | `3.771 GB` | `2.155 GB` | **`117.73 tok/s`** | **`115.91 tok/s`** | **`106.75 tok/s`** | `1.22` |
| **Recipe C** | `k=2` (`a=2.30`) | **32K Pruned** | `4.439 GB` | `1.930 GB` | **`131.53 tok/s`** | **`129.65 tok/s`** | **`119.18 tok/s`** | `1.44` |
| **Recipe C** | `k=3` (`a=2.80`) | **32K Pruned** | `5.090 GB` | `1.818 GB` | **`139.70 tok/s`** | **`137.81 tok/s`** | **`126.51 tok/s`** | `1.65` |
| **Recipe B** | `k=1` (`a=1.75`) | Full 248K | `3.595 GB` | `2.055 GB` | `123.43 tok/s` | `121.43 tok/s` | `111.95 tok/s` | `1.46` |
| **Recipe B** | `k=1` (`a=1.75`) | **32K Pruned** | `3.153 GB` | `1.802 GB` | **`140.64 tok/s`** | **`138.06 tok/s`** | **`127.65 tok/s`** | `1.28` |
| **Recipe B** | `k=2` (`a=2.30`) | **32K Pruned** | `3.821 GB` | `1.661 GB` | **`152.68 tok/s`** | **`150.14 tok/s`** | **`138.43 tok/s`** | `1.55` |
| **Recipe B** | `k=3` (`a=2.80`) | **32K Pruned** | `4.473 GB` | `1.598 GB` | **`158.91 tok/s`** | **`156.46 tok/s`** | **`143.97 tok/s`** | `1.81` |
| **Recipe A** | `k=1` (`a=1.75`) | Full 248K | `2.997 GB` | `1.713 GB` | `147.92 tok/s` | `145.06 tok/s` | `134.30 tok/s` | `1.43` |
| **Recipe A** | `k=1` (`a=1.75`) | **32K Pruned** | `2.749 GB` | `1.571 GB` | **`161.19 tok/s`** | **`157.80 tok/s`** | **`146.43 tok/s`** | `1.31` |
| **Recipe A** | `k=2` (`a=2.30`) | **32K Pruned** | `3.388 GB` | `1.473 GB` | **`172.13 tok/s`** | **`168.91 tok/s`** | **`156.16 tok/s`** | `1.62` |
| **Recipe A** | `k=3` (`a=2.80`) | **32K Pruned** | `4.010 GB` | `1.432 GB` | **`177.18 tok/s`** | **`174.15 tok/s`** | **`160.61 tok/s`** | `1.92` |

> **Critical Implementation Constraint:** Realizing the `MTP` ceiling requires **(a)** deduplicating shared experts across the `k+1` verify tokens, **(b)** batched multi-token GEMV/small-GEMM (`M=k+1`) so dense weights and LM head are read once (GB10 latency is flat up to `M=64`!), **(c)** decode-style QSA attention during verify, and **(d)** O(1) pointer-swap or fused recurrent rollback without extra full-state copies.

---

## 6. Prefill Compute & MoE Bandwidth Rooflines

Per prefill token, linear projections consume `2 × 2.813B = 5.626 GFLOPs` (excluding LM head, computed only on final token). Adding GDN (`0.110 GFLOPs`), QSA attention (capped at `0.336 GFLOPs` for `L ≥ 2048`), and QSA indexer (`1,280 × L FLOPs/tok`):

| Context `L` | Total GFLOPs / tok | Measured Peak Compute Ceilings (`110.4` BF16 / `212.3` FP8 / `368.6` NVFP4 TF) | Practical 50%-Util Mixed-Graph Target (`55` / `106` / `184` TF) |
|---:|---:|---:|---:|
| **4,096** | `5.99` | `18.4K` / `35.4K` / `61.5K tok/s` | `9.2K` / `17.7K` / `30.7K tok/s` |
| **32,768** | `6.10` | `18.1K` / `34.8K` / `60.4K tok/s` | `9.0K` / `17.4K` / `30.2K tok/s` |
| **131,072** | `6.24` | `17.7K` / `34.0K` / `59.1K tok/s` | `8.8K` / `17.0K` / `29.5K tok/s` |
| **1,048,576** | `7.41` | `14.9K` / `28.7K` / `49.7K tok/s` | `7.4K` / `14.3K` / `24.8K tok/s` |

- **Chunk-Size Bandwidth Floor (MoE Expert Amortization):** Reading all 256 NVFP4 routed experts across 40 layers costs `18.119 GB`, taking `71.1 ms` at `254.9 GB/s` (`78.8 ms` at `230 GB/s`). Thus:
  - Chunk `C = 512` (avg 16 rows/expert): bandwidth-capped at **`~6.5–7.2K tok/s`**.
  - Chunk `C = 2048` (avg 64 rows/expert): bandwidth-capped at **`~26.0–28.8K tok/s`**.
  - Chunk `C = 4096` (avg 128 rows/expert): bandwidth-capped at **`~52.0–57.6K tok/s`** (fully compute-bound on GB10!).

---

## 7. Unified-RAM Residency & Headroom Budget (`128.45 GB` Total)

| Allocation Item | Recipe B + FP16 KV (1M) | Recipe B + FP8 KV (1M) | Recipe B + FP16 KV (128K) |
|---|---:|---:|---:|
| Resident Text Trunk + Scales (`cudaMalloc`) | `20.91 GB` | `20.91 GB` | `20.91 GB` |
| Resident BF16 PLE Table (`160M × 128`) | `40.96 GB` | `40.96 GB` | `40.96 GB` |
| Built-in MTP Layer (NVFP4 exp + FP8 dense) | `0.51 GB` | `0.51 GB` | `0.51 GB` |
| QSA KV + Indexer Pool (trunk + MTP, 1 stream) | `24.36 GB` | `12.64 GB` | `3.05 GB` |
| FP32 Recurrent State + Snapshots (2× for MTP) | `0.13 GB` | `0.13 GB` | `0.13 GB` |
| Runtime Scratch, Graph Arenas, cuBLASLt Workspace | `4.00 GB` | `4.00 GB` | `4.00 GB` |
| **Total Engine Footprint** | **`90.87 GB`** | **`79.15 GB`** | **`69.56 GB`** |
| **Remaining Headroom for OS / Page Cache (`128.45 GB` total)** | **`37.58 GB`** | **`49.30 GB`** | **`58.89 GB`** |

Hard watchdog limit in `bench/harness.py`: **`112.0 GiB` (`120.26 GB`)** combined GPU + process anonymous RSS (always preserving ≥7.6 GiB for Linux OS + driver so GB10 never livelocks).

---

## 8. Progress Tracking Reference (How `results.tsv` Reports `% of Ceiling`)

Every autoresearch experiment reports c1 decode throughput as a percentage of the **Split-BW + Graph ceiling** for its active recipe (`80.72` C / `100.34` B / `117.71` A tok/s without MTP; `115.91` C / `138.06` B / `157.80` A tok/s with MTP `k=1` 32K draft head at `a=1.75`).
