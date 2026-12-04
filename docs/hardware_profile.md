# NVIDIA DGX Spark (GB10, Grace Blackwell, SM 121) — Empirical Hardware Profile

> **Measured on host**: `spark-2b4e` (Ubuntu 24.04.4 LTS, Linux `6.17.0-1031-nvidia` aarch64)
> **Driver / CUDA**: NVIDIA Driver `580.173.02` | CUDA Toolkit `13.0.3` (`nvcc V13.0.88`) | `cuBLASLt 13.1.1.3`
> **Microbenchmark suite**: [`bench/hw/`](../bench/hw/) (all binaries compiled with `-gencode arch=compute_121a,code=sm_121a`)

---

## Executive Summary & Key Findings

1. **Compute Architecture (`SM 121` — Workstation/Desktop Blackwell, NOT SM 100 Datacenter)**:
   - **48 SMs**, 100 KiB shared memory/SM (99 KiB opt-in), 65,536 32-bit regs/SM, 48 warps/SM (1536 threads), 24 max blocks/SM, **24.00 MiB L2 cache** (18 MiB persisting max).
   - **No `tcgen05` (TMEM/UMMA) and no `wgmma`**: SM 121 uses warp-level `mma.sync` plus TMA (`cp.async.bulk`) and threadblock clusters (`clusterLaunch = 1`).
   - **Native hardware FP4 & FP8 Tensor Cores**: `OMMA.SF.16864` (NVFP4 & MXFP4 block-scaled), `QMMA.16832` (FP8 & MXFP8), `HMMA.16816` (BF16/FP16), `IMMA.16832` (INT8), and native `F2FP.F16.E2M1` FP4->FP16 unpack.
   - **CRITICAL COMPILER FLAG**: Block-scaled FP4/FP8 PTX (`kind::mxf4nvf4`, `kind::mxf4`, `kind::mxf8f6f4`) **fails** under `-arch=sm_121` and `-arch=sm_121a`; you **must** pass `-gencode arch=compute_121a,code=sm_121a` (or `compute_121f`/`sm_121f`).
   - **INT4 MMA is emulated**: `mma.sync...s4.s4` lowers to a `CALL` + `IMMA.16832.S8.S8` (~112 TOPS — 4.4× slower than NVFP4/MXFP4!). Use **NVFP4/MXFP4** for 4-bit Tensor Core compute, or register unpack + BF16/FP16 for W4A16.
   - **cuBLASLt 13.1.1.3**: Full support for **NVFP4 (`VEC16_UE4M3`)**, **FP8 E4M3**, **MXFP8 (`VEC32_UE8M0`)**, and **BF16** across M=1..4096. **MXFP4 (`VEC32_UE8M0`) returns `CUBLAS_STATUS_INVALID_VALUE` in cuBLASLt 13.1** despite native hardware `OMMA.SF.16864...E8` support (requires custom PTX/CUTLASS kernels).
   - **Full-rate FP32 accumulation**: BF16 (F32 accum) = FP16 (F16 accum) ≈ **124.5 TFLOPS**; FP8 (F32 accum) = FP8 (F16 accum) ≈ **247.3 TFLOPS**; NVFP4/MXFP4 (F32 accum) ≈ **491.8 TFLOPS** dense (PTX peak).

2. **CRITICAL Unified Memory Bandwidth Discovery — Two Distinct Tiers (255 GB/s vs 165 GB/s)**:
   - Theoretical LPDDR5X-8533 (256-bit) peak is **273.06 GB/s**.
   - **`cudaMalloc` / `cudaMallocAsync`**: **`254.9–258.9 GB/s`** sustained streaming read (**93–95%** of theoretical peak!).
   - **`cudaMallocHost` / `cudaHostAlloc(Mapped)`**: **`236.8–244.9 GB/s`** (~95% of `cudaMalloc`).
   - **`cudaMallocManaged`, `malloc`, and `mmap` (both raw ATS AND `+ cudaHostRegister`, even with 2 MiB `MADV_HUGEPAGE` and `cudaMemPrefetchAsync`!)**: capped at **`162–170 GB/s`** (**~35% slower than `cudaMalloc`!**).
   - **Actionable rule**: **Never** serve hot decode weights directly from `mmap` (ATS or `cudaHostRegister`) or `cudaMallocManaged`. Copy weights into **`cudaMalloc` / `cudaMallocAsync`** (or `cudaMallocHost` if shared with CPU).

3. **Extreme Compute-to-Memory Ratio & Batching Free Lunch**:
   - Compute-to-bandwidth ridge point is **~400–430 FLOPs/byte** across BF16, FP8, and NVFP4 (`M ≈ 400+` tokens).
   - In cuBLASLt cold-L2 decode GEMM (`N=4096, K=4096`), wall-clock time is **flat from M=1 to M=64** (`0.0424 ms -> 0.0408 ms` for NVFP4; `0.0716 ms -> 0.0702 ms` for FP8; `0.1349 ms -> 0.1491 ms` for BF16). Speculative decoding / batching up to `M=64` is essentially free in latency.

4. **Ultra-Low Launch & Sync Overhead + Rock-Solid Thermals**:
   - CUDA Graph replay cuts per-kernel overhead from **`2.02 us`** (standard stream) to **`0.53 us`** (48-block kernel) — saving **`~0.60 ms/token`** for a 400-kernel decode step.
   - NVLink-C2C sync latency: **`4.80 us`** (`cudaStreamSynchronize`) / **`4.51 us`** (coherent mapped host-flag spin-wait).
   - Zero thermal or power throttling over 36s sustained load: streaming read holds **250 GB/s @ 23 W / 47 °C**, sustained NVFP4 4096³ GEMM holds **365 TFLOPS @ 81 W / 67 °C** (`2522 MHz`).

---

## 1. Hardware & Toolchain Specifications

### 1.1 GPU Specifications (`device_query.cu`, `nvidia-smi -q`)

| Property | Value |
|---|---|
| GPU Model / Part / Device ID | NVIDIA GB10 (`2E12-275-A1`, PCI `0x2E1210DE`, Integrated C2C `000f:01:00`) |
| Architecture / Compute Capability | Blackwell, **SM 12.1 (`sm_121` / `sm_121a` / `sm_121f`)** |
| Streaming Multiprocessors (SMs) | **48** |
| Base / Application SM Clock | `2418 MHz` |
| Max Boost SM Clock | `3003 MHz` (sustained heavy GEMM: `2522–2548 MHz`; streaming read: `2567–2587 MHz`) |
| Memory Bus & Reported Clock | **256-bit LPDDR5X-8533** (`cudaDevAttrMemoryClockRate` reports `8533 MHz` = effective MT/s, NOT half-rate; true theoretical peak = `8533 MT/s × 32 B = 273.06 GB/s`) |
| Unified System Memory | **119.63 GiB** (`128,453,013,504 B`); OS `free -h`: `119 GiB` total (`107 GiB` available; note `cudaMemGetInfo` excludes reclaimable Linux page cache) |
| L2 Cache Size | **24.00 MiB** (`25,165,824 B`), Persisting L2 max: **18.00 MiB** |
| Shared Memory per SM | **100.0 KiB** (`102,400 B`); Default/Block: `48.0 KiB`; Opt-in/Block: `99.0 KiB` (`1.0 KiB` reserved) |
| Registers per SM / per Block | `65,536` / `65,536` (32-bit registers) |
| Warp Size / Max Threads per SM | `32` / **`1,536` (48 warps/SM)** |
| Max Blocks per SM / Threads per Block | `24` / `1,024` |
| Async Engines / Concurrent Kernels / ECC | `1` / `1` / `0` (Disabled) |
| Threadblock Clusters / Cooperative Launch | `clusterLaunch = 1`, `cooperativeLaunch = 1` |
| L1 Cache Support | `globalL1CacheSupported = 1`, `localL1CacheSupported = 1` (empirically ~128 KiB/SM, 6 MiB aggregate) |
| Unified / Coherent Memory Flags | `integrated = 1`, `unifiedAddressing = 1`, `managedMemory = 1`, `concurrentManagedAccess = 1`, `pageableMemoryAccess = 1`, `pageableMemoryAccessUsesHostPageTables = 1` (Hardware **ATS** over NVLink-C2C), `hostNativeAtomicSupported = 1`, `canMapHostMemory = 1`, `hostRegisterSupported = 1`, `hostRegisterReadOnlySupported = 0`, `directManagedMemAccessFromHost = 0`, `memoryPoolsSupported = 1`, `gpuDirectRDMASupported = 0` |
| GPU Power / Thermal Limits (`nvidia-smi`) | Idle: `4.2 W` / `40 °C`; Sustained compute: `~81 W` / `67 °C` (`T.Limit` headroom `54 °C` at `43 °C` -> ~`97 °C` junction limit) |

### 1.2 CPU Specifications (Grace ARM SoC — `lscpu`)

| Property | Value |
|---|---|
| Architecture | `aarch64` (ARMv9.2-A, single socket, 1 NUMA node) |
| Core Configuration (20 total, 1 thread/core) | **10× Cortex-X925** (up to `3.90 GHz`, CPUs `5–9, 15–19`) + **10× Cortex-A725** (up to `2.81 GHz`, CPUs `0–4, 10–14`) |
| L1 Caches | `64 KiB` L1d + `64 KiB` L1i per core (`1.3 MiB` L1d + `1.3 MiB` L1i total) |
| L2 Caches | `2 MiB` per Cortex-X925, `512 KiB` per Cortex-A725 (`25 MiB` total) |
| L3 Caches | `24 MiB` total across 2 clusters: Cluster 0 (CPUs `0–9`) = `8 MiB`, Cluster 1 (CPUs `10–19`) = `16 MiB` |
| ISA Extensions | `asimd`, `sve`, `sve2`, `bf16`, `svebf16`, `i8mm`, `svei8mm`, `fphp`, `asimddp`, `aes`, `sha3`, `atomics` |
| Measured 20-Thread CPU Read BW | **100.76 GB/s** (512 MiB `MADV_HUGEPAGE`) |

### 1.3 Installed Software & Compiler Toolchain

| Tool / Library | Status & Version | Notes |
|---|---|---|
| CUDA Toolkit / `nvcc` | Installed: **CUDA 13.0.3 (`V13.0.88`)** | Supports `compute_121` / `sm_121` / `compute_121a` / `sm_121a` / `sm_121f` |
| `cuBLAS` / `cuBLASLt` | Installed: **`libcublasLt.so.13.1.1.3`** | Headers in `/usr/local/cuda/include/{cublasLt.h,cuda_fp4.h,cuda_fp8.h,cuda_bf16.h}` |
| `gcc` / `g++` | Installed: **GCC 13.3.0** | Ubuntu 24.04 default |
| `clang` / `clang++` | Installed: **Clang 18.1.3** | |
| `cmake` / `make` | Installed: **CMake 3.28.3**, GNU Make | `ninja` not installed globally |
| `nsys` (Nsight Systems) | Installed: **2025.3.2.474** | **Works without root** for CUDA timeline/kernel profiling |
| `ncu` (Nsight Compute) | Installed: **2025.3.1.0** | Blocked for non-root (`ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly: 1`) |
| CUTLASS | **Not preinstalled system-wide** | Header-only repo can be fetched/vendored as needed |
| PyTorch / Triton | **Not installed in system `/usr/bin/python3`** | `uv` installed at `~/.local/bin/uv` |

---

## 2. SM 121 ISA & Tensor Core Verification (`isa_probe.cu`, `mma_peak.cu`)

### 2.1 Instruction Compilation, Hardware SASS Lowering & Raw Peak Throughput

All instructions were compiled with `nvcc -O3 -gencode arch=compute_121a,code=sm_121a`, inspected via `cuobjdump -sass`, executed on GB10 for numerical correctness, and benchmarked with 4 independent accumulators per warp across all 48 SMs (`grid=192, block=256`).

| Precision / Feature | PTX Instruction | `sm_121` | `sm_121a` / `sm_121f` | Emitted SM 121 SASS | Native HW? | Measured Peak (Dense) |
|---|---|---|---|---|---|---|
| **BF16** (F32 accum) | `mma.sync.aligned.m16n8k16...f32.bf16.bf16.f32` | Yes | Yes | `HMMA.16816.F32.BF16` | **Yes** | **124.34 TFLOPS** |
| **FP16** (F16 accum) | `mma.sync.aligned.m16n8k16...f16.f16.f16.f16` | Yes | Yes | `HMMA.16816.F16` | **Yes** | **124.81 TFLOPS** |
| **FP8 E4M3** (F32 accum) | `mma.sync.aligned.m16n8k32...f32.e4m3.e4m3.f32` | Yes | Yes | `QMMA.16832.F32.E4M3.E4M3` | **Yes** | **246.84 TFLOPS** |
| **FP8 E4M3** (F16 accum) | `mma.sync.aligned.m16n8k32...f16.e4m3.e4m3.f16` | Yes | Yes | `QMMA.16832.F16.E4M3.E4M3` | **Yes** | **247.83 TFLOPS** |
| **MXFP8** (UE8M0 blk-32) | `mma.sync...kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...ue8m0` | **NO** | **Yes** | `QMMA.SF.16832.F32.E4M3.E4M3.E8` | **Yes** | ~247 TFLOPS |
| **NVFP4** (UE4M3 blk-16) | `mma.sync...kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64...ue4m3` | **NO** | **Yes** | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | **Yes** | **491.82 TFLOPS** |
| **MXFP4** (UE8M0 blk-32) | `mma.sync...kind::mxf4.block_scale.scale_vec::2X.m16n8k64...ue8m0` | **NO** | **Yes** | `OMMA.SF.16864.F32.E2M1.E2M1.E8` | **Yes** | **491.62 TFLOPS** |
| **INT8** (S32 accum) | `mma.sync.aligned.m16n8k32...s32.s8.s8.s32` | Yes | Yes | `IMMA.16832.S8.S8` | **Yes** | **248.59 TOPS** |
| **INT4** (S32 accum) | `mma.sync.aligned.m16n8k64...s32.s4.s4.s32` | Yes | Yes | `CALL` -> unpack + `IMMA.16832.S8.S8` | **EMULATED** | **112.34 TOPS** |
| **FP4 -> FP16 Convert** | `cvt.rn.f16x2.e2m1x2` | Yes | Yes | `F2FP.F16.E2M1.UNPACK_B` | **Yes** | Native ALU |
| **TMA Bulk Copy** | `cp.async.bulk.shared::cta.global...` | Yes | Yes | Native TMA | **Yes** | — |
| **Blackwell `tcgen05`** | `tcgen05.alloc` / `tcgen05.mma` | **NO** | **NO** | Rejected by `ptxas` (`sm_100a`-only) | **No** | N/A |
| **Hopper `wgmma`** | `wgmma.fence.sync.aligned` | **NO** | **NO** | Rejected by `ptxas` (`sm_90a`-only) | **No** | N/A |

**Key Takeaways**:
- Theoretical FLOPs/cycle/SM at `2522 MHz` across 48 SMs: `BF16 = 1024 -> 123.9 TFLOPS`, `FP8/INT8 = 2048 -> 247.9 TFLOPS`, `FP4 = 4096 -> 495.8 TFLOPS` (dense; `~992 TFLOPS` with 2:4 sparsity). Our microbenchmarks hit **>99% of hardware peak**.
- **Compiler gotcha**: Passing `-arch=sm_121a` to `nvcc 13.0` sets virtual arch to `compute_121` (dropping `a`) and causes `ptxas` to reject all `block_scale` MMA instructions. Always use explicit `-gencode arch=compute_121a,code=sm_121a` (or `compute_121f`/`sm_121f`).

---

## 3. Empirical Memory Hierarchy & Unified Memory Rooflines (`mem_bw_bench.cu`, `mem_deep_probe.cu`)

### 3.1 GB10 Unified Memory Allocator Bandwidth Comparison (512 MiB Streaming Read)

Pattern: coalesced 128-bit (`uint4`) read-only streaming across 512 MiB (>21× L2 cache), matching batch=1 decode GEMV.

| Memory Allocation / Mapping Strategy | Cold 1st Pass (GB/s) | Warm Median (GB/s) | Warm Peak (GB/s) | % of 273.1 GB/s Peak |
|---|---:|---:|---:|---:|
| **`cudaMallocAsync` (stream-ordered pool, `ld.global.cs`)** | — | **258.86** | — | **94.8%** |
| **`cudaMalloc` (GPU-init, `ld.global.cs`)** | — | **254.92** | **255.92** | **93.4%** |
| **`cudaMalloc` (GPU-init, default `uint4`)** | 254.41 | **254.36** | **256.34** | **93.2%** |
| **`cudaHostAlloc(cudaHostAllocMapped)`** | — | **244.91** | — | **89.7%** |
| **`cudaMallocHost` (pinned host, CPU-init)** | 234.26 | **236.77** (`243.95 cs`) | 237.95 | **86.7–89.3%** |
| `malloc` + `cudaHostRegister(Default)` | 167.26 | **170.30** | 172.10 | 62.4% |
| `mmap(FILE, PROT_RW, MAP_PRIVATE)` + `cudaHostRegister` | 169.41 | **168.24** | 170.04 | 61.6% |
| `mmap(ANON)` raw ATS (no register) | 168.93 | **168.62** (`167.83 cs`) | 169.93 | 61.8% |
| `mmap(ANON)` + `cudaHostRegister(Default)` | 170.26 | **166.26** | 168.98 | 60.9% |
| `malloc` raw pageable ATS (no register) | 167.33 | **165.06** | 167.61 | 60.4% |
| `mmap(ANON, MADV_HUGEPAGE 2MiB THP)` raw ATS | — | **163.41** | — | 59.8% |
| `mmap(ANON, MADV_HUGEPAGE)` + `cudaHostRegister` | — | **163.76** | — | 60.0% |
| `cudaMallocManaged` (CPU-init + `Prefetch` + `ReadMostly`) | 164.54 | **163.31** | 164.80 | 59.8% |
| `cudaMallocManaged` (PreferredLoc + AccessedBy + Prefetch) | — | **163.13** | — | 59.7% |
| `cudaMallocManaged` (GPU-init) | 162.15 | **162.50** | 163.31 | 59.5% |
| `mmap(FILE, PROT_READ)` raw ATS | 162.21 | **161.83** | 164.84 | 59.3% |
| `mmap(FILE, PROT_READ)` + `cudaHostRegister` | 164.13 | **162.41** | 163.67 | 59.5% |

**Root-Cause Finding**: Enabling 2 MiB Transparent Huge Pages (`MADV_HUGEPAGE`) and `cudaMemAdvise` + `cudaMemPrefetchAsync` does **not** recover the 90 GB/s gap (~165 vs ~255 GB/s). The bottleneck is the **host-page-table / CPU-coherent ATS/UVM path** vs GPU-native non-snooped memory (`cudaMalloc` / `cudaMallocAsync`). Interestingly, `cudaHostRegister` on a `PROT_READ` `mmap`'d file succeeded without error despite `hostRegisterReadOnlySupported = 0`, yet both raw ATS and registered `mmap` stay locked at ~162–170 GB/s.

### 3.2 Access Patterns, Cache Modifiers & Grid Sensitivity (512 MiB `cudaMalloc`)

| Operation | Median (GB/s) | Peak (GB/s) |
|---|---:|---:|
| Streaming Read (`uint4` default, 4× unroll) | 250.48 | 255.15 |
| Streaming Read (`ld.global.cs`, evict-first) | **254.92** | **255.92** |
| Streaming Read (`ld.global.nc.L1::no_allocate`) | 254.11 | 255.78 |
| Streaming Write (`uint4` 512 MiB) | **194.65** | 196.23 |
| Streaming Copy (256 -> 256 MiB, R+W traffic) | **223.23** | 225.39 |
| `cudaMemcpy` D2D (`cudaMalloc -> cudaMalloc`, R+W) | **242.16** | — |

Grid sensitivity (256 threads/block, 48 SMs): saturates immediately even at **1 block/SM (48 blocks = `254.2 GB/s`)** through **32 blocks/SM (1536 blocks = `254.1 GB/s`)**.

### 3.3 L1 & L2 Cache Capacity and Sustained Bandwidth (`mem_deep_probe.cu`)

Single resident wave (`192 blocks × 256 threads`, 4 blocks/SM) so 100% of the working set is simultaneously active; `ld.global.cg` bypasses L1 to isolate L2, while `ld.global.ca` caches in L1+L2.

| Working Set | `ld.global.cg` (Pure L2 -> DRAM, GB/s) | `ld.global.ca` (L1+L2 -> DRAM, GB/s) | Regime |
|---:|---:|---:|---|
| 512 KiB | 1,851.2 | 5,562.7 | L1 (under-filled) |
| 2 MiB | 2,011.4 | 11,493.2 | **L1 peak (~12.3 TB/s)** |
| 4 MiB | 2,004.8 | **12,293.3** | **L1 peak** (6 MiB total L1) |
| 8 MiB | 2,141.5 | 6,215.5 | L1 spill -> L2 |
| **12 MiB** | **2,245.9** | **2,254.2** | **Pure L2 plateau (~2.25 TB/s)** |
| **18 MiB** | **2,252.2** | 2,243.1 | **Pure L2 plateau** |
| 22 MiB | 2,107.0 | 2,157.4 | Inside 24 MiB L2 |
| **24 MiB** | **1,782.1** | 1,854.5 | **L2 capacity boundary (24.0 MiB)** |
| 26 MiB | 1,468.1 | 1,508.6 | L2 cliff |
| 28 MiB | 774.9 | 622.7 | Steep L2 spill |
| 32 MiB | 352.9 | 349.0 | Mostly DRAM |
| 48 MiB | 256.8 | 252.4 | Pure LPDDR5X DRAM |
| 128–512 MiB | 243.6–245.5 | 242.5–244.8 | Pure LPDDR5X DRAM |

- **Empirical L1 aggregate capacity**: **~6 MiB** (`128 KiB/SM × 48 SMs`), peak read **~12.3 TB/s**.
- **Empirical L2 capacity**: **24.00 MiB**, sustained read bandwidth **~2,250 GB/s (2.25 TB/s)** — **8.8× faster than LPDDR5X DRAM**. (Up to 18 MiB can be pinned via L2 persisting cache window — useful for hot activations, KV-cache chunks, or MoE router/shared-expert weights!)

---

## 4. Empirical GEMM Throughput (`gemm_bench.cu` — cuBLASLt 13.1.1.3)

Logical row-major `Y[M, N] = X[M, K] · W[N, K]^T` (`TN` col-major in cuBLASLt, `CUBLAS_COMPUTE_32F`, BF16 output, 64 MiB workspace, best of up to 16 heuristics).
**Important methodology**: All decode shapes (`M <= 64`) and `prefill-cold` (`M = 256, 1024`) **rotate weights across a >=160 MiB ring buffer** (`>6.6×` L2) so weights are genuinely read cold from LPDDR5X DRAM.

### 4.1 Decode-Like Shapes (Cold-L2 DRAM-Bound)

| Shape (`M × N × K`) | BF16 ms / TFLOPS / GB/s | FP8 E4M3 ms / TFLOPS / GB/s | NVFP4 ms / TFLOPS / GB/s | NVFP4 Speedup vs BF16 |
|---|---|---|---|---:|
| `1 × 4096 × 4096` | `0.1349 ms` / `0.25` / `248.8` | `0.0716 ms` / `0.47` / `234.4` | **`0.0424 ms`** / `0.79` / `222.8` | **3.18×** |
| `4 × 4096 × 4096` | `0.1375 ms` / `0.98` / `244.5` | `0.0707 ms` / `1.90` / `238.2` | **`0.0417 ms`** / `3.22` / `227.5` | **3.30×** |
| `8 × 4096 × 4096` | `0.1386 ms` / `1.94` / `243.0` | `0.0704 ms` / `3.81` / `239.7` | **`0.0416 ms`** / `6.46` / `229.1` | **3.33×** |
| `16 × 4096 × 4096` | `0.1449 ms` / `3.71` / `233.4` | `0.0699 ms` / `7.68` / `243.0` | **`0.0418 ms`** / `12.85` / `229.9` | **3.47×** |
| `32 × 4096 × 4096` | `0.1437 ms` / `7.47` / `237.2` | `0.0683 ms` / `15.72` / `251.4` | **`0.0409 ms`** / `26.23` / `238.8` | **3.51×** |
| `64 × 4096 × 4096` | `0.1491 ms` / `14.40` / `232.1` | `0.0702 ms` / `30.61` / `250.3` | **`0.0408 ms`** / `52.67` / `247.9` | **3.65×** |
| `1 × 14336 × 4096` (FFN) | `0.4596 ms` / `0.26` / `255.6` | `0.2513 ms` / `0.47` / `233.8` | **`0.1327 ms`** / `0.88` / `249.1` | **3.46×** |
| `16 × 14336 × 4096` (FFN) | `0.4805 ms` / `3.91` / `245.7` | `0.2493 ms` / `7.54` / `237.7` | **`0.1359 ms`** / `13.82` / `246.6` | **3.54×** |

### 4.2 Prefill-Like Shapes (Transition -> Compute-Bound)

| Shape (`M × N × K`) | L2 State | BF16 TFLOPS (ms) | FP8 E4M3 TFLOPS (ms) | NVFP4 TFLOPS (ms) |
|---|---|---:|---:|---:|
| `256 × 4096 × 4096` | Cold-L2 (rotated) | `45.32` (`0.190 ms`) | `106.81` (`0.080 ms`) | **`175.53`** (`0.049 ms`) |
| `256 × 4096 × 4096` | Warm-L2 (resident) | `64.63` (`0.133 ms`) | `124.71` (`0.069 ms`) | **`245.37`** (`0.035 ms`) |
| `1024 × 4096 × 4096` | Cold-L2 (rotated) | `92.91` (`0.370 ms`) | `189.60` (`0.181 ms`) | **`333.29`** (`0.103 ms`) |
| `1024 × 4096 × 4096` | Warm-L2 (resident) | **`110.39`** (`0.311 ms`) | `201.46` (`0.171 ms`) | `359.11` (`0.096 ms`) |
| `4096 × 4096 × 4096` | Standard | `95.87` (`1.434 ms`) | **`212.34`** (`0.647 ms`) | **`368.57`** (`0.373 ms`) |
| `4096 × 8192 × 8192` | Peak Compute | `91.63` (`6.000 ms`) | `212.05` (`2.593 ms`) | `336.63` (`1.633 ms`) |

- **cuBLASLt MXFP4 (`VEC32_UE8M0`)**: Returned `CUBLAS_STATUS_INVALID_VALUE` (`status=7, ret=0`) for BF16/FP16/FP32 outputs and `NOT_SUPPORTED` (`status=15`) for FP8 output. **MXFP8 (`E4M3` + `VEC32_UE8M0`)** is supported (`status=0, ret=5`).
- **Peak cuBLASLt utilization vs raw PTX `mma.sync`**: BF16 `110.4 / 124.3 = 88.8%`; FP8 `212.3 / 246.8 = 86.0%`; NVFP4 `368.6 / 491.8 = 74.9%`.

---

## 5. Kernel Launch, CUDA Graph Replay & Sync Latency (`launch_sync_bench.cu`)

| Metric | Median | P95 / Notes |
|---|---:|---|
| Standard stream CPU async enqueue (`<<<>>>`) | **1.82 us / kernel** | N=1000 empty kernels |
| Standard stream GPU back-to-back gap (empty) | **2.00 us / kernel** | `2.01 ms` for 1000 kernels |
| Standard stream GPU back-to-back gap (`grid=48, block=256`) | **2.02 us / kernel** | ~`0.81 ms` overhead for 400-kernel decode step |
| **CUDA Graph CPU `cudaGraphLaunch` enqueue** | **1.63–1.74 us / graph** | Constant O(1) for 100–400 nodes |
| **CUDA Graph GPU replay (N=400 empty nodes)** | **0.41 us / node** | `164.3 us` total GPU (`167.4 us` wall+sync) |
| **CUDA Graph GPU replay (N=400 `48×256` nodes)** | **0.53 us / node** | **`211.7 us` total GPU** (`~3.8×` less overhead than stream!) |
| Host-device `cudaStreamSynchronize` (1 empty kernel) | **4.80 us** | P95: `4.94 us` |
| Host-device `cudaDeviceSynchronize` | **4.93 us** | P95: `5.06 us` |
| Host-device `cudaEventSynchronize` | **4.90 us** | P95: `5.02 us` |
| 4-byte token D2H readback (`cudaMemcpy` pageable / pinned) | **6.70 / 8.03 us** | P95: `8.37 / 8.30 us` |
| Coherent mapped host-flag spin-wait (`__threadfence_system`) | **4.51 us** | P95: `4.64 us` |

---

## 6. Power, Clock & Thermal Stability Under Sustained Load (`thermal_stability.cu`)

Measured via in-process NVML telemetry sampled mid-window during active GPU execution:

| Phase | Duration | Throughput (Start -> End) | SM Clock | GPU Temp | GPU Power | Throttle Reason |
|---|---|---|---|---|---|---|
| **Idle Baseline** | — | — | `208 MHz` | `40 °C` | `4.20 W` | `None` |
| **Phase 1: Sustained Streaming Read** (512 MiB `cudaMalloc`) | 16.5 s | `249.8 -> 249.9 GB/s` (min `249.3`, max `250.1`) | `2587 -> 2567 MHz` | `43 -> 47 °C` | `23.0 -> 23.3 W` | **`None`** |
| **Phase 2: Sustained NVFP4 4096³ GEMM** (`cuBLASLt`) | 20.3 s | `365.2 -> 365.4 TFLOPS` (min `364.6`, max `366.5`) | `2548 -> 2522 MHz` | `57 -> 67 °C` | `79.2 -> 81.4 W` | **`None`** |

- Memory-bound LLM decode draws only **~23 W** on the GPU and stays at **47 °C** with **<0.3% bandwidth variance**.
- Heavy Tensor Core prefill draws **~80–81 W** and holds **365 TFLOPS** stably at `2522 MHz` with zero clock/thermal throttling events.

---

## 7. Theoretical Batch=1 Decode Ceilings (~3B Active Parameters)

Based on the **measured sustained `cudaMalloc` streaming read ceiling of `255.0 GB/s`** (93.4% of 273.06 GB/s LPDDR5X-8533 peak), assuming batch=1 decode is memory-bandwidth-bound and reads ~3.0B active weights per generated token (excluding long-context KV cache traffic; subtract KV-cache read time `KV_bytes / 255 GB/s` at long context).

| Weight Format | Bytes / Param | Active Traffic / Token (3B) | Theoretical LPDDR5X Peak (`273.1 GB/s`) | **Empirical `cudaMalloc` Ceiling (`255 GB/s`)** | Realistic Kernel Target (~90% = `230 GB/s`) | With 400-node CUDA Graph (`+0.21 ms`) | ATS / `mmap` / Managed Penalty (`165 GB/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | `2.00 B` | **`6.00 GB`** | `45.5 tok/s` | **`42.5 tok/s`** (`23.5 ms`) | `38.3 tok/s` (`26.1 ms`) | **`38.0 tok/s`** | `27.5 tok/s` |
| **FP8 (E4M3)** | `1.00 B` | **`3.00 GB`** | `91.0 tok/s` | **`85.0 tok/s`** (`11.8 ms`) | `76.7 tok/s` (`13.0 ms`) | **`75.4 tok/s`** | `55.0 tok/s` |
| **INT4 (pure / g128)** | `0.50–0.52 B` | **`1.50–1.55 GB`** | `176.2–182.0 tok/s` | **`164.5–170.0 tok/s`** (`5.9–6.1 ms`) | `148.4–153.3 tok/s` | **`143.9–148.5 tok/s`** | `106.5–110.0 tok/s` |
| **MXFP4 (blk-32 UE8M0)** | `0.531 B` | **`1.594 GB`** | `171.3 tok/s` | **`160.0 tok/s`** (`6.25 ms`) | `144.3 tok/s` (`6.93 ms`) | **`140.1 tok/s`** | `103.5 tok/s` |
| **NVFP4 (blk-16 UE4M3)** | `0.5625 B` | **`1.688–1.70 GB`** | `160.6–161.8 tok/s` | **`150.0–151.1 tok/s`** (`6.62–6.67 ms`) | `135.3–136.3 tok/s` (`7.34–7.39 ms`) | **`131.5–132.5 tok/s`** | `97.1–97.8 tok/s` |

### Summary of Architectural Optimization Levers for GB10
1. **Use `cudaMalloc` / `cudaMallocAsync` for all model weights & KV cache** — avoids the ~35% ATS/`mmap`/`cudaMallocManaged` bandwidth cliff (`255 GB/s` vs `165 GB/s`, worth **+50 tok/s** on a 3B-active 4-bit model!).
2. **Use NVFP4 (via cuBLASLt 13.1 or custom `OMMA.SF.16864` / `F2FP.F16.E2M1` kernels)** — delivers **3.2–3.5×** batch=1 decode speedup and **~369 TFLOPS** prefill, with native hardware scales and full cuBLASLt support. Avoid PTX `mma.sync` INT4 (`s4.s4`), which is software-emulated at 112 TOPS.
3. **Always capture decode steps in CUDA Graphs** — drops 400-kernel launch overhead from `~0.81 ms` to `0.21 ms` (+7–10 tok/s at 130+ tok/s).
4. **Exploit the 24 MiB L2 (2.25 TB/s) and high ridge point (`M ≈ 400`)** — speculative decoding / multi-token draft verification (`K=4..16` tokens) or continuous batching (`B <= 64`) adds virtually **zero** linear-layer wall-clock latency while multiplying throughput.
5. **Compile SM 121 FP4/block-scaled kernels with `-gencode arch=compute_121a,code=sm_121a`** (or `sm_121f`), never plain `-arch=sm_121`.
