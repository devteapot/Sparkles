# Theoretical rooflines and performance ceilings: `Muse-Glimmer-1.5-30B` on NVIDIA DGX Spark (GB10)

- **Model ID:** `meta-models/Muse-Glimmer-1.5-30B` (QAD canonical: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`)
- **Architecture slug:** `glimmer` (`--arch glimmer`, `ENABLE_GLIMMER=1`)
- **Topology:** **100% Dense 30B** text trunk (`52` layers, `H = 6656`, `I = 19968`, `32` Q heads / `2` KV heads `16:1` GQA, `D = 128`, `3:1` SWA-2048 RoPE / Full NoPE, attention output gate, `4` norms/layer) + `1.92B` ViT-G/14 perception encoder (`50` layers)
- **Speculative target:** `dflash` (official DFlash-2 5-layer parallel block drafter, `K = 15..16`, `1.9 GB` NVFP4) + `SuffixIndex`
- **Multimodal vision:** `enabled` (image + video, `max 4,096` visual tokens/image)
- **Units:** SI decimal GB (`1e9 B`) and MB (`1e6 B`) unless explicitly labeled GiB (`2^30 B`) or MiB (`2^20 B`).

---

## 1. Empirically measured GB10 hardware rooflines

All ceilings use empirically measured NVIDIA DGX Spark (`GB10`, `sm_121a`, 48 SMs, 256-bit LPDDR5X-8533) microbenchmarks from [`docs/hardware_profile.md`](../../docs/hardware_profile.md) rather than datasheet peak claims.

| Hardware metric | Measured GB10 value | Notes |
|---|---:|---|
| `cudaMalloc` streaming read (`ld.global.cs`) | `254.92 GB/s` | 512 MiB buffer (`> 21x` L2); `cudaMallocAsync` reaches `258.86 GB/s` (`94.8%` of `273.06 GB/s` theoretical peak) |
| Streaming D2D copy (R+W traffic) | `223.23 GB/s` | 256 to 256 MiB device copy; pure streaming write is `194.65 GB/s` |
| Practical decode GEMV target | `230.00 GB/s` | ~90% of `cudaMalloc` streaming read ceiling |
| ATS / `mmap` / `cudaMallocManaged` read cliff | `162 to 170 GB/s` | ~35% slower even with `MADV_HUGEPAGE`; hot weights must reside in `cudaMalloc` |
| L2 cache capacity and bandwidth | `24.0 MiB` / `2,250 GB/s` | Up to `18 MiB` persisting L2 window; ~`6 MiB` aggregate L1 (`12.3 TB/s`) |
| NVFP4 GEMM (`cuBLASLt`, FP32 accum) | `368.57 TFLOPS` | Native `OMMA.SF.16864` PTX peak is `491.82 TFLOPS`; native `F2FP.F16.E2M1` unpack |
| FP8 E4M3 GEMM (`cuBLASLt`, FP32 accum) | `212.34 TFLOPS` | Native `QMMA.16832` / `QMMA.SF` PTX peak is `246.84 TFLOPS` |
| BF16 GEMM (`cuBLASLt`, FP32 accum) | `110.39 TFLOPS` | Native `HMMA.16816` PTX peak is `124.34 TFLOPS` |
| INT8 / INT4 MMA (`IMMA.16832` / emulated `s4`) | `248.59` / `112.34 TOPS` | **INT4 MMA is emulated on SM121** (`CALL` + `IMMA.S8`, `4.4x` slower than NVFP4!) |
| CUDA Graph node replay floor | `0.53 us / node` | Compare to `2.02 us / kernel` eager stream launch (`~3.8x` lower overhead) |
| Unified system memory ceiling | `119.63 GiB` | Hard Sparkles operational cap is `112.0 GiB` |
| Flat cold-L2 GEMM batch window | `M = 1` to `M = 64` | Cold-L2 NVFP4 `4096x4096` latency stays flat (`0.0424` to `0.0408 ms`) |

> **Compiler requirement (`sm_121a`):** All block-scaled NVFP4/MXFP8 PTX (`OMMA.SF.16864`, `QMMA.SF.16832`) requires `-gencode arch=compute_121a,code=sm_121a`.

---

## 2. Exact parameter counts and resident/active per-token byte accounting

Computed directly from all `1,436` tensors in the official `Muse-Glimmer-1.5-30B` BF16 safetensors manifest (`config.json`: `L = 52`, `H = 6656`, `I = 19968`, `H_q = 32`, `H_kv = 2`, `D = 128`, `V = 202048`, `tie_word_embeddings = false`; vision `L_v = 50`, `H_v = 1536`, `I_v = 8960`).

### 2.1 Component-level breakdown (BF16 reference checkpoint)

| Component | Tensor shapes (per layer) | Tensors | Exact parameters | Resident BF16 (MB) | Active read / `c1` token (MB) | Share of `c1` |
|---|---|---:|---:|---:|---:|---:|
| Text attention `q_proj` | `[4096, 6656]` x 52 | 52 | `1,417,674,752` | `2,835.35` | `2,835.35` | `5.35%` |
| Text attention `k_proj` | `[256, 6656]` x 52 | 52 | `88,604,672` | `177.21` | `177.21` | `0.33%` |
| Text attention `v_proj` | `[256, 6656]` x 52 | 52 | `88,604,672` | `177.21` | `177.21` | `0.33%` |
| Text attention `gate_proj` | `[4096, 6656]` x 52 | 52 | `1,417,674,752` | `2,835.35` | `2,835.35` | `5.35%` |
| Text attention `o_proj` | `[6656, 4096]` x 52 | 52 | `1,417,674,752` | `2,835.35` | `2,835.35` | `5.35%` |
| **Subtotal: Dense attention (52L)** | `85.20M` params/layer | **260** | **`4,430,233,600`** | **`8,860.47`** | **`8,860.47`** | **`16.71%`** |
| Text MLP `gate_proj` | `[19968, 6656]` x 52 | 52 | `6,911,164,416` | `13,822.33` | `13,822.33` | `26.07%` |
| Text MLP `up_proj` | `[19968, 6656]` x 52 | 52 | `6,911,164,416` | `13,822.33` | `13,822.33` | `26.07%` |
| Text MLP `down_proj` | `[6656, 19968]` x 52 | 52 | `6,911,164,416` | `13,822.33` | `13,822.33` | `26.07%` |
| **Subtotal: Dense SwiGLU MLP (52L)** | `398.72M` params/layer | **156** | **`20,733,493,248`** | **`41,466.99`** | **`41,466.99`** | **`78.21%`** |
| Text norms (`4` / layer + final norm) | `[6656]` x 209 | 209 | `1,391,104` | `2.78` | `2.78` | `0.01%` |
| Untied `lm_head` | `[202048, 6656]` | 1 | `1,344,831,488` | `2,689.66` | `2,689.66` | `5.07%` |
| Token embedding (`embed_tokens`) | `[202048, 6656]` (1-row gather) | 1 | `1,344,831,488` | `2,689.66` | `0.01` | `~0.00%` |
| **Subtotal: Language model (`text`)** | `52` dense layers + head + emb | **627** | **`27,854,780,928`** | **`55,709.56`** | **`53,019.91`** | **`100.00%`** |
| Vision ViT-G/14 trunk (`50` layers) | `q/k/v/proj [1536,1536]`, `fc1/2 [8960,1536]`, norms, biases | 800 | `1,849,254,400` | `3,698.51` | `0.00` | `0.00%` |
| Vision adapter, projection, patch emb | `fc1 [4096,6144]`, `fc2 [4096,4096]`, `proj [6656,4096]`, patch/pos/ln | 9 | `72,591,360` | `145.18` | `0.00` | `0.00%` |
| **Subtotal: Vision tower + adapter** | Inactive during text decode | **809** | **`1,921,845,760`** | **`3,843.69`** | **`0.00`** | **`0.00%`** |
| **Grand total (`Muse-Glimmer-1.5-30B`)** | All `1,436` BF16 tensors | **1,436** | **`29,776,626,688`** | **`59,553.25`** (`55.46 GiB`) | **`53,019.91`** (`49.38 GiB`) | **`100.00%`** |

### 2.2 Key structural takeaways

1. **Dense 30B decode reality (zero MoE sparsity):** Every single decode token reads all **`26,509,949,440` (`26.510B`)** active parameters (`52` dense layers = `25.165B` + `lm_head` = `1.345B`), plus one `13,312 B` embedding row. There is no recurrent state (`S_rw = 0` outside KV cache).
2. **Dense SwiGLU MLP dominates both bandwidth and compute:** The 52 MLPs account for **`78.21%`** of active decode bytes (`41.47 GB` BF16; `11.66 GB` NVFP4) and **`82.39%`** of trunk linear FLOPs (`41.47` of `50.33 GFLOPs/tok`).
3. **High-ratio `16:1` GQA + attention gate:** `k_proj` and `v_proj` are tiny (`[256, 6656]`, `0.66%` combined), while `self_attn.gate_proj [4096, 6656]` equals `q_proj` and shares the same `input_layernorm(x)` input, enabling a single fused **`[8704, 6656]` `QKVGate`** projection.
4. **Checkpoint size reconciliation:** Under Meta's official QAD NVFP4 recipe (`0.5625 B/param` = 4-bit weights + `1x16` FP8 `UE4M3` block scales on text linears/embed/`lm_head`, mixed NVFP4/MXFP8 PTQ on vision), exact computed total size is `15.670 GB` (text) + `1.731 GB` (vision) = **`17.401 GB`**, matching the published **`17.4 GB`** `Muse-Glimmer-1.5-30B-NVFP4` checkpoint size to `0.001 GB`.

---

## 3. Axis 1: Single-stream (`c1`) decode and DFlash-2 speculative ceilings

Each short-context (`ctx ~ 0`, `S_rw = 0`) single-stream ceiling uses Split-BW (`254.92 GB/s` `cudaMalloc` read) plus CUDA Graph replay floor `T_graph = N_nodes * 0.53 us`. For 52 fused dense layers (`~8` kernels/layer: fused norm+`QKVGate`, RoPE+KV-write, decode attention+gate, `o_proj`+norm+res, fused MLP `gate+up+SiLU`, `down_proj`+norm+res) plus embed and `lm_head`, `N_nodes ~= 420` (`T_graph = 0.223 ms`):

`T_split = (W_act / 254.92 GB/s) + 0.223 ms`

### 3.1 Plain `c1` decode ceilings (no speculation)

| Recipe | Weight precision summary | Total checkpoint (GB) | Active `W_act` (GB) | Split-BW + Graph roof (`tok/s`) | Practical target (`230 GB/s + G`) | `mmap` cliff (`165 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| **Native BF16 baseline** | Shipped BF16 (`Muse-Glimmer-1.5-30B`) | `59.55` | `53.020` | **`4.80`** (`208.2 ms`) | `4.33` | `3.11` |
| **FP8 / INT8 dense** | Row-scaled 8-bit linears + 8-bit `lm_head` | `~31.0` | `26.511` | **`9.59`** (`104.2 ms`) | `8.66` | `6.22` |
| **MXFP8 dense** | Block-32 `UE8M0` FP8 (`1.03125 B/p`) | `~31.9` | `27.340` | **`9.30`** (`107.5 ms`) | `8.40` | `6.03` |
| **FP8 dense (BF16 head)** | Row-scaled FP8 layers + BF16 `lm_head` | `~32.3` | `27.856` | **`9.13`** (`109.5 ms`) | `8.24` | `5.92` |
| **Canonical: Official QAD NVFP4** | `Muse-Glimmer-1.5-30B-NVFP4` (`1x16` UE4M3, all text linears + `lm_head`) | **`17.40`** | **`14.914`** | **`17.03`** (`58.7 ms`) | **`15.37`** | `11.04` |
| **NVFP4 (BF16 `lm_head`)** | NVFP4 trunk + BF16 `lm_head` (`+1.93 GB` active) | `~19.3` | `16.847` | `15.08` (`66.3 ms`) | `13.61` | `9.77` |
| **Official QAD INT4** | `Muse-Glimmer-1.5-30B-INT4` (asym `g=256`, `0.515625 B/p`) | `16.00` | `13.671` | `18.57` (`53.9 ms`) | `16.76` | `12.04` |

**Why official QAD NVFP4 beats INT4 on GB10:** Although INT4 `g=256` saves `1.24 GB` of raw active weight traffic (`+9%` theoretical `c1` bandwidth ceiling), SM121 **emulates INT4 MMA** (`112.34 TOPS`, `4.4x` slower than native NVFP4 `OMMA.SF.16864` at `491.82 TFLOPS`) and INT4w/INT8a (`IMMA.16832`, `248.59 TOPS`) caps prefill at half NVFP4 speed. Meta's QAD evaluations also report lower accuracy loss for NVFP4 (`1.3%` average vs `2.0%` for INT4). Retaining QAD NVFP4 on `lm_head` saves `1.933 GB/tok` (`+12.9%` raw `c1` speed vs BF16 `lm_head`).

### 3.2 Speculative ceiling: Official NVFP4 + DFlash-2 (`Muse-Glimmer-1.5-30B-NVFP4-assistant`)

DFlash-2 is uniquely transformative for a **dense 30B** model on GB10:

1. **Zero MoE expert-activation bloat (`u_M = 1.000`):** Unlike MoE models where verifying `M = 16` tokens pulls `3x` to `6x` more unique expert weights from DRAM, a dense model reads the **exact same `14.914 GB`** of weights whether `M = 1` or `M = 17` (`K = 15..16` drafts + `1` anchor).
2. **Flat GB10 verify latency (`M = 1..64`):** Cold-L2 NVFP4 GEMM time on GB10 is flat up to `M = 64` (arithmetic crossover `B* = 122..407`, Section 4.2). A 16-token parallel target verify pass stays memory-bandwidth bound at **`58.73 ms`** roof (`~67.0 ms` practical at `230 GB/s` + `3%` activation/attention overhead).
3. **Single-pass parallel draft (`K = 15..16` tokens in 1 pass):** `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`~2.8B` params, `5` layers, QAT W4A16 NVFP4, **`1.90 GB`** body + feature projection) generates all `K = 15..16` draft tokens in one forward pass, sharing the target NVFP4 `lm_head`:
   - **Full `202,048`-vocab NVFP4 `lm_head` (`0.756 GB`):** `W_draft = 2.656 GB` -> `10.45 ms` roof (`11.58 ms` practical); total verify+draft round = **`69.17 ms`** roof (**`78.59 ms`** practical).
   - **Pruned `65,536`-vocab draft shortlist (`0.245 GB`):** `W_draft = 2.145 GB` -> `8.44 ms` roof (`9.35 ms` practical); total round = **`67.17 ms`** roof (**`76.36 ms`** practical).

Let `tau = 1 + E[accepted_drafts]` be the mean tokens committed per verify round (`K = 15` drafts, `M = 16` verify width):

| Mean committed tokens / round (`tau`) | Draft accepts (`alpha` of `15`) | Workload regime | Full `202K` head roof / practical (`tok/s`) | `64K` shortlist roof / practical (`tok/s`) | Speedup vs `17.03` plain NVFP4 |
|---:|---:|---|---:|---:|---:|
| `tau = 3` | `2 / 15` | High-entropy creative / hard math | `43.4` / `38.2` | `44.7` / `39.3` | `2.62x` |
| `tau = 4` | `3 / 15` | General prose (sampled `T = 1.0`) | `57.8` / `50.9` | `59.6` / `52.4` | `3.50x` |
| `tau = 5` | `4 / 15` | General / reasoning traces | `72.3` / `63.6` | `74.4` / `65.5` | `4.37x` |
| `tau = 6` | `5 / 15` | Mixed coding & agentic tool calls | `86.7` / `76.3` | `89.3` / `78.6` | `5.25x` |
| `tau = 7` | `6 / 15` | Structured code / agentic edits | `101.2` / `89.1` | `104.2` / `91.7` | `6.12x` |
| `tau = 8` | `7 / 15` | Boilerplate code / JSON schemas | `115.7` / `101.8` | `119.1` / `104.8` | `6.99x` |
| `tau = 10` | `9 / 15` | Repetitive diffs / JSON / tool replay | `144.6` / `127.2` | `148.9` / `131.0` | `8.74x` |
| `tau = 12` | `11 / 15` | High-redundancy copy / edit | `173.5` / `152.7` | `178.7` / `157.1` | `10.49x` |

> **Target expectation:** Pair official QAD NVFP4 + DFlash-2 (`K = 15..16`) + `SuffixIndex` to lift `c1` from **`~15.4 tok/s`** plain practical into **`50 to 105+ tok/s`** practical (`60 to 119+ tok/s` roof) across `tau = 4..8`.

---

## 4. Axis 2: Prefill compute roofline, crossover `B*`, and 1M context KV cache math

### 4.1 Prefill FLOPs and Tensor Core compute ceilings

Per prefill token, dense linear trunk FLOPs equal `2 * (P_attn + P_mlp)`:
- **Attention linears (`q, k, v, gate, o` x 52):** `2 * 4.4302B = 8.860 GFLOPs/tok` (`17.61%`)
- **SwiGLU MLP (`gate, up, down` x 52):** `2 * 20.7335B = 41.467 GFLOPs/tok` (`82.39%`)
- **Total linear trunk:** **`50.327 GFLOPs/tok`** (`53.017 GFLOPs/tok` if `lm_head` runs on every token; standard prefill evaluates `lm_head` only on the final token).

| Prefill compute mode | Attention TC rate | FFN TC rate | Linear-only roof (`tok/s`) | `4K` roof w/ SDPA (`tok/s`) | `32K` roof w/ SDPA (`tok/s`) | `128K` roof w/ SDPA (`tok/s`) | `1M` roof w/ SDPA (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16 (`cuBLASLt` / PTX `HMMA`)** | `110.39` / `124.34 TF` | `110.39` / `124.34 TF` | `2,193` / `2,471` | `2,133` | `2,004` | `1,683` | `676` |
| **FP8 (`cuBLASLt` / PTX `QMMA`)** | `212.34` / `246.84 TF` | `212.34` / `246.84 TF` | `4,219` / `4,905` | `3,989` | `3,572` | `2,666` | `794` |
| **NVFP4 QAD Mixed (BF16 attn + FP4 FFN)** | `110.39 TF` (`W4A16`) | `368.57 TF` (`W4A4`) | **`5,188`** | **`4,863`** | **`4,240`** | **`3,021`** | **`822`** |
| **NVFP4 QAD Mixed (FP8 attn + FP4 FFN)** | `212.34 TF` (`W4A8`) | `368.57 TF` (`W4A4`) | **`6,484`** | `5,984` | `5,069` | `3,419` | `848` |
| **NVFP4 Full W4A4 (`cuBLASLt` / `OMMA.SF`)** | `368.57` / `491.82 TF` | `368.57` / `491.82 TF` | `7,323` / `9,772` | `6,694` | `5,567` | `3,640` | `862` |

*SDPA FLOPs assumption:* `39` SWA layers (`W = 2048`) cap at `<= 1.309 GFLOPs/tok` O(1) (`W * (1 - W / (2L))` causal average), while `13` full NoPE layers contribute `13 * 4 * 32 * 128 * (L/2) = 106,496 * L` FLOPs/tok (BF16 `HMMA` `110.39 TFLOPS`). Thus SDPA is only **`2.74%`** of FLOPs at `4K` (`1.42 GF/tok`), **`8.64%`** at `32K` (`4.76 GF/tok`), **`23.26%`** at `128K` (`15.26 GF/tok`), **`36.73%`** at `256K` (`29.22 GF/tok`), and **`69.18%`** at `1M` (`112.98 GF/tok`).

### 4.2 Arithmetic intensity crossover batch size (`B*`)

For dense projections with weight storage `b_w` bytes/param, arithmetic intensity at batch/verify token count `B` is `AI(B) = 2B / b_w` FLOPs/byte. Setting `AI(B*) = TFLOPS / 254.92 GB/s`:

| Precision regime | Bytes/param `b_w` | Ridge point (`cuBLASLt` .. PTX) | Crossover `B*` (`cuBLASLt`) | Crossover `B*` (PTX peak) | Implication for decode & DFlash-2 verify |
|---|---:|---:|---:|---:|---|
| **BF16 (`W16A16`)** | `2.0000` | `433.0 .. 487.8 F/B` | `433` | `488` | Purely BW-bound through `M = 256+` |
| **FP8 (`W8A8`)** | `1.0000` | `833.0 .. 968.3 F/B` | `417` | `484` | Purely BW-bound through `M = 256+` |
| **NVFP4 `W4A16` (BF16-TC)** | `0.5625` | `433.0 .. 487.8 F/B` | **`122`** | **`137`** | Attention verify (`M = 16..64`) stays BW-bound |
| **NVFP4 `W4A8` (FP8-TC)** | `0.5625` | `833.0 .. 968.3 F/B` | **`234`** | **`272`** | `c16/c32` batched verify stays BW-bound |
| **NVFP4 `W4A4` (FP4-TC)** | `0.5625` | `1,445.8 .. 1,929.3 F/B` | **`407`** | **`543`** | FFN verify (`M = 16..256`) stays BW-bound; prefill chunks `C >= 1024` saturate `OMMA.SF` |

### 4.3 Exact 1M (`1,048,576`) context KV cache math

Muse-Glimmer-1.5-30B uses **`13` full-attention NoPE layers** (`layer_idx in {3, 7, 11, ..., 51}`) and **`39` sliding-window layers** (`W = 2048`), all with **`H_kv = 2`, `D = 128`** (`512` K+V elements per token per layer):

- **Per token per layer (`512` elements):**
  - BF16: `512 * 2 B = 1,024 B` (`1.00 KiB`)
  - FP8 (1B/elem, no group scale): `512 B` (`0.50 KiB`; group-32 with FP32 scales = `576 B`)
  - **Official QAD NVFP4 (`1x16` block UE4M3, no global scale):** `512 * 0.5625 B = 288 B` (`256 B` FP4 + `32 B` UE4M3 scales)
  - Official QAD INT4 (`group_size = 32`, FP16 scale + zp): `512 * 0.625 B = 320 B`
- **39 SWA-2048 layers (fixed `O(1)` memory regardless of sequence length!):**
  - BF16: `39 * 1,024 B * 2,048 = 81,788,928 B` = **`78.00 MiB`** (`0.076 GiB`) per session!
  - FP8: **`39.00 MiB`** per session.
- **13 Full NoPE layers (`O(L)` scaling up to `1,048,576` tokens):**

| Context length `L` | BF16 full (`13L`) + BF16 SWA (`39L`) | FP8 full (`13L`) + BF16 SWA (`39L`) | **Hybrid NVFP4 full (`13L`) + BF16 SWA (`39L`)** | INT4 `g32` full (`13L`) + BF16 SWA (`39L`) |
|---|---:|---:|---:|---:|
| `8K` (`8,192`) | `0.102 + 0.076 = 0.178 GiB` | `0.051 + 0.076 = 0.127 GiB` | **`0.029 + 0.076 = 0.105 GiB`** | `0.032 + 0.076 = 0.108 GiB` |
| `32K` (`32,768`) | `0.406 + 0.076 = 0.482 GiB` | `0.203 + 0.076 = 0.279 GiB` | **`0.114 + 0.076 = 0.190 GiB`** | `0.127 + 0.076 = 0.203 GiB` |
| `128K` (`131,072`) | `1.625 + 0.076 = 1.701 GiB` | `0.813 + 0.076 = 0.889 GiB` | **`0.457 + 0.076 = 0.533 GiB`** | `0.508 + 0.076 = 0.584 GiB` |
| `256K` (`262,144`) | `3.250 + 0.076 = 3.326 GiB` | `1.625 + 0.076 = 1.701 GiB` | **`0.914 + 0.076 = 0.990 GiB`** | `1.016 + 0.076 = 1.092 GiB` |
| **`1M` (`1,048,576`)** | **`13.000 + 0.076 = 13.076 GiB`** | **`6.500 + 0.076 = 6.576 GiB`** | **`3.656 + 0.076 = 3.732 GiB`** | **`4.063 + 0.076 = 4.139 GiB`** |

### 4.4 Long-context KV read impact on plain NVFP4 `c1` decode (`W_act = 14.914 GB`)

| Context length `L` | BF16 KV read / roof (`tok/s`) | FP8 global + BF16 SWA read / roof (`tok/s`) | **Hybrid NVFP4 global + BF16 SWA read / roof (`tok/s`)** | Retention vs `ctx = 0` (`17.03`) |
|---|---:|---:|---:|---:|
| `0` | `0.00 GB` / `17.03` | `0.00 GB` / `17.03` | `0.00 GB` / **`17.03`** | `100.0%` |
| `32K` | `0.52 GB` / `16.46` | `0.30 GB` / `16.69` | `0.20 GB` / **`16.80`** | `98.6%` |
| `128K` | `1.83 GB` / `15.18` | `0.95 GB` / `16.01` | `0.57 GB` / **`16.40`** | `96.3%` |
| `256K` | `3.57 GB` / `13.75` | `1.83 GB` / `15.18` | `1.06 GB` / **`15.90`** | `93.4%` |
| **`1M`** | `14.04 GB` / `8.79` | `7.06 GB` / `11.57` | **`4.01 GB` / `13.43`** | **`78.9%`** |

Hybrid NVFP4/BF16 KV cuts `1M` KV bandwidth traffic **`3.5x`** (`4.01` vs `14.04 GB/tok`), preserving `78.9%` of short-context decode speed at 1M tokens (`13.43 tok/s` plain; `~47–94 tok/s` with DFlash-2).

### 4.5 Total GB10 UMA memory budget (`112.0 GiB` operational cap / `119.63 GiB` physical)

Workspace + CUDA runtime + `d_phase_arena` (`C = 2048` prefill scratch + `64 MiB` cuBLASLt + graphs + drafter KV) is budgeted conservatively at `2.50 GiB`:

| Deployment scenario | Model weights (`text+vis`) | DFlash-2 drafter | KV cache pool | Workspace & runtime | **Total UMA (`GiB`)** | **Headroom under `112.0 GiB`** |
|---|---:|---:|---:|---:|---:|---:|
| BF16 + `128K` BF16 KV (`c1`) | `55.46 GiB` | `0.00 GiB` | `1.70 GiB` | `2.50 GiB` | **`59.66 GiB`** | `52.34 GiB` |
| BF16 + `1M` BF16 KV (`c1`) | `55.46 GiB` | `0.00 GiB` | `13.08 GiB` | `2.50 GiB` | **`71.04 GiB`** | `40.96 GiB` |
| NVFP4 + DFlash-2 + `1M` BF16 KV (`c1`) | `16.21 GiB` | `1.77 GiB` | `13.08 GiB` | `2.50 GiB` | **`33.55 GiB`** | `78.45 GiB` |
| **Canonical: NVFP4 + DFlash-2 + `1M` Hybrid NVFP4/BF16 KV (`c1`)** | **`16.21 GiB`** | **`1.77 GiB`** | **`3.73 GiB`** | **`2.50 GiB`** | **`24.21 GiB`** | **`87.79 GiB`** |
| Canonical + `c16 @ 32K` (`512K` active KV) | `16.21 GiB` | `1.77 GiB` | `3.05 GiB` | `2.50 GiB` | **`23.52 GiB`** | `88.48 GiB` |
| Canonical + `c32 @ 32K` (`1M` active KV) | `16.21 GiB` | `1.77 GiB` | `6.09 GiB` | `2.50 GiB` | **`26.57 GiB`** | `85.43 GiB` |
| Canonical + `c16 @ 128K` (`2M` active KV) | `16.21 GiB` | `1.77 GiB` | `8.53 GiB` | `2.50 GiB` | **`29.01 GiB`** | `82.99 GiB` |
| Canonical + `c32 @ 128K` (`4M` active KV) | `16.21 GiB` | `1.77 GiB` | `17.06 GiB` | `2.50 GiB` | **`37.54 GiB`** | `74.46 GiB` |
| INT4 + DFlash-2 + `1M` Hybrid INT4/BF16 KV (`c1`) | `14.90 GiB` | `1.68 GiB` | `4.14 GiB` | `2.50 GiB` | **`23.22 GiB`** | `88.78 GiB` |

Every single configuration — even unquantized BF16 at 1M context (`71.04 GiB`) and canonical NVFP4 + DFlash-2 serving `32` concurrent `128K` sessions (`37.54 GiB`) — sits far below the `112.0 GiB` GB10 cap. Backed by zero-`-lcuda` `VmmSlab` demand-paged KV (`src/core/vmm_slab.h`), idle server UMA stays at `~20.5 GiB` even with `1M` VA reserved.

---

## 5. Axis 3: Concurrent serving saturation (`c4` to `c32`) and top bottlenecks

Because a dense model amortizes the exact same `14.914 GB` of weights across all `B` concurrent requests (weight amortization ridge `B* = 122..407`), aggregate decode throughput scales almost linearly with concurrency `B`, and batched DFlash-2 stacks speculative acceptance on top up to `M = B * (K + 1) <= 64`:

### 5.1 Concurrent NVFP4 decode ceilings (`4K` context/slot, Hybrid NVFP4/BF16 KV = `97.1 MB/slot`)

| Concurrency | Plain NVFP4 (`K = 0`) agg / per-user (`tok/s`) | Batched DFlash-2 tier (`K`, `M = B(K+1)`, assumed `tau`) | Batched DFlash-2 agg / per-user (`tok/s`) | Regime |
|---|---:|---|---:|---|
| `c1` | `16.9` / `16.9` | `K = 15` (`M = 16`, `tau = 6.0`) | **`88.8`** / `88.8` | BW-bound |
| `c4` | `66.4` / `16.6` | `K = 15` (`M = 64`, `tau = 5.5`) | **`320.3`** / `80.1` | BW-bound |
| `c8` | `129.5` / `16.2` | `K = 7` (`M = 64`, `tau = 4.5`) | **`512.7`** / `64.1` | BW-bound |
| `c16` | `246.8` / `15.4` | `K = 3` (`M = 64`, `tau = 2.8`) | **`611.5`** / `38.2` | BW-bound |
| `c32` | `451.2` / `14.1` | `K = 1` (`M = 64`, `tau = 1.7`) | **`685.5`** / `21.4` | BW-bound |
| `c64` | `770.1` / `12.0` | Plain (`K = 0`, `M = 64`) | `770.1` / `12.0` | BW-bound |

### 5.2 Top four bottlenecks to attack in priority order

1. **Weight format & `cudaMalloc` residency (`3.55x` raw speedup):** Moving from BF16 (`53.02 GB`, `4.80 tok/s`) to native ModelOpt QAD NVFP4 (`14.91 GB`, `17.03 tok/s`) in `cudaMalloc` (never `mmap`/`cudaMallocManaged` `165 GB/s` cliff) is the mandatory foundation.
2. **DFlash-2 parallel speculative decoding (`3.5x` to `7.0x` multiplier):** On a dense 30B model (`u_M = 1.000`), DFlash-2 (`K = 15..16`, `1.9 GB` drafter + `64K` pruned draft shortlist + lossless Leviathan verify) turns `~15 tok/s` plain decode into `50–105+ tok/s` practical `c1` and `300+ tok/s` at `c4`.
3. **Dense MLP (`78.2%` bytes / `82.4%` FLOPs) & attention-gate fusion:** Fusing `QKVGate` (`[8704, 6656]`), SwiGLU `Gate+Up+SiLU` (`[39936, 6656]`), 4-norm/residual chains (including CenteredRMSNorm `eps = 1e-8`), `attn_out * sigmoid(gate)`, monotonic online-argmax `lm_head`, and SM121 `OMMA.SF.16864` Early-TMA prefill eliminates launch overhead and gigabytes of intermediate DRAM traffic.
4. **Hybrid NVFP4 Global / BF16 SWA `VmmSlab` KV cache:** Cuts `1M` KV memory `3.5x` (`13.08` -> `3.73 GiB`) and `1M` decode KV bandwidth `3.5x` (`14.04` -> `4.01 GB/tok`), enabling `1M` single-stream and `c32` multi-session serving with `lazy_graph_captures = 0`.

---

## 6. Disk and storage budget note

| Artifact pair | Disk footprint (SI GB) | Disk footprint (GiB) | Recommended role on GB10 |
|---|---:|---:|---|
| `Muse-Glimmer-1.5-30B` (BF16) | `59.55 GB` | `55.46 GiB` | Phase 1 reference parity oracle only (delete or offload after Phase 2 lock if space-constrained) |
| `Muse-Glimmer-1.5-30B-assistant` (BF16) | `5.50 GB` | `5.12 GiB` | Optional drafter parity oracle |
| **`Muse-Glimmer-1.5-30B-NVFP4` + `-assistant`** | **`17.40 + 1.90 = 19.30 GB`** | **`17.97 GiB`** | **Canonical GB10 production & serving pair** |
| `Muse-Glimmer-1.5-30B-INT4` + `-assistant` | `16.00 + 1.80 = 17.80 GB` | `16.58 GiB` | Reference only (not recommended on SM121 due to emulated INT4 MMA) |
| `Muse-Glimmer-1.5-30B-GGUF` (Q4_K + mmproj + draft) | `17.40 + 1.90 = 19.30 GB` | `17.97 GiB` | External `llama.cpp` cross-check only |

**Volume headroom warning:** The current root NVMe volume has **`~131 GiB` free** (`86%` used on a `917 GiB` volume). That comfortably accommodates BF16 (`55.5 GiB`) OR canonical NVFP4 + DFlash-2 (`18.0 GiB`), or both simultaneously (`73.5 GiB`, leaving `~57 GiB` for builds, tests, and `--kv-disk-dir` caches). **Do not download all checkpoint variants (BF16 + NVFP4 + INT4 + GGUF + ExecuTorch) at the same time**, as doing so would exhaust root disk headroom.
