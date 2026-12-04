# Technical Research & Optimization Blueprint: Qwen4-35B-A3B on NVIDIA DGX Spark (GB10)

> **Scope:** Deep technical synthesis of `Qwen/Qwen4-35B-A3B`, `antirez/ds4`, `sybil-solutions/inference-optimisation-skill`, and `karpathy/autoresearch`, producing a concrete architecture, roofline/ceiling analysis, and autonomous optimization blueprint for single-host inference on NVIDIA GB10 (DGX Spark, `sm_121a`, 128 GB unified LPDDR5X).

---

## 1. Exact Architecture Specification: `Qwen/Qwen4-35B-A3B`

Verified directly against Hugging Face metadata (`refs/qwen4-meta/config.json`, `api_model.json`, `model.safetensors.index.json`, `tokenizer_config.json`, `generation_config.json`, `README.md`, `README-tokenizer.md`) and cross-checked tensor-for-tensor against `antirez/ds4`'s `qwen4exp` implementation (`refs/ds4/ds4.c`, `ds4_qwen4_cuda.cuh`, `gguf-tools/qwen4_pack.py`, `qwen4_exp_convert.py`).

### 1.1 Model Identity & Key Discovery

**Every single tensor name and structural block in `Qwen/Qwen4-35B-A3B` (`model_type: "qwen4_moe"` / `"qwen4_moe_text"`) is architecturally identical to `Qwen3.8-Flash-Next` (`qwen4exp`), which `antirez/ds4` already implements on Metal and CUDA.** `Qwen4-35B-A3B` scales the widths down to clean powers of two (every key projection/expert/HC dimension is an exact multiple of 256!) and quadruples native context to **1,048,576 tokens**.

| Dimension / Feature | `Qwen3.8-Flash-Next` (in `ds4`) | **`Qwen/Qwen4-35B-A3B` (Target)** | Impact on Kernels / Quantization |
| --- | --- | --- | --- |
| `architectures` / `model_type` | `qwen4_exp` (`qwen4exp` GGUF) | `Qwen4MoeForConditionalGeneration` / `qwen4_moe` | Same graph, new shape entry + converter support |
| `num_hidden_layers` (trunk) | 48 (36 GDN + 12 QSA) | **40 (30 GDN + 10 QSA)** | 10 × `(3 × GDN → 1 × QSA)` |
| `hidden_size` (`E`) | 2560 | **2048** | Exact multiple of 16/32/128/256 |
| `vocab_size` (`V`) | 248,320 (padded) | **248,320** (padded) | Untied (`tie_word_embeddings: false`) |
| `max_position_embeddings` | 262,144 | **1,048,576 (1M native)** | Requires 32-bit positions & bounded QSA budget |
| `num_attention_heads` (`Hq`) | 24 | **16** | GQA ratio `Hq / Hkv = 8` (fits single 16-row TC tile!) |
| `num_key_value_heads` (`Hkv`) | 2 | **2** | Tiny KV cache: 20.48 KB/tok (FP16) across 10 layers |
| `head_dim` (`D`) | 256 | **256** | Matches `attention_group` TC kernel directly |
| Partial M-RoPE | `0.25` (`nrot=64`), `[11,11,10]`, `theta=1e7` | **`0.25` (`nrot=64`), `[11,11,10]`, `theta=1e7`** | Interleaved 3D M-RoPE (`mrope_interleaved: true`) |
| QSA Indexer | 4 Q heads, 1 K head, `Di=128`, `ratio=4`, `budget=2048` | **4 Q heads, 1 K head, `Di=128`, `ratio=4`, `budget=2048`** | 512 top-k blocks + up to 3 tail tokens |
| GDN (Linear Attention) | `Hk=16`, `Hv=48`, `D=128`, `conv=4` (`v_per_k=3`) | **`Hk=16`, `Hv=32`, `D=128`, `conv=4` (`v_per_k=2`)** | `conv_dim = 8192`, `v_dim = 4096`, `mamba_ssm_dtype = float32` |
| MoE | 512 experts, top-10 + 1 shared, `FF=640` | **256 experts, top-8 + 1 shared, `FF=512`** | **No 640→768 padding needed!** 512 divides 16/32/256 cleanly |
| Hyper-Connections (Gated Residual) | `hc_count=4`, `hc_lowrank=320` | **`hc_count=4`, `hc_lowrank=256`** | `hc_dim = 8192`; `hc_lowrank=256` divides 16/32/256 cleanly |
| PLE N-gram Embeddings | Layer 2 (idx 1), `dim=2560`, `row_dim=160`, 20M base, ~320M rows | **Layer 2 (idx 1), `dim=2048`, `row_dim=128`, 10M base, 160,003,584 rows** | 20.48B params (**40.96 GB BF16**) — fits in unified RAM on 128 GB GB10! |
| MTP (Speculative) | 1 full-attn layer (`hybrid: true`), shared emb | **1 full-attn layer (`hybrid: true`), shared emb** | 0.859B params (incl. 256 experts + QSA + HC) |
| Output gate / Act / Norm | `sigmoid`, `silu`, RMSNorm `eps=1e-6` | **`sigmoid`, `silu`, RMSNorm `eps=1e-6`** | `1 + weight` fold on specific norm tensors (see §1.3) |
| Vision Encoder | 27L ViT, `Ev=1152`, `FFv=4304`, `out=2560` | **27L ViT, `Ev=1152`, `FFv=4304`, `out=2048`** | `patch=16`, `temporal=2`, `merge=2`, `pos=2304` |
| Tokenizer / EOS | Qwen4 tiktoken; config EOS `248044`, gen EOS `248046` | **Qwen4 tiktoken (`encoding_qwen4.py`); PLE reset `248044`, gen EOS `[248046, 248044]`** | `trust_remote_code=True` reference; Jinja compat in `tokenizer-compat/` |

### 1.2 Exact Parameter Reconciliation (Zero Discrepancy)

Hugging Face `api_model.json` reports **`56,823,261,808` BF16 parameters + `35` I64 parameters = `56,823,261,843` total** (`113,646,523,896` bytes across 33 shards, 1,466 tensors). Analytical verification matches to the **exact single parameter**:

| Component | Exact Params | Share of Trunk | Active / Decode Token | Notes |
| --- | ---: | ---: | ---: | --- |
| `embed_tokens` (`248320 × 2048`) | 508,559,360 | 1.45% | Lookup only (4 KB) | Not a matmul; 1 row gather |
| `lm_head` (`248320 × 2048`, untied) | 508,559,360 | 1.45% | **508.56 M (15.3%)** | Huge decode bandwidth item! |
| Trunk Hyper-Connections (`40×2 + 1` mixers) | 343,023,616 | 0.98% | **343.02 M (10.3%)** | `down` + `up` + `inject` + `hc_norm` |
| Trunk GDN Linear Attention (30 layers) | 1,011,553,920 | 2.89% | **1,011.55 M (30.4%)** | `qkv(8192)`, `z(4096)`, `out(4096→2048)`, `a/b(32)`, `conv1d` |
| Trunk QSA Sparse Attention (10 layers) | 285,744,640 | 0.82% | **285.74 M (8.6%)** | `q(8192)`, `k(512)`, `v(512)`, `o(4096→2048)`, `idx_qk(640)` |
| Trunk PLE Dense (`layer 1` only) | 21,028,864 | 0.06% | **21.03 M (0.6%)** | `key_proj(8192×2048)`, `val_proj(2048×2048)`, conv, norms |
| Trunk MoE Shared Experts (40 layers) | 125,911,040 | 0.36% | **125.91 M (3.8%)** | `3 × 512 × 2048` + `shared_expert_gate(2048)` per layer |
| Trunk MoE Router (`40 × 256 × 2048`) | 20,971,520 | 0.06% | **20.97 M (0.6%)** | Keep in F32/BF16 |
| Trunk MoE Routed Experts (`40 × 256 × 3×512×2048`) | 32,212,254,720 | 91.94% | **1,006.63 M (30.3%)** | Only 8/256 (3.125%) active per token |
| **Subtotal: Trunk (excl. PLE table)** | **35,037,607,040** | **100.0%** | **3,323.42 M (3.323B)** | **53.7% dense, 30.3% routed, 15.3% LM head, 0.7% ctrl** |
| PLE N-gram Table (`160,003,584 × 128` BF16) | 20,480,458,752 | — | Lookup (16 rows = 4 KB) | 128 shards; `160,003,584 % 512 == 0` exact! |
| PLE Hash Metadata (I64) | 35 | — | Metadata | `layer_multipliers(3)` + `offsets(16)` + `vocab_sizes(16)` |
| MTP Layer (1 full-attn + MoE + HC + `eh_proj`) | 858,624,768 | — | 77.9 M / draft step | Plus draft LM head (full 508.6M vs pruned 32K = 67.1M) |
| Vision Encoder (`model.visual.*`, 27L) | 446,571,248 | — | Image turns only | 333 tensors |
| **Grand Total (Verified vs HF)** | **56,823,261,843** | — | — | **Exact match to HF `56,823,261,808 BF16 + 35 I64`** |

> **Critical Roofline Insight #1:** On `Qwen4-35B-A3B`, **dense projections (`1.785B`) + LM head (`0.509B`) account for 69.0% of all active parameters per decode token**, while routed experts (`1.007B`) are only **30.3%**. Quantizing only routed experts to 4-bit or 2-bit while leaving dense weights and LM head in 8-bit (as `ds4` currently does) leaves ~1.2 GB/token of unnecessary bandwidth traffic on the table!

### 1.3 Exact Mathematical & Numerical Details (Gotchas for Parity)

Every sub-block of `Qwen4-35B-A3B` has subtle conventions verified in `ds4.c`, `ds4_qwen4_cuda.cuh`, `qwen4_pack.py`, and `qwen4_pack_to_qwen4exp.py`:

1. **Zero-Centered RMSNorm (`1 + weight` fold):** The checkpoint stores offsets around 0 on these norm tensors, requiring `gamma = 1.0 + weight` (either folded at weight-pack time or applied in-kernel):
   - `hc_norm.weight`, `q_norm.weight`, `k_norm.weight`, `q_layernorm.weight`, `k_layernorm.weight`, `ple.norm_key.weight`, `ple.norm_query.weight`, `ple.norm_conv.weight`, `pre_fc_norm_embedding.weight`, `pre_fc_norm_hidden.weight`.
   - Note: `linear_attn.norm.weight` is standard RMSNorm (NOT `+1` folded; check against HF reference during parity validation!).
2. **4-Stream Hyper-Connections (`R` shape `[T, 4, 2048]`):**
   - Token embedding `e` is replicated across all 4 streams (`R[t, s, :] = e[t, :]` for `s ∈ 0..3`).
   - Before each sub-block (attention or MoE), grouped RMSNorm normalizes each stream `s` independently (`xn[s] = rmsnorm(R[s], hc_norm[s])`).
   - Low-rank mixing: `lo = W_down @ concat(xn)` (`[256]`), `gate_logits = W_up @ silu(lo / 4)` (`[4, 2048]`), `mixed = (1/4) * sum_s sigmoid(gate_logits[s]) * xn[s]` (`[2048]`).
   - Residual injection: `inj_logits = W_inject @ concat(xn)` (`[4]`), `inj[s] = 2 * sigmoid(inj_logits[s] / 4)`, then after block output `blk` (`[2048]`): `R[s] += inj[s] * blk`.
   - Final mixer (`model.language_model.hyper_connection_mixer.*`) has no `block_inject_weight`; it reduces `[4, 2048] → [2048]` right before `lm_head`.
3. **PLE N-gram Embeddings (Layer 1, 0-indexed):**
   - Maintained history `prev[0..2]`; reset at/before `ple_eos_id = 248044`.
   - For `n ∈ {2, 3}` (bigrams & trigrams), XOR-multiply hash `mixed = XOR_{j=0}^{n-1} (ctx[j] * layer_multipliers[j])`, and for each of `8` heads per `n` (16 heads total): `row[h] = (mixed % head_vocab_sizes[h]) + head_offsets[h]`.
   - Gather 16 BF16 rows of width `128` → concatenate into `ple_emb` (`[2048]`).
   - Project `key = ple.key_proj @ ple_emb` (`[4, 2048]`), `val = ple.value_proj @ ple_emb` (`[2048]`).
   - Per stream `s ∈ 0..3`: `dot = rmsnorm(key[s]) · rmsnorm(R[s]) / sqrt(2048)`, `gate = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))`, `gated[s] = gate * val`, `normed[s] = rmsnorm(gated[s])`.
   - Dilated depthwise causal conv1d (`K=4`, `dilation = ngram_size = 3`, history length `(4-1)*3 = 9` frames of `8192` floats): `R += gated + silu(conv1d(normed))`.
4. **Gated DeltaNet (30 Linear Attention layers, `il % 4 != 3`):**
   - Projections: `qkv = in_proj_qkv @ x` (`8192`: `2048 Q + 2048 K + 4096 V`), `z = in_proj_z @ x` (`4096`), `a = in_proj_a @ x` (`32`), `b = in_proj_b @ x` (`32`).
   - Causal depthwise conv1d (`K=4`, `history=3×8192`) + `silu` on `qkv`.
   - L2-normalize `q` (`16×128`, scaled by `1/sqrt(128)`) and `k` (`16×128`) with `eps=1e-6`.
   - Decay & beta: `decay[j] = exp(-exp(A_log[j]) * softplus(a[j] + dt_bias[j]))` (in `qwen4exp` GGUF, `ssm_a = -exp(A_log)` is precomputed!), `beta[j] = sigmoid(b[j])`.
   - **V-head ordering caveat:** Check HF vs `qwen4exp` tiled order (`v_per_k = Hv / Hk = 32 / 16 = 2`): in `ds4` GGUF, v-head `j` pairs with k-head `j % Hk` (reordered during conversion), whereas in HF safetensors v-heads `j` pair with `j // v_per_k`! Always verify against HF reference logits!
   - Recurrent state `S` (`[32, 128, 128]` **FP32**): `S *= decay`, `delta = (v - S^T k) * beta`, `S += k ⊗ delta`, `o = S^T q`.
   - Gated RMSNorm output: `o = rmsnorm(o, linear_attn.norm) * sigmoid(z)` (note: `output_gate_type: "sigmoid"`!), then `out_proj @ o` (`4096 → 2048`).
5. **Qwen Sparse Attention (10 Full Attention layers, `il % 4 == 3`, plus MTP layer):**
   - `q_proj` outputs interleaved `[Q, gate]` of size `2 × 16 × 256 = 8192`; `k_proj` (`512`), `v_proj` (`512`).
   - Per-head RMSNorm on `Q` and `K` (`head_dim=256`), then partial 3D M-RoPE on first `64` dims (`mrope_section=[11,11,10]`, `theta=10,000,000`).
   - **Indexer:** `index_qk_proj` outputs `4×128` Q + `1×128` K. Raw indexer K is mean-pooled over blocks of `compress_ratio = 4` tokens, then RMSNorm (`k_layernorm`) + partial M-RoPE (`64` dims) at block's first token position `4*b`. Indexer Q gets `q_layernorm` + M-RoPE. Block score = `sum_{h=0}^3 max(0, q_i[h] · k_block[b])`.
   - When `n_complete_blocks <= 512` (`pos < 2052`), attend **densely** over `0..pos`. Otherwise select exact top-`512` blocks (tie-break lower index first) → expand to `2048` tokens + current incomplete tail (`1..3` tokens).
   - Output gating: `o = attn_out * sigmoid(gate)`, then `o_proj @ o` (`4096 → 2048`).
6. **MoE (All 40 trunk layers + MTP layer):**
   - Router: `logits = gate @ x` (`[256]`), `probs = softmax(logits)` (FP32), select top-`8` experts, **renormalize** selected 8 weights to sum to 1.0.
   - Routed experts: SwiGLU (`silu(gate) * up`) with `FF = 512`, `down` to `2048`, weighted sum over 8 slots.
   - Shared expert: SwiGLU (`FF = 512`), gated by scalar `sigmoid(shared_expert_gate · x)`, added to routed output, then HC-injected into `R`.
7. **Built-in MTP (1 layer):**
   - Input: `e_norm = rmsnorm(embed(next_tok), pre_fc_norm_embedding)` (`[2048]`), `h_norm = rmsnorm(R_trunk_flat, pre_fc_norm_hidden)` (note RMS computed over all `4×2048` elements!), projected via `fc_embedding` (`2048×2048`) and `fc_hidden` (`2048×2048` applied per HC stream and summed with `fc_embedding` output — see `mtp_stage`/`mtp_combine` in `ds4_qwen4_cuda.cuh:1392-1414`) to form 4-stream `mtp_R`.
   - Passes through 1 QSA + MoE layer (with its own KV/indexer cache) and `mtp.hyper_connection_mixer` → shared `lm_head`.
   - Same single MTP layer can be chained recursively (`k = 1, 2, 3+` drafts).

---

## 2. Roofline & Theoretical Ceilings on NVIDIA GB10 (DGX Spark)

> **Rule from `inference-optimisation-skill`:** *Never trust spec sheets alone — benchmark actual D2D copy bandwidth and 4096³/8192³ GEMM TFLOPS on the target GB10 before locking `THEORY.md`.* Below we bracket the GB10's 273 GB/s LPDDR5X spec alongside a realistic **230 GB/s (~84%) measured effective bandwidth** prior.

### 2.1 Memory Footprint & Unified-RAM Budget (128 GB Total)

| Precision Scheme | Trunk (excl. PLE) | + MTP | + Resident BF16 PLE (40.96 GB) | Free for KV / Runtime | Max 1M-ctx Streams (FP16 / FP8 KV) |
| --- | ---: | ---: | ---: | ---: | --- |
| BF16 (native) | 70.08 GB | 71.79 GB | 112.75 GB (too tight) | ~56 GB (PLE on SSD) | 2 / 4 (PLE on SSD) |
| FP8 (all linears) | 35.91 GB | 36.78 GB | 77.74 GB | ~50 GB | 1–2 / 3–4 |
| Q8_0 dense + MXFP4 exp (`ds4`-style) | 20.66 GB | 21.14 GB | 62.10 GB | ~66 GB | 2 / 5 |
| FP8 dense + NVFP4/Q4_K exp | 21.50 GB | 22.01 GB | 62.97 GB | ~65 GB | 2 / 5 |
| **NVFP4 (dense + exp) + FP8 LM head** | **20.70 GB** | **21.18 GB** | **62.14 GB** | **~66 GB** | **2 / 5** |
| **NVFP4 all (incl. LM head)** | **20.47 GB** | **20.96 GB** | **61.92 GB** | **~66 GB** | **2 / 5** |
| `ds4` Q2 (`Q8` dense + `IQ2_XXS`/`Q2_K` exp) | 12.61 GB | 12.89 GB | 53.85 GB | ~74 GB | 3 / 6 |

- **Recurrent State per Stream (FP32, fixed):** `66.16 MB` (`62.91 MB` GDN state across 30 layers + `2.95 MB` GDN conv + `0.29 MB` PLE conv). Read + write per decode step = **`132.32 MB`**.
- **KV + Indexer Cache (10 trunk QSA layers):**
  - **FP16 KV + FP16 block keys:** `21,120 B/tok` → `0.69 GB` @ 32K, `2.77 GB` @ 128K, **`22.15 GB` @ 1M**.
  - **FP8 KV + FP16 block keys:** `10,880 B/tok` → `0.36 GB` @ 32K, `1.43 GB` @ 128K, **`11.41 GB` @ 1M**.
  - **QSA Decode Bandwidth Cap:** Because `indexer_budget = 2048`, max KV read per decode token at **any context ≥ 2048** is capped at **`41.94 MB` (FP16)** or **`20.97 MB` (FP8)**! Only indexer block keys grow with context (`21 MB` @ 32K, `84 MB` @ 128K, `671 MB` @ 1M).
- **PLE N-gram Table Strategy:** At `40.96 GB` BF16, keeping PLE resident in unified RAM (or `mmap` + warm OS page cache) leaves **~66 GB free** with a 4-bit trunk and completely eliminates the ~0.3–1.5 ms/token latency of 16 random NVMe `pread` calls! Even better: on unified-memory GB10, mapping PLE into GPU-accessible pinned/managed memory lets a tiny CUDA kernel gather all 16 rows **directly inside the decode CUDA Graph** with zero host roundtrip.

### 2.2 Single-User Decode Ceilings (c1, Short Context, No Speculation)

| Quantization Scheme | Active Weights / tok | + Recurrent State R/W | Ceiling @ 230 GB/s | Ceiling @ 273 GB/s | Quality / Hardware Fit on GB10 (`sm_121a`) |
| --- | ---: | ---: | ---: | ---: | --- |
| BF16 (native) | 6.647 GB | 6.779 GB | **33.9 tok/s** | 40.3 tok/s | Lossless reference |
| FP8 (all linear) | 3.379 GB | 3.512 GB | **65.5 tok/s** | 77.7 tok/s | Near-lossless; native Blackwell FP8 TCs |
| Q8_0 dense + MXFP4 exp (`ds4` Q4) | 3.063 GB | 3.196 GB | **72.0 tok/s** | 85.4 tok/s | High quality; wastes bandwidth on 8-bit dense |
| FP8 dense + NVFP4/Q4_K exp | 2.929 GB | 3.061 GB | **75.1 tok/s** | 89.2 tok/s | Very safe quality; native Blackwell FP8+FP4 |
| `ds4` Q2 (Q8 dense + IQ2/Q2 exp) | 2.812 GB | 2.944 GB | **78.1 tok/s** | 92.7 tok/s | Worst quality/speed ratio (dense still Q8!) |
| **NVFP4 (dense + exp) + FP8 LM** | **2.130 GB** | **2.262 GB** | **101.7 tok/s** | **120.7 tok/s** | **Sweet spot:** FP8 LM head preserves logits; native `sm_121a` FP4 |
| **NVFP4 all (incl. LM head)** | **1.902 GB** | **2.034 GB** | **113.1 tok/s** | **134.2 tok/s** | Max c1 speed; test LM head quality (or Q6/FP8) |

> **Key Takeaway:** Moving dense weights (GDN + QSA + HC + Shared = 1.79B active params) from 8-bit to 4-bit (**NVFP4/MXFP4**) is a **+41% theoretical c1 ceiling jump** (`72 → 102 tok/s`)—far larger than compressing routed experts from 4-bit to 2-bit (`72 → 78 tok/s`, only +8%) while preserving vastly better model quality!

### 2.3 Speculative Decoding (MTP) Ceilings on GB10

With `top_k/n_experts = 8/256`, verifying `k+1` tokens reads `1 - (1 - 8/256)^(k+1)` of routed experts (`6.15%` for `k=1`, `9.08%` for `k=2`, `11.92%` for `k=3`), while dense weights + LM head are amortized across `a` accepted tokens. **Pruning the draft LM head to top-32K tokens** cuts draft LM head reads by **7.6×** (lossless, since the target still verifies against all 248,320 tokens):

| Config (GB10 @ 230 GB/s eff. / 273 GB/s spec) | `k=0` (`a=1.0`) | `k=1, a=1.75` (Full LM) | `k=1, a=1.75` (**32K Draft LM**) | `k=2, a=2.30` (**32K Draft LM**) | `k=3, a=2.80` (**32K Draft LM**) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 dense + NVFP4 exp + FP8 LM | 75 / 89 | 96 / 114 | **108 / 128** | **120 / 142** | **127 / 151** |
| **NVFP4 (dense+exp) + FP8 LM** | **102 / 121** | 120 / 142 | **138 / 164** | **148 / 176** | **154 / 182** |
| **NVFP4 all (incl. LM)** | **113 / 134** | 138 / 164 | **151 / 179** | **161 / 192** | **166 / 197** |

### 2.4 Prefill Compute & Bandwidth Ceilings

Active prefill linear params = `2.813B` → `5.626 GFLOPs/tok`. Adding GDN (`0.110 GFLOPs/tok`), QSA attention (capped at `0.336 GFLOPs/tok` for `L ≥ 2048`), and QSA indexer (`1,280 × L FLOPs/tok`):

| Context `L` | Total GFLOPs / tok | Practical Ceiling @ 50 TF eff. (FP16) | @ 100 TF eff. (FP8) | @ 200 TF eff. (FP4) |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 5.99 | ~8,340 tok/s | ~16,690 tok/s | ~33,370 tok/s |
| 32,768 | 6.10 | ~8,190 tok/s | ~16,385 tok/s | ~32,770 tok/s |
| 131,072 | 6.24 | ~8,020 tok/s | ~16,030 tok/s | ~32,070 tok/s |
| 262,144 | 6.41 | ~7,805 tok/s | ~15,610 tok/s | ~31,220 tok/s |
| 1,048,576 | 7.41 | ~6,745 tok/s | ~13,490 tok/s | ~26,980 tok/s |

*(Note: Prefill chunk size `C` also faces a routed-expert weight-loading floor: reading all 256 FP4 experts = `18.12 GB` takes `~79 ms` at 230 GB/s, so `C ≥ 2048–4096` is essential both to amortize expert loads and to give each expert `64–128` rows for Blackwell Tensor Core tiles.)*

---

## 3. Deep Analysis of Reference Repositories

### 3.1 `antirez/ds4` (Baseline Ad-Hoc Inference Engine)

- **Language & Architecture:** Self-contained flat **C99 + CUDA (`.cu`/`.cuh`) + Objective-C/Metal + ROCm** codebase with zero external framework dependencies (only `libcudart`, `libcublas`, `libm`, `pthread`).
  - Core files: `ds4.c` (~89K LOC: GGUF loader, tokenizer, CPU reference, Metal/CUDA graph orchestration, session/KV checkpointing), `ds4_cuda.cu` (~36K LOC: DeepSeek/GLM CUDA runtime, Blackwell MXFP4 indexer, aligned SoA weight server), `ds4_qwen4_cuda.cuh` (2,356 LOC: complete Qwen4 CUDA kernels), `cuda/mmq/` (~11K LOC vendored `llama.cpp` MMQ/MMVQ/repack kernels + 600-LOC C ABI shim `ds4_mmq.h`).
  - Tools: `gguf-tools/qwen4_exp_convert.py`, `qwen4_native_ngrams.py`, `qwen4_pack.py`, `ds4-bench`, `ds4-server` (OpenAI/Anthropic HTTP API), `ds4-eval`.
- **DGX Spark Build (`Makefile`):** `make cuda-spark` compiles with:
  ```makefile
  -gencode arch=compute_121a,code=sm_121a -DDS4_CUDA_HAVE_MXF4=1 -O3 -g -lineinfo --use_fast_math
  ```
- **Quantization Formats Supported:** `F32(0)`, `F16(1)`, `Q4_0(2)`, `Q8_0(8)`, `Q2_K(10)`, `Q4_K(12)`, `IQ2_XXS(16)`, `BF16(30)`, `MXFP4(39)`.
- **Weight Loading:** `mmap`-backed GGUF with `cuda_resolve_weight_ptr` uploading resident spans to device memory; PLE n-gram table unmapped from resident region (`model_unmap_qwen_ngrams`) and read via `pread` (16 threads sorted by row offset for batch reads); DeepSeek path also has aligned-SoA repacking (`ds4_repack.cu`) to eliminate unaligned 66B/84B/34B block loads.
- **Recorded DGX Spark Performance (in `docs/QWEN38_FLASH_NEXT.md` & `docs/DGX_SPARK.md`):**
  - Qwen3.8-Flash-Next (48L, H=2560, 512E top-10): **Q2 = 22.6 tok/s decode, 516–745 tok/s prefill**; **Q4 = 21.2 tok/s decode, 513–755 tok/s prefill** (single Spark, no MTP; with MTP on prose: 17.1 → 19.9 tok/s).
  - DeepSeek V4 Flash Q2 on single Spark: **18–19.7 tok/s** ordinary, **31–44 tok/s** with DSpark.

#### Critical Performance Bottlenecks in `ds4_qwen4_cuda.cuh` (Why It's Only ~22 tok/s Today!)

Inspecting every kernel in `refs/ds4/ds4_qwen4_cuda.cuh` exposes **seven specific, massive optimization gaps** on GB10:

| # | Bottleneck in `ds4_qwen4_cuda.cuh` | Current Implementation | Why It Hurts on GB10 | Target Fix |
| --- | --- | --- | --- | --- |
| 1 | **Zero CUDA Graphs** | Host loops over 40 layers launching ~15–20 kernels/layer (~650 launches/token) + `cudaStreamSynchronize` + 1 MB logits D2H copy | Massive host dispatch overhead on Grace ARM cores + GPU bubbles between tiny kernels | **Full-step CUDA Graph capture** for `T=1` decode and `T=2,3,4` MTP verify; GPU-side argmax/sampling (`argmax` kernel already exists!) |
| 2 | **Naive Decode GEMV (`matvec_q8`, `moe_mv`)** | Scalar-dequantize FP32 inner loop (`uint16_t` loads in Q8, nibble-by-nibble scalar decode in MXFP4/Q4_K), NOT wired to `ds4_mmq`/`mmvq`! | Poor memory coalescing, no 128-bit `ld.global.v4.u32` vectorized loads, no `dp4a` / Blackwell FP4 instructions, low bandwidth utilization (~40–50%) | Vectorized 128-bit coalesced **NVFP4/MXFP4/FP8/Q4_K decode GEMV** + **fused MoE gate+up+SwiGLU** + **fused MoE down+weighted-reduce+HC-combine** (eliminates intermediate `part` tensor traffic!) |
| 3 | **8-bit Dense Weights + 8-bit LM Head** | `qwen4_exp_convert.py` defaults to Q8_0 for GDN, QSA, Shared, LM head, F16 for HC | **69% of active decode params stay at 1.06–2.0 B/param**, wasting ~1.1–1.2 GB/tok of LPDDR5X bandwidth | Quantize GDN/QSA/Shared (and selectively HC / LM head) to **NVFP4 / MXFP4 / FP8** (validate exact logit parity/PPL) |
| 4 | **3-Pass FP16 cuBLAS Prefill (`dense_q8_blas`)** | Unpacks Q8_0 weights into `wh` + `wl` (two FP16 buffers) and activations into `xh` + `xl`, running **3× cuBLAS FP16 GEMMs** per projection | **3× redundant GEMM compute + extra unpacking bandwidth** on every dense projection during prefill | Single-pass **cuBLASLt FP8 / NVFP4 / MXFP4** (or `ds4_mmq` INT8 `dp4a` Tensor Core) GEMMs! |
| 5 | **Naive SMEM WMMA MoE Prefill (`matrix_half_tile`)** | Dequantizes weights elementwise (`value4`) into FP16 SMEM every K-step, runs `nvcuda::wmma` FP16 | Wastes Blackwell's native **FP4 (`mma.sync` / `tcgen05`) & FP8 Tensor Cores**; ~3–5× slower than native grouped FP4/FP8 GEMM | **Blackwell `sm_121a` native MXFP4/NVFP4 grouped MoE GEMM** (CUTLASS / `cublasLt` / `ds4_mmq` SoA) |
| 6 | **Sequential GDN Prefill (`gdn_scan`)** | Loops `for (t = 0; t < T; t++)` sequentially inside 1 warp per state row (`ds4_qwen4_cuda.cuh:1694`) | During an 8192-token prefill, `gdn_scan` executes 8192 serial steps per layer instead of Tensor Core matmuls! | **Chunkwise parallel Gated DeltaNet** (WY representation, chunk=64) using Tensor Core GEMMs for prefill; keep fused warp-scan for `T ≤ 8` decode! |
| 7 | **Synchronous Host PLE `pread` on Linux** | `#ifndef __APPLE__ const bool ple_overlap = false;` (`ds4.c:61373`) — blocks CPU before launching layer 0! | Adds random NVMe seek latency to every decode step & breaks CUDA Graph capture | Keep 40.96 GB PLE table **resident/mmap'd in unified memory** + run `qwen4_ple_step` + BF16 row gather in a **CUDA kernel** inside the graph! |

- **Additional `ds4` gaps to fix:** No CUDA multi-session decode batching (ordered fallback only), no FP8 KV cache option (FP16 only), `idx_score` runs unvectorized warp loops instead of FP16/BF16 Tensor Core GEMM for prefill, and `hc_combine_norm_tensor` in CUDA (`ds4_qwen4_cuda.cuh:2205`) still does an unnecessary `cudaMemcpyAsync` + two separate kernels instead of a fused single-pass kernel!

#### Adapt/Fork `ds4` vs. Build Standalone Engine?

**Recommendation: Build a lean, dedicated C/CUDA Qwen4-35B-A3B engine (either a stripped single-model fork of `ds4`'s Qwen4 path or a clean-room C/CUDA engine directly mirroring `ds4_qwen4_cuda.cuh` + `ds4.c` as its bit-exact reference oracle).**
- **Why NOT carry all 130K LOC of full `ds4`:** `ds4.c` (89K LOC) + `ds4_cuda.cu` (36K LOC) + `ds4_metal.m` (2.6 MB) carry huge complexity for DeepSeek V4/V4.1, GLM 5.2/5.3, RDMA TP, SSD expert streaming, Metal, and ROCm. Carrying all of that slows compilation (`nvcc`), obscures the hot loop for autonomous iteration (Karpathy's `autoresearch` works best on a compact, focused mutable target!), and prevents clean CUDA Graph capture (which `ds4`'s `ds4_gpu_tensor_view` malloc/free per step breaks!).
- **Why mirror `ds4_qwen4_cuda.cuh` + direct Safetensors/quantized-pack loader:**
  1. **Direct Safetensors loading (with one-time local NVFP4/MXFP4/FP8 quantized pack cache)** avoids needing a `llama.cpp` checkout (`qwen4_exp_convert.py`) and lets us control exact weight layouts (e.g., 16-byte aligned NVFP4/MXFP4 blocks, `gate_up` fused interleaved rows, pruned 32K draft LM head table).
  2. **Zero dynamic allocations in forward pass:** Pre-allocate fixed device buffers for `T=1`, `T=2..4` (MTP), and `T=chunk` (prefill) so the ENTIRE 40-layer forward + PLE gather + sampling is capturable as a **single CUDA Graph** per decode mode!
  3. **Use `refs/ds4` (and HF BF16) as the numerical ground-truth reference:** `ds4.c`'s CPU reference (`qwen4_ref_*`, lines 70212–70500) gives exact equations for every layer to unit-test every custom CUDA kernel before running full-model benchmarks.

---

### 3.2 `sybil-solutions/inference-optimisation-skill` (Optimization Methodology & Playbook)

Core principles extracted from `SKILL.md`, `references/{ceilings,methodology,levers,gotchas,publishing}.md`, and `scripts/{bench,ceiling,mem,queue}.py/sh`:

1. **Ceilings First (`THEORY.md`):**
   - Measure real hardware first: large D2D device copy for bandwidth, 4096³ and 8192³ GEMMs (BF16/FP8/FP4) for sustained compute & thermal throttling.
   - Compute exact theoretical ceilings from actual checkpoint tensor byte sizes (not `params × bits`), reporting progress as `% of practical ceiling`.
2. **Non-Negotiable Measurement Ground Rules:**
   - **One change per experiment** with its own config/commit derived from current best.
   - **Noise control (±5–10% drift is normal):** Take **≥6 decode samples** per run and use the **median**; use a **fixed, seeded prompt panel** (never random prompts, which swing MTP acceptance wildly); **interleave controls (`control → candidate → control`)** and accept only if the candidate beats **both** neighbouring controls on target metric and regresses nothing by >3%. Repeat surprising wins.
   - **Count tokens properly:** Always use tokenizer / server `usage` stats (never streamed SSE chunk counts, which under-report MTP multi-token chunks). Size prefill prompts with the real tokenizer, build prompts before starting timers, and prepend unique random prefixes so prefix caching cannot distort cold prefill measurements.
   - **Fixed environment & serialization:** Idle host, no competing GPU jobs (serialize with `flock` queue), discard cold first/JIT runs, check clocks/thermals before & after.
   - **Unified Memory Accounting (CRITICAL on GB10 / DGX Spark!):** On unified-memory systems, GPU allocations bypass Linux cgroup `memory.stat` / `MemAvailable` heuristics. Measure **driver GPU residency (`nvidia-smi` / CUDA memory queries) + process anonymous RSS**, enforce a hard memory cap watchdog (leaving ≥4–8 GB headroom for OS on 128 GB Spark so the machine never livelocks), and drain requests gracefully before stopping servers.
   - **Verify Outputs, Not Just Speed:** Automatically flag looping output (repeated 8-gram shingle ratio > 0.5), NaNs/degenerate text, failed requests, and idle GPU. Remember a greedy spec-on vs spec-off divergence at a 0.016-nat top-2 tie is numerical reduction order (check logits at divergence point), not necessarily a bug.
3. **Prioritized Lever Order (Cheapest / Highest Payoff First):**
   1. **Persistent caches & eager loading:** Persist JIT/kernel/autotune/cublasLt caches; avoid slow mmap faults (use eager / pre-faulted loads or `MADV_WILLNEED`).
   2. **CUDA Decode Graphs:** Consistently **~2× c1 decode speedup** on their own.
   3. **Speculative Decoding (MTP):**
      - Prune the draft LM head vocabulary (e.g., top-32K tokens: measured **+14% to +27% c1 gain**, 100% lossless!).
      - Sweep draft length `k` per concurrency and context (`k=1` vs `2` vs `3` — measure per-step time AND acceptance per depth separately; `tok/s = a / step_time`).
      - Keep sampling/argmax on the GPU (+10% c1 gain by avoiding ~3 ms CPU roundtrip).
      - Ensure verify (`k+1` tokens) uses **decode-style attention** (routing verify to prefill attention caused 3.5 ms/1K-ctx slowdown!).
   4. **Quantization matching hardware native units:** On Blackwell (`sm_121a`), **NVFP4 / MXFP4** and **FP8** have native Tensor Core + bandwidth advantages; avoid software LUT codebooks (measured 4× slower than ALU/native decode).
   5. **Concurrency, Hybrid State & KV Sizing:** Size GDN/Mamba state slots deliberately (they cap concurrency before KV does on hybrid models!), verify prefix caching (`cached_tokens > 0`), and keep KV dtype fast (FP8 KV halves memory, but dequantize blocks to FP16 on the fly with LSE merge if native FP8 attention halves TFLOPS).
   6. **Prefill Optimization:** Tune chunk size (`2048–4096` compromise between throughput and decode stalls), use FP8/FP4 Tensor Core GEMMs, avoid padding cliffs in grouped MoE GEMMs (`M`-block sizing to reuse decoded weights), and profile by stage before writing custom kernels.
   7. **Kernel-Level ISA & Tile Tuning (after config levers plateau):** Tune thread/block counts & split-K specifically for **GB10's SM count** (defaults from H100/B200/PRO 6000 are oversized for GB10!), inspect SASS/PTX for register spills or non-coalesced loads, and validate every new kernel with a **4-level lossless check**: (1) weights bit-identical, (2) per-op/layer error vs FP64/FP32 reference across every served `M`, (3) CUDA graph vs eager parity, (4) full-model KL/NLL + top-1 agreement.
   - **Anti-patterns (know when to stop):** Under CUDA graphs, fusing tiny elementwise kernels rarely helps if 90% of time is inside the big GEMV/MoE kernels—profile first!
4. **Stability & Qualification Gates (Required Before Declaring a Winner):**
   - Long-context needle retrieval (3 random codes at spread depths at ~50% and ~85–100% of target context, answered exactly).
   - Concurrent full-length soak (if serving `N` streams).
   - 6 acceptance gates on a clean pinned build: Load, Chat, Reasoning (`<think>` separation), Tools round-trip, Long-context needle, Speed (first 30 s, server tokenizer).

---

### 3.3 `karpathy/autoresearch` (Autonomous Optimization Loop)

Core discipline extracted from `refs/autoresearch/{program.md,README.md,prepare.py,train.py}`:

1. **Strict Separation of Mutable vs. Immutable Surface:**
   - **Immutable oracle/harness** (analogous to `prepare.py`): fixed benchmark prompts, real tokenizer, correctness/perplexity/needle verifier, memory/thermal watchdog, and timing harness. **The optimization agent NEVER modifies the harness.**
   - **Focused mutable target** (analogous to `train.py`): isolated engine/kernel source file(s) (e.g., `src/qwen4_kernels.cuh` + `src/qwen4_engine.cu`) so every experiment diff is small, clean, and trivially reviewable/revertible.
2. **Fixed-Budget, Machine-Comparable Benchmark:**
   - Every candidate runs a deterministic, bounded benchmark (excluding warmup/compile) producing a compact machine-parseable `key: value` summary redirected to `run.log` (never flooding agent context), extracted via `grep`.
   - Fast-fail immediately on NaN, logit divergence, degenerate looping output, or memory cap breach.
3. **Git Branch + Commit/Reset Discipline:**
   - Work on a dedicated branch (`autoresearch/<tag>`).
   - **LOOP FOREVER:**
     1. Inspect git state, `results.tsv`, and latest GPU profiler breakdown (`nsys` / per-stage CUDA events).
     2. Formulate one hypothesis (guided by ceiling gap × likelihood from `inference-optimisation-skill`) and edit the mutable engine/kernel code.
     3. `git commit` the candidate change.
     4. Build + run correctness oracle (unit kernel parity + logit KL/argmax check vs BF16/FP32 ref) + interleaved speed benchmark (`run.log`).
     5. Parse summary metrics; if crashed or correctness failed, inspect `tail -n 50 run.log`, fix trivial bugs or log `crash` and revert.
     6. Append 1 tab-separated row to **untracked** `results.tsv`:
        ```tsv
        commit	c1_tok_s	prefill_tok_s	ppl_or_kl	mem_gb	status	description
        ```
     7. **Advance branch (`keep`)** ONLY if target metric improved beyond noise (beats interleaved controls / passes simplicity criterion) AND quality/correctness gates pass. Otherwise **`git reset --hard HEAD~1` (`discard`)**.
4. **Simplicity Criterion:** All else equal, simpler code wins. Reject +0.5% hacks that add 100 lines of brittle code; **keep** equal-speed simplifications that delete code.
5. **Plateau Escalation:** When 3 consecutive experiments land inside noise, run a fresh stage-level + kernel-level profile (CUDA events / `ncu` SASS inspection) to unlock the next tier of levers rather than guessing blindly.

---

## 4. Concrete Engineering & Optimization Blueprint for `Qwen4-35B-A3B` on GB10

### 4.1 Phase 0: Hardware Calibration & Immutable Harness (`THEORY.md` + `bench/`)

1. **Measure GB10 ground truth** (single clean run, idle GPU):
   - Device-to-device copy bandwidth (`1–4 GB` buffer) → exact `BW_measured` (expect ~210–255 GB/s on 273 GB/s LPDDR5X).
   - Sustained GEMM TFLOPS (`4096³` and `8192³`) in BF16, FP8 (E4M3), and NVFP4/MXFP4 (`cublasLt`).
   - Check `cudaDeviceGetAttribute` for SM count, L2 cache size, shared memory per SM, and `cudaDevAttrIntegrated == 1` (unified memory!).
2. **Lock the immutable verification + benchmark harness:**
   - **Correctness oracle:** Reference BF16 logits (on 2–3 fixed prompts covering prose, code, and >2048-token sparse attention boundary!) + greedy token match / KL divergence / NLL delta + 3-needle long-context retrieval test.
   - **Fixed speed panel:** 6 deterministic prompts (code + prose + reasoning), reporting median c1 decode tok/s (warmup discarded), c4 aggregate tok/s, cold prefill tok/s at 4K & 32K, peak unified memory (GPU + anon), and looping/sanity flags.
   - **Interleaved A/B runner** (`ctl → cand → ctl`) with `flock` serialization and `results.tsv` logging.

### 4.2 Phase 1: Correct, Self-Contained Baseline Engine (BF16 / FP8 / Q8+MXFP4)

Choose the cleanest path to a fast, hackable C/CUDA engine:
- **Recommended architecture:** A clean, standalone C/CUDA engine (~3,000–4,500 LOC) directly modeled on `refs/ds4/ds4_qwen4_cuda.cuh` + `ds4.c`'s Qwen4 graph, with:
  - **Direct HF Safetensors loader + fast binary quantized cache** (pre-packs weights into 128-byte-aligned device buffers: splits `gate_up_proj` or keeps fused interleaved `[256, 512, 2, 2048]`, folds `1 + weight` on `NORM_FOLD_SUFFIXES`, precomputes `-exp(A_log)`, splits `index_qk_proj` into Q/K, and keeps 40.96 GB BF16 PLE table `mmap`/pinned in unified memory).
  - **Zero per-step dynamic allocations:** Pre-allocated static tensor arenas for `T=1` decode, `T=2..4` MTP verify, and `T=chunk` prefill — **CUDA-Graph-ready from Day 1**.
  - **Exact CPU/BF16 parity check first:** Verify `max_abs_diff < 1e-3` (BF16) and cosine similarity `> 0.9999` on layer-by-layer hidden states (especially Layer 0 GDN, Layer 1 PLE n-gram + dilated conv, Layer 3 QSA dense→sparse transition at pos 2052, and MTP layer!) before turning on quantization or aggressive kernels.

### 4.3 Phase 2: Ranked Optimization Roadmap (Ordered by `Ceiling Gap × Likelihood`)

Execute strictly via the **autoresearch + inference-optimisation-skill** loop (one lever per commit, verify quality + interleaved A/B):

1. **Tier 1 — CUDA Graphs + On-GPU PLE Gather + On-GPU Sampling (Est. ~1.8–2.5× c1 decode vs `ds4` baseline):**
   - Move `qwen4_ple_step` hash + 16-row BF16 gather from host `pread` into a 1-block CUDA kernel reading the unified-RAM-resident PLE table.
   - Move token embedding lookup and argmax/top-p sampling onto GPU (only 4 bytes `int32_t token` copied D2H per step!).
   - Capture the entire 40-layer trunk forward pass (`T=1`, and `T=2,3,4` for MTP verify) as **CUDA Graphs** (updating only `pos` / `token_id` in device-mapped constant/buffer memory, using a fixed-capacity QSA/KV buffer so no pointers change!).
   - Fuse `hc_combine + hc_norm` (eliminate `cudaMemcpyAsync` in `ds4_qwen4_cuda.cuh:2205`).
2. **Tier 2 — Blackwell `sm_121a` 4-Bit Weight Representation & Vectorized Decode GEMV (Est. +40–70% c1 decode):**
   - **Crucial insight from §2.2:** Quantize **both routed experts AND dense projections** (GDN `in_proj_qkv/z/out`, QSA `q/k/v/o`, Shared experts, and test HC `down/up` + `lm_head`) to **NVFP4 (E2M1 + FP8 E4M3 scale per 16 elems, 0.5625 B/elem)** or **MXFP4 (E2M1 + UE8M0 scale per 32 elems, 0.53125 B/elem)**.
   - Keep sensitive small tensors (`norms`, `router`, `A_log`, `dt_bias`, `conv1d`, `shared_expert_gate`) in FP32/BF16 (`< 46 MB` total!).
   - Test **FP8 vs NVFP4** for `lm_head` (`508M`) and HC mixers (`342M`) against the quality oracle (perplexity / KL / greedy match).
   - Write coalesced, 128-bit vectorized (`ld.global.v4.u32`) **GB10-tuned decode GEMV kernels** (tuned specifically to GB10's SM count & 230–273 GB/s LPDDR5X latency, targeting **≥80–85% of measured memory bandwidth**!).
   - **Fused decode MoE kernels:**
     - Single launch **fused gate+up+SwiGLU** (reads `x` once, avoids intermediate `gate`/`up` writes).
     - Single launch **fused down + router-weighted reduce + shared-expert add + HC stream inject** (eliminates materializing `[8, 2048]` `part` buffer and cuts 3 kernels to 1!).
   - **Fused QKV+Z+A+B projection** in GDN and **fused Q+K+V+IdxQK projection** in QSA (single GEMV over concatenated weight matrix reads input `mixed` once and improves SM occupancy on GB10!).
3. **Tier 3 — Built-In MTP Speculative Decoding + Pruned Draft LM Head (Est. +45–65% c1 decode → 110–155+ tok/s!):**
   - Implement the built-in 1-layer MTP block with **O(1) pointer-swap recurrent snapshots** (borrowing `ds4.c`'s `qwen4_graph_state_swap` idea — zero GPU memcpy on draft rejection!).
   - **Prune the draft LM head** to top-32K most frequent tokens (8× smaller draft head, lossless verification against full 248,320 vocab).
   - Ensure verify (`T=2,3,4`) uses **decode-style attention** (`attention_group` or split-K warp attention) and **grouped MoE verify** (deduplicating experts shared across the `k+1` verify tokens so each unique expert is read only once from LPDDR5X!).
   - Sweep draft depth `k ∈ {1, 2, 3}` (and adaptive chaining) measuring acceptance per depth and net `a / step_time`.
4. **Tier 4 — Blackwell Native Tensor Core Prefill + Chunkwise Parallel GDN (Est. 5–15× prefill vs `ds4`):**
   - Replace `ds4`'s 3-pass FP16 residual-split cuBLAS (`dense_q8_blas`) with **single-pass `cublasLt` NVFP4 / MXFP4 / FP8 GEMM** for all dense projections (`T ≥ 32`).
   - Replace `matrix_half_tile` with **Blackwell `sm_121a` grouped FP4/FP8 MoE GEMM** (sorted token permutation + 64/128-row tiles, chunk size `2048–4096`).
   - Replace sequential `gdn_scan` during prefill with **chunkwise parallel Gated DeltaNet** (chunk=64 WY formulation on Tensor Cores, keeping exact FP32 inter-chunk state propagation).
   - Upgrade QSA indexer scoring during prefill to **Tensor Core GEMM** (`[T, 4, 128] × [N_blocks, 128]^T`) + fast top-512 radix select.
5. **Tier 5 — Long-Context & Multi-User Concurrency:**
   - Optional **FP8 E4M3 KV cache** (with on-the-fly FP16 dequant in attention) to fit 1M context in `11.4 GB` or 4×256K concurrent streams.
   - Multi-session continuous batching on CUDA (shared dense/expert weight reads across `N` active decode streams, per-stream GDN state & QSA KV slots).

### 4.4 Quick-Reference File Map (Cloned Repos & Metadata)

- **Qwen4-35B-A3B Metadata:** `refs/qwen4-meta/{config.json,api_model.json,model.safetensors.index.json,tokenizer_config.json,generation_config.json,README.md,README-tokenizer.md}`
- **`antirez/ds4`:**
  - Qwen4 CUDA kernels: `refs/ds4/ds4_qwen4_cuda.cuh`
  - Qwen4 host orchestration, PLE hashing, CPU reference, MTP swap-restore: `refs/ds4/ds4.c` (lines 799–860, 7123–7250, 7867–7922, 59708–62075, 70212–70450)
  - Blackwell MXFP4 / MMQ / aligned-SoA infrastructure: `refs/ds4/cuda/mmq/{VENDOR.md,ds4_mmq.h,ds4_mmq.cu,ds4_repack.cu}`, `refs/ds4/ds4_cuda.cu`
  - DGX Spark & Qwen3.8 guides/converters: `refs/ds4/docs/{DGX_SPARK.md,QWEN38_FLASH_NEXT.md,SPECULATIVE_DECODING.md,PERFORMANCE.md}`, `refs/ds4/gguf-tools/{qwen4_exp_convert.py,qwen4_pack.py,qwen4_pack_to_qwen4exp.py,qwen4_native_ngrams.py}`
- **`inference-optimisation-skill`:** `refs/inference-optimisation-skill/skills/inference-optimisation/{SKILL.md,references/{ceilings,methodology,levers,gotchas,publishing}.md,scripts/{bench.py,ceiling.py,mem.sh,queue.sh}}`
- **`autoresearch`:** `refs/autoresearch/{program.md,README.md,prepare.py,train.py}`
