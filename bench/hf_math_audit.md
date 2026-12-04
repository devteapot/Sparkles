# HuggingFace `transformers==5.26.0` Math & Parity Audit (`Qwen/Qwen4-35B-A3B`)

> **Audited Source**: `.venv-ref/lib/python3.12/site-packages/transformers/models/qwen4_moe/{modeling_qwen4_moe.py,configuration_qwen4_moe.py}` (`transformers==5.26.0`, `torch==2.14.1+cu130`)
> **Audited Checkpoint**: `models/Qwen4-35B-A3B` (33 shards, 1,466 tensors, verified live weight distributions)
> **Purpose**: Authoritative ground-truth specification of every subtle mathematical convention so our C/CUDA engine (`src/qwen4_engine.cu`) and `Q4GB10` quantizer achieve exact BF16 parity before optimization.

---

## Executive Summary of High-Risk Parity Gotchas

| # | Component | Authoritative HF `transformers==5.26.0` Behavior | High-Risk Bug to Avoid |
|---|---|---|---|
| 1 | **GDN V-Head Pairing** | `repeat_interleave(2)` → **v-head `j` pairs with k/q-head `j // 2`** (`0,1→0; 2,3→1; …; 30,31→15`). | **`antirez/ds4` uses tiled `j % 16`** because its GGUF converter reorders V-heads! Loading HF weights directly MUST use `j // 2` (unless `Q4GB10_RFLAG_GDN_VHEAD_TILED` is explicitly set & weights permuted). |
| 2 | **Norm `1+w` Folding** | All `Qwen4MoeTextRMSNorm` modules compute `norm(x.float()) * (1.0 + w.float())`. **`linear_attn.norm` (`Qwen4MoeTextRMSNormGated`) uses plain `w` (NO `+1`)!** | Folding `+1` onto `linear_attn.norm` (checkpoint mean `+0.9513`) doubles GDN outputs! Also `hc_norm` & `ple.norm_*` are **grouped** (`group_size=2048`, 4 independent RMS values per 8192 vector). |
| 3 | **PLE `eos_token_id`** | PLE uses **`config.text_config.eos_token_id = 248044`** (`<|endoftext|>`), NOT `tokenizer.eos_token_id = 248046` (`<|im_end|>`). Reset takes effect **AFTER** token `t == 248044` (token `t` itself still hashes with `prev1, prev2`). | Using `248046` or resetting *at* `t` instead of *after* `t` corrupts PLE n-gram hashes after EOS. |
| 4 | **`gate_up_proj` Split** | `[256, 1024, 2048]` split with `.chunk(2, dim=-1)` → **contiguous `[gate (0..511); up (512..1023)]`**, NOT interleaved. | Treating rows as interleaved `(g0, u0, g1, u1, …)` breaks every routed expert. |
| 5 | **QSA `q_proj` Layout** | `[8192, 2048]` reshaped `[…, 16, 512]` then `.chunk(2, dim=-1)` → **per-head interleaved `[Q_h (256), gate_h (256)]`** for `h = 0..15`. | Splitting `[all 16 Q; all 16 gate]` swaps Q and gate channels across heads! |
| 6 | **QSA Dense→Sparse Boundary** | `complete_groups = (pos + 1) // 4`; tail tokens `[4*complete_groups .. pos]` (`0..3` tokens) are **appended outside the 2048 budget**. | First dropped block occurs at **`pos = 2051` (`2052` total tokens, `513` complete blocks)**, NOT `pos = 2048`! |
| 7 | **Partial M-RoPE (`rotary_dim=64`)** | NeoX **split-half** `rotate_half`: `(x[i], x[i+32])` for `i=0..31`; dims `64..255` untouched (`64..127` in indexer). For text-only (`T=H=W=pos`), interleaved `[11,11,10]` reduces identically to 1D NeoX RoPE. | Using GPT-J adjacent pairs `(2i, 2i+1)` breaks QSA & indexer attention completely. |
| 8 | **GDN Output Gate** | `config.output_gate_type = "sigmoid"` (NOT `"silu"`!). | Defaulting `Qwen4MoeTextRMSNormGated` to `"silu"` breaks all 30 GDN layers. |

---

## 1. Normalization Layers (`1 + weight` vs Plain `weight` & Grouping)

Verified against `modeling_qwen4_moe.py:76–121` and live checkpoint tensor statistics:

| Tensor Suffix | HF Class | Formula | `group_size` | Live Ckpt Mean (Range) | Fold `1+w`? |
|---|---|---|---:|---:|:---:|
| `*.attn_hyper_connection.hc_norm.weight` `[8192]` | `Qwen4MoeTextRMSNorm` | `rms_g(x.f32) * (1 + w.f32)` | **2048** (4 groups) | `-0.0604` `[-6.50, +13.00]` | **YES** |
| `*.mlp_hyper_connection.hc_norm.weight` `[8192]` | `Qwen4MoeTextRMSNorm` | `rms_g(x.f32) * (1 + w.f32)` | **2048** (4 groups) | `-0.3881` `[-1.60, +1.81]` | **YES** |
| `hyper_connection_mixer.hc_norm.weight` `[8192]` | `Qwen4MoeTextRMSNorm` | `rms_g(x.f32) * (1 + w.f32)` | **2048** (4 groups) | `+2.3672` `[-0.54, +10.13]` | **YES** |
| `*.ple.norm_{key,query,conv}.weight` `[8192]` | `Qwen4MoeTextRMSNorm` | `rms_g(x.f32) * (1 + w.f32)` | **2048** (4 groups) | `-0.0775 / -0.1465` | **YES** |
| `*.self_attn.{q_norm,k_norm}.weight` `[256]` | `Qwen4MoeTextRMSNorm` | `rms(x.f32) * (1 + w.f32)` | `256` (per head) | `+0.2966 / +0.2890` | **YES** |
| `*.indexer.{q_layernorm,k_layernorm}.weight` `[128]` | `Qwen4MoeTextRMSNorm` | `rms(x.f32) * (1 + w.f32)` | `128` (per head) | `+0.1387 / +0.1172` | **YES** |
| `mtp.pre_fc_norm_embedding.weight` `[2048]` | (MTP RMSNorm) | `rms(x.f32) * (1 + w.f32)` | `2048` | `-0.8562` `[-0.91, -0.47]` | **YES** |
| `mtp.pre_fc_norm_hidden.weight` `[8192]` | (MTP RMSNorm) | `rms(x.f32) * (1 + w.f32)` | **`8192` (full flat!)** | `-0.3373` `[-1.07, +1.21]` | **YES** |
| **`*.linear_attn.norm.weight` `[128]`** | **`Qwen4MoeTextRMSNormGated`** | **`(w * bf16(rms(x.f32))) * sigmoid(z.f32)`** | **`128` (per v-head)** | **`+0.9513` `[+0.86, +1.04]`** | **NO!** |

- `eps = 1e-6` everywhere (`config.text_config.rms_norm_eps`).
- **Subtle cast detail in `Qwen4MoeTextRMSNormGated` (lines 113–120)**:
  `h = (x.float() * rsqrt(mean(x.float()^2) + eps)).to(bf16) * weight`, then `* sigmoid(gate.float())`, then `.to(bf16)`.

---

## 2. Hyper-Connections (`Qwen4MoeTextGatedResidual`, lines 1491–1519)

For 4-stream residual state `R` of shape `[B, T, 4*2048]` (initialized by repeating `embed_tokens(input_ids)` 4× via `hidden_states.repeat(1, 1, 4)`):
1. `xn = hc_norm(R)` (4 independent RMSNorms of width 2048, `1+w`).
2. `lo = silu(input_mix_weight_down(xn) / 4.0)` — **divide by `hc_count = 4` BEFORE `silu`**!
3. `gates = sigmoid(input_mix_weight_up(lo)).unflatten(-1, (4, 2048))`
4. `mixed = (gates * xn.unflatten(-1, (4, 2048))).mean(dim=-2)` (`0.25 * sum_{s=0}^3 gates[s] * xn[s]`).
5. For sub-block mixers (`use_combine=True`):
   - `inj = 2.0 * sigmoid(block_inject_weight(xn) / 4.0)` (`[B, T, 4]`) — **divide by 4 BEFORE `sigmoid`, multiply by 2 AFTER!**
   - After sub-block returns `blk` (`[B, T, 2048]`): `R_out[s] = R[s] + inj[s] * blk` (adds to **un-normalized `R`**, not `xn`!).
6. Final mixer (`model.language_model.hyper_connection_mixer`, `use_combine=False`): returns `mixed` (`[B, T, 2048]`) directly into `lm_head` (no extra final norm).

---

## 3. PLE N-Gram Embeddings (`Qwen4MoeTextNGramEmbedding` & `Qwen4MoeTextPLELayer`, lines 796–990)

- **Location**: `ple_layer_ids = [2]` is **1-indexed** → applied at **0-indexed `layer_idx == 1`**, **BEFORE** `attn_hyper_connection`: `R = R + ple(R, input_ids)`.
- **Verified Hash Buffers** (identical to formula `_build_layer_multipliers(..., seed=1234)` and live checkpoint):
  - `layer_multipliers = [23703573157769, 20109073645365, 8052911324071]` (`int64`, all `< 2^63 / 248320`, so `tok * mult` never overflows signed `int64`!).
  - `ngram_heads_vocab_sizes` (16 primes > `10,000,000`): `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]`.
  - `ngram_heads_offsets`: `[0, 10000019, …, 150002747]` (`total_vocab_size = 160,003,086`, padded to multiple of 512 → **`160,003,584` rows** = `128 shards × 1,250,028 rows × 128 BF16`).
- **EOS Reset (`_shift_right_ignore_eos`, lines 830–852)**:
  - `eos = config.text_config.eos_token_id = 248044` (`<|endoftext|>`).
  - Sequence starts with `previous_context = [248044, 248044]`.
  - For each token `t`:
    - `s0 = tok[t]`, `s1 = prev1`, `s2 = prev2`.
    - Bigram hash (`heads 0..7`): `h2 = (s0 * M0) ^ (s1 * M1)`.
    - Trigram hash (`heads 8..15`): `h3 = h2 ^ (s2 * M2)`.
    - Row index: `row[h] = (hash % vocab_sizes[h]) + offsets[h]`.
    - **State update AFTER hashing `tok[t]`**: if `tok[t] == 248044`, set `prev2 = 248044, prev1 = 248044`; else `prev2 = prev1, prev1 = tok[t]`.
- **Gate & Dilated Conv1D (lines 977–990)**:
  - `emb` (`[2048]`): concat of 16 gathered BF16 rows of dim 128.
  - `k = norm_key(key_proj(emb))` (`[4, 2048]`), `q = norm_query(R)` (`[4, 2048]`), `v = value_proj(emb)` (`[2048]`).
  - Per stream `s`: `dot = sum(k[s] * q[s]) / sqrt(2048)`, `gate = sqrt(max(|dot|, 1e-6)) * sign(dot)`, `gv[s] = sigmoid(gate) * v`.
  - `gv_norm = norm_conv(gv)` (`[8192]`, `group_size=2048`).
  - Causal depthwise `conv1d` (`K=4`, **`dilation=3`**, history = `9` frames of `8192`, zero-padded at start) + **`silu`** activation.
  - Output: `gv + silu(conv1d(gv_norm))`, added to `R`.

---

## 4. Gated DeltaNet (`Qwen4MoeTextGatedDeltaNet`, lines 236–649)

- **Layers**: 30 layers where `layer_idx % 4 != 3`.
- **Dimensions**: `Hk = 16`, `Hv = 32`, `Dk = Dv = 128`, `key_dim = 2048`, `value_dim = 4096`, `conv_dim = 8192`, `K_conv = 4`.
- **Exact Step Order**:
  1. `qkv = in_proj_qkv(x)` (`[8192]`), `z = in_proj_z(x)` (`[32, 128]`), `b = in_proj_b(x)` (`[32]`), `a = in_proj_a(x)` (`[32]`).
  2. Depthwise causal `conv1d` (`K=4`, zero-padded history of 3 frames) + **`silu`** on `qkv` (`[8192]`).
  3. Split `qkv` contiguously: `Q = [0:2048]` (`[16, 128]`), `K = [2048:4096]` (`[16, 128]`), `V = [4096:8192]` (`[32, 128]`).
  4. **V-head pairing**: `Q` and `K` are expanded via `repeat_interleave(2, dim=head)` → **value head `j ∈ 0..31` uses `Q[j // 2]` and `K[j // 2]`**!
  5. Cast `Q, K, V, beta, g` to **FP32**:
     - `Q = l2norm(Q, eps=1e-6) * (128 ** -0.5)` where `l2norm(u) = u * rsqrt(sum(u^2) + 1e-6)`.
     - `K = l2norm(K, eps=1e-6)` (NO `1/sqrt(128)` scaling on K!).
     - `beta = sigmoid(b)` (in BF16, then cast to FP32).
     - `g = -exp(A_log.float()) * softplus(a.float() + dt_bias.float())` (`A_log` & `dt_bias` are BF16 in checkpoint, promoted to FP32 here).
  6. **FP32 Recurrent State `S` (`[32, 128, 128]` = `[Hv, Dk, Dv]`)**:
     - `S = S * exp(g)`
     - `kv_mem[dv] = sum_{dk} S[dk, dv] * K[dk]`
     - `delta[dv] = (V[dv] - kv_mem[dv]) * beta`
     - `S[dk, dv] += K[dk] * delta[dv]`
     - `out[dv] = sum_{dk} S[dk, dv] * Q[dk]`
     *(Note: HF prefill uses `torch_chunk_gated_delta_rule` with `chunk_size=64` WY/triangular solve; mathematically identical to the recurrent form up to FP32 associativity.)*
  7. Gated RMSNorm (`linear_attn.norm`, **NO `+1` fold**, **`sigmoid`** gate on `z`), then `out_proj(out)` (`4096 → 2048`).

---

## 5. Qwen Sparse Attention & M-RoPE (`Qwen4MoeTextAttention` & `Qwen4MoeTextQSAIndexer`, lines 1040–1489)

- **Layers**: 10 trunk layers where `layer_idx % 4 == 3` (indices `3, 7, 11, 15, 19, 23, 27, 31, 35, 39`), plus MTP layer 0.
- **Dimensions**: `Hq = 16`, `Hkv = 2` (GQA ratio `8`), `D = 256`, `scaling = 1 / sqrt(256) = 0.0625`.
- **`q_proj` Split**: Output `8192` → view `[…, 16, 512]` → `.chunk(2, dim=-1)` → per head `h`, `Q[h] = [h*512 : h*512+256]`, `gate[h] = [h*512+256 : h*512+512]`.
- **Q/K Norm**: `q_norm` and `k_norm` (`1+w`, `eps=1e-6`) applied per head (`256`) **BEFORE** M-RoPE.
- **Partial M-RoPE**:
  - `rotary_dim = int(256 * 0.25) = 64`; `inv_freq[i] = 1.0 / (1e7 ** (2*i / 64))` for `i = 0..31`.
  - Interleaved `mrope_section = [11, 11, 10]` maps frequency indices `0..31` to `(T, H, W)` slots: `H` at `1, 4, …, 31` (`11`), `W` at `2, 5, …, 29` (`10`), `T` at remaining `0, 3, …, 30` (`11`). For text-only (`T = H = W = pos`), all 3 grids are equal so this simplifies identically to standard 1D NeoX RoPE!
  - NeoX `rotate_half`: `x1 = x[0:32], x2 = x[32:64]`, `out[0:32] = x1*cos - x2*sin`, `out[32:64] = x2*cos + x1*sin`; dims `64..255` (and `64..127` in indexer) are copied unchanged.
- **Indexer (`compress_ratio = 4`, `budget = 2048`, `Hi = 4`, `Hki = 1`, `Di = 128`)**:
  - `index_qk_proj` (`[640, 2048]`) splits contiguously: `Q_idx = [0:512]` (`[4, 128]`), `K_idx = [512:640]` (`[128]`).
  - `Q_idx = apply_rope(q_layernorm(Q_idx), pos)` (`1+w`, `rotary_dim=64`).
  - Block key for complete 4-token block `b` (`tokens 4b .. 4b+3`):
    `K_pool[b] = mean(K_idx[4b : 4b+4].float()).to(bf16)` → `k_layernorm` (`1+w`) → `apply_rope(..., pos = 4*b)`.
  - Block score: `score[b] = sum_{h=0}^3 relu(dot(Q_idx[h].float(), K_block[b].float())) / sqrt(128)`.
  - Selection at query position `pos`: `n_complete = (pos + 1) // 4`; select top `min(512, n_complete)` complete blocks (`4` tokens each, max `2048`) PLUS all incomplete tail tokens `[4 * n_complete .. pos]` (`0..3` tokens).
  - **Dense→Sparse boundary**: `pos ≤ 2050` (`≤ 2051` tokens) is 100% dense; **`pos = 2051` (`2052` tokens, `513` complete blocks)** is the first sparse step!
- **Output Gate**: `attn_out = attn_out * sigmoid(gate)` (elementwise over `4096`), then `o_proj(attn_out)` (`4096 → 2048`).

---

## 6. Sparse MoE (`Qwen4MoeTextSparseMoeBlock`, lines 667–748)

- **Router**: `logits = gate(x)` (`[256]`) → `probs = softmax(logits.float())` → `topk(probs, 8)` → **renormalize** `w /= sum(w)` (`norm_topk_prob = True`) → cast `w` to input dtype (BF16).
- **Routed Experts**: `gate_up_proj` (`[256, 1024, 2048]`) → linear → `.chunk(2, dim=-1)` gives **`gate = [0:512]`, `up = [512:1024]`** (contiguous, NOT interleaved!) → `silu(gate) * up` → `down_proj` (`[256, 2048, 512]`) → weighted sum over top-8.
- **Shared Expert**: `shared_out = down(silu(gate(x)) * up(x))` (`FF=512`), gated by scalar **`sigmoid(shared_expert_gate(x))`** (`[1, 2048]`), added to routed output.

---

## 7. Built-In MTP Layer (`mtp.*`, 31 Checkpoint Tensors — Not in `transformers==5.26.0` Forward)

`transformers==5.26.0` ignores `^mtp\.` on load (`_keys_to_ignore_on_load_unexpected`). Exact semantics verified from checkpoint tensor shapes + `refs/ds4/{ds4.c,ds4_qwen4_cuda.cuh}`:
- Inputs: `e = embed_tokens(next_token)` (`[2048]`) and trunk pre-final-mixer 4-stream state `R_trunk` (`[8192]`).
- `e_norm = rmsnorm(e, 1 + mtp.pre_fc_norm_embedding.weight)` (`dim=2048`).
- `h_norm = rmsnorm(R_trunk, 1 + mtp.pre_fc_norm_hidden.weight)` (**RMS over full `8192` elements**, NOT grouped 2048 — verify empirically via MTP draft acceptance rate once engine brings up MTP!).
- `proj_e = mtp.fc_embedding @ e_norm` (`[2048]`), `proj_h[s] = mtp.fc_hidden @ h_norm[s]` (`s ∈ 0..3`, `[2048]`).
- `mtp_R[s] = proj_e + proj_h[s]` (`[4, 2048]`).
- Passes through `mtp.layers.0` (identical QSA + MoE + HC structure with its own KV/indexer cache) → `mtp.hyper_connection_mixer` → shared `lm_head` (or 32K pruned subset for drafting).
