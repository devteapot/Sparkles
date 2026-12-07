# Hugging Face Reference Math Audit: `thinkingmachines/Inkling-2-Mini`

> **Authority**: Verified line-by-line against `transformers==5.26.0` (`modeling_inkling2_loop.py`, `configuration_inkling2_loop.py`, `conversion_mapping.py`, `core_model_loading.py`, `masking_utils.py`) and the downloaded safetensors headers of `models/Inkling-2-Mini/model-00001-of-00001.safetensors` (`19,526,019,168 B`, 1,244 tensors) and `mtp.safetensors` (`635,801,416 B`, 55 tensors).
> **Scope**: Text-only backbone (`Inkling2LoopTextModel` + `lm_head`) + DSpark RNN drafter (`mtp.safetensors`). Vision tower (`model.visual.*`, `637 MB`) deferred to Phase 2.

---

## 1. Architecture Summary & Exact Hyperparameters

| Parameter | Value | Notes |
|---|---:|---|
| `hidden_size` (`H`) | `2304` | |
| `num_hidden_layers` (physical) | `24` | Layers `0..23` |
| `loop_config` | `core_start=6, core_end=18, num_passes=3, gate_rank=64` | Physical L6..17 run **3×** → **48 logical layers** |
| `local_layer_ids` (sliding) | `0..4, 6..10, 12..16, 18..22` (20 physical / 40 logical) | `sliding_window_size = 1024` |
| Full-attention layer IDs | `5, 11, 17, 23` (4 physical / 8 logical) | Every 6th physical layer `(L+1) % 6 == 0` |
| `num_attention_heads` (`Hq`) | `24` | Both sliding and full |
| `num_key_value_heads` (`Hkv`) | `8` | `G = Hq / Hkv = 3` query heads per KV head |
| `head_dim` (`D`) | `128` | `Q_dim = 3072`, `KV_dim = 1024`, scaling `1/sqrt(128)` |
| **Positional Encoding** | **ZERO RoPE** | Relative position bias (`d_rel=16, rel_extent=1024`) + causal `sconv(k=4)` + full-layer `log_scaling` |
| `sconv_kernel_size` | `4` | 4 convs per layer (`K`, `V`, `post_attn`, `post_mlp`) |
| `n_layers_per_attn_res_block` | `6` | Block boundaries at physical `L in {0, 6, 12, 18}` |
| `attn_res_normalize_values` | `true` | Both K and V in `BlockAttentionResidual` are RMS-normalized |
| `n_routed_experts` / `top_k` / `shared` | `128` / `8` / `0` | No shared experts; `route_scale = 8.0`, sigmoid + bias |
| `intermediate_size` (`I`) | `1152` | Per routed expert (`w13`: `2304 × 2304`, `w2`: `2304 × 1152`) |
| `vocab_size` / `unpadded_vocab_size` | `201024` / `200058` | `embed` is `201024×2304`; `lm_head` slices `[:200058]` |
| `eos_token_id` / `pad_token_id` | `200006` / `199999` | `<\|content_model_end_sampling\|>` / `<\|endoftext\|>` |
| `rms_norm_eps` | `1e-6` | Standard `w * x / rms(x)` (NOT `1+w`!) |
| `qk_l2_clip_threshold` | `22.627416997969522` (`16 * sqrt(2)`) | Per-head L2 clip on Q and K |
| `rel_l2_clip_threshold` | `8.0` | Per-head L2 clip on `rel_states` (`d_rel=16`) |
| `log_scaling_n_floor` / `alpha` | `8192` / `0.1` | Full-attention Q and `rel_states` only |
| `mlp_gate_softcap` / `mlp_up_softcap` | `4.0` / `25.0` | Softcapped SwiGLU |
| `final_logit_softcapping` | `30.0` | `30 * tanh(logits / 30)` in FP32 |
| `model_max_length` | `1,048,576` (1M) | |

---

## 2. Critical Checkpoint-to-Math Gotchas (Verified Against HF Code)

### Gotcha 1: Interleaved `w13_weight` (`[gate_0, up_0, gate_1, up_1, ...]`)
In `model-00001-of-00001.safetensors`, `model.llm.layers.{L}.mlp.experts.w13_weight` (and `w13_weight_scale`) has shape `[128, 2304, ...]` where dim-1 is **interleaved** `[gate_0, up_0, gate_1, up_1, ..., gate_1151, up_1151]` (`Interleave(dim=1)` in `core_model_loading.py:248`).
- Row `2*i` is `gate[i]` and row `2*i + 1` is `up[i]` (for `i in 0..1151`).
- In our bespoke engine, keeping `[gate_i, up_i]` paired or deinterleaving on load must match this exact row assignment!

### Gotcha 2: Exact NVFP4 (`L0..19`) and MXFP8 (`L20..23`) Expert Dequantization
From `Inkling2LoopDequantizeExperts` (`core_model_loading.py:772–816`):
- **NVFP4 (`L = 0..19`)**:
  - `w13_weight`: `uint8 [128, 2304, 1152]` (`K = 2304`), `w2_weight`: `uint8 [128, 2304, 576]` (`K = 1152`).
  - Even element is the **low nibble** (`b & 0xF`), odd element is the **high nibble** (`b >> 4`), decoded via standard E2M1 table `{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}`.
  - `w*_weight_scale`: `F8_E4M3 [128, rows, K/16]` (1 scale per 16 K-elements).
  - `w*_weight_amax`: `F32 [128]`, `w*_weight_outer_scale_denominator`: `F32 [1]` (`= 2688.0 = 6.0 * 448.0` across all layers).
  - Exact per-expert outer scale: `expert_factor[e] = amax[e] / outer_scale_denominator`.
  - Exact dequantized weight: `W[e, r, k] = E2M1(nibble) * float(scale[e, r, k // 16]) * expert_factor[e]`.
- **MXFP8 (`L = 20..23`)**:
  - `w13_weight`: `F8_E4M3 [128, 2304, 2304]`, `w13_weight_scale`: `uint8 [128, 2304, 72]` (`K/32 = 72`).
  - `w2_weight`: `F8_E4M3 [128, 2304, 1152]`, `w2_weight_scale`: `uint8 [128, 2304, 36]` (`K/32 = 36`).
  - `UE8M0` exponent scale bias = `127`: `W[e, r, k] = float(E4M3(w[e, r, k])) * exp2f(float(scale[e, r, k // 32]) - 127.0f)`.
- **All non-expert tensors** (attention, controllers, router, embed, unembed, norms, sconv) are shipped in **BF16** (or **F32** for `attn_res.*`, `middle_cycle_cross_pass_*`, `mlp.gate.bias`).

### Gotcha 3: `attn_res` Query Indexing & `attn_res_normalize_values = true`
- `model.llm.attn_res.attn_queries.{idx}` has `idx = 0..22` (23 tensors) — **offset by +1**: `attn_queries.{L-1}` belongs to physical layer `L` (`L = 1..23`)! Layer `0` has NO `attention_input`.
  - For full-attention layers `L in {5, 11, 17, 23}` (`attn_queries.{4, 10, 16, 22}`), shape is **`[3, 2304]`** producing 3 distinct inputs `(query_h, key_h, value_h)`!
  - For sliding layers `L > 0`, shape is **`[2304]`** producing 1 shared input `h`.
- `model.llm.attn_res.mlp_queries.{L}` (`L = 0..23`) has shape `[2304]` (no offset).
- `model.llm.attn_res.output_query` has shape `[2304]` (final layer before `model.llm.norm`).
- **Exact `BlockAttentionResidual(block_states[0..M-1], partial)` formula** (all in FP32):
  1. Stack `S = [block_states[0], ..., block_states[M-1], partial]` (`M+1` vectors of dim `2304`, FP32).
  2. Normalize every vector independently with `UnweightedRMSNorm(eps=1e-6)`: `S_hat[i] = S[i] * rsqrt(mean(S[i]^2) + 1e-6)`.
  3. For each query vector `q` (FP32): `logits[i] = dot(q, S_hat[i]) / sqrt(2304)` (`= dot / 48.0`), `alpha = softmax(logits)`.
  4. **Output uses `S_hat` (normalized values!)**: `out = sum_{i=0}^{M} alpha[i] * S_hat[i]` (FP32).

### Gotcha 4: Exact 3× Looped Core (`L6..17`), Block Reset, and `MessageGate`
- **Physical-to-Logical schedule (48 logical layers, cache indices `0..47`)**:
  - Pre-loop: physical `L = 0..5` → cache indices `0..5`.
  - Loop Pass 0 (`loop_idx = 0`, no messages): physical `L = 6..17` → cache indices `6..17`.
  - Loop Pass 1 (`loop_idx = 1`, messages from Pass 0): physical `L = 6..17` → cache indices `24..35` (`cache_offset = 18`).
  - Loop Pass 2 (`loop_idx = 2`, messages from Pass 1): physical `L = 6..17` → cache indices `36..47` (`cache_offset = 30`).
  - Post-loop: physical `L = 18..23` → cache indices `18..23`.
  *(Our engine may index caches sequentially `0..47` in execution order: `0..5`, `6..17`, `18..29`, `30..41`, `42..47`.)*
- **Block boundary rule** (`is_block_boundary = (L % 6 == 0)`, i.e. `L in {0, 6, 12, 18}`):
  - On entry to layer `L`, save `block_residual = hidden_states`.
  - After attention + `attn_sconv`:
    - If `is_block_boundary`: append `block_residual` to `block_states` (for BOTH this layer's `mlp_input` AND subsequent layers), and start a fresh partial sum `residual = attn_out_conv.float()`!
    - Else: `residual = block_residual.float() + attn_out_conv.float()`.
  - After MLP + `mlp_sconv`: return `(residual + mlp_out_conv).to(bf16)`.
- **Loop Reset between passes**:
  - Save `(pre_loop_hidden_states, pre_loop_block_states = [B0])` right after `L=5` (`num_pre_loop_blocks = 1`).
  - After Pass 0 (or Pass 1) ends at `L=17`:
    - `previous_block_states = block_states[..., 2:, :]` → **ONLY `[B2]`** (the input to `L=12` in the pass that just finished!).
    - `previous_hidden_states = hidden_states` (the output of `L=17` in the pass that just finished!).
    - **Reset** `hidden_states = pre_loop_hidden_states` and `block_states = [B0]` before starting the next pass!
- **Message Retrieval (`MessageAttentionResidual`)**:
  - Checkpoint stores:
    - `model.llm.middle_cycle_cross_pass_queries` (`F32 [24, 2304]`): interleaved `[q_msg, mlp_msg]` for `loop_layer_idx = 0..11`.
    - `model.llm.middle_cycle_cross_pass_kv_queries` (`F32 [24, 2304]`): interleaved `[k_msg, v_msg]` for `loop_layer_idx = 0..11`.
  - Merged order per `loop_layer_idx = L - 6`: `[q_msg, k_msg, v_msg, mlp_msg]`.
  - Attends over the **2 vectors** `[B2_prev, h18_prev]` using `UnweightedRMSNorm` + `dot / 48.0` + softmax (identical to `BlockAttentionResidual` with `M+1 = 2`).
- **Message Gating (`Inkling2LoopMessageGate`, checkpoint `controllers.{attn,k,v,mlp}.{down,forget,gain}_weight`)**:
  - `controllers.attn.*` → `q_message_gate`, `controllers.k.*` → `k_message_gate`, `controllers.v.*` → `v_message_gate`, `controllers.mlp.*` → `mlp_message_gate`.
  - Exact math:
    ```
    u  = cat([UnweightedRMSNorm(h.float()), UnweightedRMSNorm(m.float())])  # [4608]
    z  = (down_weight @ u.to(bf16)).float()                                 # [64]
    fg = tanh(forget_weight.float() @ z)                                    # [2304], FP32
    mg = tanh(gain_weight.float()   @ z)                                    # [2304], FP32
    y  = (1.0 - fg) * h.float() + mg * m.float()                            # [2304], FP32
    ```
  - Applied **BEFORE** `input_layernorm` / `{q,k,v}_input_layernorm` / `post_attention_layernorm`!
  - Note: On sliding loop layers (`L in {6..10, 12..16}`) during Pass 1 & Pass 2, `q_in`, `k_in`, and `v_in` become **3 distinct vectors** (all passing through the same `input_layernorm`), even though in Pass 0 they are identical!

### Gotcha 5: Static vs. Dynamic Short Convolutions (`sconv`, `kernel_size = 4`)
Every logical layer maintains **4** causal depthwise conv states (each storing the last 3 input vectors before the current token, FP32):
- `conv_idx 0`: `k_sconv` (`C = 1024`)
- `conv_idx 1`: `v_sconv` (`C = 1024`)
- `conv_idx 2`: `attn_sconv` (`C = 2304`, always static)
- `conv_idx 3`: `mlp_sconv` (`C = 2304`, always static)

**CRITICAL TAP-ORDER & SCALE DIFFERENCE**:
1. **Static `ShortConvolution`** (`attn_sconv`, `mlp_sconv`, and sliding-layer `k_sconv`/`v_sconv`):
   - Checkpoint tensor: `*.weight` of shape `[C, 1, 4]` (BF16 on disk, cast to **FP32** in HF).
   - Standard `F.conv1d` tap order (`w[0]` = lag 3 oldest, `w[3]` = lag 0 current):
     $$y[t, c] = \frac{x[t, c] + \sum_{k=0}^{3} w[c, k] \cdot x[t - 3 + k, c]}{\sqrt{5}}$$
   - Cast back to BF16.
2. **Dynamic `DynamicShortConvolution`** (full-attention layers `L in {5, 11, 17, 23}` for `k_sconv` and `v_sconv` ONLY):
   - Checkpoint tensors: `static_w` (`BF16 [4, 1024]`) and `weight_proj` (`BF16 [32, 2304]`).
   - `dynamic_input` is `key_hidden_states` (post-`k_input_layernorm`, BF16) for `k_sconv`, and `value_hidden_states` (post-`v_input_layernorm`, BF16) for `v_sconv`.
   - `dyn_w = (weight_proj @ dynamic_input).float()` reshaped to `[8 heads, 4 lags]`.
   - **REVERSED TAP ORDER (`lag = 0` is current token `t`, `lag = 3` is `t - 3`)** and **DENOMINATOR `sqrt(2*4 + 1) = 3.0`**!
     $$w_{\text{eff}}[h, d, \ell] = \text{static\_w}[\ell, 128 h + d] + \text{dyn\_w}[h, \ell], \qquad \ell \in \{0, 1, 2, 3\}$$
     $$y[t, h, d] = \frac{x[t, h, d] + \sum_{\ell=0}^{3} w_{\text{eff}}[h, d, \ell] \cdot x[t - \ell, h, d]}{3.0}$$
   - Cast back to BF16.

### Gotcha 6: Attention Details (NO RoPE, L2Clip, LogScale, RelBias, Per-Token Sink, Sigmoid Gate)
For each layer (`Hq = 24, Hkv = 8, D = 128, d_rel = 16, rel_extent = 1024`):
1. **Query**: `Q = wq_du(q_in)` `[24, 128]` → `Q = Q.float() * q_l2_clip.scale.float()` → per-head L2 clip `min(1, 22.627416997969522 / (||Q_h||_2 + 1e-6))` → BF16.
   - If **full-attention** (`L in {5, 11, 17, 23}`): multiply by `tau(pos) = 1.0 + 0.1 * log(max((pos + 1) / 8192.0, 1.0))` in FP32 → BF16.
2. **Key**: `K = wk_dv(k_in)` → `k_sconv` → `[8, 128]` → per-head L2 clip `min(1, 22.627416997969522 / (||K_h||_2 + 1e-6))` (no learned scale) → BF16 → write to KV cache.
3. **Value**: `V = wv_dv(v_in)` → `v_sconv` → `[8, 128]` → `UnweightedRMSNorm(eps=1e-6)` → BF16 → write to KV cache.
4. **Relative Position Bias** (from `q_in`):
   - `R = wr_du(q_in)` `[24, 16]` → `R * rel_l2_clip.scale` → per-head L2 clip (`8.0`) → BF16 → (if full layer: multiply by `tau(pos)` → BF16).
   - `rel_logits[h, d] = (R[h] @ rel_logits_proj.proj)[d]` (`[24, 16] @ [16, 1024] → [24, 1024]`).
   - Added to score `dot(Q_h, K_kv) / sqrt(128)` when `0 <= q_pos - k_pos < 1024`, else `0`.
5. **Sliding Window Boundary**: `kv_idx > q_idx - 1024`, i.e., **`0 <= q_pos - k_pos <= 1023`** (at most 1024 attended keys including self).
6. **Per-Token Attention Sink**:
   - `sink[h] = dot(attn_sink_proj[h], q_in)` (`[24, 2304] @ [2304]`).
   - Softmax over `[scores[0..n-1], sink[h]]` in FP32, then drop the sink weight (zero V contribution). In online FlashAttention/decode softmax, simply initialize `(m = sink[h], l = 1.0f, acc = 0)`!
7. **Gated Output Projection**:
   - `gate = sigmoid((gate_attn @ q_in).float())` (`[3072]`).
   - `out = wo_ud((attn_out.float() * gate).to(bf16))` (`[2304]`).

### Gotcha 7: MoE Router & Softcapped SwiGLU
- **Router (FP32)**: `logits = mlp.gate.weight.float() @ x.float()`, `scores = sigmoid(logits)`, `top8 = argtopk(scores + mlp.gate.bias, k=8)` (using biased score for selection ONLY), `w = scores[top8]` (UNBIASED score!), `w = (w / (sum(w) + 1e-20)) * 8.0`.
- **Softcapped SwiGLU (FP32 → BF16)**:
  $$\text{act}(g, u) = \left(4.0 \tanh\!\left(\frac{g}{4.0}\right)\right) \cdot \sigma(g) \cdot \left(25.0 \tanh\!\left(\frac{u}{25.0}\right)\right)$$
  Note: `sigmoid(g)` sees the **RAW** (uncapped) gate `g`!
- Accumulate `sum_{k=0}^{7} w_k * (w2[e_k] @ act_k)` in **FP32**, cast to BF16.

### Gotcha 8: Norm, Unembed, and Logit Softcap
- Final `BlockAttentionResidual` (`output_query`) over `[B0, B1, B2_pass2, B3, h_24]` (5 states) → `model.llm.norm` → BF16.
- `lm_head`: first `200058` rows of `model.llm.unembed.weight` (`[200058, 2304]`), cast output to FP32.
- `logits = 30.0 * tanh(logits / 30.0)`.

---

## 3. Tokenizer & Chat Template Protocol
- **BPE**: `o200k`-style ByteLevel BPE (`199,998` base vocab + `60` special tokens `199998..200057`, total `200,058`).
- **Key special tokens**:
  - `199999`: `<|endoftext|>` (pad)
  - `200000`: `<|message_user|>`
  - `200001`: `<|message_model|>`
  - `200002`: `<|message_system|>`
  - `200003`: `<|message_tool|>`
  - `200004`: `<|content_text|>`
  - `200005`: `<|content_image|>`
  - `200006`: `<|content_model_end_sampling|>` (**EOS**)
  - `200008`: `<|content_thinking|>`
  - `200010`: `<|end_message|>`
  - `200022`: `<|content_tool_error|>`
  - `200024`: `<|content_xml|>`
  - `200028`: `<|begin_of_text|>`
  - `200049`: `<|content_invoke_tool_json|>`
  - `200057`: `<|content_invoke_tool_text|>`
- **Generation prompt**: ends at `<|end_message|>` (no `<|message_model|>` prefilled); the model emits `<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>`.
- **Reasoning effort**: emitted as `<|message_system|><|content_text|>Thinking effort level: <num><|end_message|>` (`none:0, minimal:0.1, low:0.2, medium:0.7, high:0.9, xhigh/max:0.99`, default `0.9`) immediately before the first non-system message.

---

## 4. Bundled DSpark RNN Speculator (`mtp.safetensors`)
- `3` dense transformer layers (`H=2304, I=9216, Hq=24, Hkv=8, D=128, rope_theta=1e6`, `local_layer_ids=[0, 2]`, `sliding_window=1024`), `block_size = 8`, `target_layer_ids = [5, 23, 41, 48]`.
- `fuse_weight [4, 4]`: fuses the 4 tapped target hidden states into 4 streams (`layers.0..2` + `markov_head`), each normalized with `dflare_norm`.
- `markov_head` (`markov_head_type = "rnn_hidden"`, `markov_rank = 256`):
  - `markov_w1 [201024, 256]`, `rnn_proj [768, 5120] + bias [768]`, `hidden_out [2304, 256] + bias [2304]`.
  - Exact DSpark RNN equations to be cross-verified against vLLM/SGLang reference in Phase 1 before enabling DSpark speculative decoding.
