# Hugging Face Reference Math & Architecture Audit: `Muse-Glimmer-1.5-30B`

- **Model ID:** `meta-models/Muse-Glimmer-1.5-30B`
- **Architecture Class:** `MuseGlimmerForConditionalGeneration` (`model_type: "muse_glimmer"`)
- **Sparkles Architecture Slug:** `glimmer` (`--arch glimmer`)
- **License:** Apache-2.0 (Meta Superintelligence Labs, released December 2026, knowledge cutoff `2026-02-28`)
- **Speculative Module:** `none` on base checkpoint (official DFlash-2 5-layer ~2.8B assistant drafters ship in sibling repos)
- **Multimodal Vision:** `enabled` (50-layer ViT-G/14 perception encoder + 2-layer GELU adapter + linear projection; image & video inputs)
- **HF `transformers` Version:** `5.15.0.dev0` (upstream `huggingface/transformers` `main`: `modeling_muse_glimmer.py`, `configuration_muse_glimmer.py`, `modular_muse_glimmer.py`)
- **Config SHA-256 (`config.json`):** `31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e`
- **Tokenizer SHA-256 (`tokenizer.json`):** `c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`
- **Tokenizer Config SHA-256 (`tokenizer_config.json`):** `69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f`
- **Chat Template SHA-256 (`chat_template.jinja`):** `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`
- **Index SHA-256 (`model.safetensors.index.json`):** `4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780`

Every equation, dtype cast boundary, tensor shape, and tokenizer rule below is verified line-by-line against `config.json`, `generation_config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `safetensors_headers_manifest.json`, `model.safetensors.index.json`, and upstream `transformers` (`modeling_muse_glimmer.py`, `configuration_muse_glimmer.py`, `modular_muse_glimmer.py`).

---

## 1. Model & Checkpoint Summary

### 1.1 Exact Parameter & Byte Count Breakdown (`Muse-Glimmer-1.5-30B`, BF16)

Verified against `safetensors_headers_manifest.json` and `model.safetensors.index.json` (`metadata.total_size = 59,553,253,376` bytes, 0-byte discrepancy):

- **Total Tensors:** `1,436` across `12` shards (`model-00001-of-00012.safetensors` .. `model-00012-of-00012.safetensors`)
- **Total Dtype Distribution:** `100% BF16` (`1,436 / 1,436` tensors, 2 bytes/param)
- **Total Parameters:** `29,776,626,688` (`29.78B`)
- **Total Weight Bytes:** `59,553,253,376 B` (`55.4633 GiB` / `59.5533 GB`)

| Component | Tensors | Parameters | Bytes (BF16) | Share (%) |
|---|---:|---:|---:|---:|
| Text embeddings (`embed_tokens.weight`) | 1 | 1,344,831,488 | 2,689,662,976 | 4.52% |
| Text 52 layers — Attention (`q, k, v, gate, o`) | 260 | 4,430,233,600 | 8,860,467,200 | 14.88% |
| Text 52 layers — MLP (`gate, up, down`) | 156 | 20,733,493,248 | 41,466,986,496 | 69.63% |
| Text 52 layers — Norms (`4 x CenteredRMSNorm`) | 208 | 1,384,448 | 2,768,896 | 0.00% |
| **Subtotal: 52 Text Decoder Layers** (`483,944,448` params/layer) | **624** | **25,165,111,296** | **50,330,222,592** | **84.51%** |
| Text final norm (`model.language_model.norm.weight`) | 1 | 6,656 | 13,312 | 0.00% |
| LM head (`lm_head.weight`, untied) | 1 | 1,344,831,488 | 2,689,662,976 | 4.52% |
| **Subtotal: Complete Text Trunk** | **627** | **27,854,780,928** | **55,709,561,856** | **93.55%** |
| Vision tower stem & outer norms (`patch_embed`, `pos_emb`, `ln_pre`, `ln_post`) | 6 | 3,385,344 | 6,770,688 | 0.01% |
| Vision 50 layers — Attention (`q, k, v, proj` + biases) | 400 | 472,166,400 | 944,332,800 | 1.59% |
| Vision 50 layers — MLP (`fc1, fc2` + biases) | 200 | 1,376,780,800 | 2,753,561,600 | 4.62% |
| Vision 50 layers — LayerNorms (`norm1, norm2` + biases) | 200 | 307,200 | 614,400 | 0.00% |
| **Subtotal: 50-Layer Vision Tower (`vision_tower`)** | **806** | **1,852,639,744** | **3,705,279,488** | **6.22%** |
| Vision adapter (`fc1, fc2`) + `vision_projection` | 3 | 69,206,016 | 138,412,032 | 0.23% |
| **Subtotal: Vision Tower + Multimodal Projector** | **809** | **1,921,845,760** | **3,843,691,520** | **6.45%** |
| **Grand Total** | **1,436** | **29,776,626,688** | **59,553,253,376** | **100.00%** |

### 1.2 Architecture Hyperparameters (`config.json`)

| Parameter | Exact Value | Notes |
|---|---:|---|
| `text_config.hidden_size` ($H$) | `6656` | Residual stream dimension |
| `text_config.num_hidden_layers` ($L$) | `52` | Dense transformer, physical = logical |
| `text_config.intermediate_size` ($I$) | `19968` | Exact $3 \times H$ dense SwiGLU |
| `text_config.vocab_size` | `202048` | `200,000` BPE + `2,048` added special tokens; **untied** (`tie_word_embeddings: false`) |
| `text_config.num_attention_heads` ($H_q$) | `32` | Attention inner width $H_q \cdot D = 4096 \neq H = 6656$ |
| `text_config.num_key_value_heads` ($H_{kv}$) | `2` | **16:1 GQA** (`num_key_value_groups = 16`), KV width = `256` |
| `text_config.head_dim` ($D$) | `128` | Fixed explicit `head_dim` (not $H / H_q = 208$) |
| `text_config.attention_bias` | `false` | Zero biases across entire text trunk |
| Text attention schedule (`layer_types`) | 3:1 Hybrid SWA / Full | **39 `sliding_attention`** ($W = 2048$, $i \bmod 4 \neq 3$) + **13 `full_attention`** ($i \in \{3,7,11,15,19,23,27,31,35,39,43,47,51\}$) |
| Text RoPE (`layer_rope_theta`) | `500000.0` (SWA) / `0` (Full) | **Half-split `rotate_half` RoPE on SWA layers only; NoPE (no RoPE) on all 13 global layers** |
| `text_config.max_position_embeddings` | `1048576` | 1M context (note `configuration_muse_glimmer.py` default is `131072`; checkpoint overrides to `1048576`) |
| `text_config.rms_norm_eps` / `post_norm_eps` | `1e-5` / `1e-8` | Distinct epsilons for pre-norms vs post-norms |
| `text_config.qk_scale_factor` | `3.87` | Multiplied onto `Q` **only** after weightless QK-norm |
| `text_config.output_multiplier` | `0.19611613513818404` | Exact $1 / \sqrt{6656 / 256} = 1 / \sqrt{26}$, applied to logits before softcap |
| `text_config.final_logit_softcapping` | `20.0` | `20.0 * tanh((logits * 0.19611613513818404) / 20.0)` |
| MoE | N/A | Strictly dense SwiGLU |
| `vision_config.num_hidden_layers` | `50` | 37 `window_attention` + 13 `full_attention` (`i in {3,7,...,47,49}`) |
| `vision_config.hidden_size` / `intermediate_size` | `1536` / `8960` | 16 heads (`head_dim = 96`), `gelu`, `nn.LayerNorm(eps=1e-5)` |
| `out_hidden_size` / `projector_hidden_size` | `6144` / `4096` | `2x2` pixel shuffle (`1536 * 4 = 6144`) -> `4096` -> `4096` -> `6656` |
| Special token IDs | `bos=200000`, `eos=[200001, 200008]`, `pad=200018`, `video=200091`, `image=200092` | `200092` is `<|patch|>` (NOT `<|image|>` `200090`) |

### 1.3 Official Sibling Checkpoints (`GETTING_STARTED.md` & Model Card)

Meta released the Muse Glimmer 1.5 collection with Quantization-Aware Distillation (QAD) 4-bit checkpoints and matching 5-layer (~2.8B) **DFlash-2** speculative drafters:

| Repository Pair (Target + Optional DFlash-2 Drafter) | Weight / Quantization Format | Size (Model + Drafter) | Target Ecosystem / Notes |
|---|---|---|---|
| `meta-models/Muse-Glimmer-1.5-30B` + `-assistant` | Native BF16 (safetensors) | 59.6 GB + 5.5 GB | Full-precision reference weights for parity, research, and custom quantization |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant` | NVIDIA ModelOpt NVFP4 (safetensors) | 17.4 GB + 1.9 GB | Blackwell GPUs (SGLang PR #59492 / vLLM PR #75696). LLM weights/embed/lm_head NVFP4 (`1x16` blocks, FP8 block scales + FP32 tensor scale); NVFP4 activations on FFN only, BF16 on attn & `lm_head`; global KV supports NVFP4 (`1x16`, no global scale), SWA KV stays BF16; vision PTQ mixed NVFP4 (`fc1`) + MXFP8 (`attn, fc2`); drafter W4A16 NVFP4 |
| `meta-models/Muse-Glimmer-1.5-30B-INT4` + `-INT4-assistant` | Packed Asymmetric INT4 (safetensors + `qat_quantization_spec.json`) | 16.0 GB + 1.8 GB | Engine authors / custom converters. Group size 256 (FP16 scales + fractional zero-points), dynamic per-token symmetric INT8 activations, asymmetric INT4 (`g=32`) global KV / BF16 SWA KV |
| `meta-models/Muse-Glimmer-1.5-30B-GGUF` *(drafter bundled)* | GGUF (`Q4_K` + `mmproj` + `dflash`) | 17.4 GB + 1.9 GB | `llama.cpp` (PR #35153, #35154); lossless `Q4_K` packing of group-256 INT4 codes; `Q4_1` global / `F16` SWA KV |
| `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` | ExecuTorch | Varies by target | `muse-inference` (PyTorch / ExecuTorch / Helion) |

**KV Cache Footprint (Text Trunk, BF16 vs Hybrid 4-bit):**
- Per layer: $2 \times H_{kv} \times D \times 2\text{ B} = 2 \times 2 \times 128 \times 2 = 1,024\text{ B/token}$ (1 KiB/token/layer).
- **39 SWA layers** (ring-buffer capped at $W = 2048$): $39 \times 2048 \times 1,024 = 81,788,928\text{ B}$ (`78.0 MiB` fixed maximum in BF16 regardless of context length).
- **13 Global NoPE layers**: $13 \times 1,024 = 13,312\text{ B/token}$ (`13 KiB/token` in BF16 -> `13.0 GiB` at 1M tokens in BF16, or ~`3.45 GiB` with NVFP4 global KV).

---

## 2. Exact Forward Pass Equations (Text Trunk)

All equations below are traced directly from `modeling_muse_glimmer.py` (lines 88–510 and 1041–1177). Unless otherwise noted, activations flow in `bfloat16` (`BF16`).

### 2.1 Normalization Primitives (Two Distinct Classes!)

Muse Glimmer uses **two different RMSNorm implementations** in the text trunk. Confusing them is the #1 parity bug:

1. **`MuseGlimmerRMSNorm(hidden_size, eps, with_scale)`** (`modeling_muse_glimmer.py:88–105`):
   $$\text{ms}(x) = \frac{1}{N}\sum_{j=1}^{N} x_j^2 + \varepsilon, \qquad \hat{x} = x_{\text{fp32}} \cdot \text{ms}(x)^{-0.5}$$
   $$y = \begin{cases} \text{cast}_{\text{bf16}}(\hat{x}) & \text{if } \texttt{with\_scale=False} \\ \text{cast}_{\text{bf16}}(\hat{x} \odot w_{\text{fp32}}) & \text{if } \texttt{with\_scale=True} \end{cases}$$
   - Uses `torch.pow(mean_squared, -0.5)` in FP32.
   - When `with_scale=True`, multiplies by **plain `weight`** (**NOT** `1.0 + weight`).
   - Used for: `embed_tokens.embed_norm` (`with_scale=False, eps=1e-5`), `self_attn.qk_norm` (`with_scale=False, eps=1e-5`), `perception_emb_norm` (`with_scale=False, eps=1e-5`), and **final norm `model.language_model.norm` (`with_scale=True, eps=1e-5`)**.

2. **`MuseGlimmerTextCenteredRMSNorm(hidden_size, eps)`** (`modeling_muse_glimmer.py:108–125`):
   $$v(x) = \frac{1}{N}\sum_{j=1}^{N} x_j^2, \qquad y = \text{cast}_{\text{bf16}}\!\left(x_{\text{fp32}} \cdot \text{rsqrt}(v(x) + \varepsilon) \odot (1.0 + w_{\text{fp32}})\right)$$
   - Uses `torch.rsqrt(variance + eps)` and Gemma-style **`(1.0 + weight.float())`** inside FP32 **before** casting back to BF16 (`(x * (1 + w)).to(bf16)`, NOT `x.to(bf16) * (1 + w)`).
   - Used for **all 4 norms inside every decoder layer** (`208` tensors total).

### 2.2 Token Embedding (`MuseGlimmerTextNormedEmbedding`, lines 414–422)

```python
raw = F.embedding(input_ids, embed_tokens.weight, padding_idx=200018)  # [B, S, 6656], BF16
x_0 = MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)(raw)            # FP32 -> BF16
```

- **NO $\sqrt{H}$ scaling** (unlike Gemma 2/3).
- Weightless RMSNorm (`eps = 1e-5`, `torch.pow(mean_squared, -0.5)`) is applied in FP32 and cast back to BF16.
- Note from HF source: *"cannot be merged to the embedding matrix, as DFlash implem needs to embed without the norm."* (If DFlash-2 is added later, raw un-normalized `embed_tokens` rows must remain accessible.)
- For multimodal inputs (`MuseGlimmerModel.forward:991–995`), token positions equal to `image_token_id` (`200092`) or `video_token_id` (`200091`) are temporarily clamped to ID `0` during embedding lookup and then overwritten via `masked_scatter` with `perception_emb_norm`-normalized vision features.

### 2.3 Decoder Layer (`MuseGlimmerTextDecoderLayer`, lines 349–393, repeated for $i = 0, \dots, 51$)

Each layer has **four `MuseGlimmerTextCenteredRMSNorm` modules** (ALL using `1.0 + weight` in FP32 -> BF16) with **two different epsilons**:

| Sub-layer Norm | Class | Weight Scale | Exact `eps` |
|---|---|---|---|
| `input_layernorm` | `MuseGlimmerTextCenteredRMSNorm` | `1.0 + weight` | `1e-5` (`rms_norm_eps`) |
| `post_attention_layernorm` | `MuseGlimmerTextCenteredRMSNorm` | `1.0 + weight` | `1e-8` (`post_norm_eps`) |
| `pre_feedforward_layernorm` | `MuseGlimmerTextCenteredRMSNorm` | `1.0 + weight` | `1e-5` (`rms_norm_eps`) |
| `post_feedforward_layernorm` | `MuseGlimmerTextCenteredRMSNorm` | `1.0 + weight` | `1e-8` (`post_norm_eps`) |

Residual flow (pre-norm + post-norm residual stream, Gemma-2 topology):
$$r_1 = x_i \quad (\text{BF16})$$
$$x_{\text{norm}} = \text{input\_layernorm}_{\varepsilon=10^{-5}}(r_1) \quad (\text{FP32} \to \text{BF16})$$
$$a = \text{self\_attn}_i(x_{\text{norm}}, \text{pos\_emb}_i, \text{mask}_i) \quad (\text{BF16})$$
$$x_{\text{mid}} = r_1 + \text{post\_attention\_layernorm}_{\varepsilon=10^{-8}}(a) \quad (\text{BF16})$$
$$r_2 = x_{\text{mid}} \quad (\text{BF16})$$
$$h = \text{pre\_feedforward\_layernorm}_{\varepsilon=10^{-5}}(r_2) \quad (\text{FP32} \to \text{BF16})$$
$$m = \text{mlp}_i(h) \quad (\text{BF16})$$
$$x_{i+1} = r_2 + \text{post\_feedforward\_layernorm}_{\varepsilon=10^{-8}}(m) \quad (\text{BF16})$$

### 2.4 Attention (`MuseGlimmerTextAttention`, lines 261–346)

Given normalized input $x_{\text{norm}} \in \mathbb{R}^{B \times S \times 6656}$ (BF16):

1. **Q, K, V Linear Projections** (`bias=False`):
   - $Q = x_{\text{norm}} W_Q^T \to [B, S, 32, 128] \to [B, 32, S, 128]$, where $W_Q \in \mathbb{R}^{4096 \times 6656}$
   - $K = x_{\text{norm}} W_K^T \to [B, S, 2, 128] \to [B, 2, S, 128]$, where $W_K \in \mathbb{R}^{256 \times 6656}$
   - $V = x_{\text{norm}} W_V^T \to [B, S, 2, 128] \to [B, 2, S, 128]$, where $W_V \in \mathbb{R}^{256 \times 6656}$

2. **Weightless Per-Head QK-Norm + Asymmetric Q-Only Scale** (`lines 316–317`):
   $$Q \leftarrow \text{MuseGlimmerRMSNorm}_{\varepsilon=10^{-5},\,\text{with\_scale=False}}(Q) \times 3.87$$
   $$K \leftarrow \text{MuseGlimmerRMSNorm}_{\varepsilon=10^{-5},\,\text{with\_scale=False}}(K)$$
   - RMSNorm operates along the last axis (`head_dim = 128`) in FP32 and casts back to BF16.
   - `qk_scale_factor = 3.87` multiplies **`Q` ONLY** (never `K`). Because `qk_norm(Q)` returns BF16, multiplying by Python float `3.87` occurs in BF16 before RoPE.

3. **3:1 Hybrid RoPE / NoPE** (`lines 144–220, 320–322, 492–499`):
   - **SWA layers (`i % 4 != 3`, 39 layers):** `layer_rope_theta[i] = 500000.0`.
     - $\text{inv\_freq}_k = 500000.0^{-2k/128}$ for $k = 0, \dots, 63$ (FP32).
     - $\text{emb}(p) = [p \cdot \text{inv\_freq},\; p \cdot \text{inv\_freq}] \in \mathbb{R}^{128}$ (FP32).
     - $\cos, \sin = \text{cast}_{\text{bf16}}(\cos(\text{emb})), \text{cast}_{\text{bf16}}(\sin(\text{emb}))$ (note: cast to BF16 *before* `apply_rotary_pos_emb`).
     - Half-split `rotate_half` over full `head_dim = 128`:
       $$\text{rotate\_half}(u) = [-u_{64:128},\; u_{0:64}], \qquad u' = u \odot \cos + \text{rotate\_half}(u) \odot \sin$$
   - **Full-attention layers (`i % 4 == 3`, 13 layers: `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51`):** `layer_rope_theta[i] = 0`.
     - **NoPE:** `position_embeddings = None`; skip RoPE completely on both $Q$ and $K$.

4. **Scaled Dot-Product Attention (16:1 GQA)** (`lines 235–257, 327–341`):
   - Each KV head serves 16 contiguous Q heads (`repeat_kv(..., 16)`).
   - **Masking:**
     - `sliding_attention` ($i \bmod 4 \neq 3$, 39 layers): causal sliding window $W = 2048$, attending to keys $k \in [\max(0, q - 2047),\, q]$ (i.e., $0 \le q - k < 2048$).
     - `full_attention` ($i \bmod 4 == 3$, 13 layers): standard causal mask $0 \le k \le q$.
   - **Attention Score Scale:**
     - Explicit SDPA scale is $s = 1 / \sqrt{128} = 0.08838834764831843$.
     - Combined effective QK dot-product scale with `qk_scale_factor = 3.87` is:
       $$s_{\text{eff}} = \frac{3.87}{\sqrt{128}} = 0.34206290539899237$$
     - Note: Folding `3.87` into $s_{\text{eff}}$ is algebraically identical (RoPE is linear) up to 1-ULP BF16 rounding of `Q * 3.87` before RoPE; for bit-tight `FP32_exact` parity probes, apply `* 3.87` onto `Q` before RoPE and use $1/\sqrt{128}$ in SDPA.
   - **Softmax:** computed in **FP32**, then cast back to **BF16** before multiplying by $V$.
   - No attention logit softcapping (`attn_logit_softcapping` is absent) and no attention sinks.

5. **Attention Output Gate & Output Projection** (`lines 343–346`):
   $$g = \sigma(x_{\text{norm}} W_{\text{gate}}^T) \in \mathbb{R}^{B \times S \times 4096}, \qquad W_{\text{gate}} \in \mathbb{R}^{4096 \times 6656}\; (\text{bias=False})$$
   $$a = (\text{attn\_output}_{\text{flat}} \odot g)\, W_O^T \in \mathbb{R}^{B \times S \times 6656}, \qquad W_O \in \mathbb{R}^{6656 \times 4096}\; (\text{bias=False})$$
   - **CRITICAL:** `self_attn.gate_proj` takes `x_norm` (the `input_layernorm` output), **NOT** the un-normalized residual stream, and is a **separate tensor** (`self_attn.gate_proj.weight [4096, 6656]`), NOT interleaved into `q_proj`.
   - `torch.sigmoid(...)` runs on BF16 `gate_proj(x_norm)` (compute sigmoid in FP32 -> BF16 in CUDA kernels for accuracy).

### 2.5 MLP (`MuseGlimmerTextMLP`, lines 128–141)

Dense SwiGLU (`bias = False`, no MoE):
$$m = \left(\text{SiLU}(h W_{\text{gate}}^T) \odot (h W_{\text{up}}^T)\right) W_{\text{down}}^T$$
- $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{19968 \times 6656}$ (separate tensors in safetensors, not interleaved `w13`)
- $W_{\text{down}} \in \mathbb{R}^{6656 \times 19968}$
- $\text{SiLU}(z) = z \cdot \sigma(z)$ (`hidden_activation = "silu"`).

### 2.6 Final Norm, LM Head, Output Multiplier & Logit Softcapping (`lines 443, 505, 1153–1163`)

1. **Final RMSNorm (`model.language_model.norm`):**
   $$h_{\text{final}} = \text{MuseGlimmerRMSNorm}_{\varepsilon=10^{-5},\,\text{with\_scale=True}}(x_{52}) = \text{cast}_{\text{bf16}}\!\left(x_{52,\text{fp32}} \cdot \left(\overline{x_{52}^2} + 10^{-5}\right)^{-0.5} \odot w_{\text{norm,fp32}}\right)$$
   > **CRITICAL PARITY TRAP:** `model.language_model.norm` uses **`MuseGlimmerRMSNorm`** — it multiplies by **`weight`**, **NOT** `(1.0 + weight)`! Every single one of the 208 norms inside the 52 decoder layers uses `(1.0 + weight)`, while this single final norm does NOT. Getting this wrong doubles the final hidden state and destroys logits.

2. **Untied LM Head (`lm_head.weight [202048, 6656]`, `bias=False`):**
   $$z_0 = h_{\text{final}} W_{\text{lm\_head}}^T \in \mathbb{R}^{B \times S \times 202048} \quad (\text{BF16})$$

3. **Logit Scaling & Tanh Softcapping (`lines 1159–1162`):**
   $$z_1 = z_0 \cdot \underbrace{0.19611613513818404}_{1 / \sqrt{6656 / 256} \,=\, 1 / \sqrt{26}}$$
   $$\text{logits} = 20.0 \cdot \tanh\!\left(\frac{z_1}{20.0}\right)$$
   - Executed in order: `* output_multiplier`, `/ 20.0`, `torch.tanh`, `* 20.0`. (Note: in FP32-exact probes, evaluate in FP32 or match BF16 cast semantics; because $\tanh$ saturates at $\pm 20$, missing `output_multiplier` severely flattens/distorts the logit distribution!)

---

## 3. Vision Tower & Multimodal Projector Math (Phase 3 Reference)

Traced from `modeling_muse_glimmer.py:513–1038`, `modular_muse_glimmer.py:78–509`, `config.json`, and `processor_config.json`.

### 3.1 Image & Video Preprocessing (`processor_config.json` & `modular_muse_glimmer.py`)

- **Color & Rescale/Normalize:** `do_convert_rgb = true`, `rescale_factor = 1/255 = 0.00392156862745098`, `image_mean = [0.5, 0.5, 0.5]`, `image_std = [0.5, 0.5, 0.5]` (maps uint8 `[0, 255]` linearly to `[-1.0, 1.0]`).
- **Dynamic Aspect-Preserving Resize (`smart_resize`):**
  - Target height and width are integer multiples of `patch_size * merge_size = 14 * 2 = 28` px.
  - Merged token budget: `(H / 28) * (W / 28) <= max_image_tokens` (`4096` for images; `max_video_frame_tokens = 256` for video).
  - Resampling filter: `resample = 1` (`PILImageResampling.LANCZOS`, `antialias = True`).
- **Patchification (`patchify`):**
  - `patch_size = 14`, `patch_temporal = 2`.
  - Flattened patch dimension: $2 \times 3 \times 14 \times 14 = 1176$.
  - **Layout Trap (`modular_muse_glimmer.py:184–195, 396–402`):** Each flattened patch is ordered **`(temporal, channel, patch_h, patch_w)`**, NOT `(channel, temporal, patch_h, patch_w)` (unlike GLM-4V). For single images (`grid_t = 1`), the single frame is duplicated across `temporal_patch_size = 2`. For videos with odd frame counts, the final frame is repeated to pad to a multiple of `2`.
  - Video defaults (`processor_config.json`): `fps = 2.0`, `num_frames = 600`, `max_video_frame_tokens = 256`, `video_compression_ratio = 4`.

### 3.2 Patch Embedder & Position Interpolation (`MuseGlimmerVisionPatchEmbedder`, lines 650–696)

1. **Patch Linear Projection (`bias=False`):**
   - `patch_embedding.weight [1536, 1176]` maps each flattened patch (`1176`) to `1536` in BF16.
2. **Learned 2D Position Embedding Interpolation (`position_embedding_table.weight [1024, 1536]`):**
   - Base grid is `pos_emb_height = 32` by `pos_emb_width = 32` (`1024` entries).
   - Bilinear resampling matching `F.grid_sample(mode="bilinear", align_corners=False, padding_mode="zeros")` (`spatial_merge_size = 1`).
   - **Glimmer 1.0 vs Glimmer 1.5 Coordinate Order Delta (CRITICAL FOR PHASE 3):**
     - In upstream `transformers` `modeling_muse_glimmer.py` (written for Glimmer 1.0): `PatchEmbedder` swaps `grid_thw[:, [0, 2, 1]]` (`(w, h)` lookup due to `meshgrid(pos_h, pos_w, indexing="xy")`) and `MuseGlimmerVisionModel.forward` computes `position_ids = get_vision_position_ids(...).flip(-1) + 1`.
     - However, `Muse-Glimmer-1.5-30B/config.json` explicitly sets **`"use_ij_pos_encoding": true`** (and `"video_compression_ratio": 4`, `"rope_type": "default"` instead of `"axial"`), and `GETTING_STARTED.md` notes that Glimmer 1.5 requires `use_ij_pos_encoding` support (SGLang PR #59492, vLLM PR #75696). When implementing Phase 3 vision bringup, verify against the Glimmer 1.5 reference whether `use_ij_pos_encoding: true` removes the `(w, h)` swap / `.flip(-1)`!

### 3.3 50-Layer ViT-G/14 Encoder (`MuseGlimmerVisionModel`, lines 513–862)

1. **Pre-LayerNorm:** `ln_pre = nn.LayerNorm(1536, eps=1e-5)` (with weight & bias) applied to `patch_embedding + pos_embeds`.
2. **Window Permutation (`get_vision_window_index`):**
   - `spatial_merge_size = 1`, `window_size = pos_emb_height * patch_size = 32 * 14 = 448` px (i.e., `32 x 32` patch windows).
   - Tokens are reordered by `window_index` before layer 0 so each `window_attention` block is contiguous under `cu_window_seqlens`.
3. **2D Axial RoPE (`MuseGlimmerVisionRotaryEmbedding`, lines 698–753):**
   - `head_dim = 1536 / 16 = 96`, `spatial_dim = 96 / 2 = 48`, `rope_theta = 10000.0`.
   - `inv_freq = 1.0 / (10000.0 ** (arange(0, 48, 2) / 48))` (24 frequencies, FP32).
   - Given 2D coordinates `(N, 2)` (1-indexed `+ 1`), `freqs = pos[..., None] * inv_freq` -> shape `(N, 2, 24)` -> flatten to `(N, 48)` -> concat `[freq, freq]` to `(N, 96)`.
   - `apply_rotary_pos_emb_vision` casts **`q, k, cos, sin` to FP32**, applies `rotate_half`, and casts back to BF16!
4. **50 Encoder Layers (`MuseGlimmerVisionEncoderLayer`):**
   - Pre-norm residual blocks:
     $$x \leftarrow x + \text{attn}(\text{norm1}(x)), \qquad x \leftarrow x + \text{mlp}(\text{norm2}(x))$$
   - `norm1`, `norm2`: standard `nn.LayerNorm(1536, eps=1e-5)` with weight & bias.
   - `attn`: 16 heads, `head_dim = 96`, **bidirectional** (`is_causal = False`), scale $1/\sqrt{96}$, varlen via `cu_seqlens` (full) or `cu_window_seqlens` (window). **ALL 4 projections (`q_proj`, `k_proj`, `v_proj`, `proj`) have biases (`bias=True`).**
   - **50-Layer Attention Pattern (`config.json`):**
     - **13 `full_attention` layers:** `i in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49}` (every 4th layer `(i+1) % 4 == 0` **plus** final layer `49`).
     - **37 `window_attention` layers:** all remaining layers.
   - `mlp`: `fc1 (1536 -> 8960, bias=True) -> gelu -> fc2 (8960 -> 1536, bias=True)` (standard exact `F.gelu`, not SwiGLU).
5. **Un-Window & Post-LayerNorm:**
   - `hidden_states = hidden_states[argsort(window_index), :]`
   - `hidden_states = ln_post(hidden_states)` (`nn.LayerNorm(1536, eps=1e-5)` with weight & bias).
6. **2x2 Spatial Merge (`pixel_shuffle`, lines 755–810):**
   - `get_vision_pixel_shuffle_index` groups each `2 x 2` spatial block `(h//2, 2, w//2, 2) -> permute(0, 2, 1, 3)` per frame into 4 consecutive rows.
   - **CHANNEL-MAJOR INTERLEAVING TRAP (`line 810`):**
     ```python
     hidden_states.view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)
     ```
     The `.permute(0, 2, 1)` produces channel-major `[c0_p0, c0_p1, c0_p2, c0_p3, c1_p0, ...]`, **NOT** patch-major `[p0_c0..c1535, p1_c0..c1535, ...]`!

### 3.4 Multimodal Adapter, Projection & Perception Norm (`lines 864–913`)

```python
v = vision_adapter.act(vision_adapter.fc1(v))       # [N_merged, 6144] -> [N_merged, 4096], bias=False, exact GELU
v = vision_adapter.act(vision_adapter.fc2(v))       # [N_merged, 4096] -> [N_merged, 4096], bias=False, SECOND GELU!
v = vision_projection(v)                            # [N_merged, 4096] -> [N_merged, 6656], bias=False
v = perception_emb_norm(v)                          # weightless MuseGlimmerRMSNorm(eps=1e-5, with_scale=False), FP32 -> BF16
```

- Notice the **second `GELU`** after `vision_adapter.fc2` before `vision_projection`, and zero biases on all 3 projector matrices (`fc1`, `fc2`, `vision_projection`).
- `perception_emb_norm` puts visual embeddings onto the exact same unit-RMS scale as `MuseGlimmerTextNormedEmbedding` before `masked_scatter` into the text input stream at `<|patch|>` (`200092`) or `<|video|>` (`200091`) positions.

---

## 4. Complete Tensor Inventory Table (`safetensors_headers_manifest.json`)

All `1,436` tensors in `Muse-Glimmer-1.5-30B` are `BF16` and belong to exactly `40` tensor name patterns:

### 4.1 All 40 Tensor Patterns

| Tensor Name Pattern | Count | Shape | Dtype | Params / Tensor | Total Params | Total Bytes | Shards |
|---|---:|---|---|---:|---:|---:|---|
| `lm_head.weight` | 1 | `[202048, 6656]` | BF16 | 1,344,831,488 | 1,344,831,488 | 2,689,662,976 | `00001` |
| `model.language_model.embed_tokens.weight` | 1 | `[202048, 6656]` | BF16 | 1,344,831,488 | 1,344,831,488 | 2,689,662,976 | `00002` |
| `model.language_model.norm.weight` | 1 | `[6656]` | BF16 | 6,656 | 6,656 | 13,312 | `00002` |
| `model.language_model.layers.{0..51}.input_layernorm.weight` | 52 | `[6656]` | BF16 | 6,656 | 346,112 | 692,224 | `00002..00012` |
| `model.language_model.layers.{0..51}.post_attention_layernorm.weight` | 52 | `[6656]` | BF16 | 6,656 | 346,112 | 692,224 | `00002..00012` |
| `model.language_model.layers.{0..51}.pre_feedforward_layernorm.weight` | 52 | `[6656]` | BF16 | 6,656 | 346,112 | 692,224 | `00002..00012` |
| `model.language_model.layers.{0..51}.post_feedforward_layernorm.weight` | 52 | `[6656]` | BF16 | 6,656 | 346,112 | 692,224 | `00002..00012` |
| `model.language_model.layers.{0..51}.self_attn.q_proj.weight` | 52 | `[4096, 6656]` | BF16 | 27,262,976 | 1,417,674,752 | 2,835,349,504 | `00002..00012` |
| `model.language_model.layers.{0..51}.self_attn.k_proj.weight` | 52 | `[256, 6656]` | BF16 | 1,703,936 | 88,604,672 | 177,209,344 | `00002..00012` |
| `model.language_model.layers.{0..51}.self_attn.v_proj.weight` | 52 | `[256, 6656]` | BF16 | 1,703,936 | 88,604,672 | 177,209,344 | `00002..00012` |
| `model.language_model.layers.{0..51}.self_attn.gate_proj.weight` | 52 | `[4096, 6656]` | BF16 | 27,262,976 | 1,417,674,752 | 2,835,349,504 | `00002..00012` |
| `model.language_model.layers.{0..51}.self_attn.o_proj.weight` | 52 | `[6656, 4096]` | BF16 | 27,262,976 | 1,417,674,752 | 2,835,349,504 | `00002..00012` |
| `model.language_model.layers.{0..51}.mlp.gate_proj.weight` | 52 | `[19968, 6656]` | BF16 | 132,907,008 | 6,911,164,416 | 13,822,328,832 | `00002..00012` |
| `model.language_model.layers.{0..51}.mlp.up_proj.weight` | 52 | `[19968, 6656]` | BF16 | 132,907,008 | 6,911,164,416 | 13,822,328,832 | `00002..00012` |
| `model.language_model.layers.{0..51}.mlp.down_proj.weight` | 52 | `[6656, 19968]` | BF16 | 132,907,008 | 6,911,164,416 | 13,822,328,832 | `00002..00012` |
| `model.vision_adapter.fc1.weight` | 1 | `[4096, 6144]` | BF16 | 25,165,824 | 25,165,824 | 50,331,648 | `00012` |
| `model.vision_adapter.fc2.weight` | 1 | `[4096, 4096]` | BF16 | 16,777,216 | 16,777,216 | 33,554,432 | `00012` |
| `model.vision_projection.weight` | 1 | `[6656, 4096]` | BF16 | 27,262,976 | 27,262,976 | 54,525,952 | `00012` |
| `model.vision_tower.patch_embedder.patch_embedding.weight` | 1 | `[1536, 1176]` | BF16 | 1,806,336 | 1,806,336 | 3,612,672 | `00012` |
| `model.vision_tower.patch_embedder.position_embedding_table.weight` | 1 | `[1024, 1536]` | BF16 | 1,572,864 | 1,572,864 | 3,145,728 | `00012` |
| `model.vision_tower.ln_pre.weight` | 1 | `[1536]` | BF16 | 1,536 | 1,536 | 3,072 | `00012` |
| `model.vision_tower.ln_pre.bias` | 1 | `[1536]` | BF16 | 1,536 | 1,536 | 3,072 | `00012` |
| `model.vision_tower.ln_post.weight` | 1 | `[1536]` | BF16 | 1,536 | 1,536 | 3,072 | `00012` |
| `model.vision_tower.ln_post.bias` | 1 | `[1536]` | BF16 | 1,536 | 1,536 | 3,072 | `00012` |
| `model.vision_tower.layers.{0..49}.norm1.weight` | 50 | `[1536]` | BF16 | 1,536 | 76,800 | 153,600 | `00012` |
| `model.vision_tower.layers.{0..49}.norm1.bias` | 50 | `[1536]` | BF16 | 1,536 | 76,800 | 153,600 | `00012` |
| `model.vision_tower.layers.{0..49}.norm2.weight` | 50 | `[1536]` | BF16 | 1,536 | 76,800 | 153,600 | `00012` |
| `model.vision_tower.layers.{0..49}.norm2.bias` | 50 | `[1536]` | BF16 | 1,536 | 76,800 | 153,600 | `00012` |
| `model.vision_tower.layers.{0..49}.attn.q_proj.weight` | 50 | `[1536, 1536]` | BF16 | 2,359,296 | 117,964,800 | 235,929,600 | `00012` |
| `model.vision_tower.layers.{0..49}.attn.q_proj.bias` | 50 | `[1536]` | BF16 | 1,536 | 76,800 | 153,600 | `00012` |
| `model.vision_tower.layers.{0..49}.attn.k_proj.weight` | 50 | `[1536, 1536]` | BF16 | 2,359,296 | 117,964,800 | 235,929,600 | `00012` |
| `model.vision_tower.layers.{0..49}.attn.k_proj.bias` | 50 | `[1536]` | BF16 | 1,536 | 76,800 | 153,600 | `00012` |
| `model.vision_tower.layers.{0..49}.attn.v_proj.weight` | 50 | `[1536, 1536]` | BF16 | 2,359,296 | 117,964,800 | 235,929,600 | `00012` |
| `model.vision_tower.layers.{0..49}.attn.v_proj.bias` | 50 | `[1536]` | BF16 | 1,536 | 76,800 | 153,600 | `00012` |
| `model.vision_tower.layers.{0..49}.attn.proj.weight` | 50 | `[1536, 1536]` | BF16 | 2,359,296 | 117,964,800 | 235,929,600 | `00012` |
| `model.vision_tower.layers.{0..49}.attn.proj.bias` | 50 | `[1536]` | BF16 | 1,536 | 76,800 | 153,600 | `00012` |
| `model.vision_tower.layers.{0..49}.mlp.fc1.weight` | 50 | `[8960, 1536]` | BF16 | 13,762,560 | 688,128,000 | 1,376,256,000 | `00012` |
| `model.vision_tower.layers.{0..49}.mlp.fc1.bias` | 50 | `[8960]` | BF16 | 8,960 | 448,000 | 896,000 | `00012` |
| `model.vision_tower.layers.{0..49}.mlp.fc2.weight` | 50 | `[1536, 8960]` | BF16 | 13,762,560 | 688,128,000 | 1,376,256,000 | `00012` |
| `model.vision_tower.layers.{0..49}.mlp.fc2.bias` | 50 | `[1536]` | BF16 | 1,536 | 76,800 | 153,600 | `00012` |
| **Total (40 patterns)** | **1,436** | — | **BF16** | — | **29,776,626,688** | **59,553,253,376** | `00001..00012` |

*(Note: Weightless norms `embed_tokens.embed_norm`, `layers.{i}.self_attn.qk_norm`, and `perception_emb_norm` have `with_scale=False` and therefore have **no** weight tensors in the safetensors checkpoint.)*

### 4.2 Shard Distribution (12 Shards)

| Shard File | Tensors | Params | Bytes | Size (GiB) | Contents |
|---|---:|---:|---:|---:|---|
| `model-00001-of-00012.safetensors` | 1 | 1,344,831,488 | 2,689,662,976 | 2.505 | `lm_head.weight` |
| `model-00002-of-00012.safetensors` | 28 | 2,578,541,056 | 5,157,082,112 | 4.803 | `embed_tokens`, `language_model.norm`, text layers `0..2` (partial `2`) |
| `model-00003-of-00012.safetensors` | 70 | 2,637,852,672 | 5,275,705,344 | 4.913 | Text layers `2..7` |
| `model-00004-of-00012.safetensors` | 61 | 2,552,629,248 | 5,105,258,496 | 4.755 | Text layers `8..13` (partial `13`) |
| `model-00005-of-00012.safetensors` | 61 | 2,552,629,248 | 5,105,258,496 | 4.755 | Text layers `13..18` (partial `18`) |
| `model-00006-of-00012.safetensors` | 70 | 2,637,852,672 | 5,275,705,344 | 4.913 | Text layers `18..23` |
| `model-00007-of-00012.safetensors` | 61 | 2,552,629,248 | 5,105,258,496 | 4.755 | Text layers `24..29` (partial `29`) |
| `model-00008-of-00012.safetensors` | 61 | 2,552,629,248 | 5,105,258,496 | 4.755 | Text layers `29..34` (partial `34`) |
| `model-00009-of-00012.safetensors` | 70 | 2,637,852,672 | 5,275,705,344 | 4.913 | Text layers `34..39` |
| `model-00010-of-00012.safetensors` | 61 | 2,552,629,248 | 5,105,258,496 | 4.755 | Text layers `40..45` (partial `45`) |
| `model-00011-of-00012.safetensors` | 61 | 2,552,629,248 | 5,105,258,496 | 4.755 | Text layers `45..50` (partial `50`) |
| `model-00012-of-00012.safetensors` | 831 | 2,623,920,640 | 5,247,841,280 | 4.887 | Text layers `50..51` + **entire 50-layer vision tower + vision adapter/projection** |

---

## 5. Tokenizer, Special Tokens & Chat Template Audit

### 5.1 Tokenizer Specification (`tokenizer.json`, `tokenizer_config.json`)

- **Backend:** Hugging Face `tokenizers` (`TokenizersBackend`), ByteLevel BPE (`model.type = "BPE"`).
- **Vocabulary Partition (contiguous `0..202047`, zero overlap):**
  - Base BPE `vocab`: `200,000` entries (`0..199999`)
  - BPE `merges`: `439,802` merge pairs
  - `added_tokens`: `2,048` special tokens (`200000..202047`) = `15` named special tokens + `2,033` `<|reserved_special_token_N|>` placeholders
  - Total: `202,048` (`model_max_length = 1048576`)
- **Critical BPE Model Flags:**
  - **`ignore_merges = true`** (tiktoken-converted BPE semantics: if a pre-tokenized ByteLevel piece already matches a vocab entry directly, emit that token ID without re-applying merge rules!)
  - `byte_fallback = false`, `unk_token = null`, `fuse_unk = false`, `dropout = null`.
- **Normalizer:** `null` (none).
- **Pre-Tokenizer (`Sequence`):**
  1. `Split` (`behavior = "Isolated"`, `invert = false`) with exact PCRE/Unicode regex:
     ```regex
     [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
     ```
     *(Note: identical to OpenAI `o200k_base` / Tiktoken 200K pre-tokenizer regex.)*
  2. `ByteLevel` (`add_prefix_space = false`, `trim_offsets = true`, `use_regex = false`).
- **Post-Processor (`TemplateProcessing`) — DOUBLE-BOS TRAP:**
  - `single`: `[SpecialToken("<|begin_of_text|>", id=200000), Sequence("A")]`
  - `pair`: `[BOS, A, BOS, B]`
  - **TRAP:** `chat_template.jinja` line 185 ALSO emits `{{- bos_token -}}` (`<|begin_of_text|>`) at index 0 of every rendered prompt! Therefore, any caller encoding a rendered chat template MUST tokenize with `add_special_tokens=false` (or strip/dedup leading `200000`), otherwise `200000` is emitted twice (`[200000, 200000, ...]`), breaking prompt parity!
- **Decoder:** `ByteLevel` (`add_prefix_space = true`, `trim_offsets = true`, `use_regex = true`).

### 5.2 All 15 Non-Reserved Special Tokens & `generation_config.json` Defaults

All 15 named special tokens have `special=true, single_word=false, lstrip=false, rstrip=false, normalized=false`:

| Token ID | Literal String | Role / Protocol Meaning |
|---:|---|---|
| `200000` | `<\|begin_of_text\|>` | BOS (`bos_token`) |
| `200001` | `<\|end_of_text\|>` | Hard EOS (`eos_token`, in `generation_config.eos_token_id`) |
| `200007` | `<\|eom\|>` | **End of sub-message** within a continuing turn (reasoning -> commentary -> tool call -> tool call -> user). **NOT a stop/EOS token!** |
| `200008` | `<\|eot\|>` | **End of turn** (in `generation_config.eos_token_id`, stops assistant generation) |
| `200018` | `<\|finetune_right_pad\|>` | Pad token (`pad_token`, `embedding.padding_idx`) |
| `200022` | `<\|start\|>` | Message header opener (`<\|start\|>role...`) |
| `200023` | `<\|message\|>` | Separates message header from body |
| `200080` | `<\|image_start\|>` | Image span start delimiter |
| `200081` | `<\|image_end\|>` | Image span end delimiter |
| `200082` | `<\|vid_start\|>` | Video span start delimiter |
| `200083` | `<\|vid_end\|>` | Video span end delimiter |
| `200087` | `<\|vid_frame_separator\|>` | Video frame separator token |
| `200090` | `<\|image\|>` | Image sentinel (note: NOT `config.image_token_id`) |
| `200091` | `<\|video\|>` | Video placeholder token (`config.video_token_id = 200091`) |
| `200092` | `<\|patch\|>` | **Image patch placeholder token (`config.image_token_id = 200092`)** |

**`generation_config.json` Defaults:**
- `bos_token_id = 200000`
- `eos_token_id = [200001, 200008]` (`<|end_of_text|>` and `<|eot|>`; explicitly excludes `<|eom|>` `200007`)
- `pad_token_id = 200018`
- `do_sample = true`, `temperature = 1.0`, `top_p = 0.95`, `top_k = 64`

### 5.3 Chat Template & Recipient Protocol (`chat_template.jinja`, `tokenizer_config.json`)

1. **Message Framing & Recipients:**
   - Every message uses `<|start|>{header}<|message|>{body}{end}`, where `{end}` is `<|eom|>` (`200007`) for non-terminal sub-messages and `<|eot|>` (`200008`) for turn boundaries.
   - Assistant messages always specify a recipient in the header: `<|start|>assistant to={recipient}<|message|>`:
     - **`to=self`**: private reasoning / tool planning (always terminated by `<|eom|>`).
     - **`to=commentary`**: user-visible intermediate updates emitted before or between tool calls (terminated by `<|eom|>`).
     - **`to=<tool_name>`** (or `to=<namespace>.<func_name>`): invokes a single tool call per message (terminated by `<|eom|>` for parallel tool calls, or `<|eot|>` on the final call of the turn unless followed by another assistant message).
     - **`to=user`**: final user-facing answer ending the assistant turn (terminated by `<|eot|>`).
   - `add_generation_prompt=true` appends **`<|start|>assistant`** (bare header prefix without `to=...`), allowing the model to choose ` to=self<|message|>`, ` to=commentary<|message|>`, ` to=<tool><|message|>`, or ` to=user<|message|>`.

2. **Reasoning Effort Mapping:**
   - `reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}` (default: `'xhigh'`).
   - Rendered in the system message as `Reasoning strength: {8|32|256|512}.` (any other `reasoning_effort` string raises an exception in the template; if the user's system/developer prompt mentions `reasoning effort` in 4 case variants, the template rewrites it to `reasoning strength` and skips adding a duplicate line).
   - There is **no** built-in `"off"` setting in `chat_template.jinja`. To force a deterministic non-thinking response in logprob/parity harnesses (e.g., `render_prompt_for_arch("glimmer")` or `enable_thinking=false`), use `reasoning_effort="low"` and append ` to=user<|message|>` directly after `<|start|>assistant` (forcing the assistant straight into the `user` recipient channel).

3. **Exact Rendered Prompt Format (Default System + Single User Turn, `reasoning_effort="low"`, `current_date=None`):**
   ```text
   <|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

   Knowledge cutoff: 2026-02-28.

   Reasoning strength: 8.

   Use the appropriate recipient for each message:

   - "self": private reasoning and tool planning.
   - "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
   - "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

   # Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>Hello<|eot|><|start|>assistant
   ```
   *(For deterministic non-thinking continuation matching `tests/test_logprob_vectors.py`, append ` to=user<|message|>` immediately after `<|start|>assistant`.)*

4. **Tool-Calling & Tool-Output Format (`ATEM` XML-Like Syntax):**
   - **Call (emitted by assistant under `<|start|>assistant to=<func_name><|message|>`):**
     ```xml
     <atem:function_calls>
     <atem:invoke name="$FUNCTION_NAME">
     <atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
     </atem:invoke>
     </atem:function_calls>
     ```
     - Constraint: **one tool call per message**; parallel tool calls are emitted as consecutive `<|start|>assistant to=...` messages separated by `<|eom|>`.
     - Scalar strings/numbers are emitted raw (unquoted, whitespace preserved); booleans as `true`/`false`; `None` as `null`; dicts/lists via `tojson`.
     - Supports deferred tool namespaces (`type: "namespace"`, `defer_loading: true`, `deferred_render_mode = "tool_name_and_description" | "tool_name_only"`).
   - **Tool Result (`role == "tool"`):**
     ```xml
     <|start|>tool $TOOL_NAME<|message|><tool_output name="$TOOL_NAME">
     $CONTENT
     </tool_output><|eot|>
     ```
   - **Parser spec (`tokenizer_config.json` `response_template`):**
     - `start_anchor`: `<|start|>assistant`
     - `reasoning_content`: open `to=self<\|message\|>`, close `<|eom|>`
     - `content`: open `to=user<\|message\|>`, close `<|eot|>` or `<|eom|>`
     - `tool_calls`: open `<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">`, close `</atem:invoke>`, params `<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>`, JSON value parser with `allow_non_json=true, strip=false`.

5. **Prompt Injection Neutralization (`esc`, `esc_header`, `esc_attr`):**
   - `esc(value)`: replaces `<|` -> `< |`, `<image>` -> `< image>`, `<video>` -> `< video>` on all caller-supplied text so user content cannot forge control tokens or desynchronize multimodal placeholders.
   - `esc_header(value)`: `esc(value)` plus `\r` and `\n` -> `' '`.
   - `esc_attr(value)`: `esc_header(value)` plus XML entity escaping (`&`, `"`, `'`, `<`, `>`).

6. **Multi-Turn Reasoning & Prefix-Cache Rule:**
   - Unlike Qwen3/Qwen4 templates, `chat_template.jinja` does **NOT** automatically strip `reasoning_content` from historical assistant turns: if `message['reasoning_content']` (or `message['reasoning']`) is present in `messages`, it is always rendered as `<|start|>assistant to=self<|message|>...<|eom|>`.
   - In standard OpenAI multi-turn requests where clients omit `reasoning_content` from prior assistant turns, prior turns render only `to=user` (or `to=commentary` + tool calls), so Sparkles' visible-key prefix caching applies whenever the client drops prior `to=self` blocks.

---

## 6. Top Numerical Parity Pitfalls Checklist (Phase 1 Bringup)

Check every item below before declaring `FP32_exact` / `BF16` text parity:

1. **Final Norm vs Decoder Layer Norms (`weight` vs `1.0 + weight`):**
   - All 4 norms inside each of the 52 decoder layers (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`) use **`(1.0 + weight)`** (`MuseGlimmerTextCenteredRMSNorm`).
   - The final norm (`model.language_model.norm`) uses **plain `weight`** (`MuseGlimmerRMSNorm`). Applying `1.0 + weight` to the final norm is a silent catastrophe.
2. **Two Different RMSNorm Epsilons Per Decoder Layer:**
   - `input_layernorm` and `pre_feedforward_layernorm` use **`eps = 1e-5`**.
   - `post_attention_layernorm` and `post_feedforward_layernorm` use **`eps = 1e-8`**.
3. **Norm FP32 Cast Boundary:**
   - Both RMSNorm classes multiply by the weight (`weight.float()` or `1.0 + weight.float()`) **in FP32** and cast to BF16 **after** scaling (not Llama-style `x.to(bf16) * w`).
4. **Weightless Norm on Token Embeddings (No $\sqrt{H}$ Scale):**
   - `embed_tokens` applies weightless `MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)` after lookup, with **NO** $\sqrt{6656}$ Gemma embedding scaling.
5. **Asymmetric Weightless QK-Norm + Q-Only `3.87` Scale:**
   - Apply weightless RMSNorm (`eps = 1e-5`) to `Q` and `K` per `head_dim = 128`, then multiply **`Q` ONLY** by `qk_scale_factor = 3.87` (NOT `K`).
   - Combined effective SDPA scale is `3.87 / sqrt(128) = 0.34206290539899237`; for strictest bit-level match to HF BF16, multiply `Q` by `3.87` in BF16 before RoPE and pass `1 / sqrt(128)` to attention.
6. **3:1 Hybrid SWA (`W = 2048`) + RoPE (`500000`) vs Full Attention + NoPE (`theta = 0`):**
   - Layers `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51` (`i % 4 == 3`) MUST skip RoPE completely (**NoPE**) and use full causal attention.
   - All other 39 layers (`i % 4 != 3`) MUST apply half-split `rotate_half` RoPE (`theta = 500000.0`, full `head_dim = 128`) and causal sliding window `W = 2048` (`k in [max(0, q - 2047), q]`).
7. **Attention Inner Width (`4096`) $\neq$ Hidden Size (`6656`) & Separate Output Gate:**
   - `q_proj` and `gate_proj` are `[4096, 6656]`, `k_proj` and `v_proj` are `[256, 6656]` (16:1 GQA), `o_proj` is `[6656, 4096]`.
   - `gate_proj` is a **separate linear layer** evaluated on **`x_norm`** (output of `input_layernorm`, NOT raw residual), passed through `sigmoid`, and multiplied elementwise onto the concatenated `[S, 4096]` attention output **before** `o_proj`.
8. **Logit Output Multiplier (`1/sqrt(26)`) Before Softcap (`20.0 * tanh(x / 20.0)`):**
   - Multiply `lm_head` logits by `0.19611613513818404` **before** dividing by `20.0`, applying `tanh`, and multiplying by `20.0`.
9. **Tokenizer Double-BOS & `ignore_merges = true`:**
   - Both `TemplateProcessing` and `chat_template.jinja` prepend `<|begin_of_text|>` (`200000`): disable automatic BOS when encoding rendered chat templates!
   - Honor `ignore_merges = true` in BPE tokenization (direct vocab match on pre-tokenized pieces before running merges).
   - Stop on `eos_token_id = [200001, 200008]`, **never** on `<|eom|>` (`200007`).
10. **Phase 3 Vision Traps (Deferred to Multimodal Track):**
    - `patchify` layout is `(temporal, channel, h, w)`, not `(channel, temporal, h, w)`.
    - `pixel_shuffle` permutes `(0, 2, 1)` into **channel-major** 6144-D vectors.
    - `vision_adapter` applies a **second GELU** after `fc2`.
    - `config.json` sets Glimmer 1.5 `"use_ij_pos_encoding": true` and `"video_compression_ratio": 4`, which differ from upstream `transformers` v1.0 `modeling_muse_glimmer.py`.

---

## 7. Layer-by-Layer Parity Verification Log (Phase 1 Bringup)

To be populated during Phase 1 GPU bringup using `FP32_exact` layer probes (`--debug-layers`) against HF reference dumps:

| Checkpoint | Max Abs Diff vs HF | L2 Rel Diff | Notes | Status |
|---|---:|---:|---|---|
| Token embedding (`MuseGlimmerTextNormedEmbedding`) | — | — | Weightless RMSNorm `eps=1e-5`, no `sqrt(H)` | PENDING |
| Layer 0 attention out (SWA + RoPE `500000`) | — | — | Centered pre/post norms, QK-norm + `3.87` Q-scale, sigmoid gate | PENDING |
| Layer 0 MLP out (Dense SwiGLU) | — | — | `6656 -> 19968 -> 6656`, post-FFN norm `eps=1e-8` | PENDING |
| Layer 3 attention out (Global NoPE) | — | — | Verify RoPE skipped (`theta=0`) + full causal mask | PENDING |
| Final hidden state (`model.language_model.norm`) | — | — | Plain `weight` RMSNorm (NOT `1 + weight`) | PENDING |
| Final logits (`lm_head` + `0.196116135` + softcap `20.0`) | — | — | 4-prompt KL / top-1 match | PENDING |

---

## 8. Native ModelOpt NVFP4 Checkpoint Specification (`Muse-Glimmer-1.5-30B-NVFP4` & `-NVFP4-assistant`)

Verified from `hf_quant_config.json`, `qat_quantization_spec.json`, and all 5 safetensors shard headers (`2,778` tensors, `17.401 GB` on disk):

### 8.1 Encoding & Exact Dequantization Formula

Every text-trunk linear projection, `embed_tokens`, and `lm_head` is stored natively in NVIDIA ModelOpt NVFP4 (`block_size = 16`, 2 `fp4_e2m1` nibbles per `U8` byte):

- `<prefix>.weight`: `U8 [out_rows, in_cols / 2]`
  - Standard NVIDIA ModelOpt / PyTorch FP4 packing: low nibble (`b & 0xF`) = even column `2k`, high nibble (`(b >> 4) & 0xF`) = odd column `2k + 1`.
  - `fp4_e2m1` encoding: bit 3 = sign (`1` = negative), bits 2..0 = magnitude index `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`.
- `<prefix>.weight_scale`: `F8_E4M3 [out_rows, in_cols / 16]` (OCP `fp8_e4m3fn` per 16 weights along `in_cols`, max finite value `448.0`).
- `<prefix>.weight_scale_2`: `F32 []` (0-D scalar) or `F32 [1]` (1-D scalar, 4 bytes; stored as `amax / 2688.0`, where `2688.0 = 448.0 * 6.0`).
- **Exact dequantization equation:**
  $$W_{\text{real}}[r, c] = \text{fp4\_e2m1}(\text{nibble}(r, c)) \times \text{fp8\_e4m3fn}(\text{weight\_scale}[r, \lfloor c / 16 \rfloor]) \times \text{weight\_scale\_2}$$
- **Activation scale (`input_scale`):** MLP projections (`mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`) also provide `<prefix>.input_scale: F32 []`. Sparkles parses and stores `input_scale` on `GlimmerLinearWeight` so it is immediately available for Phase 3 W4A4 `OMMA.SF` prefill kernels.
- **Fused projection `weight_scale_2` sharing:** ModelOpt QAD shares `weight_scale_2` across `[q_proj, k_proj, v_proj, gate_proj]` and across `[mlp.gate_proj, mlp.up_proj]`. `glimmer_loader.cu` verifies `|s2_a - s2_b| <= 1e-7 * max(1, |s2_a|)` at load time before fusing into a single scalar `scale2` (and automatically falls back to a per-row `scale_f32` vector if any synthetic or custom checkpoint has differing segment scales).
- **Norm weights:** All RMSNorm tensors (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`, `model.language_model.norm`) remain `BF16 [6656]`.
- **QAD KV Cache Quantization:** The official ModelOpt QAD checkpoint uses unit-scale NVFP4 KV cache quantization on the 13 global NoPE (`full_attention`) layers; the 39 SWA layers (`W = 2048`) keep compact ring buffers.

### 8.2 Exact 30B NVFP4 Text-Trunk Tensor Shapes & Footprint

| Tensor | `weight` (`U8`) | `weight_scale` (`F8_E4M3`) | `weight_scale_2` (`F32`) | `input_scale` (`F32`) |
|---|---|---|---|---|
| `embed_tokens` | `[202048, 3328]` | `[202048, 416]` | `[1]` | — |
| `lm_head` | `[202048, 3328]` | `[202048, 416]` | `[1]` | — |
| `self_attn.{q,gate}_proj` | `[4096, 3328]` | `[4096, 416]` | `[1]` (shared) | — |
| `self_attn.{k,v}_proj` | `[256, 3328]` | `[256, 416]` | `[1]` (shared) | — |
| `self_attn.o_proj` | `[6656, 2048]` | `[6656, 256]` | `[1]` | — |
| `mlp.{gate,up}_proj` | `[19968, 3328]` | `[19968, 416]` | `[]` (shared) | `[]` |
| `mlp.down_proj` | `[6656, 9984]` | `[6656, 1248]` | `[]` | `[]` |

- **GPU Text-Trunk Weight Footprint:** `~14.6 GiB` (`15.67 GB` weights + `<= 256 MiB` bounded NVFP4->BF16 prefill tile scratch + activations = `~15.5 GiB` total vs `~55.5 GiB` BF16).
- **SM121 Execution Paths:**
  - `M <= 4` decode & small-batch: direct coalesced 128-bit `uint4` SM121 `cvt.rn.bf16x2.e2m1x2` + `cvt.rn.bf16x2.e4m3x2` NVFP4 GEMV (`k_nvfp4_gemv_vec32`, zero dequant scratch).
  - `M > 4` prefill: row-tiled `k_dequant_nvfp4_to_bf16_vec16` into `d_dequant_scratch` (`<= 256 MiB`) + `cublasGemmEx` BF16 Tensor Core GEMM (exact W4A16 parity).
