# DFlash-2 Speculative Drafter Math & Architecture Audit: `Muse-Glimmer-1.5-30B-NVFP4-assistant`

- **Draft Checkpoint:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (sibling BF16: `meta-models/Muse-Glimmer-1.5-30B-assistant`)
- **Paired Target Model:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`MuseGlimmerForConditionalGeneration`, 52 dense layers, $H = 6656$, $V = 202048$)
- **Draft Architecture Class:** `DFlash2DraftModel` (`model_type: "qwen3"`, `is_causal: false`)
- **Sparkles Module:** `src/models/glimmer/glimmer_dflash2.{h,cu}` (`namespace sparkles::glimmer`)
- **License:** Apache-2.0 (Meta Superintelligence Labs, December 2026)

Every tensor shape, dtype, quantization layout, weight statistic, and forward-pass equation below is verified directly against `models/Muse-Glimmer-1.5-30B-NVFP4-assistant/config.json`, `hf_quant_config.json`, `model.safetensors` header & tensor statistics, upstream DFlash-2 (`DFlash2DraftModel`) semantics, and Sparkles' verified `src/models/qwen4/dflash2.{h,cu}` reference.

---

## 1. Checkpoint Inventory & Byte Accounting

Verified directly from `models/Muse-Glimmer-1.5-30B-NVFP4-assistant/model.safetensors`:

- **Total Tensors:** `153` (single shard `model.safetensors`)
- **Total Raw Tensor Bytes:** `1,870,207,632 B` (`1.7418 GiB` / `1.8702 GB`)
- **Quantization Format (`hf_quant_config.json`, ModelOpt `0.39.0`):**
  - `quant_algo: "W4A16_NVFP4"`, `group_size: 16`, `kv_cache_quant_algo: null`
  - **NVFP4 (`U8` packed E2M1 + `F8_E4M3` block-16 scales + scalar `F32 weight_scale_2`):** `fc` and all 5 layers' `self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj` (`36` linear projections $\times 3$ tensors = `108` tensors).
  - **Excluded (kept in native `BF16`):** `candidate_selector.*`, `*attention_conv*`, `*mlp_conv*`, all RMSNorm weights (`hidden_norm`, `norm`, `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`), plus shared target `embed_tokens` and `lm_head` (`45` BF16 tensors).

### 1.1 Complete Tensor Inventory (`153` Tensors)

| Tensor Pattern | Count | Dtype | Shape | Bytes / Tensor | Total Bytes |
|---|---:|---|---|---:|---:|
| `fc.weight` | 1 | `U8` (NVFP4) | `[6656, 16640]` ($K = 33280 = 5 \times 6656$) | `110,755,840` | `110,755,840` |
| `fc.weight_scale` | 1 | `F8_E4M3` | `[6656, 2080]` ($33280 / 16$) | `13,844,480` | `13,844,480` |
| `fc.weight_scale_2` | 1 | `F32` | `[]` (scalar) | `4` | `4` |
| `hidden_norm.weight` | 1 | `BF16` | `[6656]` | `13,312` | `13,312` |
| `norm.weight` | 1 | `BF16` | `[6656]` | `13,312` | `13,312` |
| `candidate_selector.hidden_projection.weight` | 1 | `BF16` | `[256, 6656]` | `3,407,872` | `3,407,872` |
| `candidate_selector.predecessor_codebook` | 1 | `BF16` | `[202048, 256]` | `103,448,576` | `103,448,576` |
| `candidate_selector.successor_codebook` | 1 | `BF16` | `[202048, 256]` | `103,448,576` | `103,448,576` |
| `layers.{0..4}.input_layernorm.weight` | 5 | `BF16` | `[6656]` | `13,312` | `66,560` |
| `layers.{0..4}.post_attention_layernorm.weight` | 5 | `BF16` | `[6656]` | `13,312` | `66,560` |
| `layers.{0..4}.self_attn.q_norm.weight` | 5 | `BF16` | `[128]` | `256` | `1,280` |
| `layers.{0..4}.self_attn.k_norm.weight` | 5 | `BF16` | `[128]` | `256` | `1,280` |
| `layers.{0..4}.self_attn.q_proj.{weight,scale,scale_2}` | 15 | NVFP4 | `[4096, 3328]` / `[4096, 416]` / `[]` | `15,335,428` | `76,677,140` |
| `layers.{0..4}.self_attn.k_proj.{weight,scale,scale_2}` | 15 | NVFP4 | `[1024, 3328]` / `[1024, 416]` / `[]` | `3,833,860` | `19,169,300` |
| `layers.{0..4}.self_attn.v_proj.{weight,scale,scale_2}` | 15 | NVFP4 | `[1024, 3328]` / `[1024, 416]` / `[]` | `3,833,860` | `19,169,300` |
| `layers.{0..4}.self_attn.o_proj.{weight,scale,scale_2}` | 15 | NVFP4 | `[6656, 2048]` / `[6656, 256]` / `[]` | `15,335,428` | `76,677,140` |
| `layers.{0..4}.attention_conv.base_kernel` | 5 | `BF16` | `[2, 2, 6656]` | `53,248` | `266,240` |
| `layers.{0..4}.attention_conv.kernel_projection.weight` | 5 | `BF16` | `[1664, 6656]` | `22,151,168` | `110,755,840` |
| `layers.{0..4}.mlp_conv.base_kernel` | 5 | `BF16` | `[2, 2, 6656]` | `53,248` | `266,240` |
| `layers.{0..4}.mlp_conv.kernel_projection.weight` | 5 | `BF16` | `[1664, 6656]` | `22,151,168` | `110,755,840` |
| `layers.{0..4}.mlp.gate_proj.{weight,scale,scale_2}` | 15 | NVFP4 | `[19968, 3328]` / `[19968, 416]` / `[]` | `74,760,196` | `373,800,980` |
| `layers.{0..4}.mlp.up_proj.{weight,scale,scale_2}` | 15 | NVFP4 | `[19968, 3328]` / `[19968, 416]` / `[]` | `74,760,196` | `373,800,980` |
| `layers.{0..4}.mlp.down_proj.{weight,scale,scale_2}` | 15 | NVFP4 | `[6656, 9984]` / `[6656, 1248]` / `[]` | `74,760,196` | `373,800,980` |
| **Grand Total** | **153** | — | — | — | **`1,870,207,632` (`1.7418 GiB`)** |

**Drafter KV Ring Footprint (BF16, `sliding_window = 2048`):**
- Per session: `5 layers * 2 (K,V) * 2048 slots * 8 kv_heads * 128 head_dim * 2 B = 41,943,040 B` (`40.0 MiB` per session).
- Total VRAM at `max_batch = 1`: `~1.74 GiB` weights + `0.04 GiB` KV ring + `~0.08 GiB` scratch/dequant = **`~1.86 GiB`**.

---

## 2. Critical Comparison: Target Glimmer vs Glimmer DFlash-2 vs Qwen4 DFlash-2

Confusing target-model conventions with drafter conventions is the primary source of parity bugs. Every difference below was empirically verified against `config.json` and measured tensor weight distributions:

| Property | Target `Muse-Glimmer-1.5-30B` | Drafter `Glimmer DFlash-2` | Reference `Qwen4 DFlash-2` |
|---|---|---|---|
| `model_type` / class | `muse_glimmer` | `qwen3` (`DFlash2DraftModel`) | `qwen3` (`DFlash2DraftModel`) |
| Layers / Hidden / Inter | `52` / `6656` / `19968` | `5` / `6656` / `19968` | `5` / `2048` / `6144` |
| Attention Heads ($H_q / H_{kv} / D$) | `32 / 2 / 128` (**16:1 GQA**) | `32 / 8 / 128` (**4:1 GQA**) | `16 / 2 / 128` (8:1 GQA) |
| RMSNorm formula | Layer norms: **`1 + w`** (`CenteredRMSNorm`); final norm: **`w`** | **ALL norms: standard Qwen3 `w`** (NOT `1 + w`!) | All norms: standard Qwen3 `w` |
| RMSNorm epsilon | `1e-5` (pre) / `1e-8` (post) | **`1e-5`** everywhere | `1e-6` |
| QK-Norm & Q-scale | Weightless RMSNorm + **`Q *= 3.87`** | Learned Qwen3 `q_norm`/`k_norm` `[128]`, **NO `3.87`** | Learned `q_norm`/`k_norm` `[128]` |
| Attention Output Gate | Yes (`self_attn.gate_proj`, $\sigma$) | **No** | No |
| RoPE schedule | 3:1 SWA RoPE ($\theta=500\text{k}$) / Full NoPE | **RoPE ($\theta=500\text{k}$) on ALL 5 layers** (`rope_parameters.rope_theta`) | RoPE ($\theta=10^7$) on all 5 layers |
| Block Attention Mask (`is_causal`) | Causal (SWA-2048 / Full) | **`is_causal: false` (FULL BIDIRECTIONAL within 16-token block!)** | `is_causal: true` (causal within block-8) |
| Sliding Window | `2048` (SWA layers) | **`2048`** (`use_sliding_window: true`, all 5 layers) | `2048` |
| Block Size / Draft Count | — | **`block_size = 16`** (`15` draft tokens/pass) | `block_size = 8` (`7` draft tokens/pass) |
| Mask Token ID | — | **`201818`** | `248077` |
| `target_layer_ids` | 52 layers (`0..51`) | **`[1, 13, 25, 37, 49]`** (`5` taps, stride `12`) | `5` taps from 40 layers |
| Token Embedding Lookup | `embed_tokens` + weightless RMSNorm | **RAW UN-NORMED `embed_tokens` (NO RMSNorm!)** | Raw `embed_tokens` |
| Shared LM Head Scaling | `* 0.19611613513818404` + `20*tanh(x/20)` | **Shared target `lm_head` + `output_multiplier` + `softcap=20.0`** | Shared target `lm_head` |
| Dynamic Grouped Conv | None | `conv_kernel_size=2`, `conv_group_size=16` (`416` groups, `1664` proj out) | `k=2`, `g=16` (`128` groups, `512` proj out) |
| Candidate Selector | None | `selector_rank=256`, `selector_top_k=16` (`[202048, 256]` codebooks) | `rank=256`, `top_k=16` |

### 2.1 Empirical Weight-Statistic Verification (CPU Safetensors Inspection)

Direct inspection of BF16 weights in `Muse-Glimmer-1.5-30B-NVFP4-assistant/model.safetensors` confirms all structural assumptions:

1. **Standard Qwen3 RMSNorm (`w`, NOT `1 + w`):**
   - `hidden_norm.weight`: `mean = +0.3425`, `min = +0.0004`, `max = +0.5039` (strictly positive scale `w`).
   - `norm.weight`: `mean = +0.4973`, `min = +0.0079`, `max = +0.7461`.
   - `layers.0.input_layernorm.weight`: `mean = +0.0296`, `std = 0.0337` (small positive scale compensating for un-normed raw `embed_tokens` magnitude!).
   - `layers.4.input_layernorm.weight`: `mean = +0.3976`, `min = +0.1641`, `max = +1.1953`.
   - `layers.0.post_attention_layernorm.weight`: `mean = +0.3152`, `min = +0.0260`, `max = +0.5664`.
   - `layers.{0,4}.self_attn.{q,k}_norm.weight`: `mean = +0.90 .. +1.29`, strictly positive (`min >= 0.35`).
2. **`base_kernel [2, 2, 6656]` Side/Tap Layout:**
   - `[0, 0, :]` (pre-conv, tap 0 = current): `mean = +0.3472` (`layers.0.attention_conv`), `+0.3305` (`layers.0.mlp_conv`).
   - `[0, 1, :]` (pre-conv, tap 1 = previous): `mean = -0.0039` / `-0.0006` (zero-centered residual lag tap).
   - `[1, 0, :]` (post-conv, tap 0 = current): `mean = +0.3133` / `+0.3342`.
   - `[1, 1, :]` (post-conv, tap 1 = previous): `mean = +0.0014` / `-0.0009`.
3. **`kernel_projection.weight [1664, 6656]` Quarter Layout `[side=2, tap=2, group=416]`:**
   - Quarter 0 (`rows 0..415`, pre tap 0): `rms = 0.04110` (even `0.04234`, odd `0.03982`).
   - Quarter 1 (`rows 416..831`, pre tap 1): `rms = 0.04435` (even `0.04192`, odd `0.04666`).
   - Quarter 2 (`rows 832..1247`, post tap 0): `rms = 0.02866` (even `0.02574`, odd `0.03131`).
   - Quarter 3 (`rows 1248..1663`, post tap 1): `rms = 0.00802` (even `0.00625`, odd `0.00946`).
   - Clear block-wise separation across the 4 contiguous 416-row quarters (and even/odd symmetry within every quarter) proves exact row-major layout `[side, tap, group]`.
4. **NVFP4 `weight_scale_2` Scaling Convention:**
   - Observed scalars: `fc.weight_scale_2 = 2.3106e-4`, `q/k/v_proj = 1.7148e-4`, `o_proj = 2.1653e-4`, `gate/up_proj = 2.0781e-4`, `down_proj = 1.7003e-4`.
   - Exact ModelOpt NVFP4 dequantization matches `src/models/glimmer/kernels_core.cu`:
     $$W_{r,c} = \text{E2M1}(\text{nibble}_{r,c}) \cdot \text{E4M3}(S_{r,\lfloor c/16 \rfloor}) \cdot s_2$$
     with low nibble = even column $c$, high nibble = odd column $c+1$.
5. **`candidate_selector` Scale Consistency:**
   - `hidden_projection.weight`: `std = 0.0242`, `predecessor_codebook`: `std = 0.2397`, `successor_codebook`: `std = 1.5779`.
   - Rank-256 bilinear transition contribution has standard deviation $\approx O(5\text{--}10)$, matching target softcapped logit scale `[-20, +20]` after `output_multiplier = 0.19611613513818404` and `final_logit_softcapping = 20.0`.

---

## 3. Exact Mathematical Specification

All activations flow in `BF16` unless noted; reductions, norms, RoPE rotations, attention softmax, and linear accumulations run in `FP32`.

### 3.1 Target Hidden-State Extraction & Context KV Ring Population

1. **Target Layer Tap Convention (`target_layer_ids = [1, 13, 25, 37, 49]`):**
   - For the 52-layer target model (`layers.0` .. `layers.51`), `build_target_layer_ids(52, 5)` selects `linspace(1, 52 - 3, 5) = [1, 13, 25, 37, 49]`.
   - In HuggingFace `output_hidden_states=True`, `hidden_states[0]` is the embedding output and `hidden_states[l + 1]` is the post-MLP residual output $x_{l+1}$ of 0-indexed decoder layer `layers[l]`.
   - Therefore, Sparkles captures `eng->d_x` immediately **after** decoder layer `l` finishes (after `post_feedforward_layernorm` + residual add) for each $l \in \{1, 13, 25, 37, 49\}$, packing tap slot $s \in \{0..4\}$ into a contiguous BF16 buffer `d_taps[t, s * 6656 .. (s+1) * 6656 - 1]`.

2. **Target Feature Fusion (`fc` + `hidden_norm`):**
   For each committed target token position $p$ with concatenated tap vector $C_p = [x_{2,p} \,\|\, x_{14,p} \,\|\, x_{26,p} \,\|\, x_{38,p} \,\|\, x_{50,p}] \in \mathbb{R}^{33280}$:
   $$u_p = \text{bf16}\!\left(C_p W_{\text{fc}}^T\right) \in \mathbb{R}^{6656}, \qquad W_{\text{fc}} \in \mathbb{R}^{6656 \times 33280}\; (\text{W4A16\_NVFP4})$$
   $$h_{\text{ctx},p} = \text{RMSNorm}_{\varepsilon=10^{-5}}\!\left(u_p;\, w_{\text{hidden\_norm}}\right) = \text{bf16}\!\left(\frac{u_p}{\sqrt{\frac{1}{H}\sum_{c=0}^{H-1} u_{p,c}^2 + 10^{-5}}} \odot w_{\text{hidden\_norm}}\right)$$

3. **Context K/V Projection into Sliding-Window KV Ring (per drafter layer $\ell \in \{0..4\}$):**
   Context representations do **not** pass through `attention_conv`; they project directly through each drafter layer's `k_proj` and `v_proj`:
   $$K^{(\ell)}_{\text{raw},p} = \text{bf16}\!\left(h_{\text{ctx},p} (W_K^{(\ell)})^T\right) \in \mathbb{R}^{8 \times 128}, \qquad V^{(\ell)}_{\text{ctx},p} = \text{bf16}\!\left(h_{\text{ctx},p} (W_V^{(\ell)})^T\right) \in \mathbb{R}^{8 \times 128}$$
   $$K^{(\ell)}_{\text{ctx},p,h} = \text{RoPE}_{\theta=500000}\!\left(\text{RMSNorm}_{\varepsilon=10^{-5}}\!\left(K^{(\ell)}_{\text{raw},p,h};\, w_{k\_\text{norm}}^{(\ell)}\right),\, \text{pos}=p\right)$$
   Stored into session `sess`'s ring buffer at slot `p % ring_slots` (`ring_slots = sliding_window = 2048`):
   $$\text{K\_ring}[\text{sess}, \ell, p \bmod W] = K^{(\ell)}_{\text{ctx},p}, \qquad \text{V\_ring}[\text{sess}, \ell, p \bmod W] = V^{(\ell)}_{\text{ctx},p}$$

### 3.2 Draft Block Initialization (Raw Un-Normed Target Embeddings)

Given current verified anchor token $t_0$ at absolute position $P = \text{prefix\_len}$ (after committing all target taps for positions $0 \dots P - 1$):
- Construct block token IDs of length $B_{\text{blk}} = 16$:
  $$b = \left[t_0,\; 201818,\; 201818,\; \dots,\; 201818\right] \in \mathbb{Z}^{16}$$
- Look up **raw, un-normalized** rows from the target model's `embed_tokens` table (BF16 row copy or NVFP4 dequantization $E[b_i] = \text{E2M1} \cdot \text{E4M3} \cdot s_2$):
  $$r^{(0)}_i = E_{\text{raw}}[b_i] \in \mathbb{R}^{6656}, \qquad i \in \{0, \dots, 15\}$$
  > **CRITICAL:** Do **NOT** apply `MuseGlimmerTextNormedEmbedding`'s weightless RMSNorm (`embed_norm`) here. As explicitly documented in upstream `modeling_muse_glimmer.py` (line 417), `embed_norm` is kept separate from `embed_tokens.weight` precisely because DFlash-2 embeds without it.
- Compute layer-0 pre-attention RMSNorm:
  $$h^{(0)}_i = \text{RMSNorm}_{\varepsilon=10^{-5}}\!\left(r^{(0)}_i;\, w_{\text{in}}^{(0)}\right)$$

### 3.3 Dynamic Grouped Causal Convolutions (`attention_conv` & `mlp_conv`)

Each sublayer (`self_attn` and `mlp`) in every drafter layer $\ell \in \{0..4\}$ is wrapped by a dynamic two-tap grouped causal convolution with `conv_kernel_size` $K_c = 2$, `conv_group_size` $G = 16$, $N_g = H / G = 6656 / 16 = 416$ groups, and projection width $2 \cdot K_c \cdot N_g = 1664$.

Given normalized sublayer input $h \in \mathbb{R}^{B_{\text{blk}} \times H}$:

1. **Dynamic Kernel Delta Projection (computed once per sublayer from `h`):**
   $$\Delta = \text{bf16}\!\left(h\, W_{\text{kproj}}^T\right) \in \mathbb{R}^{B_{\text{blk}} \times 1664}$$
   Reshaped row-major as $\Delta[i, \text{side}, \tau, g]$ with $\text{side} \in \{0\text{ (pre)}, 1\text{ (post)}\}$, $\tau \in \{0, 1\}$, $g \in \{0..415\}$:
   $$\Delta_{\text{pre}}[i, \tau, g] = \Delta[i,\, \tau \cdot 416 + g], \qquad \Delta_{\text{post}}[i, \tau, g] = \Delta[i,\, (2 + \tau) \cdot 416 + g]$$
   Combined with `base_kernel` $B[\text{side}, \tau, c] \in \mathbb{R}^{2 \times 2 \times 6656}$ where $g(c) = \lfloor c / 16 \rfloor$:

2. **Pre-Convolution (applied to `h` before `qkv_proj` or `gate_up_proj`):**
   For block position $i \in \{0, \dots, B_{\text{blk}}-1\}$ and channel $c \in \{0, \dots, H-1\}$:
   $$h_{\text{in}}[i, c] = \text{bf16}\!\left(\sum_{\tau=0}^{\min(i,\, K_c - 1)} \Big(B[0, \tau, c] + \Delta_{\text{pre}}[i, \tau, \lfloor c/16 \rfloor]\Big) \cdot h[i - \tau, c]\right)$$
   At $i = 0$ (anchor position), only $\tau = 0$ is evaluated (causal zero-padding at block boundary; never crosses batch session boundaries).

3. **Post-Convolution + Residual Add (applied to `sub_out` = `o_proj(attn)` or `down_proj(mlp)`):**
   Using the **same** $\Delta_{\text{post}}$ computed from the pre-sublayer `h`:
   $$y_{\text{post}}[i, c] = \text{bf16}\!\left(\sum_{\tau=0}^{\min(i,\, K_c - 1)} \Big(B[1, \tau, c] + \Delta_{\text{post}}[i, \tau, \lfloor c/16 \rfloor]\Big) \cdot \text{sub\_out}[i - \tau, c]\right)$$
   $$r[i, c] \leftarrow \text{bf16}\!\left(r[i, c] + y_{\text{post}}[i, c]\right)$$

### 3.4 Bidirectional Sliding-Window Block Attention (`is_causal = false`)

Inside drafter layer $\ell \in \{0..4\}$:

1. **QKV Projections & Per-Head QK-Norm + Half-Split NeoX RoPE:**
   $$Q_{\text{raw}} = h_{\text{in}} (W_Q^{(\ell)})^T \in \mathbb{R}^{16 \times 32 \times 128}, \quad K_{\text{raw}} = h_{\text{in}} (W_K^{(\ell)})^T \in \mathbb{R}^{16 \times 8 \times 128}, \quad V_{\text{blk}} = h_{\text{in}} (W_V^{(\ell)})^T \in \mathbb{R}^{16 \times 8 \times 128}$$
   For each head and draft position $i \in \{0..15\}$ at absolute position $q_{\text{pos}} = P + i$:
   $$Q_i = \text{RoPE}_{\theta=500000}\!\left(\text{RMSNorm}_{\varepsilon=10^{-5}}(Q_{\text{raw},i};\, w_{q\_\text{norm}}^{(\ell)}),\, \text{pos}=P+i\right)$$
   $$K_{\text{blk},i} = \text{RoPE}_{\theta=500000}\!\left(\text{RMSNorm}_{\varepsilon=10^{-5}}(K_{\text{raw},i};\, w_{k\_\text{norm}}^{(\ell)}),\, \text{pos}=P+i\right)$$
   where half-split `rotate_half` uses $\text{inv\_freq}_d = 500000.0^{-2d/128}$ for $d \in \{0..63\}$:
   $$u'_d = u_d \cos(\text{pos} \cdot \text{inv\_freq}_d) - u_{d+64} \sin(\text{pos} \cdot \text{inv\_freq}_d)$$
   $$u'_{d+64} = u_d \sin(\text{pos} \cdot \text{inv\_freq}_d) + u_{d+64} \cos(\text{pos} \cdot \text{inv\_freq}_d)$$

2. **Concatenated Context + Bidirectional Block SDPA (4:1 GQA):**
   For query position $i \in \{0..15\}$ (absolute position $q_{\text{pos}} = P + i$) and query head $h_q \in \{0..31\}$ mapped to KV head $h_{kv} = \lfloor h_q / 4 \rfloor$:
   - Valid context range in the sliding-window ring ($W = 2048$):
     $$k_{\min}(q_{\text{pos}}) = \max\!\big(0,\; q_{\text{pos}} - (W - 1),\; P - \text{ring\_slots}\big), \qquad N_{\text{ctx}}(i) = \max(0,\, P - k_{\min}(q_{\text{pos}}))$$
   - Valid draft-block key range:
     $$N_{\text{blk}}(i) = \begin{cases} B_{\text{blk}} = 16 & \text{if } \texttt{is\_causal} = \texttt{false}\;\; (\text{Glimmer DFlash-2 default}) \\ i + 1 & \text{if } \texttt{is\_causal} = \texttt{true} \end{cases}$$
   - Concatenated K/V sequence of length $N_{\text{ctx}}(i) + N_{\text{blk}}(i)$:
     $$K = \big[\text{K\_ring}[k_{\min} \bmod W], \dots, \text{K\_ring}[(P-1) \bmod W],\; K_{\text{blk}}[0], \dots, K_{\text{blk}}[N_{\text{blk}}(i)-1]\big]$$
     $$V = \big[\text{V\_ring}[k_{\min} \bmod W], \dots, \text{V\_ring}[(P-1) \bmod W],\; V_{\text{blk}}[0], \dots, V_{\text{blk}}[N_{\text{blk}}(i)-1]\big]$$
   - Attention output (FP32 online softmax, standard $1/\sqrt{128}$ scale, no attention output gate):
     $$\text{attn}_{i,h_q} = \text{bf16}\!\left(\text{softmax}\!\left(\frac{Q_{i,h_q} K_{:,h_{kv}}^T}{\sqrt{128}}\right) V_{:,h_{kv}}\right)$$
   - Output projection + `attention_conv` post-conv + residual add + `post_attention_layernorm`.

### 3.5 SwiGLU MLP + `mlp_conv`

For each drafter layer $\ell \in \{0..4\}$:
1. $h_{\text{mlp,in}} = \text{PreConv}_{\text{mlp}}(\text{post\_attention\_layernorm}(r))$
2. $\text{mid} = \text{bf16}\!\left(\text{bf16}(\text{SiLU}(h_{\text{mlp,in}} W_{\text{gate}}^T)) \odot (h_{\text{mlp,in}} W_{\text{up}}^T)\right) \in \mathbb{R}^{16 \times 19968}$
3. $\text{sub} = \text{bf16}(\text{mid}\, W_{\text{down}}^T) \in \mathbb{R}^{16 \times 6656}$
4. $r \leftarrow \text{bf16}(r + \text{PostConv}_{\text{mlp}}(\text{sub}))$
5. Next norm: `layers[l+1].input_layernorm(r)` for $\ell < 4$, or final `norm.weight(r)` for $\ell = 4$.

### 3.6 Shared Target LM Head & Rank-256 Bilinear `candidate_selector`

1. **Draft Prediction Hidden States:**
   With `shift_label = false` (default for DFlash-2), block slot `0` corresponds to the anchor token $t_0$ and slots `1..15` predict the $K = B_{\text{blk}} - 1 = 15$ draft tokens:
   $$h_{\text{pred}}[s] = h_{\text{final}}[s + 1] \in \mathbb{R}^{6656}, \qquad s \in \{0, \dots, 14\}$$
   (If `shift_label = true`, $h_{\text{pred}}[s] = h_{\text{final}}[s]$ for $s \in \{0, \dots, 14\}$.)

2. **Top-$K_s$ (`K_s = selector_top_k = 16`) Unary Logits via Shared Target `lm_head`:**
   For each slot $s \in \{0..14\}$ and vocabulary token $v \in \{0..202047\}$:
   $$z_{s,v}^{\text{raw}} = \langle h_{\text{pred}}[s],\, W_{\text{lm\_head}}[v] \rangle$$
   Select the top-16 token IDs $c_{s,0..15}$ (preserving monotonicity since $\alpha_{\text{out}} > 0$ and $\tanh$ is strictly increasing!) and apply target logit scaling + softcapping:
   $$u_{s,k} = S_{\text{cap}} \cdot \tanh\!\left(\frac{\alpha_{\text{out}} \cdot z_{s,c_{s,k}}^{\text{raw}}}{S_{\text{cap}}}\right), \qquad \alpha_{\text{out}} = 0.19611613513818404,\;\; S_{\text{cap}} = 20.0$$

3. **Sequential Bilinear Path Walk (`candidate_selector`):**
   Project all 15 prediction states into the rank-$R$ ($R = 256$) selector space:
   $$h_{\text{sel}}[s] = \text{bf16}\!\left(h_{\text{pred}}[s]\, W_{\text{sel}}^T\right) \in \mathbb{R}^{256}, \qquad W_{\text{sel}} \in \mathbb{R}^{256 \times 6656}$$
   Initialize predecessor token $y_{-1} = t_0$ (the anchor token). Sequentially for $s = 0, \dots, 14$:
   $$\text{score}(s, k \mid y_{s-1}) = u_{s,k} + \sum_{r=0}^{255} P_{\text{pred}}[y_{s-1}, r] \cdot h_{\text{sel}}[s, r] \cdot P_{\text{succ}}[c_{s,k}, r], \qquad k \in \{0..15\}$$
   - **Greedy drafting (`temperature <= 0` or `top_k == 1`):**
     $$k^* = \arg\max_{k \in \{0..15\}} \text{score}(s, k \mid y_{s-1}), \qquad y_s = c_{s,k^*}, \qquad q_s(y_s) = 1.0$$
   - **Lossless Leviathan stochastic drafting (`temperature > 0` and `top_k != 1`):**
     Apply target `presence_penalty` (over committed history + earlier draft slots $y_0 \dots y_{s-1}$), temperature scaling $\tau_s = T_{\text{target}}$, `min_p`, `top_k` ($\le 16$), and `top_p` truncation to $\text{score}(s, \cdot \mid y_{s-1})$, normalize to exact compact proposal distribution $q_s$ over surviving candidates ($K_{\text{eff}} \le 16$), sample $y_s \sim q_s$ via deterministic domain-separated 53-bit Uniform inverse-CDF, and record $q_s$ in `GlimmerDFlash2DraftDist`.

---

## 4. Lossless Target Verification & Acceptance (`B = 1` and Batched `B >= 2`)

Given target forward pass over the $K + 1$ verification tokens $[t_0, y_0, \dots, y_{K-1}]$ per active session $b \in \{0..B-1\}$, producing target post-softcap FP32 logits $L_{b,s} \in \mathbb{R}^{V}$ for $s \in \{0..K\}$:

1. **Greedy Verification (`temperature <= 0` or `top_k == 1`):**
   - Compute $a_{b,s} = \arg\max_v \tilde{L}_{b,s}[v]$ (after optional presence penalty on history + already-accepted drafts).
   - Accept draft $y_{b,s}$ while $s < K$, $a_{b,s} == y_{b,s}$, and $y_{b,s} \notin \text{EOS}$ (stopping before committing EOS into KV/context so EOS is emitted cleanly as the final bonus token).
   - Emit `n_acc` accepted drafts $y_{b,0..n_{\text{acc}}-1}$ plus bonus token $a_{b,n_{\text{acc}}}$ (total $n_{\text{acc}} + 1 \in [1, K + 1]$ tokens committed per round).

2. **Lossless Leviathan Rejection & Residual Sampling (`temperature > 0` and `top_k != 1`):**
   - For each step $s \in \{0..K\}$, compute the exact target distribution $p_{b,s}$ from $L_{b,s}$ using identical presence penalty, temperature, top-k, min-p, and top-p filtering as `src/models/glimmer/kernels_core.cu`.
   - For draft step $s \in \{0..K-1\}$ with proposal $q_{b,s}$ and drafted token $x = y_{b,s}$:
     - Draw $u_s \sim \text{Uniform}[0, 1)$ deterministically from `(seed, counter + s)`.
     - **Accept** if $u_s \cdot q_{b,s}(x) \le p_{b,s}(x)$ (for greedy point-mass $q(x)=1$, accepts iff $u_s \le p_{b,s}(x)$).
     - On **first rejection** at step $s^*$, emit bonus token sampled from the exact normalized residual distribution:
       $$p^{\text{res}}_{b,s^*}(v) = \frac{\max\!\big(0,\; p_{b,s^*}(v) - q_{b,s^*}(v)\big)}{\sum_{v'=0}^{V-1} \max\!\big(0,\; p_{b,s^*}(v') - q_{b,s^*}(v')\big)}$$
   - If all $K$ draft tokens are accepted, sample the bonus token directly from $p_{b,K}$.
   - **Theorem (Leviathan et al., 2023):** Every emitted token follows the exact marginal distribution $p_{b,s}$ of the target model with zero approximation error.

---

## 5. Five-Point Upstream Acceptance Audit & Sprint-1 Kernel Parity Notes

Re-audited against upstream `z-lab/dflash`, SGLang DFlash PR `#59492`, `ggml-org/llama.cpp` DFlash conversion (`convert_hf_to_gguf`), NeMo AutoModel `DFlashDraftModel`, and `src/models/qwen4/{dflash2.cu,qwen4_engine.cu}`:

1. **`target_layer_ids = [1, 13, 25, 37, 49]` (CONFIRMED EXACT — NOT off-by-1):**
   - `z-lab/dflash` `build_target_layer_ids(52, 5)` returns `[1, 13, 25, 37, 49]` and extracts `hidden_states[layer_id + 1]` (`offset = 1` skips `hidden_states[0]`, the embedding output), which is the post-MLP residual output of 0-indexed decoder layers `1, 13, 25, 37, 49`.
   - SGLang (`target_layer_ids` + `+1` shift in `DFlashWorker`) and `llama.cpp` (`convert_hf_to_gguf` adds `+1` for `llama_set_embeddings_layer_inp`) add `+1` *only* because their hook captures the **input** to decoder layer `l + 1`, which equals the **output** of decoder layer `l`.
   - `src/models/glimmer/glimmer_engine.cu` captures `eng->d_x` immediately **after** layer `l` finishes (`post_feedforward_layernorm` + residual add) for `l in {1, 13, 25, 37, 49}` — identically matching `hidden_states[l + 1]`.

2. **`attention_conv` & `mlp_conv` (CONFIRMED EXACT + `conv_taps == 0` defensive fix):**
   - Verified pre/post dynamic causal grouped convolution layout (`[side=2, tap=2, group=416]`, zero-padded across block boundary, post-conv output added to residual) against `DFlashGroupedConv` (`prepare`/`finish`) and empirical tensor statistics in Section 2.1.
   - Fixed a latent bug in the unused `conv_taps == 0` fallback path (previously omitted the residual add; `Muse-Glimmer-1.5-30B-NVFP4-assistant` uses `conv_taps == 2`).

3. **`candidate_selector` & Softcapping (CONFIRMED EXACT + root-level JSON fallback):**
   - Verified `score(s, k | y_{s-1}) = u_{s,k} + <P_pred[y_{s-1}] * h_sel[s], P_succ[c_{s,k}]>` on post-`norm` `pred_h` (`norm.weight`) with target `output_multiplier = 0.19611613513818404` and `final_logit_softcapping = 20.0` applied to unary logits `u_{s,k}`.
   - Added root-level `output_multiplier` / `final_logit_softcapping` JSON parsing fallback in `glimmer_dflash2_load_config_json` (overridden by `dflash_config` if present).

4. **RoPE Positions & Bidirectional Block-16 Attention (CONFIRMED EXACT):**
   - Context KV tokens sit at absolute positions `0 .. prefix_len - 1`; draft block tokens `[t_0, mask, ..., mask]` sit at `prefix_len .. prefix_len + 15` with anchor `t_0` at `draft[0]` (`pos = prefix_len`), `is_causal = false`, and `sliding_window = 2048`.

5. **`fc` Tap Order, `hidden_norm`, and Context Ingestion (CONFIRMED EXACT):**
   - Taps are concatenated in ascending order `[1, 13, 25, 37, 49]`, projected via `fc` (`[6656, 33280]`), and normalized with standard Qwen3 `w` RMSNorm (`eps = 1e-5`).
   - Prefill commits context taps `0 .. P - 1`; each speculative round verifies `[t_0, y_0, ..., y_{K-1}]` at `pos0` and commits the `n_emit = n_acc + 1` verified tokens' taps at `pos0 .. pos0 + n_emit - 1` before setting the new anchor `t_0 = bonus_tok` at `pos0 + n_emit`.

6. **Target Verification Parity & Throughput Fixes (Sprint 1):**
   - **Exact W4A16 Verification Parity (`M <= 16`):** Previously `M = 16` target verification routed through 2-term W4A4 TMA prefill while AR `M = 1` used exact W4A16; routing `M = 5..16` directly through the 1-pass SM121 `HMMA.16816` W4A16 Tensor Core GEMM (`k_nvfp4_gemm_tc_m16`, where `e2m1 * e4m3` is exact in BF16 and accumulates in FP32) makes `M = 16` DFlash-2 verification evaluate the exact W4A16 AR target distribution while reading weights once from DRAM.
   - **Greedy Q2 2-Stage LM Head Verification:** Eliminates the `2.69 GB` BF16 `lm_head` dequantization + cuBLAS path for greedy DFlash-2 verification (`q2_max_T >= 16`), with bit-exact per-row fallback to exact `M = 1` NVFP4 GEMV whenever `fallback_flags[row] != 0`.
   - **Drafter SM121 `HMMA.16816` + Top-K TC + CUDA Graph:** Replaces SIMT compute-bound `M <= 16` projections and 126-reg SIMT `lm_head` Top-K in `glimmer_dflash2.cu` with SM121 `HMMA.16816` Tensor Core kernels plus cached CUDA Graph replay for `B == 1` block drafting.
