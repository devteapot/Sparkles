#!/usr/bin/env python3
"""
Sprint 26C Offline Real-Weight Hash-Free INT3 (RHT + GPTQ) vs NVFP4 H2 Fidelity Pilot
for Qwen4-35B-A3B Routed MoE Weights.

Reuses the exact evaluation protocol of tools/eval_qtip_moe_pilot.py:
  - 128 real BF16 routed MoE experts (default: L0, L13, L26, L39 x 32 random experts/layer)
  - Full-rank calibration H_cal (4096 tokens) -> strictly held-out unseen eval H_ev (1024 tokens)
  - Exact SwiGLU-propagated per-expert H_mid = E[m m^T] on real expert weights
  - Exact end-to-end nonlinear expert MLP relative distortion:
        ||MLP_q(X_ev) - MLP_bf16(X_ev)||_F / ||MLP_bf16(X_ev)||_F
  - Analytical Delta-NLL projection calibrated to Qwen4-35B-A3B NVFP4 H2 (+0.0061;
    Sprint 26C PASS Gate: Delta-NLL vs H2 <= +0.010).

Hardware-exact asymmetric INT3 representation matching bench/hw/int3_lop3_bench.cu:
  w_hat = scale * (q - 4) + zp,  q in {0..7},  scale & zp in FP16
  - INT3 G=128 (3.250 bpw): 48 B data + 4 B FP16 (scale, zp) = 52 B / 128 wts
  - INT3 G=64  (3.500 bpw): 24 B data + 4 B FP16 (scale, zp) = 28 B /  64 wts
  - Hybrid Gate/Up INT3 + Down NVFP4 (3.667 bpw for G=128, 3.833 bpw for G=64)

Zero hardcoded local paths: pass --model-dir explicitly.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open


# ============================================================================
# Exact NVFP4 (E2M1 + UE4M3 block-16 scales + FP32 global scale)
# ============================================================================


def quantize_e4m3_positive(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(min=0.0, max=448.0).to(torch.float8_e4m3fn).to(torch.float32)


def quantize_e2m1(x: torch.Tensor) -> torch.Tensor:
    sign = torch.sign(x)
    ax = x.abs().clamp(max=6.0)
    out = torch.zeros_like(ax)
    out = torch.where(ax > 0.25, torch.full_like(ax, 0.5), out)
    out = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), out)
    out = torch.where(ax > 1.25, torch.full_like(ax, 1.5), out)
    out = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), out)
    out = torch.where(ax > 2.50, torch.full_like(ax, 3.0), out)
    out = torch.where(ax >= 3.50, torch.full_like(ax, 4.0), out)
    out = torch.where(ax > 5.00, torch.full_like(ax, 6.0), out)
    return out * sign


def nvfp4_quantize_rtn(W: torch.Tensor) -> torch.Tensor:
    N, K = W.shape
    assert K % 16 == 0
    amax = W.abs().max().clamp(min=1e-12)
    g_scale = amax / (448.0 * 6.0)
    W_blk = W.reshape(N, K // 16, 16)
    bmax = W_blk.abs().amax(dim=-1)
    bs = quantize_e4m3_positive((bmax / (6.0 * g_scale)).clamp(min=0.0, max=448.0))
    eff_s = (bs * g_scale).unsqueeze(-1)
    safe_s = torch.where(eff_s > 0.0, eff_s, torch.ones_like(eff_s))
    q = quantize_e2m1(W_blk / safe_s)
    return (q * eff_s).reshape(N, K)


def precompute_gptq_hinv_u(H: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    K = H.shape[0]
    H_reg = H.to(torch.float32).clone()
    dmean = torch.diag(H_reg).mean().clamp(min=1e-8)
    idx = torch.arange(K, device=H.device)
    H_reg[idx, idx] += damp * dmean
    L = torch.linalg.cholesky(H_reg)
    Hinv = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hinv, upper=True)


def nvfp4_quantize_gptq(
    W: torch.Tensor,
    H: torch.Tensor,
    damp: float = 0.01,
    Hinv_U: Optional[torch.Tensor] = None,
    per_expert_rows: Optional[int] = None,
) -> torch.Tensor:
    N, K = W.shape
    assert K % 16 == 0
    if Hinv_U is None:
        Hinv_U = precompute_gptq_hinv_u(H, damp=damp)

    if per_expert_rows is None:
        g_scale = (W.abs().max().clamp(min=1e-12) / (448.0 * 6.0)).expand(N)
    else:
        n_exp = N // per_expert_rows
        amax = W.reshape(n_exp, per_expert_rows, K).abs().amax(dim=(1, 2)).clamp(min=1e-12)
        g_scale = (amax / (448.0 * 6.0)).repeat_interleave(per_expert_rows)

    Work = W.clone()
    Q = torch.empty_like(W)
    for b0 in range(0, K, 16):
        b1 = b0 + 16
        W_blk = Work[:, b0:b1]
        bmax = W_blk.abs().amax(dim=-1)
        bs = quantize_e4m3_positive((bmax / (6.0 * g_scale)).clamp(min=0.0, max=448.0))
        eff_s = bs * g_scale
        safe_s = torch.where(eff_s > 0.0, eff_s, torch.ones_like(eff_s))

        Err = torch.zeros_like(W_blk)
        U_blk = Hinv_U[b0:b1, b0:b1]
        for j in range(16):
            w_col = W_blk[:, j]
            q_col = quantize_e2m1(w_col / safe_s) * eff_s
            Q[:, b0 + j] = q_col
            err_j = (w_col - q_col) / U_blk[j, j].clamp(min=1e-8)
            Err[:, j] = err_j
            if j + 1 < 16:
                W_blk[:, j + 1 :] -= err_j.unsqueeze(1) * U_blk[j, j + 1 :].unsqueeze(0)
        if b1 < K:
            Work[:, b1:] -= Err @ Hinv_U[b0:b1, b1:]
    return Q


# ============================================================================
# Walsh-Hadamard Randomized Transform (Block-16 and Full-K)
# ============================================================================


def build_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    assert (n & (n - 1)) == 0 and n > 0
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def deterministic_signs(n: int, seed: int, device: torch.device) -> torch.Tensor:
    idx = np.arange(n, dtype=np.uint32)
    h = (idx ^ np.uint32(seed)) * np.uint32(0x27D4EB2D)
    h ^= h >> np.uint32(15)
    s = np.where((h & np.uint32(1)) != 0, -1.0, 1.0).astype(np.float32)
    return torch.from_numpy(s).to(device)


def apply_rht_right(W: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    N, K = W.shape
    B = H_blk.shape[0]
    assert K % B == 0
    Ws = W * signs.unsqueeze(0)
    if B == K:
        return Ws @ H_blk.T
    return (Ws.reshape(N, K // B, B) @ H_blk.T).reshape(N, K)


def inv_rht_right(W_rot: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    N, K = W_rot.shape
    B = H_blk.shape[0]
    if B == K:
        W_un = W_rot @ H_blk
    else:
        W_un = (W_rot.reshape(N, K // B, B) @ H_blk).reshape(N, K)
    return W_un * signs.unsqueeze(0)


def apply_rht_hessian(H: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    K = H.shape[0]
    B = H_blk.shape[0]
    Hs = H * signs.unsqueeze(1) * signs.unsqueeze(0)
    if B == K:
        return (H_blk @ Hs) @ H_blk.T
    nb = K // B
    t = Hs.reshape(nb, B, nb, B)
    t = torch.einsum("ij,ajbk->aibk", H_blk, t)
    t = torch.einsum("aibk,lk->aibl", t, H_blk)
    return t.reshape(K, K)


# ============================================================================
# Hardware-Exact Asymmetric INT3 + MSE-Optimal Clipping + GPTQ (G=64 / G=128)
# ============================================================================


def fit_int3_group_params(
    W_blk: torch.Tensor,
    h_diag: Optional[torch.Tensor] = None,
    shrink_grid: Tuple[float, ...] = (1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68, 0.64),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fit hardware-exact FP16 (scale, zp) per row for asymmetric INT3:
      w_hat = scale * q_c + zp,  q_c in {-4, -3, -2, -1, 0, +1, +2, +3}
    Uses MSE-optimal range clipping weighted by h_diag (if provided).
    """
    w_min = W_blk.amin(dim=-1)
    w_max = W_blk.amax(dim=-1)
    mid = 0.5 * (w_min + w_max)
    half = (0.5 * (w_max - w_min)).clamp(min=1e-7)

    best_err = torch.full_like(mid, float("inf"))
    best_sc = (2.0 * half / 7.0).clamp(min=1e-7).to(torch.float16).to(torch.float32)
    best_zp = (mid + 0.5 * best_sc).to(torch.float16).to(torch.float32)

    hw = h_diag.unsqueeze(0) if h_diag is not None else None

    for alpha in shrink_grid:
        lo = mid - alpha * half
        hi = mid + alpha * half
        sc = ((hi - lo) / 7.0).clamp(min=1e-7).to(torch.float16).to(torch.float32)
        sc_safe = sc.clamp(min=1e-7)
        # Centered affine offset: q_c = -4 maps to lo, q_c = +3 maps to hi
        zp = (lo + 4.0 * sc_safe).to(torch.float16).to(torch.float32)
        q_c = torch.round((W_blk - zp.unsqueeze(1)) / sc_safe.unsqueeze(1)).clamp(-4.0, 3.0)
        recon = q_c * sc_safe.unsqueeze(1) + zp.unsqueeze(1)
        diff2 = (W_blk - recon).pow(2)
        if hw is not None:
            err = (diff2 * hw).sum(dim=-1)
        else:
            err = diff2.sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc = torch.where(better, sc_safe, best_sc)
        best_zp = torch.where(better, zp, best_zp)

    return best_sc, best_zp


@torch.no_grad()
def int3_quantize_gptq(
    W: torch.Tensor,
    group_size: int,
    H_blk: Optional[torch.Tensor] = None,
    signs: Optional[torch.Tensor] = None,
    Hinv_U: Optional[torch.Tensor] = None,
    h_rot_diag: Optional[torch.Tensor] = None,
    use_gptq: bool = True,
) -> torch.Tensor:
    """
    Asymmetric INT3 quantization (G=64 or G=128) with optional RHT and column-wise GPTQ.
    Matches bench/hw/int3_lop3_bench.cu FP16 (scale, zp) and q_c in {-4..+3} bit-for-bit.
    """
    N, K = W.shape
    assert K % group_size == 0
    W_dom = apply_rht_right(W, H_blk, signs) if (H_blk is not None and signs is not None) else W

    if not use_gptq:
        Q_dom = torch.empty_like(W_dom)
        for b0 in range(0, K, group_size):
            b1 = b0 + group_size
            W_blk = W_dom[:, b0:b1]
            hd = h_rot_diag[b0:b1] if h_rot_diag is not None else None
            sc, zp = fit_int3_group_params(W_blk, h_diag=hd)
            q_c = torch.round((W_blk - zp.unsqueeze(1)) / sc.unsqueeze(1)).clamp(-4.0, 3.0)
            Q_dom[:, b0:b1] = q_c * sc.unsqueeze(1) + zp.unsqueeze(1)
    else:
        assert Hinv_U is not None
        Work = W_dom.clone()
        Q_dom = torch.empty_like(W_dom)
        for b0 in range(0, K, group_size):
            b1 = b0 + group_size
            W_blk = Work[:, b0:b1]
            hd = h_rot_diag[b0:b1] if h_rot_diag is not None else None
            sc, zp = fit_int3_group_params(W_blk, h_diag=hd)
            Err = torch.zeros_like(W_blk)
            U_blk = Hinv_U[b0:b1, b0:b1]
            for j in range(group_size):
                w_col = W_blk[:, j]
                q_c = torch.round((w_col - zp) / sc).clamp(-4.0, 3.0)
                q_col = q_c * sc + zp
                Q_dom[:, b0 + j] = q_col
                err_j = (w_col - q_col) / U_blk[j, j].clamp(min=1e-8)
                Err[:, j] = err_j
                if j + 1 < group_size:
                    W_blk[:, j + 1 :] -= err_j.unsqueeze(1) * U_blk[j, j + 1 :].unsqueeze(0)
            if b1 < K:
                Work[:, b1:] -= Err @ Hinv_U[b0:b1, b1:]

    if H_blk is not None and signs is not None:
        return inv_rht_right(Q_dom, H_blk, signs)
    return Q_dom


# ============================================================================
# Shared Layer Activation Covariance Model (Identical to eval_qtip_moe_pilot.py)
# ============================================================================


class LayerActivationModel:
    def __init__(self, H_dim: int, device: torch.device, seed: int, outlier_frac: float = 0.02, outlier_scale: float = 6.0):
        gen = torch.Generator(device=device).manual_seed(seed)
        self.H_dim = H_dim
        self.device = device
        self.rank = 48
        self.V = torch.randn((self.rank, H_dim), generator=gen, device=device, dtype=torch.float32) / math.sqrt(float(self.rank))
        cscale = torch.ones((H_dim,), device=device, dtype=torch.float32)
        n_out = max(1, int(H_dim * outlier_frac))
        perm = torch.randperm(H_dim, generator=gen, device=device)
        cscale[perm[:n_out]] = outlier_scale
        self.chan_scale = cscale

    def sample(self, n_tokens: int, seed: int) -> torch.Tensor:
        gen = torch.Generator(device=self.device).manual_seed(seed)
        Z = torch.randn((n_tokens, self.H_dim), generator=gen, device=self.device, dtype=torch.float32)
        U = torch.randn((n_tokens, self.rank), generator=gen, device=self.device, dtype=torch.float32)
        X = (0.55 * Z + 0.85 * (U @ self.V)) * self.chan_scale.unsqueeze(0)
        rms = X.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        return X / rms


def load_safetensors_experts(
    model_dir: Path,
    layer: int,
    expert_indices: List[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx_path = model_dir / "model.safetensors.index.json"
    with open(idx_path, "r") as f:
        wm = json.load(f)["weight_map"]

    gu_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
    dn_key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"

    with safe_open(model_dir / wm[gu_key], framework="pt", device="cpu") as sf:
        sl = sf.get_slice(gu_key)
        gu_list = [sl[e, :, :].to(torch.float32) for e in expert_indices]
    gu = torch.stack(gu_list, dim=0).to(device)
    W_gate = gu[:, :512, :].contiguous()
    W_up = gu[:, 512:, :].contiguous()

    with safe_open(model_dir / wm[dn_key], framework="pt", device="cpu") as sf:
        sl = sf.get_slice(dn_key)
        dn_list = [sl[e, :, :].to(torch.float32) for e in expert_indices]
    W_down = torch.stack(dn_list, dim=0).to(device)
    return W_gate, W_up, W_down


def hessian_rel_mse(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> Tuple[float, float, float]:
    E = W - Q
    w_mse = E.pow(2).sum().item()
    w_eng = W.pow(2).sum().item()
    w_rel_rmse = math.sqrt(w_mse / max(w_eng, 1e-12))
    h_err = ((E @ H) * E).sum().item()
    h_eng = ((W @ H) * W).sum().item()
    h_mse = max(h_err, 0.0) / max(h_eng, 1e-12)
    return w_rel_rmse, math.sqrt(h_mse), h_mse


@dataclass
class RecipeSpec:
    name: str
    bpw_avg: float
    gu_mode: str
    dn_mode: str


def main() -> None:
    ap = argparse.ArgumentParser(description="Sprint 26C Qwen4-35B-A3B Real-Weight INT3 (RHT+GPTQ) vs NVFP4 Fidelity Pilot")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to BF16 Qwen4-35B-A3B safetensors directory")
    ap.add_argument("--layers", type=str, default="0,13,26,39", help="Comma-separated layer indices (default: 0,13,26,39)")
    ap.add_argument("--num-experts", type=int, default=32, help="Experts sampled per layer (default: 32)")
    ap.add_argument("--calib-tokens", type=int, default=4096, help="Full-rank calibration tokens per layer (default: 4096)")
    ap.add_argument("--eval-tokens", type=int, default=1024, help="Held-out unseen eval tokens per layer (default: 1024)")
    ap.add_argument("--nvfp4-h2-dnll-anchor", type=float, default=0.0061,
                    help="Calibrated Qwen4 BF16->NVFP4 H2 delta_nll anchor (default: 0.0061)")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save full JSON summary")
    ap.add_argument("--self-test", action="store_true", help="Run fast synthetic CPU/GPU math sanity test and exit")
    args = ap.parse_args()

    if args.self_test:
        dev = torch.device(args.device)
        torch.manual_seed(0)
        W = torch.randn(64, 256, device=dev) * 0.05
        act_model = LayerActivationModel(256, dev, seed=42)
        X_cal = act_model.sample(2048, seed=100)
        X_ev = act_model.sample(1024, seed=200)
        H_cal = (X_cal.T @ X_cal) / 2048.0
        H_ev = (X_ev.T @ X_ev) / 1024.0
        H_b16 = build_hadamard_matrix(16, dev)
        H_fk = build_hadamard_matrix(256, dev)
        signs = deterministic_signs(256, 0xCAFEBABE, dev)
        u_raw = precompute_gptq_hinv_u(H_cal, damp=0.01)
        H_b16_rot = apply_rht_hessian(H_cal, H_b16, signs)
        u_b16 = precompute_gptq_hinv_u(H_b16_rot, damp=0.01)
        H_fk_rot = apply_rht_hessian(H_cal, H_fk, signs)
        u_fk = precompute_gptq_hinv_u(H_fk_rot, damp=0.01)
        for nm, Q in [
            ("nvfp4_gptq", nvfp4_quantize_gptq(W, H_cal, Hinv_U=u_raw)),
            ("int3_g64_norht", int3_quantize_gptq(W, 64, None, None, u_raw, torch.diag(H_cal))),
            ("int3_g64_b16", int3_quantize_gptq(W, 64, H_b16, signs, u_b16, torch.diag(H_b16_rot))),
            ("int3_g64_fk", int3_quantize_gptq(W, 64, H_fk, signs, u_fk, torch.diag(H_fk_rot))),
            ("int3_g128_b16", int3_quantize_gptq(W, 128, H_b16, signs, u_b16, torch.diag(H_b16_rot))),
            ("int3_g128_fk", int3_quantize_gptq(W, 128, H_fk, signs, u_fk, torch.diag(H_fk_rot))),
        ]:
            wr, hr, _ = hessian_rel_mse(W, Q, H_ev)
            print(f"[self-test held-out] {nm:<16}: w_rmse={wr*100:.2f}%, h_rmse={hr*100:.2f}%")
        return

    if args.model_dir is None:
        ap.error("--model-dir is required unless --self-test is set")

    t0 = time.time()
    device = torch.device(args.device)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed)

    print("=== Sprint 26C Offline Real-Weight Hash-Free INT3 (RHT+GPTQ) vs NVFP4 H2 Fidelity Pilot ===")
    print(f"Model dir   : {args.model_dir}")
    print(f"Device      : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Layers      : {layers} ({args.num_experts} random experts/layer = {len(layers)*args.num_experts} real experts)")
    print(f"Calibration : {args.calib_tokens} full-rank cal tokens -> {args.eval_tokens} unseen held-out eval tokens")
    print(f"ΔNLL anchor : BF16 -> NVFP4 H2 = +{args.nvfp4_h2_dnll_anchor:.4f} (Gate: ΔNLL_vs_H2 <= +0.010, vs_BF16 <= +0.015)\n")

    H_blk16 = build_hadamard_matrix(16, device)
    H_blk2048 = build_hadamard_matrix(2048, device)
    H_blk512 = build_hadamard_matrix(512, device)
    signs_2048 = deterministic_signs(2048, 0xCAFEBABE, device)
    signs_512 = deterministic_signs(512, 0xDEADBEEF, device)

    proj_modes = [
        "nvfp4_rtn",
        "nvfp4_gptq",
        "int3_g64_norht",
        "int3_g64_b16_rtn",
        "int3_g64_b16_gptq",
        "int3_g64_fk_gptq",
        "int3_g128_b16_gptq",
        "int3_g128_fk_gptq",
    ]

    recipes = [
        RecipeSpec("NVFP4 RTN (4.50 bpw)",                     4.500, "nvfp4_rtn",          "nvfp4_rtn"),
        RecipeSpec("NVFP4 H2-GPTQ (4.50 bpw, baseline)",       4.500, "nvfp4_gptq",         "nvfp4_gptq"),
        RecipeSpec("Hybrid 3.83 (INT3-G64-B16 GU + NVFP4 Dn)", 3.833, "int3_g64_b16_gptq",  "nvfp4_gptq"),
        RecipeSpec("Hybrid 3.83 (INT3-G64-FK  GU + NVFP4 Dn)", 3.833, "int3_g64_fk_gptq",   "nvfp4_gptq"),
        RecipeSpec("Hybrid 3.67 (INT3-G128-B16 GU + NVFP4 Dn)",3.667, "int3_g128_b16_gptq", "nvfp4_gptq"),
        RecipeSpec("Hybrid 3.67 (INT3-G128-FK  GU + NVFP4 Dn)",3.667, "int3_g128_fk_gptq",  "nvfp4_gptq"),
        RecipeSpec("INT3 G=64  (3.50 bpw, No-RHT + GPTQ)",     3.500, "int3_g64_norht",     "int3_g64_norht"),
        RecipeSpec("INT3 G=64  (3.50 bpw, B16-RHT + RTN)",     3.500, "int3_g64_b16_rtn",   "int3_g64_b16_rtn"),
        RecipeSpec("INT3 G=64  (3.50 bpw, B16-RHT + GPTQ)",    3.500, "int3_g64_b16_gptq",  "int3_g64_b16_gptq"),
        RecipeSpec("INT3 G=64  (3.50 bpw, FullK-RHT + GPTQ)",  3.500, "int3_g64_fk_gptq",   "int3_g64_fk_gptq"),
        RecipeSpec("INT3 G=128 (3.25 bpw, B16-RHT + GPTQ)",    3.250, "int3_g128_b16_gptq", "int3_g128_b16_gptq"),
        RecipeSpec("INT3 G=128 (3.25 bpw, FullK-RHT + GPTQ)",  3.250, "int3_g128_fk_gptq",  "int3_g128_fk_gptq"),
    ]

    proj_stats: Dict[str, Dict[str, List[Tuple[float, float, float]]]] = {
        m: {"gate": [], "up": [], "down": []} for m in proj_modes
    }
    e2e_stats: Dict[str, List[Tuple[float, float]]] = {r.name: [] for r in recipes}
    layer_e2e: Dict[int, Dict[str, List[float]]] = {L: {r.name: [] for r in recipes} for L in layers}

    def quant_batched_gu(W_all: torch.Tensor, H_cal: torch.Tensor, mode: str, c: Dict[str, torch.Tensor]) -> torch.Tensor:
        E_sub, N, K = W_all.shape
        W_flat = W_all.reshape(E_sub * N, K)
        if mode == "nvfp4_rtn":
            Q_flat = torch.stack([nvfp4_quantize_rtn(W_all[e]) for e in range(E_sub)], dim=0).reshape(E_sub * N, K)
        elif mode == "nvfp4_gptq":
            Q_flat = nvfp4_quantize_gptq(W_flat, H_cal, Hinv_U=c["u_raw"], per_expert_rows=N)
        elif mode == "int3_g64_norht":
            Q_flat = int3_quantize_gptq(W_flat, 64, None, None, c["u_raw"], c["hd_raw"], use_gptq=True)
        elif mode == "int3_g64_b16_rtn":
            Q_flat = int3_quantize_gptq(W_flat, 64, H_blk16, signs_2048, None, c["hd_b16"], use_gptq=False)
        elif mode == "int3_g64_b16_gptq":
            Q_flat = int3_quantize_gptq(W_flat, 64, H_blk16, signs_2048, c["u_b16"], c["hd_b16"], use_gptq=True)
        elif mode == "int3_g64_fk_gptq":
            Q_flat = int3_quantize_gptq(W_flat, 64, H_blk2048, signs_2048, c["u_fk"], c["hd_fk"], use_gptq=True)
        elif mode == "int3_g128_b16_gptq":
            Q_flat = int3_quantize_gptq(W_flat, 128, H_blk16, signs_2048, c["u_b16"], c["hd_b16"], use_gptq=True)
        elif mode == "int3_g128_fk_gptq":
            Q_flat = int3_quantize_gptq(W_flat, 128, H_blk2048, signs_2048, c["u_fk"], c["hd_fk"], use_gptq=True)
        else:
            raise ValueError(mode)
        return Q_flat.reshape(E_sub, N, K)

    def quant_single_dn(W: torch.Tensor, H_cal: torch.Tensor, mode: str, c: Dict[str, torch.Tensor]) -> torch.Tensor:
        if mode == "nvfp4_rtn":
            return nvfp4_quantize_rtn(W)
        elif mode == "nvfp4_gptq":
            return nvfp4_quantize_gptq(W, H_cal, Hinv_U=c["u_raw"])
        elif mode == "int3_g64_norht":
            return int3_quantize_gptq(W, 64, None, None, c["u_raw"], c["hd_raw"], use_gptq=True)
        elif mode == "int3_g64_b16_rtn":
            return int3_quantize_gptq(W, 64, H_blk16, signs_512, None, c["hd_b16"], use_gptq=False)
        elif mode == "int3_g64_b16_gptq":
            return int3_quantize_gptq(W, 64, H_blk16, signs_512, c["u_b16"], c["hd_b16"], use_gptq=True)
        elif mode == "int3_g64_fk_gptq":
            return int3_quantize_gptq(W, 64, H_blk512, signs_512, c["u_fk"], c["hd_fk"], use_gptq=True)
        elif mode == "int3_g128_b16_gptq":
            return int3_quantize_gptq(W, 128, H_blk16, signs_512, c["u_b16"], c["hd_b16"], use_gptq=True)
        elif mode == "int3_g128_fk_gptq":
            return int3_quantize_gptq(W, 128, H_blk512, signs_512, c["u_fk"], c["hd_fk"], use_gptq=True)
        else:
            raise ValueError(mode)

    for L in layers:
        t_layer = time.time()
        exp_ids = sorted(rng.choice(256, size=args.num_experts, replace=False).tolist())
        W_gate_all, W_up_all, W_down_all = load_safetensors_experts(args.model_dir, L, exp_ids, device)

        act_model = LayerActivationModel(2048, device, seed=args.seed + L * 997)
        X_cal = act_model.sample(args.calib_tokens, seed=args.seed + L * 101 + 1)
        X_ev = act_model.sample(args.eval_tokens, seed=args.seed + L * 101 + 2)
        H_x_cal = (X_cal.T @ X_cal) / float(args.calib_tokens)
        H_x_ev = (X_ev.T @ X_ev) / float(args.eval_tokens)

        H_x_b16 = apply_rht_hessian(H_x_cal, H_blk16, signs_2048)
        H_x_fk = apply_rht_hessian(H_x_cal, H_blk2048, signs_2048)
        hx_cache = {
            "u_raw": precompute_gptq_hinv_u(H_x_cal, damp=0.01),
            "hd_raw": torch.diag(H_x_cal).clamp(min=1e-8),
            "u_b16": precompute_gptq_hinv_u(H_x_b16, damp=0.01),
            "hd_b16": torch.diag(H_x_b16).clamp(min=1e-8),
            "u_fk": precompute_gptq_hinv_u(H_x_fk, damp=0.01),
            "hd_fk": torch.diag(H_x_fk).clamp(min=1e-8),
        }

        Qg_all: Dict[str, torch.Tensor] = {}
        Qu_all: Dict[str, torch.Tensor] = {}
        for mode in proj_modes:
            Qg_all[mode] = quant_batched_gu(W_gate_all, H_x_cal, mode, hx_cache)
            Qu_all[mode] = quant_batched_gu(W_up_all, H_x_cal, mode, hx_cache)

        for ei in range(args.num_experts):
            Wg = W_gate_all[ei]
            Wu = W_up_all[ei]
            Wd = W_down_all[ei]

            mid_cal = torch.nn.functional.silu(X_cal @ Wg.T) * (X_cal @ Wu.T)
            H_mid_cal = (mid_cal.T @ mid_cal) / float(args.calib_tokens)

            mid_ev = torch.nn.functional.silu(X_ev @ Wg.T) * (X_ev @ Wu.T)
            y_ref = mid_ev @ Wd.T
            y_eng = y_ref.pow(2).sum().item()
            H_mid_ev = (mid_ev.T @ mid_ev) / float(args.eval_tokens)

            H_m_b16 = apply_rht_hessian(H_mid_cal, H_blk16, signs_512)
            H_m_fk = apply_rht_hessian(H_mid_cal, H_blk512, signs_512)
            hm_cache = {
                "u_raw": precompute_gptq_hinv_u(H_mid_cal, damp=0.02),
                "hd_raw": torch.diag(H_mid_cal).clamp(min=1e-8),
                "u_b16": precompute_gptq_hinv_u(H_m_b16, damp=0.02),
                "hd_b16": torch.diag(H_m_b16).clamp(min=1e-8),
                "u_fk": precompute_gptq_hinv_u(H_m_fk, damp=0.02),
                "hd_fk": torch.diag(H_m_fk).clamp(min=1e-8),
            }

            Qd_map: Dict[str, torch.Tensor] = {}
            for mode in proj_modes:
                Qg = Qg_all[mode][ei]
                Qu = Qu_all[mode][ei]
                Qd = quant_single_dn(Wd, H_mid_cal, mode, hm_cache)
                Qd_map[mode] = Qd
                proj_stats[mode]["gate"].append(hessian_rel_mse(Wg, Qg, H_x_ev))
                proj_stats[mode]["up"].append(hessian_rel_mse(Wu, Qu, H_x_ev))
                proj_stats[mode]["down"].append(hessian_rel_mse(Wd, Qd, H_mid_ev))

            for r in recipes:
                g_q = X_ev @ Qg_all[r.gu_mode][ei].T
                u_q = X_ev @ Qu_all[r.gu_mode][ei].T
                mid_q = torch.nn.functional.silu(g_q) * u_q
                y_q = mid_q @ Qd_map[r.dn_mode].T
                err_mse = (y_q - y_ref).pow(2).sum().item() / max(y_eng, 1e-12)
                err_rmse = math.sqrt(err_mse)
                e2e_stats[r.name].append((err_rmse, err_mse))
                layer_e2e[L][r.name].append(err_rmse)

        print(f"  [Layer {L:2d}] evaluated {args.num_experts} real BF16 experts in {time.time() - t_layer:.1f}s")

    print("\n=== 1. Held-Out Projection Quantization Error (Real Qwen4-35B-A3B BF16, 4L x 32E = 128E) ===")
    print(f"{'Mode':<22} | {'gate W/H RMSE':>16} | {'up W/H RMSE':>16} | {'down W/H RMSE':>16} | {'Avg H-SQNR':>10}")
    print("-" * 92)
    proj_summary = {}
    for m in proj_modes:
        row = {}
        for p in ("gate", "up", "down"):
            arr = np.array(proj_stats[m][p])
            w_rmse = float(np.sqrt(np.mean(arr[:, 0] ** 2)))
            h_rmse = float(np.sqrt(np.mean(arr[:, 2])))
            row[p] = {"w_rmse": w_rmse, "h_rmse": h_rmse, "h_mse": float(np.mean(arr[:, 2]))}
        avg_hmse = (row["gate"]["h_mse"] + row["up"]["h_mse"] + row["down"]["h_mse"]) / 3.0
        sqnr_db = -10.0 * math.log10(max(avg_hmse, 1e-12))
        row["avg_h_sqnr_db"] = sqnr_db
        proj_summary[m] = row
        print(
            f"{m:<22} | {row['gate']['w_rmse']*100:6.2f}%/{row['gate']['h_rmse']*100:6.2f}% "
            f"| {row['up']['w_rmse']*100:6.2f}%/{row['up']['h_rmse']*100:6.2f}% "
            f"| {row['down']['w_rmse']*100:6.2f}%/{row['down']['h_rmse']*100:6.2f}% "
            f"| {sqnr_db:8.2f} dB"
        )

    base_name = "NVFP4 H2-GPTQ (4.50 bpw, baseline)"
    base_mse = float(np.mean([x[1] for x in e2e_stats[base_name]]))
    base_rmse = math.sqrt(base_mse)
    anchor = args.nvfp4_h2_dnll_anchor

    print("\n=== 2. Held-Out End-to-End Expert MLP Distortion & Projected Qwen4 ΔNLL ===")
    print(
        f"{'Recipe':<42} | {'bpw':>5} | {'E2E RMSE':>8} | {'MSE/H2':>6} | "
        f"{'ΔNLL vs BF16':>12} | {'ΔNLL vs H2':>10} | {'Gate':>8}"
    )
    print("-" * 108)
    recipe_summary = {}
    for r in recipes:
        arr = np.array(e2e_stats[r.name])
        e2e_mse = float(np.mean(arr[:, 1]))
        e2e_rmse = math.sqrt(e2e_mse)
        ratio = e2e_mse / max(base_mse, 1e-12)
        dnll_bf16 = anchor * ratio
        dnll_h2 = anchor * (ratio - 1.0)
        gate = "PASS" if (dnll_h2 <= 0.010 and dnll_bf16 <= 0.015) else ("BORDER" if dnll_h2 <= 0.010 else "FAIL")
        recipe_summary[r.name] = {
            "bpw": r.bpw_avg,
            "e2e_rmse": e2e_rmse,
            "e2e_mse": e2e_mse,
            "mse_ratio_vs_h2": ratio,
            "proj_dnll_vs_bf16": dnll_bf16,
            "proj_dnll_vs_h2": dnll_h2,
            "gate": gate,
            "per_layer_rmse": {str(L): float(np.sqrt(np.mean(np.square(layer_e2e[L][r.name])))) for L in layers},
        }
        print(
            f"{r.name:<42} | {r.bpw_avg:5.2f} | {e2e_rmse*100:7.2f}% | {ratio:5.2f}x | "
            f"{dnll_bf16:+12.4f} | {dnll_h2:+10.4f} | {gate:>8}"
        )

    print("\n=== 3. Per-Layer Held-Out E2E MLP RMSE (%) Across Depth ===")
    hdr = f"{'Recipe':<42} | " + " | ".join(f"L{L:<5d}" for L in layers)
    print(hdr)
    print("-" * len(hdr))
    for r in recipes:
        vals = " | ".join(f"{recipe_summary[r.name]['per_layer_rmse'][str(L)]*100:5.2f}%" for L in layers)
        print(f"{r.name:<42} | {vals}")

    print(f"\nCompleted in {time.time() - t0:.1f}s (NVFP4 H2 baseline E2E RMSE = {base_rmse*100:.2f}%).")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(
                {
                    "layers": layers,
                    "num_experts_per_layer": args.num_experts,
                    "calib_tokens": args.calib_tokens,
                    "eval_tokens": args.eval_tokens,
                    "nvfp4_h2_dnll_anchor": anchor,
                    "projection_summary": proj_summary,
                    "recipe_summary": recipe_summary,
                },
                f,
                indent=2,
            )
        print(f"Saved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
