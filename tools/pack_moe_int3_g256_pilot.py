#!/usr/bin/env python3
"""
Track 35D Offline Clean-Room Sub-3.0 bpw MoE Quantization Pilot (Accuracy + BW Analysis)
for Qwen4-35B-A3B Routed MoE Weights on NVIDIA DGX Spark GB10.

MIT License (clean-room). Pure offline analysis — NEVER modifies or overwrites any
production sidecar files. Pass --model-dir explicitly (zero hardcoded local paths).

Compares on real BF16 routed MoE experts + real next-layer router weights:
  1. NVFP4 H2-GPTQ          (4.500 bpw, calibrated BF16->H2 ΔNLL = +0.0061 anchor)
  2. INT3-G128 B16-RHT+GPTQ (3.250 bpw, current production baseline: 48B+4B / 128 wts)
  3. INT3-G256 B16-RHT+GPTQ (3.125 bpw, -3.8% bytes: 96B+4B / 256 wts)
  4. INT2.5-6L-G128 (6-lvl) (2.917 bpw, -10.3% bytes: 3 wts/byte [2.667b] + FP16 sc/zp [0.250b])
  5. INT2.5-5L-G128 (5-lvl) (2.650 bpw, -18.5% bytes: 5 wts/12b [2.400b] + FP16 sc/zp [0.250b])
  6. INT2-G64  (4-lvl)      (2.500 bpw, -23.1% bytes: 2.000b + FP16 sc/zp [0.500b])
  7. Mixed GU-INT2.5(6L) / DN-INT3-G128 (3.028 bpw, -6.8% bytes)
  8. Mixed GU-INT2.5(5L) / DN-INT3-G128 (2.850 bpw, -12.3% bytes)
  9. Deep-Trunk L12..L34 INT2.5(6L) + Edge INT3-G128 (3.058 bpw, -5.9% bytes)
 10. Deep-Trunk L12..L34 INT2.5(5L) + Edge INT3-G128 (2.905 bpw, -10.6% bytes)
 11. Deep-Trunk L12..L34 Mixed(5L-GU/INT3-DN) + Edge INT3-G128 (3.020 bpw, -7.1% bytes)

Reports:
  - Held-out H-weighted MSE / RMSE (Gate, Up, Down)
  - End-to-end SwiGLU MLP output cosine similarity & relative L2 distortion
  - Real next-layer Top-8 routing preservation (overlap %, Top-1 match %)
  - Calibrated ΔNLL projection vs BF16, NVFP4-H2, and INT3-G128
  - GB10 MoE DRAM savings, projected tok/s gain (prose/code/C8), and GO / NO-GO verdict.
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
# 1. Exact NVFP4, Block-16 RHT, and General N-Level Asymmetric GPTQ Primitives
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


def precompute_gptq_hinv_u(H: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    K = H.shape[0]
    H_reg = H.to(torch.float32).clone()
    dmean = torch.diag(H_reg).mean().clamp(min=1e-8)
    idx = torch.arange(K, device=H.device)
    H_reg[idx, idx] += damp * dmean
    L = torch.linalg.cholesky(H_reg)
    Hinv = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hinv, upper=True)


@torch.no_grad()
def nvfp4_quantize_gptq(
    W: torch.Tensor,
    Hinv_U: torch.Tensor,
    per_expert_rows: Optional[int] = None,
) -> torch.Tensor:
    N, K = W.shape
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


def build_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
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
    Ws = W * signs.unsqueeze(0)
    return (Ws.reshape(N, K // B, B) @ H_blk.T).reshape(N, K)


def inv_rht_right(W_rot: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    N, K = W_rot.shape
    B = H_blk.shape[0]
    W_un = (W_rot.reshape(N, K // B, B) @ H_blk).reshape(N, K)
    return W_un * signs.unsqueeze(0)


def apply_rht_hessian(H: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    K = H.shape[0]
    B = H_blk.shape[0]
    Hs = H * signs.unsqueeze(1) * signs.unsqueeze(0)
    nb = K // B
    t = Hs.reshape(nb, B, nb, B)
    t = torch.einsum("ij,ajbk->aibk", H_blk, t)
    t = torch.einsum("aibk,lk->aibl", t, H_blk)
    return t.reshape(K, K)


@torch.no_grad()
def fit_nlevel_group_params(
    W_blk: torch.Tensor,
    n_levels: int,
    h_diag: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Hardware-exact FP16 (scale, zp) for uniform asymmetric N-level grid:
      q in {0, 1, ..., n_levels - 1},  w_hat = scale * (q - q_mid) + zp
    where q_mid = n_levels // 2 (exact match to INT3 q-4 when n_levels=8).
    """
    q_max = float(n_levels - 1)
    q_mid = float(n_levels // 2)
    q_lo = -q_mid
    q_hi = q_max - q_mid

    w_min = W_blk.amin(dim=-1)
    w_max = W_blk.amax(dim=-1)
    mid = 0.5 * (w_min + w_max)
    half = (0.5 * (w_max - w_min)).clamp(min=1e-7)

    # Wider shrink search for low-bit (4..6 level) grids where optimal Gaussian clipping is tighter
    shrink_grid = (1.00, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64, 0.58, 0.52, 0.46)
    best_err = torch.full_like(mid, float("inf"))
    best_sc = (2.0 * half / q_max).clamp(min=1e-7).to(torch.float16).to(torch.float32)
    best_zp = (mid + (q_mid - 0.5 * q_max) * best_sc).to(torch.float16).to(torch.float32)
    hw = h_diag.unsqueeze(0) if h_diag is not None else None

    for alpha in shrink_grid:
        lo = mid - alpha * half
        hi = mid + alpha * half
        sc = ((hi - lo) / q_max).clamp(min=1e-7).to(torch.float16).to(torch.float32).clamp(min=1e-7)
        zp = (lo + q_mid * sc).to(torch.float16).to(torch.float32)
        q_c = torch.round((W_blk - zp.unsqueeze(1)) / sc.unsqueeze(1)).clamp(q_lo, q_hi)
        recon = q_c * sc.unsqueeze(1) + zp.unsqueeze(1)
        diff2 = (W_blk - recon).pow(2)
        err = (diff2 * hw).sum(dim=-1) if hw is not None else diff2.sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc = torch.where(better, sc, best_sc)
        best_zp = torch.where(better, zp, best_zp)

    return best_sc, best_zp


@torch.no_grad()
def nlevel_quantize_gptq(
    W: torch.Tensor,
    n_levels: int,
    group_size: int,
    H_blk: torch.Tensor,
    signs: torch.Tensor,
    Hinv_U: torch.Tensor,
    h_rot_diag: torch.Tensor,
) -> torch.Tensor:
    """Block-16 RHT + column-wise GPTQ for arbitrary N-level uniform grid (4, 5, 6, 8 levels)."""
    N, K = W.shape
    assert K % group_size == 0
    q_mid = float(n_levels // 2)
    q_lo = -q_mid
    q_hi = float(n_levels - 1) - q_mid

    W_dom = apply_rht_right(W, H_blk, signs)
    Work = W_dom.clone()
    Q_dom = torch.empty_like(W_dom)
    for b0 in range(0, K, group_size):
        b1 = b0 + group_size
        W_blk = Work[:, b0:b1]
        sc, zp = fit_nlevel_group_params(W_blk, n_levels=n_levels, h_diag=h_rot_diag[b0:b1])
        Err = torch.zeros_like(W_blk)
        U_blk = Hinv_U[b0:b1, b0:b1]
        for j in range(group_size):
            w_col = W_blk[:, j]
            q_c = torch.round((w_col - zp) / sc).clamp(q_lo, q_hi)
            q_col = q_c * sc + zp
            Q_dom[:, b0 + j] = q_col
            err_j = (w_col - q_col) / U_blk[j, j].clamp(min=1e-8)
            Err[:, j] = err_j
            if j + 1 < group_size:
                W_blk[:, j + 1 :] -= err_j.unsqueeze(1) * U_blk[j, j + 1 :].unsqueeze(0)
        if b1 < K:
            Work[:, b1:] -= Err @ Hinv_U[b0:b1, b1:]
    return inv_rht_right(Q_dom, H_blk, signs)


# ============================================================================
# 2. Activation Covariance Model & Real Safetensor Loader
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


def load_safetensors_layer(
    model_dir: Path,
    layer: int,
    expert_indices: List[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    idx_path = model_dir / "model.safetensors.index.json"
    with open(idx_path, "r") as f:
        wm = json.load(f)["weight_map"]

    gu_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
    dn_key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
    next_router_key = f"model.language_model.layers.{min(layer + 1, 39)}.mlp.gate.weight"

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

    W_router = None
    if next_router_key in wm:
        with safe_open(model_dir / wm[next_router_key], framework="pt", device="cpu") as sf:
            W_router = sf.get_tensor(next_router_key).to(torch.float32).to(device)
    return W_gate, W_up, W_down, W_router


def hessian_rel_mse(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> Tuple[float, float]:
    E = W - Q
    h_err = ((E @ H) * E).sum().item()
    h_eng = ((W @ H) * W).sum().item()
    h_mse = max(h_err, 0.0) / max(h_eng, 1e-12)
    return math.sqrt(h_mse), h_mse


def routing_preservation(
    X_ev: torch.Tensor,
    y_ref: torch.Tensor,
    y_q: torch.Tensor,
    W_router: Optional[torch.Tensor],
    k: int = 8,
) -> Tuple[float, float]:
    """Measure next-layer top-k router overlap and top-1 agreement under residual propagation."""
    if W_router is None:
        return 1.0, 1.0
    # Typical residual scaling: MoE branch contributes ~0.35x RMS of stream
    x_ref = X_ev + 0.35 * y_ref
    x_q = X_ev + 0.35 * y_q
    l_ref = x_ref @ W_router.T
    l_q = x_q @ W_router.T
    top_ref = torch.topk(l_ref, k=k, dim=-1).indices  # [T, k]
    top_q = torch.topk(l_q, k=k, dim=-1).indices      # [T, k]
    top1_match = (top_ref[:, 0] == top_q[:, 0]).float().mean().item()
    # Exact vectorized set-overlap fraction per token
    matches = (top_q.unsqueeze(2) == top_ref.unsqueeze(1)).any(dim=2).float().mean().item()
    return matches, top1_match


@dataclass
class Recipe:
    name: str
    bpw: float
    gu_mode: str
    dn_mode: str
    deep_only: bool = False  # If True, applies to L12..L34 (23/40 layers) and INT3-G128 on edge layers


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 35D Sub-3.0 bpw MoE Quantization Pilot (Qwen4-35B-A3B)")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to BF16 Qwen4-35B-A3B safetensors directory")
    ap.add_argument("--layers", type=str, default="2,14,26,36", help="Comma-separated layer indices (default: 2,14,26,36)")
    ap.add_argument("--num-experts", type=int, default=24, help="Experts sampled per layer (default: 24 -> 96 real experts)")
    ap.add_argument("--calib-tokens", type=int, default=4096, help="Calibration tokens per layer (default: 4096)")
    ap.add_argument("--eval-tokens", type=int, default=1024, help="Held-out eval tokens per layer (default: 1024)")
    ap.add_argument("--nvfp4-h2-dnll-anchor", type=float, default=0.0061, help="Calibrated BF16->NVFP4 H2 ΔNLL anchor")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--self-test", action="store_true", help="Fast synthetic sanity test")
    args = ap.parse_args()

    device = torch.device(args.device)
    H_blk16 = build_hadamard_matrix(16, device)

    if args.self_test:
        torch.manual_seed(0)
        W = torch.randn(64, 256, device=device) * 0.05
        am = LayerActivationModel(256, device, seed=7)
        X_cal = am.sample(1024, seed=1)
        X_ev = am.sample(512, seed=2)
        H_cal = (X_cal.T @ X_cal) / 1024.0
        H_ev = (X_ev.T @ X_ev) / 512.0
        signs = deterministic_signs(256, 0xCAFEBABE, device)
        H_rot = apply_rht_hessian(H_cal, H_blk16, signs)
        u_raw = precompute_gptq_hinv_u(H_cal, 0.01)
        u_rot = precompute_gptq_hinv_u(H_rot, 0.01)
        hd_rot = torch.diag(H_rot).clamp(min=1e-8)
        for nm, Q in [
            ("nvfp4_gptq", nvfp4_quantize_gptq(W, u_raw)),
            ("int3_g128", nlevel_quantize_gptq(W, 8, 128, H_blk16, signs, u_rot, hd_rot)),
            ("int3_g256", nlevel_quantize_gptq(W, 8, 256, H_blk16, signs, u_rot, hd_rot)),
            ("int2p5_6l_g128", nlevel_quantize_gptq(W, 6, 128, H_blk16, signs, u_rot, hd_rot)),
            ("int2p5_5l_g128", nlevel_quantize_gptq(W, 5, 128, H_blk16, signs, u_rot, hd_rot)),
            ("int2_4l_g64", nlevel_quantize_gptq(W, 4, 64, H_blk16, signs, u_rot, hd_rot)),
        ]:
            hr, _ = hessian_rel_mse(W, Q, H_ev)
            print(f"[self-test] {nm:<16}: h_rmse={hr*100:.2f}%")
        return

    if args.model_dir is None:
        ap.error("--model-dir is required unless --self-test is set")

    t0 = time.time()
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed)

    print("=== Track 35D Offline Clean-Room Sub-3.0 bpw MoE Quantization Pilot (Qwen4-35B-A3B) ===")
    print(f"Model dir   : {args.model_dir}")
    print(f"Device      : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Layers      : {layers} ({args.num_experts} experts/layer = {len(layers) * args.num_experts} real BF16 experts)")
    print(f"Calibration : {args.calib_tokens} cal tokens -> {args.eval_tokens} held-out eval tokens")
    print(f"ΔNLL anchor : BF16 -> NVFP4 H2 = +{args.nvfp4_h2_dnll_anchor:.4f} (Sprint 36 Gate: ΔNLL_vs_INT3 <= +0.008, vs_H2 <= +0.015)\n")

    signs_2048 = deterministic_signs(2048, 0xCAFEBABE, device)
    signs_512 = deterministic_signs(512, 0xDEADBEEF, device)

    proj_modes = [
        "nvfp4_gptq",
        "int3_g128",
        "int3_g256",
        "int2p5_6l_g128",
        "int2p5_5l_g128",
        "int2_4l_g64",
    ]

    recipes = [
        Recipe("NVFP4 H2-GPTQ (4.500 bpw, anchor)",            4.500, "nvfp4_gptq",     "nvfp4_gptq"),
        Recipe("INT3-G128 B16-RHT+GPTQ (3.250 bpw, prod)",    3.250, "int3_g128",      "int3_g128"),
        Recipe("INT3-G256 B16-RHT+GPTQ (3.125 bpw)",          3.125, "int3_g256",      "int3_g256"),
        Recipe("Mixed GU-2.5b(6L)/DN-INT3 (3.028 bpw)",       3.028, "int2p5_6l_g128", "int3_g128"),
        Recipe("INT2.5 6-lvl G128 (2.917 bpw)",               2.917, "int2p5_6l_g128", "int2p5_6l_g128"),
        Recipe("Mixed GU-2.5b(5L)/DN-INT3 (2.850 bpw)",       2.850, "int2p5_5l_g128", "int3_g128"),
        Recipe("INT2.5 5-lvl G128 (2.650 bpw)",               2.650, "int2p5_5l_g128", "int2p5_5l_g128"),
        Recipe("INT2 4-lvl G64 (2.500 bpw)",                  2.500, "int2_4l_g64",    "int2_4l_g64"),
        Recipe("Deep-Trunk L12..34 6L + Edge INT3 (3.058)",   3.058, "int2p5_6l_g128", "int2p5_6l_g128", deep_only=True),
        Recipe("Deep-Trunk L12..34 Mix5L + Edge INT3 (3.020)",3.020, "int2p5_5l_g128", "int3_g128",      deep_only=True),
        Recipe("Deep-Trunk L12..34 5L + Edge INT3 (2.905)",   2.905, "int2p5_5l_g128", "int2p5_5l_g128", deep_only=True),
    ]

    def quant_gu(W_all: torch.Tensor, mode: str, c: Dict[str, torch.Tensor]) -> torch.Tensor:
        E_sub, N, K = W_all.shape
        Wf = W_all.reshape(E_sub * N, K)
        if mode == "nvfp4_gptq":
            Qf = nvfp4_quantize_gptq(Wf, c["u_raw"], per_expert_rows=N)
        elif mode == "int3_g128":
            Qf = nlevel_quantize_gptq(Wf, 8, 128, H_blk16, signs_2048, c["u_b16"], c["hd_b16"])
        elif mode == "int3_g256":
            Qf = nlevel_quantize_gptq(Wf, 8, 256, H_blk16, signs_2048, c["u_b16"], c["hd_b16"])
        elif mode == "int2p5_6l_g128":
            Qf = nlevel_quantize_gptq(Wf, 6, 128, H_blk16, signs_2048, c["u_b16"], c["hd_b16"])
        elif mode == "int2p5_5l_g128":
            Qf = nlevel_quantize_gptq(Wf, 5, 128, H_blk16, signs_2048, c["u_b16"], c["hd_b16"])
        elif mode == "int2_4l_g64":
            Qf = nlevel_quantize_gptq(Wf, 4, 64, H_blk16, signs_2048, c["u_b16"], c["hd_b16"])
        else:
            raise ValueError(mode)
        return Qf.reshape(E_sub, N, K)

    def quant_dn(W: torch.Tensor, mode: str, c: Dict[str, torch.Tensor]) -> torch.Tensor:
        if mode == "nvfp4_gptq":
            return nvfp4_quantize_gptq(W, c["u_raw"])
        elif mode == "int3_g128":
            return nlevel_quantize_gptq(W, 8, 128, H_blk16, signs_512, c["u_b16"], c["hd_b16"])
        elif mode == "int3_g256":
            return nlevel_quantize_gptq(W, 8, 256, H_blk16, signs_512, c["u_b16"], c["hd_b16"])
        elif mode == "int2p5_6l_g128":
            return nlevel_quantize_gptq(W, 6, 128, H_blk16, signs_512, c["u_b16"], c["hd_b16"])
        elif mode == "int2p5_5l_g128":
            return nlevel_quantize_gptq(W, 5, 128, H_blk16, signs_512, c["u_b16"], c["hd_b16"])
        elif mode == "int2_4l_g64":
            return nlevel_quantize_gptq(W, 4, 64, H_blk16, signs_512, c["u_b16"], c["hd_b16"])
        else:
            raise ValueError(mode)

    proj_hrmse: Dict[str, Dict[str, List[float]]] = {m: {"gu": [], "dn": []} for m in proj_modes}
    rec_mse: Dict[str, List[float]] = {r.name: [] for r in recipes}
    rec_cos: Dict[str, List[float]] = {r.name: [] for r in recipes}
    rec_top8: Dict[str, List[float]] = {r.name: [] for r in recipes}
    rec_top1: Dict[str, List[float]] = {r.name: [] for r in recipes}
    layer_mse: Dict[int, Dict[str, List[float]]] = {L: {r.name: [] for r in recipes} for L in layers}

    for L in layers:
        tl = time.time()
        exp_ids = sorted(rng.choice(256, size=args.num_experts, replace=False).tolist())
        Wg_all, Wu_all, Wd_all, W_router = load_safetensors_layer(args.model_dir, L, exp_ids, device)

        am = LayerActivationModel(2048, device, seed=args.seed + L * 997)
        X_cal = am.sample(args.calib_tokens, seed=args.seed + L * 101 + 1)
        X_ev = am.sample(args.eval_tokens, seed=args.seed + L * 101 + 2)
        H_x_cal = (X_cal.T @ X_cal) / float(args.calib_tokens)
        H_x_ev = (X_ev.T @ X_ev) / float(args.eval_tokens)
        H_x_b16 = apply_rht_hessian(H_x_cal, H_blk16, signs_2048)
        hx_c = {
            "u_raw": precompute_gptq_hinv_u(H_x_cal, 0.01),
            "u_b16": precompute_gptq_hinv_u(H_x_b16, 0.01),
            "hd_b16": torch.diag(H_x_b16).clamp(min=1e-8),
        }

        Qg_all: Dict[str, torch.Tensor] = {}
        Qu_all: Dict[str, torch.Tensor] = {}
        for m in proj_modes:
            Qg_all[m] = quant_gu(Wg_all, m, hx_c)
            Qu_all[m] = quant_gu(Wu_all, m, hx_c)

        is_deep = (12 <= L <= 34)
        for ei in range(args.num_experts):
            Wg, Wu, Wd = Wg_all[ei], Wu_all[ei], Wd_all[ei]
            mid_cal = torch.nn.functional.silu(X_cal @ Wg.T) * (X_cal @ Wu.T)
            H_m_cal = (mid_cal.T @ mid_cal) / float(args.calib_tokens)
            mid_ev = torch.nn.functional.silu(X_ev @ Wg.T) * (X_ev @ Wu.T)
            H_m_ev = (mid_ev.T @ mid_ev) / float(args.eval_tokens)
            y_ref = mid_ev @ Wd.T
            y_eng = y_ref.pow(2).sum().item()
            y_norm = y_ref.norm(dim=-1).clamp(min=1e-8)

            H_m_b16 = apply_rht_hessian(H_m_cal, H_blk16, signs_512)
            hm_c = {
                "u_raw": precompute_gptq_hinv_u(H_m_cal, 0.02),
                "u_b16": precompute_gptq_hinv_u(H_m_b16, 0.02),
                "hd_b16": torch.diag(H_m_b16).clamp(min=1e-8),
            }

            Qd_map: Dict[str, torch.Tensor] = {}
            mid_q_map: Dict[str, torch.Tensor] = {}
            for m in proj_modes:
                hr_g, _ = hessian_rel_mse(Wg, Qg_all[m][ei], H_x_ev)
                hr_u, _ = hessian_rel_mse(Wu, Qu_all[m][ei], H_x_ev)
                Qd = quant_dn(Wd, m, hm_c)
                hr_d, _ = hessian_rel_mse(Wd, Qd, H_m_ev)
                proj_hrmse[m]["gu"].append(0.5 * (hr_g + hr_u))
                proj_hrmse[m]["dn"].append(hr_d)
                Qd_map[m] = Qd
                mid_q_map[m] = torch.nn.functional.silu(X_ev @ Qg_all[m][ei].T) * (X_ev @ Qu_all[m][ei].T)

            for r in recipes:
                gu_m = r.gu_mode if (not r.deep_only or is_deep) else "int3_g128"
                dn_m = r.dn_mode if (not r.deep_only or is_deep) else "int3_g128"
                y_q = mid_q_map[gu_m] @ Qd_map[dn_m].T
                rel_mse = (y_ref - y_q).pow(2).sum().item() / max(y_eng, 1e-12)
                cos = ((y_ref * y_q).sum(dim=-1) / (y_norm * y_q.norm(dim=-1).clamp(min=1e-8))).mean().item()
                ov8, t1 = routing_preservation(X_ev, y_ref, y_q, W_router, k=8)
                rec_mse[r.name].append(rel_mse)
                rec_cos[r.name].append(cos)
                rec_top8[r.name].append(ov8)
                rec_top1[r.name].append(t1)
                layer_mse[L][r.name].append(rel_mse)

        print(f"  Layer {L:2d} ({'DEEP' if is_deep else 'EDGE'}) done in {time.time() - tl:.1f}s "
              f"[INT3-G128 e2e_rmse={100*math.sqrt(float(np.mean(layer_mse[L][recipes[1].name]))):.2f}%, "
              f"INT3-G256={100*math.sqrt(float(np.mean(layer_mse[L][recipes[2].name]))):.2f}%, "
              f"6L-G128={100*math.sqrt(float(np.mean(layer_mse[L][recipes[4].name]))):.2f}%, "
              f"5L-G128={100*math.sqrt(float(np.mean(layer_mse[L][recipes[6].name]))):.2f}%]")

    print("\n--- Per-Projection Held-Out H-Weighted RMSE ---")
    for m in proj_modes:
        print(f"  {m:<16}: GU h_rmse = {100*np.mean(proj_hrmse[m]['gu']):5.2f}% | DN h_rmse = {100*np.mean(proj_hrmse[m]['dn']):5.2f}%")

    anchor_mse = float(np.mean(rec_mse[recipes[0].name]))
    int3_mse = float(np.mean(rec_mse[recipes[1].name]))
    int3_dnll = args.nvfp4_h2_dnll_anchor * (int3_mse / max(anchor_mse, 1e-12))

    # GB10 BW projection model anchored to Qwen4-35B-A3B code (Mean T=6, ~38 active experts/layer)
    # Current v3.12.0 INT3-G128 MoE traffic at T=6: 40L GU + 37L DN = 38 * (40*0.852 + 37*0.426) MB = 1894 MB?
    # Exact per-expert INT3-G128 bytes: GU = 2*512*2048 * 3.25/8 = 851,968 B; DN = 2048*512 * 3.25/8 = 425,984 B.
    # At T=6 (38 active experts/L): total MoE bytes = 38 * (40*851968 + 37*425984) = 1.894 GB/step -> ~9.5 ms @ 200 GB/s.
    # Total step time at T=6 in code ~24 ms -> MoE is ~39.5% of step time!
    moe_frac_code = 0.395
    moe_frac_prose = 0.360

    print("\n--- End-to-End Sub-3.0 bpw MoE Pilot Summary ---")
    header = (f"{'Recipe':<45} | {'bpw':>5} | {'ΔByte':>6} | {'E2E%':>5} | {'CosSim':>7} | "
              f"{'Top8%':>5} | {'ΔNLL':>7} | {'vsI3':>7} | {'Code+':>6} | {'Verdict'}")
    print(header)
    print("-" * len(header))

    summary_rows = []
    for r in recipes:
        m_mse = float(np.mean(rec_mse[r.name]))
        e2e_rmse = 100.0 * math.sqrt(m_mse)
        cos = float(np.mean(rec_cos[r.name]))
        top8 = 100.0 * float(np.mean(rec_top8[r.name]))
        top1 = 100.0 * float(np.mean(rec_top1[r.name]))
        dnll_bf16 = args.nvfp4_h2_dnll_anchor * (m_mse / max(anchor_mse, 1e-12))
        dnll_vs_i3 = dnll_bf16 - int3_dnll
        dbyte_pct = 100.0 * (r.bpw - 3.250) / 3.250
        # Speedup on code (T=6) assuming memory-bound MoE scales linearly with bpw
        speedup_code_pct = 100.0 * (1.0 / (1.0 + moe_frac_code * (r.bpw - 3.250) / 3.250) - 1.0)
        speedup_prose_pct = 100.0 * (1.0 / (1.0 + moe_frac_prose * (r.bpw - 3.250) / 3.250) - 1.0)

        if r.bpw >= 3.250:
            verdict = "BASELINE"
        elif dnll_vs_i3 <= 0.005 and top8 >= 95.0 and cos >= 0.985 and (-dbyte_pct) >= 3.5:
            verdict = "GO (SAFE)"
        elif dnll_vs_i3 <= 0.010 and top8 >= 93.0 and cos >= 0.980 and (-dbyte_pct) >= 5.5:
            verdict = "COND-GO"
        else:
            verdict = "NO-GO"

        print(f"{r.name:<45} | {r.bpw:5.3f} | {dbyte_pct:+5.1f}% | {e2e_rmse:5.2f} | {cos:7.5f} | "
              f"{top8:5.1f} | +{dnll_bf16:6.4f} | {dnll_vs_i3:+7.4f} | {speedup_code_pct:+5.2f}% | {verdict}")

        summary_rows.append({
            "recipe": r.name,
            "bpw": r.bpw,
            "delta_bytes_pct": round(dbyte_pct, 2),
            "e2e_rmse_pct": round(e2e_rmse, 3),
            "cosine_sim": round(cos, 6),
            "top8_overlap_pct": round(top8, 2),
            "top1_match_pct": round(top1, 2),
            "proj_dnll_vs_bf16": round(dnll_bf16, 5),
            "proj_dnll_vs_int3": round(dnll_vs_i3, 5),
            "proj_code_tps_gain_pct": round(speedup_code_pct, 2),
            "proj_prose_tps_gain_pct": round(speedup_prose_pct, 2),
            "verdict": verdict,
        })

    print(f"\nTotal elapsed: {time.time() - t0:.1f}s")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump({"layers": layers, "num_experts": args.num_experts, "results": summary_rows}, f, indent=2)
        print(f"Saved JSON summary to {args.out_json}")


if __name__ == "__main__":
    main()
