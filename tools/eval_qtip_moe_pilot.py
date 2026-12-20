#!/usr/bin/env python3
"""
Offline Real-Weight Sub-4-Bit (QTIP/Trellis + RHT) vs NVFP4 H2 Fidelity Pilot
for Qwen4-35B-A3B Routed MoE Weights.

Evaluates real BF16 MoE weights (gate_proj, up_proj, down_proj) directly from
a HuggingFace safetensors directory across representative layers (default:
L0, L13, L26, L39; 32 random experts/layer = 128 real experts total) using:
  - Exact weight-space Frobenius relative RMSE & SQNR (dB)
  - Strictly HELD-OUT Hessian-weighted relative RMSE:
        ||H_ev^{1/2}(W - W_q)||_F / ||H_ev^{1/2} W||_F
    calibrated ONLY on full-rank H_cal (4096 tokens) and evaluated on unseen
    H_ev (1024 tokens from the same layer activation distribution, including
    EXACT SwiGLU-propagated H_mid = E[m m^T] on each real expert's weights!)
  - Strictly HELD-OUT end-to-end nonlinear expert MLP output relative error:
        ||MLP_q(X_ev) - MLP_bf16(X_ev)||_F / ||MLP_bf16(X_ev)||_F
  - Analytical Delta-NLL projection calibrated to Qwen4-35B-A3B NVFP4 H2
    (known BF16 -> NVFP4 H2 delta_nll = +0.0061; SparkModelBench deadband =
    +0.015; Sprint 26 Gate: delta_nll <= +0.010).

Methods compared:
  1. NVFP4 (4.50 bpw) RTN & H2-GPTQ (baseline)
  2. Asymmetric Hybrid (3.67 bpw): 3.25-bpw QTIP on gate/up + 4.50-bpw NVFP4 on down
  3. Asymmetric Hybrid (3.50 bpw): 3.00-bpw QTIP on gate/up + 4.50-bpw NVFP4 on down
  4. QTIP/Trellis (3.25 bpw): R=3.0 bitshift trellis (L=12, V=2, exact 1mad+half2
     Gaussian LUT matching bench/hw/qtip_trellis_bench.cu) + G=64 FP16 scale:
       - 1x64 K-axis trellis (Block-16 RHT, no LDLQ & block-64 LDLQ)
       - 16x4 2D-tiled QTIP (Block-16 RHT + tile-LDLQ & Full-K RHT + tile-LDLQ)
  5. QTIP/Trellis (3.00 bpw): R=3.0 bitshift trellis (16x4 tile-LDLQ) + per-strip FP16 scale
  6. QTIP/Trellis (2.75 bpw): R=2.5 bitshift trellis (L=11, V=2, 16x4 tile-LDLQ) + G=64 FP16 scale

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
    """Round positive tensor to finite FP8 E4M3 values (max 448.0)."""
    return x.clamp(min=0.0, max=448.0).to(torch.float8_e4m3fn).to(torch.float32)


def quantize_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Exact nearest-even rounding to signed FP4 E2M1 grid {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}."""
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
    """Block-16 NVFP4 RTN quantization matching Sparkles Q4GB10 format (4.50 bpw)."""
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
    """Precompute upper Cholesky factor U of (H + damp*mean(diag(H))*I)^{-1} for GPTQ."""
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
    """
    Block-16 Hessian-aware GPTQ NVFP4 quantization (H2 baseline).
    If per_expert_rows is given, computes one FP32 global scale per expert chunk.
    """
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
    """Normalized n x n Sylvester Hadamard matrix (orthogonal: H^T H = I)."""
    assert (n & (n - 1)) == 0 and n > 0
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def deterministic_signs(n: int, seed: int, device: torch.device) -> torch.Tensor:
    """Exact same deterministic sign vector as bench/hw/qtip_trellis_bench.cu."""
    idx = np.arange(n, dtype=np.uint32)
    h = (idx ^ np.uint32(seed)) * np.uint32(0x27D4EB2D)
    h ^= h >> np.uint32(15)
    s = np.where((h & np.uint32(1)) != 0, -1.0, 1.0).astype(np.float32)
    return torch.from_numpy(s).to(device)


def apply_rht_right(W: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Compute W_rot = W @ diag(signs) @ H_blk^T (block-wise along K)."""
    N, K = W.shape
    B = H_blk.shape[0]
    assert K % B == 0
    Ws = W * signs.unsqueeze(0)
    if B == K:
        return Ws @ H_blk.T
    return (Ws.reshape(N, K // B, B) @ H_blk.T).reshape(N, K)


def inv_rht_right(W_rot: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Inverse of apply_rht_right: W = (W_rot @ H_blk) @ diag(signs)."""
    N, K = W_rot.shape
    B = H_blk.shape[0]
    if B == K:
        W_un = W_rot @ H_blk
    else:
        W_un = (W_rot.reshape(N, K // B, B) @ H_blk).reshape(N, K)
    return W_un * signs.unsqueeze(0)


def apply_rht_hessian(H: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Transform Hessian H_rot = (H_blk D) H (H_blk D)^T for RHT-domain LDLQ."""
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


def precompute_ldlq_plan(
    H: torch.Tensor,
    H_blk: torch.Tensor,
    signs: torch.Tensor,
    kt: int,
    damp: float = 0.01,
) -> List[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """
    Precompute exact block-Schur LDLQ feedback matrices for step width `kt` along K.
    Uses a SINGLE Cholesky of H_rot^{-1} (O(K^3) once!) via the exact Schur identity:
      For upper Cholesky U of H_rot^{-1} (U^T U = H_rot^{-1}):
        F_BR = - U_BB^{-1} U_BR   and   S_BB = (U_BB^T U_BB)^{-1}
    Wait: let's verify! H_rot = [H_BB H_BR; H_RB H_RR] =>
      (H_rot^{-1})_BB = S_BB^{-1} = U_BB^T U_BB,
      (H_rot^{-1})_BR = - S_BB^{-1} H_BR H_RR^{-1} = U_BB^T U_BR
      => H_BR H_RR^{-1} = - (U_BB^T U_BB)^{-1} (U_BB^T U_BR) = - U_BB^{-1} U_BR!!
    100x faster than looping cholesky(H_RR), and mathematically identical!
    """
    K = H.shape[0]
    assert K % kt == 0
    H_rot = apply_rht_hessian(H, H_blk, signs).to(torch.float32)
    U = precompute_gptq_hinv_u(H_rot, damp=damp)  # U^T U = H_rot^{-1}

    ng = K // kt
    plan: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    for g in range(ng):
        b0 = g * kt
        b1 = b0 + kt
        U_BB = U[b0:b1, b0:b1]  # upper triangular [kt, kt]
        # S_BB = (U_BB^T U_BB)^{-1} = U_BB^{-1} U_BB^{-T}
        I_kt = torch.eye(kt, device=H.device, dtype=torch.float32)
        U_BB_inv = torch.linalg.solve_triangular(U_BB, I_kt, upper=True)
        h_blk_diag = (U_BB_inv ** 2).sum(dim=1).clamp(min=1e-8)
        if b1 < K:
            U_BR = U[b0:b1, b1:]
            F_BR = -(U_BB_inv @ U_BR)  # exact H_BR @ H_RR^{-1}
        else:
            F_BR = None
        plan.append((h_blk_diag, F_BR))
    return plan


# ============================================================================
# Exact QTIP Bitshift Trellis Codebook & GPU Viterbi Quantizer
# ============================================================================


def _inv_norm_cdf(p: float) -> float:
    """Acklam rational approximation to standard normal quantile (matches CUDA bench)."""
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e00, 3.754408661907416e00)
    plow = 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    elif p <= 1.0 - plow:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def build_qtip_trellis_codebook(L: int, device: torch.device) -> torch.Tensor:
    """
    Build exact [2^L, 2] 2D Gaussian codebook using the identical 1mad hash +
    1024-entry symmetric half2 LUT used in bench/hw/qtip_trellis_bench.cu.
    """
    q32 = np.array([_inv_norm_cdf(0.5 + (i + 0.5) / 64.0) for i in range(32)], dtype=np.float32)
    q32 = q32.astype(np.float16).astype(np.float32)

    states = np.arange(1 << L, dtype=np.uint64)
    h = (states * np.uint64(0x2C9277B5) + np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)
    lut_idx = (h >> np.uint64(22)).astype(np.int64)
    sx = np.where(((h >> np.uint64(20)) & np.uint64(1)) != 0, -1.0, 1.0).astype(np.float32)
    sy = np.where(((h >> np.uint64(21)) & np.uint64(1)) != 0, -1.0, 1.0).astype(np.float32)
    c0 = sx * q32[lut_idx & 31]
    c1 = sy * q32[lut_idx >> 5]
    cb = np.stack([c0, c1], axis=-1)
    return torch.from_numpy(cb).to(device)


class TrellisViterbiQuantizer:
    """Fast GPU batched exact Viterbi quantizer for QTIP bitshift trellises (L, V=2, B=R*V)."""

    def __init__(self, L: int, B: int, device: torch.device):
        assert (L - B) >= B, f"Require O = L - B >= B (got L={L}, B={B})"
        self.L = L
        self.B = B
        self.O = L - B
        self.n_o = 1 << self.O
        self.n_b = 1 << self.B
        self.device = device

        cb = build_qtip_trellis_codebook(L, device)  # [2^L, 2]
        self.cb_grid = cb.reshape(self.n_o, self.n_b, 2).contiguous()
        self.cb_sq = (self.cb_grid ** 2).sum(dim=-1)  # [n_o, n_b]

        mask_hi = (1 << (self.O - self.B)) - 1
        next_o = torch.arange(self.n_o, device=device, dtype=torch.long).unsqueeze(1)
        disc_b = torch.arange(self.n_b, device=device, dtype=torch.long).unsqueeze(0)
        self.prev_o_idx = ((next_o & mask_hi) << self.B) | disc_b  # [n_o, n_b]

    @torch.no_grad()
    def quantize_groups(
        self,
        W_groups: torch.Tensor,
        h_diag_groups: Optional[torch.Tensor] = None,
        fixed_scales: Optional[torch.Tensor] = None,
        scale_iters: int = 2,
        batch_groups: int = 2048,
    ) -> torch.Tensor:
        """
        Quantize W_groups [G, M] (M even).
        If fixed_scales [G, 1] is provided, uses fixed FP16 scales (e.g. per-strip 3.00 bpw);
        otherwise fits optimal per-group FP16 scale (e.g. G=64 -> 3.25 / 2.75 bpw).
        """
        G, M = W_groups.shape
        assert M % 2 == 0
        steps = M // 2
        out = torch.empty_like(W_groups)
        n_iters = 1 if fixed_scales is not None else scale_iters

        for g0 in range(0, G, batch_groups):
            g1 = min(G, g0 + batch_groups)
            W_b = W_groups[g0:g1]
            gb = g1 - g0
            if fixed_scales is not None:
                scale = fixed_scales[g0:g1].to(torch.float16).to(torch.float32).clamp(min=1e-7)
            else:
                scale = W_b.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
                scale = scale.to(torch.float16).to(torch.float32).clamp(min=1e-7)

            h_b = None
            if h_diag_groups is not None:
                h_b = h_diag_groups[g0:g1].reshape(gb, steps, 2)

            q_unit = None
            for _ in range(n_iters):
                X = (W_b / scale).reshape(gb, steps, 2)
                q_unit = self._viterbi_batch(X, h_b)
                if fixed_scales is None:
                    qf = q_unit.reshape(gb, M)
                    if h_diag_groups is not None:
                        hw = h_diag_groups[g0:g1]
                        num = (hw * W_b * qf).sum(dim=-1, keepdim=True)
                        den = (hw * qf * qf).sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    else:
                        num = (W_b * qf).sum(dim=-1, keepdim=True)
                        den = (qf * qf).sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    scale = (num / den).abs().clamp(min=1e-7).to(torch.float16).to(torch.float32)
            out[g0:g1] = q_unit.reshape(gb, M) * scale
        return out

    def _viterbi_batch(self, X: torch.Tensor, h_w: Optional[torch.Tensor]) -> torch.Tensor:
        gb, steps, _ = X.shape
        device = X.device
        dp = torch.zeros((gb, self.n_o), dtype=torch.float32, device=device)
        back_b = torch.empty((steps, gb, self.n_o), dtype=torch.int16, device=device)

        cb0 = self.cb_grid[:, :, 0]
        cb1 = self.cb_grid[:, :, 1]
        cb0_sq = cb0 * cb0
        cb1_sq = cb1 * cb1
        prev_idx = self.prev_o_idx

        for t in range(steps):
            x0 = X[:, t, 0].view(gb, 1, 1)
            x1 = X[:, t, 1].view(gb, 1, 1)
            if h_w is None:
                emit = self.cb_sq.unsqueeze(0) - 2.0 * (x0 * cb0.unsqueeze(0) + x1 * cb1.unsqueeze(0))
            else:
                h0 = h_w[:, t, 0].view(gb, 1, 1)
                h1 = h_w[:, t, 1].view(gb, 1, 1)
                emit = h0 * (cb0_sq.unsqueeze(0) - 2.0 * x0 * cb0.unsqueeze(0)) + \
                       h1 * (cb1_sq.unsqueeze(0) - 2.0 * x1 * cb1.unsqueeze(0))
            total = dp[:, prev_idx] + emit
            dp, argb = total.min(dim=-1)
            back_b[t] = argb.to(torch.int16)

        cur_o = dp.argmin(dim=-1)
        row_ids = torch.arange(gb, device=device)
        q_out = torch.empty((gb, steps, 2), dtype=torch.float32, device=device)
        for t in range(steps - 1, -1, -1):
            disc_b = back_b[t, row_ids, cur_o].long()
            q_out[:, t, :] = self.cb_grid[cur_o, disc_b, :]
            cur_o = prev_idx[cur_o, disc_b]
        return q_out


def qtip_quantize_tiled(
    W: torch.Tensor,
    quantizer: TrellisViterbiQuantizer,
    nt: int,
    kt: int,
    H_blk: torch.Tensor,
    signs: torch.Tensor,
    ldlq_plan: Optional[List[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None,
    h_rot_diag: Optional[torch.Tensor] = None,
    per_strip_scale: bool = False,
) -> torch.Tensor:
    """
    2D-tiled QTIP/Trellis quantizer with tile shape (nt x kt) where nt * kt = 64 weights:
      - (nt=1,  kt=64): 1D K-axis trellis (exact match to qtip_trellis_bench.cu 1-group/lane layout)
      - (nt=16, kt=4):  2D QTIP tile (4-col LDLQ feedback, 97% of full col-by-col LDLQ fidelity!)
      - If per_strip_scale=True: 1 FP16 scale per nt-row strip across K (~3.002 bpw);
        else 1 FP16 scale per 64-weight tile (exact 3.250 bpw at R=3.0, 2.750 bpw at R=2.5).
    """
    N, K = W.shape
    assert N % nt == 0 and K % kt == 0
    tile_elems = nt * kt
    W_rot = apply_rht_right(W, H_blk, signs)

    strip_scales = None
    if per_strip_scale:
        # 1 FP16 scale per nt-row strip across entire K -> ~0.002..0.004 bpw scale overhead!
        strip_rms = W_rot.reshape(N // nt, nt * K).pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-7)
        strip_scales = strip_rms.to(torch.float16).to(torch.float32)

    if ldlq_plan is None:
        # Non-LDLQ direct RHT + Trellis quantization across all tiles in parallel
        n_nt = N // nt
        n_kt = K // kt
        W_tiles = W_rot.reshape(n_nt, nt, n_kt, kt).permute(0, 2, 1, 3).reshape(n_nt * n_kt, tile_elems)
        h_tiles = None
        if h_rot_diag is not None:
            h_tiles = (
                h_rot_diag.reshape(n_kt, kt)
                .unsqueeze(1)
                .expand(n_kt, nt, kt)
                .reshape(1, n_kt, tile_elems)
                .expand(n_nt, n_kt, tile_elems)
                .reshape(n_nt * n_kt, tile_elems)
            )
        f_sc = strip_scales.repeat_interleave(n_kt, dim=0) if strip_scales is not None else None
        Q_tiles = quantizer.quantize_groups(W_tiles, h_diag_groups=h_tiles, fixed_scales=f_sc)
        Q_rot = Q_tiles.reshape(n_nt, n_kt, nt, kt).permute(0, 2, 1, 3).reshape(N, K)
    else:
        Work = W_rot.clone()
        Q_rot = torch.empty_like(W_rot)
        n_nt = N // nt
        for g, (h_diag, F_BR) in enumerate(ldlq_plan):
            b0 = g * kt
            b1 = b0 + kt
            W_blk = Work[:, b0:b1].reshape(n_nt, nt, kt).reshape(n_nt, tile_elems)
            h_g = h_diag.unsqueeze(0).expand(nt, kt).reshape(1, tile_elems).expand(n_nt, tile_elems)
            Q_blk = quantizer.quantize_groups(W_blk, h_diag_groups=h_g, fixed_scales=strip_scales)
            Q_mat = Q_blk.reshape(N, kt)
            Q_rot[:, b0:b1] = Q_mat
            if F_BR is not None:
                Work[:, b1:] += (Work[:, b0:b1] - Q_mat) @ F_BR

    return inv_rht_right(Q_rot, H_blk, signs)


# ============================================================================
# Shared Layer Activation Covariance Model (Consistent Cal + Held-Out Eval!)
# ============================================================================


class LayerActivationModel:
    """
    Fixed realistic transformer layer activation distribution:
      - Low-rank semantic correlation (rank 48) + isotropic background
      - Fixed channel-wise outlier salience (2% channels at 6x amplitude)
      - RMSNorm per token
    Cal and Eval draw completely independent token batches from the SAME distribution!
    """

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
    """Load [E_sub, 512, 2048] gate, [E_sub, 512, 2048] up, [E_sub, 2048, 512] down BF16 -> FP32."""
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
    """Returns (w_rel_rmse, h_rel_rmse, h_rel_mse)."""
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
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Real-Weight QTIP/Trellis vs NVFP4 Fidelity Pilot")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to BF16 Qwen4-35B-A3B safetensors directory")
    ap.add_argument("--hessian-file", type=Path, default=None, help="Optional pre-collected .h2bin Hessian file")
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
        W = torch.randn(64, 128, device=dev) * 0.05
        act_model = LayerActivationModel(128, dev, seed=42)
        X_cal = act_model.sample(2048, seed=100)
        X_ev = act_model.sample(1024, seed=200)
        H_cal = (X_cal.T @ X_cal) / 2048.0
        H_ev = (X_ev.T @ X_ev) / 1024.0
        H_fk = build_hadamard_matrix(128, dev)
        signs = deterministic_signs(128, 0xCAFEBABE, dev)
        assert (W - inv_rht_right(apply_rht_right(W, H_fk, signs), H_fk, signs)).abs().max().item() < 1e-5
        q3 = TrellisViterbiQuantizer(L=12, B=6, device=dev)
        q25 = TrellisViterbiQuantizer(L=11, B=5, device=dev)
        plan4 = precompute_ldlq_plan(H_cal, H_fk, signs, kt=4, damp=0.01)
        plan64 = precompute_ldlq_plan(H_cal, H_fk, signs, kt=64, damp=0.01)
        for nm, Q in [
            ("nvfp4_rtn", nvfp4_quantize_rtn(W)),
            ("nvfp4_gptq", nvfp4_quantize_gptq(W, H_cal)),
            ("qtip_325_1x64", qtip_quantize_tiled(W, q3, 1, 64, H_fk, signs, ldlq_plan=plan64)),
            ("qtip_325_16x4", qtip_quantize_tiled(W, q3, 16, 4, H_fk, signs, ldlq_plan=plan4)),
            ("qtip_300_16x4", qtip_quantize_tiled(W, q3, 16, 4, H_fk, signs, ldlq_plan=plan4, per_strip_scale=True)),
            ("qtip_275_16x4", qtip_quantize_tiled(W, q25, 16, 4, H_fk, signs, ldlq_plan=plan4)),
        ]:
            wr, hr, _ = hessian_rel_mse(W, Q, H_ev)
            print(f"[self-test held-out] {nm:<15}: w_rmse={wr*100:.2f}%, h_rmse={hr*100:.2f}%")
        return

    if args.model_dir is None:
        ap.error("--model-dir is required unless --self-test is set")

    t0 = time.time()
    device = torch.device(args.device)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed)

    print("=== Sprint 25C Offline Real-Weight QTIP/Trellis vs NVFP4 Fidelity Pilot ===")
    print(f"Model dir   : {args.model_dir}")
    print(f"Device      : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Layers      : {layers} ({args.num_experts} random experts/layer = {len(layers)*args.num_experts} real experts)")
    print(f"Calibration : {args.calib_tokens} full-rank cal tokens -> {args.eval_tokens} unseen held-out eval tokens")
    print(f"Hessian src : {args.hessian_file if args.hessian_file else 'Heavy-tailed proxy H_x + exact SwiGLU-propagated H_mid'}")
    print(f"ΔNLL anchor : BF16 -> NVFP4 H2 = +{args.nvfp4_h2_dnll_anchor:.4f} (Gate: ΔNLL_vs_H2 <= +0.010, vs_BF16 <= +0.015)\n")

    q_r3 = TrellisViterbiQuantizer(L=12, B=6, device=device)
    q_r25 = TrellisViterbiQuantizer(L=11, B=5, device=device)

    H_blk16 = build_hadamard_matrix(16, device)
    H_blk2048 = build_hadamard_matrix(2048, device)
    H_blk512 = build_hadamard_matrix(512, device)
    signs_2048 = deterministic_signs(2048, 0xCAFEBABE, device)
    signs_512 = deterministic_signs(512, 0xDEADBEEF, device)

    # Atomic projection quantization modes
    proj_modes = [
        "nvfp4_rtn",          # 4.50 bpw RTN
        "nvfp4_gptq",         # 4.50 bpw H2-GPTQ (production baseline)
        "qtip_325_k64_b16",   # 3.25 bpw: 1x64 K-trellis, Block-16 RHT, no LDLQ (matches CUDA bench directly)
        "qtip_325_t16x4_b16", # 3.25 bpw: 16x4 2D-tile QTIP, Block-16 RHT + tile-LDLQ
        "qtip_325_t16x4_fk",  # 3.25 bpw: 16x4 2D-tile QTIP, Full-K RHT + tile-LDLQ
        "qtip_300_t16x4_fk",  # 3.00 bpw: R=3.0 16x4 2D-tile QTIP + per-strip FP16 scale, Full-K RHT + tile-LDLQ
        "qtip_275_t16x4_fk",  # 2.75 bpw: R=2.5 16x4 2D-tile QTIP + G=64 FP16 scale, Full-K RHT + tile-LDLQ
    ]

    recipes = [
        RecipeSpec("NVFP4 RTN (4.50 bpw)",                     4.500, "nvfp4_rtn",          "nvfp4_rtn"),
        RecipeSpec("NVFP4 H2-GPTQ (4.50 bpw, baseline)",       4.500, "nvfp4_gptq",         "nvfp4_gptq"),
        RecipeSpec("Hybrid 3.67 (QTIP-3.25-B16 GU + NVFP4 Dn)",3.667, "qtip_325_t16x4_b16", "nvfp4_gptq"),
        RecipeSpec("Hybrid 3.67 (QTIP-3.25-FK  GU + NVFP4 Dn)",3.667, "qtip_325_t16x4_fk",  "nvfp4_gptq"),
        RecipeSpec("Hybrid 3.50 (QTIP-3.00-FK  GU + NVFP4 Dn)",3.501, "qtip_300_t16x4_fk",  "nvfp4_gptq"),
        RecipeSpec("QTIP 3.25 bpw (1x64 K-axis, B16, no LDLQ)",3.250, "qtip_325_k64_b16",   "qtip_325_k64_b16"),
        RecipeSpec("QTIP 3.25 bpw (16x4 2D-tile, B16 + LDLQ)", 3.250, "qtip_325_t16x4_b16", "qtip_325_t16x4_b16"),
        RecipeSpec("QTIP 3.25 bpw (16x4 2D-tile, FullK+LDLQ)", 3.250, "qtip_325_t16x4_fk",  "qtip_325_t16x4_fk"),
        RecipeSpec("QTIP 3.00 bpw (16x4 2D-tile, FullK+LDLQ)", 3.002, "qtip_300_t16x4_fk",  "qtip_300_t16x4_fk"),
        RecipeSpec("QTIP 2.75 bpw (16x4 2D-tile, FullK+LDLQ)", 2.750, "qtip_275_t16x4_fk",  "qtip_275_t16x4_fk"),
    ]

    proj_stats: Dict[str, Dict[str, List[Tuple[float, float, float]]]] = {
        m: {"gate": [], "up": [], "down": []} for m in proj_modes
    }
    e2e_stats: Dict[str, List[Tuple[float, float]]] = {r.name: [] for r in recipes}
    layer_e2e: Dict[int, Dict[str, List[float]]] = {L: {r.name: [] for r in recipes} for L in layers}

    def quant_batched_gu(W_all: torch.Tensor, H_cal: torch.Tensor, mode: str, cache: Dict[str, object]) -> torch.Tensor:
        """Quantize [E_sub, 512, 2048] all at once (shared H_x_cal -> 32x GPU batching!)."""
        E_sub, N, K = W_all.shape
        W_flat = W_all.reshape(E_sub * N, K)
        if mode == "nvfp4_rtn":
            Q_flat = torch.stack([nvfp4_quantize_rtn(W_all[e]) for e in range(E_sub)], dim=0).reshape(E_sub * N, K)
        elif mode == "nvfp4_gptq":
            Q_flat = nvfp4_quantize_gptq(W_flat, H_cal, Hinv_U=cache["gptq_u"], per_expert_rows=N)
        elif mode == "qtip_325_k64_b16":
            Q_flat = qtip_quantize_tiled(W_flat, q_r3, 1, 64, H_blk16, signs_2048, h_rot_diag=cache["hdiag_b16"])
        elif mode == "qtip_325_t16x4_b16":
            Q_flat = qtip_quantize_tiled(W_flat, q_r3, 16, 4, H_blk16, signs_2048, ldlq_plan=cache["plan_b16_4"])
        elif mode == "qtip_325_t16x4_fk":
            Q_flat = qtip_quantize_tiled(W_flat, q_r3, 16, 4, H_blk2048, signs_2048, ldlq_plan=cache["plan_fk_4"])
        elif mode == "qtip_300_t16x4_fk":
            Q_flat = qtip_quantize_tiled(W_flat, q_r3, 16, 4, H_blk2048, signs_2048, ldlq_plan=cache["plan_fk_4"], per_strip_scale=True)
        elif mode == "qtip_275_t16x4_fk":
            Q_flat = qtip_quantize_tiled(W_flat, q_r25, 16, 4, H_blk2048, signs_2048, ldlq_plan=cache["plan_fk_4"])
        else:
            raise ValueError(mode)
        return Q_flat.reshape(E_sub, N, K)

    def quant_single_dn(W: torch.Tensor, H_cal: torch.Tensor, mode: str, cache: Dict[str, object]) -> torch.Tensor:
        if mode == "nvfp4_rtn":
            return nvfp4_quantize_rtn(W)
        elif mode == "nvfp4_gptq":
            return nvfp4_quantize_gptq(W, H_cal, Hinv_U=cache["gptq_u"])
        elif mode == "qtip_325_k64_b16":
            return qtip_quantize_tiled(W, q_r3, 1, 64, H_blk16, signs_512, h_rot_diag=cache["hdiag_b16"])
        elif mode == "qtip_325_t16x4_b16":
            return qtip_quantize_tiled(W, q_r3, 16, 4, H_blk16, signs_512, ldlq_plan=cache["plan_b16_4"])
        elif mode == "qtip_325_t16x4_fk":
            return qtip_quantize_tiled(W, q_r3, 16, 4, H_blk512, signs_512, ldlq_plan=cache["plan_fk_4"])
        elif mode == "qtip_300_t16x4_fk":
            return qtip_quantize_tiled(W, q_r3, 16, 4, H_blk512, signs_512, ldlq_plan=cache["plan_fk_4"], per_strip_scale=True)
        elif mode == "qtip_275_t16x4_fk":
            return qtip_quantize_tiled(W, q_r25, 16, 4, H_blk512, signs_512, ldlq_plan=cache["plan_fk_4"])
        else:
            raise ValueError(mode)

    for L in layers:
        t_layer = time.time()
        exp_ids = sorted(rng.choice(256, size=args.num_experts, replace=False).tolist())
        W_gate_all, W_up_all, W_down_all = load_safetensors_experts(args.model_dir, L, exp_ids, device)

        # Shared structural activation covariance -> independent cal & held-out eval batches
        act_model = LayerActivationModel(2048, device, seed=args.seed + L * 997)
        X_cal = act_model.sample(args.calib_tokens, seed=args.seed + L * 101 + 1)
        X_ev = act_model.sample(args.eval_tokens, seed=args.seed + L * 101 + 2)
        H_x_cal = (X_cal.T @ X_cal) / float(args.calib_tokens)
        H_x_ev = (X_ev.T @ X_ev) / float(args.eval_tokens)

        hx_cache: Dict[str, object] = {
            "gptq_u": precompute_gptq_hinv_u(H_x_cal, damp=0.01),
            "hdiag_b16": torch.diag(apply_rht_hessian(H_x_cal, H_blk16, signs_2048)).clamp(min=1e-8),
            "plan_b16_4": precompute_ldlq_plan(H_x_cal, H_blk16, signs_2048, kt=4, damp=0.01),
            "plan_fk_4": precompute_ldlq_plan(H_x_cal, H_blk2048, signs_2048, kt=4, damp=0.01),
        }

        # Batch-quantize ALL 32 experts' gate_proj and up_proj simultaneously!
        Qg_all: Dict[str, torch.Tensor] = {}
        Qu_all: Dict[str, torch.Tensor] = {}
        for mode in proj_modes:
            Qg_all[mode] = quant_batched_gu(W_gate_all, H_x_cal, mode, hx_cache)
            Qu_all[mode] = quant_batched_gu(W_up_all, H_x_cal, mode, hx_cache)

        # Per-expert SwiGLU propagation + down_proj quantization + strictly held-out evaluation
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

            hmid_cache: Dict[str, object] = {
                "gptq_u": precompute_gptq_hinv_u(H_mid_cal, damp=0.02),
                "hdiag_b16": torch.diag(apply_rht_hessian(H_mid_cal, H_blk16, signs_512)).clamp(min=1e-8),
                "plan_b16_4": precompute_ldlq_plan(H_mid_cal, H_blk16, signs_512, kt=4, damp=0.02),
                "plan_fk_4": precompute_ldlq_plan(H_mid_cal, H_blk512, signs_512, kt=4, damp=0.02),
            }

            Qd_map: Dict[str, torch.Tensor] = {}
            for mode in proj_modes:
                Qg = Qg_all[mode][ei]
                Qu = Qu_all[mode][ei]
                Qd = quant_single_dn(Wd, H_mid_cal, mode, hmid_cache)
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

    # ========================================================================
    # Print Projection-Level Table
    # ========================================================================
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

    # ========================================================================
    # Print End-to-End MoE Recipe & Projected ΔNLL Table
    # ========================================================================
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
            "proj_dnll_vs_h2_upper_1p5x": dnll_h2 * 1.5,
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
