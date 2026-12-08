#!/usr/bin/env python3
"""
Track 16E — On-Policy Balanced DFlash2 Draft Model Trainer & Parity Verifier.

Implements `DFlash2DraftModel` in PyTorch with exact mathematical parity to
`src/models/qwen4/dflash2.cu` (RadixArk/Qwen4-35B-A3B-Dflash2):
  - 5-layer Qwen3-style transformer with dynamic grouped pre/post `attention_conv` & `mlp_conv`
  - Context KV projection: `fc(5 taps)` -> `hidden_norm` -> per-layer `k_proj/v_proj` + `k_norm` + NeoX RoPE
  - Packed block-8 causal + sliding-window (2048) GQA attention (16Q / 2KV, head_dim=128)
  - Chunked 128-row shared `lm_head` unary cross-entropy (0.13 GB peak FP32 logit RAM)
  - Rank-256 bilinear `candidate_selector` top-16 re-ranking loss + exact sequential greedy AL evaluation
  - Clean BF16 81-tensor `model.safetensors` + verbatim `config.json` export

Modes:
  - `--self-test`                Pure-CPU synthetic forward/backward/gradient/taps/export/key-parity check
  - `--verify-taps <file.taps>`  Step-0 parity evaluation of stock checkpoint on a real `.taps` shard
  - Default (training)           Packed on-policy joint training with 95/5 stratified train/val split
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import mmap
import os
import random
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors

TAPS_MAGIC = b"Q4DFTAPS"
TAPS_VERSION = 1


# ---------------------------------------------------------------------------
# DFlash2 Configuration (matches config.json & DFlash2Config in dflash2.h)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class DFlash2Config:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 248320
    sliding_window: int = 2048
    use_sliding_window: bool = True
    is_causal: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    block_size: int = 8
    mask_token_id: int = 248077
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 0.0
    shift_label: bool = False
    target_layer_ids: tuple[int, ...] = (19, 23, 27, 31, 35)

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    @property
    def num_draft(self) -> int:
        return self.block_size - 1

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def conv_num_groups(self) -> int:
        return self.hidden_size // self.conv_group_size if self.conv_group_size > 0 else 0

    @property
    def conv_proj_out(self) -> int:
        return 2 * self.conv_kernel_size * self.conv_num_groups

    @classmethod
    def from_json_file(cls, path: str | Path) -> "DFlash2Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        dc = raw.get("dflash_config", {}) or {}
        softcap = dc.get("final_logit_softcapping", None)
        return cls(
            hidden_size=int(raw.get("hidden_size", 2048)),
            intermediate_size=int(raw.get("intermediate_size", 6144)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 5)),
            num_attention_heads=int(raw.get("num_attention_heads", 16)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 2)),
            head_dim=int(raw.get("head_dim", 128)),
            vocab_size=int(raw.get("vocab_size", 248320)),
            sliding_window=int(raw.get("sliding_window", 2048)),
            use_sliding_window=bool(raw.get("use_sliding_window", True)),
            is_causal=bool(raw.get("is_causal", True)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 10000000.0)),
            block_size=int(dc.get("block_size", raw.get("block_size", 8))),
            mask_token_id=int(dc.get("mask_token_id", 248077)),
            conv_kernel_size=int(dc.get("conv_kernel_size", 2)),
            conv_group_size=int(dc.get("conv_group_size", 16)),
            selector_rank=int(dc.get("selector_rank", 256)),
            selector_top_k=int(dc.get("selector_top_k", 16)),
            output_multiplier=float(dc.get("output_multiplier", 1.0)),
            final_logit_softcapping=float(softcap) if softcap is not None else 0.0,
            shift_label=bool(dc.get("shift_label", False)),
            target_layer_ids=tuple(int(x) for x in dc.get("target_layer_ids", [19, 23, 27, 31, 35])),
        )


# ---------------------------------------------------------------------------
# Exact Zero-Copy mmap `.taps` Binary Reader & Test Writer
# ---------------------------------------------------------------------------

def write_taps_file(
    path: str | Path,
    sequences_tokens: list[np.ndarray],
    sequences_taps_bf16_u16: list[np.ndarray],
    tap_layers: tuple[int, ...] | list[int],
) -> None:
    """Write a compliant Q4DFTAPS v1 binary container (used in self-tests & utilities)."""
    assert len(sequences_tokens) == len(sequences_taps_bf16_u16)
    num_seqs = len(sequences_tokens)
    num_taps = len(tap_layers)
    hidden_size = int(sequences_taps_bf16_u16[0].shape[-1]) if num_seqs > 0 else 2048

    header_size = 40 + 4 * num_taps
    seq_table_size = 16 * num_seqs
    table_end = header_size + seq_table_size
    tokens_offset = (table_end + 7) & ~7
    total_tokens = sum(int(len(t)) for t in sequences_tokens)
    raw_payload_off = tokens_offset + 4 * total_tokens
    payload_offset = (raw_payload_off + 63) & ~63

    with open(path, "wb") as f:
        # [0..40) fixed header
        f.write(
            struct.pack(
                "<8sIIIIQQ",
                TAPS_MAGIC,
                TAPS_VERSION,
                num_seqs,
                num_taps,
                hidden_size,
                tokens_offset,
                payload_offset,
            )
        )
        # [40..40+4*num_taps) tap_layers
        f.write(struct.pack(f"<{num_taps}I", *[int(x) for x in tap_layers]))

        # Sequence table: (uint32 seq_len, uint32 pad, uint64 tok_start)
        tok_cursor = 0
        for toks in sequences_tokens:
            slen = int(len(toks))
            f.write(struct.pack("<IIQ", slen, 0, tok_cursor))
            tok_cursor += slen

        if tokens_offset > f.tell():
            f.write(b"\x00" * (tokens_offset - f.tell()))
        assert f.tell() == tokens_offset
        for toks in sequences_tokens:
            f.write(np.asarray(toks, dtype="<i4").tobytes())

        pad_bytes = payload_offset - f.tell()
        if pad_bytes > 0:
            f.write(b"\x00" * pad_bytes)
        assert f.tell() == payload_offset

        for taps in sequences_taps_bf16_u16:
            arr = np.asarray(taps, dtype="<u2")
            assert arr.shape[1:] == (num_taps, hidden_size)
            f.write(arr.tobytes())


class TapsDataset:
    """Zero-copy mmap reader for Q4DFTAPS v1 binary containers + optional rollout JSONL metadata."""

    def __init__(self, taps_path: str | Path, jsonl_path: str | Path | None = None) -> None:
        self.taps_path = Path(taps_path)
        self._fp = self.taps_path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)

        magic, version, num_seqs, num_taps, hidden_size, tokens_offset, payload_offset = struct.unpack_from(
            "<8sIIIIQQ", self._mm, 0
        )
        if magic != TAPS_MAGIC:
            raise ValueError(f"Invalid .taps magic in {self.taps_path}: {magic!r}")
        if version != TAPS_VERSION:
            raise ValueError(f"Unsupported .taps version {version} (expected {TAPS_VERSION})")

        self.version = version
        self.num_seqs = num_seqs
        self.num_taps = num_taps
        self.hidden_size = hidden_size
        self.tokens_offset = tokens_offset
        self.payload_offset = payload_offset
        self.tap_layers = struct.unpack_from(f"<{num_taps}I", self._mm, 40)

        table_off = 40 + 4 * num_taps
        self.seq_lens = np.empty(num_seqs, dtype=np.int64)
        self.tok_starts = np.empty(num_seqs, dtype=np.int64)
        for i in range(num_seqs):
            slen, _pad, tstart = struct.unpack_from("<IIQ", self._mm, table_off + 16 * i)
            self.seq_lens[i] = slen
            self.tok_starts[i] = tstart

        self.total_tokens = int(self.tok_starts[-1] + self.seq_lens[-1]) if num_seqs > 0 else 0
        self._tokens_mm = np.frombuffer(
            self._mm, dtype="<i4", count=self.total_tokens, offset=self.tokens_offset
        )
        self._payload_mm = np.frombuffer(
            self._mm,
            dtype="<u2",
            count=self.total_tokens * self.num_taps * self.hidden_size,
            offset=self.payload_offset,
        ).reshape(self.total_tokens, self.num_taps, self.hidden_size)

        # Load matching JSONL metadata (assistant_start, domain, thinking, id)
        self.meta: list[dict[str, Any]] = []
        if jsonl_path is None:
            cand = self.taps_path.with_suffix(".jsonl")
            if cand.is_file():
                jsonl_path = cand

        if jsonl_path is not None and Path(jsonl_path).is_file():
            with Path(jsonl_path).open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    self.meta.append(
                        {
                            "id": str(rec.get("id", f"seq_{len(self.meta)}")),
                            "domain": str(rec.get("domain", "unknown")),
                            "thinking": bool(rec.get("thinking", False)),
                            "assistant_start": int(rec.get("assistant_start", 1)),
                        }
                    )
            if len(self.meta) != self.num_seqs:
                raise ValueError(
                    f"Metadata length mismatch: {jsonl_path} has {len(self.meta)} lines vs "
                    f"{self.taps_path} has {self.num_seqs} sequences"
                )
        else:
            for i in range(self.num_seqs):
                slen = int(self.seq_lens[i])
                self.meta.append(
                    {
                        "id": f"seq_{i:06d}",
                        "domain": "unknown",
                        "thinking": False,
                        "assistant_start": max(1, min(slen - 8, slen // 2)),
                    }
                )

    def __len__(self) -> int:
        return self.num_seqs

    def get_sequence(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Return (tokens_i64 [L], taps_bf16 [L, num_taps, H], meta_dict) copying only sequence `idx`."""
        s = int(self.tok_starts[idx])
        n = int(self.seq_lens[idx])
        toks = torch.from_numpy(np.array(self._tokens_mm[s : s + n], dtype=np.int64, copy=True))
        taps_u16 = np.array(self._payload_mm[s : s + n], dtype=np.uint16, copy=True)
        taps = torch.from_numpy(taps_u16).view(torch.bfloat16)
        return toks, taps, self.meta[idx]

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._tokens_mm = None
            self._payload_mm = None
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def stratified_train_val_split(
    dataset: TapsDataset,
    val_fraction: float = 0.05,
    seed: int = 42,
    block_size: int = 8,
) -> tuple[list[int], list[int]]:
    """Deterministic 95% train / 5% stratified val split by (thinking, domain)."""
    rng = random.Random(seed)
    strata: dict[tuple[bool, str], list[int]] = collections.defaultdict(list)
    for i in range(len(dataset)):
        slen = int(dataset.seq_lens[i])
        astart = max(1, int(dataset.meta[i]["assistant_start"]))
        if slen - astart < block_size:
            continue
        key = (bool(dataset.meta[i]["thinking"]), str(dataset.meta[i]["domain"]))
        strata[key].append(i)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for key in sorted(strata.keys()):
        idxs = list(strata[key])
        rng.shuffle(idxs)
        if len(idxs) <= 1:
            train_idx.extend(idxs)
            continue
        n_val = max(1, int(round(len(idxs) * val_fraction)))
        if n_val >= len(idxs):
            n_val = len(idxs) - 1
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    rng.shuffle(train_idx)
    val_idx.sort()
    return train_idx, val_idx


# ---------------------------------------------------------------------------
# Exact PyTorch DFlash2DraftModel (100% Parity with dflash2.cu, Exact 81 Keys)
# ---------------------------------------------------------------------------

def make_rope_inv_freq(head_dim: int, theta: float, device: torch.device | None = None) -> torch.Tensor:
    """Matches `make_dflash2_rope_args` in dflash2.cu (double-precision exp cast to float32)."""
    half = head_dim // 2
    idx = torch.arange(half, dtype=torch.float64, device=device)
    freq = torch.exp(-2.0 * math.log(float(theta)) * idx / float(head_dim)).to(torch.float32)
    return freq


def apply_neox_rope(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """
    NeoX RoPE matching `dflash2_neox_rope_kernel` & `dflash2_qk_norm_rope_d128_kernel`.
      x:         [..., H, D]
      positions: [...] matching leading dims of x before H
      inv_freq:  [D/2]
    """
    half = x.shape[-1] // 2
    angles = positions.to(torch.float32).unsqueeze(-1) * inv_freq.to(x.device)  # [..., D/2]
    cos = torch.cos(angles).unsqueeze(-2)  # [..., 1, D/2]
    sin = torch.sin(angles).unsqueeze(-2)
    x0 = x[..., :half].float()
    x1 = x[..., half:].float()
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


class RMSNorm(nn.Module):
    """Standard Qwen3 RMSNorm matching `dflash2_rms_norm_kernel`."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(x.dtype)


class DynamicGroupedConv(nn.Module):
    """
    Matches `attention_conv` / `mlp_conv` in `dflash2.cu` (`dflash2_grouped_conv_u4_kernel`):
      - `base_kernel`: [2, taps, hidden_size]  (side 0 = pre-conv, side 1 = post-conv)
      - `kernel_projection`: Linear(hidden_size -> 2 * taps * num_groups, bias=False)
      - Strictly causal within each block of 8 (`r=0` has NO `r-1` term!).
    """

    def __init__(self, hidden_size: int, kernel_size: int, group_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        proj_out = 2 * kernel_size * self.num_groups
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, proj_out, bias=False)

    def project_deltas(self, h_normed: torch.Tensor) -> torch.Tensor:
        # h_normed: [M, B, E] -> returns [M, B, 2, taps, num_groups]
        m, b, _ = h_normed.shape
        raw = self.kernel_projection(h_normed)
        return raw.view(m, b, 2, self.kernel_size, self.num_groups)

    def apply_side(self, x: torch.Tensor, deltas: torch.Tensor, side: int) -> torch.Tensor:
        # x: [M, B, E], deltas: [M, B, 2, taps, num_groups]
        m, b, e = x.shape
        d_side = deltas[:, :, side, :, :]  # [M, B, taps, G]
        # Expand group deltas across group_size contiguous channels: [M, B, taps, E]
        d_exp = (
            d_side.float()
            .unsqueeze(-1)
            .expand(m, b, self.kernel_size, self.num_groups, self.group_size)
            .reshape(m, b, self.kernel_size, e)
        )
        coeff = self.base_kernel[side].float().unsqueeze(0).unsqueeze(0) + d_exp  # [M, B, taps, E]

        xf = x.float()
        acc = coeff[:, :, 0, :] * xf
        for tap in range(1, self.kernel_size):
            x_prev = F.pad(xf[:, :-tap, :], (0, 0, tap, 0))
            acc = acc + coeff[:, :, tap, :] * x_prev
        return acc.to(x.dtype)


class DFlash2Attention(nn.Module):
    """Packed block-8 GQA attention matching `dflash2_block_attention_d128_kernel`."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_q_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.gqa = self.num_q_heads // self.num_kv_heads
        self.sliding_window = cfg.sliding_window if cfg.use_sliding_window else 0
        self.is_causal = cfg.is_causal
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)

    def project_ctx_kv(self, ctx_h: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project target context hidden states [L_ctx, E] -> (K_ctx, V_ctx) of shape [L_ctx, Hkv, D]."""
        l_ctx = ctx_h.shape[0]
        k = self.k_proj(ctx_h).view(l_ctx, self.num_kv_heads, self.head_dim)
        v = self.v_proj(ctx_h).view(l_ctx, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k)
        pos_ctx = torch.arange(l_ctx, dtype=torch.long, device=ctx_h.device)
        k = apply_neox_rope(k, pos_ctx, inv_freq)
        return k, v

    def forward_packed(
        self,
        h_in: torch.Tensor,           # [M, B, E]
        k_ctx: torch.Tensor,          # [L_ctx, Hkv, D]
        v_ctx: torch.Tensor,          # [L_ctx, Hkv, D]
        anchor_positions: torch.Tensor,  # [M] int64
        inv_freq: torch.Tensor,
    ) -> torch.Tensor:
        m, blk, _ = h_in.shape
        l_ctx = k_ctx.shape[0]
        device = h_in.device

        # Block positions: a_m + r for r in 0..blk-1
        blk_offs = torch.arange(blk, dtype=torch.long, device=device)
        pos_blk = anchor_positions.unsqueeze(1) + blk_offs.unsqueeze(0)  # [M, B]

        q = self.q_proj(h_in).view(m, blk, self.num_q_heads, self.head_dim)
        k_blk = self.k_proj(h_in).view(m, blk, self.num_kv_heads, self.head_dim)
        v_blk = self.v_proj(h_in).view(m, blk, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k_blk = self.k_norm(k_blk)
        q = apply_neox_rope(q, pos_blk, inv_freq)
        k_blk = apply_neox_rope(k_blk, pos_blk, inv_freq)

        # Reshape Q for grouped GQA: [Hkv, gqa, M, B, D]
        q_g = (
            q.view(m, blk, self.num_kv_heads, self.gqa, self.head_dim)
            .permute(2, 3, 0, 1, 4)
            .contiguous()
            .float()
        )
        k_blk_g = k_blk.permute(2, 0, 1, 3).contiguous().float()  # [Hkv, M, B, D]
        v_blk_g = v_blk.permute(2, 0, 1, 3).contiguous().float()  # [Hkv, M, B, D]

        # 1) Block-local scores: [Hkv, gqa, M, B, B]
        s_blk = torch.einsum("hgmrd,hmcd->hgmrc", q_g, k_blk_g) * self.scale
        if self.is_causal:
            blk_causal = blk_offs.unsqueeze(0) <= blk_offs.unsqueeze(1)  # [B, B] (col <= row)
            s_blk = s_blk.masked_fill(~blk_causal.view(1, 1, 1, blk, blk), float("-inf"))

        if l_ctx > 0:
            k_ctx_g = k_ctx.permute(1, 0, 2).contiguous().float()  # [Hkv, L_ctx, D]
            v_ctx_g = v_ctx.permute(1, 0, 2).contiguous().float()  # [Hkv, L_ctx, D]

            # 2) Shared context scores: [Hkv, gqa*M*B, L_ctx] -> [Hkv, gqa, M, B, L_ctx]
            q_flat = q_g.reshape(self.num_kv_heads, self.gqa * m * blk, self.head_dim)
            s_ctx = torch.bmm(q_flat, k_ctx_g.transpose(1, 2)).view(
                self.num_kv_heads, self.gqa, m, blk, l_ctx
            ) * self.scale

            # Exact context validity mask: k_pos < a_m AND k_pos >= (a_m + r) - (sliding_window - 1)
            k_pos = torch.arange(l_ctx, dtype=torch.long, device=device).view(1, 1, l_ctx)  # [1, 1, L]
            valid_ctx = k_pos < anchor_positions.view(m, 1, 1)  # [M, 1, L]
            if self.sliding_window > 0:
                w_lo = pos_blk.unsqueeze(-1) - (self.sliding_window - 1)  # [M, B, 1]
                valid_ctx = valid_ctx & (k_pos >= w_lo)
            else:
                valid_ctx = valid_ctx.expand(m, blk, l_ctx)
            s_ctx = s_ctx.masked_fill(~valid_ctx.view(1, 1, m, blk, l_ctx), float("-inf"))

            # 3) Joint FP32 softmax over [K_ctx, K_blk]
            s_all = torch.cat([s_ctx, s_blk], dim=-1)  # [Hkv, gqa, M, B, L_ctx + B]
            p_all = torch.softmax(s_all, dim=-1)
            p_ctx = p_all[..., :l_ctx]
            p_blk = p_all[..., l_ctx:]

            out_ctx = torch.bmm(
                p_ctx.reshape(self.num_kv_heads, self.gqa * m * blk, l_ctx),
                v_ctx_g,
            ).view(self.num_kv_heads, self.gqa, m, blk, self.head_dim)
            out_blk = torch.einsum("hgmrc,hmcd->hgmrd", p_blk, v_blk_g)
            attn_out = out_ctx + out_blk
        else:
            p_blk = torch.softmax(s_blk, dim=-1)
            attn_out = torch.einsum("hgmrc,hmcd->hgmrd", p_blk, v_blk_g)

        # Back to [M, B, Hq * D]
        attn_out = (
            attn_out.permute(2, 3, 0, 1, 4)
            .contiguous()
            .view(m, blk, self.num_q_heads * self.head_dim)
            .to(h_in.dtype)
        )
        return self.o_proj(attn_out)


class DFlash2MLP(nn.Module):
    """SwiGLU MLP matching `dflash2_swiglu_stacked_kernel`."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        mid = (F.silu(g.float()) * u.float()).to(x.dtype)
        return self.down_proj(mid)


class DFlash2Layer(nn.Module):
    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = DFlash2Attention(cfg)
        self.mlp = DFlash2MLP(cfg)
        self.use_conv = cfg.conv_kernel_size > 0
        if self.use_conv:
            self.attention_conv = DynamicGroupedConv(
                cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size
            )
            self.mlp_conv = DynamicGroupedConv(
                cfg.hidden_size, cfg.conv_kernel_size, cfg.conv_group_size
            )

    def forward_packed(
        self,
        residual: torch.Tensor,
        ctx_h: torch.Tensor,
        anchor_positions: torch.Tensor,
        inv_freq: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Attention sub-block
        h = self.input_layernorm(residual)
        if self.use_conv:
            attn_deltas = self.attention_conv.project_deltas(h)
            h_in = self.attention_conv.apply_side(h, attn_deltas, side=0)
        else:
            attn_deltas = None
            h_in = h

        k_ctx, v_ctx = self.self_attn.project_ctx_kv(ctx_h, inv_freq)
        attn_out = self.self_attn.forward_packed(h_in, k_ctx, v_ctx, anchor_positions, inv_freq)
        if self.use_conv and attn_deltas is not None:
            attn_out = self.attention_conv.apply_side(attn_out, attn_deltas, side=1)
        residual = residual + attn_out

        # 2. MLP sub-block
        h_mlp = self.post_attention_layernorm(residual)
        if self.use_conv:
            mlp_deltas = self.mlp_conv.project_deltas(h_mlp)
            h_mlp_in = self.mlp_conv.apply_side(h_mlp, mlp_deltas, side=0)
        else:
            mlp_deltas = None
            h_mlp_in = h_mlp

        mlp_out = self.mlp(h_mlp_in)
        if self.use_conv and mlp_deltas is not None:
            mlp_out = self.mlp_conv.apply_side(mlp_out, mlp_deltas, side=1)
        residual = residual + mlp_out
        return residual


class CandidateSelector(nn.Module):
    """Rank-256 bilinear candidate selector matching `dflash2_selector_walk_kernel`."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.hidden_projection = nn.Linear(cfg.hidden_size, cfg.selector_rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.empty(cfg.vocab_size, cfg.selector_rank))
        self.successor_codebook = nn.Parameter(torch.empty(cfg.vocab_size, cfg.selector_rank))

    def project_hidden(self, h_pred: torch.Tensor) -> torch.Tensor:
        return self.hidden_projection(h_pred)

    def score_candidates(
        self,
        unary_top_logits: torch.Tensor,  # [..., K]
        cand_ids: torch.Tensor,          # [..., K] int64
        pred_ids: torch.Tensor,          # [...] int64
        h_sel: torch.Tensor,             # [..., R]
    ) -> torch.Tensor:
        pred_emb = F.embedding(pred_ids, self.predecessor_codebook).float()  # [..., R]
        ph = pred_emb * h_sel.float()                                        # [..., R]
        succ_emb = F.embedding(cand_ids, self.successor_codebook).float()    # [..., K, R]
        bilin = (ph.unsqueeze(-2) * succ_emb).sum(dim=-1)                    # [..., K]
        return unary_top_logits.float() + bilin


class DFlash2DraftModel(nn.Module):
    """
    Exact PyTorch DFlash2DraftModel whose `state_dict()` matches the 81 BF16 tensors
    of `models/Qwen4-35B-A3B-Dflash2/model.safetensors` byte-for-byte.
    """

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(cfg.num_taps * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.layers = nn.ModuleList([DFlash2Layer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.candidate_selector = CandidateSelector(cfg)

        # Non-persistent buffer so state_dict() stays EXACTLY the 81 checkpoint keys!
        self.register_buffer(
            "_rope_inv_freq",
            make_rope_inv_freq(cfg.head_dim, cfg.rope_theta),
            persistent=False,
        )

    def init_random_weights(self, seed: int = 42) -> None:
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if "norm" in name:
                    p.fill_(1.0)
                elif "base_kernel" in name:
                    p.zero_()
                    p[:, 0, :] = 1.0  # identity tap-0
                else:
                    p.normal_(mean=0.0, std=0.02, generator=gen)

    def load_from_safetensors(self, ckpt_dir: str | Path, dtype: torch.dtype = torch.float32) -> None:
        st_path = Path(ckpt_dir) / "model.safetensors"
        if not st_path.is_file():
            raise FileNotFoundError(f"Missing {st_path}")
        state: dict[str, torch.Tensor] = {}
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                clean_k = k[len("model."):] if k.startswith("model.") else k
                state[clean_k] = f.get_tensor(k).to(dtype)
        missing, unexpected = self.load_state_dict(state, strict=True)
        assert not missing and not unexpected, f"State mismatch: missing={missing}, unexpected={unexpected}"

    def export_checkpoint(self, out_dir: str | Path, src_config_path: str | Path | None = None) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        st_out = out_dir / "model.safetensors"
        bf16_state = {
            k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for k, v in self.state_dict().items()
        }
        save_safetensors(bf16_state, str(st_out))
        if src_config_path is not None and Path(src_config_path).is_file():
            shutil.copyfile(src_config_path, out_dir / "config.json")
        return st_out

    def forward_packed(
        self,
        taps_ctx: torch.Tensor,          # [L_ctx, num_taps, E]
        block_ids: torch.Tensor,         # [M, block_size] int64
        anchor_positions: torch.Tensor,  # [M] int64
        embed_weight: torch.Tensor,      # [V, E] frozen target embed_tokens
    ) -> torch.Tensor:
        """
        Run packed block-8 draft forward over `M` anchors in one sequence.
        Returns `H_pred` of shape `[M, num_draft, E]` (rows 1..7 when shift_label=False).
        """
        l_ctx = taps_ctx.shape[0]
        if l_ctx > 0:
            taps_flat = taps_ctx.reshape(l_ctx, self.cfg.num_taps * self.cfg.hidden_size)
            ctx_h = self.hidden_norm(self.fc(taps_flat.to(self.fc.weight.dtype)))
        else:
            ctx_h = taps_ctx.new_empty((0, self.cfg.hidden_size), dtype=self.fc.weight.dtype)

        residual = F.embedding(block_ids, embed_weight).to(self.fc.weight.dtype)
        for layer in self.layers:
            residual = layer.forward_packed(residual, ctx_h, anchor_positions, self._rope_inv_freq)

        out = self.norm(residual)
        if self.cfg.shift_label:
            return out[:, : self.cfg.num_draft, :]
        return out[:, 1 : self.cfg.block_size, :]


# ---------------------------------------------------------------------------
# Frozen Target Embed & LM Head Loader (ONLY ~2.03 GB BF16 shard!)
# ---------------------------------------------------------------------------

def load_target_embed_and_lm_head(
    target_model_dir: str | Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_dir = Path(target_model_dir)
    idx_path = target_dir / "model.safetensors.index.json"
    embed_key = "model.language_model.embed_tokens.weight"
    lm_key = "lm_head.weight"

    shard_map: dict[str, str] = {}
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = idx.get("weight_map", {})
        if embed_key in wm and lm_key in wm:
            shard_map[embed_key] = wm[embed_key]
            shard_map[lm_key] = wm[lm_key]

    if not shard_map:
        default_shard = "model-00032-of-00033.safetensors"
        shard_map = {embed_key: default_shard, lm_key: default_shard}

    tensors: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = collections.defaultdict(list)
    for k, s in shard_map.items():
        by_shard[s].append(k)

    for shard_name, keys in by_shard.items():
        shard_path = target_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing target shard {shard_path}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                tensors[k] = f.get_tensor(k).to(device=device, dtype=torch.bfloat16).contiguous()

    return tensors[embed_key], tensors[lm_key]


# ---------------------------------------------------------------------------
# Chunked 128-Row Unary Cross-Entropy + Exact Top-16 Extraction (0.13 GB Peak)
# ---------------------------------------------------------------------------

class _ChunkedUnaryCEFunction(torch.autograd.Function):
    """
    Memory-bounded chunked unary cross-entropy against frozen `lm_head_weight`:
      - Peak FP32 logits memory = `chunk_rows * V * 4` (~0.127 GB at chunk_rows=128, V=248320!)
      - Computes exact analytical gradient w.r.t. `h_flat` in-place per chunk (ZERO backward recompute!)
      - Simultaneously extracts top-K candidates + detached unary logits for `candidate_selector` loss.
    """

    @staticmethod
    def forward(
        ctx,
        h_flat: torch.Tensor,          # [N, E]
        lm_head_weight: torch.Tensor,  # [V, E] frozen
        targets: torch.Tensor,         # [N] int64
        weights: torch.Tensor,         # [N] float32 (sum to 1)
        chunk_rows: int,
        top_k: int,
        output_multiplier: float,
        softcap: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows, hidden = h_flat.shape
        device = h_flat.device
        need_grad = h_flat.requires_grad

        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        grad_h = torch.empty((n_rows, hidden), dtype=h_flat.dtype, device=device) if need_grad else None
        cand_ids = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
        cand_u = torch.empty((n_rows, top_k), dtype=torch.float32, device=device)
        cand_tpos = torch.empty((n_rows,), dtype=torch.long, device=device)

        w_mat = lm_head_weight
        for s in range(0, n_rows, chunk_rows):
            e = min(n_rows, s + chunk_rows)
            h_c = h_flat[s:e]
            y_c = targets[s:e]
            wt_c = weights[s:e].float()
            c_len = e - s

            # Linear projection using lm_head dtype (BF16 on GPU, BF16/FP32 on CPU), then exact FP32 logits
            raw = F.linear(h_c.to(w_mat.dtype), w_mat).float()
            if output_multiplier != 1.0:
                z = raw * output_multiplier
            else:
                z = raw

            if softcap > 0.0:
                t_val = torch.tanh(z / softcap)
                logits = softcap * t_val
            else:
                t_val = None
                logits = z

            # Numerically stable log-softmax & NLL
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)  # [c, 1]
            row_idx = torch.arange(c_len, device=device)
            target_logits = logits[row_idx, y_c]
            nll = lse.squeeze(-1) - target_logits
            total_loss = total_loss + (nll * wt_c).sum()

            # Extract top-K candidates from detached unary logits; inject GT into slot K-1 if absent
            top_vals, top_idx = torch.topk(logits, k=top_k, dim=-1, largest=True, sorted=True)
            hit_mask = top_idx == y_c.unsqueeze(1)  # [c, K]
            found = hit_mask.any(dim=1)             # [c]
            tpos = hit_mask.float().argmax(dim=1)
            miss = ~found
            if miss.any():
                top_idx[miss, top_k - 1] = y_c[miss]
                top_vals[miss, top_k - 1] = target_logits[miss]
                tpos[miss] = top_k - 1

            cand_ids[s:e] = top_idx
            cand_u[s:e] = top_vals
            cand_tpos[s:e] = tpos

            if need_grad and grad_h is not None:
                # dL/dlogits = wt * (softmax(logits) - one_hot(y))
                probs = torch.exp(logits - lse)  # [c, V]
                probs[row_idx, y_c] -= 1.0
                d_logits = probs * wt_c.unsqueeze(1)
                if t_val is not None:
                    d_logits = d_logits * (1.0 - t_val * t_val)
                if output_multiplier != 1.0:
                    d_logits = d_logits * output_multiplier
                # dL/dh = d_logits @ W  -> [c, E]
                gh_c = torch.matmul(d_logits.to(w_mat.dtype), w_mat).to(h_flat.dtype)
                grad_h[s:e] = gh_c

        if need_grad and grad_h is not None:
            ctx.save_for_backward(grad_h)
        ctx.mark_non_differentiable(cand_ids, cand_u, cand_tpos)
        return total_loss, cand_ids, cand_u, cand_tpos

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _g1, _g2, _g3):
        (grad_h,) = ctx.saved_tensors
        return grad_h * grad_loss.to(grad_h.dtype), None, None, None, None, None, None, None


def compute_packed_losses(
    model: DFlash2DraftModel,
    taps_ctx: torch.Tensor,          # [L_ctx, num_taps, E]
    tokens: torch.Tensor,            # [L] int64
    anchor_positions: torch.Tensor,  # [M] int64 (each in [1, L - block_size])
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    pos_decay: float = 0.80,
    sel_loss_weight: float = 0.5,
    chunk_rows: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute exact packed joint loss: L = L_unary + sel_loss_weight * L_sel.
    Returns (total_loss, loss_unary, loss_sel).
    """
    cfg = model.cfg
    device = anchor_positions.device
    m = anchor_positions.shape[0]
    k_draft = cfg.num_draft

    # Construct [M, 8] blocks: [x_{a_m}, MASK, MASK, ..., MASK]
    block_ids = torch.full((m, cfg.block_size), cfg.mask_token_id, dtype=torch.long, device=device)
    block_ids[:, 0] = tokens[anchor_positions]

    # Forward through DFlash2DraftModel -> H_pred: [M, 7, E]
    h_pred = model.forward_packed(taps_ctx, block_ids, anchor_positions, embed_weight)

    # Targets: x_{a_m + 1 .. a_m + 7}; Predecessors (teacher-forced): x_{a_m + 0 .. a_m + 6}
    draft_offs = torch.arange(1, cfg.block_size, dtype=torch.long, device=device)
    prev_offs = torch.arange(0, k_draft, dtype=torch.long, device=device)
    targets = tokens[anchor_positions.unsqueeze(1) + draft_offs.unsqueeze(0)]       # [M, 7]
    predecessors = tokens[anchor_positions.unsqueeze(1) + prev_offs.unsqueeze(0)]   # [M, 7]

    # Normalized position decay weights w_k \propto 0.80^(k-1), averaged over M blocks
    raw_w = torch.tensor([pos_decay ** k for k in range(k_draft)], dtype=torch.float32, device=device)
    pos_w = raw_w / raw_w.sum()
    flat_w = pos_w.unsqueeze(0).expand(m, k_draft).reshape(-1) / float(m)

    h_flat = h_pred.reshape(m * k_draft, cfg.hidden_size)
    y_flat = targets.reshape(-1)
    y_prev_flat = predecessors.reshape(-1)

    loss_unary, cand_ids, cand_u, cand_tpos = _ChunkedUnaryCEFunction.apply(
        h_flat,
        lm_head_weight,
        y_flat,
        flat_w,
        chunk_rows,
        cfg.selector_top_k,
        cfg.output_multiplier,
        cfg.final_logit_softcapping,
    )

    # Bilinear candidate_selector loss over the 16 candidates
    h_sel = model.candidate_selector.project_hidden(h_flat)  # [M*7, rank]
    sel_scores = model.candidate_selector.score_candidates(
        cand_u, cand_ids, y_prev_flat, h_sel
    )  # [M*7, 16]
    sel_ce = F.cross_entropy(sel_scores, cand_tpos, reduction="none")
    loss_sel = (sel_ce * flat_w).sum()

    total_loss = loss_unary + sel_loss_weight * loss_sel
    return total_loss, loss_unary.detach(), loss_sel.detach()


# ---------------------------------------------------------------------------
# Exact Greedy Block-8 Acceptance Length Simulator (Full Unary + Selector Walk)
# ---------------------------------------------------------------------------

@torch.no_grad()
def simulate_greedy_block8_al(
    model: DFlash2DraftModel,
    taps_ctx: torch.Tensor,          # [L_ctx, num_taps, E]
    tokens: torch.Tensor,            # [L] int64
    anchor_positions: torch.Tensor,  # [M] int64
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    chunk_rows: int = 128,
) -> dict[str, Any]:
    """
    Exact simulation of `enqueue_dflash2_draft_pass` + `dflash2_selector_walk_kernel`:
      1. Forward `M` blocks `[x_{a_m}, MASK*7]` -> `H_pred [M, 7, E]`
      2. Chunked shared `lm_head` -> top-16 `(cand_ids, cand_u)` per slot
      3. Sequential bilinear walk starting from `pred_tok = x_{a_m}` across slots 0..6
      4. Compute exact prefix match length `acc in 0..7` and `AL = 1 + mean(acc)`!
    """
    cfg = model.cfg
    device = anchor_positions.device
    m = anchor_positions.shape[0]
    k_draft = cfg.num_draft

    block_ids = torch.full((m, cfg.block_size), cfg.mask_token_id, dtype=torch.long, device=device)
    block_ids[:, 0] = tokens[anchor_positions]

    h_pred = model.forward_packed(taps_ctx, block_ids, anchor_positions, embed_weight)  # [M, 7, E]
    h_sel = model.candidate_selector.project_hidden(h_pred)                             # [M, 7, R]

    # Chunked exact unary top-K extraction
    h_flat = h_pred.reshape(m * k_draft, cfg.hidden_size)
    cand_ids_flat = torch.empty((m * k_draft, cfg.selector_top_k), dtype=torch.long, device=device)
    cand_u_flat = torch.empty((m * k_draft, cfg.selector_top_k), dtype=torch.float32, device=device)

    for s in range(0, m * k_draft, chunk_rows):
        e = min(m * k_draft, s + chunk_rows)
        logits = F.linear(h_flat[s:e].to(lm_head_weight.dtype), lm_head_weight).float()
        if cfg.output_multiplier != 1.0:
            logits = logits * cfg.output_multiplier
        if cfg.final_logit_softcapping > 0.0:
            logits = cfg.final_logit_softcapping * torch.tanh(logits / cfg.final_logit_softcapping)
        tv, ti = torch.topk(logits, k=cfg.selector_top_k, dim=-1, largest=True, sorted=True)
        cand_u_flat[s:e] = tv
        cand_ids_flat[s:e] = ti

    cand_ids = cand_ids_flat.view(m, k_draft, cfg.selector_top_k)
    cand_u = cand_u_flat.view(m, k_draft, cfg.selector_top_k)

    # Sequential greedy walk matching dflash2_selector_walk_kernel
    draft_toks = torch.empty((m, k_draft), dtype=torch.long, device=device)
    pred_tok = tokens[anchor_positions]  # [M]
    row_arange = torch.arange(m, device=device)
    for slot in range(k_draft):
        scores = model.candidate_selector.score_candidates(
            cand_u[:, slot, :], cand_ids[:, slot, :], pred_tok, h_sel[:, slot, :]
        )  # [M, 16]
        best_c = scores.argmax(dim=-1)
        chosen = cand_ids[row_arange, slot, best_c]
        draft_toks[:, slot] = chosen
        pred_tok = chosen

    # Exact prefix match vs ground truth x_{a_m + 1 .. a_m + 7}
    draft_offs = torch.arange(1, cfg.block_size, dtype=torch.long, device=device)
    gt_toks = tokens[anchor_positions.unsqueeze(1) + draft_offs.unsqueeze(0)]  # [M, 7]
    matches = (draft_toks == gt_toks)                                          # [M, 7]
    prefix_ok = matches.cumprod(dim=1)                                         # [M, 7]
    acc_counts = prefix_ok.sum(dim=1).float()                                  # [M] in 0..7
    al_per_block = 1.0 + acc_counts                                            # [M] in 1..8

    return {
        "draft_tokens": draft_toks.cpu(),
        "gt_tokens": gt_toks.cpu(),
        "al_sum": float(al_per_block.sum().item()),
        "n_blocks": int(m),
        "pos_hits": matches.float().sum(dim=0).cpu(),
    }


# ---------------------------------------------------------------------------
# Optimizer Parameter Grouping & Cosine + 5% Warmup Schedule
# ---------------------------------------------------------------------------

def build_optimizer(
    model: DFlash2DraftModel,
    lr_dense: float = 1e-5,
    lr_codebook: float = 3e-6,
    weight_decay: float = 0.01,
) -> tuple[torch.optim.AdamW, dict[str, int]]:
    dense_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    codebook_params: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "predecessor_codebook" in name or "successor_codebook" in name:
            codebook_params.append(p)
        elif "norm" in name or "base_kernel" in name:
            nodecay_params.append(p)
        else:
            dense_params.append(p)

    total_named = sum(1 for _, p in model.named_parameters() if p.requires_grad)
    assert len(dense_params) + len(nodecay_params) + len(codebook_params) == total_named

    groups = [
        {"params": dense_params, "lr": lr_dense, "weight_decay": weight_decay, "name": "dense"},
        {"params": nodecay_params, "lr": lr_dense, "weight_decay": 0.0, "name": "norm_base"},
        {"params": codebook_params, "lr": lr_codebook, "weight_decay": 0.0, "name": "codebooks"},
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    counts = {
        "dense": len(dense_params),
        "norm_base": len(nodecay_params),
        "codebooks": len(codebook_params),
        "total": total_named,
    }
    return opt, counts


def cosine_warmup_lr_scale(step: int, total_steps: int, warmup_frac: float = 0.05, min_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Anchor Sampling & Stratified Validation Evaluator
# ---------------------------------------------------------------------------

def sample_anchors(
    seq_len: int,
    assistant_start: int,
    block_size: int,
    max_anchors: int,
    rng: random.Random | None = None,
    stride: int | None = None,
) -> list[int]:
    lo = max(1, int(assistant_start))
    hi = seq_len - block_size  # inclusive max anchor so a_m + (block_size - 1) < seq_len
    if hi < lo:
        return []
    if stride is not None:
        cands = list(range(lo, hi + 1, max(1, stride)))
    else:
        cands = list(range(lo, hi + 1))
    if len(cands) <= max_anchors:
        return cands
    if rng is None:
        # Uniformly spaced deterministic anchors across assistant span
        idxs = np.linspace(0, len(cands) - 1, max_anchors, dtype=np.int64)
        return [cands[int(i)] for i in idxs]
    return sorted(rng.sample(cands, max_anchors))


@torch.no_grad()
def evaluate_validation(
    model: DFlash2DraftModel,
    dataset: TapsDataset,
    val_indices: list[int],
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    device: torch.device,
    max_anchors_per_seq: int = 32,
    chunk_rows: int = 128,
    pos_decay: float = 0.80,
    sel_loss_weight: float = 0.5,
) -> dict[str, Any]:
    model.eval()
    k_draft = model.cfg.num_draft
    tot_al = 0.0
    tot_blocks = 0
    nt_al, nt_blocks = 0.0, 0
    th_al, th_blocks = 0.0, 0
    dom_al: dict[str, float] = collections.defaultdict(float)
    dom_blocks: dict[str, int] = collections.defaultdict(int)
    pos_hits = torch.zeros(k_draft, dtype=torch.float64)

    loss_sum = 0.0
    unary_sum = 0.0
    sel_sum = 0.0
    loss_seqs = 0

    for idx in val_indices:
        toks_cpu, taps_cpu, meta = dataset.get_sequence(idx)
        anchors = sample_anchors(
            len(toks_cpu),
            meta["assistant_start"],
            model.cfg.block_size,
            max_anchors=max_anchors_per_seq,
            rng=None,
            stride=model.cfg.block_size,
        )
        if not anchors:
            continue
        max_a = max(anchors)
        taps_ctx = taps_cpu[:max_a].to(device=device, non_blocking=True)
        tokens = toks_cpu.to(device=device, non_blocking=True)
        a_tensor = torch.tensor(anchors, dtype=torch.long, device=device)

        tot_l, u_l, s_l = compute_packed_losses(
            model,
            taps_ctx,
            tokens,
            a_tensor,
            embed_weight,
            lm_head_weight,
            pos_decay=pos_decay,
            sel_loss_weight=sel_loss_weight,
            chunk_rows=chunk_rows,
        )
        loss_sum += float(tot_l.item())
        unary_sum += float(u_l.item())
        sel_sum += float(s_l.item())
        loss_seqs += 1

        sim = simulate_greedy_block8_al(
            model, taps_ctx, tokens, a_tensor, embed_weight, lm_head_weight, chunk_rows=chunk_rows
        )
        nb = sim["n_blocks"]
        als = sim["al_sum"]
        tot_al += als
        tot_blocks += nb
        pos_hits += sim["pos_hits"].double()

        if meta["thinking"]:
            th_al += als
            th_blocks += nb
        else:
            nt_al += als
            nt_blocks += nb
        dom = meta["domain"]
        dom_al[dom] += als
        dom_blocks[dom] += nb

    al_overall = tot_al / max(1, tot_blocks)
    al_nt = nt_al / max(1, nt_blocks) if nt_blocks > 0 else 0.0
    al_th = th_al / max(1, th_blocks) if th_blocks > 0 else 0.0
    per_domain = {d: round(dom_al[d] / max(1, dom_blocks[d]), 4) for d in sorted(dom_blocks)}
    pos_acc = [round(float(pos_hits[k].item() / max(1, tot_blocks)), 4) for k in range(k_draft)]

    return {
        "val_loss": round(loss_sum / max(1, loss_seqs), 5),
        "val_unary_loss": round(unary_sum / max(1, loss_seqs), 5),
        "val_sel_loss": round(sel_sum / max(1, loss_seqs), 5),
        "al_overall": round(al_overall, 4),
        "al_non_thinking": round(al_nt, 4),
        "al_thinking": round(al_th, 4),
        "blocks_overall": tot_blocks,
        "blocks_non_thinking": nt_blocks,
        "blocks_thinking": th_blocks,
        "per_domain_al": per_domain,
        "pos_top1_acc": pos_acc,
    }


# ---------------------------------------------------------------------------
# Step-0 Parity Verification Mode (--verify-taps)
# ---------------------------------------------------------------------------

def run_verify_taps(args: argparse.Namespace) -> int:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg = DFlash2Config.from_json_file(Path(args.init_checkpoint) / "config.json")
    print(f"[verify-taps] Loading DFlash2 stock checkpoint from {args.init_checkpoint} onto {device} ...", flush=True)
    model = DFlash2DraftModel(cfg)
    model.load_from_safetensors(args.init_checkpoint, dtype=torch.bfloat16)
    model.to(device).eval()

    print(f"[verify-taps] Loading frozen embed_tokens + lm_head from {args.target_model_dir} ...", flush=True)
    embed_w, lm_head_w = load_target_embed_and_lm_head(args.target_model_dir, device)

    ds = TapsDataset(args.verify_taps, args.jsonl)
    n_eval = min(len(ds), args.verify_seqs)
    print(
        f"[verify-taps] Opened {args.verify_taps}: num_seqs={ds.num_seqs}, num_taps={ds.num_taps}, "
        f"hidden={ds.hidden_size}, tap_layers={ds.tap_layers}. Checking first {n_eval} seqs ...",
        flush=True,
    )

    indices = list(range(n_eval))
    # Print concrete block-8 proposals for the first 3 sequences
    for i in indices[:3]:
        toks_cpu, taps_cpu, meta = ds.get_sequence(i)
        anchors = sample_anchors(len(toks_cpu), meta["assistant_start"], cfg.block_size, max_anchors=2, stride=8)
        if not anchors:
            continue
        a_t = torch.tensor(anchors, dtype=torch.long, device=device)
        sim = simulate_greedy_block8_al(
            model,
            taps_cpu[: max(anchors)].to(device),
            toks_cpu.to(device),
            a_t,
            embed_w,
            lm_head_w,
            chunk_rows=args.chunk_rows,
        )
        d0 = sim["draft_tokens"][0].tolist()
        g0 = sim["gt_tokens"][0].tolist()
        print(
            f"  seq[{i}] id={meta['id']} domain={meta['domain']} think={meta['thinking']} "
            f"anchor={anchors[0]} (tok={int(toks_cpu[anchors[0]])}):\n"
            f"    draft: {d0}\n"
            f"    gt   : {g0}",
            flush=True,
        )

    metrics = evaluate_validation(
        model, ds, indices, embed_w, lm_head_w, device,
        max_anchors_per_seq=args.val_anchors_per_seq,
        chunk_rows=args.chunk_rows,
    )
    print(f"[verify-taps] Step-0 Parity Summary: {json.dumps(metrics, indent=2)}", flush=True)
    ds.close()
    return 0


# ---------------------------------------------------------------------------
# Full Packed On-Policy Joint Training Loop
# ---------------------------------------------------------------------------

def run_training(args: argparse.Namespace) -> int:
    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    init_dir = Path(args.init_checkpoint)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = DFlash2Config.from_json_file(init_dir / "config.json")
    print(f"[train] Device={device} | Init={init_dir} | Output={out_dir}", flush=True)

    ds = TapsDataset(args.taps, args.jsonl)
    train_idx, val_idx = stratified_train_val_split(
        ds, val_fraction=args.val_fraction, seed=args.seed, block_size=cfg.block_size
    )
    print(
        f"[train] Loaded {args.taps}: {len(ds)} seqs -> {len(train_idx)} train / {len(val_idx)} stratified val.",
        flush=True,
    )

    # FP32 master weights on device for precise AdamW updates at lr=3e-6..1e-5; BF16 autocast during matmuls
    model = DFlash2DraftModel(cfg)
    model.load_from_safetensors(init_dir, dtype=torch.float32)
    model.to(device)
    embed_w, lm_head_w = load_target_embed_and_lm_head(args.target_model_dir, device)

    optimizer, group_counts = build_optimizer(
        model, lr_dense=args.lr, lr_codebook=args.lr_codebook, weight_decay=args.weight_decay
    )
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]
    print(f"[train] Optimizer AdamW groups: {group_counts}", flush=True)

    # Step-0 validation BEFORE training
    val0 = evaluate_validation(
        model, ds, val_idx, embed_w, lm_head_w, device,
        max_anchors_per_seq=args.val_anchors_per_seq,
        chunk_rows=args.chunk_rows,
        pos_decay=args.pos_decay,
        sel_loss_weight=args.sel_loss_weight,
    )
    print(f"[train] Step 0 Val: {json.dumps(val0)}", flush=True)
    best_al = val0["al_overall"]
    history: list[dict[str, Any]] = [{"step": 0, **val0}]
    model.export_checkpoint(out_dir, init_dir / "config.json")

    steps_per_epoch = max(1, math.ceil(len(train_idx) / max(1, args.grad_accum)))
    total_opt_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    rng = random.Random(args.seed + 999)
    opt_step = 0
    micro_step = 0
    acc_loss = 0.0
    acc_u = 0.0
    acc_s = 0.0
    use_amp = device.type == "cuda"

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        if opt_step >= total_opt_steps:
            break
        order = list(train_idx)
        rng.shuffle(order)

        for seq_i in order:
            if opt_step >= total_opt_steps:
                break
            model.train()
            toks_cpu, taps_cpu, meta = ds.get_sequence(seq_i)
            anchors = sample_anchors(
                len(toks_cpu),
                meta["assistant_start"],
                cfg.block_size,
                max_anchors=args.anchors_per_seq,
                rng=rng,
            )
            if not anchors:
                continue

            max_a = max(anchors)
            taps_ctx = taps_cpu[:max_a].to(device=device, non_blocking=True)
            tokens = toks_cpu.to(device=device, non_blocking=True)
            a_tensor = torch.tensor(anchors, dtype=torch.long, device=device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, loss_u, loss_s = compute_packed_losses(
                    model,
                    taps_ctx,
                    tokens,
                    a_tensor,
                    embed_w,
                    lm_head_w,
                    pos_decay=args.pos_decay,
                    sel_loss_weight=args.sel_loss_weight,
                    chunk_rows=args.chunk_rows,
                )

            (loss / float(args.grad_accum)).backward()
            acc_loss += float(loss.item())
            acc_u += float(loss_u.item())
            acc_s += float(loss_s.item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                lr_scale = cosine_warmup_lr_scale(opt_step, total_opt_steps, warmup_frac=0.05)
                for pg, blr in zip(optimizer.param_groups, base_lrs):
                    pg["lr"] = blr * lr_scale

                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % args.log_every == 0 or opt_step == 1:
                    denom = float(args.grad_accum)
                    print(
                        f"[train] ep={epoch+1}/{args.epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={acc_loss/denom:.4f} (u={acc_u/denom:.4f} s={acc_s/denom:.4f}) "
                        f"gnorm={grad_norm:.3f} lr={optimizer.param_groups[0]['lr']:.2e} "
                        f"elapsed={time.time()-t_start:.1f}s",
                        flush=True,
                    )
                acc_loss = acc_u = acc_s = 0.0

                if args.eval_every > 0 and (opt_step % args.eval_every == 0 or opt_step == total_opt_steps):
                    val_m = evaluate_validation(
                        model, ds, val_idx, embed_w, lm_head_w, device,
                        max_anchors_per_seq=args.val_anchors_per_seq,
                        chunk_rows=args.chunk_rows,
                        pos_decay=args.pos_decay,
                        sel_loss_weight=args.sel_loss_weight,
                    )
                    history.append({"step": opt_step, **val_m})
                    improved = val_m["al_overall"] > best_al
                    if improved:
                        best_al = val_m["al_overall"]
                        model.export_checkpoint(out_dir, init_dir / "config.json")
                    print(
                        f"[val] step={opt_step} AL={val_m['al_overall']:.4f} "
                        f"(NT={val_m['al_non_thinking']:.4f}, TH={val_m['al_thinking']:.4f}) "
                        f"loss={val_m['val_loss']:.4f} {'[NEW BEST -> SAVED]' if improved else ''}",
                        flush=True,
                    )
                    (out_dir / "train_metrics.json").write_text(
                        json.dumps({"best_al": best_al, "history": history}, indent=2), encoding="utf-8"
                    )

    # Final validation if last step was not just evaluated
    if not history or history[-1]["step"] != opt_step:
        val_m = evaluate_validation(
            model, ds, val_idx, embed_w, lm_head_w, device,
            max_anchors_per_seq=args.val_anchors_per_seq,
            chunk_rows=args.chunk_rows,
            pos_decay=args.pos_decay,
            sel_loss_weight=args.sel_loss_weight,
        )
        history.append({"step": opt_step, **val_m})
        if val_m["al_overall"] > best_al:
            best_al = val_m["al_overall"]
            model.export_checkpoint(out_dir, init_dir / "config.json")
        print(f"[val-final] step={opt_step} {json.dumps(val_m)}", flush=True)

    (out_dir / "train_metrics.json").write_text(
        json.dumps({"best_al": best_al, "history": history}, indent=2), encoding="utf-8"
    )
    ds.close()
    print(f"[train] Done in {time.time() - t_start:.1f}s. Best Val AL={best_al:.4f} -> {out_dir}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (--self-test, runs in < 5s, ZERO GPU usage!)
# ---------------------------------------------------------------------------

def run_self_test(args: argparse.Namespace) -> int:
    print("[self-test] Running pure-CPU Track 16E DFlash2 trainer self-test ...", flush=True)
    t0 = time.time()
    torch.manual_seed(42)
    cpu = torch.device("cpu")

    # 1. Verify EXACT 81-tensor key, shape, and BF16 dtype match against stock checkpoint (meta device = 0 RAM!)
    stock_dir = Path(args.init_checkpoint)
    stock_st = stock_dir / "model.safetensors"
    stock_cfg = stock_dir / "config.json"
    if stock_st.is_file() and stock_cfg.is_file():
        full_cfg = DFlash2Config.from_json_file(stock_cfg)
        with torch.device("meta"):
            meta_model = DFlash2DraftModel(full_cfg)
        our_sd = meta_model.state_dict()
        assert len(our_sd) == 81, f"Expected 81 keys, got {len(our_sd)}"

        # Read safetensors JSON header directly (instant, zero tensor load)
        with stock_st.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        stock_keys = {k: v for k, v in hdr.items() if k != "__metadata__"}
        assert set(our_sd.keys()) == set(stock_keys.keys()), (
            f"Key diff! extra={set(our_sd)-set(stock_keys)}, missing={set(stock_keys)-set(our_sd)}"
        )
        for k, t in our_sd.items():
            assert list(t.shape) == stock_keys[k]["shape"], f"Shape mismatch for {k}: {list(t.shape)} vs {stock_keys[k]['shape']}"
            assert stock_keys[k]["dtype"] == "BF16", f"Unexpected stock dtype for {k}: {stock_keys[k]['dtype']}"

        _, grp_counts = build_optimizer(meta_model)
        assert grp_counts == {"dense": 47, "norm_base": 32, "codebooks": 2, "total": 81}, grp_counts
        print("  [PASS] Exact 81-tensor key/shape/BF16 parity vs stock Qwen4-35B-A3B-Dflash2 checkpoint & 3 AdamW groups!")
    else:
        print(f"  [WARN] Stock checkpoint not found at {stock_dir}; skipping stock header check.")

    # 2. Build tiny synthetic DFlash2DraftModel on CPU for exact numerical/autograd verification
    tiny_cfg = DFlash2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        sliding_window=32,
        use_sliding_window=True,
        is_causal=True,
        rms_norm_eps=1e-6,
        rope_theta=10000000.0,
        block_size=8,
        mask_token_id=255,
        conv_kernel_size=2,
        conv_group_size=8,
        selector_rank=32,
        selector_top_k=16,
        target_layer_ids=(19, 23, 27, 31, 35),
    )
    model = DFlash2DraftModel(tiny_cfg)
    model.init_random_weights(seed=123)
    embed_w = (torch.randn(tiny_cfg.vocab_size, tiny_cfg.hidden_size) * 0.05).to(torch.bfloat16)
    lm_head_w = (torch.randn(tiny_cfg.vocab_size, tiny_cfg.hidden_size) * 0.05).to(torch.bfloat16)

    # 3. Verify DynamicGroupedConv exact causality & scalar parity with dflash2_grouped_conv_kernel
    conv = model.layers[0].attention_conv
    x_conv = torch.randn(2, 8, tiny_cfg.hidden_size)
    deltas = conv.project_deltas(x_conv)
    for side in (0, 1):
        vec_out = conv.apply_side(x_conv, deltas, side=side)
        # Scalar reference matching dflash2_grouped_conv_kernel
        raw_d = conv.kernel_projection(x_conv)  # [2, 8, 2*2*8]
        side_off = side * tiny_cfg.conv_kernel_size * tiny_cfg.conv_num_groups
        ref = torch.zeros_like(x_conv)
        for m_i in range(2):
            for r in range(8):
                for col in range(tiny_cfg.hidden_size):
                    g = col // tiny_cfg.conv_group_size
                    c0 = conv.base_kernel[side, 0, col].item() + raw_d[m_i, r, side_off + g].item()
                    acc = c0 * x_conv[m_i, r, col].item()
                    if r >= 1:
                        c1 = conv.base_kernel[side, 1, col].item() + raw_d[m_i, r, side_off + tiny_cfg.conv_num_groups + g].item()
                        acc += c1 * x_conv[m_i, r - 1, col].item()
                    ref[m_i, r, col] = acc
        max_diff = (vec_out - ref).abs().max().item()
        assert max_diff < 1e-5, f"Grouped conv parity failed (side={side}): max_diff={max_diff}"
    print("  [PASS] DynamicGroupedConv pre/post causality & scalar parity vs dflash2_grouped_conv_kernel (<1e-5).")

    # 4. Verify `.taps` binary writer + zero-copy mmap reader + stratified split
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        taps_file = tmp / "synth.taps"
        jsonl_file = tmp / "synth.jsonl"
        seqs_toks = []
        seqs_taps = []
        rng = np.random.default_rng(7)
        with jsonl_file.open("w", encoding="utf-8") as fj:
            for i in range(20):
                slen = 48 + (i % 5) * 4
                toks = rng.integers(0, tiny_cfg.vocab_size - 1, size=(slen,), dtype=np.int32)
                taps_f = torch.randn(slen, tiny_cfg.num_taps, tiny_cfg.hidden_size, dtype=torch.bfloat16)
                taps_u16 = taps_f.view(torch.uint16).numpy()
                seqs_toks.append(toks)
                seqs_taps.append(taps_u16)
                fj.write(
                    json.dumps(
                        {
                            "id": f"synth_{i:03d}",
                            "domain": "th_math_proofs" if i % 5 < 2 else "nt_code_direct",
                            "thinking": (i % 5 < 2),
                            "assistant_start": 16,
                            "token_ids": toks.tolist(),
                        }
                    )
                    + "\n"
                )
        write_taps_file(taps_file, seqs_toks, seqs_taps, tiny_cfg.target_layer_ids)
        ds = TapsDataset(taps_file, jsonl_file)
        assert len(ds) == 20 and ds.num_taps == 5 and ds.hidden_size == 64
        tr_idx, va_idx = stratified_train_val_split(ds, val_fraction=0.10, seed=42, block_size=8)
        assert len(tr_idx) + len(va_idx) == 20 and len(va_idx) >= 2

        toks0, taps0, meta0 = ds.get_sequence(0)
        assert torch.equal(toks0, torch.from_numpy(seqs_toks[0].astype(np.int64)))
        assert torch.equal(taps0.view(torch.uint16), torch.from_numpy(seqs_taps[0]))
        print(f"  [PASS] .taps binary container round-trip & mmap reader verified ({len(tr_idx)} train / {len(va_idx)} val).")

        # 5. Verify Packed M=4 forward == Independent M=1 forward (exact sliding-window + causal parity!)
        anchors = torch.tensor([16, 20, 28, 36], dtype=torch.long)
        block_ids = torch.full((4, 8), tiny_cfg.mask_token_id, dtype=torch.long)
        block_ids[:, 0] = toks0[anchors]
        packed_h = model.forward_packed(taps0[: int(anchors.max())], block_ids, anchors, embed_w)
        for bi in range(4):
            a_i = int(anchors[bi])
            single_h = model.forward_packed(taps0[:a_i], block_ids[bi : bi + 1], anchors[bi : bi + 1], embed_w)
            diff = (packed_h[bi : bi + 1] - single_h).abs().max().item()
            assert diff < 1e-5, f"Packed vs single block mismatch at anchor {a_i}: {diff}"
        print("  [PASS] Packed M=4 block attention matches independent M=1 forward identically (<1e-5).")

        # 6. Verify _ChunkedUnaryCEFunction exact analytical gradient vs naive PyTorch F.cross_entropy!
        h_test = torch.randn(14, tiny_cfg.hidden_size, requires_grad=True)
        h_ref = h_test.detach().clone().requires_grad_(True)
        y_test = torch.randint(0, tiny_cfg.vocab_size, (14,))
        w_test = torch.softmax(torch.randn(14), dim=0)

        l_chunk, c_ids, c_u, c_tp = _ChunkedUnaryCEFunction.apply(
            h_test, lm_head_w.float(), y_test, w_test, 5, 16, 1.0, 0.0
        )
        l_chunk.backward()

        logits_ref = F.linear(h_ref, lm_head_w.float())
        l_ref = (F.cross_entropy(logits_ref, y_test, reduction="none") * w_test).sum()
        l_ref.backward()

        assert abs(l_chunk.item() - l_ref.item()) < 1e-5, f"Loss diff: {l_chunk.item()} vs {l_ref.item()}"
        g_diff = (h_test.grad - h_ref.grad).abs().max().item()
        assert g_diff < 1e-5, f"Chunked unary CE grad mismatch: {g_diff}"
        assert torch.equal(c_ids[torch.arange(14), c_tp], y_test)
        print("  [PASS] Chunked unary CE analytical gradient matches PyTorch autograd (<1e-5) & top-16 GT injection exact.")

        # 7. Verify full forward + backward + AdamW step -> finite non-zero gradients, zero NaNs, loss drops
        opt, _ = build_optimizer(model, lr_dense=5e-3, lr_codebook=5e-3, weight_decay=0.01)
        opt.zero_grad(set_to_none=True)
        loss0, lu0, ls0 = compute_packed_losses(
            model, taps0[: int(anchors.max())], toks0, anchors, embed_w, lm_head_w, chunk_rows=8
        )
        assert torch.isfinite(loss0) and torch.isfinite(lu0) and torch.isfinite(ls0)
        loss0.backward()

        zero_grad_params = []
        for pname, p in model.named_parameters():
            assert p.grad is not None, f"Missing grad for {pname}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {pname}"
            if p.grad.abs().max().item() == 0.0:
                zero_grad_params.append(pname)
        assert not zero_grad_params, f"Zero gradients on: {zero_grad_params}"

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            loss1, _, _ = compute_packed_losses(
                model, taps0[: int(anchors.max())], toks0, anchors, embed_w, lm_head_w, chunk_rows=8
            )
        assert loss1.item() < loss0.item(), f"Expected loss drop after step: {loss0.item():.4f} -> {loss1.item():.4f}"
        print(f"  [PASS] Full forward/backward/AdamW verified: all grads finite & non-zero, loss {loss0.item():.4f} -> {loss1.item():.4f}.")

        # 8. Verify simulated greedy block-8 AL + BF16 safetensors export/reload
        val_m = evaluate_validation(
            model, ds, va_idx, embed_w, lm_head_w, cpu, max_anchors_per_seq=4, chunk_rows=8
        )
        assert 1.0 <= val_m["al_overall"] <= 8.0, val_m

        exp_dir = tmp / "exported"
        st_out = model.export_checkpoint(exp_dir, stock_cfg if stock_cfg.is_file() else None)
        with safe_open(str(st_out), framework="pt", device="cpu") as f:
            exp_keys = set(f.keys())
            assert exp_keys == set(model.state_dict().keys())
            for k in exp_keys:
                assert f.get_tensor(k).dtype == torch.bfloat16
        reloaded = DFlash2DraftModel(tiny_cfg)
        reloaded.load_from_safetensors(exp_dir, dtype=torch.float32)
        ds.close()
        print(
            f"  [PASS] Greedy AL simulation (AL={val_m['al_overall']:.3f}) & BF16 safetensors export/reload verified "
            f"({time.time() - t0:.2f}s)."
        )

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Track 16E On-Policy Balanced DFlash2 Trainer & Parity Verifier.")
    p.add_argument("--init-checkpoint", default="models/Qwen4-35B-A3B-Dflash2", help="Stock DFlash2 checkpoint dir")
    p.add_argument("--target-model-dir", default="models/Qwen4-35B-A3B", help="Target Qwen4 model dir (for embed & lm_head)")
    p.add_argument("--taps", default="", help="Path to Q4DFTAPS v1 .taps file for training")
    p.add_argument("--jsonl", default=None, help="Matching rollout .jsonl metadata (auto-inferred from --taps if omitted)")
    p.add_argument("--output-dir", default="checkpoints/dflash2_onpolicy", help="Output dir for best BF16 safetensors + config.json")
    p.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0 = full epochs)")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation sequences per optimizer step")
    p.add_argument("--anchors-per-seq", type=int, default=64, help="Packed block-8 anchors sampled per training sequence")
    p.add_argument("--val-anchors-per-seq", type=int, default=32, help="Anchors per validation sequence")
    p.add_argument("--val-fraction", type=float, default=0.05, help="Stratified validation fraction (default 0.05)")
    p.add_argument("--chunk-rows", type=int, default=128, help="Row micro-chunk for lm_head unary CE (128 -> ~0.13 GB)")
    p.add_argument("--pos-decay", type=float, default=0.80, help="Position decay base for slots k=1..7")
    p.add_argument("--sel-loss-weight", type=float, default=0.5, help="Weight on bilinear candidate_selector CE loss")
    p.add_argument("--lr", type=float, default=1e-5, help="Peak LR for dense weights, norms, and base_kernel")
    p.add_argument("--lr-codebook", type=float, default=3e-6, help="Peak LR for predecessor/successor codebooks (wd=0)")
    p.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay for dense linear weights only")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient norm clip")
    p.add_argument("--log-every", type=int, default=10, help="Log training metrics every N optimizer steps")
    p.add_argument("--eval-every", type=int, default=100, help="Run validation every N optimizer steps")
    p.add_argument("--verify-taps", default="", help="Step-0 parity check mode: evaluate stock checkpoint on <taps_file>")
    p.add_argument("--verify-seqs", type=int, default=16, help="Number of sequences to evaluate in --verify-taps mode")
    p.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test(args)
    if args.verify_taps:
        return run_verify_taps(args)
    if not args.taps:
        print("Error: specify --taps <file.taps>, --verify-taps <file.taps>, or --self-test", file=sys.stderr)
        return 2
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
