#!/usr/bin/env python3
"""Candidate .svec synthesizer, per-layer Fisher SNR ranker, and SVEC0001 packer.

Synthesizes orthonormalized BF16 activation steering vectors from cached
[N, L, H] contrast activations using four representation-engineering methods:
  - diff_means:    rank-1 mean difference (mu_+ - mu_-)
  - pca_diff:      rank-1..4 centered paired-difference PCA
  - svd_subspace:  rank-1..4 uncentered paired-difference SVD subspace
  - whitened_lda:  rank-1..4 OAS shrinkage-whitened Fisher/LDA via exact Woodbury inversion

Emits the exact 128-byte-header, CRC32-verified BF16 `SVEC0001` binary format
defined in `src/core/steering_svec.h` (delegating to `tools/pack_svec.py` when
present, or using the built-in byte-identical encoder).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any
import zlib

import numpy as np

SVEC_MAGIC = b"SVEC0001"
SVEC_VERSION = 1
SVEC_DTYPE_BF16 = 1
SVEC_MAX_VECTORS = 8
SVEC_MAX_RANK = 4
SVEC_MAX_LAYERS = 64
SVEC_NAME_BYTES = 64
SVEC_HEADER_STRUCT = struct.Struct("<8sIIIIIIQQ64sI3I")
assert SVEC_HEADER_STRUCT.size == 128

SVEC_FLAG_ORTHONORMALIZED = 1 << 0
SVEC_FLAG_HAS_ATTN = 1 << 1
SVEC_FLAG_HAS_FFN = 1 << 2

ROOT = Path(__file__).resolve().parent.parent.parent


# ============================================================================
# Activation Cache Loader (.npz or .pt)
# ============================================================================

def load_activation_cache(path: str | Path) -> dict[str, Any]:
    """Load an activation cache produced by `tools.svec_lab.extract` (.npz or .pt)."""
    p = Path(path)
    if p.suffix.lower() == ".pt":
        import torch

        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        meta = json.loads(raw["meta_json"]) if isinstance(raw.get("meta_json"), str) else dict(raw.get("meta") or {})
        out: dict[str, Any] = {"meta": meta}
        for k in (
            "pos_ffn",
            "neg_ffn",
            "pos_attn",
            "neg_attn",
            "snr_ffn",
            "snr_attn",
            "fisher_dir_ffn",
            "fisher_dir_attn",
        ):
            if k in raw:
                v = raw[k]
                out[k] = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        return out

    with np.load(str(p), allow_pickle=False) as z:
        meta_raw = z["meta_json"].item() if "meta_json" in z.files else "{}"
        meta = json.loads(str(meta_raw))
        out = {"meta": meta}
        for k in (
            "pos_ffn",
            "neg_ffn",
            "pos_attn",
            "neg_attn",
            "snr_ffn",
            "snr_attn",
            "fisher_dir_ffn",
            "fisher_dir_attn",
        ):
            if k in z.files:
                out[k] = np.array(z[k])
    return out


# ============================================================================
# BF16 Conversion, Gram-Schmidt Orthonormalization, and SVEC0001 Codec
# ============================================================================

def f32_array_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Bit-exact IEEE round-to-nearest-even FP32 -> BF16 (little-endian uint16).

    Matches `svec_f32_to_bf16_rn` in `src/core/steering_svec.h` and
    `f32_list_to_bf16_bytes` in `tools/pack_svec.py`.
    """
    f32 = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
    u32 = f32.view("<u4")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (
        (u32.astype(np.uint64) + np.uint64(0x7FFF) + lsb.astype(np.uint64)) >> np.uint64(16)
    ) & np.uint64(0xFFFF)
    nan_val = ((u32 >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)
    out_u16 = np.where(is_nan, nan_val, rounded.astype(np.uint32)).astype("<u2")
    return out_u16.tobytes()


def bf16_bytes_to_f32_array(raw: bytes) -> np.ndarray:
    """Decode little-endian BF16 bytes into exact FP32 numpy array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype("<u4") << np.uint32(16)
    return u32.view("<f4").copy()


def gram_schmidt_orthonormalize(vecs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """2-pass Modified Gram-Schmidt orthonormalization on [rank, hidden_size] in FP64."""
    arr = np.asarray(vecs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected 2D [rank, hidden_size] array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values passed to gram_schmidt_orthonormalize")

    R, H = arr.shape
    Q = np.empty((R, H), dtype=np.float64)
    for r in range(R):
        v = arr[r].copy()
        for _ in range(2):
            for j in range(r):
                v -= float(np.dot(Q[j], v)) * Q[j]
        norm = float(np.linalg.norm(v))
        if norm < eps:
            raise ValueError(f"Direction vector rank {r} is zero or linearly dependent (norm={norm:.3e})")
        Q[r] = v / norm
    return Q


def layers_to_mask(layers: list[int]) -> int:
    mask = 0
    for il in layers:
        if il < 0 or il >= SVEC_MAX_LAYERS:
            raise ValueError(f"Layer index {il} outside [0, {SVEC_MAX_LAYERS})")
        mask |= 1 << il
    return mask


def mask_to_layers(mask: int) -> list[int]:
    return [i for i in range(SVEC_MAX_LAYERS) if (mask >> i) & 1]


def _try_import_pack_svec() -> Any | None:
    cand = ROOT / "tools" / "pack_svec.py"
    if not cand.is_file():
        return None
    try:
        mod_spec = importlib.util.spec_from_file_location("_sparkles_pack_svec", str(cand))
        if mod_spec is None or mod_spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        if hasattr(mod, "pack_svec") and hasattr(mod, "verify_svec"):
            return mod
    except Exception:
        return None
    return None


def pack_svec_from_arrays(
    out_path: str | Path,
    *,
    ffn_dirs: np.ndarray | None,
    attn_dirs: np.ndarray | None,
    ffn_layers: list[int],
    attn_layers: list[int],
    num_layers: int,
    hidden_size: int,
    rank: int,
    name: str,
    orthonormalize: bool = True,
    delegate_pack_svec: bool = True,
) -> dict[str, Any]:
    """Pack [L, R, H] float arrays into a validated `SVEC0001` BF16 binary file.

    When `delegate_pack_svec=True` and `tools/pack_svec.py` exists in the repo,
    delegates directly to `tools/pack_svec.py`; otherwise runs the built-in
    byte-identical `SVEC0001` encoder.
    """
    if num_layers <= 0 or num_layers > SVEC_MAX_LAYERS:
        raise ValueError(f"num_layers={num_layers} out of [1, {SVEC_MAX_LAYERS}]")
    if rank < 1 or rank > SVEC_MAX_RANK:
        raise ValueError(f"rank={rank} out of [1, {SVEC_MAX_RANK}]")
    if hidden_size <= 0 or (hidden_size % 8) != 0:
        raise ValueError(f"hidden_size={hidden_size} must be a positive multiple of 8")

    ffn_sorted = sorted(set(ffn_layers)) if ffn_dirs is not None else []
    attn_sorted = sorted(set(attn_layers)) if attn_dirs is not None else []

    if ffn_dirs is not None:
        ffn_arr = np.asarray(ffn_dirs, dtype=np.float64)
        if ffn_arr.ndim == 2:
            ffn_arr = ffn_arr[:, None, :]
        if ffn_arr.shape != (num_layers, rank, hidden_size):
            raise ValueError(f"ffn_dirs shape {ffn_arr.shape} != ({num_layers}, {rank}, {hidden_size})")
    else:
        ffn_arr = None

    if attn_dirs is not None:
        attn_arr = np.asarray(attn_dirs, dtype=np.float64)
        if attn_arr.ndim == 2:
            attn_arr = attn_arr[:, None, :]
        if attn_arr.shape != (num_layers, rank, hidden_size):
            raise ValueError(f"attn_dirs shape {attn_arr.shape} != ({num_layers}, {rank}, {hidden_size})")
    else:
        attn_arr = None

    for il in ffn_sorted + attn_sorted:
        if il < 0 or il >= num_layers:
            raise ValueError(f"Layer index {il} out of [0, {num_layers})")

    if delegate_pack_svec:
        ps = _try_import_pack_svec()
        if ps is not None:
            ffn_nested = ffn_arr.tolist() if ffn_arr is not None else None
            attn_nested = attn_arr.tolist() if attn_arr is not None else None
            return ps.pack_svec(
                str(out_path),
                ffn_nested,
                attn_nested,
                ffn_sorted,
                attn_sorted,
                num_layers,
                hidden_size,
                rank,
                name,
                orthonormalize=orthonormalize,
            )

    ffn_mask = layers_to_mask(ffn_sorted) if ffn_sorted else 0
    attn_mask = layers_to_mask(attn_sorted) if attn_sorted else 0

    def build_payload(tensor: np.ndarray | None, layers: list[int]) -> bytes:
        if tensor is None or not layers:
            return b""
        chunks: list[bytes] = []
        for il in layers:
            blk = tensor[il]
            if orthonormalize:
                blk = gram_schmidt_orthonormalize(blk)
            elif not np.all(np.isfinite(blk)):
                raise ValueError(f"Non-finite values at layer {il}")
            chunks.append(f32_array_to_bf16_bytes(blk))
        return b"".join(chunks)

    ffn_bytes = build_payload(ffn_arr, ffn_sorted)
    attn_bytes = build_payload(attn_arr, attn_sorted)

    flags = 0
    if orthonormalize:
        flags |= SVEC_FLAG_ORTHONORMALIZED
    if ffn_mask:
        flags |= SVEC_FLAG_HAS_FFN
    if attn_mask:
        flags |= SVEC_FLAG_HAS_ATTN

    name_bytes = name.encode("utf-8")[: SVEC_NAME_BYTES - 1]
    name_padded = name_bytes + b"\x00" * (SVEC_NAME_BYTES - len(name_bytes))

    hdr_zero = SVEC_HEADER_STRUCT.pack(
        SVEC_MAGIC,
        SVEC_VERSION,
        num_layers,
        hidden_size,
        rank,
        SVEC_DTYPE_BF16,
        flags,
        ffn_mask,
        attn_mask,
        name_padded,
        0,
        0,
        0,
        0,
    )
    crc = zlib.crc32(hdr_zero)
    if ffn_bytes:
        crc = zlib.crc32(ffn_bytes, crc)
    if attn_bytes:
        crc = zlib.crc32(attn_bytes, crc)
    crc &= 0xFFFFFFFF

    hdr = SVEC_HEADER_STRUCT.pack(
        SVEC_MAGIC,
        SVEC_VERSION,
        num_layers,
        hidden_size,
        rank,
        SVEC_DTYPE_BF16,
        flags,
        ffn_mask,
        attn_mask,
        name_padded,
        crc,
        0,
        0,
        0,
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        f.write(hdr)
        f.write(ffn_bytes)
        f.write(attn_bytes)

    return {
        "path": str(out_p),
        "name": name_bytes.decode("utf-8"),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "rank": rank,
        "ffn_layers": ffn_sorted,
        "attn_layers": attn_sorted,
        "crc32": crc,
        "bytes": len(hdr) + len(ffn_bytes) + len(attn_bytes),
    }


def load_svec_file(path: str | Path, ortho_tol: float = 2e-2) -> dict[str, Any]:
    """Read and strictly verify an `SVEC0001` binary file (header, masks, CRC32, finiteness, orthonormality)."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < SVEC_HEADER_STRUCT.size:
        raise ValueError(f"{p}: truncated ({len(raw)} < 128 bytes)")

    (
        magic,
        version,
        num_layers,
        hidden_size,
        rank,
        dtype,
        flags,
        ffn_mask,
        attn_mask,
        name_raw,
        crc_stored,
        r0,
        r1,
        r2,
    ) = SVEC_HEADER_STRUCT.unpack_from(raw, 0)

    if magic != SVEC_MAGIC:
        raise ValueError(f"{p}: bad magic {magic!r}")
    if version != SVEC_VERSION:
        raise ValueError(f"{p}: bad version {version}")
    if num_layers == 0 or num_layers > SVEC_MAX_LAYERS:
        raise ValueError(f"{p}: bad num_layers {num_layers}")
    if hidden_size == 0 or (hidden_size % 8) != 0:
        raise ValueError(f"{p}: bad hidden_size {hidden_size}")
    if rank < 1 or rank > SVEC_MAX_RANK:
        raise ValueError(f"{p}: bad rank {rank}")
    if dtype != SVEC_DTYPE_BF16:
        raise ValueError(f"{p}: bad dtype {dtype}")
    if (r0, r1, r2) != (0, 0, 0):
        raise ValueError(f"{p}: non-zero reserved header fields")

    allowed = (1 << num_layers) - 1 if num_layers < 64 else (1 << 64) - 1
    if (ffn_mask & ~allowed) != 0 or (attn_mask & ~allowed) != 0:
        raise ValueError(f"{p}: layer mask has bits outside [0, {num_layers})")

    ffn_layers = mask_to_layers(ffn_mask)
    attn_layers = mask_to_layers(attn_mask)
    if bool(flags & SVEC_FLAG_HAS_FFN) != bool(ffn_layers):
        raise ValueError(f"{p}: SVEC_FLAG_HAS_FFN disagrees with ffn_layer_mask")
    if bool(flags & SVEC_FLAG_HAS_ATTN) != bool(attn_layers):
        raise ValueError(f"{p}: SVEC_FLAG_HAS_ATTN disagrees with attn_layer_mask")

    ffn_elems = len(ffn_layers) * rank * hidden_size
    attn_elems = len(attn_layers) * rank * hidden_size
    expected_bytes = 128 + (ffn_elems + attn_elems) * 2
    if len(raw) != expected_bytes:
        raise ValueError(f"{p}: size mismatch {len(raw)} != {expected_bytes}")

    hdr_zero = bytearray(raw[:128])
    struct.pack_into("<I", hdr_zero, 112, 0)
    crc_calc = zlib.crc32(hdr_zero)
    crc_calc = zlib.crc32(raw[128:], crc_calc) & 0xFFFFFFFF
    if crc_calc != crc_stored:
        raise ValueError(f"{p}: CRC32 mismatch stored=0x{crc_stored:08x} calc=0x{crc_calc:08x}")

    payload_f32 = bf16_bytes_to_f32_array(raw[128:])
    if not np.all(np.isfinite(payload_f32)):
        raise ValueError(f"{p}: non-finite BF16 values found")

    ffn_payload = payload_f32[:ffn_elems].reshape(len(ffn_layers), rank, hidden_size)
    attn_payload = payload_f32[ffn_elems:].reshape(len(attn_layers), rank, hidden_size)

    max_ortho_err = 0.0
    if flags & SVEC_FLAG_ORTHONORMALIZED:
        for blk_arr in (ffn_payload, attn_payload):
            for idx in range(blk_arr.shape[0]):
                blk = blk_arr[idx].astype(np.float64)
                gram = blk @ blk.T
                err = float(np.max(np.abs(gram - np.eye(rank))))
                if err > max_ortho_err:
                    max_ortho_err = err
        if max_ortho_err > ortho_tol:
            raise ValueError(f"{p}: orthonormality check failed (max |G - I| = {max_ortho_err:.4e} > {ortho_tol})")

    name = name_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    return {
        "path": str(p),
        "name": name,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "rank": rank,
        "flags": flags,
        "ffn_layer_mask": ffn_mask,
        "attn_layer_mask": attn_mask,
        "ffn_layers": ffn_layers,
        "attn_layers": attn_layers,
        "orthonormalized": bool(flags & SVEC_FLAG_ORTHONORMALIZED),
        "max_ortho_err": max_ortho_err,
        "crc32": crc_stored,
        "bytes": len(raw),
        "ffn_payload": ffn_payload,
        "attn_payload": attn_payload,
    }


def verify_svec_file(path: str | Path, ortho_tol: float = 2e-2) -> dict[str, Any]:
    """Validate an `.svec` binary file and return metadata summary (without payloads)."""
    loaded = load_svec_file(path, ortho_tol=ortho_tol)
    return {k: v for k, v in loaded.items() if k not in ("ffn_payload", "attn_payload")}


# ============================================================================
# Four Representation-Engineering Synthesis Algorithms
# ============================================================================

def _orient_rows_to_ref(rows: np.ndarray, ref: np.ndarray) -> np.ndarray:
    out = rows.copy()
    for r in range(out.shape[0]):
        if float(np.dot(out[r], ref)) < 0.0:
            out[r] = -out[r]
    return out


def _ensure_full_rank_rows(
    rows: list[np.ndarray],
    rank: int,
    fallback_seed: np.ndarray,
    eps: float = 1e-10,
) -> np.ndarray:
    """Ensure exactly `rank` linearly independent directions before Gram-Schmidt."""
    H = fallback_seed.shape[0]
    basis: list[np.ndarray] = []

    def try_add(vec: np.ndarray) -> bool:
        v = np.asarray(vec, dtype=np.float64).copy()
        for q in basis:
            v -= float(np.dot(q, v)) * q
        nrm = float(np.linalg.norm(v))
        if nrm > eps:
            basis.append(v / nrm)
            return True
        return False

    for cand in rows:
        if len(basis) >= rank:
            break
        try_add(cand)

    if len(basis) < rank:
        try_add(fallback_seed)

    # Deterministic canonical coordinate completion only if contrast matrix was strictly rank-deficient
    dim = 0
    while len(basis) < rank and dim < H:
        e = np.zeros(H, dtype=np.float64)
        e[dim] = 1.0
        try_add(e)
        dim += 1

    return np.stack(basis[:rank], axis=0)


def _woodbury_shrinkage_whiten(
    W: np.ndarray,
    vectors: np.ndarray,
    shrinkage: float | None = None,
    eps: float = 1e-8,
) -> tuple[np.ndarray, float]:
    """Apply Sigma_lambda^{-1} to `vectors` ([K, H]) using exact Woodbury identity.

    Sigma_w = (1 / M) * W^T W, where W is [M, H] within-class centered activations.
    Sigma_lambda = (1 - alpha) * Sigma_w + alpha * mu_tr * I_H.
    Runs in O(M^2 * H + M^3), avoiding any H x H inversion when M << H.
    """
    M, H = W.shape
    if M <= 1:
        return vectors.copy(), 1.0

    # Dual Gram matrix G = (1/M) W W^T has identical nonzero eigenvalues to Sigma_w
    G = (W @ W.T) / float(M)
    tr_s = float(np.trace(G))
    mu_tr = tr_s / float(H)
    if mu_tr <= eps:
        return vectors.copy(), 1.0

    if shrinkage is None:
        tr_s2 = float(np.sum(G * G))
        denom = (M + 1.0 - 2.0 / H) * (tr_s2 - (tr_s * tr_s) / float(H))
        if denom <= eps:
            alpha = 1.0
        else:
            num = (1.0 - 2.0 / H) * tr_s2 + tr_s * tr_s
            alpha = float(np.clip(num / denom, 0.05, 0.99))
    else:
        alpha = float(np.clip(shrinkage, 1e-4, 1.0))

    tau = alpha * mu_tr + eps
    if alpha >= 1.0 - 1e-9:
        return vectors / tau, alpha

    # Sigma_lambda = tau * I + U U^T with U = sqrt((1-alpha)/M) * W^T  ([H, M])
    scale = math.sqrt((1.0 - alpha) / float(M))
    U = scale * W.T  # [H, M]
    # Small M x M system: A = I_M + (1/tau) * U^T U = I_M + ((1-alpha)/tau) * G
    A = np.eye(M, dtype=np.float64) + ((1.0 - alpha) / tau) * G

    # vectors is [K, H] -> solve for each row simultaneously: V_T is [H, K]
    V_T = vectors.T
    UtV = U.T @ V_T  # [M, K]
    solved = np.linalg.solve(A, UtV)  # [M, K]
    out_T = (V_T / tau) - (U @ solved) / (tau * tau)
    return out_T.T, alpha


def synthesize_directions(
    pos: np.ndarray,
    neg: np.ndarray,
    *,
    method: str = "whitened_lda",
    rank: int = 1,
    shrinkage: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize per-layer orthonormal [L, rank, H] directions from [N, L, H] contrast activations.

    Supported methods:
      - `diff_means`: rank-1 mean difference (mu_+ - mu_-)
      - `pca_diff`: rank 1..4 centered paired-difference PCA
      - `svd_subspace`: rank 1..4 uncentered paired-difference SVD subspace
      - `whitened_lda`: rank 1..4 OAS shrinkage-whitened Fisher/LDA
    """
    if method not in ("diff_means", "pca_diff", "svd_subspace", "whitened_lda"):
        raise ValueError(f"Unsupported synthesis method '{method}'")
    if rank < 1 or rank > SVEC_MAX_RANK:
        raise ValueError(f"rank={rank} out of supported range [1, {SVEC_MAX_RANK}]")
    if method == "diff_means" and rank != 1:
        raise ValueError("Method 'diff_means' only supports rank=1")

    pos64 = np.asarray(pos, dtype=np.float64)
    neg64 = np.asarray(neg, dtype=np.float64)
    if pos64.ndim != 3 or neg64.ndim != 3:
        raise ValueError(f"Expected 3D [N, L, H] arrays, got pos={pos64.shape}, neg={neg64.shape}")
    if pos64.shape[1:] != neg64.shape[1:]:
        raise ValueError(f"Shape mismatch between pos {pos64.shape} and neg {neg64.shape}")

    L, H = pos64.shape[1], pos64.shape[2]
    N_pair = min(pos64.shape[0], neg64.shape[0])
    paired = pos64.shape[0] == neg64.shape[0]
    dirs = np.zeros((L, rank, H), dtype=np.float64)
    alphas: list[float] = []

    for il in range(L):
        xp = pos64[:, il, :]
        xn = neg64[:, il, :]
        mp = xp.mean(axis=0)
        mn = xn.mean(axis=0)
        delta = mp - mn

        if method == "diff_means":
            blk = _ensure_full_rank_rows([delta], 1, delta)
        elif method == "pca_diff":
            if paired:
                D = xp - xn
            else:
                D = xp[:N_pair] - xn[:N_pair]
            Dc = D - D.mean(axis=0, keepdims=True)
            _u, svals, vt = np.linalg.svd(Dc, full_matrices=False)
            usable = [vt[i] for i in range(min(rank, vt.shape[0])) if svals[i] > 1e-10]
            if not usable:
                usable = [delta]
            cand = _ensure_full_rank_rows(usable, rank, delta)
            blk = _orient_rows_to_ref(cand, delta)
        elif method == "svd_subspace":
            if paired:
                D = xp - xn
            else:
                D = np.vstack([delta[None, :], xp - mn[None, :], mp[None, :] - xn])
            _u, svals, vt = np.linalg.svd(D, full_matrices=False)
            usable = [vt[i] for i in range(min(rank, vt.shape[0])) if svals[i] > 1e-10]
            if not usable:
                usable = [delta]
            cand = _ensure_full_rank_rows(usable, rank, delta)
            blk = _orient_rows_to_ref(cand, delta)
        elif method == "whitened_lda":
            W = np.vstack([xp - mp[None, :], xn - mn[None, :]])
            if rank == 1:
                raw_vecs = delta[None, :]
            else:
                if paired:
                    D = xp - xn
                else:
                    D = np.vstack([delta[None, :], xp - mn[None, :], mp[None, :] - xn])
                _u, svals, vt = np.linalg.svd(D, full_matrices=False)
                # Anchor row 0 on delta, supplement with top SVD contrast modes
                cand_list = [delta] + [vt[i] for i in range(min(rank, vt.shape[0])) if svals[i] > 1e-10]
                raw_vecs = _ensure_full_rank_rows(cand_list, rank, delta)
            whitened, alpha = _woodbury_shrinkage_whiten(W, raw_vecs, shrinkage=shrinkage)
            alphas.append(alpha)
            cand = _ensure_full_rank_rows(list(whitened), rank, delta)
            blk = _orient_rows_to_ref(cand, delta)
        else:
            raise AssertionError(method)

        dirs[il] = gram_schmidt_orthonormalize(blk)

    diag: dict[str, Any] = {
        "method": method,
        "rank": rank,
        "num_layers": L,
        "hidden_size": H,
        "num_pos": int(pos64.shape[0]),
        "num_neg": int(neg64.shape[0]),
    }
    if alphas:
        diag["mean_shrinkage_alpha"] = round(float(np.mean(alphas)), 4)
    return dirs, diag


# ============================================================================
# Per-Layer Fisher SNR Report & Automatic Layer-Mask Proposals
# ============================================================================

def compute_layer_snr_report(cache: dict[str, Any], hook: str = "ffn") -> dict[str, Any]:
    """Compute per-layer Fisher separation SNR report for `ffn` or `attn` activations."""
    if hook not in ("ffn", "attn"):
        raise ValueError(f"hook must be 'ffn' or 'attn', got '{hook}'")
    pos = np.asarray(cache[f"pos_{hook}"], dtype=np.float64)
    neg = np.asarray(cache[f"neg_{hook}"], dtype=np.float64)
    L, H = pos.shape[1], pos.shape[2]
    eps = 1e-8

    rows: list[dict[str, Any]] = []
    prev_u: np.ndarray | None = None
    snr_iso = np.zeros(L, dtype=np.float64)
    snr_dir = np.zeros(L, dtype=np.float64)

    for il in range(L):
        xp = pos[:, il, :]
        xn = neg[:, il, :]
        mp = xp.mean(axis=0)
        mn = xn.mean(axis=0)
        diff = mp - mn
        diff_norm = float(np.linalg.norm(diff))
        vp = float(np.mean(np.sum((xp - mp) ** 2, axis=1))) / max(1, H)
        vn = float(np.mean(np.sum((xn - mn) ** 2, axis=1))) / max(1, H)
        within_rms = math.sqrt(max(0.0, 0.5 * (vp + vn)))
        iso = (diff_norm * diff_norm) / (vp + vn + eps)

        if diff_norm > eps:
            u = diff / diff_norm
            if xp.shape[0] >= 2 and xn.shape[0] >= 2:
                # Leave-one-out directional Fisher SNR avoids H >> N projection overfitting
                np_cnt = float(xp.shape[0])
                nn_cnt = float(xn.shape[0])
                loo_mp = (np_cnt * mp[None, :] - xp) / (np_cnt - 1.0)
                loo_mn = (nn_cnt * mn[None, :] - xn) / (nn_cnt - 1.0)
                dp = loo_mp - mn[None, :]
                dn = mp[None, :] - loo_mn
                up = dp / (np.linalg.norm(dp, axis=1, keepdims=True) + eps)
                un = dn / (np.linalg.norm(dn, axis=1, keepdims=True) + eps)
                pp = np.sum(xp * up, axis=1)
                pn = np.sum(xn * un, axis=1)
            else:
                pp = xp @ u
                pn = xn @ u
            gap = max(0.0, float(pp.mean() - pn.mean()))
            d_snr = float((gap * gap) / (np.var(pp) + np.var(pn) + eps))
            cos_prev = float(np.dot(u, prev_u)) if prev_u is not None else 0.0
            prev_u = u
        else:
            d_snr = 0.0
            cos_prev = 0.0
            prev_u = None

        snr_iso[il] = iso
        snr_dir[il] = d_snr
        rows.append(
            {
                "layer": il,
                "mean_diff_norm": round(diff_norm, 5),
                "within_rms": round(within_rms, 5),
                "fisher_snr": round(iso, 5),
                "directional_snr": round(d_snr, 5),
                "cosine_to_prev": round(cos_prev, 4),
            }
        )

    ranked_layers = np.argsort(snr_dir)[::-1].tolist()
    proposals = propose_layer_masks(snr_dir, L)
    return {
        "hook": hook,
        "num_layers": L,
        "hidden_size": H,
        "layers": rows,
        "ranked_by_directional_snr": ranked_layers,
        "proposed_masks": proposals,
    }


def propose_layer_masks(snr_scores: np.ndarray, num_layers: int) -> dict[str, list[int]]:
    """Propose candidate sparse top-K and contiguous mid-layer masks from per-layer SNR."""
    scores = np.asarray(snr_scores, dtype=np.float64)
    if scores.shape[0] != num_layers:
        raise ValueError(f"snr_scores length {scores.shape[0]} != num_layers {num_layers}")

    order = np.argsort(scores)[::-1].tolist()
    masks: dict[str, list[int]] = {}

    for k in (4, 8, 12, 16):
        if k <= num_layers:
            masks[f"top{k}"] = sorted(order[:k])

    # Canonical contiguous mid-layer windows (for 40-layer Qwen4: L08..23, L12..27, L16..31, L20..35)
    for frac_lo, frac_hi in ((0.2, 0.6), (0.3, 0.7), (0.4, 0.8), (0.5, 0.9)):
        lo = int(round(frac_lo * num_layers))
        hi = int(round(frac_hi * num_layers))
        if hi > lo:
            masks[f"{lo}:{hi}"] = list(range(lo, hi))

    # Best SNR-maximizing contiguous windows of width 8, 12, 16
    for w in (8, 12, 16):
        if w <= num_layers:
            best_s = -1.0
            best_lo = 0
            for lo in range(0, num_layers - w + 1):
                s = float(scores[lo : lo + w].sum())
                if s > best_s:
                    best_s = s
                    best_lo = lo
            masks[f"best_win{w}"] = list(range(best_lo, best_lo + w))

    masks["all"] = list(range(num_layers))
    return masks


def resolve_layer_spec(
    layer_spec: str,
    num_layers: int,
    snr_scores: np.ndarray | None = None,
) -> list[int]:
    """Resolve a layer specification ('all', '12:28', '10,14,18', 'top12', 'best_win12') to sorted layer indices."""
    s = layer_spec.strip().lower()
    if not s or s == "all":
        return list(range(num_layers))

    if s.startswith("top") and s[3:].isdigit():
        k = min(num_layers, max(1, int(s[3:])))
        if snr_scores is None:
            # Default to mid-band if no SNR scores supplied
            lo = max(0, (num_layers - k) // 2)
            return list(range(lo, lo + k))
        order = np.argsort(np.asarray(snr_scores, dtype=np.float64))[::-1].tolist()
        return sorted(order[:k])

    if s.startswith("best_win") and s[8:].isdigit():
        w = min(num_layers, max(1, int(s[8:])))
        if snr_scores is None:
            lo = max(0, (num_layers - w) // 2)
            return list(range(lo, lo + w))
        scores = np.asarray(snr_scores, dtype=np.float64)
        best_lo = max(range(0, num_layers - w + 1), key=lambda lo: float(scores[lo : lo + w].sum()))
        return list(range(best_lo, best_lo + w))

    layers: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            lo_s, hi_s = part.split(":", 1)
            lo = int(lo_s) if lo_s.strip() else 0
            hi = int(hi_s) if hi_s.strip() else num_layers
            if lo < 0 or hi > num_layers or lo >= hi:
                raise ValueError(f"Invalid layer range '{part}' for num_layers={num_layers}")
            layers.update(range(lo, hi))
        else:
            idx = int(part)
            if idx < 0 or idx >= num_layers:
                raise ValueError(f"Layer index {idx} out of [0, {num_layers})")
            layers.add(idx)
    if not layers:
        raise ValueError(f"Layer spec '{layer_spec}' resolved to empty set")
    return sorted(layers)


def synthesize_and_pack_candidate(
    cache: dict[str, Any],
    out_path: str | Path,
    *,
    name: str,
    method: str = "whitened_lda",
    hook: str = "ffn",
    rank: int = 1,
    layers: str | list[int] = "12:28",
    attn_layers: str | list[int] | None = None,
    shrinkage: float | None = None,
    orthonormalize: bool = True,
    delegate_pack_svec: bool = True,
) -> dict[str, Any]:
    """End-to-end synthesize + Gram-Schmidt + pack + verify one `.svec` candidate."""
    if hook not in ("ffn", "attn", "both"):
        raise ValueError(f"hook must be 'ffn', 'attn', or 'both', got '{hook}'")

    ref_arr = cache["pos_ffn"] if "pos_ffn" in cache else cache["pos_attn"]
    num_layers, hidden_size = int(ref_arr.shape[1]), int(ref_arr.shape[2])

    ffn_dirs: np.ndarray | None = None
    attn_dirs: np.ndarray | None = None
    ffn_sel: list[int] = []
    attn_sel: list[int] = []
    diag: dict[str, Any] = {}

    if hook in ("ffn", "both"):
        ffn_dirs, d_ffn = synthesize_directions(
            cache["pos_ffn"], cache["neg_ffn"], method=method, rank=rank, shrinkage=shrinkage
        )
        diag["ffn"] = d_ffn
        snr_f = cache.get("fisher_dir_ffn")
        if snr_f is None:
            snr_f = np.array([r["directional_snr"] for r in compute_layer_snr_report(cache, "ffn")["layers"]])
        ffn_sel = (
            sorted(set(layers))
            if isinstance(layers, list)
            else resolve_layer_spec(layers, num_layers, snr_scores=snr_f)
        )

    if hook in ("attn", "both"):
        attn_dirs, d_attn = synthesize_directions(
            cache["pos_attn"], cache["neg_attn"], method=method, rank=rank, shrinkage=shrinkage
        )
        diag["attn"] = d_attn
        snr_a = cache.get("fisher_dir_attn")
        if snr_a is None:
            snr_a = np.array([r["directional_snr"] for r in compute_layer_snr_report(cache, "attn")["layers"]])
        a_spec = attn_layers if attn_layers is not None else layers
        attn_sel = (
            sorted(set(a_spec))
            if isinstance(a_spec, list)
            else resolve_layer_spec(a_spec, num_layers, snr_scores=snr_a)
        )

    info = pack_svec_from_arrays(
        out_path,
        ffn_dirs=ffn_dirs,
        attn_dirs=attn_dirs,
        ffn_layers=ffn_sel,
        attn_layers=attn_sel,
        num_layers=num_layers,
        hidden_size=hidden_size,
        rank=rank,
        name=name,
        orthonormalize=orthonormalize,
        delegate_pack_svec=delegate_pack_svec,
    )
    ver = verify_svec_file(out_path)
    info["max_ortho_err"] = ver["max_ortho_err"]
    info["diagnostics"] = diag
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthesize and pack Sparkles .svec candidates from cached activations")
    ap.add_argument("--cache", help="Activation cache (.npz or .pt) produced by extract.py")
    ap.add_argument("-o", "--output", help="Output .svec file path")
    ap.add_argument(
        "--method",
        choices=("diff_means", "pca_diff", "svd_subspace", "whitened_lda"),
        default="whitened_lda",
        help="Direction synthesis algorithm (default: whitened_lda)",
    )
    ap.add_argument("--hook", choices=("ffn", "attn", "both"), default="ffn", help="Target hook point(s)")
    ap.add_argument("--rank", type=int, default=1, help="Subspace rank 1..4 (default: 1)")
    ap.add_argument("--layers", default="top12", help="Layer mask spec: 'all', '12:28', 'top12', 'best_win12', or CSV")
    ap.add_argument("--attn-layers", default=None, help="Optional separate layer spec for attention hook")
    ap.add_argument("--shrinkage", type=float, default=None, help="Override OAS shrinkage alpha for whitened_lda")
    ap.add_argument("--name", default=None, help="Human-readable steering vector name (max 63 UTF-8 bytes)")
    ap.add_argument("--snr-report", action="store_true", help="Print per-layer Fisher SNR table and proposed masks")
    ap.add_argument("--verify", help="Verify an existing .svec file and print JSON metadata")
    args = ap.parse_args(argv)

    if args.verify:
        print(json.dumps(verify_svec_file(args.verify), indent=2))
        return 0

    if not args.cache:
        ap.error("--cache is required unless --verify is provided")

    cache = load_activation_cache(args.cache)

    if args.snr_report:
        hooks_to_show = ("ffn", "attn") if args.hook == "both" else (args.hook,)
        for hk in hooks_to_show:
            rep = compute_layer_snr_report(cache, hk)
            print(f"=== Per-Layer Fisher SNR Report ({hk}) ===")
            print(f"{'Layer':>5} {'||dMu||':>10} {'WithinRMS':>10} {'IsoSNR':>10} {'DirSNR':>10} {'CosPrev':>8}")
            for row in rep["layers"]:
                print(
                    f"{row['layer']:5d} {row['mean_diff_norm']:10.4f} {row['within_rms']:10.4f} "
                    f"{row['fisher_snr']:10.4f} {row['directional_snr']:10.4f} {row['cosine_to_prev']:8.4f}"
                )
            print("Proposed masks:")
            for mname, mlayers in rep["proposed_masks"].items():
                print(f"  {mname:10s}: {mlayers}")
        if not args.output:
            return 0

    if not args.output:
        ap.error("-o/--output is required (or pass --snr-report / --verify)")

    vec_name = args.name or Path(args.output).stem
    info = synthesize_and_pack_candidate(
        cache,
        args.output,
        name=vec_name,
        method=args.method,
        hook=args.hook,
        rank=args.rank,
        layers=args.layers,
        attn_layers=args.attn_layers,
        shrinkage=args.shrinkage,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
