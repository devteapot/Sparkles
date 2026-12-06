#!/usr/bin/env python3
"""
Q4GB10 v1 Streaming Quantizer & Verifier for Qwen/Qwen4-35B-A3B (NVIDIA GB10, sm_121a).

Pure Python 3 standard library orchestrator + persistent CUDA build/quant_helper RPC worker.
Matches src/q4gb10_format.h and docs/quantization_research.md §4-§6.

Usage:
  python3 tools/quantize_q4gb10.py --recipe c --out models/qwen4_recipe_c.q4gb10
  python3 tools/quantize_q4gb10.py --recipe b --out models/qwen4_recipe_b.q4gb10
  python3 tools/quantize_q4gb10.py --verify models/qwen4_recipe_c.q4gb10 [--verify-crc]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import zlib

# ============================================================================
# Q4GB10 v1 Binary Format Constants (must match src/q4gb10_format.h)
# ============================================================================

Q4GB10_MAGIC = b"Q4GB10\x00\x00"
Q4GB10_VERSION = 1
Q4GB10_HEADER_SIZE = 256
Q4GB10_RECORD_SIZE = 256
Q4GB10_ALIGN = 256

Q4GB10_RECIPE_A = 1
Q4GB10_RECIPE_B = 2
Q4GB10_RECIPE_C = 3
Q4GB10_RECIPE_BF16 = 4
Q4GB10_RECIPE_B_PLUS = 5
Q4GB10_RECIPE_B_PLUS_SAFE = 6

RECIPE_MAP = {
    "a": Q4GB10_RECIPE_A,
    "b": Q4GB10_RECIPE_B,
    "b_plus": Q4GB10_RECIPE_B_PLUS,
    "b_plus_safe": Q4GB10_RECIPE_B_PLUS_SAFE,
    "c": Q4GB10_RECIPE_C,
    "bf16": Q4GB10_RECIPE_BF16,
}
RECIPE_NAMES = {v: k for k, v in RECIPE_MAP.items()}

Q4GB10_DTYPE_BF16 = 1
Q4GB10_DTYPE_NVFP4 = 2
Q4GB10_DTYPE_FP8_ROW = 3
Q4GB10_DTYPE_I64 = 4
Q4GB10_DTYPE_F32 = 5

DTYPE_NAMES = {
    Q4GB10_DTYPE_BF16: "BF16",
    Q4GB10_DTYPE_NVFP4: "NVFP4",
    Q4GB10_DTYPE_FP8_ROW: "FP8_ROW",
    Q4GB10_DTYPE_I64: "I64",
    Q4GB10_DTYPE_F32: "F32",
}

Q4GB10_HFLAG_PLE_EMBEDDED = 1 << 0
Q4GB10_HFLAG_PLE_EXTERNAL = 1 << 1
Q4GB10_HFLAG_HAS_MTP = 1 << 2

Q4GB10_RFLAG_NORM_FOLDED_1P = 1 << 0
Q4GB10_RFLAG_GDN_VHEAD_TILED = 1 << 1
Q4GB10_RFLAG_HAS_DIAG_SCALE = 1 << 2
Q4GB10_RFLAG_HAS_WHT_ROT = 1 << 3
Q4GB10_RFLAG_A_LOG_NEG_EXP = 1 << 4

HEADER_STRUCT = struct.Struct("<8sIIIIQQQ32s32s32sII32s72s")
RECORD_STRUCT = struct.Struct("<96sII4Q4QQQQQQQQQII16s")
assert HEADER_STRUCT.size == Q4GB10_HEADER_SIZE
assert RECORD_STRUCT.size == Q4GB10_RECORD_SIZE

# Audited zero-centered RMSNorm suffixes (verified in refs/ds4/gguf-tools/qwen4_pack.py
# and bench/hf_math_audit.md). Explicitly EXCLUDES linear_attn.norm.weight (plain w)!
NORM_FOLD_SUFFIXES = (
    "hc_norm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "q_layernorm.weight",
    "k_layernorm.weight",
    "ple.norm_key.weight",
    "ple.norm_query.weight",
    "ple.norm_conv.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)

NGRAM_SHARD_MARKER = ".ple.ple_embedding.ngram_embedding.shard_"
PLE_MERGED_NAME = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"

DTYPE_BYTES_SRC = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "I64": 8,
    "I32": 4,
}


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def prod(dims: tuple[int, ...]) -> int:
    p = 1
    for d in dims:
        p *= d
    return p


def needs_norm_fold(name: str) -> bool:
    if name.endswith(".linear_attn.norm.weight"):
        return False
    return name.endswith(NORM_FOLD_SUFFIXES)


def bf16_bytes_to_f32_list(raw: bytes) -> list[float]:
    n = len(raw) // 2
    out = [0.0] * n
    for i, (u16,) in enumerate(struct.iter_unpack("<H", raw)):
        if (u16 & 0x7F80) == 0x7F80:
            raise ValueError(f"Non-finite BF16 value at index {i}: 0x{u16:04x}")
        out[i] = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]
    return out


def f32_list_to_bf16_bytes(vals: list[float]) -> bytes:
    buf = bytearray(len(vals) * 2)
    for i, x in enumerate(vals):
        if not math.isfinite(x):
            raise ValueError(f"Non-finite float value at index {i}: {x}")
        bits = struct.unpack("<I", struct.pack("<f", x))[0]
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFFFFFF
        struct.pack_into("<H", buf, i * 2, (rounded >> 16) & 0xFFFF)
    return bytes(buf)


def f32_list_to_bytes(vals: list[float]) -> bytes:
    for i, x in enumerate(vals):
        if not math.isfinite(x):
            raise ValueError(f"Non-finite F32 value at index {i}: {x}")
    return struct.pack(f"<{len(vals)}f", *vals)


# ============================================================================
# Safetensors Metadata Reader (stdlib only)
# ============================================================================

@dataclasses.dataclass
class SrcTensor:
    name: str
    shard: str
    path: Path
    dtype: str
    shape: tuple[int, ...]
    file_offset: int
    nbytes: int


def load_safetensors_index(src_dir: Path) -> tuple[dict[str, SrcTensor], list[str]]:
    index_path = src_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing {index_path}")
    idx = json.loads(index_path.read_text())
    weight_map: dict[str, str] = idx["weight_map"]
    shards = sorted(set(weight_map.values()))

    tensors: dict[str, SrcTensor] = {}
    for shard in shards:
        shard_path = src_dir / shard
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")
        with shard_path.open("rb") as f:
            hdr_len_raw = f.read(8)
            if len(hdr_len_raw) != 8:
                raise ValueError(f"Truncated header in {shard}")
            hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
            hdr = json.loads(f.read(hdr_len))
            hdr.pop("__metadata__", None)
            data_base = 8 + hdr_len
            for name, info in hdr.items():
                if weight_map.get(name) != shard:
                    raise ValueError(f"Shard mismatch for {name}: index={weight_map.get(name)} actual={shard}")
                b, e = info["data_offsets"]
                dt = info["dtype"]
                sh = tuple(int(x) for x in info["shape"])
                if dt not in DTYPE_BYTES_SRC:
                    raise ValueError(f"Unsupported source dtype {dt} for {name}")
                expected_bytes = prod(sh) * DTYPE_BYTES_SRC[dt]
                if e - b != expected_bytes:
                    raise ValueError(f"Size mismatch for {name}: {e - b} vs {expected_bytes}")
                tensors[name] = SrcTensor(
                    name=name,
                    shard=shard,
                    path=shard_path,
                    dtype=dt,
                    shape=sh,
                    file_offset=data_base + b,
                    nbytes=e - b,
                )
    if set(tensors.keys()) != set(weight_map.keys()):
        missing = sorted(set(weight_map.keys()) - set(tensors.keys()))
        raise ValueError(f"Incomplete checkpoint; missing e.g. {missing[0]}")
    return tensors, shards


# ============================================================================
# Tensor Family Classification & Recipe Policy (docs/quantization_research.md §4.1)
# ============================================================================

def classify_family(name: str, src_dtype: str) -> str:
    if name.startswith("model.visual."):
        return "VISUAL"
    if NGRAM_SHARD_MARKER in name:
        return "PLE_TABLE"
    is_mtp = name.startswith("mtp.")
    prefix = "MTP_" if is_mtp else ""
    if name == "lm_head.weight":
        return "L"
    if name == "model.language_model.embed_tokens.weight":
        return "E"
    if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.gate_proj",
                      ".mlp.experts.up_proj", ".mlp.experts.down_proj")):
        return prefix + "R"
    if ".linear_attn." in name and name.endswith(("in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight")):
        return prefix + "G"
    if ".self_attn." in name and ".indexer." not in name and name.endswith(
            ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight")):
        return prefix + "Q"
    if "hyper_connection" in name and name.endswith(("input_mix_weight_down.weight", "input_mix_weight_up.weight")):
        return prefix + "H"
    if ".mlp.shared_expert." in name and name.endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight")):
        return prefix + "S"
    if is_mtp and name in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
        return "MTP_FC"
    if src_dtype == "I64":
        return "I64"
    return prefix + "C"


def target_dtype_for_family(family: str, name: str, recipe: str) -> int:
    if family == "I64":
        return Q4GB10_DTYPE_I64
    if name.endswith((".linear_attn.A_log", ".linear_attn.dt_bias")) or needs_norm_fold(name):
        return Q4GB10_DTYPE_F32
    if family in ("E", "C", "MTP_C", "PLE_TABLE"):
        return Q4GB10_DTYPE_BF16
    if recipe == "bf16":
        return Q4GB10_DTYPE_BF16
    # MTP uniform policy across recipes A, B, C (quantization_research.md §3.5 & §4.1):
    # NVFP4 experts, FP8 dense linears, BF16 controls.
    if family == "MTP_R":
        return Q4GB10_DTYPE_NVFP4
    if family in ("MTP_Q", "MTP_H", "MTP_S", "MTP_FC"):
        return Q4GB10_DTYPE_FP8_ROW
    # Trunk recipes A, B, C:
    if recipe == "a":
        if family in ("R", "G", "Q", "H", "S", "L"):
            return Q4GB10_DTYPE_NVFP4
    elif recipe == "b":
        if family in ("R", "G", "Q", "S"):
            return Q4GB10_DTYPE_NVFP4
        if family in ("H", "L"):
            return Q4GB10_DTYPE_FP8_ROW
    elif recipe in ("b_plus", "b_plus_safe"):
        # Boundary layers: L0 (input), L1 (PLE injection), L39 (final QSA pre-lm_head)
        is_boundary = any(f".layers.{l}." in name for l in (0, 1, 39))
        if family == "R":
            return Q4GB10_DTYPE_NVFP4
        if family in ("H", "L", "S"):
            # Protect HC, untied lm_head (pruned at decode), and always-active shared experts (+55.5 MB)
            return Q4GB10_DTYPE_FP8_ROW
        if family == "G":
            # Always protect state-writing GDN in_proj_qkv (+221.2 MB) and boundary layers L0/L1
            if is_boundary or name.endswith(".linear_attn.in_proj_qkv.weight"):
                return Q4GB10_DTYPE_FP8_ROW
            if recipe == "b_plus_safe" and name.endswith(".linear_attn.in_proj_z.weight"):
                return Q4GB10_DTYPE_FP8_ROW
            return Q4GB10_DTYPE_NVFP4  # out_proj (and in_proj_z in b_plus)
        if family == "Q":
            # Always protect persistent KV-cache writers k_proj/v_proj (+9.2 MB) and L39
            if is_boundary or name.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight")):
                return Q4GB10_DTYPE_FP8_ROW
            return Q4GB10_DTYPE_NVFP4  # q_proj, o_proj (L3..L35)
    elif recipe == "c":
        if family == "R":
            return Q4GB10_DTYPE_NVFP4
        if family in ("G", "Q", "H", "S", "L"):
            return Q4GB10_DTYPE_FP8_ROW
    raise ValueError(f"Unhandled family={family} name={name} recipe={recipe}")


# ============================================================================
# Record Planning & Deterministic Layout
# ============================================================================

@dataclasses.dataclass
class PlannedRecord:
    name: str
    family: str
    dtype: int
    rank: int
    logical_dims: tuple[int, ...]
    stored_dims: tuple[int, ...]
    flags: int
    src_name: str  # source tensor name (or "PLE_MERGED")
    split_part: str = ""  # "", "gate", "up"
    data_offset: int = 0
    data_length: int = 0
    block_scale_offset: int = 0
    block_scale_length: int = 0
    global_or_row_scale_offset: int = 0
    global_or_row_scale_length: int = 0
    transform_offset: int = 0
    transform_length: int = 0
    crc32: int = 0

    def pack(self) -> bytes:
        name_b = self.name.encode("utf-8")
        if len(name_b) >= 96:
            raise ValueError(f"Record name exceeds 95 bytes: {self.name}")
        name_padded = name_b + b"\x00" * (96 - len(name_b))
        ld = list(self.logical_dims) + [0] * (4 - len(self.logical_dims))
        sd = list(self.stored_dims) + [0] * (4 - len(self.stored_dims))
        return RECORD_STRUCT.pack(
            name_padded,
            self.dtype,
            self.rank,
            ld[0], ld[1], ld[2], ld[3],
            sd[0], sd[1], sd[2], sd[3],
            self.data_offset,
            self.data_length,
            self.block_scale_offset,
            self.block_scale_length,
            self.global_or_row_scale_offset,
            self.global_or_row_scale_length,
            self.transform_offset,
            self.transform_length,
            self.flags,
            self.crc32,
            b"\x00" * 16,
        )


def build_plan(
    src_tensors: dict[str, SrcTensor],
    recipe: str,
    ple_embedded: bool,
    include_mtp: bool,
) -> tuple[list[PlannedRecord], list[SrcTensor], int, int]:
    """
    Returns (records_sorted_by_name, ple_shards_sorted, data_offset, total_file_size).
    """
    records: list[PlannedRecord] = []
    ple_shards: list[SrcTensor] = []

    for src_name, st in sorted(src_tensors.items()):
        fam = classify_family(src_name, st.dtype)
        if fam == "VISUAL":
            continue
        if not include_mtp and src_name.startswith("mtp."):
            continue
        if fam == "PLE_TABLE":
            ple_shards.append(st)
            continue

        if src_name.endswith(".mlp.experts.gate_up_proj"):
            if st.dtype != "BF16" or len(st.shape) != 3 or st.shape[1] % 2 != 0:
                raise ValueError(f"Unexpected gate_up_proj shape/dtype: {src_name} {st.dtype} {st.shape}")
            E, N2, K = st.shape
            N_half = N2 // 2
            base = src_name[:-len("gate_up_proj")]
            dt = target_dtype_for_family(fam, base + "gate_proj", recipe)
            for part_name, split_part in ((base + "gate_proj", "gate"), (base + "up_proj", "up")):
                if dt == Q4GB10_DTYPE_NVFP4:
                    Np = align_up(N_half, 128)
                    Kp = align_up(K, 64)
                    rec = PlannedRecord(
                        name=part_name,
                        family=fam,
                        dtype=dt,
                        rank=3,
                        logical_dims=(E, N_half, K),
                        stored_dims=(E, Np, Kp),
                        flags=0,
                        src_name=src_name,
                        split_part=split_part,
                        data_length=E * Np * (Kp // 2),
                        block_scale_length=E * Np * (Kp // 16),
                        global_or_row_scale_length=E * 4,
                    )
                else:
                    rec = PlannedRecord(
                        name=part_name,
                        family=fam,
                        dtype=Q4GB10_DTYPE_BF16,
                        rank=3,
                        logical_dims=(E, N_half, K),
                        stored_dims=(E, N_half, K),
                        flags=0,
                        src_name=src_name,
                        split_part=split_part,
                        data_length=E * N_half * K * 2,
                    )
                records.append(rec)
            continue

        dt = target_dtype_for_family(fam, src_name, recipe)
        flags = 0
        if needs_norm_fold(src_name):
            flags |= Q4GB10_RFLAG_NORM_FOLDED_1P
        if src_name.endswith(".linear_attn.A_log"):
            flags |= Q4GB10_RFLAG_A_LOG_NEG_EXP

        if dt == Q4GB10_DTYPE_NVFP4:
            if len(st.shape) == 3:
                E, N, K = st.shape
                Np, Kp = align_up(N, 128), align_up(K, 64)
                rec = PlannedRecord(
                    name=src_name, family=fam, dtype=dt, rank=3,
                    logical_dims=(E, N, K), stored_dims=(E, Np, Kp), flags=flags,
                    src_name=src_name,
                    data_length=E * Np * (Kp // 2),
                    block_scale_length=E * Np * (Kp // 16),
                    global_or_row_scale_length=E * 4,
                )
            elif len(st.shape) == 2:
                N, K = st.shape
                Np, Kp = align_up(N, 128), align_up(K, 64)
                rec = PlannedRecord(
                    name=src_name, family=fam, dtype=dt, rank=2,
                    logical_dims=(N, K), stored_dims=(Np, Kp), flags=flags,
                    src_name=src_name,
                    data_length=Np * (Kp // 2),
                    block_scale_length=Np * (Kp // 16),
                    global_or_row_scale_length=4,
                )
            else:
                raise ValueError(f"Unsupported NVFP4 rank for {src_name}: {st.shape}")
        elif dt == Q4GB10_DTYPE_FP8_ROW:
            if len(st.shape) != 2:
                raise ValueError(f"Unsupported FP8_ROW rank for {src_name}: {st.shape}")
            N, K = st.shape
            rec = PlannedRecord(
                name=src_name, family=fam, dtype=dt, rank=2,
                logical_dims=(N, K), stored_dims=(N, K), flags=flags,
                src_name=src_name,
                data_length=N * K,
                global_or_row_scale_length=N * 4,
            )
        elif dt == Q4GB10_DTYPE_F32:
            rec = PlannedRecord(
                name=src_name, family=fam, dtype=dt, rank=len(st.shape),
                logical_dims=st.shape, stored_dims=st.shape, flags=flags,
                src_name=src_name,
                data_length=prod(st.shape) * 4,
            )
        elif dt == Q4GB10_DTYPE_I64:
            rec = PlannedRecord(
                name=src_name, family=fam, dtype=dt, rank=len(st.shape),
                logical_dims=st.shape, stored_dims=st.shape, flags=flags,
                src_name=src_name,
                data_length=prod(st.shape) * 8,
            )
        elif dt == Q4GB10_DTYPE_BF16:
            rec = PlannedRecord(
                name=src_name, family=fam, dtype=dt, rank=len(st.shape),
                logical_dims=st.shape, stored_dims=st.shape, flags=flags,
                src_name=src_name,
                data_length=prod(st.shape) * 2,
            )
        else:
            raise ValueError(f"Unknown dtype {dt}")
        records.append(rec)

    # Sort PLE shards numerically by shard index 0..127
    ple_shards.sort(key=lambda s: int(s.name.split("shard_")[1].split(".")[0]))
    if ple_embedded:
        total_rows = sum(s.shape[0] for s in ple_shards)
        row_dim = ple_shards[0].shape[1]
        records.append(PlannedRecord(
            name=PLE_MERGED_NAME,
            family="PLE_TABLE",
            dtype=Q4GB10_DTYPE_BF16,
            rank=2,
            logical_dims=(total_rows, row_dim),
            stored_dims=(total_rows, row_dim),
            flags=0,
            src_name="PLE_MERGED",
            data_length=total_rows * row_dim * 2,
        ))

    # Deterministic record-name ordering (docs/quantization_research.md §5.1)
    records.sort(key=lambda r: r.name)

    data_offset = align_up(Q4GB10_HEADER_SIZE + len(records) * Q4GB10_RECORD_SIZE, Q4GB10_ALIGN)
    cur = data_offset

    # Region 1: BF16 embedding (+ PLE table if embedded), 256B aligned
    for r in records:
        if r.family in ("E", "PLE_TABLE"):
            cur = align_up(cur, Q4GB10_ALIGN)
            r.data_offset = cur
            cur += r.data_length

    # Region 2: All large matrices (NVFP4 data+block_scale, FP8_ROW data+row_scale,
    # or BF16 large matrices in --recipe bf16), each 256B aligned
    for r in records:
        if r.dtype == Q4GB10_DTYPE_NVFP4:
            cur = align_up(cur, Q4GB10_ALIGN)
            r.data_offset = cur
            cur += r.data_length
            cur = align_up(cur, Q4GB10_ALIGN)
            r.block_scale_offset = cur
            cur += r.block_scale_length
        elif r.dtype == Q4GB10_DTYPE_FP8_ROW:
            cur = align_up(cur, Q4GB10_ALIGN)
            r.data_offset = cur
            cur += r.data_length
            cur = align_up(cur, Q4GB10_ALIGN)
            r.global_or_row_scale_offset = cur
            cur += r.global_or_row_scale_length
        elif r.dtype == Q4GB10_DTYPE_BF16 and r.family not in ("E", "PLE_TABLE", "C", "MTP_C"):
            cur = align_up(cur, Q4GB10_ALIGN)
            r.data_offset = cur
            cur += r.data_length

    # Region 3: Packed BF16 control slab + F32 vectors (16B aligned inside, slab 256B aligned)
    cur = align_up(cur, Q4GB10_ALIGN)
    for r in records:
        if r.family in ("C", "MTP_C"):
            cur = align_up(cur, 16)
            r.data_offset = cur
            cur += r.data_length
    cur = align_up(cur, Q4GB10_ALIGN)

    # Region 4: Packed FP32 NVFP4 global-scale table (dense FP32, region 256B aligned)
    for r in records:
        if r.dtype == Q4GB10_DTYPE_NVFP4:
            r.global_or_row_scale_offset = cur
            cur += r.global_or_row_scale_length
    cur = align_up(cur, Q4GB10_ALIGN)

    # Region 5: I64 PLE hash metadata arrays (16B aligned inside, region 256B aligned)
    for r in records:
        if r.dtype == Q4GB10_DTYPE_I64:
            cur = align_up(cur, 16)
            r.data_offset = cur
            cur += r.data_length
    cur = align_up(cur, Q4GB10_ALIGN)

    return records, ple_shards, data_offset, cur


# ============================================================================
# .h2bin Hessian Index Reader (stdlib only)
# ============================================================================

H2BIN_MAGIC = b"Q4H2BIN\x00"


def load_h2bin_index(path: Path) -> tuple[dict, dict[str, dict]]:
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != H2BIN_MAGIC:
            raise ValueError(f"Bad .h2bin magic in {path}: {magic!r}")
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    tensors = hdr.pop("tensors", {})
    return hdr, tensors


# ============================================================================
# Persistent CUDA Helper RPC Client
# ============================================================================

class QuantHelperClient:
    def __init__(self, helper_path: Path, out_path: Path):
        if not helper_path.is_file():
            raise FileNotFoundError(f"Missing quant_helper binary at {helper_path}")
        self.proc = subprocess.Popen(
            [str(helper_path), "--server", "--out", str(out_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )

    def _rpc(self, line: str) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            rc = self.proc.poll()
            raise RuntimeError(f"quant_helper exited unexpectedly (rc={rc}) on cmd: {line[:80]}")
        data = json.loads(resp)
        if not data.get("ok"):
            raise RuntimeError(f"quant_helper error: {data.get('error')} on cmd: {line[:120]}")
        return data

    def nvfp4(self, src_path: Path, src_off: int, E: int, N: int, K: int,
              q_off: int, sf_off: int, g_off: int, mode: str) -> dict:
        return self._rpc(f"NVFP4 {src_path} {src_off} {E} {N} {K} {q_off} {sf_off} {g_off} {mode}")["stats"]

    def nvfp4_h(self, src_path: Path, src_off: int, E: int, N: int, K: int,
                q_off: int, sf_off: int, g_off: int, mode: str,
                h_path: Path, h_off: int, h_damp: float, h_power: float = 1.0) -> dict:
        return self._rpc(
            f"NVFP4_H {src_path} {src_off} {E} {N} {K} {q_off} {sf_off} {g_off} "
            f"{mode} {h_path} {h_off} {h_damp:.9g} {h_power:.9g}"
        )["stats"]

    def nvfp4_split(self, src_path: Path, src_off: int, E: int, N_half: int, K: int,
                    gq: int, gsf: int, gg: int, uq: int, usf: int, ug: int, mode: str) -> tuple[dict, dict]:
        d = self._rpc(
            f"NVFP4_SPLIT {src_path} {src_off} {E} {N_half} {K} "
            f"{gq} {gsf} {gg} {uq} {usf} {ug} {mode}"
        )
        return d["gate"], d["up"]

    def nvfp4_split_h(self, src_path: Path, src_off: int, E: int, N_half: int, K: int,
                      gq: int, gsf: int, gg: int, uq: int, usf: int, ug: int, mode: str,
                      h_path: Path, h_off: int, h_damp: float, h_power: float = 1.0) -> tuple[dict, dict]:
        d = self._rpc(
            f"NVFP4_SPLIT_H {src_path} {src_off} {E} {N_half} {K} "
            f"{gq} {gsf} {gg} {uq} {usf} {ug} {mode} {h_path} {h_off} {h_damp:.9g} {h_power:.9g}"
        )
        return d["gate"], d["up"]

    def nvfp4_gptq(self, src_path: Path, src_off: int, E: int, N: int, K: int,
                   q_off: int, sf_off: int, g_off: int, mode: str,
                   h_path: Path, h_off: int, h_shared: bool, h_damp: float, g_headroom: float) -> dict:
        return self._rpc(
            f"NVFP4_GPTQ {src_path} {src_off} {E} {N} {K} {q_off} {sf_off} {g_off} "
            f"{mode} {h_path} {h_off} {1 if h_shared else 0} {h_damp:.9g} {g_headroom:.9g}"
        )["stats"]

    def nvfp4_split_gptq(self, src_path: Path, src_off: int, E: int, N_half: int, K: int,
                         gq: int, gsf: int, gg: int, uq: int, usf: int, ug: int, mode: str,
                         h_path: Path, h_off: int, h_damp: float, g_headroom: float) -> tuple[dict, dict]:
        d = self._rpc(
            f"NVFP4_SPLIT_GPTQ {src_path} {src_off} {E} {N_half} {K} "
            f"{gq} {gsf} {gg} {uq} {usf} {ug} {mode} {h_path} {h_off} {h_damp:.9g} {g_headroom:.9g}"
        )
        return d["gate"], d["up"]

    def nvfp4_gptq_adapt(self, src_path: Path, src_off: int, E: int, N: int, K: int,
                         q_off: int, sf_off: int, g_off: int, mode: str,
                         h_path: Path, h_off: int, base_damp: float, g_headroom: float,
                         cd_passes: int, max_err_cap: float, max_snr_drop: float) -> tuple[dict, float]:
        d = self._rpc(
            f"NVFP4_GPTQ_ADAPT {src_path} {src_off} {E} {N} {K} {q_off} {sf_off} {g_off} "
            f"{mode} {h_path} {h_off} {base_damp:.9g} {g_headroom:.9g} {cd_passes} "
            f"{max_err_cap:.9g} {max_snr_drop:.9g}"
        )
        return d["stats"], float(d["chosen_damp"])

    def nvfp4_gptq_eb(self, src_path: Path, src_off: int, E: int, N: int, K: int,
                      q_off: int, sf_off: int, g_off: int, mode: str,
                      h_path: Path, h_off: int, neff_off: int,
                      eb_n0: float, eb_min_n: float, h_damp: float, g_headroom: float,
                      cd_passes: int, max_err_cap: float, max_snr_drop: float,
                      diag_cap: float = 0.0) -> tuple[dict, int]:
        d = self._rpc(
            f"NVFP4_GPTQ_EB {src_path} {src_off} {E} {N} {K} {q_off} {sf_off} {g_off} "
            f"{mode} {h_path} {h_off} {neff_off} {eb_n0:.9g} {eb_min_n:.9g} "
            f"{h_damp:.9g} {g_headroom:.9g} {cd_passes} {max_err_cap:.9g} {max_snr_drop:.9g} {diag_cap:.9g}"
        )
        return d["stats"], int(d.get("mse_fallbacks", 0))

    def nvfp4_split_cd_eb(self, src_path: Path, src_off: int, E: int, N_half: int, K: int,
                          gq: int, gsf: int, gg: int, uq: int, usf: int, ug: int, mode: str,
                          h_path: Path, h_layer_off: int, mu_layer_off: int,
                          gu_diag_off: int, gu_mean_off: int, neff_off: int,
                          eb_n0: float, eb_min_n: float, h_damp: float, g_headroom: float,
                          cd_passes: int, corr_weight: float = 1.0, diag_cap: float = 0.0) -> tuple[dict, dict, int]:
        d = self._rpc(
            f"NVFP4_SPLIT_CD_EB {src_path} {src_off} {E} {N_half} {K} "
            f"{gq} {gsf} {gg} {uq} {usf} {ug} {mode} {h_path} "
            f"{h_layer_off} {mu_layer_off} {gu_diag_off} {gu_mean_off} {neff_off} "
            f"{eb_n0:.9g} {eb_min_n:.9g} {h_damp:.9g} {g_headroom:.9g} {cd_passes} "
            f"{corr_weight:.9g} {diag_cap:.9g}"
        )
        return d["gate"], d["up"], int(d.get("mse_fallbacks", 0))

    def fp8_row(self, src_path: Path, src_off: int, N: int, K: int,
                q_off: int, grow_off: int) -> dict:
        return self._rpc(f"FP8_ROW {src_path} {src_off} {N} {K} {q_off} {grow_off}")["stats"]

    def copy_raw(self, src_path: Path, src_off: int, nbytes: int, dst_off: int, check_bf16: bool) -> int:
        return int(self._rpc(f"COPY_RAW {src_path} {src_off} {nbytes} {dst_off} {1 if check_bf16 else 0}")["crc32"])

    def copy_split_bf16(self, src_path: Path, src_off: int, E: int, N_half: int, K: int,
                        g_off: int, u_off: int) -> tuple[int, int]:
        d = self._rpc(f"COPY_SPLIT_BF16 {src_path} {src_off} {E} {N_half} {K} {g_off} {u_off}")
        return int(d["gate_crc32"]), int(d["up_crc32"])

    def close(self):
        if self.proc.poll() is None:
            try:
                self._rpc("QUIT")
            except Exception:
                pass
            self.proc.wait(timeout=30)


# ============================================================================
# Digests
# ============================================================================

def compute_model_revision_sha256(src_dir: Path) -> bytes:
    h = hashlib.sha256()
    for fn in ("config.json", "model.safetensors.index.json"):
        p = src_dir / fn
        if p.is_file():
            h.update(fn.encode("utf-8"))
            h.update(p.read_bytes())
    return h.digest()


def compute_tokenizer_sha256(src_dir: Path) -> bytes:
    h = hashlib.sha256()
    for fn in ("tiktoken.model", "tokenizer.json", "tokenizer_config.json"):
        p = src_dir / fn
        if p.is_file():
            h.update(fn.encode("utf-8"))
            h.update(p.read_bytes())
    return h.digest()


# ============================================================================
# Conversion Driver
# ============================================================================

def convert_checkpoint(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    src_dir = Path(args.src).resolve()
    out_path = Path(args.out).resolve()
    helper_path = Path(args.helper).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    recipe = args.recipe.lower()
    ple_embedded = bool(args.ple_embedded)
    include_mtp = not bool(args.no_mtp)

    h_diag_path = Path(args.hessian_diag).resolve() if args.hessian_diag else None
    h_full_path = Path(args.hessian_full).resolve() if args.hessian_full else None
    h_diag_meta: dict = {}
    h_diag_idx: dict[str, dict] = {}
    h_full_meta: dict = {}
    h_full_idx: dict[str, dict] = {}
    if h_diag_path is not None:
        h_diag_meta, h_diag_idx = load_h2bin_index(h_diag_path)
    if h_full_path is not None:
        h_full_meta, h_full_idx = load_h2bin_index(h_full_path)

    print(f"[Q4GB10] Source:  {src_dir}", flush=True)
    print(f"[Q4GB10] Output:  {out_path}", flush=True)
    print(f"[Q4GB10] Recipe:  {recipe.upper()} (nvfp4_mode={args.nvfp4_mode}, "
          f"ple={'embedded' if ple_embedded else 'external'}, mtp={include_mtp})", flush=True)
    if h_diag_path is not None:
        print(f"[Q4GB10] H-Diag:  {h_diag_path} ({len(h_diag_idx)} entries, damp={args.hessian_damp}, "
              f"cal_tokens={h_diag_meta.get('total_tokens', '?')})", flush=True)
    if h_full_path is not None:
        print(f"[Q4GB10] H-Full:  {h_full_path} ({len(h_full_idx)} entries, scope={args.gptq_scope}, "
              f"damp={args.gptq_damp}, gu_damp={args.gptq_gu_damp}, down_damp={args.gptq_down_damp}, "
              f"headroom={args.gptq_headroom}, cd={args.gptq_cd_passes}, gu_cd={args.gptq_gu_cd_passes}, "
              f"eb_n0=({args.eb_n0_gu},{args.eb_n0_down}), min_n={args.eb_min_n}, "
              f"adapt_caps=({args.gptq_max_err_cap},{args.gptq_max_snr_drop}))", flush=True)

    def _layer_idx_of(tname: str) -> int | None:
        marker = ".layers."
        pos = tname.find(marker)
        if pos < 0:
            return None
        rest = tname[pos + len(marker):]
        dot = rest.find(".")
        if dot <= 0:
            return None
        try:
            return int(rest[:dot])
        except ValueError:
            return None

    dense_mode = args.dense_nvfp4_mode or args.nvfp4_mode
    chosen_damps: list[tuple[str, float]] = []
    total_eb_fallbacks = 0

    src_tensors, shards = load_safetensors_index(src_dir)
    records, ple_shards, data_offset, file_size = build_plan(
        src_tensors, recipe, ple_embedded, include_mtp
    )
    print(f"[Q4GB10] Planned {len(records)} records, data_offset={data_offset:,d} B, "
          f"exact file_size={file_size:,d} B ({file_size / (1024**3):.3f} GiB / {file_size / 1e9:.3f} GB)",
          flush=True)

    # Pre-create output file at exact zero-filled size (sparse/allocated)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    out_fd = os.open(str(tmp_path), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(out_fd, file_size)

    # Group work by source shard so each safetensors shard is streamed sequentially once!
    rec_by_src: dict[str, list[PlannedRecord]] = defaultdict(list)
    for r in records:
        if r.src_name != "PLE_MERGED":
            rec_by_src[r.src_name].append(r)

    shard_work: dict[str, list[str]] = defaultdict(list)
    for src_name in rec_by_src:
        shard_work[src_tensors[src_name].shard].append(src_name)
    for s in shard_work:
        shard_work[s].sort(key=lambda n: src_tensors[n].file_offset)

    # Stats aggregation per family
    fam_stats: dict[str, dict[str, float]] = defaultdict(lambda: {
        "tensors": 0, "params": 0, "bytes": 0,
        "sum_w2": 0.0, "sum_err2": 0.0, "sum_hw2": 0.0, "sum_herr2": 0.0,
        "max_abs_err": 0.0,
        "zero_count": 0, "max_code_count": 0, "clipped_count": 0,
        "quant_elems": 0, "h_diag_hits": 0, "gptq_hits": 0,
    })

    def record_quant_stats(rec: PlannedRecord, st: dict, used_mode: str = "unweighted"):
        fs = fam_stats[rec.family]
        fs["tensors"] += 1
        fs["params"] += prod(rec.logical_dims)
        fs["bytes"] += rec.data_length + rec.block_scale_length + rec.global_or_row_scale_length
        fs["sum_w2"] += float(st["sum_w2"])
        fs["sum_err2"] += float(st["sum_err2"])
        fs["sum_hw2"] += float(st.get("sum_hw2", 0.0))
        fs["sum_herr2"] += float(st.get("sum_herr2", 0.0))
        fs["max_abs_err"] = max(fs["max_abs_err"], float(st["max_abs_err"]))
        fs["zero_count"] += int(st["zero_count"])
        fs["max_code_count"] += int(st["max_code_count"])
        fs["clipped_count"] += int(st["clipped_count"])
        fs["quant_elems"] += int(st["n_elems"])
        if used_mode == "diag":
            fs["h_diag_hits"] += 1
        elif used_mode == "gptq":
            fs["gptq_hits"] += 1

    def record_plain_stats(rec: PlannedRecord):
        fs = fam_stats[rec.family]
        fs["tensors"] += 1
        fs["params"] += prod(rec.logical_dims)
        fs["bytes"] += rec.data_length

    helper = QuantHelperClient(helper_path, tmp_path)
    processed_records = 0

    try:
        # Process optional embedded PLE shards first if requested
        if ple_embedded:
            ple_rec = next(r for r in records if r.src_name == "PLE_MERGED")
            cur_off = ple_rec.data_offset
            ple_crc = 0
            print(f"[Q4GB10] Embedding {len(ple_shards)} PLE shards ({ple_rec.data_length / 1e9:.2f} GB)...", flush=True)
            for idx_s, pst in enumerate(ple_shards):
                with pst.path.open("rb") as sf:
                    sf.seek(pst.file_offset)
                    rem = pst.nbytes
                    while rem > 0:
                        chunk = sf.read(min(rem, 64 << 20))
                        os.pwrite(out_fd, chunk, cur_off)
                        ple_crc = zlib.crc32(chunk, ple_crc) & 0xFFFFFFFF
                        cur_off += len(chunk)
                        rem -= len(chunk)
            ple_rec.crc32 = ple_crc
            record_plain_stats(ple_rec)
            processed_records += 1

        # Stream through all 33 shards sequentially
        for s_idx, shard in enumerate(shards, 1):
            names = shard_work.get(shard)
            if not names:
                continue
            t_sh = time.monotonic()
            shard_path = src_dir / shard
            with shard_path.open("rb") as sf:
                for src_name in names:
                    st = src_tensors[src_name]
                    recs = rec_by_src[src_name]

                    # Case A: Split gate_up_proj (2 records: gate_proj, up_proj)
                    if len(recs) == 2:
                        recs.sort(key=lambda r: 0 if r.split_part == "gate" else 1)
                        rg, ru = recs[0], recs[1]
                        E, N_half, K = rg.logical_dims
                        if rg.dtype == Q4GB10_DTYPE_NVFP4:
                            l_idx = _layer_idx_of(src_name)
                            in_moe_range = (l_idx is not None and args.moe_min_layer <= l_idx <= args.moe_max_layer)
                            base_prefix = src_name[:-len("gate_up_proj")]
                            use_gu_eb = (
                                h_full_path is not None
                                and in_moe_range
                                and args.gptq_scope in ("all_eb", "dense_gu_eb")
                                and src_name in h_full_idx
                                and (base_prefix + "mlp_in_mean") in h_full_idx
                                and (base_prefix + "gu_diag_raw") in h_full_idx
                                and (base_prefix + "gu_mean_raw") in h_full_idx
                                and (base_prefix + "expert_neff") in h_full_idx
                            )
                            use_gptq = (
                                not use_gu_eb
                                and h_full_path is not None
                                and in_moe_range
                                and args.gptq_scope in ("all", "dense_gu")
                                and src_name in h_full_idx
                                and h_full_idx[src_name].get("shape") == [K, K]
                            )
                            use_diag = (
                                not use_gu_eb
                                and not use_gptq
                                and h_diag_path is not None
                                and src_name in h_diag_idx
                                and h_diag_idx[src_name].get("shape") == [E, K]
                            )
                            if use_gu_eb:
                                sg, su, fb = helper.nvfp4_split_cd_eb(
                                    st.path, st.file_offset, E, N_half, K,
                                    rg.data_offset, rg.block_scale_offset, rg.global_or_row_scale_offset,
                                    ru.data_offset, ru.block_scale_offset, ru.global_or_row_scale_offset,
                                    args.nvfp4_mode, h_full_path,
                                    int(h_full_idx[src_name]["offset"]),
                                    int(h_full_idx[base_prefix + "mlp_in_mean"]["offset"]),
                                    int(h_full_idx[base_prefix + "gu_diag_raw"]["offset"]),
                                    int(h_full_idx[base_prefix + "gu_mean_raw"]["offset"]),
                                    int(h_full_idx[base_prefix + "expert_neff"]["offset"]),
                                    args.eb_n0_gu, args.eb_min_n,
                                    args.gptq_gu_damp if args.gptq_gu_damp is not None else args.gptq_damp,
                                    args.gptq_headroom, args.gptq_gu_cd_passes,
                                    args.eb_gu_corr_weight, args.eb_diag_cap,
                                )
                                total_eb_fallbacks += fb
                                used_m = "gptq"
                            elif use_gptq:
                                sg, su = helper.nvfp4_split_gptq(
                                    st.path, st.file_offset, E, N_half, K,
                                    rg.data_offset, rg.block_scale_offset, rg.global_or_row_scale_offset,
                                    ru.data_offset, ru.block_scale_offset, ru.global_or_row_scale_offset,
                                    args.nvfp4_mode,
                                    h_full_path, int(h_full_idx[src_name]["offset"]),
                                    args.gptq_gu_damp if args.gptq_gu_damp is not None else args.gptq_damp,
                                    args.gptq_headroom,
                                )
                                used_m = "gptq"
                            elif use_diag:
                                sg, su = helper.nvfp4_split_h(
                                    st.path, st.file_offset, E, N_half, K,
                                    rg.data_offset, rg.block_scale_offset, rg.global_or_row_scale_offset,
                                    ru.data_offset, ru.block_scale_offset, ru.global_or_row_scale_offset,
                                    args.nvfp4_mode,
                                    h_diag_path, int(h_diag_idx[src_name]["offset"]),
                                    args.hessian_damp, args.hessian_power,
                                )
                                used_m = "diag"
                            else:
                                sg, su = helper.nvfp4_split(
                                    st.path, st.file_offset, E, N_half, K,
                                    rg.data_offset, rg.block_scale_offset, rg.global_or_row_scale_offset,
                                    ru.data_offset, ru.block_scale_offset, ru.global_or_row_scale_offset,
                                    args.nvfp4_mode,
                                )
                                used_m = "unweighted"
                            rg.crc32 = int(sg["crc32"])
                            ru.crc32 = int(su["crc32"])
                            record_quant_stats(rg, sg, used_m)
                            record_quant_stats(ru, su, used_m)
                        else:
                            gc, uc = helper.copy_split_bf16(
                                st.path, st.file_offset, E, N_half, K,
                                rg.data_offset, ru.data_offset,
                            )
                            rg.crc32 = gc
                            ru.crc32 = uc
                            record_plain_stats(rg)
                            record_plain_stats(ru)
                        processed_records += 2
                        continue

                    # Case B: Single record
                    rec = recs[0]
                    if rec.dtype == Q4GB10_DTYPE_NVFP4:
                        if rec.rank == 3:
                            E, N, K = rec.logical_dims
                        else:
                            E = 1
                            N, K = rec.logical_dims
                        f_entry = h_full_idx.get(rec.name) if h_full_path is not None else None
                        d_entry = h_diag_idx.get(rec.name) if h_diag_path is not None else None
                        l_idx = _layer_idx_of(rec.name)
                        in_moe_range = (l_idx is not None and args.moe_min_layer <= l_idx <= args.moe_max_layer)
                        want_dense_adapt = (
                            f_entry is not None
                            and rec.rank == 2
                            and f_entry.get("shape") == [K, K]
                            and (
                                args.gptq_scope in ("dense_adapt", "dense_eb", "dense_gu_eb", "all_eb")
                                or args.gptq_cd_passes > 0
                                or args.gptq_max_err_cap > 0.0
                                or args.gptq_max_snr_drop > 0.0
                            )
                        )
                        want_down_eb = (
                            f_entry is not None
                            and rec.rank == 3
                            and in_moe_range
                            and f_entry.get("shape") == [E, K, K]
                            and args.gptq_scope in ("dense_eb", "all_eb")
                            and (rec.name[:-len("down_proj")] + "expert_neff") in h_full_idx
                        )
                        want_gptq = (
                            not want_dense_adapt
                            and not want_down_eb
                            and f_entry is not None
                            and (
                                (rec.rank == 2 and args.gptq_scope in ("all", "dense", "dense_gu"))
                                or (rec.rank == 3 and in_moe_range and args.gptq_scope == "all")
                            )
                        )
                        if want_dense_adapt:
                            qst, cdamp = helper.nvfp4_gptq_adapt(
                                st.path, st.file_offset, E, N, K,
                                rec.data_offset, rec.block_scale_offset, rec.global_or_row_scale_offset,
                                dense_mode, h_full_path, int(f_entry["offset"]),
                                args.gptq_damp, args.gptq_headroom, args.gptq_cd_passes,
                                args.gptq_max_err_cap, args.gptq_max_snr_drop,
                            )
                            chosen_damps.append((rec.name, cdamp))
                            used_m = "gptq"
                        elif want_down_eb:
                            neff_key = rec.name[:-len("down_proj")] + "expert_neff"
                            qst, fb = helper.nvfp4_gptq_eb(
                                st.path, st.file_offset, E, N, K,
                                rec.data_offset, rec.block_scale_offset, rec.global_or_row_scale_offset,
                                args.nvfp4_mode, h_full_path, int(f_entry["offset"]),
                                int(h_full_idx[neff_key]["offset"]),
                                args.eb_n0_down, args.eb_min_n, args.gptq_down_damp,
                                args.gptq_headroom, args.gptq_down_cd_passes,
                                args.gptq_down_max_err_cap, args.gptq_down_max_snr_drop,
                                args.eb_diag_cap,
                            )
                            total_eb_fallbacks += fb
                            used_m = "gptq"
                        elif want_gptq:
                            f_shape = f_entry.get("shape")
                            if f_shape == [K, K]:
                                qst = helper.nvfp4_gptq(
                                    st.path, st.file_offset, E, N, K,
                                    rec.data_offset, rec.block_scale_offset, rec.global_or_row_scale_offset,
                                    args.nvfp4_mode, h_full_path, int(f_entry["offset"]),
                                    True, args.gptq_damp, args.gptq_headroom,
                                )
                                used_m = "gptq"
                            elif f_shape == [E, K, K]:
                                qst = helper.nvfp4_gptq(
                                    st.path, st.file_offset, E, N, K,
                                    rec.data_offset, rec.block_scale_offset, rec.global_or_row_scale_offset,
                                    args.nvfp4_mode, h_full_path, int(f_entry["offset"]),
                                    False, args.gptq_down_damp, args.gptq_headroom,
                                )
                                used_m = "gptq"
                            else:
                                raise ValueError(f"Unexpected H_full shape {f_shape} for {rec.name} (E={E}, K={K})")
                        elif d_entry is not None and d_entry.get("shape") in ([K], [E, K]):
                            qst = helper.nvfp4_h(
                                st.path, st.file_offset, E, N, K,
                                rec.data_offset, rec.block_scale_offset, rec.global_or_row_scale_offset,
                                args.nvfp4_mode, h_diag_path, int(d_entry["offset"]),
                                args.hessian_damp, args.hessian_power,
                            )
                            used_m = "diag"
                        else:
                            qst = helper.nvfp4(
                                st.path, st.file_offset, E, N, K,
                                rec.data_offset, rec.block_scale_offset, rec.global_or_row_scale_offset,
                                args.nvfp4_mode,
                            )
                            used_m = "unweighted"
                        rec.crc32 = int(qst["crc32"])
                        record_quant_stats(rec, qst, used_m)
                    elif rec.dtype == Q4GB10_DTYPE_FP8_ROW:
                        N, K = rec.logical_dims
                        qst = helper.fp8_row(
                            st.path, st.file_offset, N, K,
                            rec.data_offset, rec.global_or_row_scale_offset,
                        )
                        rec.crc32 = int(qst["crc32"])
                        record_quant_stats(rec, qst)
                    elif rec.dtype == Q4GB10_DTYPE_F32:
                        # A_log -> -exp(A_log) F32; dt_bias -> F32; folded norms -> (1.0 + w) F32 (bit-exact!)
                        sf.seek(st.file_offset)
                        raw = sf.read(st.nbytes)
                        vals = bf16_bytes_to_f32_list(raw)
                        if rec.flags & Q4GB10_RFLAG_A_LOG_NEG_EXP:
                            vals = [-math.exp(x) for x in vals]
                        elif rec.flags & Q4GB10_RFLAG_NORM_FOLDED_1P:
                            vals = [1.0 + x for x in vals]
                        out_bytes = f32_list_to_bytes(vals)
                        assert len(out_bytes) == rec.data_length
                        os.pwrite(out_fd, out_bytes, rec.data_offset)
                        rec.crc32 = zlib.crc32(out_bytes) & 0xFFFFFFFF
                        record_plain_stats(rec)
                    elif rec.dtype == Q4GB10_DTYPE_BF16 and (rec.flags & Q4GB10_RFLAG_NORM_FOLDED_1P):
                        # Fold 1.0 + w into BF16 (round-to-nearest-even)
                        sf.seek(st.file_offset)
                        raw = sf.read(st.nbytes)
                        vals = [1.0 + x for x in bf16_bytes_to_f32_list(raw)]
                        out_bytes = f32_list_to_bf16_bytes(vals)
                        assert len(out_bytes) == rec.data_length
                        os.pwrite(out_fd, out_bytes, rec.data_offset)
                        rec.crc32 = zlib.crc32(out_bytes) & 0xFFFFFFFF
                        record_plain_stats(rec)
                    elif rec.dtype == Q4GB10_DTYPE_I64:
                        sf.seek(st.file_offset)
                        raw = sf.read(st.nbytes)
                        assert len(raw) == rec.data_length
                        os.pwrite(out_fd, raw, rec.data_offset)
                        rec.crc32 = zlib.crc32(raw) & 0xFFFFFFFF
                        record_plain_stats(rec)
                    elif rec.dtype == Q4GB10_DTYPE_BF16:
                        # Large BF16 tensors (embed_tokens, etc.) use fast C++ copy + finiteness check
                        if rec.data_length >= (4 << 20):
                            rec.crc32 = helper.copy_raw(
                                st.path, st.file_offset, rec.data_length, rec.data_offset, check_bf16=True
                            )
                        else:
                            sf.seek(st.file_offset)
                            raw = sf.read(st.nbytes)
                            # Validate BF16 finite
                            for (u16,) in struct.iter_unpack("<H", raw):
                                if (u16 & 0x7F80) == 0x7F80:
                                    raise ValueError(f"Non-finite BF16 in {rec.name}")
                            os.pwrite(out_fd, raw, rec.data_offset)
                            rec.crc32 = zlib.crc32(raw) & 0xFFFFFFFF
                        record_plain_stats(rec)
                    else:
                        raise ValueError(f"Unhandled record dtype {rec.dtype}")
                    processed_records += 1

            elapsed_sh = time.monotonic() - t_sh
            print(f"  [{s_idx:2d}/{len(shards)}] {shard}: {len(names):3d} src tensors "
                  f"({processed_records}/{len(records)} recs) in {elapsed_sh:.2f}s", flush=True)
    finally:
        helper.close()

    assert processed_records == len(records), f"Expected {len(records)}, wrote {processed_records}"

    # Serialize record table & compute SHA256
    rec_table = b"".join(r.pack() for r in records)
    assert len(rec_table) == len(records) * Q4GB10_RECORD_SIZE
    rec_table_sha256 = hashlib.sha256(rec_table).digest()
    os.pwrite(out_fd, rec_table, Q4GB10_HEADER_SIZE)

    # Serialize header
    hflags = Q4GB10_HFLAG_PLE_EMBEDDED if ple_embedded else Q4GB10_HFLAG_PLE_EXTERNAL
    if include_mtp:
        hflags |= Q4GB10_HFLAG_HAS_MTP
    cal_desc = "weight-only"
    if h_full_path is not None:
        cal_desc = (
            f"gptq({args.gptq_scope},d={args.gptq_damp},gd={args.gptq_gu_damp},dd={args.gptq_down_damp},"
            f"hr={args.gptq_headroom},cd={args.gptq_cd_passes},gcd={args.gptq_gu_cd_passes},"
            f"dcd={args.gptq_down_cd_passes},n0={args.eb_n0_gu}/{args.eb_n0_down},"
            f"cap={args.gptq_max_err_cap}/{args.gptq_max_snr_drop})"
        )
        if h_diag_path is not None:
            cal_desc += f"+hdiag(d={args.hessian_damp})"
    elif h_diag_path is not None:
        cal_desc = f"hdiag(d={args.hessian_damp},tok={h_diag_meta.get('total_tokens', 0)})"
    cal_id = f"q4gb10-v1:recipe={recipe}:nvfp4_mode={args.nvfp4_mode}:{cal_desc}".encode("utf-8")
    header_bytes = HEADER_STRUCT.pack(
        Q4GB10_MAGIC,
        Q4GB10_VERSION,
        Q4GB10_HEADER_SIZE,
        Q4GB10_RECORD_SIZE,
        len(records),
        file_size,
        Q4GB10_HEADER_SIZE,
        data_offset,
        compute_model_revision_sha256(src_dir),
        compute_tokenizer_sha256(src_dir),
        rec_table_sha256,
        RECIPE_MAP[recipe],
        hflags,
        hashlib.sha256(cal_id).digest(),
        b"\x00" * 72,
    )
    os.pwrite(out_fd, header_bytes, 0)
    os.fsync(out_fd)
    os.close(out_fd)

    # Atomic rename to final destination
    tmp_path.replace(out_path)
    wall = time.monotonic() - t0

    # Print comprehensive per-family conversion & SNR report
    print("\n" + "=" * 96)
    print(f"Q4GB10 v1 Conversion Complete: {out_path}")
    print(f"  Recipe={recipe.upper()} | Records={len(records)} | Size={file_size:,d} B "
          f"({file_size / (1024**3):.3f} GiB / {file_size / 1e9:.3f} GB) | Wall={wall:.2f}s")
    print("=" * 96)
    print(f"{'Family':10s} {'Recs':>5s} {'Dtype':>8s} {'Params':>15s} {'Stored MB':>10s} "
          f"{'SNR(dB)':>9s} {'H-SNR':>8s} {'MaxErr':>10s} {'Zero%':>7s} {'Clip%':>7s} {'Cal':>8s}")
    print("-" * 112)

    dtype_by_fam: dict[str, set[str]] = defaultdict(set)
    for r in records:
        dtype_by_fam[r.family].add(DTYPE_NAMES[r.dtype])

    for fam in ("R", "G", "Q", "H", "S", "L", "MTP_R", "MTP_Q", "MTP_H", "MTP_S", "MTP_FC", "E", "C", "MTP_C", "I64", "PLE_TABLE"):
        if fam not in fam_stats:
            continue
        fs = fam_stats[fam]
        dt_str = "/".join(sorted(dtype_by_fam[fam]))
        if fs["quant_elems"] > 0 and fs["sum_err2"] > 0.0:
            snr = 10.0 * math.log10(fs["sum_w2"] / fs["sum_err2"])
            snr_s = f"{snr:9.3f}"
            if fs["sum_hw2"] > 0.0 and fs["sum_herr2"] > 0.0:
                hsnr_s = f"{10.0 * math.log10(fs['sum_hw2'] / fs['sum_herr2']):8.3f}"
            else:
                hsnr_s = "       -"
            me_s = f"{fs['max_abs_err']:10.5f}"
            zf_s = f"{100.0 * fs['zero_count'] / fs['quant_elems']:6.2f}%"
            cf_s = f"{100.0 * fs['clipped_count'] / fs['quant_elems']:6.2f}%"
            cal_s = f"G{int(fs['gptq_hits'])}/H{int(fs['h_diag_hits'])}"
        else:
            snr_s = "    exact"
            hsnr_s = "       -"
            me_s = "         0"
            zf_s = "      -"
            cf_s = "      -"
            cal_s = "       -"
        print(f"{fam:10s} {int(fs['tensors']):5d} {dt_str:>8s} {int(fs['params']):15,d} "
              f"{fs['bytes'] / 1e6:10.2f} {snr_s} {hsnr_s} {me_s} {zf_s} {cf_s} {cal_s:>8s}")
    print("=" * 112, flush=True)
    if chosen_damps:
        d_vals = [d for _, d in chosen_damps]
        bumped = [(n.replace("model.language_model.", ""), d) for n, d in chosen_damps if d > args.gptq_damp * 1.01]
        print(f"[ADAPTIVE DAMP] {len(chosen_damps)} dense matrices: min={min(d_vals):.4g}, "
              f"med={sorted(d_vals)[len(d_vals)//2]:.4g}, max={max(d_vals):.4g}, bumped={len(bumped)}", flush=True)
        for bn, bd in bumped[:12]:
            print(f"  bumped {bn:44s} -> damp={bd:.4g}", flush=True)
    if total_eb_fallbacks > 0:
        print(f"[EB SHRINKAGE] total rare-expert unweighted MSE fallbacks: {total_eb_fallbacks}", flush=True)


# ============================================================================
# Standalone Container & Numerical Integrity Verifier (--verify)
# ============================================================================

def verify_q4gb10(path: Path, verify_crc: bool = False) -> None:
    t0 = time.monotonic()
    actual_size = path.stat().st_size
    with path.open("rb") as f:
        hdr_raw = f.read(Q4GB10_HEADER_SIZE)
        if len(hdr_raw) != Q4GB10_HEADER_SIZE:
            raise ValueError("File smaller than 256-byte header")
        (
            magic, version, hdr_size, rec_size, rec_count, file_size,
            rec_table_off, data_off, model_sha, tok_sha, rec_table_sha,
            recipe_id, hflags, cal_sha, reserved
        ) = HEADER_STRUCT.unpack(hdr_raw)

        assert magic == Q4GB10_MAGIC, f"Bad magic: {magic!r}"
        assert version == Q4GB10_VERSION, f"Bad version: {version}"
        assert hdr_size == Q4GB10_HEADER_SIZE, f"Bad header_size: {hdr_size}"
        assert rec_size == Q4GB10_RECORD_SIZE, f"Bad record_size: {rec_size}"
        assert rec_table_off == Q4GB10_HEADER_SIZE, f"Bad record_table_offset: {rec_table_off}"
        assert file_size == actual_size, f"File size mismatch: header={file_size} actual={actual_size}"
        assert file_size % Q4GB10_ALIGN == 0, f"file_size not 256B aligned: {file_size}"
        assert data_off == align_up(rec_table_off + rec_count * rec_size, Q4GB10_ALIGN)
        assert recipe_id in RECIPE_NAMES, f"Unknown recipe_id: {recipe_id}"
        assert reserved == b"\x00" * 72, "Non-zero reserved bytes in header"

        f.seek(rec_table_off)
        rec_table_raw = f.read(rec_count * rec_size)
        if hashlib.sha256(rec_table_raw).digest() != rec_table_sha:
            raise ValueError("record_table_sha256 MISMATCH!")

        dtype_counts: dict[str, int] = defaultdict(int)
        norm_folded_cnt = 0
        a_log_cnt = 0
        dt_bias_cnt = 0
        vhead_tiled_cnt = 0
        nvfp4_global_checked = 0
        nvfp4_block_scales_checked = 0
        fp8_row_scales_checked = 0
        fp8_codes_checked = 0
        crc_checked = 0

        names_seen: set[str] = set()
        for i in range(rec_count):
            chunk = rec_table_raw[i * rec_size:(i + 1) * rec_size]
            (
                name_b, dtype, rank,
                ld0, ld1, ld2, ld3,
                sd0, sd1, sd2, sd3,
                d_off, d_len,
                bs_off, bs_len,
                gs_off, gs_len,
                tr_off, tr_len,
                rflags, crc32_expected, rres
            ) = RECORD_STRUCT.unpack(chunk)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            assert name not in names_seen, f"Duplicate record: {name}"
            names_seen.add(name)
            assert dtype in DTYPE_NAMES, f"Unknown dtype {dtype} in {name}"
            assert 1 <= rank <= 4, f"Bad rank {rank} in {name}"
            assert rres == b"\x00" * 16, f"Non-zero reserved bytes in {name}"
            assert d_off >= data_off and d_off + d_len <= file_size, f"Data OOB in {name}"
            if bs_len > 0:
                assert bs_off >= data_off and bs_off + bs_len <= file_size, f"Block scale OOB in {name}"
                assert bs_off % Q4GB10_ALIGN == 0, f"Block scale unaligned in {name}"
            if gs_len > 0:
                assert gs_off >= data_off and gs_off + gs_len <= file_size, f"Global/row scale OOB in {name}"

            dtype_counts[DTYPE_NAMES[dtype]] += 1
            if rflags & Q4GB10_RFLAG_NORM_FOLDED_1P:
                norm_folded_cnt += 1
                assert not name.endswith(".linear_attn.norm.weight"), "BUG: linear_attn.norm folded!"
            if rflags & Q4GB10_RFLAG_GDN_VHEAD_TILED:
                vhead_tiled_cnt += 1
            if rflags & Q4GB10_RFLAG_A_LOG_NEG_EXP:
                a_log_cnt += 1
                assert dtype == Q4GB10_DTYPE_F32
            if name.endswith(".linear_attn.dt_bias"):
                dt_bias_cnt += 1
                assert dtype == Q4GB10_DTYPE_F32

            # Verify scales and non-NaN invariants
            if dtype == Q4GB10_DTYPE_NVFP4:
                assert d_off % Q4GB10_ALIGN == 0
                # Check FP32 global scales (finite & > 0)
                f.seek(gs_off)
                gs_raw = f.read(gs_len)
                for (g,) in struct.iter_unpack("<f", gs_raw):
                    if not (math.isfinite(g) and g > 0.0):
                        raise ValueError(f"Invalid NVFP4 global scale {g} in {name}")
                    nvfp4_global_checked += 1
                # Check UE4M3 block scales (every byte must be <= 0x7e, never >= 0x7f)
                f.seek(bs_off)
                rem = bs_len
                while rem > 0:
                    b = f.read(min(rem, 64 << 20))
                    if b and max(b) >= 0x7F:
                        raise ValueError(f"Invalid UE4M3 block scale byte >= 0x7F in {name}")
                    nvfp4_block_scales_checked += len(b)
                    rem -= len(b)

            elif dtype == Q4GB10_DTYPE_FP8_ROW:
                assert d_off % Q4GB10_ALIGN == 0
                assert gs_off % Q4GB10_ALIGN == 0
                # Check FP32 per-row scales (finite & > 0)
                f.seek(gs_off)
                gs_raw = f.read(gs_len)
                for (g,) in struct.iter_unpack("<f", gs_raw):
                    if not (math.isfinite(g) and g > 0.0):
                        raise ValueError(f"Invalid FP8 row scale {g} in {name}")
                    fp8_row_scales_checked += 1
                # Check FP8 data bytes (never 0x7f or 0xff NaN)
                f.seek(d_off)
                rem = d_len
                while rem > 0:
                    b = f.read(min(rem, 64 << 20))
                    if (b"\x7f" in b) or (b"\xff" in b):
                        raise ValueError(f"NaN FP8 code (0x7f/0xff) found in {name}")
                    fp8_codes_checked += len(b)
                    rem -= len(b)

            elif dtype == Q4GB10_DTYPE_F32:
                f.seek(d_off)
                raw = f.read(d_len)
                for (v,) in struct.iter_unpack("<f", raw):
                    if not math.isfinite(v):
                        raise ValueError(f"Non-finite F32 value {v} in {name}")
                    if (rflags & Q4GB10_RFLAG_A_LOG_NEG_EXP) and not (v < 0.0):
                        raise ValueError(f"A_log -exp(A_log) not negative: {v} in {name}")

            # Verify CRC32 over data + block_scale + global_or_row_scale
            if verify_crc:
                crc = 0
                for reg_off, reg_len in ((d_off, d_len), (bs_off, bs_len), (gs_off, gs_len)):
                    if reg_len == 0:
                        continue
                    f.seek(reg_off)
                    rem = reg_len
                    while rem > 0:
                        b = f.read(min(rem, 64 << 20))
                        crc = zlib.crc32(b, crc) & 0xFFFFFFFF
                        rem -= len(b)
                if crc != crc32_expected:
                    raise ValueError(f"CRC32 mismatch on {name}: got 0x{crc:08x}, expected 0x{crc32_expected:08x}")
                crc_checked += 1

        # Sanity check gate_proj / up_proj split
        gate_cnt = sum(1 for n in names_seen if n.endswith(".mlp.experts.gate_proj"))
        up_cnt = sum(1 for n in names_seen if n.endswith(".mlp.experts.up_proj"))
        gu_cnt = sum(1 for n in names_seen if n.endswith(".mlp.experts.gate_up_proj"))
        assert gu_cnt == 0, f"Unsplit gate_up_proj remaining: {gu_cnt}"
        assert gate_cnt == up_cnt and gate_cnt in (40, 41), f"Bad expert split count: gate={gate_cnt} up={up_cnt}"

    dt = time.monotonic() - t0
    print(f"[VERIFY PASS] {path}")
    print(f"  Recipe={RECIPE_NAMES[recipe_id].upper()} | Records={rec_count} | Size={file_size:,d} B ({file_size/1e9:.3f} GB)")
    print(f"  Flags: PLE_EXTERNAL={bool(hflags & Q4GB10_HFLAG_PLE_EXTERNAL)} "
          f"PLE_EMBEDDED={bool(hflags & Q4GB10_HFLAG_PLE_EMBEDDED)} "
          f"HAS_MTP={bool(hflags & Q4GB10_HFLAG_HAS_MTP)}")
    print(f"  Dtypes: {dict(sorted(dtype_counts.items()))}")
    print(f"  Audited transforms: gate/up split={gate_cnt}/{up_cnt}, norm_folded_1p={norm_folded_cnt}, "
          f"A_log_neg_exp={a_log_cnt}, dt_bias_f32={dt_bias_cnt}, gdn_vhead_tiled={vhead_tiled_cnt}")
    print(f"  Scale/NaN audit: nvfp4_globals={nvfp4_global_checked:,d}, nvfp4_block_scales={nvfp4_block_scales_checked:,d}, "
          f"fp8_row_scales={fp8_row_scales_checked:,d}, fp8_codes={fp8_codes_checked:,d} -> ZERO NaNs/Infs!")
    if verify_crc:
        print(f"  Full CRC32 audit: {crc_checked}/{rec_count} records PASSED!")
    print(f"  Verify wall time: {dt:.2f}s", flush=True)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Q4GB10 v1 Quantizer & Verifier for Qwen4-35B-A3B")
    ap.add_argument("--src", default="models/Qwen4-35B-A3B", help="Source HF checkpoint directory")
    ap.add_argument("--out", help="Output .q4gb10 file path")
    ap.add_argument("--recipe", default="c", choices=["c", "b_plus", "b_plus_safe", "b", "a", "bf16"], help="Quantization recipe")
    ap.add_argument("--nvfp4-mode", default="mse", choices=["mse", "exact", "amax6"], help="NVFP4 scale search mode")
    ap.add_argument("--hessian-diag", default=None, help="Path to diagonal activation-Hessian .h2bin file")
    ap.add_argument("--hessian-full", default=None, help="Path to full activation-Hessian .h2bin file (enables Block-16 GPTQ)")
    ap.add_argument("--hessian-damp", type=float, default=0.01, help="Diagonal Hessian damping ratio (added after mean=1 norm)")
    ap.add_argument("--hessian-power", type=float, default=1.0, help="Exponent applied to normalized diagonal Hessian (e.g. 0.5 for sqrt(H))")
    ap.add_argument("--gptq-damp", type=float, default=0.01, help="GPTQ Cholesky damping ratio for dense / layer-shared Hessians")
    ap.add_argument("--gptq-gu-damp", type=float, default=None, help="Optional separate GPTQ damping ratio for MoE gate_up_proj (defaults to --gptq-damp)")
    ap.add_argument("--gptq-down-damp", type=float, default=0.05, help="GPTQ Cholesky damping ratio for per-expert MoE down_proj Hessians")
    ap.add_argument("--gptq-headroom", type=float, default=1.10, help="NVFP4 global scale headroom multiplier for GPTQ weight updates")
    ap.add_argument("--gptq-scope", default="all",
                    choices=["all", "dense", "dense_gu", "dense_adapt", "dense_eb", "dense_gu_eb", "all_eb"],
                    help="Which NVFP4 tensors use full-Hessian GPTQ/CD when --hessian-full is supplied")
    ap.add_argument("--dense-nvfp4-mode", default=None, choices=["mse", "exact", "amax6"],
                    help="Optional NVFP4 scale search mode override for dense 2D tensors")
    ap.add_argument("--gptq-cd-passes", type=int, default=0,
                    help="Post-GPTQ Block-16 Coordinate Descent refinement passes for dense 2D tensors")
    ap.add_argument("--gptq-gu-cd-passes", type=int, default=2,
                    help="Block-16 Coordinate Descent passes for EB-shrunk MoE gate_up_proj")
    ap.add_argument("--gptq-down-cd-passes", type=int, default=0,
                    help="Post-GPTQ Block-16 Coordinate Descent passes for EB-shrunk MoE down_proj")
    ap.add_argument("--gptq-max-err-cap", type=float, default=0.0,
                    help="Adaptive dense GPTQ max_abs_err cap (0 = disabled)")
    ap.add_argument("--gptq-max-snr-drop", type=float, default=0.0,
                    help="Adaptive dense GPTQ max weight-SNR drop in dB vs unweighted MSE (0 = disabled)")
    ap.add_argument("--gptq-down-max-err-cap", type=float, default=0.0,
                    help="Adaptive down_proj EB-GPTQ max_abs_err cap (0 = disabled)")
    ap.add_argument("--gptq-down-max-snr-drop", type=float, default=0.0,
                    help="Adaptive down_proj EB-GPTQ max weight-SNR drop in dB (0 = disabled)")
    ap.add_argument("--eb-n0-down", type=float, default=512.0,
                    help="Empirical-Bayes shrinkage prior N_0 (Kish N_eff) for MoE down_proj")
    ap.add_argument("--eb-n0-gu", type=float, default=512.0,
                    help="Empirical-Bayes shrinkage prior N_0 (Kish N_eff) for MoE gate_up_proj")
    ap.add_argument("--eb-min-n", type=float, default=16.0,
                    help="Minimum Kish N_eff below which experts fall back to unweighted MSE")
    ap.add_argument("--eb-gu-corr-weight", type=float, default=1.0,
                    help="Weight on layer-global off-diagonal correlation C_layer in gate_up EB-CD (0.0 = pure per-expert mean+diag)")
    ap.add_argument("--eb-diag-cap", type=float, default=0.0,
                    help="PSD congruence winsorization cap on normalized diagonal Hessian entries (e.g. 16.0; 0 = disabled)")
    ap.add_argument("--moe-min-layer", type=int, default=0,
                    help="Minimum MoE layer index (0..39) to calibrate with GPTQ/EB")
    ap.add_argument("--moe-max-layer", type=int, default=39,
                    help="Maximum MoE layer index (0..39) to calibrate with GPTQ/EB")
    ple_grp = ap.add_mutually_exclusive_group()
    ple_grp.add_argument("--ple-external", action="store_true", default=True,
                         help="Keep 40.96 GB PLE ngram table external in HF safetensors shards (default)")
    ple_grp.add_argument("--ple-embedded", action="store_true", default=False,
                         help="Embed 40.96 GB PLE ngram table into .q4gb10 file")
    ap.add_argument("--no-mtp", action="store_true", default=False, help="Omit MTP layer tensors")
    ap.add_argument("--helper", default=str(repo_root / "build" / "quant_helper"), help="Path to build/quant_helper")
    ap.add_argument("--verify", help="Verify an existing .q4gb10 file instead of converting")
    ap.add_argument("--verify-crc", action="store_true", default=False, help="Verify CRC32 on every record in --verify")
    args = ap.parse_args()

    if args.verify:
        verify_q4gb10(Path(args.verify), verify_crc=args.verify_crc)
        return 0
    if not args.out:
        ap.error("--out is required unless --verify is specified")
    convert_checkpoint(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
