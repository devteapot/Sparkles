#!/usr/bin/env python3
"""
Sparkles-Native .svec Activation Steering Vector Packer & Validator.

Zero external dependencies (pure Python 3 stdlib; handles .npy v1/v2/v3,
.safetensors F32/F64/F16/BF16, and raw flat float32 files).

Converts [num_layers, hidden_size] or [num_layers, rank, hidden_size] arrays
into a compact, Gram-Schmidt orthonormalized, CRC32-verified BF16 .svec binary.

Examples:
  python3 tools/pack_svec.py input.npy -o concise.svec --layers 12:28 --hook ffn --name concise
  python3 tools/pack_svec.py --verify concise.svec
  python3 tools/pack_svec.py --self-test
"""

import argparse
import array
import ast
import json
import math
import os
import random
import struct
import sys
import tempfile
import zlib
from pathlib import Path

SVEC_MAGIC = b"SVEC0001"
SVEC_VERSION = 1
SVEC_DTYPE_BF16 = 1
SVEC_MAX_RANK = 4
SVEC_MAX_LAYERS = 64
SVEC_HEADER_STRUCT = struct.Struct("<8sIIIIIIQQ64sI3I")
assert SVEC_HEADER_STRUCT.size == 128

SVEC_FLAG_ORTHONORMALIZED = 1 << 0
SVEC_FLAG_HAS_ATTN = 1 << 1
SVEC_FLAG_HAS_FFN = 1 << 2


def f32_list_to_bf16_bytes(vals: list[float]) -> bytes:
    """Round float32 values to BF16 (uint16 little-endian) via IEEE round-to-nearest-even."""
    f_arr = array.array("f", vals)
    if sys.byteorder != "little":
        f_arr.byteswap()
    u32_arr = array.array("I")
    u32_arr.frombytes(f_arr.tobytes())
    out = array.array("H", [0] * len(u32_arr))
    for i, u in enumerate(u32_arr):
        if (u & 0x7FFFFFFF) > 0x7F800000:
            out[i] = ((u >> 16) | 0x0040) & 0xFFFF
        else:
            lsb = (u >> 16) & 1
            out[i] = ((u + 0x7FFF + lsb) >> 16) & 0xFFFF
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def bf16_bytes_to_f32_list(raw: bytes) -> list[float]:
    """Decode little-endian BF16 bytes into exact Python floats."""
    u16_arr = array.array("H")
    u16_arr.frombytes(raw)
    if sys.byteorder != "little":
        u16_arr.byteswap()
    u32_arr = array.array("I", (v << 16 for v in u16_arr))
    if sys.byteorder != "little":
        u32_arr.byteswap()
    f_arr = array.array("f")
    f_arr.frombytes(u32_arr.tobytes())
    return list(f_arr)


def f16_bytes_to_f32_list(raw: bytes) -> list[float]:
    n = len(raw) // 2
    return list(struct.unpack(f"<{n}e", raw))


def f32_bytes_to_f32_list(raw: bytes) -> list[float]:
    f_arr = array.array("f")
    f_arr.frombytes(raw)
    if sys.byteorder != "little":
        f_arr.byteswap()
    return list(f_arr)


def f64_bytes_to_f32_list(raw: bytes) -> list[float]:
    d_arr = array.array("d")
    d_arr.frombytes(raw)
    if sys.byteorder != "little":
        d_arr.byteswap()
    return list(d_arr)


def gram_schmidt_orthonormalize(vecs: list[list[float]], eps: float = 1e-12) -> list[list[float]]:
    """2-pass Modified Gram-Schmidt orthonormalization on [rank][hidden_size] in FP64."""
    R = len(vecs)
    if R == 0:
        raise ValueError("Empty rank list")
    E = len(vecs[0])
    Q: list[list[float]] = []
    for r in range(R):
        v = [float(x) for x in vecs[r]]
        if len(v) != E:
            raise ValueError(f"Inconsistent vector length {len(v)} != {E}")
        if not all(math.isfinite(x) for x in v):
            raise ValueError(f"Non-finite value in direction vector rank {r}")
        for _ in range(2):
            for q in Q:
                proj = sum(a * b for a, b in zip(q, v))
                v = [x - proj * qi for x, qi in zip(v, q)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm < eps:
            raise ValueError(
                f"Direction vector rank {r} is zero or linearly dependent (norm={norm:.3e})"
            )
        inv = 1.0 / norm
        Q.append([x * inv for x in v])
    return Q


def parse_layers_spec(spec: str, num_layers: int) -> list[int]:
    """Parse layer selection: 'all', 'start:end' (half-open), or comma list/ranges."""
    spec = spec.strip().lower()
    if not spec or spec == "all":
        return list(range(num_layers))
    layers: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            lo_s, hi_s = part.split(":", 1)
            lo = int(lo_s) if lo_s.strip() else 0
            hi = int(hi_s) if hi_s.strip() else num_layers
            if lo < 0 or hi > num_layers or lo >= hi:
                raise ValueError(f"Invalid layer slice '{part}' for num_layers={num_layers}")
            layers.update(range(lo, hi))
        else:
            idx = int(part)
            if idx < 0 or idx >= num_layers:
                raise ValueError(f"Layer index {idx} out of range [0, {num_layers})")
            layers.add(idx)
    return sorted(layers)


def layers_to_mask(layers: list[int]) -> int:
    mask = 0
    for il in layers:
        if il < 0 or il >= SVEC_MAX_LAYERS:
            raise ValueError(f"Layer {il} exceeds SVEC_MAX_LAYERS ({SVEC_MAX_LAYERS})")
        mask |= 1 << il
    return mask


def mask_to_layers(mask: int) -> list[int]:
    return [i for i in range(SVEC_MAX_LAYERS) if (mask >> i) & 1]


def load_npy_array(path: str) -> tuple[tuple[int, ...], list[float]]:
    """Pure-Python .npy v1/v2/v3 reader for C-contiguous float32/float64/float16 arrays."""
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: invalid .npy magic {magic!r}")
        major, minor = struct.unpack("<BB", f.read(2))
        if major == 1:
            (hdr_len,) = struct.unpack("<H", f.read(2))
        elif major in (2, 3):
            (hdr_len,) = struct.unpack("<I", f.read(4))
        else:
            raise ValueError(f"{path}: unsupported .npy version {major}.{minor}")
        hdr = ast.literal_eval(f.read(hdr_len).decode("latin1"))
        if hdr.get("fortran_order", False):
            raise ValueError(f"{path}: Fortran-order .npy arrays are not supported")
        shape = tuple(int(x) for x in hdr["shape"])
        descr = str(hdr["descr"])
        raw = f.read()

    if descr in ("<f4", "=f4", "f4"):
        vals = f32_bytes_to_f32_list(raw)
    elif descr in ("<f8", "=f8", "f8"):
        vals = f64_bytes_to_f32_list(raw)
    elif descr in ("<f2", "=f2", "f2"):
        vals = f16_bytes_to_f32_list(raw)
    elif descr == ">f4":
        n = len(raw) // 4
        vals = list(struct.unpack(f">{n}f", raw))
    elif descr == ">f8":
        n = len(raw) // 8
        vals = list(struct.unpack(f">{n}d", raw))
    else:
        raise ValueError(f"{path}: unsupported .npy dtype '{descr}'")

    expected = 1
    for d in shape:
        expected *= d
    if len(vals) != expected:
        raise ValueError(f"{path}: element count {len(vals)} != shape product {expected}")
    return shape, vals


def write_npy_f32(path: str, shape: tuple[int, ...], vals: list[float]) -> None:
    """Pure-Python .npy v1.0 writer for C-contiguous little-endian float32."""
    hdr_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}, }}"
    hdr_bytes = hdr_dict.encode("latin1")
    pad = (16 - ((10 + len(hdr_bytes) + 1) % 16)) % 16
    hdr_bytes = hdr_bytes + b" " * pad + b"\n"
    f_arr = array.array("f", vals)
    if sys.byteorder != "little":
        f_arr.byteswap()
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY")
        f.write(struct.pack("<BBH", 1, 0, len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(f_arr.tobytes())


def load_safetensors_array(
    path: str, tensor_name: str | None = None
) -> tuple[tuple[int, ...], list[float]]:
    """Zero-dependency safetensors reader supporting F32, BF16, F16, F64."""
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr_json = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len

        keys = [k for k in hdr_json.keys() if k != "__metadata__"]
        if not keys:
            raise ValueError(f"No tensors found in {path}")
        if tensor_name is not None:
            if tensor_name not in hdr_json:
                raise ValueError(
                    f"Tensor '{tensor_name}' not found in {path} (available: {keys[:10]})"
                )
            key = tensor_name
        else:
            key = keys[0]

        meta = hdr_json[key]
        dtype = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        start, end = meta["data_offsets"]
        f.seek(data_base + start)
        raw = f.read(end - start)

    if dtype == "F32":
        vals = f32_bytes_to_f32_list(raw)
    elif dtype == "F64":
        vals = f64_bytes_to_f32_list(raw)
    elif dtype == "F16":
        vals = f16_bytes_to_f32_list(raw)
    elif dtype == "BF16":
        vals = bf16_bytes_to_f32_list(raw)
    else:
        raise ValueError(f"Unsupported safetensors dtype '{dtype}' for tensor '{key}'")
    return shape, vals


def load_input_tensor(
    path: str,
    num_layers: int | None,
    hidden_size: int | None,
    rank: int | None,
    tensor_name: str | None = None,
) -> tuple[int, int, int, list[list[list[float]]]]:
    """Load input from .npy, .safetensors, or raw flat f32 as [L][R][E]."""
    lower = path.lower()
    if lower.endswith(".npy"):
        shape, vals = load_npy_array(path)
    elif lower.endswith(".safetensors"):
        shape, vals = load_safetensors_array(path, tensor_name=tensor_name)
    else:
        raw = Path(path).read_bytes()
        if len(raw) % 4 != 0:
            raise ValueError(f"Raw f32 file {path} byte length {len(raw)} not divisible by 4")
        vals = f32_bytes_to_f32_list(raw)
        E = hidden_size if hidden_size is not None else 2048
        L = num_layers if num_layers is not None else 40
        R = rank if rank is not None else 1
        if len(vals) == L * R * E:
            shape = (L, R, E)
        elif len(vals) == L * E and rank is None:
            shape = (L, 1, E)
        else:
            raise ValueError(
                f"Raw f32 file {path} has {len(vals)} floats; expected L*R*E={L*R*E} "
                f"(L={L}, R={R}, E={E})"
            )

    if len(shape) == 2:
        L, E = shape
        R = 1
    elif len(shape) == 3:
        L, R, E = shape
    else:
        raise ValueError(
            f"Expected 2D [num_layers, hidden_size] or 3D [num_layers, rank, hidden_size], got {shape}"
        )

    if num_layers is not None and L != num_layers:
        raise ValueError(f"Input has {L} layers, expected --num-layers {num_layers}")
    if hidden_size is not None and E != hidden_size:
        raise ValueError(f"Input has hidden_size={E}, expected --hidden-size {hidden_size}")
    if rank is not None and R != rank:
        raise ValueError(f"Input has rank={R}, expected --rank {rank}")
    if R < 1 or R > SVEC_MAX_RANK:
        raise ValueError(f"Rank {R} out of supported range [1, {SVEC_MAX_RANK}]")
    if E <= 0 or (E % 8) != 0:
        raise ValueError(f"hidden_size={E} must be a positive multiple of 8")

    nested: list[list[list[float]]] = []
    idx = 0
    for _ in range(L):
        layer_vecs: list[list[float]] = []
        for _ in range(R):
            layer_vecs.append(vals[idx : idx + E])
            idx += E
        nested.append(layer_vecs)
    return L, R, E, nested


def pack_svec(
    out_path: str,
    ffn_tensor: list[list[list[float]]] | None,
    attn_tensor: list[list[list[float]]] | None,
    ffn_layers: list[int],
    attn_layers: list[int],
    num_layers: int,
    hidden_size: int,
    rank: int,
    name: str,
    orthonormalize: bool = True,
) -> dict:
    """Pack FFN/Attn [L][R][E] lists into a validated, CRC32-checked BF16 .svec file."""
    if num_layers <= 0 or num_layers > SVEC_MAX_LAYERS:
        raise ValueError(f"num_layers={num_layers} out of [1, {SVEC_MAX_LAYERS}]")
    if rank < 1 or rank > SVEC_MAX_RANK:
        raise ValueError(f"rank={rank} out of [1, {SVEC_MAX_RANK}]")
    if hidden_size <= 0 or (hidden_size % 8) != 0:
        raise ValueError(f"hidden_size={hidden_size} must be positive multiple of 8")

    ffn_mask = layers_to_mask(ffn_layers) if ffn_tensor is not None else 0
    attn_mask = layers_to_mask(attn_layers) if attn_tensor is not None else 0

    def build_payload(tensor: list[list[list[float]]] | None, layers: list[int]) -> bytes:
        if tensor is None or not layers:
            return b""
        chunks: list[bytes] = []
        for il in layers:
            blk = tensor[il]
            if orthonormalize:
                blk = gram_schmidt_orthonormalize(blk)
            else:
                for row in blk:
                    if not all(math.isfinite(x) for x in row):
                        raise ValueError(f"Non-finite values at layer {il}")
            for row in blk:
                chunks.append(f32_list_to_bf16_bytes(row))
        return b"".join(chunks)

    ffn_bytes = build_payload(ffn_tensor, ffn_layers)
    attn_bytes = build_payload(attn_tensor, attn_layers)

    flags = 0
    if orthonormalize:
        flags |= SVEC_FLAG_ORTHONORMALIZED
    if ffn_mask:
        flags |= SVEC_FLAG_HAS_FFN
    if attn_mask:
        flags |= SVEC_FLAG_HAS_ATTN

    name_bytes = name.encode("utf-8")[:63]
    name_padded = name_bytes + b"\x00" * (64 - len(name_bytes))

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

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(ffn_bytes)
        f.write(attn_bytes)

    return {
        "path": out_path,
        "name": name_bytes.decode("utf-8"),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "rank": rank,
        "ffn_layers": ffn_layers,
        "attn_layers": attn_layers,
        "crc32": crc,
        "bytes": len(hdr) + len(ffn_bytes) + len(attn_bytes),
    }


def verify_svec(path: str, ortho_tol: float = 2e-2) -> dict:
    """Validate an .svec binary file: header, size, CRC32, finiteness, and orthonormality."""
    raw = Path(path).read_bytes()
    if len(raw) < SVEC_HEADER_STRUCT.size:
        raise ValueError(f"{path}: truncated ({len(raw)} < 128 bytes)")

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
        raise ValueError(f"{path}: bad magic {magic!r}")
    if version != SVEC_VERSION:
        raise ValueError(f"{path}: bad version {version}")
    if dtype != SVEC_DTYPE_BF16:
        raise ValueError(f"{path}: bad dtype {dtype}")
    if rank < 1 or rank > SVEC_MAX_RANK:
        raise ValueError(f"{path}: bad rank {rank}")
    if (r0, r1, r2) != (0, 0, 0):
        raise ValueError(f"{path}: non-zero reserved header fields")

    ffn_layers = mask_to_layers(ffn_mask)
    attn_layers = mask_to_layers(attn_mask)
    if bool(flags & SVEC_FLAG_HAS_FFN) != bool(ffn_layers):
        raise ValueError(f"{path}: SVEC_FLAG_HAS_FFN mismatch")
    if bool(flags & SVEC_FLAG_HAS_ATTN) != bool(attn_layers):
        raise ValueError(f"{path}: SVEC_FLAG_HAS_ATTN mismatch")

    ffn_elems = len(ffn_layers) * rank * hidden_size
    attn_elems = len(attn_layers) * rank * hidden_size
    expected_bytes = 128 + (ffn_elems + attn_elems) * 2
    if len(raw) != expected_bytes:
        raise ValueError(f"{path}: size mismatch {len(raw)} != {expected_bytes}")

    hdr_zero = bytearray(raw[:128])
    struct.pack_into("<I", hdr_zero, 112, 0)
    crc_calc = zlib.crc32(hdr_zero)
    crc_calc = zlib.crc32(raw[128:], crc_calc) & 0xFFFFFFFF
    if crc_calc != crc_stored:
        raise ValueError(f"{path}: CRC32 mismatch stored=0x{crc_stored:08x} calc=0x{crc_calc:08x}")

    vals = bf16_bytes_to_f32_list(raw[128:])
    if not all(math.isfinite(x) for x in vals):
        raise ValueError(f"{path}: non-finite BF16 values found")

    max_ortho_err = 0.0
    if flags & SVEC_FLAG_ORTHONORMALIZED:
        total_blocks = len(ffn_layers) + len(attn_layers)
        stride = rank * hidden_size
        for blk_idx in range(total_blocks):
            base = blk_idx * stride
            rows = [vals[base + r * hidden_size : base + (r + 1) * hidden_size] for r in range(rank)]
            for i in range(rank):
                for j in range(i, rank):
                    dot = sum(a * b for a, b in zip(rows[i], rows[j]))
                    target = 1.0 if i == j else 0.0
                    err = abs(dot - target)
                    if err > max_ortho_err:
                        max_ortho_err = err
        if max_ortho_err > ortho_tol:
            raise ValueError(
                f"{path}: orthonormality check failed (max |G - I| = {max_ortho_err:.4e} > {ortho_tol})"
            )

    name = name_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    return {
        "path": path,
        "name": name,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "rank": rank,
        "ffn_layers": ffn_layers,
        "attn_layers": attn_layers,
        "orthonormalized": bool(flags & SVEC_FLAG_ORTHONORMALIZED),
        "max_ortho_err": max_ortho_err,
        "crc32": crc_stored,
        "bytes": len(raw),
    }


def _write_minimal_safetensors(path: str, tensor_name: str, shape: tuple[int, ...], vals: list[float]) -> None:
    f_arr = array.array("f", vals)
    if sys.byteorder != "little":
        f_arr.byteswap()
    data = f_arr.tobytes()
    header = {
        tensor_name: {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [0, len(data)],
        }
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(data)


def run_self_test() -> int:
    print("=== pack_svec.py self-test ===")
    rng = random.Random(12345)
    with tempfile.TemporaryDirectory(prefix="svec_selftest_") as td:
        # 1. Rank-1 .npy round-trip across 40 layers x 2048 -> exact 160 KiB payload + 128 B header
        v1 = [rng.gauss(0.0, 3.5) for _ in range(40 * 2048)]
        npy_p = os.path.join(td, "v1.npy")
        svec1_p = os.path.join(td, "v1.svec")
        write_npy_f32(npy_p, (40, 2048), v1)
        L1, R1, E1, t1 = load_input_tensor(npy_p, 40, 2048, 1)
        info1 = pack_svec(svec1_p, t1, None, list(range(40)), [], L1, E1, R1, "unit_r1", True)
        assert info1["bytes"] == 128 + 40 * 1 * 2048 * 2, f"Unexpected size: {info1['bytes']}"
        ver1 = verify_svec(svec1_p)
        assert ver1["name"] == "unit_r1" and ver1["rank"] == 1 and len(ver1["ffn_layers"]) == 40
        assert ver1["max_ortho_err"] < 5e-3, f"Rank-1 norm err too large: {ver1['max_ortho_err']}"
        print(f"  [1] Rank-1 .npy 40x2048 OK: {ver1['bytes']} bytes, max|G-I|={ver1['max_ortho_err']:.2e}")

        # 2. Rank-4 .safetensors with correlated columns -> Gram-Schmidt orthonormalization + partial layer mask
        v4: list[float] = []
        for _ in range(40):
            base = [rng.gauss(0.0, 1.0) for _ in range(2048)]
            for _r in range(4):
                v4.extend(b + 0.25 * rng.gauss(0.0, 1.0) for b in base)
        st_p = os.path.join(td, "v4.safetensors")
        svec4_p = os.path.join(td, "v4.svec")
        _write_minimal_safetensors(st_p, "dirs", (40, 4, 2048), v4)
        L4, R4, E4, t4 = load_input_tensor(st_p, 40, 2048, 4, tensor_name="dirs")
        layers_mid = parse_layers_spec("12:28", 40)
        assert layers_mid == list(range(12, 28)) and len(layers_mid) == 16
        pack_svec(svec4_p, t4, t4, layers_mid, [15, 19, 23], L4, E4, R4, "unit_r4_both", True)
        ver4 = verify_svec(svec4_p)
        assert ver4["rank"] == 4 and ver4["ffn_layers"] == layers_mid and ver4["attn_layers"] == [15, 19, 23]
        assert ver4["max_ortho_err"] < 1e-2, f"Rank-4 ortho err too large: {ver4['max_ortho_err']}"
        print(f"  [2] Rank-4 .safetensors both-hook OK: {ver4['bytes']} bytes, max|G-I|={ver4['max_ortho_err']:.2e}")

        # 3. Raw flat f32 round-trip
        raw_p = os.path.join(td, "raw.f32")
        svec_raw_p = os.path.join(td, "raw.svec")
        f_arr = array.array("f", v1)
        if sys.byteorder != "little":
            f_arr.byteswap()
        Path(raw_p).write_bytes(f_arr.tobytes())
        Lr, Rr, Er, tr = load_input_tensor(raw_p, 40, 2048, 1)
        pack_svec(svec_raw_p, None, tr, [], [0, 39], Lr, Er, Rr, "raw_attn", True)
        ver_raw = verify_svec(svec_raw_p)
        assert ver_raw["ffn_layers"] == [] and ver_raw["attn_layers"] == [0, 39]
        print(f"  [3] Raw f32 attn-only OK: {ver_raw['bytes']} bytes")

        # 4. CRC32 corruption detection (flip 1 bit in payload and 1 bit in header)
        for label, offset in (("payload", 128 + 17), ("header", 48)):
            corrupt_p = os.path.join(td, f"corrupt_{label}.svec")
            buf = bytearray(Path(svec1_p).read_bytes())
            buf[offset] ^= 0x01
            Path(corrupt_p).write_bytes(buf)
            failed = False
            try:
                verify_svec(corrupt_p)
            except ValueError as exc:
                failed = "CRC32 mismatch" in str(exc)
            assert failed, f"Expected CRC32 failure on {label} bit-flip"
        print("  [4] CRC32 header & payload corruption detection OK")

    print("=== pack_svec.py SELF-TEST PASSED ===")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack or verify Sparkles .svec activation steering vectors")
    ap.add_argument("input", nargs="?", help="Input .npy, .safetensors, or raw flat f32 file")
    ap.add_argument("--attn-input", help="Optional separate input file for attention hook")
    ap.add_argument("-o", "--output", help="Output .svec file path")
    ap.add_argument("--tensor", help="Tensor key name when reading .safetensors (default: first tensor)")
    ap.add_argument("--attn-tensor", help="Tensor key name when reading --attn-input .safetensors")
    ap.add_argument("--layers", default="all", help="Active layers: 'all', 'start:end' (e.g. 12:28), or CSV")
    ap.add_argument("--attn-layers", help="Override active layers for attention hook (defaults to --layers)")
    ap.add_argument("--hook", choices=("ffn", "attn", "both"), default="ffn", help="Hook point(s) to populate")
    ap.add_argument("--name", help="Human-readable steering vector name (max 63 UTF-8 bytes)")
    ap.add_argument("--num-layers", type=int, help="Number of model layers (default: infer or 40)")
    ap.add_argument("--hidden-size", type=int, help="Model hidden_size (default: infer or 2048)")
    ap.add_argument("--rank", type=int, help="Subspace rank 1..4 (default: infer or 1)")
    ap.add_argument("--no-orthonormalize", action="store_true", help="Skip Gram-Schmidt orthonormalization")
    ap.add_argument("--verify", help="Verify an existing .svec file and print metadata")
    ap.add_argument("--self-test", action="store_true", help="Run round-trip self-test suite")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.verify:
        info = verify_svec(args.verify)
        print(json.dumps(info, indent=2))
        return 0

    if not args.input or not args.output:
        ap.error("Both input and -o/--output are required (or pass --verify / --self-test)")

    num_layers, rank, hidden_size, primary = load_input_tensor(
        args.input, args.num_layers, args.hidden_size, args.rank, tensor_name=args.tensor
    )

    ffn_tensor = primary if args.hook in ("ffn", "both") else None
    if args.attn_input:
        _, _, _, attn_tensor = load_input_tensor(
            args.attn_input, num_layers, hidden_size, rank, tensor_name=args.attn_tensor
        )
    elif args.hook in ("attn", "both"):
        attn_tensor = primary
    else:
        attn_tensor = None

    ffn_layers = parse_layers_spec(args.layers, num_layers) if ffn_tensor is not None else []
    attn_spec = args.attn_layers if args.attn_layers is not None else args.layers
    attn_layers = parse_layers_spec(attn_spec, num_layers) if attn_tensor is not None else []

    name = args.name if args.name else Path(args.output).stem
    info = pack_svec(
        args.output,
        ffn_tensor,
        attn_tensor,
        ffn_layers,
        attn_layers,
        num_layers,
        hidden_size,
        rank,
        name,
        orthonormalize=not args.no_orthonormalize,
    )
    ver = verify_svec(args.output)
    print(
        f"Packed {args.output}: name={ver['name']!r}, layers={num_layers}, E={hidden_size}, "
        f"rank={rank}, ffn_active={len(ver['ffn_layers'])}, attn_active={len(ver['attn_layers'])}, "
        f"bytes={info['bytes']}, crc32=0x{info['crc32']:08x}, max|G-I|={ver['max_ortho_err']:.2e}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
