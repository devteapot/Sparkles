#!/usr/bin/env python3
"""Pack Qwen4-35B-A3B Vision Encoder weights (`model.visual.*`) into Q4VIS1 binary sidecar.

Pure CPU I/O (no GPU required). Reads raw BF16 bytes directly from safetensors shards
for bit-exact packing, writes 64-byte aligned payloads with per-tensor CRC32 checksums,
and verifies every tensor (CRC32 + total_file_bytes + zero NaN/Inf).

Binary format: Q4VIS1 (little-endian)
  - Header (80 bytes, `<8s14I2Q`):
      magic[8]           = b"Q4VIS1\\x00\\x00"
      uint32 version     = 1
      uint32 num_tensors = 333
      uint32 depth       = 27
      uint32 hidden_size = 1152
      uint32 intermediate = 4304
      uint32 num_heads   = 16
      uint32 patch_size  = 16
      uint32 temporal_patch = 2
      uint32 spatial_merge  = 2
      uint32 in_channels    = 3
      uint32 num_pos_embed  = 2304
      uint32 out_hidden_size = 2048
      uint32 flags          = 0
      uint32 reserved0      = 0
      uint64 total_file_bytes
      uint64 reserved1      = 0
  - TensorEntry[num_tensors] (128 bytes each, `<80s6I2Q2I`):
      char   name[80]       (NUL-padded ASCII, `"model.visual."` stripped)
      uint32 dtype          (0 = BF16, 1 = FP32, 2 = FP8_E4M3)
      uint32 ndim
      uint32 dims[4]        (5D patch_embed.proj.weight stored flattened as 2D (1152, 1536, 0, 0))
      uint64 data_offset    (64-byte aligned offset from file start)
      uint64 data_bytes     (exact payload byte length)
      uint32 crc32          (zlib.crc32(raw_bytes) & 0xFFFFFFFF)
      uint32 reserved       (0)
  - 64-byte aligned raw tensor payloads.
"""
from __future__ import annotations

import argparse
import array
import json
import math
import os
import struct
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

MAGIC = b"Q4VIS1\x00\x00"
VERSION = 1
HEADER_FMT = "<8s14I2Q"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
ENTRY_FMT = "<80s6I2Q2I"
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)
ALIGN = 64

assert HEADER_SIZE == 80, f"Expected 80-byte header, got {HEADER_SIZE}"
assert ENTRY_SIZE == 128, f"Expected 128-byte TensorEntry, got {ENTRY_SIZE}"

DTYPE_BF16 = 0
DTYPE_FP32 = 1
DTYPE_FP8_E4M3 = 2

SAFETENSORS_DTYPE_MAP = {
    "BF16": (DTYPE_BF16, 2),
    "F32": (DTYPE_FP32, 4),
    "F8_E4M3": (DTYPE_FP8_E4M3, 1),
}

DTYPE_BPE = {
    DTYPE_BF16: 2,
    DTYPE_FP32: 4,
    DTYPE_FP8_E4M3: 1,
}

DTYPE_NAMES = {
    DTYPE_BF16: "BF16",
    DTYPE_FP32: "FP32",
    DTYPE_FP8_E4M3: "FP8_E4M3",
}


def align_up(offset: int, alignment: int = ALIGN) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    """Return (header_dict, data_start_offset) for a safetensors file."""
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header: {path}")
    return json.loads(hdr_bytes.decode("utf-8")), 8 + hdr_len


def count_nonfinite(raw: bytes, dtype_code: int) -> tuple[int, int]:
    """Return (nan_count, inf_count) for BF16 or FP32 raw little-endian bytes."""
    if dtype_code == DTYPE_BF16:
        arr = array.array("H")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        nans = 0
        infs = 0
        # Fast path via numpy if available
        try:
            import numpy as np

            u16 = np.frombuffer(raw, dtype="<u2")
            exp_all_ones = (u16 & 0x7F80) == 0x7F80
            if np.any(exp_all_ones):
                mant = u16[exp_all_ones] & 0x007F
                nans = int(np.count_nonzero(mant != 0))
                infs = int(np.count_nonzero(mant == 0))
            return nans, infs
        except ImportError:
            for v in arr:
                if (v & 0x7F80) == 0x7F80:
                    if (v & 0x007F) != 0:
                        nans += 1
                    else:
                        infs += 1
            return nans, infs
    elif dtype_code == DTYPE_FP32:
        try:
            import numpy as np

            f32 = np.frombuffer(raw, dtype="<f4")
            return int(np.isnan(f32).sum()), int(np.isinf(f32).sum())
        except ImportError:
            arr = array.array("f")
            arr.frombytes(raw)
            if sys.byteorder != "little":
                arr.byteswap()
            nans = sum(1 for x in arr if math.isnan(x))
            infs = sum(1 for x in arr if math.isinf(x))
            return nans, infs
    elif dtype_code == DTYPE_FP8_E4M3:
        # E4M3FN has only 0x7F / 0xFF as NaN and no Inf
        try:
            import numpy as np

            u8 = np.frombuffer(raw, dtype=np.uint8)
            return int(np.count_nonzero((u8 & 0x7F) == 0x7F)), 0
        except ImportError:
            return sum(1 for b in raw if (b & 0x7F) == 0x7F), 0
    else:
        raise ValueError(f"Unknown dtype code: {dtype_code}")


def pack_vision_sidecar(src_dir: Path, out_path: Path) -> None:
    t0 = time.monotonic()
    cfg_path = src_dir / "config.json"
    idx_path = src_dir / "model.safetensors.index.json"
    if not cfg_path.exists() or not idx_path.exists():
        raise FileNotFoundError(f"Expected config.json and model.safetensors.index.json in {src_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    vcfg = cfg["vision_config"]
    depth = int(vcfg["depth"])
    hidden_size = int(vcfg["hidden_size"])
    intermediate = int(vcfg["intermediate_size"])
    num_heads = int(vcfg["num_heads"])
    patch_size = int(vcfg["patch_size"])
    temporal_patch = int(vcfg["temporal_patch_size"])
    spatial_merge = int(vcfg["spatial_merge_size"])
    in_channels = int(vcfg["in_channels"])
    num_pos_embed = int(vcfg["num_position_embeddings"])
    out_hidden_size = int(vcfg["out_hidden_size"])

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]

    prefix = "model.visual."
    visual_items = sorted(
        [(k[len(prefix) :], k, shard) for k, shard in weight_map.items() if k.startswith(prefix)],
        key=lambda x: x[0],
    )
    num_tensors = len(visual_items)
    if num_tensors == 0:
        raise RuntimeError(f"No '{prefix}*' keys found in {idx_path}")

    print(
        f"[pack_qwen4_vision] Found {num_tensors} visual tensors across "
        f"{len(set(s for _, _, s in visual_items))} safetensors shards"
    )

    # Read safetensors shard headers once per shard
    shard_headers: dict[str, tuple[dict, int]] = {}
    for _, _, shard in visual_items:
        if shard not in shard_headers:
            shard_headers[shard] = read_safetensors_header(src_dir / shard)

    # Build deterministic layout metadata
    table_end = HEADER_SIZE + num_tensors * ENTRY_SIZE
    cur_offset = align_up(table_end, ALIGN)

    plan = []
    for stripped_name, orig_key, shard in visual_items:
        name_bytes = stripped_name.encode("ascii")
        if len(name_bytes) >= 80:
            raise ValueError(f"Tensor name exceeds 79 bytes: {stripped_name!r}")

        shdr, data_start = shard_headers[shard]
        meta = shdr[orig_key]
        st_dtype = meta["dtype"]
        if st_dtype not in SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {st_dtype} for {orig_key}")
        dtype_code, bpe = SAFETENSORS_DTYPE_MAP[st_dtype]
        shape = list(meta["shape"])
        start_rel, end_rel = meta["data_offsets"]
        data_bytes = end_rel - start_rel

        # Flatten 5D patch_embed.proj.weight (1152, 3, 2, 16, 16) -> 2D (1152, 1536)
        if stripped_name == "patch_embed.proj.weight" and len(shape) == 5:
            out_c = shape[0]
            in_flat = shape[1] * shape[2] * shape[3] * shape[4]
            stored_shape = [out_c, in_flat]
        else:
            stored_shape = shape

        if len(stored_shape) > 4:
            raise ValueError(f"Tensor {stripped_name} has >4 dims after normalization: {stored_shape}")

        nelem = 1
        for d in stored_shape:
            nelem *= d
        if nelem * bpe != data_bytes:
            raise ValueError(
                f"Byte mismatch for {orig_key}: shape={stored_shape}, bpe={bpe}, data_bytes={data_bytes}"
            )

        dims4 = stored_shape + [0] * (4 - len(stored_shape))
        plan.append(
            {
                "name": stripped_name,
                "orig_key": orig_key,
                "shard": shard,
                "src_offset": data_start + start_rel,
                "dtype": dtype_code,
                "ndim": len(stored_shape),
                "dims": dims4,
                "data_offset": cur_offset,
                "data_bytes": data_bytes,
                "crc32": 0,
            }
        )
        cur_offset = align_up(cur_offset + data_bytes, ALIGN)

    total_file_bytes = cur_offset

    # Write payloads to temp file then atomically rename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    # Group reads by shard to avoid reopening files
    shard_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(plan):
        shard_to_indices[item["shard"]].append(i)

    total_nans = 0
    total_infs = 0

    with open(tmp_path, "wb") as out_f:
        # Reserve space for header + tensor table + initial alignment padding
        out_f.seek(total_file_bytes - 1)
        out_f.write(b"\x00")

        for shard, indices in sorted(shard_to_indices.items()):
            # Read in source file offset order for sequential I/O
            indices.sort(key=lambda idx_i: plan[idx_i]["src_offset"])
            with open(src_dir / shard, "rb") as in_f:
                for idx_i in indices:
                    item = plan[idx_i]
                    in_f.seek(item["src_offset"])
                    raw = in_f.read(item["data_bytes"])
                    if len(raw) != item["data_bytes"]:
                        raise IOError(f"Short read for {item['orig_key']} in {shard}")
                    nans, infs = count_nonfinite(raw, item["dtype"])
                    total_nans += nans
                    total_infs += infs
                    item["crc32"] = zlib.crc32(raw) & 0xFFFFFFFF
                    out_f.seek(item["data_offset"])
                    out_f.write(raw)

        if total_nans != 0 or total_infs != 0:
            raise ValueError(f"Non-finite weights detected while packing: NaN={total_nans}, Inf={total_infs}")

        # Write header at offset 0
        header_bytes = struct.pack(
            HEADER_FMT,
            MAGIC,
            VERSION,
            num_tensors,
            depth,
            hidden_size,
            intermediate,
            num_heads,
            patch_size,
            temporal_patch,
            spatial_merge,
            in_channels,
            num_pos_embed,
            out_hidden_size,
            0,  # flags
            0,  # reserved0
            total_file_bytes,
            0,  # reserved1
        )
        out_f.seek(0)
        out_f.write(header_bytes)

        # Write TensorEntry table right after header
        for item in plan:
            name_padded = item["name"].encode("ascii").ljust(80, b"\x00")
            entry_bytes = struct.pack(
                ENTRY_FMT,
                name_padded,
                item["dtype"],
                item["ndim"],
                item["dims"][0],
                item["dims"][1],
                item["dims"][2],
                item["dims"][3],
                item["data_offset"],
                item["data_bytes"],
                item["crc32"],
                0,  # reserved
            )
            out_f.write(entry_bytes)

        out_f.flush()
        os.fsync(out_f.fileno())

    os.replace(tmp_path, out_path)
    elapsed = time.monotonic() - t0
    print(
        f"[pack_qwen4_vision] Wrote {out_path} ({total_file_bytes:,} bytes, "
        f"{total_file_bytes / (1024 * 1024):.2f} MiB, {num_tensors} tensors) in {elapsed:.2f}s"
    )


def verify_vision_sidecar(path: Path) -> None:
    t0 = time.monotonic()
    actual_size = path.stat().st_size
    with open(path, "rb") as f:
        hdr_raw = f.read(HEADER_SIZE)
        if len(hdr_raw) != HEADER_SIZE:
            raise ValueError(f"Truncated header: {len(hdr_raw)} < {HEADER_SIZE}")
        (
            magic,
            version,
            num_tensors,
            depth,
            hidden_size,
            intermediate,
            num_heads,
            patch_size,
            temporal_patch,
            spatial_merge,
            in_channels,
            num_pos_embed,
            out_hidden_size,
            flags,
            reserved0,
            total_file_bytes,
            reserved1,
        ) = struct.unpack(HEADER_FMT, hdr_raw)

        if magic != MAGIC:
            raise ValueError(f"Bad magic: {magic!r} != {MAGIC!r}")
        if version != VERSION:
            raise ValueError(f"Bad version: {version} != {VERSION}")
        if total_file_bytes != actual_size:
            raise ValueError(f"File size mismatch: header={total_file_bytes} vs actual={actual_size}")
        if flags != 0 or reserved0 != 0 or reserved1 != 0:
            raise ValueError(f"Unexpected non-zero flags/reserved: {flags}, {reserved0}, {reserved1}")

        entries = []
        seen_names = set()
        for i in range(num_tensors):
            eraw = f.read(ENTRY_SIZE)
            if len(eraw) != ENTRY_SIZE:
                raise ValueError(f"Truncated TensorEntry {i}")
            (
                name_raw,
                dtype_code,
                ndim,
                d0,
                d1,
                d2,
                d3,
                data_offset,
                data_bytes,
                crc32_expected,
                reserved,
            ) = struct.unpack(ENTRY_FMT, eraw)
            if reserved != 0:
                raise ValueError(f"Non-zero reserved field in entry {i}")
            name = name_raw.split(b"\x00", 1)[0].decode("ascii")
            if name in seen_names:
                raise ValueError(f"Duplicate tensor name: {name}")
            seen_names.add(name)
            dims = (d0, d1, d2, d3)
            if dtype_code not in DTYPE_BPE:
                raise ValueError(f"Invalid dtype {dtype_code} for {name}")
            if not (1 <= ndim <= 4):
                raise ValueError(f"Invalid ndim {ndim} for {name}")
            nelem = 1
            for d in dims[:ndim]:
                nelem *= d
            expected_bytes = nelem * DTYPE_BPE[dtype_code]
            if data_bytes != expected_bytes:
                raise ValueError(f"data_bytes mismatch for {name}: {data_bytes} != {expected_bytes}")
            if data_offset % ALIGN != 0:
                raise ValueError(f"Unaligned data_offset {data_offset} for {name}")
            if data_offset + data_bytes > actual_size:
                raise ValueError(f"Payload out of bounds for {name}")
            entries.append((name, dtype_code, ndim, dims, data_offset, data_bytes, crc32_expected))

        # Verify every payload CRC32 + NaN/Inf
        passed = 0
        total_nans = 0
        total_infs = 0
        total_payload_bytes = 0
        for name, dtype_code, ndim, dims, data_offset, data_bytes, crc32_expected in entries:
            f.seek(data_offset)
            raw = f.read(data_bytes)
            if len(raw) != data_bytes:
                raise ValueError(f"Short read verifying {name}")
            crc32_actual = zlib.crc32(raw) & 0xFFFFFFFF
            if crc32_actual != crc32_expected:
                raise ValueError(
                    f"CRC32 mismatch for {name}: actual=0x{crc32_actual:08x} != expected=0x{crc32_expected:08x}"
                )
            nans, infs = count_nonfinite(raw, dtype_code)
            total_nans += nans
            total_infs += infs
            if nans != 0 or infs != 0:
                raise ValueError(f"Non-finite values in {name}: NaN={nans}, Inf={infs}")
            total_payload_bytes += data_bytes
            passed += 1

    elapsed = time.monotonic() - t0
    print(
        f"[verify_qwen4_vision] PASS {passed}/{num_tensors} CRC32 + shape + 0 NaN / 0 Inf "
        f"({actual_size:,} bytes, payload={total_payload_bytes:,} bytes, "
        f"depth={depth}, hidden={hidden_size}, inter={intermediate}, heads={num_heads}, "
        f"patch={patch_size}, temporal={temporal_patch}, merge={spatial_merge}, "
        f"pos={num_pos_embed}, out={out_hidden_size}) in {elapsed:.2f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack/verify Qwen4 Vision Encoder sidecar (Q4VIS1)")
    parser.add_argument("--src", type=Path, default=Path("models/Qwen4-35B-A3B"))
    parser.add_argument("--out", type=Path, default=Path("models/qwen4_vision.bin"))
    parser.add_argument("--verify", action="store_true", help="Verify output file after packing")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing --out file")
    args = parser.parse_args()

    if not args.verify_only:
        pack_vision_sidecar(args.src, args.out)
    if args.verify or args.verify_only:
        verify_vision_sidecar(args.out)


if __name__ == "__main__":
    main()
