#!/usr/bin/env python3
"""Exact HuggingFace PyTorch BF16 Reference Oracle for Qwen4-35B-A3B Vision + Multimodal E2E.

Generates 4 deterministic test images (zero external downloads) into /tmp/qwen4_vision_oracle/:
  1. ocr_banner.png   (384x192 RGB: high-contrast crisp text "SPARKLES 2026 GB10\\nCODE: 48291")
  2. chart_bars.png   (320x256 RGB: labeled 3-bar colored bar chart)
  3. non_multiple.png (275x197 RGB: non-multiple-of-32 dims testing smart_resize + bicubic)
  4. small_grid.png   (128x128 RGB: fast smoke test grid_thw=[1,8,8] -> 64 patches -> 16 merged tokens)

For every test image, dumps:
  - <name>_rgb.bin                : raw uint8 RGB [H, W, 3]
  - <name>_patches_f32.bin        : exact HF Qwen2VLImageProcessorPil output [N_patches, 1536] fp32
  - <name>_after_patch_embed.bin  : [N_patches, 1152] fp32
  - <name>_after_pos_embed.bin    : [N_patches, 1152] fp32
  - <name>_after_block0.bin       : [N_patches, 1152] fp32
  - <name>_after_block26.bin      : [N_patches, 1152] fp32
  - <name>_vision_embeds.bin      : [N_img, 2048] fp32
  - <name>_vision_embeds_bf16.bin : [N_img, 2048] raw bf16 (uint16 little-endian)
  - manifest.json                 : shapes, smart_resize settings, stats, checksums

For ocr_banner, small_grid, and chart_bars, also runs the full BF16 Qwen4MoeForConditionalGeneration
on GPU (streaming the 40.96 GB PLE n-gram table via mmap so peak UMA stays ~69 GiB) and dumps:
  - e2e_<name>.json                    : input_ids, mm_token_type_ids, position_ids [3, S],
                                         rope_deltas, top-32 logits, greedy 32-token ids & text
  - e2e_<name>_prefill_logits_f32.bin  : full [248320] fp32 prefill final-token logits
  - e2e_<name>_position_ids_i64.bin    : [3, S] int64 position_ids

Usage (wrap GPU execution in sparkles_gpu_ctl.py):
  python3 /tmp/sparkles_gpu_ctl.py acquire --track qwen4 --thread vision \\
      --purpose "qwen4 vision + e2e hf oracle" -- \\
      .venv-ref/bin/python3 bench/vision_oracle.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

# Allow .venv-ref (Python 3.12) to import system Pillow when Pillow is not installed inside .venv-ref.
try:
    import PIL  # noqa: F401
except ImportError:
    _sys_dist = "/usr/lib/python3/dist-packages"
    if os.path.isdir(_sys_dist) and _sys_dist not in sys.path:
        sys.path.append(_sys_dist)

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from safetensors import safe_open
from transformers import (
    AutoTokenizer,
    Qwen2VLImageProcessorPil,
    Qwen4MoeConfig,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeVisionModel,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextRotaryEmbedding,
    Qwen4MoeVisionRotaryEmbedding,
)

DEFAULT_MODEL_DIR = Path("models/Qwen4-35B-A3B")
DEFAULT_OUT_DIR = Path("/tmp/qwen4_vision_oracle")
MIN_E2E_UMA_GIB = 78.0


def get_mem_available_gib() -> float:
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def get_process_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def log(msg: str) -> None:
    gpu_gib = torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    avail_gib = get_mem_available_gib()
    rss_gib = get_process_rss_gib()
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}  (gpu={gpu_gib:.2f} GiB, rss={rss_gib:.2f} GiB, mem_avail={avail_gib:.2f} GiB)", flush=True)


def load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def generate_test_images(out_dir: Path) -> dict[str, dict]:
    """Generate the 4 deterministic test images (zero external downloads)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs: dict[str, dict] = {}

    # 1. ocr_banner.png (384x192 RGB): crisp high-contrast text on light background
    img_ocr = Image.new("RGB", (384, 192), (248, 250, 252))
    draw = ImageDraw.Draw(img_ocr)
    draw.rectangle([6, 6, 377, 185], outline=(30, 41, 59), width=3)
    font_title = load_font(27, bold=True)
    font_code = load_font(34, bold=True)
    line1 = "SPARKLES 2026 GB10"
    line2 = "CODE: 48291"
    b1 = draw.textbbox((0, 0), line1, font=font_title)
    b2 = draw.textbbox((0, 0), line2, font=font_code)
    x1 = (384 - (b1[2] - b1[0])) // 2
    x2 = (384 - (b2[2] - b2[0])) // 2
    draw.text((x1, 44), line1, fill=(15, 23, 42), font=font_title)
    draw.text((x2, 104), line2, fill=(15, 23, 42), font=font_code)
    p_ocr = out_dir / "ocr_banner.png"
    img_ocr.save(p_ocr)
    specs["ocr_banner"] = {
        "image": img_ocr,
        "path": str(p_ocr),
        "width": 384,
        "height": 192,
        "min_pixels": 65536,
        "max_pixels": 16777216,
        "e2e_prompt": "Read the exact text and number shown in this image.",
    }

    # 2. chart_bars.png (320x256 RGB): labeled colored bar chart with 3 distinct bars
    img_chart = Image.new("RGB", (320, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img_chart)
    font_hdr = load_font(18, bold=True)
    font_lbl = load_font(15, bold=True)
    hdr = "BAR CHART"
    bh = draw.textbbox((0, 0), hdr, font=font_hdr)
    draw.text(((320 - (bh[2] - bh[0])) // 2, 10), hdr, fill=(20, 20, 20), font=font_hdr)
    # Axes
    origin_x, origin_y = 44, 212
    draw.line([(origin_x, 42), (origin_x, origin_y)], fill=(30, 30, 30), width=3)
    draw.line([(origin_x, origin_y), (296, origin_y)], fill=(30, 30, 30), width=3)
    # Light horizontal gridlines
    for gy in (72, 118, 165):
        draw.line([(origin_x + 2, gy), (294, gy)], fill=(220, 224, 230), width=1)
    bars = [
        ("A", 30, 46, (220, 38, 38)),   # Red, short
        ("B", 90, 140, (22, 163, 74)),  # Green, tallest
        ("C", 60, 93, (37, 99, 235)),   # Blue, medium
    ]
    bar_w = 52
    xs = [72, 148, 224]
    for (lbl, val, bh_px, color), x0 in zip(bars, xs):
        y0 = origin_y - bh_px
        draw.rectangle([x0, y0, x0 + bar_w, origin_y - 2], fill=color, outline=(25, 25, 25), width=2)
        vb = draw.textbbox((0, 0), str(val), font=font_lbl)
        draw.text((x0 + (bar_w - (vb[2] - vb[0])) // 2, y0 - 20), str(val), fill=(15, 23, 42), font=font_lbl)
        lb = draw.textbbox((0, 0), lbl, font=font_lbl)
        draw.text((x0 + (bar_w - (lb[2] - lb[0])) // 2, origin_y + 8), lbl, fill=(15, 23, 42), font=font_lbl)
    p_chart = out_dir / "chart_bars.png"
    img_chart.save(p_chart)
    specs["chart_bars"] = {
        "image": img_chart,
        "path": str(p_chart),
        "width": 320,
        "height": 256,
        "min_pixels": 65536,
        "max_pixels": 16777216,
        "e2e_prompt": "Describe what you see concisely.",
    }

    # 3. non_multiple.png (275x197 RGB): deliberately non-multiple-of-32 with gradient + sharp patterns
    h, w = 197, 275
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.clip((xx * 255) // (w - 1), 0, 255).astype(np.uint8)
    g = np.clip((yy * 255) // (h - 1), 0, 255).astype(np.uint8)
    b = np.clip(((xx + yy) * 180) // (w + h - 2) + 40, 0, 255).astype(np.uint8)
    arr_nm = np.stack([r, g, b], axis=-1)
    # Add deterministic checkerboard region (tests bicubic antialiasing)
    cb = (((yy // 7) + (xx // 7)) % 2 == 0)
    mask_cb = (yy >= 20) & (yy < 90) & (xx >= 20) & (xx < 110)
    arr_nm[mask_cb & cb] = [245, 245, 245]
    arr_nm[mask_cb & ~cb] = [20, 20, 35]
    img_nm = Image.fromarray(arr_nm, mode="RGB")
    draw = ImageDraw.Draw(img_nm)
    draw.ellipse([155, 25, 250, 120], fill=(235, 190, 30), outline=(15, 15, 15), width=3)
    draw.polygon([(30, 175), (95, 115), (150, 175)], fill=(35, 130, 220), outline=(255, 255, 255))
    font_nm = load_font(20, bold=True)
    draw.rectangle([148, 142, 260, 178], fill=(255, 255, 255), outline=(15, 15, 15), width=2)
    draw.text((158, 148), "275x197", fill=(15, 15, 15), font=font_nm)
    p_nm = out_dir / "non_multiple.png"
    img_nm.save(p_nm)
    specs["non_multiple"] = {
        "image": img_nm,
        "path": str(p_nm),
        "width": 275,
        "height": 197,
        "min_pixels": 65536,
        "max_pixels": 16777216,
        "e2e_prompt": None,
    }

    # 4. small_grid.png (128x128 RGB): fast smoke test grid_thw=[1,8,8] -> 64 patches -> 16 merged tokens
    img_sm = Image.new("RGB", (128, 128), (255, 255, 255))
    draw = ImageDraw.Draw(img_sm)
    draw.rectangle([0, 0, 63, 63], fill=(220, 40, 40))      # top-left red
    draw.rectangle([64, 0, 127, 63], fill=(35, 175, 70))    # top-right green
    draw.rectangle([0, 64, 63, 127], fill=(40, 95, 220))    # bottom-left blue
    draw.rectangle([64, 64, 127, 127], fill=(245, 200, 30)) # bottom-right yellow
    draw.ellipse([36, 36, 91, 91], fill=(255, 255, 255), outline=(15, 15, 15), width=3)
    font_sm = load_font(24, bold=True)
    bs = draw.textbbox((0, 0), "Q4", font=font_sm)
    draw.text(((128 - (bs[2] - bs[0])) // 2, (128 - (bs[3] - bs[1])) // 2 - 2), "Q4", fill=(15, 15, 15), font=font_sm)
    p_sm = out_dir / "small_grid.png"
    img_sm.save(p_sm)
    specs["small_grid"] = {
        "image": img_sm,
        "path": str(p_sm),
        "width": 128,
        "height": 128,
        # Keep exact 128x128 -> grid_thw=[1, 8, 8] (64 patches -> 16 merged tokens) for fast smoke test
        "min_pixels": 1024,
        "max_pixels": 16777216,
        "e2e_prompt": "Describe what you see concisely.",
    }

    return specs


def tensor_stats_f32(arr: np.ndarray) -> dict:
    v = np.asarray(arr, dtype=np.float32)
    flat = v.reshape(-1)
    return {
        "shape": [int(x) for x in v.shape],
        "numel": int(flat.size),
        "mean": round(float(flat.mean()), 6),
        "std": round(float(flat.std()), 6),
        "l2_norm": round(float(np.linalg.norm(flat.astype(np.float64))), 6),
        "abs_max": round(float(np.max(np.abs(flat))), 6),
        "has_nan": bool(np.isnan(flat).any()),
        "has_inf": bool(np.isinf(flat).any()),
        "first8": [round(float(x), 6) for x in flat[:8]],
        "sha256_f32": hashlib.sha256(v.astype("<f4").tobytes()).hexdigest()[:16],
    }


def save_f32(path: Path, t: torch.Tensor | np.ndarray) -> dict:
    if isinstance(t, torch.Tensor):
        arr = t.detach().float().cpu().contiguous().numpy().astype("<f4")
    else:
        arr = np.ascontiguousarray(t, dtype="<f4")
    path.write_bytes(arr.tobytes())
    return tensor_stats_f32(arr)


def save_bf16(path: Path, t: torch.Tensor) -> str:
    bf = t.detach().to(torch.bfloat16).cpu().contiguous()
    raw = bf.view(torch.uint16).numpy().astype("<u2").tobytes()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()[:16]


class ShardedMmapPLEEmbedding(nn.Module):
    """Bit-exact mmap replacement for nn.Embedding(160003584, 128) reading BF16 rows from 128 shards."""

    def __init__(self, model_dir: Path, weight_map: dict[str, str], num_shards: int = 128, rows_per_shard: int = 1_250_028):
        super().__init__()
        self.model_dir = model_dir
        self.num_shards = num_shards
        self.rows_per_shard = rows_per_shard
        self.shard_key_and_file: list[tuple[str, str]] = []
        for i in range(num_shards):
            k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            self.shard_key_and_file.append((k, weight_map[k]))
        self._handles: dict[str, object] = {}
        self.register_buffer("weight", torch.empty(1, dtype=torch.bfloat16, device="cpu"), persistent=False)

    def _get_handle(self, filename: str):
        h = self._handles.get(filename)
        if h is None:
            h = safe_open(str(self.model_dir / filename), framework="pt", device="cpu")
            self._handles[filename] = h
        return h

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        orig_shape = indices.shape
        flat = indices.detach().cpu().reshape(-1).tolist()
        by_shard: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for out_pos, row_id in enumerate(flat):
            shard_idx = row_id // self.rows_per_shard
            local_row = row_id % self.rows_per_shard
            by_shard[shard_idx].append((out_pos, local_row))
        out = torch.empty((len(flat), 128), dtype=torch.bfloat16, device="cpu")
        for shard_idx, items in by_shard.items():
            key, fname = self.shard_key_and_file[shard_idx]
            sl = self._get_handle(fname).get_slice(key)
            items.sort(key=lambda x: x[1])
            for out_pos, local_row in items:
                out[out_pos] = sl[local_row : local_row + 1].squeeze(0)
        return out.view(*orig_shape, 128)


def assign_tensor(root: nn.Module, dotted_name: str, tensor: torch.Tensor) -> None:
    parts = dotted_name.split(".")
    mod = root
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        raise KeyError(f"Leaf {dotted_name} not found in parameters or buffers")


def load_vision_only_bf16(model_dir: Path, device: str = "cuda") -> Qwen4MoeVisionModel:
    log("Loading Qwen4MoeVisionModel (BF16) onto GPU...")
    cfg = Qwen4MoeConfig.from_pretrained(str(model_dir))
    vcfg = cfg.vision_config
    vcfg.dtype = torch.bfloat16
    with open(model_dir / "model.safetensors.index.json", encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    with torch.device("meta"):
        vis = Qwen4MoeVisionModel(vcfg)
    vis.rotary_emb = Qwen4MoeVisionRotaryEmbedding(vcfg).to(device)

    by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for ck, fname in weight_map.items():
        if ck.startswith("model.visual."):
            mk = ck[len("model.visual.") :]
            by_shard[fname].append((ck, mk))

    loaded = 0
    for fname in sorted(by_shard.keys()):
        with safe_open(str(model_dir / fname), framework="pt", device=device) as f:
            for ck, mk in by_shard[fname]:
                assign_tensor(vis, mk, f.get_tensor(ck))
                loaded += 1

    meta_left = [n for n, p in list(vis.named_parameters()) + list(vis.named_buffers()) if p.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Unloaded meta tensors in vision model: {meta_left[:10]}")
    vis.eval()
    log(f"Loaded Qwen4MoeVisionModel ({loaded} tensors) cleanly.")
    return vis


def load_full_multimodal_bf16(model_dir: Path, device: str = "cuda") -> Qwen4MoeForConditionalGeneration:
    avail = get_mem_available_gib()
    if avail < MIN_E2E_UMA_GIB:
        raise RuntimeError(
            f"Insufficient UMA headroom for full 35B BF16 multimodal oracle: "
            f"MemAvailable={avail:.2f} GiB < {MIN_E2E_UMA_GIB:.1f} GiB required."
        )
    log(f"UMA headroom OK ({avail:.2f} GiB >= {MIN_E2E_UMA_GIB:.1f} GiB). Loading full Qwen4MoeForConditionalGeneration...")
    cfg = Qwen4MoeConfig.from_pretrained(str(model_dir))
    cfg.text_config.dtype = torch.bfloat16
    cfg.vision_config.dtype = torch.bfloat16

    with open(model_dir / "model.safetensors.index.json", encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration(cfg)

    model.model.visual.rotary_emb = Qwen4MoeVisionRotaryEmbedding(cfg.vision_config).to(device)
    model.model.language_model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg.text_config).to(device)
    model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding = ShardedMmapPLEEmbedding(
        model_dir, weight_map
    )

    model_sd_keys = set(model.state_dict().keys())
    by_shard: dict[str, list[str]] = defaultdict(list)
    for ck, fname in weight_map.items():
        if ck.startswith("mtp.") or ".ngram_embedding.shard_" in ck:
            continue
        if ck not in model_sd_keys:
            raise KeyError(f"Unexpected checkpoint key {ck}")
        by_shard[fname].append(ck)

    total_keys = sum(len(v) for v in by_shard.values())
    loaded = 0
    log(f"Streaming {total_keys} BF16 multimodal tensors from {len(by_shard)} shards to {device}...")
    for shard_i, fname in enumerate(sorted(by_shard.keys()), start=1):
        avail_now = get_mem_available_gib()
        if avail_now < 10.0:
            raise RuntimeError(f"Aborting before OOM: MemAvailable dropped to {avail_now:.2f} GiB at {fname}")
        with safe_open(str(model_dir / fname), framework="pt", device=device) as f:
            for ck in by_shard[fname]:
                assign_tensor(model, ck, f.get_tensor(ck))
                loaded += 1
        if shard_i % 6 == 0 or shard_i == len(by_shard):
            gc.collect()
            log(f"  loaded {loaded}/{total_keys} tensors ({shard_i}/{len(by_shard)} shards)")

    meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Unloaded meta tensors remain: {meta_left[:10]}")

    model.eval()
    torch.cuda.empty_cache()
    log("Full BF16 Qwen4MoeForConditionalGeneration loaded cleanly with zero meta tensors.")
    return model


@torch.no_grad()
def run_vit_oracle_for_image(
    visual: Qwen4MoeVisionModel,
    image_processor: Qwen2VLImageProcessorPil,
    name: str,
    spec: dict,
    out_dir: Path,
    device: str = "cuda",
) -> tuple[dict, np.ndarray, list[int]]:
    img: Image.Image = spec["image"].convert("RGB")
    rgb = np.asarray(img, dtype=np.uint8)
    assert rgb.shape == (spec["height"], spec["width"], 3)
    rgb_path = out_dir / f"{name}_rgb.bin"
    rgb_path.write_bytes(rgb.tobytes())

    proc = image_processor(
        images=[img],
        size={"shortest_edge": spec["min_pixels"], "longest_edge": spec["max_pixels"]},
        return_tensors="pt",
    )
    pixel_values_f32: torch.Tensor = proc["pixel_values"].float()
    grid_thw: torch.Tensor = proc["image_grid_thw"].long()
    assert grid_thw.shape == (1, 3)
    thw_list = [int(x) for x in grid_thw[0].tolist()]
    n_patches = int(pixel_values_f32.shape[0])
    merge = int(visual.spatial_merge_size)
    n_merged = n_patches // (merge * merge)
    resized_h = thw_list[1] * int(visual.patch_size)
    resized_w = thw_list[2] * int(visual.patch_size)

    patches_path = out_dir / f"{name}_patches_f32.bin"
    patches_stats = save_f32(patches_path, pixel_values_f32)

    captured: dict[str, torch.Tensor] = {}
    handles = []
    handles.append(
        visual.patch_embed.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("after_patch_embed", out.detach())
        )
    )
    handles.append(
        visual.blocks[0].register_forward_pre_hook(
            lambda _m, args: captured.__setitem__("after_pos_embed", args[0].detach())
        )
    )
    handles.append(
        visual.blocks[0].register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("after_block0", out.detach())
        )
    )
    handles.append(
        visual.blocks[26].register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("after_block26", out.detach())
        )
    )

    try:
        pv_gpu = pixel_values_f32.to(device=device, dtype=torch.bfloat16)
        grid_gpu = grid_thw.to(device=device)
        out = visual(pv_gpu, grid_thw=grid_gpu)
        vision_embeds = out.pooler_output.detach()
    finally:
        for h in handles:
            h.remove()

    stages = {}
    for stage_key in ("after_patch_embed", "after_pos_embed", "after_block0", "after_block26"):
        fpath = out_dir / f"{name}_{stage_key}.bin"
        stages[stage_key] = {
            "file": str(fpath),
            **save_f32(fpath, captured[stage_key]),
        }

    ve_f32_path = out_dir / f"{name}_vision_embeds.bin"
    ve_bf16_path = out_dir / f"{name}_vision_embeds_bf16.bin"
    stages["vision_embeds"] = {
        "file": str(ve_f32_path),
        "bf16_file": str(ve_bf16_path),
        "sha256_bf16": save_bf16(ve_bf16_path, vision_embeds),
        **save_f32(ve_f32_path, vision_embeds),
    }

    entry = {
        "name": name,
        "png_path": spec["path"],
        "rgb_bin": str(rgb_path),
        "width": spec["width"],
        "height": spec["height"],
        "min_pixels": spec["min_pixels"],
        "max_pixels": spec["max_pixels"],
        "resized_height": resized_h,
        "resized_width": resized_w,
        "grid_thw": thw_list,
        "num_patches": n_patches,
        "num_merged_tokens": n_merged,
        "patches_f32_bin": str(patches_path),
        "patches_stats": patches_stats,
        "stages": stages,
    }
    log(
        f"ViT oracle [{name}]: {spec['width']}x{spec['height']} -> {resized_w}x{resized_h} "
        f"grid_thw={thw_list} patches={n_patches} merged={n_merged} "
        f"embeds_l2={stages['vision_embeds']['l2_norm']} abs_max={stages['vision_embeds']['abs_max']}"
    )
    del pv_gpu, grid_gpu, out, vision_embeds, captured
    torch.cuda.empty_cache()
    return entry, pixel_values_f32.numpy(), thw_list


def build_multimodal_inputs(
    tok,
    prompt_text: str,
    image: Image.Image,
    grid_thw: list[int],
    merge_size: int = 2,
    enable_thinking: bool = False,
) -> tuple[list[int], list[int]]:
    """Build exact expanded input_ids and mm_token_type_ids using Qwen4Tokenizer's segment-based template."""
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    base_ids = tok.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    image_token_id = int(tok.convert_tokens_to_ids("<|image_pad|>"))
    num_image_tokens = int(grid_thw[0] * grid_thw[1] * grid_thw[2]) // (merge_size * merge_size)

    expanded_ids: list[int] = []
    replaced = 0
    for tid in base_ids:
        if int(tid) == image_token_id:
            expanded_ids.extend([image_token_id] * num_image_tokens)
            replaced += 1
        else:
            expanded_ids.append(int(tid))
    if replaced != 1:
        raise RuntimeError(f"Expected exactly 1 <|image_pad|> placeholder, found {replaced}")

    mm_token_type_ids = [1 if tid == image_token_id else 0 for tid in expanded_ids]
    return expanded_ids, mm_token_type_ids


@torch.no_grad()
def run_e2e_oracle_for_image(
    model: Qwen4MoeForConditionalGeneration,
    tok,
    name: str,
    spec: dict,
    patches_f32: np.ndarray,
    grid_thw: list[int],
    out_dir: Path,
    max_new_tokens: int = 32,
    device: str = "cuda",
) -> dict:
    prompt_text = spec["e2e_prompt"]
    input_ids_list, mm_types_list = build_multimodal_inputs(
        tok,
        prompt_text=prompt_text,
        image=spec["image"],
        grid_thw=grid_thw,
        merge_size=int(model.config.vision_config.spatial_merge_size),
        enable_thinking=False,
    )

    input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    mm_token_type_ids = torch.tensor([mm_types_list], dtype=torch.int32, device=device)
    pixel_values = torch.from_numpy(patches_f32).to(device=device, dtype=torch.bfloat16)
    image_grid_thw = torch.tensor([grid_thw], dtype=torch.long, device=device)

    # Compute authoritative 3D M-RoPE position_ids [3, 1, S] and rope_deltas [1, 1]
    model.model.rope_deltas = None
    position_ids, rope_deltas = model.model.get_rope_index(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
    )
    pos_3_s = position_ids[:, 0, :].detach().cpu().numpy().astype("<i8")
    rope_delta_int = int(rope_deltas.reshape(-1)[0].item())

    # Prefill forward pass with cache enabled
    model.model.rope_deltas = None
    out = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
        use_cache=True,
        logits_to_keep=1,
    )
    cache = out.cache
    logits0 = out.logits[0, -1].float().cpu().numpy().astype("<f4")

    # Verify model.model.rope_deltas matches get_rope_index
    cached_delta = int(model.model.rope_deltas.reshape(-1)[0].item())
    assert cached_delta == rope_delta_int, f"rope_deltas mismatch: {cached_delta} vs {rope_delta_int}"

    top32_idx = np.argpartition(logits0, -32)[-32:]
    top32_idx = top32_idx[np.argsort(logits0[top32_idx])[::-1]]
    top32_ids = [int(i) for i in top32_idx]
    top32_vals = [round(float(logits0[i]), 6) for i in top32_idx]
    top32_strs = [tok.decode([i], skip_special_tokens=False) for i in top32_ids]

    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    for special in ("<|im_end|>", "<|endoftext|>"):
        sid = tok.convert_tokens_to_ids(special)
        if sid is not None and sid >= 0:
            eos_ids.add(int(sid))

    next_tok = int(top32_ids[0])
    gen_ids = [next_tok]
    for _ in range(max_new_tokens - 1):
        if next_tok in eos_ids:
            break
        step_in = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out = model(input_ids=step_in, cache=cache, use_cache=True, logits_to_keep=1)
        cache = out.cache
        next_tok = int(torch.argmax(out.logits[0, -1].float()).item())
        gen_ids.append(next_tok)

    decoded_full = tok.decode(gen_ids, skip_special_tokens=False)
    decoded_clean = tok.decode(gen_ids, skip_special_tokens=True)

    logits_bin = out_dir / f"e2e_{name}_prefill_logits_f32.bin"
    logits_bin.write_bytes(logits0.tobytes())
    pos_bin = out_dir / f"e2e_{name}_position_ids_i64.bin"
    pos_bin.write_bytes(pos_3_s.tobytes())

    record = {
        "name": name,
        "prompt_text": prompt_text,
        "enable_thinking": False,
        "grid_thw": grid_thw,
        "num_image_tokens": int(sum(mm_types_list)),
        "seq_len": len(input_ids_list),
        "input_ids": input_ids_list,
        "mm_token_type_ids": mm_types_list,
        "position_ids": pos_3_s.tolist(),
        "position_ids_bin": str(pos_bin),
        "rope_deltas": rope_delta_int,
        "prefill_logits_f32_bin": str(logits_bin),
        "prefill_logits_sha256": hashlib.sha256(logits0.tobytes()).hexdigest()[:16],
        "top32_token_ids": top32_ids,
        "top32_logit_values": top32_vals,
        "top32_token_strings": top32_strs,
        "greedy_max_new_tokens": max_new_tokens,
        "greedy_token_ids": gen_ids,
        "greedy_text_raw": decoded_full,
        "greedy_text": decoded_clean,
    }
    json_path = out_dir / f"e2e_{name}.json"
    json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    log(
        f"E2E oracle [{name}]: S={len(input_ids_list)} rope_deltas={rope_delta_int} "
        f"top5={list(zip(top32_ids[:5], top32_vals[:5], top32_strs[:5]))}"
    )
    log(f"E2E oracle [{name}] greedy ({len(gen_ids)} tok): {decoded_clean!r}")

    del cache, out, input_ids, mm_token_type_ids, pixel_values, image_grid_thw, position_ids, rope_deltas
    model.model.rope_deltas = None
    torch.cuda.empty_cache()
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Qwen4-35B-A3B HF BF16 Vision & E2E Oracles")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--vit-only", action="store_true", help="Run only ViT oracle (~850 MiB), skip 35B E2E")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Generating 4 deterministic test images into {args.out_dir}...")
    specs = generate_test_images(args.out_dir)

    image_processor = Qwen2VLImageProcessorPil.from_pretrained(str(args.model_dir))
    log(
        f"Loaded {type(image_processor).__name__}: patch={image_processor.patch_size}, "
        f"temporal={image_processor.temporal_patch_size}, merge={image_processor.merge_size}, "
        f"mean={image_processor.image_mean}, std={image_processor.image_std}, "
        f"default_size={image_processor.size}"
    )

    model = None
    visual = None
    manifest = {
        "model_dir": str(args.model_dir),
        "out_dir": str(args.out_dir),
        "torch_version": torch.__version__,
        "image_processor_class": type(image_processor).__name__,
        "patch_size": int(image_processor.patch_size),
        "temporal_patch_size": int(image_processor.temporal_patch_size),
        "merge_size": int(image_processor.merge_size),
        "image_mean": list(image_processor.image_mean),
        "image_std": list(image_processor.image_std),
        "images": {},
        "e2e": {},
    }

    try:
        if args.vit_only:
            visual = load_vision_only_bf16(args.model_dir, device="cuda")
        else:
            model = load_full_multimodal_bf16(args.model_dir, device="cuda")
            visual = model.model.visual

        cached_patches: dict[str, tuple[np.ndarray, list[int]]] = {}
        for name in ("small_grid", "ocr_banner", "non_multiple", "chart_bars"):
            entry, patches_f32, grid_thw = run_vit_oracle_for_image(
                visual, image_processor, name, specs[name], args.out_dir, device="cuda"
            )
            manifest["images"][name] = entry
            cached_patches[name] = (patches_f32, grid_thw)

        if not args.vit_only and model is not None:
            tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
            for name in ("ocr_banner", "small_grid", "chart_bars"):
                patches_f32, grid_thw = cached_patches[name]
                rec = run_e2e_oracle_for_image(
                    model,
                    tok,
                    name,
                    specs[name],
                    patches_f32,
                    grid_thw,
                    args.out_dir,
                    max_new_tokens=args.max_new_tokens,
                    device="cuda",
                )
                manifest["e2e"][name] = {
                    "json_path": str(args.out_dir / f"e2e_{name}.json"),
                    "seq_len": rec["seq_len"],
                    "num_image_tokens": rec["num_image_tokens"],
                    "rope_deltas": rec["rope_deltas"],
                    "top5": list(
                        zip(
                            rec["top32_token_ids"][:5],
                            rec["top32_logit_values"][:5],
                            rec["top32_token_strings"][:5],
                        )
                    ),
                    "greedy_token_ids": rec["greedy_token_ids"],
                    "greedy_text": rec["greedy_text"],
                }

        manifest_path = args.out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log(f"Wrote {manifest_path} in {time.monotonic() - t0:.2f}s")
    finally:
        # Cleanly free GPU memory before releasing sparkles_gpu_ctl lease
        if model is not None:
            del model
        if visual is not None:
            del visual
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        log("Cleaned up GPU memory cleanly.")


if __name__ == "__main__":
    main()
