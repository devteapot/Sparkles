#!/usr/bin/env python3
"""Authoritative HuggingFace BF16 Reference Oracle for Qwen/Qwen4-35B-A3B.

Runs the unmodified transformers==5.26.0 Qwen4MoeForCausalLM text model in native BF16 on GB10
while streaming the 40.96 GB PLE n-gram table directly from safetensors shards on demand
(keeping peak unified RAM around ~68 GiB out of 119.6 GiB, leaving ~50 GiB headroom).

Outputs saved to bench/ref_logits/:
  - <prompt_id>.logits.bin : raw little-endian float32 [num_eval_positions, 248320]
  - manifest.json          : prompt token IDs, eval positions, ground-truth next tokens,
                             top-1/top-5 reference IDs & margins, greedy continuations,
                             and layer-by-layer hidden state checksums/samples for parity debug.

Usage (always serialize heavy GPU jobs with flock):
  flock /tmp/qwen4_gpu.lock .venv-ref/bin/python bench/oracle_bf16.py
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

import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen4MoeConfig, Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "Qwen4-35B-A3B"
DEFAULT_PROMPTS = ROOT / "bench" / "prompts.json"
DEFAULT_OUT_DIR = ROOT / "bench" / "ref_logits"


def get_mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def get_process_rss_gib() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def log(msg: str) -> None:
    gpu_gib = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    avail_gib = get_mem_available_gib()
    rss_gib = get_process_rss_gib()
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}  (gpu={gpu_gib:.2f} GiB, rss={rss_gib:.2f} GiB, mem_avail={avail_gib:.2f} GiB)", flush=True)


class ShardedMmapPLEEmbedding(nn.Module):
    """Bit-exact replacement for nn.Embedding(160003584, 128) reading BF16 rows directly from
    the 128 safetensors shards via mmap page cache without materializing 40.96 GB in RAM."""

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
        # Dummy 1-element CPU tensor so `self.ngram_embedding.weight.device` in modeling_qwen4_moe.py works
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
        # Group lookups by shard to minimize handle switches
        by_shard: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for out_pos, row_id in enumerate(flat):
            shard_idx = row_id // self.rows_per_shard
            local_row = row_id % self.rows_per_shard
            by_shard[shard_idx].append((out_pos, local_row))

        out = torch.empty((len(flat), 128), dtype=torch.bfloat16, device="cpu")
        for shard_idx, items in by_shard.items():
            key, fname = self.shard_key_and_file[shard_idx]
            sl = self._get_handle(fname).get_slice(key)
            # Sort by local_row for OS page-cache locality
            items.sort(key=lambda x: x[1])
            for out_pos, local_row in items:
                out[out_pos] = sl[local_row : local_row + 1].squeeze(0)
        return out.view(*orig_shape, 128)


def load_text_only_bf16_model(model_dir: Path, device: str = "cuda") -> Qwen4MoeForCausalLM:
    """Load unmodified Qwen4MoeForCausalLM text trunk in BF16 on GPU with mmap PLE shards."""
    log("Loading Qwen4MoeConfig...")
    cfg = Qwen4MoeConfig.from_pretrained(str(model_dir))
    text_cfg = cfg.text_config
    text_cfg.dtype = torch.bfloat16

    with open(model_dir / "model.safetensors.index.json") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    log("Instantiating Qwen4MoeForCausalLM on meta device...")
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)

    # Replace meta rotary_emb with real materialized GPU buffers (non-persistent inv_freq)
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(text_cfg).to(device)

    # Replace meta PLE embedding with bit-exact sharded mmap lookup
    model.model.layers[1].ple.ple_embedding.ngram_embedding = ShardedMmapPLEEmbedding(model_dir, weight_map)

    # Group trunk keys by shard file so each safetensors file is opened only once
    model_sd_keys = set(model.state_dict().keys())
    by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for ck, fname in weight_map.items():
        if ck.startswith("model.visual.") or ck.startswith("mtp.") or ".ngram_embedding.shard_" in ck:
            continue
        mk = ck.replace("model.language_model.", "model.", 1) if ck.startswith("model.language_model.") else ck
        if mk not in model_sd_keys:
            raise KeyError(f"Unexpected checkpoint key {ck} -> {mk}")
        by_shard[fname].append((ck, mk))

    # Build direct module setter map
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

    loaded = 0
    total_keys = sum(len(v) for v in by_shard.values())
    log(f"Streaming {total_keys} BF16 text trunk tensors from {len(by_shard)} shards to {device}...")
    for shard_i, fname in enumerate(sorted(by_shard.keys()), start=1):
        avail = get_mem_available_gib()
        if avail < 10.0:
            raise RuntimeError(f"Aborting before OOM: MemAvailable dropped to {avail:.2f} GiB at shard {fname}")
        with safe_open(str(model_dir / fname), framework="pt", device=device) as f:
            for ck, mk in by_shard[fname]:
                t = f.get_tensor(ck)
                assign_tensor(model, mk, t)
                loaded += 1
        if shard_i % 6 == 0 or shard_i == len(by_shard):
            gc.collect()
            log(f"  loaded {loaded}/{total_keys} tensors ({shard_i}/{len(by_shard)} shards)")

    # Verify ZERO remaining meta parameters/buffers
    meta_left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if meta_left:
        raise RuntimeError(f"Unloaded meta tensors remain: {meta_left[:10]}")

    model.eval()
    torch.cuda.empty_cache()
    log("BF16 text model loaded cleanly with zero meta tensors.")
    return model


def tensor_stats(vec: torch.Tensor) -> dict:
    v = vec.detach().float().cpu().numpy().astype(np.float32)
    return {
        "dim": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std()),
        "l2_norm": float(np.linalg.norm(v)),
        "abs_max": float(np.max(np.abs(v))),
        "first16": [round(float(x), 6) for x in v[:16]],
        "last8": [round(float(x), 6) for x in v[-8:]],
        "sha256_f32": hashlib.sha256(v.tobytes()).hexdigest()[:16],
    }


def register_layer_probes(model: Qwen4MoeForCausalLM, capture: dict, target_positions: list[int]):
    """Attach lightweight forward hooks capturing intermediate hidden states at target_positions."""
    handles = []

    def make_hook(name: str):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            # t shape: [1, seq_len, dim]
            capture[name] = {}
            for pos in target_positions:
                if 0 <= pos < t.shape[1]:
                    capture[name][str(pos)] = tensor_stats(t[0, pos])
        return _hook

    handles.append(model.model.embed_tokens.register_forward_hook(make_hook("embed_tokens")))
    handles.append(model.model.layers[0].register_forward_hook(make_hook("layer_0_post_gdn")))
    handles.append(model.model.layers[1].ple.register_forward_hook(make_hook("layer_1_ple_delta")))
    handles.append(model.model.layers[1].register_forward_hook(make_hook("layer_1_post_ple_gdn")))
    handles.append(model.model.layers[3].register_forward_hook(make_hook("layer_3_post_qsa")))
    handles.append(model.model.layers[39].register_forward_hook(make_hook("layer_39_pre_final_mixer")))
    handles.append(model.model.hyper_connection_mixer.register_forward_hook(make_hook("post_final_mixer")))
    return handles


@torch.no_grad()
def greedy_generate(model: Qwen4MoeForCausalLM, prompt_ids: list[int], max_new_tokens: int, eos_ids: set[int]) -> tuple[list[int], torch.Tensor]:
    """Run BF16 cached greedy decoding and return (generated_token_ids, step0_logits_fp32)."""
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    cache = out.cache
    logits0 = out.logits[0, -1].float().cpu()
    next_tok = int(torch.argmax(logits0).item())
    gen = [next_tok]

    for _ in range(max_new_tokens - 1):
        if next_tok in eos_ids:
            break
        step_in = torch.tensor([[next_tok]], dtype=torch.long, device="cuda")
        out = model(input_ids=step_in, cache=cache, use_cache=True, logits_to_keep=1)
        cache = out.cache
        next_tok = int(torch.argmax(out.logits[0, -1].float()).item())
        gen.append(next_tok)

    del cache, out
    torch.cuda.empty_cache()
    return gen, logits0


@torch.no_grad()
def teacher_forced_eval(
    model: Qwen4MoeForCausalLM,
    token_ids: list[int],
    eval_positions: list[int],
    probe_positions: list[int],
) -> tuple[np.ndarray, dict]:
    """Single clean forward pass capturing exact FP32 [len(eval_positions), vocab] logits + layer probes."""
    capture: dict = {}
    handles = register_layer_probes(model, capture, probe_positions)
    try:
        input_ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
        keep_idx = torch.tensor(eval_positions, dtype=torch.long, device="cuda")
        out = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep_idx)
        logits_fp32 = out.logits[0].float().cpu().numpy().astype("<f4")
        del out
    finally:
        for h in handles:
            h.remove()
    torch.cuda.empty_cache()
    return logits_fp32, capture


def summarize_logits(logits_fp32: np.ndarray, token_ids: list[int], eval_positions: list[int]) -> dict:
    """Compute top-1, top-5, top1-top2 margin, and BF16 reference NLL at teacher-forced positions."""
    top1_ids = []
    top5_ids = []
    top1_margins = []
    ref_nlls = []
    gt_next_tokens = []
    for i, pos in enumerate(eval_positions):
        row = logits_fp32[i].astype(np.float64)
        # Top-5 via argpartition
        top5 = np.argpartition(row, -5)[-5:]
        top5 = top5[np.argsort(row[top5])[::-1]]
        top1_ids.append(int(top5[0]))
        top5_ids.append([int(x) for x in top5])
        top1_margins.append(float(row[top5[0]] - row[top5[1]]))
        if pos + 1 < len(token_ids):
            gt = int(token_ids[pos + 1])
            gt_next_tokens.append(gt)
            m = float(np.max(row))
            lse = m + math.log(float(np.sum(np.exp(row - m))))
            ref_nlls.append(float(lse - row[gt]))
        else:
            gt_next_tokens.append(-1)
            ref_nlls.append(None)

    valid_nlls = [x for x in ref_nlls if x is not None]
    mean_nll = float(np.mean(valid_nlls)) if valid_nlls else None
    return {
        "top1_ids": top1_ids,
        "top5_ids": top5_ids,
        "top1_margins": [round(x, 6) for x in top1_margins],
        "gt_next_tokens": gt_next_tokens,
        "ref_nlls": [round(x, 6) if x is not None else None for x in ref_nlls],
        "mean_ref_nll": round(mean_nll, 6) if mean_nll is not None else None,
        "ref_ppl": round(math.exp(mean_nll), 6) if mean_nll is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture authoritative BF16 HF reference logits for Qwen4-35B-A3B")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--greedy-tokens", type=int, default=48)
    parser.add_argument("--skip-qsa-boundary", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.prompts) as f:
        prompts_doc = json.load(f)

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    eos_ids = set(prompts_doc.get("gen_eos_token_ids", [248046, 248044]))

    t0 = time.monotonic()
    model = load_text_only_bf16_model(args.model_dir, device="cuda")
    load_s = time.monotonic() - t0
    log(f"Model ready in {load_s:.1f}s")

    # Select 3 diverse short prompts + the 2503-token QSA boundary prompt
    std_by_id = {p["id"]: p for p in prompts_doc["standard_prompts"]}
    long_by_id = {p["id"]: p for p in prompts_doc["long_context_prompts"]}
    short_ids = ["prose", "code_cuda", "tool_json"]

    manifest = {
        "version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_dir": str(args.model_dir),
        "vocab_size": int(prompts_doc["vocab_size"]),
        "dtype": "bfloat16",
        "logits_dtype": "float32",
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "prompts": [],
    }

    for pid in short_ids:
        p = std_by_id[pid]
        prompt_ids = p["token_ids"]
        L = len(prompt_ids)
        log(f"Running greedy generation ({args.greedy_tokens} tok) for '{pid}' (prompt_len={L})...")
        t1 = time.monotonic()
        gen_ids, step0_logits_cached = greedy_generate(model, prompt_ids, args.greedy_tokens, eos_ids)
        gen_text = tok.decode(gen_ids, skip_special_tokens=False)
        log(f"  generated {len(gen_ids)} tokens in {time.monotonic() - t1:.2f}s | preview: {gen_text[:100]!r}")

        # Teacher-forced sequence = prompt_ids + first 16 generated tokens
        n_cont = min(16, len(gen_ids))
        eval_seq = prompt_ids + gen_ids[:n_cont]
        start_pos = max(0, L - 16)
        eval_positions = list(range(start_pos, len(eval_seq)))
        probe_positions = [0, L - 1]

        log(f"Running teacher-forced oracle pass for '{pid}' (seq={len(eval_seq)}, eval_pos={len(eval_positions)})...")
        logits_fp32, layer_probes = teacher_forced_eval(model, eval_seq, eval_positions, probe_positions)

        # Cross-check cached step-0 logits vs teacher-forced logits at position L-1
        idx_last_prompt = eval_positions.index(L - 1)
        cache_diff = float(np.max(np.abs(logits_fp32[idx_last_prompt] - step0_logits_cached.numpy())))
        log(f"  cached-vs-tf max_abs_diff at pos {L-1}: {cache_diff:.6e}")

        bin_name = f"{pid}.logits.bin"
        bin_path = args.out_dir / bin_name
        logits_fp32.tofile(bin_path)

        summary = summarize_logits(logits_fp32, eval_seq, eval_positions)
        manifest["prompts"].append({
            "id": pid,
            "domain": p["domain"],
            "prompt_len": L,
            "eval_seq_len": len(eval_seq),
            "eval_token_ids": eval_seq,
            "eval_positions": eval_positions,
            "logits_file": bin_name,
            "logits_shape": list(logits_fp32.shape),
            "logits_sha256": hashlib.sha256(logits_fp32.tobytes()).hexdigest(),
            "cache_vs_tf_max_abs_diff": round(cache_diff, 8),
            "greedy_gen_ids": gen_ids,
            "greedy_gen_text": gen_text,
            "summary": summary,
            "layer_probes": layer_probes,
        })

    if not args.skip_qsa_boundary:
        p = long_by_id["qsa_boundary_2500"]
        prompt_ids = p["token_ids"]
        L = len(prompt_ids)
        log(f"Running QSA dense->sparse boundary oracle for '{p['id']}' (len={L}, needle={p['expected_needles']})...")
        # Exact dense->sparse boundary positions [2046..2055] + tail [L-6..L-1]
        eval_positions = list(range(2046, 2056)) + list(range(L - 6, L))
        probe_positions = [0, 2050, 2051, L - 1]

        t1 = time.monotonic()
        logits_fp32, layer_probes = teacher_forced_eval(model, prompt_ids, eval_positions, probe_positions)
        log(f"  teacher-forced 2503-tok pass done in {time.monotonic() - t1:.2f}s")

        # Also generate 32 greedy tokens to verify BF16 retrieves the needle across the sparse boundary!
        t2 = time.monotonic()
        gen_ids, step0_logits_cached = greedy_generate(model, prompt_ids, 32, eos_ids)
        gen_text = tok.decode(gen_ids, skip_special_tokens=False)
        found = [c for c in p["expected_needles"] if c in gen_text]
        cache_diff = float(np.max(np.abs(logits_fp32[-1] - step0_logits_cached.numpy())))
        log(f"  greedy 32 tok in {time.monotonic() - t2:.2f}s | needles found: {len(found)}/{len(p['expected_needles'])} ({found}) | text: {gen_text[:120]!r}")

        bin_name = f"{p['id']}.logits.bin"
        bin_path = args.out_dir / bin_name
        logits_fp32.tofile(bin_path)

        summary = summarize_logits(logits_fp32, prompt_ids, eval_positions)
        manifest["prompts"].append({
            "id": p["id"],
            "domain": p["domain"],
            "prompt_len": L,
            "eval_seq_len": L,
            "eval_token_ids": prompt_ids,
            "eval_positions": eval_positions,
            "logits_file": bin_name,
            "logits_shape": list(logits_fp32.shape),
            "logits_sha256": hashlib.sha256(logits_fp32.tobytes()).hexdigest(),
            "cache_vs_tf_max_abs_diff": round(cache_diff, 8),
            "expected_needles": p["expected_needles"],
            "found_needles": found,
            "greedy_gen_ids": gen_ids,
            "greedy_gen_text": gen_text,
            "summary": summary,
            "layer_probes": layer_probes,
        })

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    log(f"Saved oracle manifest to {manifest_path} ({len(manifest['prompts'])} prompts).")


if __name__ == "__main__":
    main()
