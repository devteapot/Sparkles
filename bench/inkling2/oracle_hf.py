#!/usr/bin/env python3
"""Authoritative HuggingFace Reference Oracle for thinkingmachines/Inkling-2-Mini.

Runs unmodified transformers==5.26.0 Inkling2LoopForConditionalGeneration (native
dequantized NVFP4 L0..19 + MXFP8 L20..23 -> BF16) on GB10 (~54 GiB unified RAM).

Outputs saved to bench/inkling2/ref_logits/:
  - <prompt_id>.logits.bin : raw little-endian float32 [num_eval_positions, 200058]
  - manifest.json          : prompt IDs, token_ids, eval positions, ground-truth next tokens,
                             top-1/top-5 IDs & margins, 16-token cached greedy continuations,
                             and 48-logical-layer hidden-state checkpoints for exact parity debug.

Usage (always coordinate GPU access):
  python3 /tmp/sparkles_gpu_ctl.py acquire --track inkling2 --mem-gib 62 --desc "Inkling2 HF oracle" -- \
      .venv-ref/bin/python bench/inkling2/oracle_hf.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "Inkling-2-Mini"
DEFAULT_PROMPTS = ROOT / "bench" / "inkling2" / "prompts.json"
DEFAULT_OUT_DIR = ROOT / "bench" / "inkling2" / "ref_logits"


def get_mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def log(msg: str) -> None:
    gpu_gib = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    avail_gib = get_mem_available_gib()
    print(f"[{time.strftime('%H:%M:%S')}] {msg}  (gpu={gpu_gib:.2f} GiB, mem_avail={avail_gib:.2f} GiB)", flush=True)


def pick_eval_positions(num_tokens: int, max_evals: int = 16) -> list[int]:
    """Deterministic eval positions including early, mid, and final token (num_tokens - 1)."""
    if num_tokens <= max_evals:
        return list(range(num_tokens))
    pos = sorted(set(
        [0, 1, 2, 3, num_tokens - 4, num_tokens - 3, num_tokens - 2, num_tokens - 1]
        + [int(round(i * (num_tokens - 1) / (max_evals - 1))) for i in range(max_evals)]
    ))
    return [p for p in pos if 0 <= p < num_tokens]


def capture_layer_checkpoints(model, input_ids: torch.Tensor) -> dict:
    """Record exact FP32 hidden-state statistics & first-8 values across all 48 logical layer visits."""
    lm = model.model.language_model
    records = []
    handles = []

    def make_hook(tag: str, phys_idx: int):
        def hook(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            last = t[0, -1].detach().float().cpu()
            records.append({
                "visit": len(records),
                "tag": tag,
                "phys_layer": phys_idx,
                "l2": float(torch.linalg.vector_norm(last).item()),
                "rms": float(torch.sqrt((last * last).mean()).item()),
                "absmax": float(last.abs().max().item()),
                "head8": [round(float(x), 6) for x in last[:8].tolist()],
                "tail4": [round(float(x), 6) for x in last[-4:].tolist()],
            })
        return hook

    handles.append(lm.embed_tokens.register_forward_hook(make_hook("embed", -1)))
    for i, layer in enumerate(lm.layers):
        handles.append(layer.register_forward_hook(make_hook(f"layer_{i}", i)))
    handles.append(lm.norm.register_forward_hook(make_hook("final_norm", 99)))

    try:
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
            logits_last = out.logits[0, -1].detach().float().cpu()
    finally:
        for h in handles:
            h.remove()

    top10_v, top10_i = torch.topk(logits_last, 10)
    return {
        "num_tokens": int(input_ids.shape[1]),
        "checkpoints": records,
        "final_top10_ids": [int(x) for x in top10_i.tolist()],
        "final_top10_logits": [round(float(x), 6) for x in top10_v.tolist()],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--greedy-steps", type=int, default=16)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts_doc = json.loads(args.prompts.read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))

    t0 = time.perf_counter()
    log(f"Loading Inkling2LoopForConditionalGeneration from {args.model_dir} (BF16 on CUDA)...")
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        str(args.model_dir),
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    load_s = time.perf_counter() - t0
    log(f"Loaded model in {load_s:.2f}s")

    manifest = {
        "version": 1,
        "model_dir": str(args.model_dir),
        "vocab_size": 200058,
        "eos_token_id": 200006,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "prompts": [],
        "layer_checkpoints_prose": None,
        "swa_boundary_check": None,
    }

    for idx, p in enumerate(prompts_doc["standard_prompts"]):
        pid = p["id"]
        ids = p["token_ids"]
        eval_pos = pick_eval_positions(len(ids), max_evals=16)
        input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")

        if idx == 0:
            log(f"Capturing 48-logical-layer checkpoints for '{pid}' (T={len(ids)})...")
            manifest["layer_checkpoints_prose"] = capture_layer_checkpoints(model, input_ids)

        log(f"Running prefill logits + {args.greedy_steps}-step cached decode for '{pid}' (T={len(ids)}, evals={len(eval_pos)})...")
        with torch.no_grad():
            # Prefill with cache to capture both prompt logits AND verify incremental cached decode!
            out = model(input_ids=input_ids, use_cache=True)
            logits_all = out.logits[0].detach().float()  # [T, 200058]
            eval_logits = logits_all[eval_pos].cpu().numpy().astype(np.float32)

            # Save binary logits
            bin_path = args.out_dir / f"{pid}.logits.bin"
            eval_logits.tofile(str(bin_path))
            sha = hashlib.sha256(eval_logits.tobytes()).hexdigest()

            # Compute per-position reference summaries
            pos_summaries = []
            for row_i, pos in enumerate(eval_pos):
                row = torch.from_numpy(eval_logits[row_i])
                top5_v, top5_i = torch.topk(row, 5)
                next_tok = ids[pos + 1] if (pos + 1) < len(ids) else None
                pos_summaries.append({
                    "pos": pos,
                    "next_token": next_tok,
                    "top5_ids": [int(x) for x in top5_i.tolist()],
                    "top5_logits": [round(float(x), 5) for x in top5_v.tolist()],
                    "margin": round(float((top5_v[0] - top5_v[1]).item()), 5),
                })

            # Greedy decode steps using HF DynamicCache
            cache = out.cache
            next_id = int(logits_all[-1].argmax().item())
            gen_ids = [next_id]
            gen_step0_logits_top5 = pos_summaries[-1]["top5_ids"]
            step_logits_top1 = [next_id]
            for step in range(1, args.greedy_steps):
                if next_id == 200006:
                    break
                cur = torch.tensor([[next_id]], dtype=torch.long, device="cuda")
                step_out = model(input_ids=cur, cache=cache, use_cache=True)
                cache = step_out.cache
                next_id = int(step_out.logits[0, -1].float().argmax().item())
                gen_ids.append(next_id)
                step_logits_top1.append(next_id)

            del out, cache, logits_all
            torch.cuda.empty_cache()

        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        log(f"  {pid}: top1_last={gen_step0_logits_top5[0]} gen16={gen_ids[:8]} text={gen_text[:90]!r}")
        manifest["prompts"].append({
            "id": pid,
            "domain": p["domain"],
            "num_tokens": len(ids),
            "token_ids": ids,
            "eval_positions": eval_pos,
            "logits_file": bin_path.name,
            "logits_sha256": sha,
            "vocab_size": int(eval_logits.shape[1]),
            "positions": pos_summaries,
            "greedy_ids": gen_ids,
            "greedy_text": gen_text,
        })

    # Verify sliding-window boundary needle (swa_boundary_1500)
    swa_p = prompts_doc["long_context_prompts"][0]
    log(f"Running HF verification on '{swa_p['id']}' (T={swa_p['num_tokens']}, needle={swa_p['expected_needles']})...")
    with torch.no_grad():
        inp = torch.tensor([swa_p["token_ids"]], dtype=torch.long, device="cuda")
        out = model(input_ids=inp, use_cache=True)
        cache = out.cache
        nid = int(out.logits[0, -1].float().argmax().item())
        gids = [nid]
        for _ in range(47):
            if nid == 200006:
                break
            so = model(input_ids=torch.tensor([[nid]], dtype=torch.long, device="cuda"), cache=cache, use_cache=True)
            cache = so.cache
            nid = int(so.logits[0, -1].float().argmax().item())
            gids.append(nid)
        gtext = tokenizer.decode(gids, skip_special_tokens=False)
        found = all(code in gtext for code in swa_p["expected_needles"])
        log(f"  {swa_p['id']}: found={found} text={gtext[:120]!r}")
        manifest["swa_boundary_check"] = {
            "id": swa_p["id"],
            "num_tokens": swa_p["num_tokens"],
            "expected_needles": swa_p["expected_needles"],
            "greedy_ids": gids,
            "greedy_text": gtext,
            "found": found,
        }
        del out, cache
        torch.cuda.empty_cache()

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log(f"Done! Wrote {manifest_path} and {len(manifest['prompts'])} logit binaries.")


if __name__ == "__main__":
    main()
