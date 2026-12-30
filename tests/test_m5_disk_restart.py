#!/usr/bin/env python3
"""M5 disk-cache E2E: replay a new turn without the assistant's reasoning.

Run with the same --server and --model as test_m5_serving.py. Set TMPDIR
on the disk to test. Launches three servers sequentially, not concurrently.
"""

import argparse
import shlex
import tempfile
from pathlib import Path

from test_m5_serving import (
    DEFAULT_MODEL,
    DEFAULT_SERVER,
    assert_no_structural_leak,
    build_shared_system_prompt,
    http_get_json,
    http_post_sse,
    launch_server,
    stop_server,
)


def run(args: argparse.Namespace, directory: Path) -> None:
    # Only the seed and restore processes share a directory. Never let the
    # control write the follow-up itself into the cache under test.
    messages = [
        {"role": "system", "content": build_shared_system_prompt() * args.repeats},
        {"role": "user", "content": "What is the project codename? Reply with just the codename."},
    ]
    for phase in ("seed", "cold", "restore"):
        cache = directory / ("control" if phase == "cold" else "shared")
        cache.mkdir(exist_ok=True)
        proc, base, before = launch_server(
            args.server, args.model, 0, args.max_batch, args.max_ctx,
            shlex.split(args.extra_args) + ["--kv-disk-dir", str(cache), "--kv-disk-max-gb", "2"],
        )
        try:
            assert before["kv_disk_enabled"], "disk cache not enabled"
            assert before["total_requests"] == 0, "expected a fresh server"
            if phase == "restore":
                assert before["kv_disk_entries"] > 0, "no saved checkpoints discovered after restart"
            else:
                assert before["kv_disk_entries"] == 0, "expected an empty directory"
            result = http_post_sse(f"{base}/v1/chat/completions", {
                "messages": messages, "temperature": 0.0, "max_tokens": 512,
                "reasoning_effort": "low", "preserve_thinking": False,
            })
            after = http_get_json(f"{base}/health")
        finally:
            rc, _ = stop_server(proc)
        assert rc == 0, f"{phase}: unclean shutdown ({rc})"
        assert result["saw_done"] and result["finish_reason"] == "stop", phase
        text = result["content"].strip()
        assert_no_structural_leak(text, phase)
        usage = result["usage"]
        tokens = usage["prompt_tokens"]
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        hits = after["kv_disk_hits"] - before["kv_disk_hits"]
        print(f"{phase}: {cached}/{tokens} cached, disk hits={hits}, "
              f"TTFT={result['ttft_ms']:.1f} ms, restore={after['kv_disk_restore_ms_last']} ms")
        if phase != "restore":
            assert hits == 0 and cached == 0, f"{phase}: unexpected reuse"
        if phase == "seed":
            assert "ORION-731" in text, text
            assert result["reasoning_content"].strip(), "no reasoning to strip"
            seed_total = tokens + usage["completion_tokens"]
            messages.extend([
                {"role": "assistant", "content": text},
                {"role": "user", "content": "What is the cluster region? Reply with just the region."},
            ])
        elif phase == "cold":
            assert "eu-north-2" in text, text
            cold_text = text
        else:
            assert hits == 1, "no disk restore on the stripped follow-up"
            # A visible-key match restores the full turn, including reasoning the
            # client omitted. Effective prompt length can differ from cold. As in
            # the MTP EOS test, allow two tokens for the stop boundary.
            assert after["visible_cache_hits"] == before["visible_cache_hits"] + 1
            assert seed_total - 2 <= cached <= seed_total and cached < tokens, (seed_total, cached, tokens)
            assert text == cold_text, (text, cold_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-batch", type=int, default=4)
    parser.add_argument("--max-ctx", type=int, default=16384)
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--repeats", type=int, default=1, help="Copies of the synthetic system ledger")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with tempfile.TemporaryDirectory(prefix="m5-restart-") as tmp:
        run(args, Path(tmp))
