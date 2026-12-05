# Continuous Batching, Chunked Prefill & Disconnect Cancel

## Sub-features

- Concurrent multi-client streaming SSE (`c4+`) sharing CUDA-Graph batched decode (`B=1..max_batch`) with dynamic slot join/leave and no cross-slot contamination.
- Two-speed adaptive prefill quantum (`solo` >= 1024–2048 tokens when idle, `mixed` `--prefill-quantum` 128–512 tokens with decode-priority round-robin when decodes are active).
- Paged KV pool accounting (`kv_pages_used <= kv_pages_total`) and refcounted sharing.
- Mid-stream client TCP disconnect detection (`is_client_disconnected` during `pop_event_for`) cancelling the orphaned slot cleanly so subsequent requests succeed without leaking slots or KV pages.

## How to get to it (user POV)

Multiple clients open concurrent streaming SSE requests (including staggered arrivals where a long prompt arrives while other requests are decoding). All clients stream valid, coherent, independent responses concurrently with aggregate throughput scaling well above single-user decode. If a client abruptly closes its TCP socket mid-generation, the server cancels that slot and remains healthy for subsequent requests.

## Driving it with scripts/drive.py

```bash
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --feature concurrency-batching \
  --evidence-dir "${EVIDENCE_DIR}"
```

Observable end state recorded in `${EVIDENCE_DIR}/concurrency-batching.json`:
1. Four concurrent SSE `/v1/chat/completions` requests (`max_tokens: 96`, `enable_thinking: false`) all terminate with `data: [DONE]`, non-empty coherent output, and aggregate throughput > 100 tok/s on GB10.
2. One intentionally aborted client opens a streaming request (`max_tokens: 256`), reads the first SSE chunk, and immediately closes its socket; within 2 s, `/health` reports `active_slots == 0`, `decoding_slots == 0`, and a follow-up request succeeds normally.

## Gotchas

- Aggregate throughput depends on `--max-batch` (must be >= 4 for the `c4` drive) and GPU contention; always hold `/tmp/qwen4_gpu.lock` so another GPU workload does not skew latency/throughput numbers.
- After requests finish cleanly, `kv_pages_used` stays non-zero because warm IDLE slots and bounded hybrid prefix checkpoints retain their pages until evicted (LRU). `active_slots == 0` is the right indicator that no request is stuck running.
