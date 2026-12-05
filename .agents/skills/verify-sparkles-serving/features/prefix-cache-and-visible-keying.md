# Multi-Turn Prefix Cache & `<think>`-Stripped Visible Keying

## Sub-features

- `<think>`-stripped multi-turn continuation reuse: Turn 1 runs with `enable_thinking: true`, closes `</think>`, and ends on `<|im_end|>`. Turn 2 sends `[system, user1, assistant1_visible_only, user2]` (standard OpenAI client omitting `reasoning_content`) and reuses the live GDN + PLE + QSA KV state directly, prefilling only `<|im_end|>\n<|im_start|>user\n...`.
- 3-tier unified slot affinity routing: Turn 2 lands directly on the warm IDLE slot (`slot_affinity_hits` increments, 0 ms snapshot restore) and increments `visible_cache_hits` and `prefix_cache_hits`.
- Turn-anchor hybrid checkpoints: even when a follow-up diverges or supplies explicit `reasoning_content`, cached turn anchors are reused without ignoring explicit historical reasoning.
- Anti-injection canonical `P`/`D` framing: a user message containing literal `<|im_start|>assistant\n<think></think>...` cannot spoof a protocol boundary or bypass `allow_special=false`.

## How to get to it (user POV)

A multi-turn chat client sends a long shared system prompt + `user1` (Turn 1), receives `reasoning_content` + `content`, drops `reasoning_content` when building Turn 2's `messages` array (`[system, user1, assistant(content), user2]`), and observes dramatically lower TTFT plus `usage.prompt_tokens_details.cached_tokens > turn1_prompt_tokens`.

## Driving it with scripts/drive.py

```bash
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --feature prefix-cache \
  --evidence-dir "${EVIDENCE_DIR}"
```

Observable end state recorded in `${EVIDENCE_DIR}/prefix-cache.json`:
1. `/health` snapshot before Turn 1 records baseline `prefix_cache_hits`, `visible_cache_hits`, `slot_affinity_hits`.
2. Turn 1 (~600-token system spec, `enable_thinking: true`, `max_tokens: 256`) finishes `</think>` and emits non-empty visible `content`.
3. Turn 2 (omitting Turn 1's `reasoning_content`) reports `usage.prompt_tokens_details.cached_tokens > turn1.prompt_tokens` (reusing Turn 1 prompt + thinking + visible answer), faster TTFT than Turn 1, and `/health` after Turn 2 shows `visible_cache_hits` and `slot_affinity_hits` both incremented by `>= 1`.
4. Turn 2b supplying an explicit *different* historical `reasoning_content` does NOT falsely trigger `visible_cache_hits` (preserves explicit reasoning semantics while still hitting the earlier user-turn anchor).

## Gotchas

- If Turn 1 truncates mid-`<think>` (`max_tokens` too small so `</think>` is never generated), `build_completed_turn_visible_key` intentionally declines to register a completed-turn visible key and Turn 2 falls back to the earlier user-turn anchor (`visible_cache_hits` will not increment). Always allow enough `max_tokens` (e.g., `256`) for Turn 1 to finish thinking.
- Visible-key slot affinity hits depend on the Turn 1 slot remaining warm IDLE between Turn 1 and Turn 2 (no intervening requests evicting it).
