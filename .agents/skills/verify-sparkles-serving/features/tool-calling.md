# Feature: Qwen4 Tool Calling & Streaming Partial JSON Deltas

## What It Covers
- OpenAI `tools` + `tool_choice` (`"auto"`, `"none"`, `"required"`, named function) + assistant `tool_calls` + `role: "tool"` messages (with `tool_call_id` reordering matching `encoding_qwen4.py`).
- Streaming partial JSON `delta.tool_calls` chunks (opening chunk with `id`/`name`/`type="function"`, followed by incremental JSON-escaped `arguments` fragments as `<parameter=...>` values stream token-by-token).
- `finish_reason: "tool_calls"` on both streaming SSE and non-streaming JSON responses.
- Multi-turn tool-result continuation hitting the cached GDN+PLE+KV slot via visible-transcript keying + verified `tool_call_id -> raw XML` replay map.
- `--chat-template <path.jinja>` real C++17 Jinja chat template support.

## Verification Command
```bash
python3 .agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "${URL}" --feature tool-calling --evidence-dir "${EVIDENCE_DIR}"
```

## Success Criteria
1. Streaming request with `tools` emits `delta.tool_calls` with `>= 2` incremental argument chunks, valid assembled JSON arguments, and `finish_reason == "tool_calls"`.
2. Turn 2 sending `assistant(tool_calls)` + `role: "tool"` result yields a grounded final answer AND `visible_cache_hits` delta `>= 1` (`cached_tokens > 0`).
3. Non-streaming tool call returns `message.tool_calls` + `finish_reason == "tool_calls"`.
4. `tool_choice: "none"` suppresses tool calls (`finish_reason == "stop"`, no `tool_calls`).
