# Streaming Chat SSE & `<think>` Separation

## Sub-features

- `POST /v1/chat/completions` streaming SSE (`"stream": true`): initial role delta (`delta.role == "assistant"`), incremental `delta.reasoning_content` (inside `<think>...</think>`), incremental `delta.content` (after `</think>`), final finish chunk with `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`), and terminating `data: [DONE]`.
- `POST /v1/chat/completions` non-streaming (`"stream": false`): returns complete `choices[0].message.content`, optional `choices[0].message.reasoning_content`, `finish_reason`, and `usage`.
- `enable_thinking: false` (or `reasoning_effort: "off"`): prefills `<think></think>` so the model answers directly into `content` without emitting `reasoning_content`.
- Non-leaking `stop` sequences (string or array of strings): generation stops cleanly with `finish_reason == "stop"` and the stop sequence itself never appears in emitted `content`.
- Valid RFC 3629 UTF-8 across multi-byte token boundaries and clean JSON escaping.

## How to get to it (user POV)

An OpenAI-compatible client sends `POST /v1/chat/completions` with `messages`, `max_tokens`, `temperature`, `enable_thinking`, optional `stop`, and `stream: true|false`. The client parses `data: <json>\n\n` SSE frames until `data: [DONE]` (streaming) or a single JSON object (non-streaming), expecting reasoning tokens separated into `reasoning_content`, final answer in `content`, valid UTF-8 JSON throughout, and stop sequences stripped cleanly.

## Driving it with scripts/drive.py

```bash
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --feature chat-sse \
  --evidence-dir "${EVIDENCE_DIR}"
```

Observable end state recorded in `${EVIDENCE_DIR}/chat-sse.json`:
1. Streaming thinking chat (`17 * 23`, `enable_thinking: true`, `temperature: 0.0`, `max_tokens: 160`) returns HTTP `200`, valid SSE framing ending in `[DONE]`, non-empty `reasoning_content` and `content` containing `391`, and `usage.completion_tokens > 0`.
2. Non-streaming `enable_thinking: false` with `stop: ["5"]` returns HTTP `200`, `finish_reason == "stop"`, empty/absent `reasoning_content`, and `"5" not in content`.
3. Every SSE frame and non-streaming response body decodes strictly as UTF-8 and parses as valid JSON.

## Gotchas

- `max_tokens` must be large enough (>= 160 for math reasoning) when `enable_thinking: true`; if generation hits `max_tokens` while still inside `<think>`, `content` will legitimately be empty and `finish_reason` will be `"length"`.
- Multi-character `stop` sequences hold back up to `max_stop_len - 1` characters in `StreamTextDecoder` until the next token or EOF, which adds tiny trailing-byte buffering only while matching a potential stop prefix.
