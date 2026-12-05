# Real OpenCode Sessions (Multi-Turn & Concurrent)

## Sub-features

- Real `opencode v2.4.5` (`@ai-sdk/openai-compatible`) integration against `build/sparkles_server` over `http://127.0.0.1:<port>/v1`.
- Real multi-turn session continuation (`opencode run --session <sid>`) proving OpenCode's AI SDK parses Sparkles SSE deltas, `<think>` reasoning, `finish_reason`, and `usage.prompt_tokens_details.cached_tokens` (reported natively as `tokens.cache.read`).
- Concurrent real OpenCode sessions (3 independent `opencode run --standalone --archived` processes in parallel) exercising continuous batching, chunked prefill, and paged KV isolation end-to-end through a real coding-agent harness.

## How to get to it (user POV)

A developer configures an OpenCode custom OpenAI-compatible provider pointing `baseURL` to `http://127.0.0.1:<port>/v1` with a chat-only agent (`tools: { "*": false }`), runs interactive or scripted `opencode run` sessions, continues a session with `--session <id>` to benefit from prefix caching (`cache.read > 0`), and runs multiple parallel OpenCode sessions against the same local Sparkles server without timeouts, framing errors, or cross-session leakage.

## Driving it with scripts/drive.py

```bash
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --feature opencode-sessions \
  --evidence-dir "${EVIDENCE_DIR}"
```

Observable end state recorded in `${EVIDENCE_DIR}/opencode-sessions.json`:
1. Single OpenCode Turn 1 (`19 * 21`) exits `0`, emits valid JSON event stream ending in `step_finish` (`reason == "stop"`), and produces `"399"`.
2. OpenCode Turn 2 (`--session <sid>`, add 1) exits `0`, produces `"400"`, natively reports `tokens.cache.read >= 350`, and `/health` shows `prefix_cache_hits` incremented.
3. Three concurrent OpenCode sessions launched in parallel (`11 * 12 = 132`, `13 * 14 = 182`, `15 * 16 = 240`) all exit `0`, return their exact independent answers (`132`, `182`, `240`) with zero cross-session corruption, and leave `/health` at `active_slots == 0`.

## Gotchas

- Requires the `opencode` CLI binary (`~/.opencode/bin/opencode` or `opencode` in `PATH`).
- Because `/v1/chat/completions` explicitly rejects unsupported `tools` definitions with HTTP `400`, the temporary `opencode.json` configures a primary `chat` agent with `"tools": { "*": false }` and `tool_call: false` on the model entry. Full Qwen4 tool-calling protocol + `tool_call_id -> raw text` replay map is tracked as a follow-up autoresearch sprint.
- Always launch `sparkles_server` with `--max-ctx >= 8192` when driving OpenCode (OpenCode's default system prompt + agent instructions add ~400–1200 tokens per session).
- Always pass `--standalone --archived` to `opencode run` so verification sessions stay isolated from any background OpenCode daemon and don't clutter the user's session list.
