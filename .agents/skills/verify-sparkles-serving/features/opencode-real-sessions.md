# Real OpenCode Sessions (Multi-Turn & Concurrent)

## Sub-features

- Real `opencode v2.4.5` (`@ai-sdk/openai-compatible`) integration against `build/sparkles_server` over `http://127.0.0.1:<port>/v1`.
- Real multi-turn session continuation (`opencode run --session <sid>`) proving OpenCode's AI SDK parses Sparkles SSE deltas, `<think>` reasoning, `finish_reason`, and `usage.prompt_tokens_details.cached_tokens` (reported natively as `tokens.cache.read`).
- Concurrent real OpenCode sessions (3 independent `opencode run --standalone --archived` processes in parallel) exercising continuous batching, chunked prefill, and paged KV isolation end-to-end through a real coding-agent harness.

## How to get to it (user POV)

A developer configures an OpenCode custom OpenAI-compatible provider pointing `baseURL` to `http://127.0.0.1:<port>/v1` with `"tool_call": true` and `"reasoning": true`, runs interactive or scripted agentic `opencode run` sessions (invoking real tools such as `read`, `grep`, `glob`, `edit`, and `shell`), continues a session with `--session <id>` to benefit from prefix caching (`cache.read > 0`), and runs multiple parallel OpenCode sessions against the same local Sparkles server without timeouts, framing errors, or cross-session leakage.

## Driving it with scripts/drive.py

```bash
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --feature opencode-sessions \
  --evidence-dir "${EVIDENCE_DIR}"
```

Observable end state recorded in `${EVIDENCE_DIR}/opencode-sessions.json`:
1. Agentic tool-calling OpenCode session (`--agent reader`, `read` tool enabled) invokes the real `read` tool via Qwen4 streaming partial-JSON `delta.tool_calls` and returns the grounded secret token from `secret_code.txt`.
2. Single OpenCode Turn 1 (`19 * 21`) exits `0`, emits valid JSON event stream ending in `step_finish` (`reason == "stop"`), and produces `"399"`.
3. OpenCode Turn 2 (`--session <sid>`, add 1) exits `0`, produces `"400"`, natively reports `tokens.cache.read >= 300`, and `/health` shows `prefix_cache_hits` incremented.
4. Three concurrent OpenCode sessions launched in parallel (`11 * 12 = 132`, `13 * 14 = 182`, `15 * 16 = 240`) all exit `0`, return their exact independent answers (`132`, `182`, `240`) with zero cross-session corruption, and leave `/health` at `active_slots == 0`.

## Gotchas

- Requires the `opencode` CLI binary (`~/.opencode/bin/opencode` or `opencode` in `PATH`).
- Full OpenAI `tools`/`tool_choice`/`delta.tool_calls`/`role: "tool"` support is live in `sparkles_server`: configure `"tool_call": true` on the model entry in `opencode.json` and enable real OpenCode coding tools (`read`, `grep`, `glob`, `edit`, `shell`) with `--auto` + `"permission": "allow"` for non-interactive runs. For full multi-file coding-agent stress & baseline trace-diff verification (`burst`, `128k`, `256k`, `1m`), use `--feature opencode-stress` (see [`opencode-stress.md`](opencode-stress.md)).
- Always launch `sparkles_server` with `--max-ctx >= 8192` when driving OpenCode (OpenCode's default system prompt + agent instructions add ~400–1200 tokens per session).
- Always pass `--standalone --archived` to `opencode run` so verification sessions stay isolated from any background OpenCode daemon and don't clutter the user's session list.
