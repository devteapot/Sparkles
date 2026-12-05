# Sparkles Serving Engine — Feature Map

User-facing verification map for `build/sparkles_server`. Each file describes one feature from the API client's point of view, how to drive it with `scripts/drive.py`, what observable evidence proves it works, and known gotchas.

| Feature | `--feature` flag | Doc | Primary Endpoints / Paths |
|---|---|---|---|
| Streaming Chat SSE & `<think>` Separation | `chat-sse` | [chat-sse-and-thinking.md](chat-sse-and-thinking.md) | `POST /v1/chat/completions` (`stream=true/false`, `enable_thinking`, `stop`) |
| Multi-Turn Prefix Cache & `<think>`-Stripped Visible Keying | `prefix-cache` | [prefix-cache-and-visible-keying.md](prefix-cache-and-visible-keying.md) | `POST /v1/chat/completions` multi-turn, `GET /health` cache counters |
| Qwen4 Tool Calling & Streaming Partial JSON Deltas | `tool-calling` | [tool-calling.md](tool-calling.md) | `POST /v1/chat/completions` (`tools`, `tool_choice`, `delta.tool_calls`, `role="tool"`) |
| Raw Completions & On-GPU Radix Sampler | `sampling-completions` | [sampling-and-completions.md](sampling-and-completions.md) | `POST /v1/completions` (string & token IDs, `seed`, `top_k`, `min_p`, `top_p`, `temperature`) |
| Continuous Batching, Chunked Prefill & Disconnect Cancel | `concurrency-batching` | [continuous-batching-and-interleaving.md](continuous-batching-and-interleaving.md) | Concurrent `POST /v1/chat/completions` SSE (`c4+`), mid-stream client disconnect |
| Protocol Validation, Tool Rejection & Clean Lifecycle | `protocol-hardening` | [protocol-validation-and-lifecycle.md](protocol-validation-and-lifecycle.md) | Chunked HTTP, malformed framing/JSON/UTF-8, schema validation, `SIGTERM` exit=0 |
| Real OpenCode Sessions (Multi-Turn & Concurrent) | `opencode-sessions` | [opencode-real-sessions.md](opencode-real-sessions.md) | Real `opencode run --standalone` agentic `read` tool, `--session` multi-turn cache hit, & 3 concurrent sessions |
| Real-World OpenCode E2E Stress & Baseline Trace-Diff Suite | `opencode-stress` | [opencode-stress.md](opencode-stress.md) | 4 coding-agent tiers (`burst`, `128k`, `256k`, `1m`), real `read`/`grep`/`edit`/`shell` tools, `unittest` grading, & vLLM/SGLang/base trace-diff |
