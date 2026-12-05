# Protocol Validation, Tool Rejection & Clean Lifecycle

## Sub-features

- Strict HTTP/1.1 framing: valid chunked `Transfer-Encoding: chunked` requests succeed; conflicting `Content-Length` + `Transfer-Encoding` returns HTTP `400`; malformed hex chunk sizes or missing CRLF chunk terminators return HTTP `400`.
- Strict RFC 8259 JSON & UTF-8 validation: lone UTF-16 surrogates (`\uD800`), invalid UTF-8 bytes, trailing garbage, out-of-range numeric parameters, and out-of-range integer token IDs in `/v1/completions` return HTTP `400`.
- Explicit rejection of unsupported tool-call schemas: requests with `tools`, `functions`, `tool_choice`, `tool_calls`, or `role: "tool"` return HTTP `400` with a clear error message instead of silently losing tool structure.
- Unknown routes return HTTP `404`; `OPTIONS` CORS preflight returns HTTP `204`.
- Clean `SIGTERM` lifecycle: `cleanup.sh` sends `SIGTERM` to the tracked PID and observes clean exit code `0` with no hung workers.

## How to get to it (user POV)

Clients sending valid chunked HTTP requests work transparently, while malformed requests, unsupported tool-calling payloads, invalid JSON/UTF-8, or bad parameter ranges receive structured JSON `{"error": {"message": ..., "type": ...}}` responses with appropriate `4xx` HTTP status codes and never crash or wedge the server.

## Driving it with scripts/drive.py

```bash
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --feature protocol-hardening \
  --evidence-dir "${EVIDENCE_DIR}"
```

Observable end state recorded in `${EVIDENCE_DIR}/protocol-hardening.json`:
1. Valid HTTP/1.1 `Transfer-Encoding: chunked` `POST /v1/completions` returns HTTP `200`.
2. Conflicting `Content-Length` + `Transfer-Encoding: chunked` raw TCP request returns HTTP `400`.
3. `POST /v1/chat/completions` with `"tools": [...]` returns HTTP `400`.
4. `POST /v1/chat/completions` with `"role": "tool"` returns HTTP `400`.
5. `POST /v1/completions` with lone UTF-16 surrogate (`\uD800`) returns HTTP `400`.
6. `POST /v1/completions` with out-of-range token ID `[9999999]` returns HTTP `400`.
7. `POST /v1/chat/completions` with non-integer `seed: 1.5` or `top_p: 0.0` returns HTTP `400`.
8. `GET /v1/unknown` returns HTTP `404` and `OPTIONS /v1/chat/completions` returns HTTP `204`.
9. Post-drive `doctor.py` still passes (none of the adversarial inputs wedged or crashed the server).

## Gotchas

- Raw socket framing tests (conflicting `Content-Length` + `Transfer-Encoding`, chunked requests) bypass Python `urllib` (which normalizes headers) and use raw `socket.create_connection` so the exact wire bytes hit `read_http_request` in `src/sparkles_server.cpp`.
- Clean `SIGTERM` exit code (`0`) is verified and recorded by `scripts/cleanup.sh` into `${EVIDENCE_DIR}/shutdown.json`.
