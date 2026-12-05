# Raw Completions & On-GPU Radix Sampler

## Sub-features

- `POST /v1/completions` with UTF-8 string `prompt` (`allow_special=false` uniformly on cold path and byte-suffix cache hits) OR integer token-ID array `prompt`.
- Explicit non-chat decoding (`split_think=false`): `<think>` and `</think>` tokens and any text inside them are returned verbatim in `choices[0].text` (never silently dropped into a hidden reasoning field).
- Optional `echo: true` prepending the original prompt string to the output.
- 100% on-GPU multi-CTA radix sampler supporting `temperature`, `top_k`, `min_p`, `top_p`, and slot-independent deterministic 64-bit `seed` (including large 64-bit integer seeds parsed without `double` precision loss).

## How to get to it (user POV)

A client calls `POST /v1/completions` with a raw text prompt or token-ID array and stochastic sampling parameters (`temperature`, `top_k`, `min_p`, `top_p`, `seed`). Repeated calls with the same `seed` produce bit-for-bit identical text; calls with different seeds produce varied samples; raw prompts or token-ID completions that include `<think>` preserve all generated text in `choices[0].text`.

## Driving it with scripts/drive.py

```bash
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --feature sampling-completions \
  --evidence-dir "${EVIDENCE_DIR}"
```

Observable end state recorded in `${EVIDENCE_DIR}/sampling-completions.json`:
1. Two non-streaming `/v1/completions` calls with `temperature: 0.7`, `top_k: 20`, `top_p: 0.9`, `min_p: 0.05`, and a 64-bit `seed` (`9007199254740993`, > 2^53) return identical `choices[0].text`.
2. A third call with a different `seed` (`9007199254740994`) succeeds and validates 64-bit seed precision (not collapsed by IEEE-754 double rounding).
3. A token-ID array prompt (`"prompt": [785, 3691, ...]`) succeeds with HTTP `200` and `usage.prompt_tokens == len(prompt)`.
4. Streaming `/v1/completions` (`"stream": true`, `"echo": true`) emits SSE text chunks starting with the echoed prompt and terminates cleanly with `[DONE]`.

## Gotchas

- `seed` is validated strictly as a 64-bit integer; floating-point values like `123.5` are rejected with HTTP `400`.
- `top_p` must be in `(0, 1]`, `min_p` in `[0, 1)`, and `temperature` in `[0, 100]`.
