---
name: verify-sparkles-serving
description: >-
  End-to-end behavioral verification skill for the Sparkles Serving Engine
  (build/sparkles_server OpenAI HTTP/SSE API on NVIDIA DGX Spark GB10).
  Use after changing src/sparkles_server.cpp, src/sparkles_scheduler.{h,cpp},
  src/qwen4_bpe.{h,cpp}, src/sparkles_json.h, src/kernels_sampler.cu, or paged
  KV / hybrid prefix-cache engine code to prove live serving behavior and
  capture reproducible evidence.
---

# Verify Sparkles Serving Engine

Drive the real `build/sparkles_server` binary over HTTP/1.1 + SSE the way an OpenAI client does, verify behavioral invariants that a single logits check cannot catch (SSE framing, `<think>` separation, `<think>`-stripped multi-turn visible-key prefix hits, deterministic GPU radix sampling, concurrent batching, protocol hardening, and clean `SIGTERM` shutdown), and preserve structured proof artifacts.

> **GPU Exclusivity (DGX Spark GB10, 128 GB unified RAM):**
> Loading `Qwen4-35B-A3B` Recipe B+ + pre-baked FP8 PLE allocates ~45.2 GB GPU memory.
> **NEVER** run two live `sparkles_server` instances or overlap with autoresearch GPU jobs without serializing on `/tmp/qwen4_gpu.lock` (`flock /tmp/qwen4_gpu.lock ...`), and **NEVER** kill processes by name (`pkill`/`killall`). Only kill the exact PID written by `scripts/launch.sh`.

## 1. Launch

Build `build/sparkles_server` (capped at `-j4`) and launch an isolated server instance on a free ephemeral port with a dedicated PID file, log file, and evidence directory:

```bash
make -j4 server
```

Start the server (holding `/tmp/qwen4_gpu.lock` for the duration of a live verification session, or wrapping your launch+drive+cleanup sequence inside one `flock /tmp/qwen4_gpu.lock bash -c '...'` block):

```bash
RUN_ID="run-$(date +%Y%m%d-%H%M%S)-$$"
STATE_DIR="/tmp/sparkles-verify-state/${RUN_ID}"
EVIDENCE_DIR="/tmp/sparkles-verify-evidence/${RUN_ID}"
mkdir -p "${STATE_DIR}" "${EVIDENCE_DIR}"

.agents/skills/verify-sparkles-serving/scripts/launch.sh \
  --state-dir "${STATE_DIR}" \
  --evidence-dir "${EVIDENCE_DIR}" \
  --max-batch 8 \
  --max-ctx 8192 \
  --kv-pages 2048
```

`launch.sh` auto-discovers the Recipe B+ model (`models/qwen4_recipe_b_plus.q4gb10` in the repo or its parent worktree), pre-baked FP8 PLE (`models/qwen4_ple_fp8.bin`), and tokenizer (`models/Qwen4-35B-A3B`), picks a free localhost TCP port, writes `${STATE_DIR}/server.pid` and `${STATE_DIR}/server.url`, tees server stderr to `${EVIDENCE_DIR}/server.log`, and waits until **ready**:
- Ready means `scripts/doctor.py` exits `0`: our tracked PID is alive, `GET /health` returns HTTP `200` with `status == "ok"` and `kv_pages_total > 0`, AND `GET /v1/models` returns the expected model ID.

Override paths if needed via `--model`, `--ple-fp8-file`, `--tokenizer-dir`, or `--port`.

### Rex Live Session Mode (`--rex`)

Pass `--rex` (and optionally `--rex-session sparkles`, `--no-health-pane`, `--no-keep-open-on-fail`) to `launch.sh` to run `sparkles_server` inside Rex session `sparkles` window `server` (left split) with a live `/health` + GB10 GPU/unified-RAM telemetry dashboard (right split, 1.5s cadence):

```bash
.agents/skills/verify-sparkles-serving/scripts/launch.sh \
  --rex --rex-session sparkles \
  --state-dir "${STATE_DIR}" \
  --evidence-dir "${EVIDENCE_DIR}" \
  --max-batch 8 --max-ctx 16384 --kv-pages 4096
```

Attach anytime with `rex attach sparkles`. `cleanup.sh` automatically closes the `/health` and server Rex panes on clean shutdown (preserving the server pane for inspection on failure while still stopping `sparkles_server` cleanly).

### Multi-pane Rex grid visualizer (`TUI_MODE=grid`)

`make test-opencode-stress-rex` and `make test-opencode-stress-quick-rex` default to `TUI_MODE=grid`. Each multi-session wave opens a dedicated Rex window in one `session.new_window` RPC with a top telemetry bar (`ratio=0.09`) over a balanced grid of live agent panes:

- `1m` with `c == 1`: uses the single-session native OpenCode spotlight TUI.
- `256k` or `c <= 4`: opens a `2x2` grid (5 blocks total).
- `128k` or `c <= 8`: opens a `2x4` grid (9 blocks total).
- `burst` or `c > 8` (including `c32`): opens a `4x4` grid (17 blocks total) and recycles slots as sessions finish.

Pass `TUI_MODE=full` or `TUI_MODE=compact` to override the grid mode with the single-session OpenCode spotlight TUI. On wave pass, the orchestrator closes the grid window and focuses `overview`. On failure, the orchestrator keeps the grid window open for inspection.

Every stress wave records `meta.json` and `events.jsonl` in its trace directory (`<evidence_dir>/opencode-stress/traces/<tier>/`). Replay any completed wave at 1.0x speed inside Rex:

```bash
python3 tools/rex_showcase.py --replay <trace_dir> --wait-key
```

Run the standalone concurrent streaming tool directly against a running `sparkles_server` on `http://127.0.0.1:8000` with `make rex-showcase`, or test layout and recording on CPU only with `python3 tools/rex_showcase.py --mock --headless`.

## 2. Doctor

Run the read-only doctor check before the first drive and after any surprising failure:

```bash
.agents/skills/verify-sparkles-serving/scripts/doctor.py \
  --state-dir "${STATE_DIR}" \
  --out "${EVIDENCE_DIR}/doctor.json"
```

Doctor checks (read-only, zero inference load):
1. `${STATE_DIR}/server.pid` exists and the process is alive (`kill -0`) and is `sparkles_server`.
2. `GET /health` returns HTTP `200`, valid JSON, `status == "ok"`, `paged_kv == true`, `kv_pages_total > 0`.
3. `GET /v1/models` returns HTTP `200` with `object == "list"` and the served model ID matching `/health`.

If doctor fails, inspect `${EVIDENCE_DIR}/server.log` before retrying; never drive an unhealthy server.

## 3. Drive

Drive one mapped feature or all 7 features against the running server using `scripts/drive.py`:

```bash
# Drive a single feature (see features/README.md for all feature names):
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --feature tool-calling \
  --evidence-dir "${EVIDENCE_DIR}"

# Drive all 7 user-facing serving features in one live session:
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --feature all \
  --evidence-dir "${EVIDENCE_DIR}"
```

Available `--feature` values (1:1 with `features/`):
- `chat-sse` -> `features/chat-sse-and-thinking.md`
- `prefix-cache` -> `features/prefix-cache-and-visible-keying.md`
- `tool-calling` -> `features/tool-calling.md`
- `sampling-completions` -> `features/sampling-and-completions.md`
- `concurrency-batching` -> `features/continuous-batching-and-interleaving.md`
- `protocol-hardening` -> `features/protocol-validation-and-lifecycle.md`
- `opencode-sessions` -> `features/opencode-real-sessions.md`
- `opencode-stress` -> `features/opencode-stress.md` (4-tier coding-agent E2E stress & baseline trace-diff gate: `burst`, `128k`, `256k`, `1m`; also exposed via `make test-opencode-stress` and `make test-opencode-stress-quick`)
- `all` -> runs the 7 standard serving verification features serially against a single live server instance.

## 4. Evidence

All proof artifacts are written to `${EVIDENCE_DIR}` (default `/tmp/sparkles-verify-evidence/<run-id>/`) and **MUST survive cleanup**:
- `server.log` — full `sparkles_server` startup/runtime/shutdown stderr log
- `doctor.json` — pre-drive health & `/v1/models` verification snapshot
- `<feature>.json` — exact request payloads, HTTP status codes, raw response bodies / SSE frame transcripts, `/health` before/after counter diffs (`prefix_cache_hits`, `visible_cache_hits`, `slot_affinity_hits`, `kv_pages_used`), TTFT/throughput timings, and per-assertion pass/fail records
- `summary.json` — aggregate verdict and feature coverage manifest

**Proof standards:**
- Always exercise real HTTP/1.1 + SSE endpoints over TCP (never internal C++ test hooks for live feature proofs).
- Capture both the action (request + headers) and observable side effects (`/health` counters before/after, SSE frame order, final `[DONE]` vs SSE error event, clean process exit code).
- Never weaken assertions to make a failing journey pass; report real regressions honestly.

## 5. Cleanup

Tear down ONLY the PID created by this run and remove `${STATE_DIR}` while leaving `${EVIDENCE_DIR}` intact:

```bash
.agents/skills/verify-sparkles-serving/scripts/cleanup.sh \
  --state-dir "${STATE_DIR}" \
  --evidence-dir "${EVIDENCE_DIR}"
```

`cleanup.sh` sends `SIGTERM` to the PID in `${STATE_DIR}/server.pid`, waits up to 10 s for a clean exit (recording the exit code in `${EVIDENCE_DIR}/shutdown.json`), escalates to `SIGKILL` only if hung, removes `${STATE_DIR}`, and verifies `${EVIDENCE_DIR}` still contains the captured proof artifacts.

## 6. Helpers

All helper scripts live in `.agents/skills/verify-sparkles-serving/scripts/` and are executable:
- `scripts/launch.sh` — builds/verifies binary, starts isolated `sparkles_server` via `supervisor.py` (optionally inside Rex session `sparkles` window `server` + `/health` telemetry split via `--rex`), waits for `doctor.py` ready (auto-cleans up on timeout/failure)
- `scripts/rex_orch.py` — Rex session orchestrator (`sparkles` auto-ensure, labeled windows/splits, atomic 1-RPC `session.new_window` grid layout builder, resize-safe `grid-header`/`grid-pane` renderers, blocking `--wait` runs, `rex capture`, clean teardown, and live `/health` + GB10 GPU/RAM ANSI dashboard)
- `scripts/supervisor.py` — lightweight launch supervisor recording exact PID, `/proc/<pid>/stat` start time, optional Rex PTY teeing (`SPARKLES_SUPERVISOR_TEE=1`), and real server exit code
- `scripts/doctor.py` — read-only health/PID/model check
- `scripts/drive.py` — strict HTTP/SSE behavioral driver & evidence recorder (persists requests, raw transcripts, and pass/fail verdicts) for all mapped features including `opencode-stress` (forwards `--rex`, `--rex-session`, `--watch-tui` / `--no-watch-tui`, `--tui-mode grid|full|compact`)
- `scripts/opencode_stress.py` & `scripts/opencode_stress_tasks.py` — modular 4-tier real OpenCode coding-agent stress driver (`burst`, `128k`, `256k`, `1m`), native Rex multi-pane `TUI_MODE=grid` visualizer + per-slot `events.jsonl` bus, wave-scoped spotlight live native OpenCode TUI (`opencode serve` + `opencode --server ... --session <sid>`), concise 1-line-per-turn progress logging, transparent HTTP/SSE telemetry proxy, deterministic sandbox `unittest` grader, and backend-agnostic baseline trace-diff comparator
- `scripts/run_vllm_baseline.sh` — helper to record reusable baseline bundles against vLLM, SGLang, any OpenAI-compatible URL, or conservative local base `sparkles_server`
- `scripts/cleanup.sh` — start-time-verified PID-scoped `SIGTERM` teardown, Rex pane/window teardown (`rex.json`), real exit-code capture, and evidence-preservation check

## 7. Feature Map & Maintenance

See [`features/README.md`](features/README.md) for the complete user-facing feature map.
Keep this verification skill and feature map honest as the serving engine evolves by running a periodic maintenance pass (source wave + live drive + drift triage per `maintain-verification-skill`).
