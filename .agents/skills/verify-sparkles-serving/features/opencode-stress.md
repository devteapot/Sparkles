# Real-World OpenCode E2E Stress & Baseline Trace-Diff Suite (`opencode-stress`)

## Sub-features

- Drives real `opencode run --standalone --archived --auto --format json` (v2.4.5+, `@ai-sdk/openai-compatible`) with **real coding tools enabled** (`read`, `grep`, `glob`, `edit`, `write`, `shell`) across 4 realistic multi-file coding-agent tiers:
  1. **`burst`** (`c_max` up to `c32`): 4 parameterized Python mini-repo bug archetypes (`ratelimit`, `lru_cache`, `invoice_tax`, `config_merge`) with unique per-session canaries, shared OpenCode system+tool prefix CoW/ragged prefill wave, mixed greedy (`temperature=0.0`) + stochastic (`temperature=0.6`) concurrency, mid-stream `SIGINT`/`SIGTERM` cancel probes, Turn-2 `--session <sid>` continuation (`tokens.cache.read > 0`), and deterministic `python3 -m unittest` + anti-cheat diff grading.
  2. **`128k`** (auto-sized from `/health` `kv_pages`, e.g. `--c128k 4..16`): ~118K-token realistic multi-module codebase + structured incident/build log archive (`telemetry_router`), 3 buried session-specific `[INCIDENT_RECORD]` facts at 15%/50%/85% depth, targeted bug fix passing `unittest`, and cached Turn-2 synthesis (`tokens.cache.read > 0`).
  3. **`256k`** (auto-sized from `/health` `kv_pages`, e.g. `--c256k 2..8`): ~240K-token architecture RFC + multi-module distributed quorum repo (`kv_fabric`), 4 buried `[RFC_CONSTANT]` facts across 10%/45%/80%/95% depth, cross-module patch passing `unittest`, and cached Turn-2 synthesis.
  4. **`1m`** (`c1` up to max sustainable GB10 concurrency via `--c1m`): ~950K-token multi-service archive (`gateway_core`), 4 buried `[SERVICE_MANIFEST]` facts at 5%/35%/65%/95% depth, targeted circuit-breaker fix passing `unittest`, cached Turn-2 synthesis, and immediate temp-archive cleanup.
- **Transparent Local HTTP/SSE Telemetry Proxy** with bounded wave-end in-flight drain barrier (`TelemetryProxy.wait_quiescent(timeout_s=5.0)` before spotlight `opencode serve` teardown and record snapshotting) measuring exact wire-level TTFT p50/p95, decode `tok/s`, aggregate `tok/s`, HTTP 5xx count, structured `wire_sse_error_samples`, SSE framing validity, and incremental partial-JSON `tool_calls` assembly on ANY OpenAI-compatible backend (`sparkles_server`, vLLM, SGLang).
- **Backend-Agnostic Baseline-vs-Candidate Trace Comparator** (`--baseline-url`, `--save-baseline`, `--compare-baseline`) generating `regression_report.md` and `regression_report.json` with task/unittest pass deltas, tool-call integrity & turn-count deltas, speedup tables, a **Speculative Decoding (`DFlash2` vs `Batched MTP-1`) & 2Q Prefix Cache breakdown table**, and side-by-side trace excerpts on any divergent task.
- **Smart KV-NVFP4 Multi-Concurrency Headroom Probing (`auto_tier_concurrency`)** reporting computed KV page headroom (`90,000+` pages under `--kv-nvfp4`) and safely scaling `128k` (`c8..c12+`) and `256k` (`c4..c6+`) via `--c128k` / `--c256k` while clamping unsafe overrides before KV exhaustion or host UMA OOM.

- **Rex Session Orchestration & Spotlight Live Native OpenCode TUI (`--rex` / `--watch-tui`):**
  - Orchestrates live visibility inside Rex session `sparkles` (`rex attach sparkles`):
    - Window `server`: left split runs `sparkles_server` (via `supervisor.py` with `SPARKLES_SUPERVISOR_TEE=1` preserving `server.log` + pidfd teardown), right split runs the 1.5s `/health` + NVIDIA GB10 GPU/unified-RAM ANSI telemetry dashboard (`rex_orch.py watch-health`) with live `[kv_nvfp4]` / `[gdn_state_bf16]` / `[DF2]` / `[MTP1]` badges, per-tier `DF2` vs `MTP1` step/acceptance breakdown, 2Q `prot=<N>/<cap>` prefix checkpoint status, and per-tier `128K`/`256K`/`1M` KV page headroom.
    - Window `opencode-stress`: left split streams concise 1-line-per-turn progress lines (`[burst_00_ratelimit] ★ T1 read→edit→shell · 118 tok/s · cache.read=4,512`), while the right split attaches the **real live native OpenCode v2.4.5 TUI** (`opencode --server http://127.0.0.1:<P> --session <sid> <sandbox_dir>`, or `opencode mini` via `--tui-mode mini`) to a wave-scoped `opencode serve` instance for the wave's spotlight session (`tasks[0]`).
    - Spotlight `tasks[0]` runs `opencode run --server http://127.0.0.1:<P> --session <sid> --auto --thinking --format json ...` (omitting `--standalone` and `--archived`), preserving 100% of automated JSON trace capture, wire telemetry, and sandbox grading while rendering live thinking, tool calls, diffs, and responses in Rex. Remaining concurrent workers (`1..N-1`) stay on `--standalone --archived` for clean per-sandbox isolation and zero throughput perturbation.
    - Clean automatic teardown closes ephemeral Rex panes and stops `opencode serve` / `sparkles_server` on pass; on failure, servers are still stopped cleanly while diagnostic Rex panes stay open (`--keep-open-on-fail`) for inspection.

## Driving It

### 1. Via `Makefile` (recommended — includes `flock /tmp/qwen4_gpu.lock` & `trap` cleanup)

```bash
# Pure-CPU zero-GPU self-test (validates generators, 128K/256K/1M token budgets, grader, comparator, and rex_orch):
make test-opencode-stress-selftest

# Fast burst smoke test (c4 + 1 mid-stream cancel probe, ~2-3 min):
make test-opencode-stress-quick

# Fast burst smoke test LIVE inside Rex session `sparkles` (server + /health + live native OpenCode TUI):
make test-opencode-stress-quick-rex
# (or: make test-opencode-stress-quick REX=1)

# Full 4-tier post-unification gate (burst + 128k + 256k + 1m):
make test-opencode-stress \
  SERVER_ARGS="--max-batch 16 --max-ctx 1048576 --kv-pages 65536 --kv-nvfp4 --gdn-state-bf16 --dflash2 models/Qwen4-35B-A3B-Dflash2"

# Full 4-tier gate LIVE inside Rex session `sparkles` (attach with: rex attach sparkles):
make test-opencode-stress-rex \
  SERVER_ARGS="--max-batch 16 --max-ctx 1048576 --kv-pages 65536 --kv-nvfp4 --gdn-state-bf16 --dflash2 models/Qwen4-35B-A3B-Dflash2"
# Disable TUI split while keeping Rex server+/health/progress panes: WATCH_TUI=0
# Switch TUI flavor to compact `opencode mini`: TUI_MODE=mini
```

### 2. Via `scripts/drive.py --feature opencode-stress` (against an already-running server)

```bash
.agents/skills/verify-sparkles-serving/scripts/drive.py \
  --url "$(cat "${STATE_DIR}/server.url")" \
  --state-dir "${STATE_DIR}" \
  --feature opencode-stress \
  --tiers burst,128k,256k,1m \
  --seed 42 \
  --rex --rex-session sparkles --watch-tui \
  --evidence-dir "${EVIDENCE_DIR}"
```

### 3. Baseline-vs-Candidate Trace-Diff Workflow (vLLM / SGLang or Local Base Sparkles)

Record a reusable reference baseline once (using `scripts/run_vllm_baseline.sh` or `--save-baseline`):

```bash
# Option A: Record against a running vLLM / SGLang server
.agents/skills/verify-sparkles-serving/scripts/run_vllm_baseline.sh \
  --url http://127.0.0.1:8000/v1 \
  --tiers burst,128k \
  --seed 42 \
  --save-baseline /tmp/sparkles-baselines/vllm_qwen4_seed42.json

# Option B: Launch vLLM locally (on any machine with vLLM installed)
.agents/skills/verify-sparkles-serving/scripts/run_vllm_baseline.sh \
  --backend vllm \
  --hf-model models/Qwen4-35B-A3B \
  --tiers burst,128k \
  --seed 42 \
  --save-baseline /tmp/sparkles-baselines/vllm_qwen4_seed42.json

# Option C: Record conservative local base sparkles_server (FP32 GDN, non-speculative)
flock /tmp/qwen4_gpu.lock .agents/skills/verify-sparkles-serving/scripts/run_vllm_baseline.sh \
  --backend sparkles-base \
  --tiers burst \
  --max-batch 4 \
  --seed 42 \
  --save-baseline /tmp/sparkles-baselines/sparkles_base_seed42.json
```

Then compare your turbo candidate `sparkles_server` against the saved baseline (or live `--baseline-url`):

```bash
# Compare against saved baseline JSON:
python3 .agents/skills/verify-sparkles-serving/scripts/opencode_stress.py \
  --url "${CANDIDATE_URL}" \
  --state-dir "${STATE_DIR}" \
  --tiers burst,128k \
  --seed 42 \
  --compare-baseline /tmp/sparkles-baselines/vllm_qwen4_seed42.json \
  --evidence-dir "${EVIDENCE_DIR}"

# Or run live side-by-side against a running baseline URL in one command:
python3 .agents/skills/verify-sparkles-serving/scripts/opencode_stress.py \
  --url "${CANDIDATE_URL}" \
  --baseline-url http://127.0.0.1:8000/v1 \
  --tiers burst \
  --max-batch 4 \
  --seed 42 \
  --evidence-dir "${EVIDENCE_DIR}"
```

## Evidence Layout (`${EVIDENCE_DIR}/opencode-stress/`)

- `summary.json` — per-tier pass rates, unit-test pass rates, tool-call validity, parse errors, HTTP 5xx, cross-session leaks, `tokens.cache.read`, TTFT p50/p95, decode/aggregate `tok/s`, peak GPU GB & RSS MB, `/health` slot/KV/FD checks, and hard gate verdict.
- `traces/<tier>/<task_id>.json` — complete OpenCode JSON event trace (tool calls, arguments, outputs, assistant text, thinking, usage/cache tokens, git diff, unittest output, grader verdict).
- `regression_report.md` & `regression_report.json` — generated whenever `--baseline-url` or `--compare-baseline` is supplied.

## Hard Pass/Fail Gate Invariants

The suite exits non-zero if ANY invariant fails:
1. `0` HTTP 5xx responses
2. `0` `@ai-sdk/openai-compatible` SSE framing or partial-JSON `tool_calls` parse errors (checked both on the wire and in OpenCode events/stderr)
3. `0` cross-session canary leaks across concurrent sessions
4. `100%` grounded answers, valid tool calls, unmodified `tests/` files, and passing sandbox `python3 -m unittest` suites
5. `tokens.cache.read > 0` on every Turn-2 `--session <sid>` continuation
6. Post-run `/health`: `active_slots == 0`, `waiting_requests == 0`, `0` leaked KV pages, `0` FD leaks (`fd_delta <= 2`), and clean `SIGTERM` shutdown (`exit_code == 0`) via `cleanup.sh`

## Gotchas

- **Context sizing on GB10:** `opencode-stress` validates `max_ctx` up front (`>= 8192` for `burst`, `>= 131072` for `128k`, `>= 262144` for `256k`, `>= 1048576` for `1m`) and auto-sizes `c128k`/`c256k`/`c1m` from `/health` `kv_pages_total * 16`. For `1m` context on GB10 128 GB unified RAM, launch with NVFP4 KV (`--extra-arg --kv-nvfp4` once merged in Sprint 8C) and sufficient `--kv-pages`.
- **Huge prompts via stdin:** Turn-1 prompts for `128k`/`256k`/`1m` are piped over `stdin` to `opencode run --standalone --archived --auto --title <id> --format json`, avoiding Linux `MAX_ARG_STRLEN` (`128 KiB`) `E2BIG` errors and suppressing OpenCode's duplicate background title-generation request.
- **GPU exclusivity:** Always wrap live GPU runs in `flock /tmp/qwen4_gpu.lock` and tear down managed servers via `scripts/cleanup.sh` in a `trap`.
