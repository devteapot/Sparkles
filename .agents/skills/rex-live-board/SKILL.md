---
name: rex-live-board
description: >-
  Compose and run live native Rex telemetry boards for long-running Sparkles
  jobs on DGX Spark GB10 using tools/rex_board.py. Use when running evaluations,
  activation-steering autoresearch, Hessian calibration, quantization sweeps,
  builds, sanitizer checks, or qualification gates where live multi-pane
  visibility and deterministic JSONL replay are needed.
---

# Rex live board

Use `tools/rex_board.py` to open a native multi-pane Rex window for any long-running Sparkles job. Each board creates its pane tree in one atomic `session.new_window` call inside the `sparkles` Rex session and records every update to `board.jsonl`. When Rex is absent or `--rex` is omitted, `BoardEmitter` still writes `board.jsonl` with no crash.

## Preset selection

Pick the preset that matches the job:

| Preset | Layout | Panes | Typical Sparkles jobs |
| --- | --- | --- | --- |
| `eval` | Top bar at 11 percent height above a 48/52 horizontal split | `telemetry_bar`, `scoreboard`, `stream_pane` | Quality benchmarks and `.svec` response comparisons |
| `autoresearch` | Top bar at 11 percent height above a 50/50 split with a 55/45 left stack | `telemetry_bar`, `scoreboard`, `bar_chart`, `stream_pane` | `tools/svec_lab/autoresearch.py` and quantization sweeps |
| `calibration` | Top bar at 11 percent height above a 45/55 horizontal split | `telemetry_bar`, `bar_chart`, `stream_pane` | `tools/collect_hessian.py` and `tools/quantize_q4gb10.py` |
| `gate` | Top bar at 11 percent height above a 42/58 horizontal split | `telemetry_bar`, `checklist`, `stream_pane` | `compute-sanitizer`, C++ builds, and solo 1M qualification gates |

For concurrent multi-session serving waves, use `TUI_MODE=grid` in `.agents/skills/verify-sparkles-serving/scripts/rex_orch.py` or build a custom `Grid` tree in `tools/rex_board.py`.

## Built-in hooks and gate CLI

Pass `--rex` to integrated Sparkles tools to launch the matching preset in session `sparkles`:

```bash
python3 -m tools.svec_lab.autoresearch \
  --spec tools/svec_lab/examples/concise.json \
  --server-url http://127.0.0.1:8000 \
  --out-dir /tmp/svec_run \
  --rex --rex-session sparkles

.venv-ref/bin/python tools/collect_hessian.py \
  --out models/qwen4_hessian_diag.h2bin \
  --num-seqs 96 --seq-len 512 \
  --rex --rex-session sparkles
```

Wrap any sequence of build, test, or sanitizer commands with the `run-gate` subcommand:

```bash
python3 tools/rex_board.py run-gate \
  --name "Sanitizer Gate" \
  --step "Build:make -j4" \
  --step "Unit Tests:python3 -m unittest tools/test_rex_board.py" \
  --rex --rex-session sparkles
```

The `run-gate` command streams standard output and standard error into `stream_pane`, counts `compute-sanitizer` errors and race hazards, and marks remaining stages as `SKIP` when an earlier stage fails.

## Event emission without Rex coupling

Keep core computation code decoupled from Rex. Accept an optional `board` argument and emit structured events through `BoardEmitter`:

```python
from tools.rex_board import RexBoardContext

with RexBoardContext(
    name="quality-eval",
    preset="eval",
    board_dir="/tmp/eval_board",
    enabled=args.rex,
    session=args.rex_session,
    title="BF16 Quality Baseline",
) as board:
    board.emit_header(title="BF16 Quality Baseline", state="RUNNING", done=0, total=4)
    board.emit_row(
        "humaneval",
        "HumanEval",
        done=164,
        total=164,
        metrics={"acc": "89.6%", "delta": "+0.6%"},
        badge="PASS",
    )
    board.emit_stream("Finished HumanEval in 42.1 seconds.\n", kind="ok", state="PASS")
    board.finish(ok=True, summary="All 4 benchmarks passed")
```

Available emitter calls:

1. `emit_header(...)` updates the top `telemetry_bar` state pill, progress counter, elapsed time, estimated remaining time, metric chips, and sparkline.
2. `emit_row(...)` upserts a row in `scoreboard` with progress, metrics, rank, and status badge.
3. `emit_bar(...)` and `emit_bars(...)` update horizontal bars in `bar_chart` for layer signal-to-noise ratio, Hessian error, or expert coverage.
4. `emit_stream(...)` appends wrapped text to `stream_pane` with kinds `text`, `label`, `think`, `tool`, `ok`, `warn`, `err`, `diff_base`, and `diff_cand`.
5. `emit_check(...)` updates a stage in `checklist` with status `PENDING`, `RUN`, `PASS`, `FAIL`, or `SKIP`, elapsed time, and hazard or error counts.
6. `finish(ok=True, summary=...)` writes the terminal record.

## Custom layouts

Compose `V`, `H`, `Grid`, and `Pane` when a preset does not fit the workload:

```python
from tools.rex_board import Grid, H, Pane, RexBoardContext, V

layout = V(
    Pane("header", "Sweep Telemetry", "telemetry_bar"),
    H(
        Grid(2, 2, [Pane(f"w{i}", f"Worker {i}", "stream_pane") for i in range(4)]),
        Pane("scores", "Leaderboard", "scoreboard"),
        ratio=0.65,
    ),
    ratio=0.11,
)

with RexBoardContext("custom-sweep", layout=layout, enabled=True) as board:
    board.emit_stream("Worker 0 started.\n", pane="w0")
    board.emit_row("cfg0", "Config 0", badge="RUN", pane="scores")
```

Every `Pane.id` must be unique inside a layout tree. Pass `pane="<id>"` to any emitter method to target a non-default pane.

## Lifecycle and teardown

`RexBoardContext` handles startup synchronization, hardware telemetry, and window cleanup:

- `RexBoardContext` waits for pane ready files and publishes `go.flag` with an atomic rename so all panes start together.
- Hardware polling reads `nvidia-smi`, `/proc/meminfo`, and `/proc/locks` in read-only mode. It never opens or acquires `/tmp/qwen4_gpu.lock`.
- Every widget renders with synchronized escape frames, explicit cursor addressing per row, and `usable_w = width - 1` so Row 1 and Row 2 stay pinned across resizes.
- Clean exit writes `stop.flag`, closes the ephemeral board window, and focuses `overview` so zero stale windows remain.
- Exceptions or `finish(ok=False)` write a red `FAILED` banner to the header, append the failure summary to `stream_pane`, and leave the board window open for inspection with `rex attach sparkles`.

## Deterministic replay

Replay any recorded `board.jsonl` inside Rex or headlessly for offline checks:

```bash
# Live replay in Rex at 2x speed
python3 tools/rex_board.py replay /tmp/svec_run/rex_board/board.jsonl --speed 2.0

# Pure-CPU headless replay and JSON summary
python3 tools/rex_board.py replay /tmp/svec_run/rex_board/board.jsonl --headless
```
