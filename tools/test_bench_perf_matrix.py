#!/usr/bin/env python3
"""CPU-only unit tests for tools/bench_perf_matrix.py.

Uses a local stdlib ThreadingHTTPServer mock OpenAI SSE + /health + /tokenize
server. Strictly 100% CPU-only: zero GPU usage, zero nvidia-smi calls, zero
external network calls.
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_perf_matrix as bpm  # noqa: E402


def _mock_tokenize_count(text: str) -> int:
    """Deterministic ~4-char/token mock tokenizer matching realistic BPE density."""
    if not text:
        return 0
    # Split roughly on whitespace + punctuation chunks, scaled deterministically.
    words = text.split()
    return max(1, int(round(len(words) * 1.45)) + 8)


class MockServerState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.max_ctx = 1048576
        self.max_batch = 32
        self.kv_page_tokens = 64
        self.kv_pages_total = 16384
        self.kv_pages_used = 128
        self.gpu_allocated_gb = 26.5
        self.lazy_graph_captures = 0
        self.prefix_cache_hits = 0
        self.total_cached_tokens = 0
        self.seen_prefixes: set[str] = set()
        self.enable_tokenize = True

        # Synthetic latency / fault knobs for deterministic testing.
        self.cold_ttft_s = 0.015
        self.warm_ttft_s = 0.002
        self.greedy_itl_s = 0.002
        self.sampled_itl_s = 0.002
        self.itl_schedule_s: list[float] | None = None
        self.trigger_lazy_on_sampled = False
        self.force_http_500 = False
        self.requests_seen = 0


def _make_handler(state: MockServerState) -> type[BaseHTTPRequestHandler]:
    class MockOpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/healthz"):
                with state.lock:
                    payload = {
                        "status": "ok",
                        "version": "3.22.0-mock",
                        "model": "mock-sparkles-m5",
                        "model_arch": "m5",
                        "max_batch": state.max_batch,
                        "max_ctx": state.max_ctx,
                        "paged_kv": True,
                        "kv_page_tokens": state.kv_page_tokens,
                        "kv_pages_used": state.kv_pages_used,
                        "kv_pages_total": state.kv_pages_total,
                        "prefix_cache_hits": state.prefix_cache_hits,
                        "total_cached_tokens": state.total_cached_tokens,
                        "gpu_allocated_gb": state.gpu_allocated_gb,
                        "lazy_graph_captures": state.lazy_graph_captures,
                    }
                self._send_json(200, payload)
                return

            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": "mock-sparkles-m5", "object": "model", "owned_by": "sparkles"}],
                    },
                )
                return

            self._send_json(404, {"error": f"Unknown GET {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON"})
                return

            if self.path == "/tokenize":
                if not state.enable_tokenize:
                    self._send_json(404, {"error": "tokenize disabled"})
                    return
                if "messages" in body and isinstance(body["messages"], list):
                    text = "\n".join(str(m.get("content", "")) for m in body["messages"])
                else:
                    text = str(body.get("prompt", ""))
                cnt = _mock_tokenize_count(text)
                self._send_json(200, {"count": cnt, "max_model_len": state.max_ctx})
                return

            if self.path == "/v1/chat/completions":
                if state.force_http_500:
                    self._send_json(500, {"error": "Simulated server failure"})
                    return

                messages = body.get("messages") or []
                prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
                prompt_tokens = _mock_tokenize_count(prompt_text)
                max_tokens = max(1, int(body.get("max_tokens", 16)))
                temp = float(body.get("temperature", 0.0))
                stream = bool(body.get("stream", False))

                prefix_key = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
                with state.lock:
                    state.requests_seen += 1
                    is_cached = prefix_key in state.seen_prefixes
                    state.seen_prefixes.add(prefix_key)
                    cached_tokens = prompt_tokens if is_cached else 0
                    if is_cached:
                        state.prefix_cache_hits += 1
                        state.total_cached_tokens += cached_tokens
                    if state.trigger_lazy_on_sampled and temp > 0.0:
                        state.lazy_graph_captures += 1
                    state.kv_pages_used = min(
                        state.kv_pages_total,
                        128 + max(1, prompt_tokens // state.kv_page_tokens),
                    )
                    ttft_s = state.warm_ttft_s if is_cached else state.cold_ttft_s
                    itl_s = state.sampled_itl_s if temp > 0.0 else state.greedy_itl_s
                    itl_sched = list(state.itl_schedule_s) if state.itl_schedule_s is not None else None

                if not stream:
                    time.sleep(ttft_s)
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "Acknowledge nominal archive."},
                                    "finish_reason": "length" if max_tokens <= 4 else "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": min(max_tokens, 4),
                                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                            },
                        },
                    )
                    return

                # SSE streaming mimicking sparkles_server.cpp exact wire format.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _emit(line: str) -> None:
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()

                # Initial role-only chunk emitted immediately BEFORE prefill completes!
                _emit(
                    'data: {"id":"chatcmpl-mock","object":"chat.completion.chunk","choices":'
                    '[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
                )

                # Simulate prefill latency.
                time.sleep(ttft_s)

                words = [
                    "Archive", "telemetry", "confirms", "stable", "calibration", "margins",
                    "across", "all", "monitored", "subsystems", "with", "nominal", "variance",
                ]
                n_gen = max_tokens
                for idx in range(n_gen):
                    if idx > 0:
                        if itl_sched is not None and (idx - 1) < len(itl_sched):
                            time.sleep(itl_sched[idx - 1])
                        else:
                            time.sleep(itl_s)
                    tok_txt = (" " if idx > 0 else "") + words[idx % len(words)]
                    chunk = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": tok_txt},
                                "finish_reason": None,
                            }
                        ],
                    }
                    _emit(f"data: {json.dumps(chunk)}\n\n")

                final_chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": n_gen,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                }
                _emit(f"data: {json.dumps(final_chunk)}\n\n")
                _emit("data: [DONE]\n\n")
                return

            self._send_json(404, {"error": f"Unknown POST {self.path}"})

    return MockOpenAIHandler


class MockServerContext:
    def __init__(self, state: MockServerState | None = None) -> None:
        self.state = state or MockServerState()
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> MockServerContext:
        handler_cls = _make_handler(self.state)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5.0)


class TestBenchPerfMatrix(unittest.TestCase):
    def test_dry_run_uma_gating_m5_and_qwen4(self) -> None:
        """Verify --dry-run makes zero network calls and gates 1M x C32 while scheduling 1M x C1 and short x C32."""
        for arch in ("m5", "qwen4"):
            with self.subTest(arch=arch):
                with tempfile.TemporaryDirectory() as td:
                    out_json = Path(td) / f"dry_{arch}.json"
                    out_md = Path(td) / f"dry_{arch}.md"
                    parser = bpm.build_arg_parser()
                    args = parser.parse_args(
                        [
                            "--arch",
                            arch,
                            "--base-url",
                            "http://127.0.0.1:1",  # Unreachable: proves --dry-run makes zero network calls.
                            "--dry-run",
                            "--no-gpu-telemetry",
                            "--quiet",
                            "--out-json",
                            str(out_json),
                            "--out-md",
                            str(out_md),
                        ]
                    )
                    report, cells, findings = bpm.run_matrix(args)
                    self.assertTrue(report["dry_run"])
                    self.assertEqual(findings, [])
                    self.assertTrue(out_json.is_file())
                    self.assertTrue(out_md.is_file())

                    by_key = {(c.ctx, c.concurrency): c for c in cells}
                    # 1M x C32 must be cleanly SKIPPED_UMA
                    self.assertEqual(by_key[(1048576, 32)].status, "SKIPPED_UMA")
                    self.assertIn("projected_uma=", by_key[(1048576, 32)].skip_reason)
                    # 1M x C1 and short(256) x C32 must be scheduled (DRY_RUN)
                    self.assertEqual(by_key[(1048576, 1)].status, "DRY_RUN")
                    self.assertEqual(by_key[(256, 32)].status, "DRY_RUN")

                    # Verify JSON & Markdown parse cleanly and mention SKIPPED_UMA
                    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
                    self.assertEqual(parsed_json["summary"]["skipped_uma"], report["summary"]["skipped_uma"])
                    self.assertGreater(parsed_json["summary"]["skipped_uma"], 0)
                    md_text = out_md.read_text(encoding="utf-8")
                    self.assertIn("SKIPPED_UMA", md_text)
                    self.assertIn("1M", md_text)

    def test_dry_run_cap_gating(self) -> None:
        """Verify SKIPPED_CAP triggers cleanly when ctx > max_ctx or C > max_batch."""
        parser = bpm.build_arg_parser()
        args = parser.parse_args(
            [
                "--arch",
                "qwen4",
                "--contexts",
                "256,8192,262144",
                "--concurrencies",
                "1,4,16",
                "--max-ctx",
                "65536",
                "--max-batch",
                "8",
                "--dry-run",
                "--no-gpu-telemetry",
                "--quiet",
            ]
        )
        _, cells, _ = bpm.run_matrix(args)
        by_key = {(c.ctx, c.concurrency): c for c in cells}
        self.assertEqual(by_key[(256, 1)].status, "DRY_RUN")
        self.assertEqual(by_key[(8192, 4)].status, "DRY_RUN")
        self.assertEqual(by_key[(262144, 1)].status, "SKIPPED_CAP")
        self.assertIn("max_ctx", by_key[(262144, 1)].skip_reason)
        self.assertEqual(by_key[(256, 16)].status, "SKIPPED_CAP")
        self.assertIn("max_batch", by_key[(256, 16)].skip_reason)

    def test_live_mock_mini_matrix_all_five_modes(self) -> None:
        """Run a full live mini matrix {256, 8192} x {1, 2, 4} across all 5 modes against mock SSE server."""
        state = MockServerState()
        state.cold_ttft_s = 0.012
        state.warm_ttft_s = 0.002
        state.greedy_itl_s = 0.002
        state.sampled_itl_s = 0.002

        with MockServerContext(state) as srv, tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "mini_matrix.json"
            out_md = Path(td) / "mini_matrix.md"
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "m5",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256,8192",
                    "--concurrencies",
                    "1,2,4",
                    "--modes",
                    "all",
                    "--max-tokens",
                    "10",
                    "--prefill-max-tokens",
                    "1",
                    "--stagger-ms",
                    "15",
                    "--cooldown-ms",
                    "0",
                    "--base-uma-gib",
                    "28.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            report, cells, _ = bpm.run_matrix(args, uma_reader=lambda: 28.0)

            self.assertFalse(report["aborted"])
            self.assertEqual(report["summary"]["total_cells"], 6)
            self.assertEqual(report["summary"]["completed"], 6)
            self.assertEqual(report["summary"]["errors"], 0)
            self.assertEqual(report["summary"]["lazy_graph_captures_total"], 0)

            for cell in cells:
                self.assertEqual(cell.status, "OK")
                self.assertEqual(set(cell.modes.keys()), set(bpm.ALL_MODES))

                # cold_prefill must defeat prefix cache (cached_tokens == 0) and hit target ctx within ±2%
                cp = cell.modes["cold_prefill"]
                self.assertEqual(cp.ok_requests, cell.concurrency)
                self.assertEqual(cp.failed_requests, 0)
                self.assertEqual(cp.total_cached_tokens, 0)
                self.assertGreater(cp.prefill_agg_tok_s, 0.0)
                for r in cp.requests:
                    rel_err = abs(r.prompt_tokens - cell.ctx) / float(cell.ctx)
                    self.assertLessEqual(
                        rel_err,
                        0.03,
                        f"Prompt calibration error {rel_err:.3f} for ctx={cell.ctx} (got {r.prompt_tokens})",
                    )

                # warm_replay must hit prefix cache (100% cached) and have lower TTFT than cold_prefill
                wr = cell.modes["warm_replay"]
                self.assertEqual(wr.ok_requests, cell.concurrency)
                self.assertGreaterEqual(wr.cache_hit_ratio, 0.99)
                self.assertLess(wr.ttft_p50_ms, cp.ttft_p50_ms)

                # decode_greedy & decode_sampled must produce non-degenerate completions
                for dm_name in ("decode_greedy", "decode_sampled", "mixed_stagger"):
                    dm = cell.modes[dm_name]
                    self.assertEqual(dm.ok_requests, cell.concurrency)
                    self.assertEqual(dm.degenerate_requests, 0)
                    self.assertGreater(dm.decode_agg_tok_s, 0.0)
                    self.assertGreater(dm.decode_per_stream_tok_s, 0.0)
                    self.assertGreater(dm.itl_p50_ms, 0.0)
                    self.assertGreaterEqual(dm.itl_p99_ms, dm.itl_p50_ms)

            # Verify JSON & Markdown outputs exist and include all key 2D matrix tables
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["schema_version"], bpm.SCHEMA_VERSION)
            self.assertEqual(len(parsed["cells"]), 6)

            md = out_md.read_text(encoding="utf-8")
            for heading in (
                "Cold Prefill Aggregate Throughput",
                "Warm Replay TTFT",
                "Decode Greedy Aggregate",
                "Decode Sampled Aggregate",
                "Decode ITL p99",
                "Peak Host UMA",
                "Automated Gap & Cliff Detection",
            ):
                self.assertIn(heading, md)

    def test_prompt_calibration_fallback_without_tokenize_endpoint(self) -> None:
        """Verify fallback calibration via /v1/chat/completions usage.prompt_tokens when /tokenize returns 404."""
        state = MockServerState()
        state.enable_tokenize = False
        state.cold_ttft_s = 0.002
        state.greedy_itl_s = 0.001

        with MockServerContext(state) as srv:
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "qwen4",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256,2048",
                    "--concurrencies",
                    "1",
                    "--modes",
                    "cold_prefill",
                    "--cooldown-ms",
                    "0",
                    "--base-uma-gib",
                    "26.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                ]
            )
            _, cells, _ = bpm.run_matrix(args, uma_reader=lambda: 26.0)
            self.assertEqual(len(cells), 2)
            for cell in cells:
                self.assertEqual(cell.status, "OK")
                pt = cell.modes["cold_prefill"].requests[0].prompt_tokens
                rel_err = abs(pt - cell.ctx) / float(cell.ctx)
                self.assertLessEqual(rel_err, 0.05)

    def test_sse_ttft_and_itl_p50_p99_accuracy(self) -> None:
        """Verify SSE timing ignores initial role-only chunk and computes accurate TTFT, ITL p50, p99, max_gap."""
        # Direct math check on percentile()
        self.assertAlmostEqual(bpm.percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0), 30.0, places=5)
        self.assertAlmostEqual(bpm.percentile([10.0, 20.0, 30.0, 40.0, 100.0], 99.0), 97.6, places=5)

        state = MockServerState()
        state.cold_ttft_s = 0.045  # 45 ms prefill latency AFTER role-only header chunk
        # 10 generated tokens -> 9 ITL gaps: eight ~8 ms gaps + one 65 ms spike
        state.itl_schedule_s = [0.008, 0.008, 0.008, 0.008, 0.065, 0.008, 0.008, 0.008, 0.008]

        with MockServerContext(state) as srv:
            client = bpm.SparklesHttpClient(srv.base_url, timeout_s=30.0)
            req = client.stream_chat_completion(
                {
                    "model": "mock-sparkles-m5",
                    "messages": [{"role": "user", "content": "Measure exact TTFT and ITL timing."}],
                    "max_tokens": 10,
                    "temperature": 0.0,
                },
                slot_idx=0,
            )
            self.assertIsNone(req.error)
            self.assertFalse(req.degenerate)
            self.assertEqual(req.completion_tokens, 10)
            self.assertEqual(req.itl_count, 9)
            self.assertIsNotNone(req.ttft_ms)
            # TTFT must reflect the 45 ms delay AFTER the role-only header chunk (not ~0 ms!).
            assert req.ttft_ms is not None
            self.assertGreaterEqual(req.ttft_ms, 38.0)
            self.assertLess(req.ttft_ms, 150.0)
            # Median ITL ~8 ms; p99 and max_gap must capture the ~65 ms spike.
            self.assertGreaterEqual(req.itl_p50_ms, 6.0)
            self.assertLess(req.itl_p50_ms, 20.0)
            self.assertGreaterEqual(req.max_gap_ms, 55.0)
            self.assertGreaterEqual(req.itl_p99_ms, 50.0)
            self.assertGreater(req.itl_p99_ms, req.itl_p50_ms * 3.0)

    def test_health_delta_lazy_graph_captures_detection(self) -> None:
        """Verify /health delta_lazy_graph_captures > 0 is captured and flagged in findings & Markdown."""
        state = MockServerState()
        state.cold_ttft_s = 0.005
        state.greedy_itl_s = 0.002
        state.sampled_itl_s = 0.002
        state.trigger_lazy_on_sampled = True

        with MockServerContext(state) as srv, tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / "lazy.md"
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "m5",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256",
                    "--concurrencies",
                    "2",
                    "--modes",
                    "decode_greedy,decode_sampled",
                    "--max-tokens",
                    "6",
                    "--cooldown-ms",
                    "0",
                    "--base-uma-gib",
                    "28.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                    "--out-md",
                    str(out_md),
                ]
            )
            report, cells, findings = bpm.run_matrix(args, uma_reader=lambda: 28.0)
            self.assertEqual(len(cells), 1)
            self.assertGreaterEqual(cells[0].health_diff.delta_lazy_graph_captures, 2)
            self.assertGreaterEqual(report["summary"]["lazy_graph_captures_total"], 2)
            lazy_findings = [f for f in findings if f.category == "LAZY_GRAPH_CAPTURE"]
            self.assertTrue(len(lazy_findings) >= 1)
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("LAZY_GRAPH_CAPTURE", md)
            self.assertIn("lazy!", md)

    def test_gap_and_cliff_detector_synthetic_regressions(self) -> None:
        """Verify automated detector flags synthetic sampled cliff, context cliffs, scaling drops, lazy captures, ITL spikes, and errors."""
        def _mk_mode(
            mode: str,
            prefill_agg: float = 10000.0,
            decode_agg: float = 100.0,
            itl_p50: float = 10.0,
            itl_p99: float = 14.0,
            failed: int = 0,
            lazy: int = 0,
        ) -> bpm.ModeResult:
            return bpm.ModeResult(
                mode=mode,
                status="ERROR" if failed else "OK",
                wall_ms=100.0,
                ok_requests=0 if failed else 1,
                failed_requests=failed,
                degenerate_requests=0,
                total_prompt_tokens=256,
                total_cached_tokens=0,
                cache_hit_ratio=0.0,
                total_completion_tokens=128,
                prefill_agg_tok_s=prefill_agg,
                prefill_per_stream_tok_s=prefill_agg,
                decode_agg_tok_s=decode_agg,
                decode_per_stream_tok_s=decode_agg,
                ttft_mean_ms=10.0,
                ttft_p50_ms=10.0,
                ttft_p95_ms=12.0,
                ttft_p99_ms=14.0,
                itl_mean_ms=itl_p50,
                itl_p50_ms=itl_p50,
                itl_p95_ms=itl_p99,
                itl_p99_ms=itl_p99,
                max_gap_ms=itl_p99,
                finish_reasons={"length": 1},
                health_diff=bpm.HealthDiff(delta_lazy_graph_captures=lazy),
            )

        def _mk_cell(
            ctx: int,
            conc: int,
            modes: dict[str, bpm.ModeResult],
            lazy: int = 0,
        ) -> bpm.CellResult:
            pf = bpm.estimate_cell_preflight(ctx, conc, 28.0, 16000.0, 1.15, 102.0, 1048576, 32, 16, 16384, 128)
            return bpm.CellResult(
                ctx=ctx,
                ctx_label=bpm.format_ctx_label(ctx),
                concurrency=conc,
                status="OK",
                skip_reason="",
                preflight=pf,
                peak_uma_gib=35.0,
                health_diff=bpm.HealthDiff(delta_lazy_graph_captures=lazy),
                modes=modes,
            )

        # Clean matrix: linear-ish scaling, steady across context, sampled ~= greedy, zero lazy captures.
        clean_cells = [
            _mk_cell(256, 1, {"cold_prefill": _mk_mode("cold_prefill", 9000), "decode_greedy": _mk_mode("decode_greedy", decode_agg=100), "decode_sampled": _mk_mode("decode_sampled", decode_agg=95)}),
            _mk_cell(256, 2, {"cold_prefill": _mk_mode("cold_prefill", 9200), "decode_greedy": _mk_mode("decode_greedy", decode_agg=170), "decode_sampled": _mk_mode("decode_sampled", decode_agg=162)}),
            _mk_cell(8192, 1, {"cold_prefill": _mk_mode("cold_prefill", 10000), "decode_greedy": _mk_mode("decode_greedy", decode_agg=92), "decode_sampled": _mk_mode("decode_sampled", decode_agg=88)}),
            _mk_cell(8192, 2, {"cold_prefill": _mk_mode("cold_prefill", 10100), "decode_greedy": _mk_mode("decode_greedy", decode_agg=155), "decode_sampled": _mk_mode("decode_sampled", decode_agg=148)}),
            _mk_cell(131072, 1, {"cold_prefill": _mk_mode("cold_prefill", 8500), "decode_greedy": _mk_mode("decode_greedy", decode_agg=82), "decode_sampled": _mk_mode("decode_sampled", decode_agg=79)}),
            _mk_cell(131072, 2, {"cold_prefill": _mk_mode("cold_prefill", 8600), "decode_greedy": _mk_mode("decode_greedy", decode_agg=140), "decode_sampled": _mk_mode("decode_sampled", decode_agg=133)}),
        ]
        self.assertEqual(bpm.detect_gaps_and_cliffs(clean_cells), [])

        # Regression matrix: inject every single failure class.
        reg_cells = [
            _mk_cell(
                256,
                1,
                {
                    "cold_prefill": _mk_mode("cold_prefill", 9000),
                    "decode_greedy": _mk_mode("decode_greedy", decode_agg=100),
                    # Sampled cliff: 60 / 100 = 0.60 < 0.85
                    "decode_sampled": _mk_mode("decode_sampled", decode_agg=60),
                },
            ),
            _mk_cell(
                256,
                2,
                {
                    "cold_prefill": _mk_mode("cold_prefill", 9100),
                    # Scaling drop: 108 / 100 = 1.08 < 1.15
                    "decode_greedy": _mk_mode("decode_greedy", decode_agg=108),
                    # Negative scaling: 50 / 60 = 0.83 < 1.0
                    "decode_sampled": _mk_mode("decode_sampled", decode_agg=50),
                },
            ),
            _mk_cell(
                8192,
                1,
                {
                    "cold_prefill": _mk_mode("cold_prefill", 10000),
                    # ITL p99 spike (p50=12ms, p99=280ms)
                    "decode_greedy": _mk_mode("decode_greedy", decode_agg=95, itl_p50=12.0, itl_p99=280.0),
                    "decode_sampled": _mk_mode("decode_sampled", decode_agg=90),
                },
                lazy=3,  # Lazy graph capture
            ),
            _mk_cell(
                131072,
                1,
                {
                    # Prefill context cliff: 4000 / 10000 = 0.40 < 0.65
                    "cold_prefill": _mk_mode("cold_prefill", 4000),
                    # Decode context cliff: 50 / 100 = 0.50 < 0.70
                    "decode_greedy": _mk_mode("decode_greedy", decode_agg=50),
                    # HTTP error
                    "decode_sampled": _mk_mode("decode_sampled", decode_agg=0, failed=1),
                },
            ),
        ]
        findings = bpm.detect_gaps_and_cliffs(reg_cells)
        cats = {f.category for f in findings}
        for expected in (
            "SAMPLED_VS_GREEDY_CLIFF",
            "SCALING_EFFICIENCY_DROP",
            "NEGATIVE_SCALING",
            "LAZY_GRAPH_CAPTURE",
            "ITL_P99_SPIKE",
            "CONTEXT_CLIFF_PREFILL",
            "CONTEXT_CLIFF_DECODE",
            "HTTP_OR_TIMEOUT_ERROR",
        ):
            self.assertIn(expected, cats, f"Missing expected finding category {expected}; got {cats}")

    def test_safety_watchdog_uma_and_temp_abort(self) -> None:
        """Verify live safety watchdog aborts cleanly on UMA spike and writes partial results."""
        # 1) Unit-test temp abort directly (no GPU touched: injected fake reader).
        wd_temp = bpm.SafetyWatchdog(
            uma_abort_gib=105.0,
            temp_abort_c=88.0,
            poll_interval_s=0.05,
            enable_gpu_telemetry=True,
            uma_reader=lambda: 40.0,
            temp_reader=lambda: 91.5,
        )
        wd_temp.sample_once()
        self.assertTrue(wd_temp.abort_event.is_set())
        self.assertIn("TEMP_ABORT", wd_temp.abort_reason or "")

        # 2) End-to-end matrix abort on UMA spike mid-run: first cell runs, then UMA spikes > 105 GiB.
        state = MockServerState()
        state.cold_ttft_s = 0.010
        state.greedy_itl_s = 0.002

        uma_val = {"gib": 30.0}
        calls = {"n": 0}

        def _spiking_uma() -> float:
            calls["n"] += 1
            # Spike after server has served at least 2 requests (after cell 1 completes).
            if state.requests_seen >= 2:
                uma_val["gib"] = 108.5
            return uma_val["gib"]

        with MockServerContext(state) as srv, tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "aborted.json"
            out_md = Path(td) / "aborted.md"
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "qwen4",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256,8192,32768",
                    "--concurrencies",
                    "1",
                    "--modes",
                    "cold_prefill,decode_greedy",
                    "--max-tokens",
                    "4",
                    "--cooldown-ms",
                    "80",
                    "--watchdog-interval-s",
                    "0.05",
                    "--uma-abort-gib",
                    "105.0",
                    "--base-uma-gib",
                    "30.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            report, cells, findings = bpm.run_matrix(args, uma_reader=_spiking_uma)
            self.assertTrue(report["aborted"])
            self.assertIn("UMA_ABORT", report["abort_reason"] or "")
            # Must have stopped early before finishing all 3 cells cleanly.
            self.assertLess(report["summary"]["completed"], 3)
            self.assertGreaterEqual(report["summary"]["aborted_safety"], 1)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            self.assertTrue(any(f.category == "SAFETY_ABORT" for f in findings))
            self.assertIn("ABORTED_SAFETY", out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
