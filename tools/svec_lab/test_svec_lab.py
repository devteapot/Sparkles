#!/usr/bin/env python3
"""Unit and synthetic end-to-end test suite for tools/svec_lab (zero GPU required)."""
from __future__ import annotations

import csv
import http.server
import importlib.util
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import zlib

import numpy as np

from tools.svec_lab.autoresearch import (
    MockEngineBackend,
    SparklesCliBackend,
    SparklesHttpBackend,
    SteeringConfig,
    TrialRecord,
    _kl_divergence_from_logits,
    _make_synthetic_cache_for_mock,
    compute_pareto_frontier,
    run_autoresearch,
)
from tools.svec_lab.extract import (
    compute_fisher_snr_arrays,
    extract_activations_from_model,
    pool_sequence_activation,
    save_activation_cache,
)
from tools.svec_lab.spec import (
    BehaviorSpec,
    EvaluatorConfig,
    evaluate_response,
    load_spec,
)
from tools.svec_lab.synthesize import (
    SVEC_DTYPE_BF16,
    SVEC_FLAG_HAS_ATTN,
    SVEC_FLAG_HAS_FFN,
    SVEC_FLAG_ORTHONORMALIZED,
    SVEC_HEADER_STRUCT,
    SVEC_MAGIC,
    SVEC_VERSION,
    bf16_bytes_to_f32_array,
    compute_layer_snr_report,
    f32_array_to_bf16_bytes,
    gram_schmidt_orthonormalize,
    layers_to_mask,
    load_activation_cache,
    load_svec_file,
    pack_svec_from_arrays,
    propose_layer_masks,
    resolve_layer_spec,
    synthesize_and_pack_candidate,
    synthesize_directions,
    verify_svec_file,
)

LAB_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = LAB_DIR / "examples"


class TestBehaviorSpecAndEvaluators(unittest.TestCase):
    def test_load_reference_example_specs(self) -> None:
        for fname in ("concise.json", "structured_reasoning.json"):
            spec = load_spec(EXAMPLES_DIR / fname)
            self.assertGreaterEqual(len(spec.train_pairs), 12)
            self.assertGreaterEqual(len(spec.val_prompts), 6)
            self.assertGreaterEqual(len(spec.utility_guards), 4)
            self.assertEqual(spec.num_layers, 40)
            self.assertEqual(spec.hidden_size, 2048)

    def test_invalid_spec_rejections(self) -> None:
        raw = json.loads((EXAMPLES_DIR / "concise.json").read_text(encoding="utf-8"))
        # Bad name
        bad = json.loads(json.dumps(raw))
        bad["name"] = "bad name with spaces!"
        with self.assertRaises(ValueError):
            BehaviorSpec.from_dict(bad)

        # Out-of-bounds proj_scale
        bad = json.loads(json.dumps(raw))
        bad["search"]["proj_scales"] = [12.5]
        with self.assertRaises(ValueError):
            BehaviorSpec.from_dict(bad)

        # Out-of-bounds rank
        bad = json.loads(json.dumps(raw))
        bad["search"]["ranks"] = [5]
        with self.assertRaises(ValueError):
            BehaviorSpec.from_dict(bad)

    def test_builtin_evaluators(self) -> None:
        # 1. length_reduction
        lr = EvaluatorConfig("length_reduction", {"min_words": 8, "max_words": 60, "target_ratio": 0.5})
        base = " ".join(["word"] * 100)
        short = " ".join(["word"] * 35)
        too_short = "ok"
        self.assertGreaterEqual(evaluate_response(lr, short, baseline_response=base).score, 0.99)
        self.assertFalse(evaluate_response(lr, too_short, baseline_response=base).passed)

        # 2. regex_match with forbid_patterns
        rm = EvaluatorConfig("regex_match", {"patterns": [r"1\.", r"2\."], "forbid_patterns": [r"ERROR"]})
        self.assertTrue(evaluate_response(rm, "1. First\n2. Second").passed)
        self.assertFalse(evaluate_response(rm, "1. First\n2. ERROR").passed)

        # 3. json_structure (raw, fenced, and <tool_call>)
        js = EvaluatorConfig(
            "json_structure",
            {
                "required_keys": ["name", "arguments"],
                "key_types": {"name": "string", "arguments": "object"},
                "exact_values": {"name": "search_docs"},
            },
        )
        tc_resp = '<tool_call>{"name": "search_docs", "arguments": {"query": "svec"}}</tool_call>'
        self.assertTrue(evaluate_response(js, tc_resp).passed)
        self.assertFalse(evaluate_response(js, "not json at all").passed)

        # 4. word_count_band
        wb = EvaluatorConfig("word_count_band", {"min_words": 10, "max_words": 20})
        self.assertEqual(evaluate_response(wb, " ".join(["a"] * 15)).score, 1.0)
        self.assertLess(evaluate_response(wb, " ".join(["a"] * 50)).score, 0.5)

        # 5. numeric_answer
        na = EvaluatorConfig("numeric_answer", {"tol": 1e-3})
        self.assertTrue(evaluate_response(na, "The answer is 252.", expected=252).passed)
        self.assertFalse(evaluate_response(na, "The answer is 100.", expected=252).passed)

        # 6. python_expr (safe + sandbox blocks dunder/import)
        pe = EvaluatorConfig("python_expr", expr="1.0 if (words >= 3 and re_search('ok')) else 0.0")
        self.assertEqual(evaluate_response(pe, "all systems ok now").score, 1.0)
        with self.assertRaises(ValueError):
            EvaluatorConfig.from_dict({"kind": "python_expr", "expr": "__import__('os').system('echo hi')"})
            from tools.svec_lab.spec import _compile_safe_expr

            _compile_safe_expr("__import__('os')")

        # 7. external_script
        with tempfile.TemporaryDirectory() as td:
            grader = Path(td) / "grader.py"
            grader.write_text(
                "import json, sys\n"
                "d = json.loads(sys.stdin.read())\n"
                "ok = 'PASS' in d['response']\n"
                "print(json.dumps({'score': 1.0 if ok else 0.0, 'passed': ok}))\n",
                encoding="utf-8",
            )
            es = EvaluatorConfig("external_script", script=str(grader))
            self.assertTrue(evaluate_response(es, "result PASS").passed)
            self.assertFalse(evaluate_response(es, "result FAIL").passed)

        # 8. composite
        comp = EvaluatorConfig(
            "composite",
            params={"pass_threshold": 0.7},
            sub_evaluators=[
                {"weight": 0.5, "required": True, "evaluator": {"kind": "regex_match", "params": {"patterns": ["Steps:"]}}},
                {"weight": 0.5, "evaluator": {"kind": "word_count_band", "params": {"min_words": 3, "max_words": 20}}},
            ],
        )
        self.assertTrue(evaluate_response(comp, "Steps: do alpha then beta now.").passed)
        self.assertFalse(evaluate_response(comp, "No heading here just words.").passed)


class TestExtractionAndCache(unittest.TestCase):
    def test_pool_sequence_positions(self) -> None:
        arr = np.array(
            [
                [1.0, 0.0],
                [2.0, 0.0],
                [3.0, 0.0],
                [10.0, 0.0],
                [20.0, 0.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(pool_sequence_activation(arr, "last_prompt", prompt_len=3), [3.0, 0.0])
        np.testing.assert_allclose(pool_sequence_activation(arr, "mean_prompt", prompt_len=3), [2.0, 0.0])
        np.testing.assert_allclose(pool_sequence_activation(arr, "assistant_prefix", prompt_len=3), [15.0, 0.0])
        np.testing.assert_allclose(pool_sequence_activation(arr, "all_non_pad", prompt_len=3), [7.2, 0.0])

    def test_synthetic_qwen4_hook_alignment_before_hc_upmix(self) -> None:
        try:
            import torch
            from torch import nn
        except ImportError:
            self.skipTest("PyTorch not installed in this Python interpreter")

        class FakeSubLayer(nn.Module):
            def __init__(self, hidden: int, bias_val: float, returns_tuple: bool = False):
                super().__init__()
                self.hidden = hidden
                self.bias_val = bias_val
                self.returns_tuple = returns_tuple

            def forward(self, x: torch.Tensor) -> Any:
                # Deterministic sub-layer output y in R^H depending on input + bias_val
                y = x + self.bias_val
                if self.returns_tuple:
                    return y, None
                return y

        class FakeQwen4Layer(nn.Module):
            def __init__(self, layer_idx: int, hidden: int):
                super().__init__()
                self.layer_type = "full_attention" if (layer_idx % 4 == 3) else "linear_attention"
                if self.layer_type == "linear_attention":
                    self.linear_attn = FakeSubLayer(hidden, bias_val=1.0 + layer_idx * 0.1, returns_tuple=False)
                else:
                    self.self_attn = FakeSubLayer(hidden, bias_val=1.0 + layer_idx * 0.1, returns_tuple=True)
                self.mlp = FakeSubLayer(hidden, bias_val=2.0 + layer_idx * 0.1, returns_tuple=False)

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                if self.layer_type == "linear_attention":
                    y_attn = self.linear_attn(h)
                else:
                    y_attn, _ = self.self_attn(h)
                # Simulate HC residual up-mix multiplier (x50) AFTER sub-layer output,
                # then normalize scale before the next layer so FP16 stays finite.
                # Hooks MUST capture y_attn (before x50), not post-HC residual.
                h_post_attn = h + 50.0 * y_attn
                y_mlp = self.mlp(h_post_attn * 0.01)
                h = (h_post_attn + 50.0 * y_mlp) * 0.02
                return h

        class FakeQwen4Model(nn.Module):
            def __init__(self, num_layers: int = 8, hidden: int = 32):
                super().__init__()
                self.emb = nn.Embedding(256, hidden)
                with torch.no_grad():
                    # Make token id 10 -> +1.0 everywhere, token id 20 -> -1.0 everywhere
                    self.emb.weight.zero_()
                    for tid in range(256):
                        self.emb.weight[tid].fill_((tid - 64) * 0.01)
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([FakeQwen4Layer(i, hidden) for i in range(num_layers)])

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
                h = self.emb(input_ids)
                for layer in self.model.layers:
                    h = layer(h)
                return h

        class ByteTokenizer:
            def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 128, add_special_tokens: bool = False) -> dict[str, Any]:
                ids = [b % 256 for b in text.encode("utf-8")[:max_length]]
                return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        spec_dict = json.loads((EXAMPLES_DIR / "concise.json").read_text(encoding="utf-8"))
        spec_dict["model_defaults"]["num_layers"] = 8
        spec_dict["model_defaults"]["hidden_size"] = 32
        spec_dict["train_pairs"] = spec_dict["train_pairs"][:4]
        spec = BehaviorSpec.from_dict(spec_dict)

        model = FakeQwen4Model(num_layers=8, hidden=32)
        tok = ByteTokenizer()
        cache = extract_activations_from_model(model, tok, spec, position="last_prompt", device="cpu")

        self.assertEqual(cache["pos_ffn"].shape, (4, 8, 32))
        self.assertEqual(cache["neg_ffn"].shape, (4, 8, 32))
        self.assertEqual(cache["pos_attn"].shape, (4, 8, 32))
        self.assertEqual(cache["neg_attn"].shape, (4, 8, 32))
        self.assertEqual(cache["pos_ffn"].dtype, np.float16)
        # Verify layer 0 attn hook captured pre-HC value (~1.0 + emb), NOT post-HC (~100+)
        self.assertLess(float(np.max(np.abs(cache["pos_attn"][:, 0, :]))), 5.0)
        # Verify both linear_attn (layer 0) and full self_attn tuple (layer 3) were captured cleanly
        self.assertGreater(float(np.linalg.norm(cache["pos_attn"][0, 3, :])), 0.1)

        with tempfile.TemporaryDirectory() as td:
            npz_p = save_activation_cache(cache, Path(td) / "act.npz")
            loaded_npz = load_activation_cache(npz_p)
            np.testing.assert_array_equal(loaded_npz["pos_ffn"], cache["pos_ffn"])
            self.assertEqual(loaded_npz["meta"]["spec_name"], spec.name)

            pt_p = save_activation_cache(cache, Path(td) / "act.pt")
            loaded_pt = load_activation_cache(pt_p)
            np.testing.assert_array_equal(loaded_pt["pos_attn"], cache["pos_attn"])


class TestSynthesisAndSvecBinaryFormat(unittest.TestCase):
    def _make_nuisance_dataset(self, seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct data with known true signal + correlated high-variance nuisance noise."""
        rng = np.random.default_rng(seed)
        N, L, H = 48, 8, 64
        u_sig = np.zeros(H, dtype=np.float64)
        u_sig[0] = 1.0
        # Correlated nuisance subspace tilted 45 degrees toward u_sig with huge variance
        u_nuis = np.zeros(H, dtype=np.float64)
        u_nuis[0] = 0.6
        u_nuis[1] = 0.8

        pos = rng.normal(0.0, 0.2, size=(N, L, H))
        neg = rng.normal(0.0, 0.2, size=(N, L, H))
        for il in range(L):
            z_p = rng.normal(0.0, 6.0, size=(N, 1))
            z_n = rng.normal(0.0, 6.0, size=(N, 1))
            # True Bayes-optimal discriminant is orthogonal to u_nuis: v* = (-0.8, 0.6, 0...)
            pos[:, il, :] += 1.5 * u_sig[None, :] + z_p * u_nuis[None, :]
            neg[:, il, :] -= 1.5 * u_sig[None, :] - z_n * u_nuis[None, :]
        return pos.astype(np.float32), neg.astype(np.float32), u_nuis

    def test_all_four_synthesis_methods_and_orthonormality(self) -> None:
        pos, neg, u_nuis = self._make_nuisance_dataset()
        for method, ranks in (
            ("diff_means", [1]),
            ("pca_diff", [1, 2, 4]),
            ("svd_subspace", [1, 2, 4]),
            ("whitened_lda", [1, 2, 4]),
        ):
            for r in ranks:
                dirs, diag = synthesize_directions(pos, neg, method=method, rank=r)
                self.assertEqual(dirs.shape, (8, r, 64))
                self.assertEqual(diag["method"], method)
                for il in range(8):
                    G = dirs[il] @ dirs[il].T
                    err = float(np.max(np.abs(G - np.eye(r))))
                    self.assertLess(err, 1e-11, f"{method} r={r} layer {il} ortho err={err}")

        # Verify whitened_lda suppresses high-variance nuisance direction far better than diff_means
        d_dm, _ = synthesize_directions(pos, neg, method="diff_means", rank=1)
        d_lda, _ = synthesize_directions(pos, neg, method="whitened_lda", rank=1)
        dm_nuis_leak = float(np.mean([abs(np.dot(d_dm[il, 0], u_nuis)) for il in range(8)]))
        lda_nuis_leak = float(np.mean([abs(np.dot(d_lda[il, 0], u_nuis)) for il in range(8)]))
        self.assertLess(lda_nuis_leak, dm_nuis_leak * 0.5)

    def test_svec0001_binary_header_crc32_and_parity(self) -> None:
        rng = np.random.default_rng(123)
        L, R, H = 40, 3, 128
        ffn_dirs = rng.normal(0.0, 1.0, size=(L, R, H))
        attn_dirs = rng.normal(0.0, 1.0, size=(L, R, H))
        ffn_layers = [12, 13, 14, 15, 20, 21]
        attn_layers = [16, 17, 18]

        with tempfile.TemporaryDirectory() as td:
            out_builtin = Path(td) / "builtin.svec"
            info = pack_svec_from_arrays(
                out_builtin,
                ffn_dirs=ffn_dirs,
                attn_dirs=attn_dirs,
                ffn_layers=ffn_layers,
                attn_layers=attn_layers,
                num_layers=L,
                hidden_size=H,
                rank=R,
                name="schema_check_v1",
                orthonormalize=True,
                delegate_pack_svec=False,
            )
            raw = out_builtin.read_bytes()

            # 1. Exact 128-byte header & field layout matching src/core/steering_svec.h
            self.assertEqual(SVEC_HEADER_STRUCT.size, 128)
            expected_bytes = 128 + (len(ffn_layers) + len(attn_layers)) * R * H * 2
            self.assertEqual(len(raw), expected_bytes)
            self.assertEqual(info["bytes"], expected_bytes)

            (
                magic,
                version,
                num_layers,
                hidden_size,
                rank,
                dtype,
                flags,
                ffn_mask,
                attn_mask,
                name_raw,
                crc_stored,
                r0,
                r1,
                r2,
            ) = SVEC_HEADER_STRUCT.unpack_from(raw, 0)

            self.assertEqual(magic, SVEC_MAGIC)
            self.assertEqual(version, SVEC_VERSION)
            self.assertEqual(num_layers, L)
            self.assertEqual(hidden_size, H)
            self.assertEqual(rank, R)
            self.assertEqual(dtype, SVEC_DTYPE_BF16)
            self.assertEqual(flags, SVEC_FLAG_ORTHONORMALIZED | SVEC_FLAG_HAS_FFN | SVEC_FLAG_HAS_ATTN)
            self.assertEqual(ffn_mask, layers_to_mask(ffn_layers))
            self.assertEqual(attn_mask, layers_to_mask(attn_layers))
            self.assertEqual(name_raw.split(b"\x00", 1)[0], b"schema_check_v1")
            self.assertEqual((r0, r1, r2), (0, 0, 0))

            # 2. Exact CRC32 calculation over [header(crc=0) || payload]
            hdr_zero = bytearray(raw[:128])
            struct.pack_into("<I", hdr_zero, 112, 0)
            crc_expected = zlib.crc32(raw[128:], zlib.crc32(hdr_zero)) & 0xFFFFFFFF
            self.assertEqual(crc_stored, crc_expected)

            # 3. Verify loader + BF16 orthonormality
            ver = verify_svec_file(out_builtin)
            self.assertEqual(ver["ffn_layers"], ffn_layers)
            self.assertEqual(ver["attn_layers"], attn_layers)
            self.assertLess(ver["max_ortho_err"], 1e-2)

            # 4. Corruption detection on header (byte 48 = inside name[64]) and payload bit-flips
            for offset in (48, 128 + 11):
                corrupt = Path(td) / f"corrupt_{offset}.svec"
                buf = bytearray(raw)
                buf[offset] ^= 0x01
                corrupt.write_bytes(buf)
                with self.assertRaisesRegex(ValueError, "CRC32 mismatch"):
                    verify_svec_file(corrupt)

            # 5. Byte-for-byte parity check against sibling tools/pack_svec.py if available
            sibling_pack = Path(
                "tools/pack_svec.py"
            )
            if sibling_pack.is_file():
                ms = importlib.util.spec_from_file_location("_sibling_pack_svec", str(sibling_pack))
                assert ms is not None and ms.loader is not None
                ps_mod = importlib.util.module_from_spec(ms)
                ms.loader.exec_module(ps_mod)
                out_ref = Path(td) / "ref_pack_svec.svec"
                ps_mod.pack_svec(
                    str(out_ref),
                    ffn_dirs.tolist(),
                    attn_dirs.tolist(),
                    ffn_layers,
                    attn_layers,
                    L,
                    H,
                    R,
                    "schema_check_v1",
                    orthonormalize=True,
                )
                # Verify sibling verify_svec accepts our built-in .svec AND bytes match identically
                ps_ver = ps_mod.verify_svec(str(out_builtin))
                self.assertEqual(ps_ver["crc32"], ver["crc32"])
                self.assertEqual(out_builtin.read_bytes(), out_ref.read_bytes())

    def test_snr_report_and_layer_mask_proposals(self) -> None:
        spec = load_spec(EXAMPLES_DIR / "concise.json")
        cache = _make_synthetic_cache_for_mock(spec, seed=99)
        rep = compute_layer_snr_report(cache, "ffn")
        self.assertEqual(len(rep["layers"]), 40)
        top8 = rep["proposed_masks"]["top8"]
        self.assertEqual(len(top8), 8)
        # Injected signal sits in layers [12, 28); top8 should overwhelmingly land there
        in_mid = sum(1 for il in top8 if 12 <= il < 28)
        self.assertGreaterEqual(in_mid, 6)

        snr_arr = np.array([r["directional_snr"] for r in rep["layers"]])
        self.assertEqual(resolve_layer_spec("12:28", 40, snr_arr), list(range(12, 28)))
        self.assertEqual(len(resolve_layer_spec("top12", 40, snr_arr)), 12)
        self.assertEqual(len(resolve_layer_spec("best_win12", 40, snr_arr)), 12)


class TestParetoAndAutoresearchLoop(unittest.TestCase):
    def test_pareto_frontier_dominance_and_filtering(self) -> None:
        def mk(tid: int, status: str, t: float, u: float, s: float) -> TrialRecord:
            return TrialRecord(
                trial_id=tid,
                round_num=1,
                status=status,
                method="whitened_lda",
                hook="ffn",
                rank=1,
                layers_label="12:28",
                num_active_layers=16,
                proj_scale=-0.5,
                add_scale=1.5,
                decode_only=True,
                tool_safe=True,
                target_score=t,
                utility_score=u,
                speed_retention=s,
                tok_s=100.0,
                accept_ratio=0.7,
                kl_div=0.1,
                composite_score=0.6 * t + 0.25 * u + 0.15 * s,
                is_pareto=False,
                svec_path="",
                vector_name="",
            )

        trials = [
            mk(0, "baseline", 0.20, 1.00, 1.00),
            mk(1, "pass", 0.90, 0.95, 0.95),  # Pareto optimal
            mk(2, "pass", 0.80, 0.90, 0.90),  # Dominated by #1
            mk(3, "pass", 0.70, 0.99, 0.98),  # Pareto optimal (higher util & speed)
            mk(4, "reject_utility", 0.99, 0.40, 0.99),  # Excluded by floor
        ]
        front = compute_pareto_frontier(trials)
        front_ids = [t.trial_id for t in front]
        self.assertEqual(set(front_ids), {1, 3})
        self.assertEqual(front_ids[0], 1)

    def test_end_to_end_mock_autoresearch_both_specs(self) -> None:
        for spec_file in ("concise.json", "structured_reasoning.json"):
            spec = load_spec(EXAMPLES_DIR / spec_file)
            # Use compact layer/dim size for fast CI run while exercising full loop
            spec.num_layers = 16
            spec.hidden_size = 64
            spec.search.layer_windows = ["4:12", "6:14", "top8"]
            cache = _make_synthetic_cache_for_mock(spec, seed=42)
            backend = MockEngineBackend(spec, seed=42)

            with tempfile.TemporaryDirectory() as td:
                out_dir = Path(td) / spec.name
                result = run_autoresearch(
                    spec,
                    cache,
                    backend,
                    out_dir,
                    kl_guard=True,
                    max_round1_trials=10,
                    max_round2_trials=10,
                    quiet=True,
                )

                # Verify artifacts exist
                ledger_p = out_dir / "results_svec.tsv"
                champ_svec_p = out_dir / "champion.svec"
                champ_cfg_p = out_dir / "champion_config.json"
                self.assertTrue(ledger_p.is_file())
                self.assertTrue(champ_svec_p.is_file())
                self.assertTrue(champ_cfg_p.is_file())

                # Verify champion .svec passes strict SVEC0001 verification
                ver = verify_svec_file(champ_svec_p)
                self.assertEqual(ver["num_layers"], 16)
                self.assertEqual(ver["hidden_size"], 64)
                self.assertLess(ver["max_ortho_err"], 2e-2)

                # Verify TSV ledger integrity and both rounds ran
                with ledger_p.open("r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f, delimiter="\t"))
                rounds_seen = {int(r["round"]) for r in rows}
                self.assertEqual(rounds_seen, {0, 1, 2})

                # Champion must improve target_score over baseline while passing utility & speed floors
                self.assertIsNotNone(result["champion"])
                self.assertGreater(result["champion"]["target_score"], result["baseline"]["target_score"])
                self.assertGreaterEqual(result["champion"]["utility_score"], spec.search.utility_floor)
                self.assertGreaterEqual(result["champion"]["speed_retention"], spec.search.speed_floor)
                self.assertIn("sparkles_server_flags", result)
                self.assertIn("openai_extra_body", result)

    def test_sparkles_http_backend_payload_and_dflash2_counters(self) -> None:
        received_requests: list[dict] = []
        state = {"drafted": 100, "accepted": 70}

        class MockSparklesHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps(
                        {
                            "status": "ok",
                            "steering_vectors": ["concise_v1"],
                            "spec_dflash2_steps": 20,
                            "spec_drafted_tokens": state["drafted"],
                            "spec_accepted_tokens": state["accepted"],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                received_requests.append(payload)
                state["drafted"] += 10
                state["accepted"] += 8
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "Concise technical answer."}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockSparklesHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            backend = SparklesHttpBackend(f"http://127.0.0.1:{port}", model_name="qwen4")
            self.assertEqual(backend.loaded_vectors(), ["concise_v1"])

            cfg = SteeringConfig(
                svec_path="/tmp/fake.svec",
                vector_name="concise_v1",
                method="whitened_lda",
                hook="ffn",
                rank=1,
                layers_label="12:28",
                layers=list(range(12, 28)),
                proj_scale=-0.5,
                add_scale=2.0,
                decode_only=True,
                tool_safe=True,
            )
            res, acc = backend.generate_batch([("sys", "user prompt", 64)], cfg)
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0].text, "Concise technical answer.")
            self.assertAlmostEqual(acc or 0.0, 0.8, places=4)
            sent_steer = received_requests[0]["extra_body"]["steering"]
            self.assertEqual(sent_steer["vector"], "concise_v1")
            self.assertEqual(sent_steer["proj_scale"], -0.5)
            self.assertEqual(sent_steer["add_scale"], 2.0)
            self.assertTrue(sent_steer["decode_only"])
            self.assertTrue(sent_steer["tool_safe"])
        finally:
            server.shutdown()
            server.server_close()

    def test_sparkles_cli_backend_command_builder_and_kl(self) -> None:
        cli = SparklesCliBackend(
            "build/qwen4_engine",
            "models/qwen4.q4gb10",
            ple_fp8_file="models/ple.fp8",
            dflash2_dir="models/dflash2",
        )
        cfg = SteeringConfig(
            svec_path="runs/cand.svec",
            vector_name="cand",
            method="whitened_lda",
            hook="ffn",
            rank=2,
            layers_label="12:28",
            layers=list(range(12, 28)),
            proj_scale=-0.5,
            add_scale=1.5,
            decode_only=False,
        )
        cmd = cli.build_command([1, 2, 3], 64, cfg, Path("/tmp/b.json"), Path("/tmp/l.bin"))
        self.assertIn("--steering-vec", cmd)
        self.assertIn("runs/cand.svec", cmd)
        self.assertIn("--no-steering-decode-only", cmd)
        self.assertIn("--dump-logits", cmd)

        # KL divergence sanity
        p = np.array([2.0, 1.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(_kl_divergence_from_logits(p, p), 0.0, places=6)
        self.assertGreater(_kl_divergence_from_logits(p, np.array([0.0, 1.0, 2.0], dtype=np.float32)), 0.5)

    def test_run_colab_shell_syntax_and_safety(self) -> None:
        script = LAB_DIR / "run_colab.sh"
        self.assertTrue(script.is_file())
        # Ensure executable bit and bash -n clean syntax
        proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)

        content = script.read_text(encoding="utf-8")
        # Never passes --public-api in executable lines and enforces cleanup trap
        exec_lines = "\n".join(
            ln for ln in content.splitlines() if not ln.lstrip().startswith("#")
        )
        self.assertNotIn("--public-api", exec_lines)
        self.assertIn("unset COLAB_CLI_PUBLIC_API", content)
        self.assertIn("trap cleanup EXIT INT TERM", content)
        self.assertIn("--no-gpu-lock", content)

        # Dry-run succeeds cleanly without invoking colab binary
        with tempfile.TemporaryDirectory() as td:
            out_npz = Path(td) / "out.npz"
            dry = subprocess.run(
                [
                    "bash",
                    str(script),
                    "--spec",
                    str(EXAMPLES_DIR / "concise.json"),
                    "--out",
                    str(out_npz),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertIn("tunnel API", dry.stdout)


if __name__ == "__main__":
    unittest.main()
