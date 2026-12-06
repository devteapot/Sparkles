"""Sparkles .svec Auto-Research Pipeline (tools.svec_lab).

Generic representation-engineering and control-direction extraction, synthesis,
and Pareto evaluation pipeline for Sparkles (.svec v1 binary format).
"""
from __future__ import annotations

import importlib
from typing import Any

_SPEC_EXPORTS = {
    "BehaviorSpec",
    "ContrastPair",
    "EvalOutcome",
    "EvaluatorConfig",
    "ExtractionSpec",
    "SearchSpec",
    "UtilityGuard",
    "ValPrompt",
    "evaluate_response",
    "load_spec",
    "validate_spec",
}

_SYNTH_EXPORTS = {
    "SVEC_MAGIC",
    "SVEC_VERSION",
    "SVEC_DTYPE_BF16",
    "SVEC_MAX_LAYERS",
    "SVEC_MAX_RANK",
    "SVEC_HEADER_STRUCT",
    "SVEC_FLAG_ORTHONORMALIZED",
    "SVEC_FLAG_HAS_ATTN",
    "SVEC_FLAG_HAS_FFN",
    "compute_layer_snr_report",
    "gram_schmidt_orthonormalize",
    "load_activation_cache",
    "load_svec_file",
    "pack_svec_from_arrays",
    "propose_layer_masks",
    "synthesize_directions",
    "verify_svec_file",
}

__all__ = sorted(_SPEC_EXPORTS | _SYNTH_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SPEC_EXPORTS:
        mod = importlib.import_module(".spec", __name__)
        return getattr(mod, name)
    if name in _SYNTH_EXPORTS:
        mod = importlib.import_module(".synthesize", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
