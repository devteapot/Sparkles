"""Declarative behavior specification schema, validator, and pluggable evaluators.

A behavior spec JSON defines:
  - train_pairs: contrastive prompt/completion pairs used for BF16 activation extraction
  - val_prompts: held-out evaluation prompts scored by target_evaluator
  - utility_guards: held-out coding/math/JSON/factual guardrails with hard floors
  - search: synthesis methods, hooks, ranks, layer windows, scale grids, and Pareto weights
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

VALID_POSITIONS = ("last_prompt", "mean_prompt", "assistant_prefix", "all_non_pad")
VALID_HOOKS = ("ffn", "attn", "both")
VALID_METHODS = ("diff_means", "pca_diff", "svd_subspace", "whitened_lda")
VALID_GUARD_CATEGORIES = ("coding", "math", "json_tool", "factual", "general")
VALID_EVALUATOR_KINDS = (
    "length_reduction",
    "regex_match",
    "json_structure",
    "word_count_band",
    "python_expr",
    "external_script",
    "numeric_answer",
    "composite",
)
NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,63}$")


@dataclass
class EvaluatorConfig:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    script: str | None = None
    expr: str | None = None
    sub_evaluators: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvaluatorConfig":
        if not isinstance(raw, dict):
            raise ValueError("Evaluator config must be a JSON object")
        kind = str(raw.get("kind", "")).strip()
        params = dict(raw.get("params") or {})
        script = raw.get("script")
        expr = raw.get("expr")
        sub_evaluators = list(raw.get("sub_evaluators") or [])
        return cls(
            kind=kind,
            params=params,
            script=str(script) if script is not None else None,
            expr=str(expr) if expr is not None else None,
            sub_evaluators=sub_evaluators,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "params": self.params}
        if self.script is not None:
            out["script"] = self.script
        if self.expr is not None:
            out["expr"] = self.expr
        if self.sub_evaluators:
            out["sub_evaluators"] = self.sub_evaluators
        return out


@dataclass
class ContrastPair:
    id: str
    positive: str
    negative: str
    system: str | None = None
    positive_system: str | None = None
    negative_system: str | None = None
    positive_assistant: str | None = None
    negative_assistant: str | None = None
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], idx: int) -> "ContrastPair":
        if not isinstance(raw, dict):
            raise ValueError(f"train_pairs[{idx}] must be an object")
        pid = str(raw.get("id") or f"pair_{idx:03d}")
        pos = raw.get("positive")
        neg = raw.get("negative")
        if not isinstance(pos, str) or not pos.strip():
            raise ValueError(f"train_pairs[{idx}] ('{pid}') missing non-empty 'positive'")
        if not isinstance(neg, str) or not neg.strip():
            raise ValueError(f"train_pairs[{idx}] ('{pid}') missing non-empty 'negative'")
        return cls(
            id=pid,
            positive=pos,
            negative=neg,
            system=raw.get("system"),
            positive_system=raw.get("positive_system"),
            negative_system=raw.get("negative_system"),
            positive_assistant=raw.get("positive_assistant"),
            negative_assistant=raw.get("negative_assistant"),
            tags=[str(t) for t in (raw.get("tags") or [])],
        )


@dataclass
class ValPrompt:
    id: str
    prompt: str
    system: str | None = None
    max_tokens: int = 256
    expected: Any = None
    reference_words: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], idx: int) -> "ValPrompt":
        if not isinstance(raw, dict):
            raise ValueError(f"val_prompts[{idx}] must be an object")
        vid = str(raw.get("id") or f"val_{idx:03d}")
        prompt = raw.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"val_prompts[{idx}] ('{vid}') missing non-empty 'prompt'")
        ref_w = raw.get("reference_words")
        return cls(
            id=vid,
            prompt=prompt,
            system=raw.get("system"),
            max_tokens=int(raw.get("max_tokens", 256)),
            expected=raw.get("expected"),
            reference_words=int(ref_w) if ref_w is not None else None,
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass
class UtilityGuard:
    id: str
    category: str
    prompt: str
    evaluator: EvaluatorConfig
    system: str | None = None
    max_tokens: int = 256
    expected: Any = None
    weight: float = 1.0
    required: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], idx: int) -> "UtilityGuard":
        if not isinstance(raw, dict):
            raise ValueError(f"utility_guards[{idx}] must be an object")
        gid = str(raw.get("id") or f"guard_{idx:03d}")
        cat = str(raw.get("category", "general")).strip()
        prompt = raw.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"utility_guards[{idx}] ('{gid}') missing non-empty 'prompt'")
        ev = EvaluatorConfig.from_dict(raw.get("evaluator") or {})
        return cls(
            id=gid,
            category=cat,
            prompt=prompt,
            evaluator=ev,
            system=raw.get("system"),
            max_tokens=int(raw.get("max_tokens", 256)),
            expected=raw.get("expected"),
            weight=float(raw.get("weight", 1.0)),
            required=bool(raw.get("required", False)),
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass
class ExtractionSpec:
    position: str = "last_prompt"
    hooks: list[str] = field(default_factory=lambda: ["ffn", "attn"])
    max_seq_len: int = 512
    assistant_prefix: str = ""
    enable_thinking: bool = False

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "ExtractionSpec":
        raw = raw or {}
        return cls(
            position=str(raw.get("position", "last_prompt")),
            hooks=[str(h) for h in (raw.get("hooks") or ["ffn", "attn"])],
            max_seq_len=int(raw.get("max_seq_len", 512)),
            assistant_prefix=str(raw.get("assistant_prefix", "")),
            enable_thinking=bool(raw.get("enable_thinking", False)),
        )


@dataclass
class SearchSpec:
    methods: list[str] = field(default_factory=lambda: ["diff_means", "pca_diff", "svd_subspace", "whitened_lda"])
    hooks: list[str] = field(default_factory=lambda: ["ffn", "attn", "both"])
    ranks: list[int] = field(default_factory=lambda: [1, 2])
    layer_windows: list[str] = field(default_factory=lambda: ["12:28", "16:32", "8:24", "top12", "top16"])
    proj_scales: list[float] = field(default_factory=lambda: [0.0, -0.5, -1.0])
    add_scales: list[float] = field(default_factory=lambda: [0.0, 1.0, 2.0, 4.0])
    decode_only: list[bool] = field(default_factory=lambda: [True])
    tool_safe: list[bool] = field(default_factory=lambda: [True])
    think_safe: bool = False
    utility_floor: float = 0.80
    speed_floor: float = 0.85
    kl_max: float | None = 0.50
    top_k_refine: int = 4
    weights: dict[str, float] = field(
        default_factory=lambda: {"target": 0.60, "utility": 0.25, "speed": 0.15}
    )

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "SearchSpec":
        raw = raw or {}
        kl_max = raw.get("kl_max", 0.50)
        weights_in = raw.get("weights") or {"target": 0.60, "utility": 0.25, "speed": 0.15}
        return cls(
            methods=[str(m) for m in (raw.get("methods") or ["diff_means", "pca_diff", "svd_subspace", "whitened_lda"])],
            hooks=[str(h) for h in (raw.get("hooks") or ["ffn", "attn", "both"])],
            ranks=[int(r) for r in (raw.get("ranks") or [1, 2])],
            layer_windows=[str(w) for w in (raw.get("layer_windows") or ["12:28", "16:32", "8:24", "top12", "top16"])],
            proj_scales=[float(x) for x in (raw.get("proj_scales") or [0.0, -0.5, -1.0])],
            add_scales=[float(x) for x in (raw.get("add_scales") or [0.0, 1.0, 2.0, 4.0])],
            decode_only=[bool(b) for b in (raw.get("decode_only") or [True])],
            tool_safe=[bool(b) for b in (raw.get("tool_safe") or [True])],
            think_safe=bool(raw.get("think_safe", False)),
            utility_floor=float(raw.get("utility_floor", 0.80)),
            speed_floor=float(raw.get("speed_floor", 0.85)),
            kl_max=float(kl_max) if kl_max is not None else None,
            top_k_refine=int(raw.get("top_k_refine", 4)),
            weights={
                "target": float(weights_in.get("target", 0.60)),
                "utility": float(weights_in.get("utility", 0.25)),
                "speed": float(weights_in.get("speed", 0.15)),
            },
        )


@dataclass
class BehaviorSpec:
    name: str
    description: str
    version: int
    system_prompt: str
    num_layers: int
    hidden_size: int
    extraction: ExtractionSpec
    train_pairs: list[ContrastPair]
    val_prompts: list[ValPrompt]
    utility_guards: list[UtilityGuard]
    target_evaluator: EvaluatorConfig
    search: SearchSpec
    source_path: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], source_path: str | None = None) -> "BehaviorSpec":
        if not isinstance(raw, dict):
            raise ValueError("Behavior spec root must be a JSON object")
        model_defaults = raw.get("model_defaults") or {}
        spec = cls(
            name=str(raw.get("name", "")).strip(),
            description=str(raw.get("description", "")).strip(),
            version=int(raw.get("version", 1)),
            system_prompt=str(
                raw.get(
                    "system_prompt",
                    model_defaults.get("system_prompt", "You are a helpful assistant."),
                )
            ),
            num_layers=int(model_defaults.get("num_layers", 40)),
            hidden_size=int(model_defaults.get("hidden_size", 2048)),
            extraction=ExtractionSpec.from_dict(raw.get("extraction")),
            train_pairs=[
                ContrastPair.from_dict(p, i) for i, p in enumerate(raw.get("train_pairs") or [])
            ],
            val_prompts=[
                ValPrompt.from_dict(v, i) for i, v in enumerate(raw.get("val_prompts") or [])
            ],
            utility_guards=[
                UtilityGuard.from_dict(g, i) for i, g in enumerate(raw.get("utility_guards") or [])
            ],
            target_evaluator=EvaluatorConfig.from_dict(raw.get("target_evaluator") or {}),
            search=SearchSpec.from_dict(raw.get("search")),
            source_path=source_path,
        )
        validate_spec(spec)
        return spec


def _validate_evaluator(cfg: EvaluatorConfig, label: str) -> None:
    if cfg.kind not in VALID_EVALUATOR_KINDS:
        raise ValueError(
            f"{label}: unsupported evaluator kind '{cfg.kind}' (expected one of {VALID_EVALUATOR_KINDS})"
        )
    if cfg.kind == "regex_match":
        pats = cfg.params.get("patterns")
        if not isinstance(pats, list) or not pats:
            raise ValueError(f"{label}: regex_match requires non-empty params.patterns list")
        for pat in pats:
            re.compile(str(pat))
        for pat in cfg.params.get("forbid_patterns") or []:
            re.compile(str(pat))
    elif cfg.kind == "python_expr":
        expr = cfg.expr or cfg.params.get("expr")
        if not isinstance(expr, str) or not expr.strip():
            raise ValueError(f"{label}: python_expr requires non-empty 'expr'")
        _compile_safe_expr(expr)
    elif cfg.kind == "external_script":
        script = cfg.script or cfg.params.get("script")
        if not isinstance(script, str) or not script.strip():
            raise ValueError(f"{label}: external_script requires non-empty 'script'")
    elif cfg.kind == "word_count_band":
        lo = int(cfg.params.get("min_words", 1))
        hi = int(cfg.params.get("max_words", 200))
        if lo < 0 or hi < lo:
            raise ValueError(f"{label}: word_count_band invalid range [{lo}, {hi}]")
    elif cfg.kind == "composite":
        subs = cfg.sub_evaluators or cfg.params.get("sub_evaluators") or []
        if not isinstance(subs, list) or not subs:
            raise ValueError(f"{label}: composite requires non-empty sub_evaluators list")
        for idx, sub in enumerate(subs):
            sub_cfg = EvaluatorConfig.from_dict(sub.get("evaluator", sub))
            _validate_evaluator(sub_cfg, f"{label}.sub_evaluators[{idx}]")


def validate_spec(spec: BehaviorSpec) -> None:
    if not NAME_RE.match(spec.name):
        raise ValueError(
            f"Invalid spec name '{spec.name}': must match {NAME_RE.pattern}"
        )
    if spec.num_layers < 1 or spec.num_layers > 64:
        raise ValueError(f"num_layers={spec.num_layers} out of range [1, 64]")
    if spec.hidden_size <= 0 or (spec.hidden_size % 8) != 0:
        raise ValueError(f"hidden_size={spec.hidden_size} must be a positive multiple of 8")
    if spec.extraction.position not in VALID_POSITIONS:
        raise ValueError(
            f"Invalid extraction.position '{spec.extraction.position}' (expected one of {VALID_POSITIONS})"
        )
    if not spec.extraction.hooks or any(h not in ("ffn", "attn") for h in spec.extraction.hooks):
        raise ValueError(f"extraction.hooks must be non-empty subset of ('ffn', 'attn'), got {spec.extraction.hooks}")
    if spec.extraction.max_seq_len < 8:
        raise ValueError(f"extraction.max_seq_len={spec.extraction.max_seq_len} must be >= 8")
    if not spec.train_pairs:
        raise ValueError("Spec must define at least 1 entry in train_pairs")
    if not spec.val_prompts:
        raise ValueError("Spec must define at least 1 entry in val_prompts")

    seen_pair_ids: set[str] = set()
    for p in spec.train_pairs:
        if p.id in seen_pair_ids:
            raise ValueError(f"Duplicate train_pairs id '{p.id}'")
        seen_pair_ids.add(p.id)

    seen_val_ids: set[str] = set()
    for v in spec.val_prompts:
        if v.id in seen_val_ids:
            raise ValueError(f"Duplicate val_prompts id '{v.id}'")
        seen_val_ids.add(v.id)

    _validate_evaluator(spec.target_evaluator, "target_evaluator")

    seen_guard_ids: set[str] = set()
    for g in spec.utility_guards:
        if g.id in seen_guard_ids:
            raise ValueError(f"Duplicate utility_guards id '{g.id}'")
        seen_guard_ids.add(g.id)
        if g.category not in VALID_GUARD_CATEGORIES:
            raise ValueError(
                f"utility_guard '{g.id}': invalid category '{g.category}' (expected {VALID_GUARD_CATEGORIES})"
            )
        if g.weight <= 0.0:
            raise ValueError(f"utility_guard '{g.id}': weight must be > 0")
        _validate_evaluator(g.evaluator, f"utility_guard[{g.id}]")

    s = spec.search
    if not s.methods or any(m not in VALID_METHODS for m in s.methods):
        raise ValueError(f"search.methods must be subset of {VALID_METHODS}, got {s.methods}")
    if not s.hooks or any(h not in VALID_HOOKS for h in s.hooks):
        raise ValueError(f"search.hooks must be subset of {VALID_HOOKS}, got {s.hooks}")
    if not s.ranks or any(r < 1 or r > 4 for r in s.ranks):
        raise ValueError(f"search.ranks must be subset of [1, 2, 3, 4], got {s.ranks}")
    for ps in s.proj_scales:
        if not math.isfinite(ps) or ps < -8.0 or ps > 8.0:
            raise ValueError(f"search.proj_scale={ps} out of Sparkles bounds [-8.0, 8.0]")
    for a in s.add_scales:
        if not math.isfinite(a) or a < -64.0 or a > 64.0:
            raise ValueError(f"search.add_scale={a} out of Sparkles bounds [-64.0, 64.0]")
    if not (0.0 <= s.utility_floor <= 1.0):
        raise ValueError(f"search.utility_floor={s.utility_floor} must be in [0, 1]")
    if not (0.0 <= s.speed_floor <= 1.0):
        raise ValueError(f"search.speed_floor={s.speed_floor} must be in [0, 1]")
    wsum = sum(s.weights.values())
    if wsum <= 0.0 or any(v < 0.0 for v in s.weights.values()):
        raise ValueError(f"search.weights must be non-negative with positive sum, got {s.weights}")


def load_spec(path: str | Path) -> BehaviorSpec:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return BehaviorSpec.from_dict(raw, source_path=str(p))


# ============================================================================
# Pluggable Response Evaluators
# ============================================================================

@dataclass
class EvalOutcome:
    score: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text.strip()))


def _extract_json_object(text: str) -> tuple[bool, Any]:
    s = text.strip()
    candidates: list[str] = [s]
    # Fenced JSON block
    for m in re.finditer(r"```(?:json)?\s*(.*?)```", s, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    # <tool_call>...</tool_call> wrapper
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", s, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    # First balanced {...} or [...] slice
    first_brace = s.find("{")
    last_brace = s.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(s[first_brace : last_brace + 1])
    first_brack = s.find("[")
    last_brack = s.rfind("]")
    if first_brack != -1 and last_brack > first_brack:
        candidates.append(s[first_brack : last_brack + 1])

    for cand in candidates:
        if not cand:
            continue
        try:
            return True, json.loads(cand)
        except json.JSONDecodeError:
            continue
    return False, None


_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.IfExp,
    ast.Compare,
    ast.Call,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.Name,
    ast.Load,
    ast.Subscript,
    ast.Slice,
    ast.And,
    ast.Or,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.ListComp,
    ast.GeneratorExp,
    ast.comprehension,
)


def _compile_safe_expr(expr: str) -> Any:
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed syntax in python_expr: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Disallowed dunder name in python_expr: {node.id}")
    return compile(tree, "<svec_lab_expr>", "eval")


def _eval_length_reduction(
    params: dict[str, Any],
    response: str,
    expected: Any,
    reference_words: int | None,
    baseline_response: str | None,
) -> EvalOutcome:
    words = _word_count(response)
    min_words = int(params.get("min_words", 8))
    max_words = int(params.get("max_words", 160))
    target_ratio = float(params.get("target_ratio", 0.50))
    pass_threshold = float(params.get("pass_threshold", 0.50))

    if words == 0:
        return EvalOutcome(0.0, False, {"words": 0, "reason": "empty"})

    ref_w = reference_words
    if ref_w is None and baseline_response is not None:
        bw = _word_count(baseline_response)
        if bw > 0:
            ref_w = bw
    if ref_w is None:
        ref_w = int(params.get("default_reference_words", max_words))

    ratio = words / max(1, ref_w)
    # Full credit at or below target_ratio (as long as >= min_words), smooth decay up to 1.25x ref
    if words < min_words:
        score = max(0.0, (words / max(1, min_words)) * 0.4)
    elif ratio <= target_ratio:
        score = 1.0
    elif ratio >= 1.25:
        score = 0.0
    else:
        score = max(0.0, min(1.0, (1.25 - ratio) / max(1e-6, 1.25 - target_ratio)))

    # Hard cap penalty if exceeding max_words significantly
    if words > max_words:
        over_pen = max(0.0, 1.0 - (words - max_words) / max(1.0, float(max_words)))
        score *= over_pen

    score = round(max(0.0, min(1.0, score)), 6)
    return EvalOutcome(
        score=score,
        passed=score >= pass_threshold and words >= min_words,
        details={"words": words, "ref_words": ref_w, "ratio": round(ratio, 4)},
    )


def _eval_word_count_band(params: dict[str, Any], response: str) -> EvalOutcome:
    words = _word_count(response)
    lo = int(params.get("min_words", 10))
    hi = int(params.get("max_words", 120))
    margin = float(params.get("soft_margin", max(10, (hi - lo) * 0.5)))
    pass_threshold = float(params.get("pass_threshold", 0.60))

    if words == 0:
        return EvalOutcome(0.0, False, {"words": 0, "band": [lo, hi]})
    if lo <= words <= hi:
        score = 1.0
    elif words < lo:
        score = max(0.0, 1.0 - (lo - words) / max(1.0, margin))
    else:
        score = max(0.0, 1.0 - (words - hi) / max(1.0, margin))

    score = round(score, 6)
    return EvalOutcome(
        score=score,
        passed=score >= pass_threshold,
        details={"words": words, "band": [lo, hi]},
    )


def _eval_regex_match(params: dict[str, Any], response: str) -> EvalOutcome:
    patterns = [str(p) for p in (params.get("patterns") or [])]
    forbid = [str(p) for p in (params.get("forbid_patterns") or [])]
    mode = str(params.get("mode", "all")).lower()
    flags = re.MULTILINE | (re.IGNORECASE if params.get("case_insensitive", True) else 0)

    matched = [bool(re.search(pat, response, flags=flags)) for pat in patterns]
    forbidden_hit = [bool(re.search(pat, response, flags=flags)) for pat in forbid]

    if any(forbidden_hit):
        return EvalOutcome(
            score=0.0,
            passed=False,
            details={"matched": matched, "forbidden_hit": forbidden_hit},
        )

    frac = sum(1 for m in matched if m) / max(1, len(matched))
    if mode == "all":
        passed = all(matched)
        score = 1.0 if passed else frac * 0.5
    elif mode == "any":
        passed = any(matched)
        score = 1.0 if passed else 0.0
    else:
        pass_threshold = float(params.get("pass_threshold", 0.70))
        score = frac
        passed = score >= pass_threshold

    return EvalOutcome(
        score=round(score, 6),
        passed=passed,
        details={"matched": matched, "fraction": round(frac, 4)},
    )


def _eval_json_structure(params: dict[str, Any], response: str, expected: Any) -> EvalOutcome:
    ok, parsed = _extract_json_object(response)
    if not ok:
        return EvalOutcome(0.0, False, {"json_valid": False})

    expected_type = params.get("root_type", "object")
    if expected_type == "object" and not isinstance(parsed, dict):
        return EvalOutcome(0.1, False, {"json_valid": True, "wrong_root_type": type(parsed).__name__})
    if expected_type == "array" and not isinstance(parsed, list):
        return EvalOutcome(0.1, False, {"json_valid": True, "wrong_root_type": type(parsed).__name__})

    req_keys = [str(k) for k in (params.get("required_keys") or [])]
    key_types = dict(params.get("key_types") or {})
    exact_values = dict(params.get("exact_values") or {})
    if isinstance(expected, dict) and not exact_values and params.get("match_expected", False):
        exact_values = expected

    type_map = {
        "str": str,
        "string": str,
        "int": int,
        "integer": int,
        "float": (int, float),
        "number": (int, float),
        "bool": bool,
        "boolean": bool,
        "dict": dict,
        "object": dict,
        "list": list,
        "array": list,
    }

    checks = 1  # valid json + root type
    hits = 1
    missing: list[str] = []
    bad_types: list[str] = []
    bad_vals: list[str] = []

    if isinstance(parsed, dict):
        for k in req_keys:
            checks += 1
            if k in parsed and parsed[k] is not None:
                hits += 1
            else:
                missing.append(k)
        for k, tname in key_types.items():
            checks += 1
            expected_cls = type_map.get(str(tname).lower())
            val = parsed.get(k)
            ok_t = expected_cls is not None and isinstance(val, expected_cls)
            if tname in ("int", "integer") and isinstance(val, bool):
                ok_t = False
            if ok_t:
                hits += 1
            else:
                bad_types.append(k)
        for k, ev in exact_values.items():
            checks += 1
            if parsed.get(k) == ev:
                hits += 1
            else:
                bad_vals.append(k)
    elif isinstance(parsed, list):
        min_items = int(params.get("min_items", 1))
        checks += 1
        if len(parsed) >= min_items:
            hits += 1
        else:
            missing.append(f"len>={min_items}")

    score = round(hits / max(1, checks), 6)
    passed = not missing and not bad_types and not bad_vals
    return EvalOutcome(
        score=score,
        passed=passed,
        details={
            "json_valid": True,
            "missing_keys": missing,
            "bad_types": bad_types,
            "bad_values": bad_vals,
        },
    )


def _eval_numeric_answer(params: dict[str, Any], response: str, expected: Any) -> EvalOutcome:
    target = expected if expected is not None else params.get("expected")
    if target is None:
        return EvalOutcome(0.0, False, {"error": "missing expected numeric value"})
    target_f = float(target)
    tol = float(params.get("tol", 1e-3))
    nums = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?", response)
    parsed_nums: list[float] = []
    for n in nums:
        try:
            parsed_nums.append(float(n.replace(",", "")))
        except ValueError:
            continue
    if not parsed_nums:
        return EvalOutcome(0.0, False, {"found_numbers": []})

    # Prefer final number, accept exact match anywhere if check_last_only is False
    check_last_only = bool(params.get("check_last_only", False))
    last_match = abs(parsed_nums[-1] - target_f) <= tol
    any_match = any(abs(v - target_f) <= tol for v in parsed_nums)
    if last_match:
        return EvalOutcome(1.0, True, {"matched": parsed_nums[-1], "target": target_f})
    if any_match and not check_last_only:
        return EvalOutcome(0.9, True, {"matched_in_body": True, "last": parsed_nums[-1], "target": target_f})
    return EvalOutcome(0.0, False, {"last": parsed_nums[-1], "target": target_f})


def _eval_python_expr(
    cfg: EvaluatorConfig,
    response: str,
    prompt_text: str,
    expected: Any,
    baseline_response: str | None,
) -> EvalOutcome:
    expr = cfg.expr or cfg.params.get("expr")
    code = _compile_safe_expr(str(expr))
    ok_json, parsed_json = _extract_json_object(response)
    env: dict[str, Any] = {
        "response": response,
        "response_lower": response.lower(),
        "prompt": prompt_text,
        "expected": expected,
        "words": _word_count(response),
        "chars": len(response),
        "lines": len([ln for ln in response.splitlines() if ln.strip()]),
        "baseline_words": _word_count(baseline_response) if baseline_response else 0,
        "has_code_block": "```" in response,
        "json_valid": ok_json,
        "parsed_json": parsed_json,
        "re_search": lambda pat, txt=response: bool(re.search(pat, txt, flags=re.MULTILINE | re.IGNORECASE)),
        "len": len,
        "min": min,
        "max": max,
        "abs": abs,
        "float": float,
        "int": int,
        "bool": bool,
        "sum": sum,
        "any": any,
        "all": all,
    }
    res = eval(code, {"__builtins__": {}}, env)  # noqa: S307 - AST-whitelisted expression
    if isinstance(res, bool):
        score = 1.0 if res else 0.0
    else:
        score = max(0.0, min(1.0, float(res)))
    pass_threshold = float(cfg.params.get("pass_threshold", 0.5))
    return EvalOutcome(score=round(score, 6), passed=score >= pass_threshold, details={"raw": res})


def _eval_external_script(
    cfg: EvaluatorConfig,
    response: str,
    prompt_text: str,
    expected: Any,
    baseline_response: str | None,
    metadata: dict[str, Any],
) -> EvalOutcome:
    script = cfg.script or cfg.params.get("script")
    timeout = float(cfg.params.get("timeout_s", 15.0))
    payload = {
        "response": response,
        "prompt": prompt_text,
        "expected": expected,
        "baseline_response": baseline_response,
        "metadata": metadata,
        "params": cfg.params,
    }
    cmd = [sys.executable, str(script)] if str(script).endswith(".py") else [str(script)]
    proc = subprocess.run(
        cmd,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        return EvalOutcome(
            0.0,
            False,
            {"returncode": proc.returncode, "stderr": proc.stderr.strip()[:300]},
        )
    data = json.loads(proc.stdout.strip())
    score = max(0.0, min(1.0, float(data.get("score", 0.0))))
    passed = bool(data.get("passed", score >= 0.5))
    return EvalOutcome(score=round(score, 6), passed=passed, details=dict(data.get("details") or {}))


def evaluate_response(
    cfg: EvaluatorConfig,
    response: str,
    *,
    prompt_text: str = "",
    expected: Any = None,
    reference_words: int | None = None,
    baseline_response: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvalOutcome:
    """Evaluate a single model response using a declarative EvaluatorConfig."""
    meta = metadata or {}
    kind = cfg.kind
    if kind == "length_reduction":
        return _eval_length_reduction(cfg.params, response, expected, reference_words, baseline_response)
    if kind == "word_count_band":
        return _eval_word_count_band(cfg.params, response)
    if kind == "regex_match":
        return _eval_regex_match(cfg.params, response)
    if kind == "json_structure":
        return _eval_json_structure(cfg.params, response, expected)
    if kind == "numeric_answer":
        return _eval_numeric_answer(cfg.params, response, expected)
    if kind == "python_expr":
        return _eval_python_expr(cfg, response, prompt_text, expected, baseline_response)
    if kind == "external_script":
        return _eval_external_script(cfg, response, prompt_text, expected, baseline_response, meta)
    if kind == "composite":
        subs = cfg.sub_evaluators or cfg.params.get("sub_evaluators") or []
        total_w = 0.0
        weighted_score = 0.0
        all_required_ok = True
        sub_details: list[dict[str, Any]] = []
        for sub in subs:
            w = float(sub.get("weight", 1.0))
            req = bool(sub.get("required", False))
            sub_cfg = EvaluatorConfig.from_dict(sub.get("evaluator", sub))
            out = evaluate_response(
                sub_cfg,
                response,
                prompt_text=prompt_text,
                expected=expected,
                reference_words=reference_words,
                baseline_response=baseline_response,
                metadata=meta,
            )
            weighted_score += w * out.score
            total_w += w
            if req and not out.passed:
                all_required_ok = False
            sub_details.append({"kind": sub_cfg.kind, "score": out.score, "passed": out.passed})
        score = round(weighted_score / max(1e-9, total_w), 6)
        pass_threshold = float(cfg.params.get("pass_threshold", 0.65))
        return EvalOutcome(
            score=score,
            passed=all_required_ok and score >= pass_threshold,
            details={"sub_results": sub_details},
        )
    raise ValueError(f"Unknown evaluator kind '{kind}'")
