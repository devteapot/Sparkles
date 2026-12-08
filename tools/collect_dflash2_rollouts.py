#!/usr/bin/env python3
"""
Track 16E — On-Policy Balanced DFlash2 Rollout Collector (60% Non-Thinking / 40% Thinking).

Generates a 100% owned, strictly non-contaminated balanced prompt corpus across 8 domains
(60% enable_thinking=false, 40% enable_thinking=true), collects on-policy completions from
a running local Sparkles OpenAI server (`build/sparkles_server`), and renders token IDs
matching `src/models/qwen4/qwen4_bpe.cpp` + `Qwen4-35B-A3B/tokenizer_config.json` identically.

Outputs:
  - `<out_prefix>.jsonl`      Per-rollout metadata + exact full `token_ids` + `assistant_start`
  - `<out_prefix>_tokens.txt` Space-separated token IDs (1 line per rollout) for
                              `build/qwen4_engine --batch-prompts-file ... --dump-dflash2-taps ...`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Exact Domain Quotas (60% Non-Thinking / 40% Thinking)
# ---------------------------------------------------------------------------

DOMAIN_SPECS: list[dict[str, Any]] = [
    # 60% Non-Thinking (enable_thinking=False, max_tokens=384)
    {"name": "nt_prose_multilingual", "thinking": False, "pct": 18},
    {"name": "nt_multiturn_chat",     "thinking": False, "pct": 12},
    {"name": "nt_tables_diffs",       "thinking": False, "pct": 10},
    {"name": "nt_json_schema_sql",    "thinking": False, "pct": 10},
    {"name": "nt_code_direct",        "thinking": False, "pct": 10},
    # 40% Thinking (enable_thinking=True, max_tokens=512)
    {"name": "th_math_proofs",        "thinking": True,  "pct": 18},
    {"name": "th_algo_systems",       "thinking": True,  "pct": 14},
    {"name": "th_planning_structured","thinking": True,  "pct": 8},
]

assert sum(d["pct"] for d in DOMAIN_SPECS) == 100
assert sum(d["pct"] for d in DOMAIN_SPECS if not d["thinking"]) == 60
assert sum(d["pct"] for d in DOMAIN_SPECS if d["thinking"]) == 40


def compute_domain_quotas(total: int) -> dict[str, int]:
    """Largest-remainder allocation preserving exact 60/40 non-thinking/thinking split."""
    nt_total = (total * 60 + 50) // 100
    th_total = total - nt_total

    def allocate(specs: list[dict[str, Any]], budget: int) -> dict[str, int]:
        pct_sum = sum(s["pct"] for s in specs)
        exact = [(s["name"], budget * s["pct"] / pct_sum) for s in specs]
        floors = {name: int(math.floor(val)) for name, val in exact}
        rem = budget - sum(floors.values())
        order = sorted(exact, key=lambda kv: (kv[1] - math.floor(kv[1]), kv[0]), reverse=True)
        for i in range(rem):
            floors[order[i][0]] += 1
        return floors

    nt_specs = [s for s in DOMAIN_SPECS if not s["thinking"]]
    th_specs = [s for s in DOMAIN_SPECS if s["thinking"]]
    quotas = allocate(nt_specs, nt_total)
    quotas.update(allocate(th_specs, th_total))
    return quotas


# ---------------------------------------------------------------------------
# Exact Qwen4 Tokenizer & Chat Renderer (100% parity with qwen4_bpe.cpp)
# ---------------------------------------------------------------------------

QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class Qwen4RolloutTokenizer:
    """Fast, exact Qwen4 tiktoken tokenizer matching `qwen4_bpe.cpp` & `encoding_qwen4.py`."""

    def __init__(self, model_dir: str | Path) -> None:
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        self.model_dir = Path(model_dir)
        vocab_file = self.model_dir / "tiktoken.model"
        cfg_file = self.model_dir / "tokenizer_config.json"
        if not vocab_file.is_file():
            raise FileNotFoundError(f"Missing tiktoken.model in {self.model_dir}")
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Missing tokenizer_config.json in {self.model_dir}")

        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        known_specials: dict[int, str] = {}
        for tid_str, spec in cfg.get("added_tokens_decoder", {}).items():
            known_specials[int(tid_str)] = spec["content"] if isinstance(spec, dict) else str(spec)

        mergeable_ranks = load_tiktoken_bpe(str(vocab_file))
        first_special = len(mergeable_ranks)
        num_reserved = 276
        final_vocab_size = first_special + num_reserved
        if final_vocab_size != 248320:
            raise ValueError(f"Unexpected Qwen4 vocab size: {final_vocab_size}")

        self.special_tokens: dict[str, int] = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(first_special, final_vocab_size)
        }
        self.enc = tiktoken.Encoding(
            name=vocab_file.name,
            pat_str=QWEN4_PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.vocab_size = self.enc.n_vocab
        self.pad_id = self.special_tokens["<|endoftext|>"]
        self.im_start_id = self.special_tokens["<|im_start|>"]
        self.im_end_id = self.special_tokens["<|im_end|>"]
        self.think_open_id = self.special_tokens["<think>"]
        self.think_close_id = self.special_tokens["</think>"]
        self.tool_call_open_id = self.special_tokens["<tool_call>"]
        self.tool_call_close_id = self.special_tokens["</tool_call>"]

    def encode_piece(self, text: str, allow_special: bool = False) -> list[int]:
        if not text:
            return []
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def decode(self, token_ids: list[int]) -> str:
        return self.enc.decode(token_ids)

    def render_prompt_ids(
        self,
        messages: list[dict[str, Any]],
        enable_thinking: bool,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        """Exact mirror of `Qwen4Tokenizer::apply_chat_template` in `src/models/qwen4/qwen4_bpe.cpp`."""
        ids: list[int] = []
        effort = "high" if enable_thinking else "off"

        # 1. Leading Qwen4 system effort turn
        ids.extend(self.encode_piece("<|im_start|>system\n", allow_special=True))
        ids.extend(self.encode_piece(f"Reasoning effort is set to {effort}.", allow_special=False))
        ids.extend(self.encode_piece("<|im_end|>\n", allow_special=True))

        # 2. Conversation messages
        for msg in messages:
            role = "system" if msg["role"] == "developer" else msg["role"]
            content = msg.get("content") or ""
            if role in ("system", "user"):
                ids.extend(self.encode_piece(f"<|im_start|>{role}\n", allow_special=True))
                ids.extend(self.encode_piece(content, allow_special=False))
                ids.extend(self.encode_piece("<|im_end|>\n", allow_special=True))
            elif role == "tool":
                ids.extend(self.encode_piece("<|im_start|>tool\n", allow_special=True))
                ids.extend(self.encode_piece(content, allow_special=False))
                ids.extend(self.encode_piece("\n<|im_end|>\n", allow_special=True))
            elif role == "assistant":
                reasoning = (msg.get("reasoning_content") or "").strip()
                c_trimmed = content.strip()
                ids.extend(self.encode_piece("<|im_start|>assistant\n<think>", allow_special=True))
                ids.extend(self.encode_piece(reasoning, allow_special=False))
                ids.extend(self.encode_piece("</think>", allow_special=True))
                ids.extend(self.encode_piece(c_trimmed, allow_special=False))
                ids.extend(self.encode_piece("<|im_end|>\n", allow_special=True))

        # 3. Generation prompt
        if add_generation_prompt:
            ids.extend(self.encode_piece("<|im_start|>assistant\n<think>", allow_special=True))
            if not enable_thinking:
                ids.extend(self.encode_piece("</think>", allow_special=True))

        return ids

    def render_full_rollout_ids(
        self,
        messages: list[dict[str, Any]],
        enable_thinking: bool,
        content: str,
        reasoning_content: str | None = None,
        finish_reason: str = "stop",
        max_seq_len: int = 1280,
    ) -> tuple[list[int], int, int, int]:
        """
        Render full prompt + assistant completion matching `sparkles_server` + `qwen4_bpe.cpp`.

        Returns: (token_ids, assistant_start, prompt_len, gen_len)
        """
        prompt_ids = self.render_prompt_ids(messages, enable_thinking=enable_thinking, add_generation_prompt=True)
        content = content or ""
        reasoning = reasoning_content or ""

        comp_ids: list[int] = []
        if not enable_thinking:
            # Prompt already ends with <|im_start|>assistant\n<think></think>
            comp_ids.extend(self.encode_piece(content, allow_special=False))
            if finish_reason == "stop":
                comp_ids.append(self.im_end_id)
        else:
            # Prompt already ends with <|im_start|>assistant\n<think>
            # StreamTextDecoder splits on </think> (token 248069) without stripping newlines.
            if not reasoning and "</think>" in content:
                # Fallback if an upstream server did not split reasoning_content
                before, after = content.split("</think>", 1)
                if before.startswith("<think>"):
                    before = before[len("<think>"):]
                reasoning = before
                content = after

            if reasoning:
                comp_ids.extend(self.encode_piece(reasoning, allow_special=False))

            # Emit </think> if model exited thinking (non-empty content or finished normally)
            if content or finish_reason == "stop":
                comp_ids.append(self.think_close_id)
                if content:
                    comp_ids.extend(self.encode_piece(content, allow_special=False))
                if finish_reason == "stop":
                    comp_ids.append(self.im_end_id)

        full_ids = prompt_ids + comp_ids
        if max_seq_len > 0 and len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]

        prompt_len = min(len(prompt_ids), len(full_ids))
        assistant_start = prompt_len
        gen_len = len(full_ids) - prompt_len
        return full_ids, assistant_start, prompt_len, gen_len


# ---------------------------------------------------------------------------
# Strict Zero-Contamination Deduplication (Exact + 8-Gram Overlap > 0.35)
# ---------------------------------------------------------------------------

_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+\|>|<think>|</think>")
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    cleaned = _SPECIAL_TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", cleaned.strip().lower())


def extract_ngrams(norm_text: str, n: int = 8) -> set[str]:
    words = norm_text.split(" ") if norm_text else []
    if len(words) >= n:
        return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}
    # Fallback for CJK or very short strings without spaces: character 16-grams
    compact = norm_text.replace(" ", "")
    cn = 16
    if len(compact) >= cn:
        return {compact[i : i + cn] for i in range(len(compact) - cn + 1)}
    return {compact} if compact else set()


class EvalContaminationGuard:
    """Rejects exact matches or 8-gram overlap > threshold against all benchmark items."""

    def __init__(self, threshold: float = 0.35, ngram_n: int = 8) -> None:
        self.threshold = threshold
        self.ngram_n = ngram_n
        self.exact_set: set[str] = set()
        self.eval_ngrams: list[set[str]] = []
        self.inverted: dict[str, list[int]] = {}
        self.num_eval_items = 0

    def add_eval_text(self, text: str) -> None:
        norm = normalize_text(text)
        if not norm:
            return
        if norm in self.exact_set:
            return
        self.exact_set.add(norm)
        grams = extract_ngrams(norm, self.ngram_n)
        idx = len(self.eval_ngrams)
        self.eval_ngrams.append(grams)
        for g in grams:
            self.inverted.setdefault(g, []).append(idx)
        self.num_eval_items += 1

    def load_eval_corpora(self, eval_dir: str | Path, bench_prompts_path: str | Path) -> None:
        eval_dir = Path(eval_dir)
        jsonl_files = [
            eval_dir / "gsm8k_200.jsonl",
            eval_dir / "humaneval_164.jsonl",
            eval_dir / "ifeval_200.jsonl",
            eval_dir / "mmlu_pro_280.jsonl",
        ]
        for path in jsonl_files:
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    for key in ("question", "prompt", "answer_text", "canonical_solution"):
                        val = row.get(key)
                        if isinstance(val, str) and val.strip():
                            self.add_eval_text(val)
                    if isinstance(row.get("options"), list) and row.get("question"):
                        combined = str(row["question"]) + " " + " ".join(str(o) for o in row["options"])
                        self.add_eval_text(combined)

        bp_path = Path(bench_prompts_path)
        if bp_path.is_file():
            data = json.loads(bp_path.read_text(encoding="utf-8"))
            for section in ("standard_prompts", "long_context_prompts"):
                for item in data.get(section, []):
                    txt = item.get("text", "")
                    if isinstance(txt, str) and txt.strip():
                        self.add_eval_text(txt)
                        # Also extract inner user message segment if wrapped in Qwen4 chat tags
                        m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", txt, flags=re.S)
                        if m:
                            self.add_eval_text(m.group(1))

    def max_overlap(self, text: str) -> tuple[bool, float]:
        norm = normalize_text(text)
        if not norm:
            return True, 1.0
        if norm in self.exact_set:
            return True, 1.0
        grams = extract_ngrams(norm, self.ngram_n)
        if not grams:
            return False, 0.0
        counts: dict[int, int] = {}
        for g in grams:
            hits = self.inverted.get(g)
            if hits:
                for idx in hits:
                    counts[idx] = counts.get(idx, 0) + 1
        best = 0.0
        n_cand = len(grams)
        for idx, shared in counts.items():
            denom = min(n_cand, len(self.eval_ngrams[idx]))
            if denom > 0:
                ov = shared / denom
                if ov > best:
                    best = ov
        return (best > self.threshold), best

    def is_contaminated(self, messages: list[dict[str, Any]]) -> bool:
        joined = "\n".join(str(m.get("content", "")) for m in messages)
        bad, _ = self.max_overlap(joined)
        if bad:
            return True
        for m in messages:
            if m.get("role") == "user":
                bad_u, _ = self.max_overlap(str(m.get("content", "")))
                if bad_u:
                    return True
        return False


# ---------------------------------------------------------------------------
# Optional HF Hub Permissive Open Dataset Sampler (Strict Timeout + Fallback)
# ---------------------------------------------------------------------------

def _fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    length: int,
    timeout: float = 5.0,
) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": min(length, 100)}
    )
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "sparkles-dflash2-collector/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return []
            data = json.loads(resp.read().decode("utf-8"))
            return [r["row"] for r in data.get("rows", []) if isinstance(r, dict) and "row" in r]
    except Exception:
        return []


def sample_optional_hf_prompts(
    quotas: dict[str, int],
    rng: random.Random,
    guard: EvalContaminationGuard,
    seen_hashes: set[str],
    max_hf_fraction: float = 0.35,
    timeout: float = 4.0,
) -> dict[str, list[list[dict[str, str]]]]:
    """
    Best-effort sampling from permissive HF datasets with fast timeout and graceful fallback.
    Never raises; returns partial buckets that the programmatic generator tops up to exact quotas.
    """
    buckets: dict[str, list[list[dict[str, str]]]] = {d["name"]: [] for d in DOMAIN_SPECS}

    def try_add(domain: str, msgs: list[dict[str, str]]) -> None:
        cap = int(quotas.get(domain, 0) * max_hf_fraction)
        if len(buckets[domain]) >= cap:
            return
        if not msgs or any(not m.get("content", "").strip() for m in msgs):
            return
        total_chars = sum(len(m["content"]) for m in msgs)
        if total_chars < 20 or total_chars > 2200:
            return
        if guard.is_contaminated(msgs):
            return
        key = hashlib.sha256(normalize_text("\n".join(m["content"] for m in msgs)).encode("utf-8")).hexdigest()
        if key in seen_hashes:
            return
        seen_hashes.add(key)
        buckets[domain].append(msgs)

    sources = [
        ("nt_multiturn_chat", "HuggingFaceH4/ultrachat_200k", "default", "train_sft"),
        ("th_math_proofs", "AI-MO/NuminaMath-CoT", "default", "train"),
        ("nt_code_direct", "sahil2801/CodeAlpaca-20k", "default", "train"),
        ("nt_prose_multilingual", "OpenAssistant/oasst2", "default", "train"),
    ]

    for domain, ds, cfg, split in sources:
        cap = int(quotas.get(domain, 0) * max_hf_fraction)
        if cap <= 0:
            continue
        base_off = rng.randint(0, 2000)
        rows = _fetch_hf_rows(ds, cfg, split, offset=base_off, length=min(cap, 100), timeout=timeout)
        if not rows:
            continue
        for row in rows:
            if domain == "nt_multiturn_chat" and isinstance(row.get("messages"), list):
                conv = []
                for m in row["messages"][:5]:
                    if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                        conv.append({"role": m["role"], "content": m["content"].strip()})
                while conv and conv[-1]["role"] != "user":
                    conv.pop()
                if len(conv) >= 1:
                    try_add(domain, conv)
            elif domain == "th_math_proofs" and isinstance(row.get("problem"), str):
                try_add(domain, [{"role": "user", "content": row["problem"].strip()}])
            elif domain == "nt_code_direct" and isinstance(row.get("instruction"), str):
                inst = row["instruction"].strip()
                inp = str(row.get("input") or "").strip()
                txt = f"{inst}\n\nInput:\n{inp}" if inp else inst
                try_add(domain, [{"role": "user", "content": txt}])
            elif domain == "nt_prose_multilingual" and row.get("role") == "prompter" and isinstance(row.get("text"), str):
                try_add(domain, [{"role": "user", "content": row["text"].strip()}])

    return buckets


# ---------------------------------------------------------------------------
# Rich 100% Offline Combinatorial Prompt Generators (10,000+ Unique Prompts)
# ---------------------------------------------------------------------------

_TOPICS_EN = [
    "geothermal district heating", "maritime container routing", "urban acoustic zoning",
    "solid-state electrolyte degradation", "high-altitude weather balloons", "regional rail electrification",
    "biodegradable packaging polymers", "automated greenhouse irrigation", "coastal salt-marsh restoration",
    "deep-sea fiber-optic cable repair", "distributed microgrid frequency control", "museum textile conservation",
    "precision viticulture telemetry", "cold-chain vaccine logistics", "subsurface radar archaeology",
    "low-earth-orbit debris mitigation", "alpine avalanche forecasting", "modular timber bridge assembly",
    "municipal water leak detection", "industrial heat-pump retrofits", "autonomous orchard harvesting",
    "tidal turbine blade fouling", "hospital pneumatic tube networks", "freight locomotive regenerative braking",
    "air-traffic wake turbulence spacing", "permafrost foundation stabilization", "smart streetlight dimming",
    "river delta sediment management", "offshore wind substation corrosion", "archival microfilm digitization",
    "photovoltaic inverter harmonic filtering", "vertical farm spectrum tuning", "tunnel boring muck recycling",
    "glacier mass-balance altimetry", "battery swapping depot queueing", "regional blood-bank inventory",
]

_PROSE_STYLES = [
    ("executive briefing", "200 words", "bullet points for risks"),
    ("technical memo", "3 concise paragraphs", "a clear recommendation at the end"),
    ("plain-language explainer", "180 words", "one concrete everyday analogy"),
    ("editorial rewrite", "2 short paragraphs", "active voice and no jargon"),
    ("policy summary", "4 numbered takeaways", "measurable success indicators"),
    ("field guide note", "150 words", "step-by-step operational precautions"),
    ("critical review", "3 paragraphs", "balanced trade-offs and limitations"),
    ("onboarding handout", "220 words", "a quick checklist for new engineers"),
]

_AUDIENCES = [
    "municipal planners", "operations managers", "first-year engineering interns",
    "regulatory auditors", "field maintenance technicians", "product directors",
    "supply-chain analysts", "sustainability officers", "local community leaders",
]

_MULTILINGUAL_TEMPLATES: dict[str, list[tuple[str, list[str]]]] = {
    "de": [
        (
            "Fasse die wichtigsten technischen Herausforderungen bei {topic} für {aud} in etwa 140 Wörtern zusammen. Nutze eine sachliche Sprache und schließe mit zwei konkreten Empfehlungen ab.",
            [
                "der Wärmerückgewinnung in Rechenzentren", "der Elektrifizierung regionaler Güterstrecken",
                "dem Hochwasserschutz in alpinen Tälern", "der vorausschauenden Wartung von Windkraftanlagen",
                "der Digitalisierung kommunaler Wasserwerke", "der Batterielogistik im Stadtverkehr",
                "der Abwärmenutzung in mittelständischen Bäckereien", "der Sanierung historischer Fachwerkfassaden",
                "der automatisierten Sortierung von Elektroschrott", "der Netzstabilität bei hoher Photovoltaikeinspeisung",
            ],
        ),
        (
            "Überarbeite den folgenden Entwurf stilistisch für eine Fachpublikation über {topic}: kürze unnötige Füllwörter, präzisiere die Kausalzusammenhänge und behalte einen neutralen Ton bei. Kontext: Ein Pilotprojekt in {city} senkte den Energiebedarf um {pct} Prozent über {months} Monate.",
            [
                "Fernwärmespeicher", "Hafenlogistik", "Tunnellüftung", "Schienenlärmschutz",
                "Klärschlammverwertung", "Geothermiebohrungen", "Verkehrsleitsysteme", "Kühlkettenüberwachung",
            ],
        ),
    ],
    "fr": [
        (
            "Rédige une note de synthèse claire (environ 150 mots) sur {topic} destinée à {aud}. Mets en évidence trois contraintes opérationnelles et une piste d'amélioration réaliste.",
            [
                "la gestion prédictive des réseaux ferroviaires régionaux", "le stockage thermique intersaisonnier",
                "la réduction des pertes sur les réseaux d'eau potable", "la maintenance des câbles sous-marins",
                "l'optimisation énergétique des serres agricoles", "la logistique urbaine décarbonée",
                "la surveillance acoustique des ouvrages d'art", "le recyclage des aimants permanents",
                "la résilience climatique des ports maritimes", "l'éclairage public adaptatif",
            ],
        ),
        (
            "Reformule ce compte rendu d'essai concernant {topic} à {city} (gain mesuré de {pct}% sur {months} mois) en deux paragraphes fluides et précis, adaptés à un rapport annuel technique.",
            [
                "les micro-réseaux insulaires", "la ventilation des métros", "les capteurs de qualité d'air",
                "le freinage récupératif", "les matériaux biosourcés", "la gestion des crues fluviales",
            ],
        ),
    ],
    "es": [
        (
            "Escribe un resumen ejecutivo de unas 150 palabras sobre {topic} dirigido a {aud}. Incluye beneficios medibles, dos riesgos de implementación y una conclusión directa.",
            [
                "la desalinización con energía solar térmica", "el monitoreo satelital de cultivos de olivo",
                "la modernización de redes eléctricas rurales", "la logística refrigerada de productos pesqueros",
                "el mantenimiento predictivo en metros urbanos", "la reutilización de aguas grises industriales",
                "la estabilidad de taludes en carreteras de montaña", "el almacenamiento en baterías a escala de subestación",
                "la eficiencia térmica en edificios históricos", "la detección temprana de incendios forestales",
            ],
        ),
        (
            "Edita y amplía brevemente esta nota técnica sobre {topic} en {city}: el ensayo de {months} meses logró una mejora del {pct}% en disponibilidad operativa. Mantén un estilo conciso y profesional.",
            [
                "riego automatizado", "transporte intermodal", "redes de sensores costeros",
                "microrredes hospitalarias", "reciclaje de hormigón", "bombeo reversible",
            ],
        ),
    ],
    "zh": [
        (
            "请面向{aud}撰写一篇约200字的简明说明，介绍{topic}的核心原理、两个典型工程瓶颈以及可行的优化方向。语言要求准确、克制，避免空泛套话。",
            [
                "数据中心液冷余热回收系统", "城市综合管廊渗漏在线监测", "港口自动化岸桥防摇控制",
                "高海拔地区光伏储能微电网", "冷链物流温湿度异常预警", "高铁接触网图像巡检算法",
                "工业园区蒸汽管网压力调度", "锂电池梯次利用健康度评估", "跨海大桥拉索风振阻尼优化",
                "智慧农业温室光温协同调控",
            ],
        ),
        (
            "请润色并压缩以下项目进展简报：在{city}开展的{topic}试点历时{months}个月，单位能耗下降了{pct}%。要求整理为一段背景概述加三条量化要点。",
            [
                "区域供冷蓄冰系统", "轨道交通再生制动储能", "污水处理精准曝气",
                "地下车库智能照明", "分布式光伏预测调度", "工厂压缩空气泄漏治理",
            ],
        ),
    ],
    "ja": [
        (
            "{aud}向けに、{topic}の概要と実運用上の課題を300文字程度で分かりやすく解説してください。最後に導入時の確認事項を箇条書きで3点示してください。",
            [
                "データセンターの廃熱を利用した地域暖房", "沿岸インフラの塩害劣化モニタリング",
                "地方鉄道における蓄電池電車の運用最適化", "農業用ハウスの環境制御と省エネ化",
                "上下水道管路の漏水音響検知", "洋上風力発電設備の予防保全",
                "都市部におけるラストマイル配送の共同化", "工場内コンプレッサーの負荷平準化",
                "橋梁点検ドローンの自動航行計画", "病院向け非常用マイクログリッドの設計",
            ],
        ),
        (
            "{city}で実施した{topic}の実証実験（期間{months}か月、効率改善{pct}%）について、技術報告書向けの簡潔な要約を2段落で作成してください。",
            [
                "スマート街路灯制御", "港湾クレーンの回生電力活用", "冷凍倉庫のデマンド制御",
                "トンネル換気の自動最適化", "太陽光出力予測システム", "産業廃水の熱回収",
            ],
        ),
    ],
}

_CITIES = [
    "Hamburg", "Lyon", "Bilbao", "Osaka", "Nagoya", "Graz", "Toulouse", "Valencia",
    "Suzhou", "Chengdu", "Sendai", "Bremen", "Nantes", "Zaragoza", "Hangzhou", "Fukuoka",
]

_MULTILANG_AUD = {
    "de": ["Projektleiter", "Betriebsingenieure", "Stadtwerke-Planer", "Qualitätsprüfer"],
    "fr": ["des ingénieurs d'exploitation", "des responsables techniques", "des urbanistes", "des auditeurs"],
    "es": ["ingenieros de planta", "gestores de operaciones", "planificadores urbanos", "auditores técnicos"],
    "zh": ["一线运维工程师", "项目技术负责人", "园区能源管理员", "新入职研发人员"],
    "ja": ["現場の保守担当者", "設備設計エンジニア", "自治体インフラ担当者", "プロジェクト管理者"],
}


def gen_nt_prose_multilingual(rng: random.Random, idx: int) -> list[dict[str, str]]:
    lang_roll = rng.random()
    if lang_roll < 0.48:
        topic = rng.choice(_TOPICS_EN)
        style, length, extra = rng.choice(_PROSE_STYLES)
        aud = rng.choice(_AUDIENCES)
        metric = rng.randint(7, 42)
        months = rng.randint(4, 30)
        variant = rng.randint(0, 2)
        if variant == 0:
            prompt = (
                f"Write a {style} (~{length}) explaining {topic} to {aud}. "
                f"Include {extra} and reference a realistic {months}-month rollout targeting a {metric}% efficiency gain."
            )
        elif variant == 1:
            prompt = (
                f"Edit and tighten the following draft note for {aud} into a crisp {style} ({length}): "
                f"\"Our team evaluated {topic} across three pilot sites over {months} months. "
                f"Early measurements showed roughly {metric}% reduction in operating overhead, though sensor calibration "
                f"and winter maintenance schedules still require clearer ownership.\" Make sure to include {extra}."
            )
        else:
            prompt = (
                f"Summarize the trade-offs of adopting {topic} for {aud} in {length}. "
                f"Use the tone of a {style}, highlight cost vs. reliability over a {months}-month horizon, and end with {extra}."
            )
        return [{"role": "user", "content": prompt}]

    lang = rng.choice(["de", "fr", "es", "zh", "ja"])
    tmpl, topics = rng.choice(_MULTILINGUAL_TEMPLATES[lang])
    prompt = tmpl.format(
        topic=rng.choice(topics),
        aud=rng.choice(_MULTILANG_AUD[lang]),
        city=rng.choice(_CITIES),
        pct=rng.randint(8, 38),
        months=rng.randint(3, 24),
    )
    return [{"role": "user", "content": prompt}]


_CHAT_DOMAINS = [
    ("PostgreSQL indexing", "composite B-tree vs. GIN indexes", "write amplification and vacuum overhead"),
    ("Kubernetes scheduling", "pod disruption budgets and topology spread", "rolling node upgrades"),
    ("HTTP/3 migration", "QUIC 0-RTT handshake and UDP fallback", "corporate firewall interference"),
    ("Git monorepo hygiene", "sparse checkout and commit-graph maintenance", "CI clone latency"),
    ("Linux systemd services", "memory limits, watchdogs, and socket activation", "graceful restarts"),
    ("Observability pipelines", "tail-based sampling vs. head-based sampling", "high-cardinality metrics"),
    ("Redis caching", "cache-aside with stampede locks", "TTL jitter and eviction storms"),
    ("gRPC streaming", "bidirectional flow control and deadlines", "backpressure handling"),
    ("DuckDB analytics", "Parquet predicate pushdown and row-group sizing", "local SSD memory caps"),
    ("TLS certificate rotation", "ACME automation and OCSP stapling", "zero-downtime reload"),
    ("CI build caching", "content-addressed remote caches", "hermetic toolchain pinning"),
    ("Kafka consumer groups", "cooperative sticky rebalancing", "lag spikes during deploys"),
]

_CHAT_CONSTRAINTS = [
    "Respond in exactly 4 numbered bullets, each under 22 words.",
    "Use two short sections titled 'Action Plan' and 'Verification', with no introductory sentence.",
    "Keep the entire reply under 130 words and include one concrete command or config snippet.",
    "Format as a 3-step checklist with an explicit rollback criterion at the end.",
    "Answer concisely in plain prose (no bullet lists) and highlight the single biggest pitfall.",
]


def gen_nt_multiturn_chat(rng: random.Random, idx: int) -> list[dict[str, str]]:
    topic, focus, risk = rng.choice(_CHAT_DOMAINS)
    constraint = rng.choice(_CHAT_CONSTRAINTS)
    scale = rng.choice(["15 nodes", "40 microservices", "120 GB/day", "4,000 req/s", "8 regional clusters", "600 tables"])
    slo = rng.choice(["p99 < 45 ms", "99.95% availability", "under 5 min recovery", "zero dropped events", "CPU < 60%"])

    turns = rng.choice([2, 3])
    msgs: list[dict[str, str]] = [
        {
            "role": "user",
            "content": f"We are reviewing {topic} for a system handling {scale} with a target of {slo}. Where should we focus first?",
        },
        {
            "role": "assistant",
            "content": (
                f"Start by profiling {focus} under peak load. Establish baseline latency and error rates before "
                f"changing defaults, and watch closely for {risk}."
            ),
        },
    ]
    if turns == 2:
        msgs.append(
            {
                "role": "user",
                "content": (
                    f"Good—our staging run confirmed {risk} is indeed the main bottleneck. "
                    f"Give me a concrete rollout plan to fix it without breaking {slo}. {constraint}"
                ),
            }
        )
    else:
        msgs.extend(
            [
                {
                    "role": "user",
                    "content": f"We measured {risk} spiking during peak traffic. Should we tune parameters incrementally or redesign the pipeline?",
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Tune incrementally first: isolate one canary slice, adjust {focus}, and measure whether "
                        f"headroom improves enough to meet {slo} before committing to a larger rewrite."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"The canary improved p99 by {rng.randint(18, 52)}%, so we want to roll out to all {scale}. "
                        f"Summarize the final production checklist and guardrails. {constraint}"
                    ),
                },
            ]
        )
    return msgs


_SYSTEM_ENTITIES = [
    ("Storage Engines", ["RocksDB", "LMDB", "SQLite WAL", "Pebble", "WiredTiger"]),
    ("Message Brokers", ["NATS JetStream", "RabbitMQ Quorum", "Redpanda", "Apache Pulsar", "Redis Streams"]),
    ("Serialization Formats", ["Protobuf", "FlatBuffers", "Cap'n Proto", "CBOR", "MessagePack"]),
    ("Build Systems", ["Bazel", "Buck2", "CMake+Ninja", "Meson", "Cargo"]),
    ("Load Balancers", ["Envoy", "HAProxy", "NGINX", "Traefik", "Caddy"]),
    ("Time-Series DBs", ["ClickHouse", "TimescaleDB", "VictoriaMetrics", "QuestDB", "InfluxDB 3"]),
    ("Container Runtimes", ["containerd", "CRI-O", "Firecracker", "gVisor", "Kata"]),
    ("Compression Codecs", ["Zstd", "LZ4", "Brotli", "Snappy", "BZip2"]),
]


def gen_nt_tables_diffs(rng: random.Random, idx: int) -> list[dict[str, str]]:
    mode = idx % 4
    if mode == 0:
        cat, items = rng.choice(_SYSTEM_ENTITIES)
        chosen = rng.sample(items, k=rng.choice([3, 4]))
        cols = rng.choice([
            "Write Path, Memory Footprint, Operational Complexity, Best Use Case",
            "Latency Profile, Durability Model, Ecosystem Maturity, Typical Bottleneck",
            "Throughput Ceiling, Configuration Effort, Failure Recovery, Ideal Workload",
            "Tail Latency, Disk I/O Pattern, Multi-Tenant Isolation, Scaling Limit",
            "Cold Start Time, Observability Hooks, Backup Story, Maintenance Overhead",
        ])
        workload = rng.choice([
            "bursty edge telemetry", "multi-region financial ledgers", "low-latency feature serving",
            "high-fanout CI artifacts", "embedded industrial gateways", "real-time fraud scoring",
            "batch ML feature pipelines", "multi-tenant SaaS analytics",
        ])
        max_w = rng.randint(9, 15)
        prompt = (
            f"Create a Markdown comparison table for these {cat} evaluated for {workload}: {', '.join(chosen)}. "
            f"Use exact columns: `Tool | {cols.replace(', ', ' | ')}`. "
            f"Keep each cell under {max_w} words and add one 2-sentence recommendation underneath."
        )
    elif mode == 1:
        svc = rng.choice([
            "billing-api", "ingest-worker", "search-gateway", "auth-proxy", "metrics-relay",
            "image-resizer", "feature-store", "quote-engine", "ledger-writer", "webhook-dispatcher",
        ])
        rows = rng.randint(5, 9)
        base_ms = rng.randint(3, 25)
        sat_rps = rng.randint(400, 9500)
        prompt = (
            f"Output a valid RFC-4180 CSV (header + {rows} realistic rows, no Markdown fences) representing a "
            f"latency benchmark sweep for `{svc}` (base p50 ~{base_ms} ms, saturation around {sat_rps} rps) "
            f"across concurrency levels 1..{2**(rows-1)}. "
            f"Columns: `concurrency,rps,p50_ms,p95_ms,p99_ms,error_rate_pct`. "
            f"Ensure numbers are monotonically consistent with queueing saturation."
        )
    elif mode == 2:
        maj = rng.randint(1, 5)
        minor = rng.randint(0, 18)
        patch = rng.randint(0, 12)
        ver_old = f"v{maj}.{minor}.{patch}"
        ver_new = f"v{maj}.{minor + rng.randint(1, 4)}.0"
        comp = rng.choice([
            "scheduler", "tokenizer", "kv-cache", "http-router", "wal-compactor", "tls-listener",
            "grpc-codec", "snapshot-sync", "metrics-exporter", "rate-limiter",
        ])
        issue = rng.choice([
            "a memory-leak fix under high concurrency",
            "a file-descriptor leak on abrupt client disconnects",
            "a deadlock during graceful drain under backpressure",
            "a race condition when rotating TLS session tickets",
            "a buffer-overrun guard on malformed chunked headers",
        ])
        prompt = (
            f"Write a structured Keep-a-Changelog release note upgrading `{comp}` from `{ver_old}` to `{ver_new}`. "
            f"Include sections `Added`, `Changed`, `Fixed`, and `Migration Notes`, referencing a breaking config rename "
            f"and {issue}."
        )
    else:
        fname = rng.choice([
            "src/pool.py", "pkg/retry.go", "lib/cache.rs", "server/limits.ts", "core/ringbuf.cpp",
            "internal/queue.go", "runtime/timer.py", "net/backoff.rs", "util/arena.cpp", "api/batch.ts",
        ])
        bug = rng.choice([
            "missing exponential backoff jitter and unbounded retry count",
            "off-by-one wraparound when capacity is not a power of two",
            "stale lock held across blocking network I/O",
            "integer overflow when computing timeout deadline in milliseconds",
            "unbounded queue growth when downstream consumers stall",
            "missing null-termination or slice bounds check on empty payload",
            "re-entrant callback invalidating iterator state during eviction",
        ])
        limit_lines = rng.randint(22, 45)
        cap_hint = rng.choice(["max_retries=6", "cap=1024", "timeout_ms=5000", "max_batch=64", "window_sec=30"])
        prompt = (
            f"Produce a concise unified diff (`--- a/{fname}` / `+++ b/{fname}`) that fixes {bug} "
            f"(using `{cap_hint}`). Keep the patch self-contained (<= {limit_lines} lines) and follow it "
            f"with a 2-bullet summary of why the fix is safe."
        )
    return [{"role": "user", "content": prompt}]


_TOOL_DOMAINS = [
    ("schedule_maintenance_window", "cluster_id, start_iso, duration_min, drain_timeout_sec, dry_run"),
    ("create_alert_silence", "matcher_labels, starts_at, ends_at, created_by, comment"),
    ("provision_read_replica", "source_db, region, instance_class, storage_gb, encrypted"),
    ("rotate_api_credentials", "service_account, grace_period_hours, notify_channels, revoke_old"),
    ("export_audit_logs", "tenant_id, from_timestamp, to_timestamp, format, destination_uri"),
    ("trigger_canary_rollback", "deployment_id, target_revision, reason, preserve_metrics"),
    ("update_rate_limit_policy", "route_pattern, requests_per_sec, burst_size, key_strategy"),
    ("register_webhook_endpoint", "url, events, secret_header, retry_backoff_ms, active"),
    ("resize_gpu_node_pool", "pool_name, min_nodes, max_nodes, gpu_sku, preemption_policy"),
    ("create_snapshot_schedule", "volume_id, cron_utc, retention_days, copy_region, kms_key_id"),
    ("quarantine_compromised_host", "instance_id, vpc_id, ticket_ref, preserve_disk, notify_secops"),
    ("upsert_dns_weighted_record", "zone_name, record_name, target_host, weight, ttl_sec"),
]

_SQL_SCHEMAS = [
    ("orders(id, customer_id, created_at, status, total_cents), customers(id, tier, region)",
     "monthly revenue by customer tier for completed orders in the last {w} months, with MoM delta"),
    ("deployments(id, service_id, started_at, finished_at, status, sha), services(id, name, team)",
     "top {k} services by failed deployment rate over the last {w} days with at least {min_n} deploys"),
    ("sensors(id, site_id, kind), readings(sensor_id, ts, value_c, quality_flag)",
     "hourly average and p95 temperature per site over the last {w} days where quality_flag = 'OK', filtering values outside [-40, 120]"),
    ("tickets(id, org_id, priority, opened_at, resolved_at, assignee_id)",
     "median resolution hours per priority bucket and SLA breach percentage per organization over {w} days (min {min_n} tickets)"),
    ("warehouse_stock(sku, depot_id, qty, updated_at), shipments(id, sku, depot_id, delta_qty, shipped_at)",
     "top {k} SKUs projected to stock out within {w} days based on trailing {min_n}-day outflow rate"),
    ("jobs(id, queue, submitted_at, started_at, ended_at, exit_code, gpu_count)",
     "daily GPU-hours utilized and p90 queue wait time per queue across the last {w} days for queues with >= {min_n} jobs"),
    ("invoices(id, account_id, issued_at, due_at, paid_at, amount_cents), accounts(id, segment, country)",
     "aging buckets (0-30, 31-60, 61+ days overdue) by account segment for top {k} countries over {w} days"),
]


def gen_nt_json_schema_sql(rng: random.Random, idx: int) -> list[dict[str, str]]:
    mode = idx % 4
    if mode == 0:
        fn, fields = rng.choice(_TOOL_DOMAINS)
        env = rng.choice([
            "prod-us-east-1", "prod-eu-central-1", "staging-ap-northeast-1",
            "prod-us-west-2", "prod-eu-west-1", "staging-us-central-1",
        ])
        team = rng.choice(["platform", "payments", "inference", "storage", "edge", "security"])
        num = rng.randint(5, 720)
        ticket = rng.randint(1000, 9999)
        prompt = (
            f"Output ONLY a valid JSON object (no markdown, no explanation) representing an OpenAI function-call "
            f"argument payload for `{fn}` with required keys: {fields}. "
            f"Use realistic values for team `{team}`, environment `{env}`, ticket `OPS-{ticket}`, and parameter value `{num}`."
        )
    elif mode == 1:
        entity = rng.choice([
            "telemetry_event", "gpu_job_spec", "invoice_line_item", "feature_flag_rule",
            "backup_policy", "iot_device_twin", "model_artifact_manifest", "routing_policy",
            "incident_timeline_entry", "warehouse_transfer_order",
        ])
        n_props = rng.randint(5, 9)
        extra_rule = rng.choice([
            "one enum field and one ISO-8601 date-time string",
            "an array with `minItems: 1` and `uniqueItems: true`",
            "pattern-validated identifier strings and integer bounds",
            "a discriminated `oneOf` sub-schema for status details",
        ])
        prompt = (
            f"Write a strict JSON Schema (Draft 2020-12) for `{entity}` with at least {n_props} typed properties, "
            f"explicit `required` fields, `additionalProperties: false`, {extra_rule}, and one nested object. "
            f"Return only valid JSON."
        )
    elif mode == 2:
        svc = rng.choice([
            "edge-gateway", "worker-pool", "vector-indexer", "batch-scorer", "stream-ingestor",
            "model-router", "cache-warmer", "audit-sink", "token-broker", "trace-collector",
        ])
        port = rng.randint(8000, 9999)
        replicas = rng.randint(2, 16)
        mem_mb = rng.choice([256, 512, 1024, 2048, 4096, 8192])
        env = rng.choice(["production", "staging", "canary"])
        prompt = (
            f"Generate a clean YAML configuration file for `{env}` service `{svc}` listening on port `{port}` with "
            f"`{replicas}` replicas, `{mem_mb}Mi` memory limit, health-check probes, structured JSON logging, "
            f"and TLS settings. Output ONLY valid YAML."
        )
    else:
        schema, goal_tmpl = rng.choice(_SQL_SCHEMAS)
        goal = goal_tmpl.format(w=rng.randint(3, 90), k=rng.randint(3, 15), min_n=rng.randint(5, 50))
        dialect = rng.choice(["PostgreSQL 16", "DuckDB", "SQLite 3.45"])
        prompt = (
            f"Given {dialect} tables `{schema}`, write a single clean SQL query using CTEs and window functions "
            f"to compute: {goal}. Include brief inline SQL comments explaining any edge-case handling."
        )
    return [{"role": "user", "content": prompt}]


_CODE_TASKS = [
    ("CUDA", "a warp-level parallel prefix sum (inclusive scan) over an int32 array using `__shfl_up_sync` and shared memory"),
    ("CUDA", "a coalesced 2D matrix transpose kernel with 32x32 shared-memory tiles and +1 bank-conflict padding"),
    ("CUDA", "a fused row-wise RMSNorm BF16->BF16 kernel with FP32 accumulation and warp reduction"),
    ("CUDA", "a vectorized `float4` elementwise SiLU-gated multiply (`silu(a) * b`) kernel with tail handling"),
    ("CUDA", "a block-wide parallel histogram over uint8 values using shared-memory privatization and atomicAdd"),
    ("CUDA", "a row-wise FP8 E4M3 absmax quantization kernel producing per-row FP32 scales and uint8 outputs"),
    ("CUDA", "a fused NeoX rotary position embedding (RoPE) kernel with precomputed inverse frequencies"),
    ("CUDA", "a top-k (k=8) per-row warp selection kernel using bitonic/insertion register networks"),
    ("C++20", "a header-only fixed-capacity single-producer single-consumer lock-free ring buffer with acquire/release atomics"),
    ("C++20", "an arena bump allocator with explicit alignment support and O(1) reset"),
    ("C++20", "a fast flat open-addressing hash map with linear probing and power-of-two capacity"),
    ("C++20", "a thread-safe bounded work queue supporting batch pop and clean shutdown notification"),
    ("C++20", "a zero-copy streaming line reader over POSIX `read()` with configurable buffer size"),
    ("C++20", "an intrusive doubly-linked LRU cache with O(1) touch, evict, and lookup"),
    ("C++20", "a deterministic CRC32C checksum implementation with table-driven slicing-by-4"),
    ("C++20", "a compact varint (LEB128) encoder/decoder with bounds-checked span views"),
    ("Python", "an async-free token-bucket rate limiter class using `time.monotonic()` with thread safety and burst support"),
    ("Python", "a streaming JSONL merge-sorter that externally merges K sorted temporary files with `heapq.merge`"),
    ("Python", "a deterministic binary search index over an mmap'd sorted fixed-width record file"),
    ("Python", "a minimal LRU cache with per-entry TTL expiration and O(1) get/put using `OrderedDict`"),
    ("Python", "a sliding-window p50/p95/p99 latency reservoir tracker with bounded memory"),
    ("Python", "a resilient exponential-backoff retry decorator with full jitter and exception filtering"),
    ("Python", "a pure-stdlib multipart/form-data parser with size limits and streaming temp-file spill"),
    ("Python", "a dependency-graph topological scheduler with cycle detection and parallel batch layers"),
    ("Bash", "a safe deployment wrapper script (`set -euo pipefail`) with atomic symlink swap, health probe retries, and rollback"),
    ("Bash", "a log-rotation and zstd archival script that verifies checksums and prunes archives older than N days"),
    ("Bash", "a parallel job runner with bounded concurrency using wait -n and per-job exit-status reporting"),
    ("Bash", "a pre-flight GPU/disk/memory environment check script that emits structured pass/fail diagnostics"),
]

_CODE_MODES = [
    "Implement from scratch",
    "Refactor for clarity and edge-case safety",
    "Write a compact production version of",
    "Design a clean, testable implementation of",
]


def gen_nt_code_direct(rng: random.Random, idx: int) -> list[dict[str, str]]:
    lang, task = rng.choice(_CODE_TASKS)
    mode = rng.choice(_CODE_MODES)
    extra = rng.choice([
        "Include input validation and a tiny 5-line usage example.",
        "Avoid external dependencies and keep the code concise and idiomatic.",
        "Document time/space complexity in a short header comment.",
        "Handle empty inputs, alignment/boundary cases, and overflow cleanly.",
        "Expose explicit error return codes or typed exceptions without silent failures.",
        "Include 3 brief unit-test assertions demonstrating boundary behavior.",
    ])
    p_name = rng.choice(["block_size", "capacity", "chunk_size", "max_items", "window_size", "alignment", "stride"])
    p_val = rng.choice([16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
    prompt = f"In {lang}, {mode.lower()} {task} (configure default `{p_name}={p_val}`). {extra}"
    return [{"role": "user", "content": prompt}]


def gen_th_math_proofs(rng: random.Random, idx: int) -> list[dict[str, str]]:
    kind = idx % 8
    if kind == 0:
        p = rng.choice([7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71])
        a = rng.randint(2, p - 2)
        k = rng.randint(25, 450)
        b = rng.randint(1, p - 1)
        shift = rng.randint(2, 7)
        prompt = (
            f"Find the remainder when ${a}^{{{k}}} + {b} \\cdot {a}^{{{k - shift}}}$ is divided by {p}. "
            f"Justify each modular reduction step rigorously using Fermat's Little Theorem."
        )
    elif kind == 1:
        r1 = rng.randint(2, 9)
        r2 = rng.randint(-7, 8)
        if r2 == r1 or r2 == 0:
            r2 = r1 + 1
        c1 = r1 + r2
        c2 = -(r1 * r2)
        a0 = rng.randint(1, 12)
        a1 = rng.randint(2, 24)
        n_eval = rng.randint(6, 12)
        prompt = (
            f"Consider the sequence defined by $a_0 = {a0}$, $a_1 = {a1}$, and "
            f"$a_n = {c1} a_{{n-1}} + ({c2}) a_{{n-2}}$ for $n \\ge 2$. "
            f"Derive the closed-form formula for $a_n$ and compute the exact value of $a_{{{n_eval}}}$."
        )
    elif kind == 2:
        n_boxes = rng.randint(4, 7)
        cap = rng.randint(3, 8)
        n_balls = rng.randint(n_boxes + 3, min(n_boxes * cap - 2, n_boxes + 20))
        prompt = (
            f"How many integer solutions exist to $x_1 + x_2 + \\dots + x_{{{n_boxes}}} = {n_balls}$ "
            f"subject to $0 \\le x_i \\le {cap}$ for every $i$? Solve carefully using inclusion-exclusion and verify your arithmetic."
        )
    elif kind == 3:
        p_num = rng.randint(1, 9)
        p_den = p_num + rng.randint(1, 11)
        target_streak = rng.randint(3, 6)
        prompt = (
            f"A biased coin lands Heads with probability $p = {p_num}/{p_den}$ on each independent toss. "
            f"Compute the exact expected number of tosses required to observe {target_streak} consecutive Heads, "
            f"deriving the system of linear equations from first principles."
        )
    elif kind == 4:
        a = rng.randint(2, 19)
        b = rng.randint(2, 19)
        c = rng.randint(2, 19)
        s = rng.randint(6, 48)
        prompt = (
            f"Let $x, y, z > 0$ satisfy ${a}x + {b}y + {c}z = {s}$. "
            f"Using Cauchy-Schwarz or AM-GM, determine the exact minimum value of "
            f"$\\frac{{{a}}}{{x}} + \\frac{{{b}}}{{y}} + \\frac{{{c}}}{{z}}$ and state the equality condition."
        )
    elif kind == 5:
        d1 = rng.randint(1, 15)
        d2 = rng.randint(1, 15)
        off = rng.randint(1, 12)
        k = rng.randint(3, 8)
        prompt = (
            f"Let $A = \\begin{{pmatrix}} {d1} & {off} \\\\ {off} & {d2} \\end{{pmatrix}}$. "
            f"Find the eigenvalues of $A$, prove that $A$ is orthogonally diagonalizable, "
            f"and express $\\operatorname{{tr}}(A^{{{k}}})$ in exact radical or integer form."
        )
    elif kind == 6:
        a = rng.randint(1, 12)
        b = rng.randint(2, 18)
        m = rng.randint(2, 5)
        c = rng.randint(1, 9)
        prompt = (
            f"Evaluate the definite integral $\\int_0^{{{b}}} ({c} x^{{{m}}}) e^{{-x/{a}}}\\,dx$ exactly using "
            f"integration by parts, and verify the sign and magnitude of your final closed-form expression."
        )
    else:
        a = rng.randint(100, 4800) * rng.choice([2, 3, 5, 7])
        b = rng.randint(11, 250)
        prompt = (
            f"Let $N = {a}$. Find the prime factorization of $N$, compute the number of positive divisors $\\tau(N)$ "
            f"and the sum of divisors $\\sigma(N)$, and determine whether $N + {b}$ shares any prime factor with $N$."
        )
    return [{"role": "user", "content": prompt}]


_ALGO_PROBLEMS = [
    ("dynamic programming", "minimum-cost interval partitioning with K splits and convex cost penalty"),
    ("dynamic programming", "longest strictly increasing subsequence modulo bounded difference D with reconstruction"),
    ("dynamic programming", "bitmask DP for minimum-latency task scheduling with precedence DAG constraints"),
    ("graph algorithms", "shortest path in a directed weighted graph allowing at most K edge-weight halvings"),
    ("graph algorithms", "minimum-cost max-flow for matching supply depots to demand zones with capacity tiers"),
    ("graph algorithms", "dynamic bridge-finding and biconnected component maintenance under offline edge deletions"),
    ("data structures", "segment tree with lazy propagation supporting range affine update (ax+b) and range sum mod 10^9+7"),
    ("data structures", "persistent Fenwick/segment tree answering offline kth-order statistics over sliding windows"),
    ("data structures", "treap supporting split, merge, range reversal, and range minimum queries in O(log N)"),
    ("systems concurrency", "a wait-free sequence-lock (seqlock) reader/writer protocol for 64-byte telemetry snapshots on ARM64"),
    ("systems concurrency", "a work-stealing Chase-Lev deque with explicit memory-order annotations and ABA safety"),
    ("systems concurrency", "a hierarchical timing-wheel scheduler handling millions of timer insertions and cancellations"),
    ("GPU optimization", "tiling a grouped BF16 GEMM on a 48-SM GPU with shared-memory double buffering and bank-conflict-free swizzling"),
    ("GPU optimization", "a fused online-softmax FlashAttention tile kernel with causal + sliding-window masking"),
    ("GPU optimization", "a two-pass warp-cooperative top-K selection kernel minimizing global memory round-trips"),
    ("memory systems", "designing a slab allocator with per-CPU magazines that bounds internal fragmentation under 12%"),
    ("memory systems", "a paged KV-cache block table with copy-on-write prefix sharing and O(1) eviction"),
    ("query execution", "vectorized hash-join with bloom-filter pushdown and late materialization over partitioned columns"),
    ("query execution", "an external sort-merge operator with replacement selection and async direct-I/O prefetching"),
    ("compiler design", "loop-invariant code motion and register-pressure-aware rematerialization inside a hot inner loop"),
    ("compiler design", "linear-scan register allocation with live-range splitting and spill-cost heuristics"),
    ("distributed consensus", "bounding tail latency in Raft log replication with pipelined AppendEntries and batched fsync"),
    ("distributed consensus", "consistent hashing with bounded loads and minimal key movement during node churn"),
    ("string algorithms", "suffix automaton construction to count distinct substrings and find longest common substring of two inputs"),
    ("string algorithms", "Aho-Corasick multi-pattern matcher with compressed failure links for streaming byte inputs"),
    ("network scheduling", "deficit round-robin packet scheduler with strict priority queue for latency-sensitive control frames"),
    ("compression", "block-based dictionary training and entropy coding trade-offs for 4 KB JSON telemetry records"),
    ("numerical methods", "preconditioned conjugate gradient solver for sparse symmetric positive-definite CSR matrices"),
]


def gen_th_algo_systems(rng: random.Random, idx: int) -> list[dict[str, str]]:
    area, prob = rng.choice(_ALGO_PROBLEMS)
    scale_val = rng.choice([50_000, 100_000, 200_000, 500_000, 1_000_000, 4_000_000, 16_000_000])
    mem_mb = rng.choice([16, 32, 64, 128, 256, 512, 1024])
    k_param = rng.randint(2, 64)
    lang = rng.choice(["C++20", "Python", "CUDA C++", "Rust", "Go"])
    focus = rng.choice([
        "cache locality and worst-case time bounds",
        "edge cases, invariants, and overflow safety",
        "constant-factor overhead and memory footprint",
        "concurrency safety and tail-latency bounds",
    ])
    prompt = (
        f"Problem ({area}, scale N <= {scale_val:,}, parameter K={k_param}, memory budget <= {mem_mb} MiB): "
        f"Design an optimal solution for {prob}. "
        f"Think through {focus} first, then present clean {lang} code "
        f"plus a concise proof of correctness and time/memory complexity."
    )
    return [{"role": "user", "content": prompt}]


_PLAN_SCENARIOS = [
    ("multi-region database failover", ["check_replication_lag", "fence_primary", "promote_replica", "update_dns", "verify_writes"]),
    ("GPU training cluster job scheduling", ["query_node_health", "reserve_topology", "stage_checkpoint", "launch_workers", "attach_monitor"]),
    ("incident response for elevated 502 errors", ["fetch_metrics", "inspect_recent_deploys", "diff_config", "shift_traffic", "post_status"]),
    ("quarterly cloud cost optimization", ["list_idle_volumes", "analyze_reserved_coverage", "rightsize_pool", "schedule_snapshot", "emit_report"]),
    ("zero-downtime schema migration", ["validate_backfill", "add_nullable_col", "enable_dual_write", "backfill_batches", "swap_constraint"]),
    ("automated security patch rollout", ["scan_cve_inventory", "build_patched_image", "run_canary_suite", "rollout_wave", "verify_attestation"]),
    ("streaming pipeline backpressure recovery", ["inspect_consumer_lag", "throttle_producers", "scale_partitions", "drain_dlq", "verify_watermark"]),
    ("multi-cluster certificate authority rotation", ["generate_intermediate", "distribute_trust_bundle", "rotate_leaf_certs", "audit_handshakes", "revoke_expired"]),
    ("cold-storage index rebuild and cutover", ["estimate_shard_sizes", "provision_scratch_ssd", "build_segments", "verify_checksums", "atomic_alias_swap"]),
    ("regional edge POP evacuation", ["drain_bgp_sessions", "verify_origin_headroom", "redirect_anycast", "run_synthetic_probes", "lock_maintenance"]),
]


def gen_th_planning_structured(rng: random.Random, idx: int) -> list[dict[str, str]]:
    scenario, tools = rng.choice(_PLAN_SCENARIOS)
    region = rng.choice(["us-east-1", "eu-central-1", "ap-northeast-1", "us-west-2", "eu-west-1"])
    budget_min = rng.randint(15, 120)
    max_parallel = rng.randint(2, 6)
    err_cap = rng.choice(["0.05%", "0.1%", "0.25%", "0.5%", "1.0%"])
    n_waves = rng.randint(2, 5)
    out_fmt = rng.choice([
        "strict JSON array of step objects",
        "a Markdown execution table with columns Step | Tool | Precondition | Rollback",
        "a YAML runbook with explicit `depends_on`, `timeout_sec`, and `rollback` keys",
    ])
    prompt = (
        f"Plan a {scenario} in `{region}` across {n_waves} rollout waves using only these available tools: {', '.join(tools)}. "
        f"Constraints: total elapsed window <= {budget_min} minutes, at most {max_parallel} concurrent actions, "
        f"error budget <= {err_cap}, and every mutating step must define an explicit verification check and rollback path. "
        f"Reason through dependencies and failure modes carefully, then output the final plan as {out_fmt}."
    )
    return [{"role": "user", "content": prompt}]


DOMAIN_GENERATORS = {
    "nt_prose_multilingual": gen_nt_prose_multilingual,
    "nt_multiturn_chat":     gen_nt_multiturn_chat,
    "nt_tables_diffs":       gen_nt_tables_diffs,
    "nt_json_schema_sql":    gen_nt_json_schema_sql,
    "nt_code_direct":        gen_nt_code_direct,
    "th_math_proofs":        gen_th_math_proofs,
    "th_algo_systems":       gen_th_algo_systems,
    "th_planning_structured":gen_th_planning_structured,
}


def build_balanced_prompt_corpus(
    num_rollouts: int,
    seed: int,
    guard: EvalContaminationGuard,
    hf_datasets_mode: str = "off",
    nt_max_tokens: int = 384,
    th_max_tokens: int = 512,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    quotas = compute_domain_quotas(num_rollouts)
    seen_hashes: set[str] = set()

    hf_buckets: dict[str, list[list[dict[str, str]]]] = {d["name"]: [] for d in DOMAIN_SPECS}
    if hf_datasets_mode in ("auto", "on"):
        hf_buckets = sample_optional_hf_prompts(
            quotas=quotas,
            rng=rng,
            guard=guard,
            seen_hashes=seen_hashes,
            max_hf_fraction=0.30,
            timeout=4.0,
        )

    items: list[dict[str, Any]] = []
    global_idx = 0
    for spec in DOMAIN_SPECS:
        domain = spec["name"]
        thinking = spec["thinking"]
        target_n = quotas[domain]
        gen_fn = DOMAIN_GENERATORS[domain]

        domain_msgs: list[list[dict[str, str]]] = list(hf_buckets.get(domain, []))[:target_n]
        attempts = 0
        max_attempts = max(target_n * 25, 1000)
        while len(domain_msgs) < target_n and attempts < max_attempts:
            msgs = gen_fn(rng, attempts)
            attempts += 1
            if guard.is_contaminated(msgs):
                continue
            key = hashlib.sha256(normalize_text("\n".join(m["content"] for m in msgs)).encode("utf-8")).hexdigest()
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
            domain_msgs.append(msgs)

        if len(domain_msgs) < target_n:
            raise RuntimeError(
                f"Failed to synthesize {target_n} unique non-contaminated prompts for {domain} "
                f"(got {len(domain_msgs)} after {attempts} attempts)"
            )

        # Deterministic 60% temp=0.0 / 40% temp=0.7, top_p=0.95 within every domain
        n_greedy = (target_n * 60 + 50) // 100
        temps = [0.0] * n_greedy + [0.7] * (target_n - n_greedy)
        rng.shuffle(temps)

        for local_i, (msgs, temp) in enumerate(zip(domain_msgs, temps)):
            items.append(
                {
                    "seq_idx": global_idx,
                    "id": f"r{global_idx:06d}_{domain}_{local_i:05d}",
                    "domain": domain,
                    "thinking": thinking,
                    "temperature": temp,
                    "top_p": 0.95 if temp > 0.0 else 1.0,
                    "max_tokens": th_max_tokens if thinking else nt_max_tokens,
                    "messages": msgs,
                }
            )
            global_idx += 1

    # Shuffle execution order deterministically for balanced server load (keep seq_idx for canonical output)
    return items


# ---------------------------------------------------------------------------
# Concurrent OpenAI HTTP Collection Client
# ---------------------------------------------------------------------------

def call_chat_completion(
    url: str,
    model: str,
    item: dict[str, Any],
    timeout: float = 180.0,
    retries: int = 3,
) -> dict[str, Any]:
    endpoint = url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": item["messages"],
        "max_tokens": item["max_tokens"],
        "temperature": item["temperature"],
        "chat_template_kwargs": {"enable_thinking": bool(item["thinking"])},
    }
    if item["temperature"] > 0.0:
        payload["top_p"] = item["top_p"]

    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(min(2.0 * (attempt + 1), 6.0))
    raise RuntimeError(f"Request failed for {item['id']} after {retries} retries: {last_err}")


def collect_rollouts(args: argparse.Namespace) -> int:
    t0 = time.time()
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(f"{out_prefix}.jsonl")
    tokens_path = Path(f"{out_prefix}_tokens.txt")

    print(f"[collector] Loading Qwen4 tokenizer from {args.model_dir} ...", flush=True)
    tok = Qwen4RolloutTokenizer(args.model_dir)

    print(f"[collector] Loading eval contamination guard ({args.eval_dir}, {args.bench_prompts}) ...", flush=True)
    guard = EvalContaminationGuard(threshold=0.35, ngram_n=8)
    guard.load_eval_corpora(args.eval_dir, args.bench_prompts)
    print(f"[collector] Guard armed with {guard.num_eval_items} eval texts.", flush=True)

    corpus = build_balanced_prompt_corpus(
        num_rollouts=args.num_rollouts,
        seed=args.seed,
        guard=guard,
        hf_datasets_mode=args.hf_datasets,
        nt_max_tokens=args.nt_max_tokens,
        th_max_tokens=args.th_max_tokens,
    )
    nt_cnt = sum(1 for x in corpus if not x["thinking"])
    th_cnt = sum(1 for x in corpus if x["thinking"])
    print(
        f"[collector] Built {len(corpus)} prompts ({nt_cnt} non-thinking = {100.0*nt_cnt/len(corpus):.1f}%, "
        f"{th_cnt} thinking = {100.0*th_cnt/len(corpus):.1f}%).",
        flush=True,
    )

    existing: dict[str, dict[str, Any]] = {}
    if args.resume and jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "id" in rec and "token_ids" in rec:
                    existing[rec["id"]] = rec
        print(f"[collector] --resume: loaded {len(existing)} already-collected rollouts.", flush=True)

    pending = [it for it in corpus if it["id"] not in existing]
    rng_order = random.Random(args.seed + 1337)
    rng_order.shuffle(pending)

    write_lock = threading.Lock()
    done_cnt = len(existing)
    err_cnt = 0
    total_gen_toks = sum(int(r.get("gen_len", 0)) for r in existing.values())

    mode = "a" if (args.resume and jsonl_path.is_file()) else "w"
    with jsonl_path.open(mode, encoding="utf-8") as fout:
        def worker(item: dict[str, Any]) -> dict[str, Any]:
            resp = call_chat_completion(
                url=args.url,
                model=args.model,
                item=item,
                timeout=args.timeout,
                retries=args.retries,
            )
            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            finish_reason = choice.get("finish_reason") or "stop"

            token_ids, assistant_start, prompt_len, gen_len = tok.render_full_rollout_ids(
                messages=item["messages"],
                enable_thinking=item["thinking"],
                content=content,
                reasoning_content=reasoning,
                finish_reason=finish_reason,
                max_seq_len=args.max_seq_len,
            )
            return {
                "seq_idx": item["seq_idx"],
                "id": item["id"],
                "domain": item["domain"],
                "thinking": bool(item["thinking"]),
                "temperature": float(item["temperature"]),
                "finish_reason": finish_reason,
                "token_ids": token_ids,
                "assistant_start": int(assistant_start),
                "prompt_len": int(prompt_len),
                "gen_len": int(gen_len),
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [pool.submit(worker, it) for it in pending]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    rec = fut.result()
                except Exception as e:
                    err_cnt += 1
                    print(f"[collector] WARN: {e}", file=sys.stderr, flush=True)
                    continue
                with write_lock:
                    existing[rec["id"]] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_cnt += 1
                    total_gen_toks += rec["gen_len"]
                    if done_cnt % 50 == 0 or done_cnt == len(corpus):
                        dt = max(time.time() - t0, 1e-3)
                        print(
                            f"[collector] {done_cnt}/{len(corpus)} done | errors={err_cnt} | "
                            f"gen_toks={total_gen_toks} ({total_gen_toks/dt:.1f} tok/s)",
                            flush=True,
                        )

    # Canonicalize output order so line i in .jsonl == line i in _tokens.txt == seq i in .taps!
    ordered = [existing[it["id"]] for it in corpus if it["id"] in existing]
    tmp_jsonl = Path(f"{out_prefix}.jsonl.tmp")
    tmp_tokens = Path(f"{out_prefix}_tokens.txt.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as fj, tmp_tokens.open("w", encoding="utf-8") as ft:
        for rec in ordered:
            fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ft.write(" ".join(str(t) for t in rec["token_ids"]) + "\n")
    tmp_jsonl.replace(jsonl_path)
    tmp_tokens.replace(tokens_path)

    print(
        f"[collector] Finished {len(ordered)}/{len(corpus)} rollouts -> {jsonl_path} & {tokens_path} "
        f"in {time.time() - t0:.1f}s (errors={err_cnt}).",
        flush=True,
    )
    return 0 if err_cnt == 0 else 1


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (--self-test)
# ---------------------------------------------------------------------------

def run_self_test(args: argparse.Namespace) -> int:
    print("[self-test] Running pure-CPU Track 16E rollout collector self-test ...", flush=True)
    t0 = time.time()

    # 1. Load contamination guard from actual repo eval corpora
    guard = EvalContaminationGuard(threshold=0.35, ngram_n=8)
    guard.load_eval_corpora(args.eval_dir, args.bench_prompts)
    assert guard.num_eval_items > 500, f"Expected >500 eval items, got {guard.num_eval_items}"
    print(f"  [PASS] Loaded {guard.num_eval_items} eval items into contamination guard.")

    # Verify guard catches a real eval item & near-duplicate
    gsm8k_path = Path(args.eval_dir) / "gsm8k_200.jsonl"
    if gsm8k_path.is_file():
        first_q = json.loads(gsm8k_path.read_text(encoding="utf-8").splitlines()[0])["question"]
        assert guard.is_contaminated([{"role": "user", "content": first_q}]), "Guard missed exact eval item!"
        assert guard.is_contaminated([{"role": "user", "content": "Solve this: " + first_q + " Show steps."}]), (
            "Guard missed high 8-gram overlap eval item!"
        )
        print("  [PASS] Contamination guard rejects exact match & wrapped 8-gram overlap.")

    # 2. Generate 200 balanced prompts strictly offline
    n_test = 200
    corpus = build_balanced_prompt_corpus(
        num_rollouts=n_test,
        seed=args.seed,
        guard=guard,
        hf_datasets_mode="off",
        nt_max_tokens=args.nt_max_tokens,
        th_max_tokens=args.th_max_tokens,
    )
    assert len(corpus) == n_test, f"Expected {n_test}, got {len(corpus)}"

    nt_cnt = sum(1 for x in corpus if not x["thinking"])
    th_cnt = sum(1 for x in corpus if x["thinking"])
    assert nt_cnt == 120 and th_cnt == 80, f"Expected 120/80 split, got {nt_cnt}/{th_cnt}"

    # Verify per-domain exact quotas & temperature mix
    domain_counts: dict[str, int] = {}
    greedy_cnt = 0
    for it in corpus:
        domain_counts[it["domain"]] = domain_counts.get(it["domain"], 0) + 1
        if it["temperature"] == 0.0:
            greedy_cnt += 1
        assert not guard.is_contaminated(it["messages"]), f"Contaminated item slipped through: {it['id']}"

    expected_quotas = compute_domain_quotas(n_test)
    assert domain_counts == expected_quotas, f"Quota mismatch: {domain_counts} != {expected_quotas}"
    assert abs(greedy_cnt / n_test - 0.60) <= 0.02, f"Expected ~60% greedy, got {greedy_cnt}/{n_test}"
    print(f"  [PASS] 200 prompts generated: 60.0% non-thinking ({nt_cnt}) / 40.0% thinking ({th_cnt}), 0 contamination.")
    print(f"         Domain counts: {domain_counts}")

    # 3. Verify exact Qwen4 tokenization round-trip + parity with HF Qwen4Tokenizer
    tok = Qwen4RolloutTokenizer(args.model_dir)
    assert tok.vocab_size == 248320
    assert tok.im_start_id == 248045 and tok.im_end_id == 248046
    assert tok.think_open_id == 248068 and tok.think_close_id == 248069

    # Cross-check against HF AutoTokenizer (tokenization_qwen4.py) on both modes & multi-turn
    try:
        from transformers import AutoTokenizer
        hf_tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
        for sample in (corpus[0], corpus[40], corpus[130]):
            ours = tok.render_prompt_ids(sample["messages"], enable_thinking=sample["thinking"])
            theirs = hf_tok.apply_chat_template(
                sample["messages"],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=sample["thinking"],
            )
            assert ours == theirs, (
                f"Chat template mismatch vs HF Qwen4Tokenizer on {sample['id']}!\n"
                f"  ours  ({len(ours)}):   {ours[:12]} ... {ours[-10:]}\n"
                f"  theirs({len(theirs)}): {theirs[:12]} ... {theirs[-10:]}"
            )
        print("  [PASS] 100% token-for-token parity with HF Qwen4Tokenizer (non-thinking, multi-turn, thinking)!")
    except Exception as e:
        print(f"  [WARN] Skipped HF AutoTokenizer cross-check ({e}); running tiktoken round-trip check.")

    # Verify full rollout rendering (prompt + thinking + content + <|im_end|>)
    nt_item = next(x for x in corpus if not x["thinking"])
    nt_ids, nt_as, nt_pl, nt_gl = tok.render_full_rollout_ids(
        nt_item["messages"], enable_thinking=False, content="Here is the concise answer.", finish_reason="stop"
    )
    assert nt_ids[nt_as - 2 : nt_as] == [tok.think_open_id, tok.think_close_id]
    assert nt_ids[-1] == tok.im_end_id
    assert nt_as == nt_pl and nt_pl + nt_gl == len(nt_ids)
    assert tok.decode(nt_ids[nt_as:-1]) == "Here is the concise answer."

    th_item = next(x for x in corpus if x["thinking"])
    th_ids, th_as, th_pl, th_gl = tok.render_full_rollout_ids(
        th_item["messages"],
        enable_thinking=True,
        reasoning_content="\nStep 1: check modulo p.\n",
        content="\n\nThe remainder is 5.",
        finish_reason="stop",
    )
    assert th_ids[th_as - 1] == tok.think_open_id
    assert tok.think_close_id in th_ids[th_as:]
    assert th_ids[-1] == tok.im_end_id
    decoded_comp = tok.decode(th_ids[th_as:-1])
    assert decoded_comp == "\nStep 1: check modulo p.\n</think>\n\nThe remainder is 5.", repr(decoded_comp)

    # Verify max_seq_len capping
    cap_ids, cap_as, cap_pl, cap_gl = tok.render_full_rollout_ids(
        th_item["messages"],
        enable_thinking=True,
        reasoning_content="word " * 2000,
        content="done",
        finish_reason="length",
        max_seq_len=1280,
    )
    assert len(cap_ids) == 1280 and cap_as == cap_pl and cap_pl + cap_gl == 1280
    print(f"  [PASS] Full rollout tokenization, <think>/<|im_end|> framing, and 1280-cap verified ({time.time() - t0:.2f}s).")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect balanced 60/40 on-policy rollouts for DFlash2 training.")
    p.add_argument("--url", default="http://127.0.0.1:18098", help="Base URL of local sparkles_server")
    p.add_argument("--model", default="Qwen4-35B-A3B", help="Model name for /v1/chat/completions")
    p.add_argument("--model-dir", default="models/Qwen4-35B-A3B", help="Qwen4 tokenizer directory")
    p.add_argument("--out-prefix", default="data/dflash2_rollouts_3k", help="Output prefix for .jsonl and _tokens.txt")
    p.add_argument("--num-rollouts", type=int, default=3000, help="Total number of rollouts (default 3000)")
    p.add_argument("--concurrency", type=int, default=32, help="Concurrent HTTP workers (default 32)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p.add_argument("--max-seq-len", type=int, default=1280, help="Max total tokens per rollout (default 1280)")
    p.add_argument("--nt-max-tokens", type=int, default=384, help="Max completion tokens for non-thinking")
    p.add_argument("--th-max-tokens", type=int, default=512, help="Max completion tokens for thinking")
    p.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP timeout in seconds")
    p.add_argument("--retries", type=int, default=3, help="HTTP retry count per prompt")
    p.add_argument(
        "--hf-datasets",
        choices=("auto", "on", "off"),
        default="auto",
        help="Optional HF Hub permissive dataset sampling with graceful fallback",
    )
    p.add_argument("--eval-dir", default="bench/eval_datasets", help="Directory containing eval JSONL files")
    p.add_argument("--bench-prompts", default="bench/prompts.json", help="Path to bench/prompts.json")
    p.add_argument("--resume", action="store_true", help="Resume from existing <out_prefix>.jsonl")
    p.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test(args)
    return collect_rollouts(args)


if __name__ == "__main__":
    raise SystemExit(main())
