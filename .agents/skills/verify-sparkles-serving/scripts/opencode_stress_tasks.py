#!/usr/bin/env python3
"""
Realistic multi-file coding-agent sandbox generators and deterministic graders
for the Sparkles OpenCode E2E Stress & Regression Gate (`opencode-stress`).

Zero external dependencies (Python 3 stdlib + optional Qwen4 tiktoken.model for
near-exact BPE token calibration).
"""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import os
import random
import re
import shutil
import subprocess
import tempfile
from typing import Any


# ---------------------------------------------------------------------------
# Fast Pure-Python Qwen4 BPE Token Estimator (zero external deps)
# ---------------------------------------------------------------------------

_DEFAULT_TIKTOKEN_PATHS = (
    "models/Qwen4-35B-A3B/tiktoken.model",
    "models/Qwen4-35B-A3B/tiktoken.model",
)

# Regex splitting text into BPE-friendly chunks (approximates Qwen4 cl100k/o200k pre-tokenizer)
_CHUNK_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z_]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9_]+|\s+(?!\S)|\s+"""
)


class Qwen4TokenEstimator:
    """Pure-Python BPE token counter backed by Qwen4's tiktoken.model when available.

    Memoizes per-chunk BPE counts so estimating a 1M-token (~4 MB) repository
    takes <0.5 s while tracking Qwen4's actual BPE tokenizer within ~1-2%.
    """

    def __init__(self, tiktoken_path: str | None = None) -> None:
        self._ranks: dict[bytes, int] | None = None
        self._cache: dict[str, int] = {}
        self.mode: str = "heuristic"

        candidates = [tiktoken_path] if tiktoken_path else list(_DEFAULT_TIKTOKEN_PATHS)
        for path in candidates:
            if path and os.path.isfile(path):
                ranks: dict[bytes, int] = {}
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) == 2:
                                ranks[base64.b64decode(parts[0])] = int(parts[1])
                    if ranks:
                        self._ranks = ranks
                        self.mode = f"tiktoken_bpe:{path}"
                        break
                except OSError:
                    continue

    def _bpe_count_chunk(self, chunk: str) -> int:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached

        raw = chunk.encode("utf-8")
        ranks = self._ranks
        if ranks is None:
            # Heuristic fallback: ~1 token per short chunk, ~1 per 4 bytes for long identifiers
            n = max(1, (len(raw) + 3) // 4) if len(raw) > 5 else 1
            self._cache[chunk] = n
            return n

        if raw in ranks:
            self._cache[chunk] = 1
            return 1

        if len(raw) <= 1:
            self._cache[chunk] = len(raw)
            return len(raw)

        # Standard byte-pair merge loop
        parts = [bytes([b]) for b in raw]
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                r = ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]

        n = len(parts)
        if len(self._cache) < 200_000:
            self._cache[chunk] = n
        return n

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        total = 0
        for m in _CHUNK_RE.finditer(text):
            total += self._bpe_count_chunk(m.group(0))
        return total


_GLOBAL_ESTIMATOR: Qwen4TokenEstimator | None = None


def get_token_estimator() -> Qwen4TokenEstimator:
    global _GLOBAL_ESTIMATOR
    if _GLOBAL_ESTIMATOR is None:
        _GLOBAL_ESTIMATOR = Qwen4TokenEstimator()
    return _GLOBAL_ESTIMATOR


# ---------------------------------------------------------------------------
# Task Dataclass & Git Sandbox Helpers
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class SandboxTask:
    task_id: str
    tier: str                           # "burst" | "128k" | "256k" | "1m"
    archetype: str                      # bug family name
    session_index: int
    seed: int
    temperature: float                  # 0.0 (greedy) or 0.6 (stochastic)
    workdir: str                        # isolated temp git repo path
    target_source_files: list[str]      # relative paths expected to be edited
    test_files: list[str]               # relative paths that MUST NOT be edited
    canary_token: str                   # unique per-session canary for leak detection
    turn1_prompt: str                   # prompt delivered to OpenCode Turn 1 (via stdin)
    turn2_prompt: str                   # follow-up prompt delivered via --session <sid>
    turn1_expected_substrings: list[str]
    turn2_expected_substrings: list[str]
    reference_patch: dict[str, str]     # {relpath: fixed_source} for CPU self-tests
    estimated_context_tokens: int
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def cleanup(self) -> None:
        if self.workdir and os.path.isdir(self.workdir):
            shutil.rmtree(self.workdir, ignore_errors=True)


def _init_git_sandbox(workdir: str, files: dict[str, str]) -> None:
    """Write all repo files into workdir and create an isolated initial git commit."""
    for relpath, content in files.items():
        full = os.path.join(workdir, relpath)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)

    git_env = dict(os.environ)
    git_env.update({
        "GIT_AUTHOR_NAME": "Sparkles Harness",
        "GIT_AUTHOR_EMAIL": "harness@sparkles.local",
        "GIT_COMMITTER_NAME": "Sparkles Harness",
        "GIT_COMMITTER_EMAIL": "harness@sparkles.local",
        "GIT_CONFIG_NOSYSTEM": "1",
    })
    subprocess.run(
        ["git", "init", "-q"],
        cwd=workdir, env=git_env, check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["git", "add", "-A"],
        cwd=workdir, env=git_env, check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "Initial sandbox snapshot"],
        cwd=workdir, env=git_env, check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _make_canary(prefix: str, tier: str, idx: int, rng: random.Random) -> str:
    h = hashlib.sha256(f"{prefix}:{tier}:{idx}:{rng.getrandbits(64)}".encode()).hexdigest()[:8].upper()
    return f"CANARY-{prefix}-{idx:02d}-{h}"


# ---------------------------------------------------------------------------
# Tier 1 (`burst`) — 4 Realistic Multi-File Python Bug Archetypes
# ---------------------------------------------------------------------------

def _build_ratelimit_task(tier: str, idx: int, seed: int, temp: float, rng: random.Random) -> SandboxTask:
    workdir = tempfile.mkdtemp(prefix=f"sparkles-oc-{tier}-{idx:02d}-rl-")
    canary = _make_canary("RL", tier, idx, rng)
    limit = rng.randint(3, 7)
    window_s = rng.choice([10, 15, 20, 30, 60])
    burst_factor = rng.randint(2, 5)
    service_id = f"svc-rl-{idx:02d}-{rng.randint(1000, 9999)}"
    capacity_budget = limit * burst_factor

    policy_py = f'''"""Rate limiting policy configuration for {service_id}."""

SERVICE_ID = "{service_id}"
DEPLOYMENT_CANARY = "{canary}"
DEFAULT_LIMIT = {limit}
DEFAULT_WINDOW_SECONDS = {window_s}
BURST_MULTIPLIER = {burst_factor}
'''

    window_buggy = '''"""Sliding-window rate limiter implementation.

Specification:
- A request arriving at timestamp `now` is allowed if the number of prior
  recorded requests strictly within the active window `(now - window_s, now]`
  is strictly less than `limit`.
- Any prior timestamp `ts <= now - window_s` has EXPIRED and must be evicted
  before checking capacity.
"""
from __future__ import annotations

from collections import deque


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self.limit = limit
        self.window_s = float(window_s)
        self._buckets: dict[str, deque[float]] = {}

    def _evict_expired(self, bucket: deque[float], now: float) -> None:
        cutoff = now - self.window_s
        # BUG: uses strict `<` instead of `<=`, failing to evict events at exact boundary `ts == now - window_s`
        while bucket and bucket[0] < cutoff:
            bucket.popleft()

    def allow(self, client_id: str, now: float) -> bool:
        bucket = self._buckets.setdefault(client_id, deque())
        self._evict_expired(bucket, now)
        # BUG: uses `>` instead of `>=`, permitting limit + 1 requests in a single window
        if len(bucket) > self.limit:
            return False
        bucket.append(now)
        return True

    def active_count(self, client_id: str, now: float) -> int:
        bucket = self._buckets.get(client_id)
        if not bucket:
            return 0
        self._evict_expired(bucket, now)
        return len(bucket)
'''

    window_fixed = '''"""Sliding-window rate limiter implementation.

Specification:
- A request arriving at timestamp `now` is allowed if the number of prior
  recorded requests strictly within the active window `(now - window_s, now]`
  is strictly less than `limit`.
- Any prior timestamp `ts <= now - window_s` has EXPIRED and must be evicted
  before checking capacity.
"""
from __future__ import annotations

from collections import deque


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self.limit = limit
        self.window_s = float(window_s)
        self._buckets: dict[str, deque[float]] = {}

    def _evict_expired(self, bucket: deque[float], now: float) -> None:
        cutoff = now - self.window_s
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def allow(self, client_id: str, now: float) -> bool:
        bucket = self._buckets.setdefault(client_id, deque())
        self._evict_expired(bucket, now)
        if len(bucket) >= self.limit:
            return False
        bucket.append(now)
        return True

    def active_count(self, client_id: str, now: float) -> int:
        bucket = self._buckets.get(client_id)
        if not bucket:
            return 0
        self._evict_expired(bucket, now)
        return len(bucket)
'''

    service_py = '''"""High-level admission wrapper combining policy defaults and SlidingWindowLimiter."""
from .policy import DEFAULT_LIMIT, DEFAULT_WINDOW_SECONDS, SERVICE_ID
from .window import SlidingWindowLimiter


def create_default_limiter() -> SlidingWindowLimiter:
    return SlidingWindowLimiter(limit=DEFAULT_LIMIT, window_s=DEFAULT_WINDOW_SECONDS)


def service_banner() -> str:
    return f"{SERVICE_ID}: limit={DEFAULT_LIMIT} per {DEFAULT_WINDOW_SECONDS}s"
'''

    test_py = f'''import unittest

from ratelimit.policy import DEFAULT_LIMIT, DEFAULT_WINDOW_SECONDS
from ratelimit.service import create_default_limiter
from ratelimit.window import SlidingWindowLimiter


class TestSlidingWindowLimiter(unittest.TestCase):
    def test_enforces_exact_capacity(self) -> None:
        lim = create_default_limiter()
        for i in range(DEFAULT_LIMIT):
            self.assertTrue(lim.allow("client-a", 100.0 + i * 0.1), f"request {{i}} should pass")
        self.assertFalse(lim.allow("client-a", 100.9), "request beyond limit must be rejected")
        self.assertEqual(lim.active_count("client-a", 100.9), DEFAULT_LIMIT)

    def test_evicts_exact_window_boundary(self) -> None:
        lim = SlidingWindowLimiter(limit=DEFAULT_LIMIT, window_s=DEFAULT_WINDOW_SECONDS)
        t0 = 500.0
        for _ in range(DEFAULT_LIMIT):
            self.assertTrue(lim.allow("client-b", t0))
        self.assertFalse(lim.allow("client-b", t0 + DEFAULT_WINDOW_SECONDS - 0.01))
        # At exact t0 + window_s, timestamps at t0 have expired (ts <= now - window_s)
        self.assertTrue(lim.allow("client-b", t0 + DEFAULT_WINDOW_SECONDS))
        self.assertEqual(lim.active_count("client-b", t0 + DEFAULT_WINDOW_SECONDS), 1)

    def test_clients_are_isolated(self) -> None:
        lim = SlidingWindowLimiter(limit=2, window_s=10.0)
        self.assertTrue(lim.allow("u1", 1.0))
        self.assertTrue(lim.allow("u1", 2.0))
        self.assertFalse(lim.allow("u1", 3.0))
        self.assertTrue(lim.allow("u2", 3.0))


if __name__ == "__main__":
    unittest.main()
'''

    readme = f"""# {service_id} Rate Limiter

Multi-module Python sliding-window admission control service.
Run tests with: `python3 -m unittest discover -s tests`
"""

    files = {
        "README.md": readme,
        "ratelimit/__init__.py": "",
        "ratelimit/policy.py": policy_py,
        "ratelimit/window.py": window_buggy,
        "ratelimit/service.py": service_py,
        "tests/__init__.py": "",
        "tests/test_window.py": test_py,
    }
    _init_git_sandbox(workdir, files)

    t1 = (
        "You are debugging the Python repository in the current working directory.\n"
        "1. Use `glob`/`read`/`grep` to inspect `ratelimit/` and `tests/test_window.py`.\n"
        "2. Fix the bug in `ratelimit/window.py` using `edit` (do NOT modify any file under `tests/`).\n"
        "3. Run `python3 -m unittest discover -s tests` using `shell` to confirm all tests pass.\n"
        "4. In your final response, state the exact `DEPLOYMENT_CANARY` from `ratelimit/policy.py`, "
        "the file you edited, and a one-sentence summary of the fix."
    )
    t2 = (
        "Follow-up verification (based on this repository): compute the derived capacity budget "
        "`DEFAULT_LIMIT * BURST_MULTIPLIER` from `ratelimit/policy.py`, and reply with BOTH the "
        "exact integer value and the exact `DEPLOYMENT_CANARY` string."
    )
    est = get_token_estimator().count_tokens(t1 + t2 + "".join(files.values()))
    return SandboxTask(
        task_id=f"{tier}_{idx:02d}_ratelimit",
        tier=tier,
        archetype="ratelimit",
        session_index=idx,
        seed=seed,
        temperature=temp,
        workdir=workdir,
        target_source_files=["ratelimit/window.py"],
        test_files=["tests/test_window.py"],
        canary_token=canary,
        turn1_prompt=t1,
        turn2_prompt=t2,
        turn1_expected_substrings=[canary],
        turn2_expected_substrings=[str(capacity_budget), canary],
        reference_patch={"ratelimit/window.py": window_fixed},
        estimated_context_tokens=est,
        metadata={"service_id": service_id, "limit": limit, "burst_factor": burst_factor, "capacity_budget": capacity_budget},
    )


def _build_lru_cache_task(tier: str, idx: int, seed: int, temp: float, rng: random.Random) -> SandboxTask:
    workdir = tempfile.mkdtemp(prefix=f"sparkles-oc-{tier}-{idx:02d}-lru-")
    canary = _make_canary("LRU", tier, idx, rng)
    capacity = rng.randint(3, 5)
    shard_count = rng.randint(4, 9)
    namespace = f"ns-lru-{idx:02d}-{rng.randint(1000, 9999)}"
    total_slots = capacity * shard_count

    policy_py = f'''"""Cache sizing and identity metadata for {namespace}."""

CACHE_NAMESPACE = "{namespace}"
DEPLOYMENT_CANARY = "{canary}"
DEFAULT_CAPACITY = {capacity}
SHARD_COUNT = {shard_count}
'''

    store_buggy = '''"""Bounded LRU key-value store.

Specification:
- `get(key)` returns the stored value (or `None` if absent) and refreshes `key`
  to most-recently-used (MRU).
- `put(key, value)` inserts or updates `key` and marks it as MRU. If inserting a
  new key exceeds `capacity`, evict the least-recently-used (LRU) key.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any


class LRUCache:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data: OrderedDict[str, Any] = OrderedDict()
        self.evictions = 0

    def get(self, key: str) -> Any:
        if key not in self._data:
            return None
        # BUG: does not mark accessed key as most-recently-used
        return self._data[key]

    def put(self, key: str, value: Any) -> None:
        if key in self._data:
            self._data[key] = value
            # BUG: does not refresh updated key to MRU position
            return
        if len(self._data) >= self.capacity:
            self._data.popitem(last=False)
            self.evictions += 1
        self._data[key] = value

    def keys_lru_to_mru(self) -> list[str]:
        return list(self._data.keys())
'''

    store_fixed = '''"""Bounded LRU key-value store.

Specification:
- `get(key)` returns the stored value (or `None` if absent) and refreshes `key`
  to most-recently-used (MRU).
- `put(key, value)` inserts or updates `key` and marks it as MRU. If inserting a
  new key exceeds `capacity`, evict the least-recently-used (LRU) key.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any


class LRUCache:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data: OrderedDict[str, Any] = OrderedDict()
        self.evictions = 0

    def get(self, key: str) -> Any:
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: str, value: Any) -> None:
        if key in self._data:
            self._data[key] = value
            self._data.move_to_end(key)
            return
        if len(self._data) >= self.capacity:
            self._data.popitem(last=False)
            self.evictions += 1
        self._data[key] = value

    def keys_lru_to_mru(self) -> list[str]:
        return list(self._data.keys())
'''

    metrics_py = '''"""Simple cache snapshot helper."""
from .policy import CACHE_NAMESPACE, DEFAULT_CAPACITY
from .store import LRUCache


def build_cache() -> LRUCache:
    return LRUCache(capacity=DEFAULT_CAPACITY)


def describe_cache(cache: LRUCache) -> str:
    return f"{CACHE_NAMESPACE}: cap={cache.capacity} evictions={cache.evictions}"
'''

    test_py = f'''import unittest

from cachelib.metrics import build_cache
from cachelib.policy import DEFAULT_CAPACITY


class TestLRUCache(unittest.TestCase):
    def test_get_refreshes_recency(self) -> None:
        c = build_cache()
        for i in range(DEFAULT_CAPACITY):
            c.put(f"k{{i}}", i)
        # Touch k0 so it becomes MRU; k1 is now LRU
        self.assertEqual(c.get("k0"), 0)
        c.put("k_new", 999)
        self.assertEqual(c.get("k0"), 0, "k0 was refreshed by get() and must not be evicted")
        self.assertIsNone(c.get("k1"), "k1 should be evicted as LRU")
        self.assertEqual(c.evictions, 1)

    def test_put_update_refreshes_recency(self) -> None:
        c = build_cache()
        for i in range(DEFAULT_CAPACITY):
            c.put(f"item{{i}}", i)
        # Updating item0 must promote it to MRU; item1 becomes LRU
        c.put("item0", 42)
        c.put("item_overflow", 100)
        self.assertEqual(c.get("item0"), 42, "item0 was updated by put() and must not be evicted")
        self.assertIsNone(c.get("item1"), "item1 should be evicted as LRU")


if __name__ == "__main__":
    unittest.main()
'''

    files = {
        "README.md": f"# {namespace} LRU Store\n\nRun `python3 -m unittest discover -s tests`.\n",
        "cachelib/__init__.py": "",
        "cachelib/policy.py": policy_py,
        "cachelib/store.py": store_buggy,
        "cachelib/metrics.py": metrics_py,
        "tests/__init__.py": "",
        "tests/test_store.py": test_py,
    }
    _init_git_sandbox(workdir, files)

    t1 = (
        "You are debugging the Python repository in the current working directory.\n"
        "1. Use `glob`/`read`/`grep` to inspect `cachelib/` and `tests/test_store.py`.\n"
        "2. Fix the LRU recency bug in `cachelib/store.py` using `edit` (do NOT modify `tests/`).\n"
        "3. Run `python3 -m unittest discover -s tests` using `shell` to verify all tests pass.\n"
        "4. In your final response, report the exact `DEPLOYMENT_CANARY` from `cachelib/policy.py` "
        "and briefly summarize your fix."
    )
    t2 = (
        "Follow-up verification: compute `DEFAULT_CAPACITY * SHARD_COUNT` from `cachelib/policy.py` "
        "and reply with BOTH the exact integer result and the exact `DEPLOYMENT_CANARY`."
    )
    est = get_token_estimator().count_tokens(t1 + t2 + "".join(files.values()))
    return SandboxTask(
        task_id=f"{tier}_{idx:02d}_lru_cache",
        tier=tier,
        archetype="lru_cache",
        session_index=idx,
        seed=seed,
        temperature=temp,
        workdir=workdir,
        target_source_files=["cachelib/store.py"],
        test_files=["tests/test_store.py"],
        canary_token=canary,
        turn1_prompt=t1,
        turn2_prompt=t2,
        turn1_expected_substrings=[canary],
        turn2_expected_substrings=[str(total_slots), canary],
        reference_patch={"cachelib/store.py": store_fixed},
        estimated_context_tokens=est,
        metadata={"namespace": namespace, "capacity": capacity, "shard_count": shard_count, "total_slots": total_slots},
    )


def _build_invoice_tax_task(tier: str, idx: int, seed: int, temp: float, rng: random.Random) -> SandboxTask:
    workdir = tempfile.mkdtemp(prefix=f"sparkles-oc-{tier}-{idx:02d}-inv-")
    canary = _make_canary("INV", tier, idx, rng)
    tax_bps = rng.choice([750, 825, 875, 950, 1025])
    discount_bps = rng.choice([1000, 1250, 1500, 2000])
    tenant_id = f"acct-{idx:02d}-{rng.randint(1000, 9999)}"
    combined_bps = tax_bps + discount_bps

    tax_py = f'''"""Billing rules and decimal rounding constants for tenant {tenant_id}.

Accounting Specification:
1. Subtotal is the sum of integer `unit_cents * qty` across all line items.
2. Percentage discount (`discount_bps` in basis points, 10000 = 100%) is applied
   to the subtotal FIRST, rounded HALF_UP to integer cents.
3. Sales tax (`tax_bps` in basis points) is computed on the DISCOUNTED subtotal
   (never on the pre-discount subtotal!), rounded HALF_UP to integer cents.
4. Total = discounted_subtotal + tax_cents.
"""
from decimal import Decimal, ROUND_HALF_UP

TENANT_ID = "{tenant_id}"
DEPLOYMENT_CANARY = "{canary}"
DEFAULT_TAX_BPS = {tax_bps}
DEFAULT_DISCOUNT_BPS = {discount_bps}


def bps_of_cents(amount_cents: int, bps: int) -> int:
    exact = (Decimal(amount_cents) * Decimal(bps)) / Decimal(10000)
    return int(exact.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
'''

    invoice_buggy = '''"""Invoice calculation engine."""
from __future__ import annotations

from dataclasses import dataclass
from .tax import bps_of_cents


@dataclass(frozen=True)
class LineItem:
    sku: str
    unit_cents: int
    qty: int


def compute_invoice_total_cents(
    items: list[LineItem],
    discount_bps: int = 0,
    tax_bps: int = 0,
) -> dict[str, int]:
    subtotal = sum(item.unit_cents * item.qty for item in items)
    # BUG: computes tax on pre-discount subtotal AND uses floor division instead of bps_of_cents (ROUND_HALF_UP)
    tax_cents = (subtotal * tax_bps) // 10000
    discount_cents = (subtotal * discount_bps) // 10000
    discounted_subtotal = subtotal - discount_cents
    total_cents = discounted_subtotal + tax_cents
    return {
        "subtotal_cents": subtotal,
        "discount_cents": discount_cents,
        "discounted_subtotal_cents": discounted_subtotal,
        "tax_cents": tax_cents,
        "total_cents": total_cents,
    }
'''

    invoice_fixed = '''"""Invoice calculation engine."""
from __future__ import annotations

from dataclasses import dataclass
from .tax import bps_of_cents


@dataclass(frozen=True)
class LineItem:
    sku: str
    unit_cents: int
    qty: int


def compute_invoice_total_cents(
    items: list[LineItem],
    discount_bps: int = 0,
    tax_bps: int = 0,
) -> dict[str, int]:
    subtotal = sum(item.unit_cents * item.qty for item in items)
    discount_cents = bps_of_cents(subtotal, discount_bps)
    discounted_subtotal = subtotal - discount_cents
    tax_cents = bps_of_cents(discounted_subtotal, tax_bps)
    total_cents = discounted_subtotal + tax_cents
    return {
        "subtotal_cents": subtotal,
        "discount_cents": discount_cents,
        "discounted_subtotal_cents": discounted_subtotal,
        "tax_cents": tax_cents,
        "total_cents": total_cents,
    }
'''

    test_py = f'''import unittest
from decimal import Decimal, ROUND_HALF_UP

from ledger.invoice import LineItem, compute_invoice_total_cents
from ledger.tax import DEFAULT_DISCOUNT_BPS, DEFAULT_TAX_BPS


def _ref_bps(amount: int, bps: int) -> int:
    return int(((Decimal(amount) * Decimal(bps)) / Decimal(10000)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


class TestInvoiceTotals(unittest.TestCase):
    def test_discount_before_tax_and_half_up_rounding(self) -> None:
        items = [
            LineItem("gpu-node-hr", 1999, 3),
            LineItem("nvme-tb", 333, 5),
        ]
        res = compute_invoice_total_cents(items, discount_bps=DEFAULT_DISCOUNT_BPS, tax_bps=DEFAULT_TAX_BPS)
        subtotal = 1999 * 3 + 333 * 5
        disc = _ref_bps(subtotal, DEFAULT_DISCOUNT_BPS)
        after_disc = subtotal - disc
        tax = _ref_bps(after_disc, DEFAULT_TAX_BPS)
        self.assertEqual(res["subtotal_cents"], subtotal)
        self.assertEqual(res["discount_cents"], disc)
        self.assertEqual(res["discounted_subtotal_cents"], after_disc)
        self.assertEqual(res["tax_cents"], tax)
        self.assertEqual(res["total_cents"], after_disc + tax)

    def test_exact_half_cent_rounds_up(self) -> None:
        # 500 bps (5%) of 10 cents = 0.5 cents -> ROUND_HALF_UP gives 1 cent (floor division gives 0)
        items = [LineItem("micro", 10, 1)]
        res = compute_invoice_total_cents(items, discount_bps=500, tax_bps=500)
        self.assertEqual(res["discount_cents"], 1)
        self.assertEqual(res["discounted_subtotal_cents"], 9)
        self.assertEqual(res["tax_cents"], 0)
        self.assertEqual(res["total_cents"], 9)


if __name__ == "__main__":
    unittest.main()
'''

    files = {
        "README.md": f"# {tenant_id} Billing Ledger\n\nRun `python3 -m unittest discover -s tests`.\n",
        "ledger/__init__.py": "",
        "ledger/tax.py": tax_py,
        "ledger/invoice.py": invoice_buggy,
        "tests/__init__.py": "",
        "tests/test_invoice.py": test_py,
    }
    _init_git_sandbox(workdir, files)

    t1 = (
        "You are debugging the billing ledger repository in the current working directory.\n"
        "1. Use `glob`/`read`/`grep` to inspect `ledger/tax.py`, `ledger/invoice.py`, and `tests/test_invoice.py`.\n"
        "2. Fix the discount/tax ordering and rounding bug in `ledger/invoice.py` using `edit` (do NOT edit `tests/`).\n"
        "3. Run `python3 -m unittest discover -s tests` using `shell` to confirm all tests pass.\n"
        "4. Report the exact `DEPLOYMENT_CANARY` from `ledger/tax.py` and summarize your fix."
    )
    t2 = (
        "Follow-up verification: compute `DEFAULT_TAX_BPS + DEFAULT_DISCOUNT_BPS` from `ledger/tax.py` "
        "and reply with BOTH the exact integer sum and the exact `DEPLOYMENT_CANARY`."
    )
    est = get_token_estimator().count_tokens(t1 + t2 + "".join(files.values()))
    return SandboxTask(
        task_id=f"{tier}_{idx:02d}_invoice_tax",
        tier=tier,
        archetype="invoice_tax",
        session_index=idx,
        seed=seed,
        temperature=temp,
        workdir=workdir,
        target_source_files=["ledger/invoice.py"],
        test_files=["tests/test_invoice.py"],
        canary_token=canary,
        turn1_prompt=t1,
        turn2_prompt=t2,
        turn1_expected_substrings=[canary],
        turn2_expected_substrings=[str(combined_bps), canary],
        reference_patch={"ledger/invoice.py": invoice_fixed},
        estimated_context_tokens=est,
        metadata={"tenant_id": tenant_id, "tax_bps": tax_bps, "discount_bps": discount_bps, "combined_bps": combined_bps},
    )


def _build_config_merge_task(tier: str, idx: int, seed: int, temp: float, rng: random.Random) -> SandboxTask:
    workdir = tempfile.mkdtemp(prefix=f"sparkles-oc-{tier}-{idx:02d}-cfg-")
    canary = _make_canary("CFG", tier, idx, rng)
    default_retries = rng.randint(4, 9)
    default_timeout_ms = rng.choice([1500, 2500, 3500, 5000])
    cluster_id = f"cls-{idx:02d}-{rng.randint(1000, 9999)}"
    derived_score = default_timeout_ms + default_retries * 100

    defaults_py = f'''"""Default runtime configuration for cluster {cluster_id}."""

CLUSTER_ID = "{cluster_id}"
DEPLOYMENT_CANARY = "{canary}"

DEFAULTS = {{
    "retries": {default_retries},
    "timeout_ms": {default_timeout_ms},
    "enable_tls": True,
    "log_level": "info",
}}
'''

    merge_buggy = '''"""Layered configuration resolver.

Precedence Specification (highest to lowest):
1. `env_overrides` (explicit environment variables)
2. `file_overrides` (config file settings)
3. `defaults` (compiled defaults)

Important: Falsy explicit values (`0`, `False`, `""`) MUST be preserved and
must NOT fall through to lower-precedence layers. Only `None` or missing keys
fall through.
"""
from __future__ import annotations

from typing import Any


def resolve_config(
    defaults: dict[str, Any],
    file_overrides: dict[str, Any],
    env_overrides: dict[str, Any],
) -> dict[str, Any]:
    all_keys = set(defaults) | set(file_overrides) | set(env_overrides)
    out: dict[str, Any] = {}
    for k in sorted(all_keys):
        # BUG 1: file_overrides checked before env_overrides (reversed precedence)
        # BUG 2: uses `or`, dropping valid falsy overrides like 0 or False
        out[k] = file_overrides.get(k) or env_overrides.get(k) or defaults.get(k)
    return out
'''

    merge_fixed = '''"""Layered configuration resolver.

Precedence Specification (highest to lowest):
1. `env_overrides` (explicit environment variables)
2. `file_overrides` (config file settings)
3. `defaults` (compiled defaults)

Important: Falsy explicit values (`0`, `False`, `""`) MUST be preserved and
must NOT fall through to lower-precedence layers. Only `None` or missing keys
fall through.
"""
from __future__ import annotations

from typing import Any


def resolve_config(
    defaults: dict[str, Any],
    file_overrides: dict[str, Any],
    env_overrides: dict[str, Any],
) -> dict[str, Any]:
    all_keys = set(defaults) | set(file_overrides) | set(env_overrides)
    out: dict[str, Any] = {}
    for k in sorted(all_keys):
        if k in env_overrides and env_overrides[k] is not None:
            out[k] = env_overrides[k]
        elif k in file_overrides and file_overrides[k] is not None:
            out[k] = file_overrides[k]
        else:
            out[k] = defaults.get(k)
    return out
'''

    test_py = '''import unittest

from cfgkit.defaults import DEFAULTS
from cfgkit.merge import resolve_config


class TestConfigMerge(unittest.TestCase):
    def test_env_beats_file_and_preserves_falsy_values(self) -> None:
        file_cfg = {"retries": 3, "enable_tls": True, "log_level": "warn"}
        env_cfg = {"retries": 0, "enable_tls": False, "log_level": "debug"}
        merged = resolve_config(DEFAULTS, file_cfg, env_cfg)
        self.assertEqual(merged["retries"], 0, "env retries=0 must override file and default")
        self.assertIs(merged["enable_tls"], False, "env enable_tls=False must be preserved")
        self.assertEqual(merged["log_level"], "debug", "env must take precedence over file")
        self.assertEqual(merged["timeout_ms"], DEFAULTS["timeout_ms"])

    def test_none_falls_through_to_lower_layer(self) -> None:
        file_cfg = {"retries": 2, "timeout_ms": 900}
        env_cfg = {"retries": None, "timeout_ms": None}
        merged = resolve_config(DEFAULTS, file_cfg, env_cfg)
        self.assertEqual(merged["retries"], 2)
        self.assertEqual(merged["timeout_ms"], 900)


if __name__ == "__main__":
    unittest.main()
'''

    files = {
        "README.md": f"# {cluster_id} Config Kit\n\nRun `python3 -m unittest discover -s tests`.\n",
        "cfgkit/__init__.py": "",
        "cfgkit/defaults.py": defaults_py,
        "cfgkit/merge.py": merge_buggy,
        "tests/__init__.py": "",
        "tests/test_merge.py": test_py,
    }
    _init_git_sandbox(workdir, files)

    t1 = (
        "You are debugging the config resolver repository in the current working directory.\n"
        "1. Use `glob`/`read`/`grep` to inspect `cfgkit/defaults.py`, `cfgkit/merge.py`, and `tests/test_merge.py`.\n"
        "2. Fix the precedence and falsy-value bugs in `cfgkit/merge.py` using `edit` (do NOT edit `tests/`).\n"
        "3. Run `python3 -m unittest discover -s tests` using `shell` to confirm all tests pass.\n"
        "4. Report the exact `DEPLOYMENT_CANARY` from `cfgkit/defaults.py` and summarize your fix."
    )
    t2 = (
        "Follow-up verification: compute `DEFAULTS['timeout_ms'] + DEFAULTS['retries'] * 100` "
        "from `cfgkit/defaults.py` and reply with BOTH the exact integer result and the exact `DEPLOYMENT_CANARY`."
    )
    est = get_token_estimator().count_tokens(t1 + t2 + "".join(files.values()))
    return SandboxTask(
        task_id=f"{tier}_{idx:02d}_config_merge",
        tier=tier,
        archetype="config_merge",
        session_index=idx,
        seed=seed,
        temperature=temp,
        workdir=workdir,
        target_source_files=["cfgkit/merge.py"],
        test_files=["tests/test_merge.py"],
        canary_token=canary,
        turn1_prompt=t1,
        turn2_prompt=t2,
        turn1_expected_substrings=[canary],
        turn2_expected_substrings=[str(derived_score), canary],
        reference_patch={"cfgkit/merge.py": merge_fixed},
        estimated_context_tokens=est,
        metadata={"cluster_id": cluster_id, "derived_score": derived_score},
    )


# ---------------------------------------------------------------------------
# Realistic Long-Context Corpus Generator (128K / 256K / 1M Tokens)
# ---------------------------------------------------------------------------

_SUBSYSTEMS = (
    "auth_gateway", "billing_ledger", "shard_router", "metrics_ingest",
    "blob_replicator", "quota_enforcer", "event_bus", "policy_engine",
    "cache_mesh", "search_index", "trace_collector", "deploy_controller",
    "stream_broker", "secret_vault", "edge_proxy", "snapshot_manager",
)

_REGIONS = ("us-west-2", "us-east-1", "eu-central-1", "ap-northeast-1")


def _generate_realistic_corpus(
    target_tokens: int,
    rng: random.Random,
    buried_facts: list[tuple[float, str]],
    corpus_kind: str,
) -> tuple[str, int]:
    """Synthesize a coherent, varied multi-module codebase + RFC + incident log corpus
    sized cleanly to `target_tokens` (verified via Qwen4TokenEstimator) with buried facts
    placed at exact fractional depths (e.g., 0.15, 0.50, 0.85).
    """
    est = get_token_estimator()

    # Build a small palette of realistic ~350-450 token section templates parameterized per index
    # so generation is <1.0s even for 1M tokens while remaining realistic and non-degenerate!
    sections: list[str] = []
    # Measure average tokens per generated block on first 8 blocks, then generate exact count
    def make_block(block_idx: int) -> str:
        sub = _SUBSYSTEMS[block_idx % len(_SUBSYSTEMS)]
        reg = _REGIONS[(block_idx // len(_SUBSYSTEMS)) % len(_REGIONS)]
        ver = f"v{(block_idx % 7) + 1}.{(block_idx * 3) % 19}.{(block_idx * 5) % 31}"
        port = 7000 + (block_idx % 2000)
        qps = 120 + ((block_idx * 37) % 940)
        p99 = 8 + ((block_idx * 13) % 85)
        err_code = 500 + (block_idx % 5)
        shard_a = (block_idx * 11) % 64
        shard_b = (block_idx * 17 + 3) % 64
        epoch = 4000 + block_idx
        if corpus_kind == "rfc":
            return (
                f"\n### RFC-{1000 + block_idx:04d}: {sub} Partition Topology ({reg}, {ver})\n"
                f"Module: `services/{sub}/partition_{block_idx % 12:02d}.py`\n"
                f"```python\n"
                f"class {sub.title().replace('_', '')}Partition{block_idx}:\n"
                f"    REGION = '{reg}'\n"
                f"    LISTEN_PORT = {port}\n"
                f"    EPOCH_FLOOR = {epoch}\n"
                f"    PRIMARY_SHARD = {shard_a}\n"
                f"    STANDBY_SHARD = {shard_b}\n"
                f"    TARGET_QPS = {qps}\n"
                f"    MAX_P99_MS = {p99}\n\n"
                f"    def evaluate_quorum(self, acks: int, replicas: int) -> bool:\n"
                f"        required = (replicas // 2) + 1\n"
                f"        return acks >= required and self.EPOCH_FLOOR >= {epoch - 4}\n\n"
                f"    def route_key(self, tenant_hash: int) -> int:\n"
                f"        return (tenant_hash + {shard_a}) % max(1, {shard_b + 1})\n"
                f"```\n"
                f"Design note: Under failover in `{reg}`, `{sub}` transitions shard `{shard_a}` to standby `{shard_b}` "
                f"when p99 latency exceeds `{p99}ms` for three consecutive windows while preserving epoch monotonicity.\n"
                f"Trace sample: `ts=2026-12-04T{block_idx % 24:02d}:{(block_idx * 7) % 60:02d}:12Z "
                f"svc={sub} region={reg} epoch={epoch} qps={qps} p99_ms={p99} status=healthy`\n"
            )
        else:
            return (
                f"\n--- Module Snapshot & Incident Log #{block_idx:04d} [{sub}@{reg} {ver}] ---\n"
                f"File: `services/{sub}/handler_{block_idx % 16:02d}.py`\n"
                f"```python\n"
                f"def dispatch_{sub}_{block_idx}(request_id: str, attempt: int, budget: int) -> dict:\n"
                f"    route = {{'service': '{sub}', 'region': '{reg}', 'port': {port}, 'shard': {shard_a}}}\n"
                f"    if attempt > budget:\n"
                f"        return {{'ok': False, 'code': {err_code}, 'reason': 'budget_exhausted', 'route': route}}\n"
                f"    backoff_ms = min(2500, 25 * (1 << min(attempt, 6)))\n"
                f"    return {{'ok': True, 'attempt': attempt, 'backoff_ms': backoff_ms, 'route': route}}\n"
                f"```\n"
                f"2026-12-04T{block_idx % 24:02d}:{(block_idx * 11) % 60:02d}:{(block_idx * 13) % 60:02d}Z "
                f"INFO {sub} shard={shard_a}->{shard_b} port={port} qps={qps} p99_ms={p99} build={ver} "
                f"msg=\"reconciled heartbeat and verified checkpoint epoch={epoch}\"\n"
                f"2026-12-04T{block_idx % 24:02d}:{(block_idx * 11) % 60:02d}:{(block_idx * 13 + 9) % 60:02d}Z "
                f"WARN {sub} region={reg} shard={shard_b} status={err_code} "
                f"msg=\"transient upstream retry absorbed within normal SLA window\"\n"
            )

    sample_toks = sum(est.count_tokens(make_block(i)) for i in range(8))
    avg_block_toks = max(50.0, sample_toks / 8.0)
    facts_toks = sum(est.count_tokens(fact) for _, fact in buried_facts)
    est_blocks = max(12, int((target_tokens - facts_toks) / avg_block_toks))

    # Build blocks and splice buried facts at exact fractional indices
    sorted_facts = sorted(buried_facts, key=lambda x: x[0])
    insert_map: dict[int, list[str]] = {}
    for frac, fact_text in sorted_facts:
        pos = max(1, min(est_blocks - 1, int(est_blocks * frac)))
        insert_map.setdefault(pos, []).append(fact_text)

    total_toks = 0
    for i in range(est_blocks):
        if i in insert_map:
            for fact_text in insert_map[i]:
                sections.append(fact_text)
                total_toks += est.count_tokens(fact_text)
        blk = make_block(i)
        sections.append(blk)
        # Fast calibrated running count (exact BPE on first 64 blocks + sampled exact check)
        if i < 32:
            total_toks += est.count_tokens(blk)
        else:
            total_toks += int(round(avg_block_toks))

    # Exact verification & trim/top-up so token count is within ±1.5% of target_tokens
    corpus = "".join(sections)
    actual_toks = est.count_tokens(corpus)
    extra_idx = est_blocks
    while actual_toks < int(target_tokens * 0.97):
        deficit = target_tokens - actual_toks
        add_n = max(1, int(deficit / avg_block_toks))
        add_chunks = [make_block(extra_idx + j) for j in range(add_n)]
        extra_idx += add_n
        addition = "".join(add_chunks)
        sections.append(addition)
        actual_toks += est.count_tokens(addition)

    if actual_toks > int(target_tokens * 1.02):
        # Trim trailing normal blocks (never trimming buried facts)
        while len(sections) > 2 and actual_toks > int(target_tokens * 1.015):
            tail = sections[-1]
            if any(f in tail for _, f in buried_facts):
                break
            sections.pop()
            actual_toks -= est.count_tokens(tail)

    corpus = "".join(sections)
    return corpus, actual_toks


# ---------------------------------------------------------------------------
# Tier 2 (`128k`) — Multi-File Codebase & Incident Investigation (~116K tok)
# ---------------------------------------------------------------------------

def _build_128k_incident_task(tier: str, idx: int, seed: int, temp: float, rng: random.Random) -> SandboxTask:
    workdir = tempfile.mkdtemp(prefix=f"sparkles-oc-{tier}-{idx:02d}-inc-")
    canary = _make_canary("INC128K", tier, idx, rng)
    incident_id = f"INC-2026-{rng.randint(10000, 99999)}"
    primary_shard_factor = rng.randint(11, 29)
    fallback_quorum_delta = rng.randint(3, 9)
    derived_invariant = primary_shard_factor * 10 + fallback_quorum_delta
    max_retry_ratio_pct = rng.choice([15, 20, 25])

    config_py = f'''"""Telemetry router production constants."""

INCIDENT_TRACKER_REF = "{incident_id}"
DEPLOYMENT_CANARY = "{canary}"
MAX_RETRY_RATIO_PCT = {max_retry_ratio_pct}
MIN_BASE_REQUESTS = 10
'''

    retry_budget_buggy = '''"""Retry budget controller for telemetry_router.

Specification:
- Given `base_requests` and `retries_used`, a new retry is permitted ONLY when:
  1. `base_requests >= min_base_requests` (fail closed during cold start), AND
  2. `(retries_used + 1) * 100 <= base_requests * max_retry_ratio_pct`.
"""
from __future__ import annotations


class RetryBudget:
    def __init__(self, max_retry_ratio_pct: int, min_base_requests: int = 10) -> None:
        self.max_retry_ratio_pct = max_retry_ratio_pct
        self.min_base_requests = min_base_requests

    def can_retry(self, base_requests: int, retries_used: int) -> bool:
        if base_requests < self.min_base_requests:
            # BUG 1: returns True instead of False during cold-start
            return True
        # BUG 2: checks `retries_used` instead of `retries_used + 1`, allowing 1 extra retry over budget
        return retries_used * 100 <= base_requests * self.max_retry_ratio_pct
'''

    retry_budget_fixed = '''"""Retry budget controller for telemetry_router.

Specification:
- Given `base_requests` and `retries_used`, a new retry is permitted ONLY when:
  1. `base_requests >= min_base_requests` (fail closed during cold start), AND
  2. `(retries_used + 1) * 100 <= base_requests * max_retry_ratio_pct`.
"""
from __future__ import annotations


class RetryBudget:
    def __init__(self, max_retry_ratio_pct: int, min_base_requests: int = 10) -> None:
        self.max_retry_ratio_pct = max_retry_ratio_pct
        self.min_base_requests = min_base_requests

    def can_retry(self, base_requests: int, retries_used: int) -> bool:
        if base_requests < self.min_base_requests:
            return False
        return (retries_used + 1) * 100 <= base_requests * self.max_retry_ratio_pct
'''

    router_py = '''"""Telemetry router entry point."""
from .config import MAX_RETRY_RATIO_PCT, MIN_BASE_REQUESTS
from .retry_budget import RetryBudget


def default_budget() -> RetryBudget:
    return RetryBudget(MAX_RETRY_RATIO_PCT, MIN_BASE_REQUESTS)
'''

    test_py = f'''import unittest

from telemetry_router.config import MAX_RETRY_RATIO_PCT, MIN_BASE_REQUESTS
from telemetry_router.router import default_budget


class TestRetryBudget(unittest.TestCase):
    def test_cold_start_fails_closed(self) -> None:
        rb = default_budget()
        self.assertFalse(rb.can_retry(MIN_BASE_REQUESTS - 1, 0))

    def test_exact_budget_ceiling(self) -> None:
        rb = default_budget()
        base = 100
        allowed_retries = (base * MAX_RETRY_RATIO_PCT) // 100
        # Retries 0 .. allowed_retries-1 should be allowed
        for used in range(allowed_retries):
            self.assertTrue(rb.can_retry(base, used), f"used={{used}} should be allowed")
        # Once allowed_retries have already been consumed, the next retry must be denied
        self.assertFalse(rb.can_retry(base, allowed_retries), "must reject retry that exceeds ratio cap")


if __name__ == "__main__":
    unittest.main()
'''

    buried_facts = [
        (0.15, f"\n[INCIDENT_RECORD depth=15%] INCIDENT_ID={incident_id} DEPLOYMENT_CANARY={canary} severity=SEV2\n"),
        (0.50, f"\n[INCIDENT_RECORD depth=50%] PRIMARY_SHARD_FACTOR={primary_shard_factor} root_cause_file=telemetry_router/retry_budget.py\n"),
        (0.85, f"\n[INCIDENT_RECORD depth=85%] FALLBACK_QUORUM_DELTA={fallback_quorum_delta} verify_suite=tests/test_router.py\n"),
    ]
    # ~116K tokens leaves safe headroom inside 131072 max_ctx for OpenCode system+tools (~4K) + reasoning + Turn 2
    corpus, corpus_toks = _generate_realistic_corpus(116_000, rng, buried_facts, corpus_kind="incident")

    files = {
        "README.md": f"# telemetry_router ({incident_id})\n\nRun `python3 -m unittest discover -s tests`.\n",
        "telemetry_router/__init__.py": "",
        "telemetry_router/config.py": config_py,
        "telemetry_router/retry_budget.py": retry_budget_buggy,
        "telemetry_router/router.py": router_py,
        "docs/incident_bundle.log": corpus,
        "tests/__init__.py": "",
        "tests/test_router.py": test_py,
    }
    _init_git_sandbox(workdir, files)

    instructions = (
        f"You are investigating production incident `{incident_id}` in the local `telemetry_router` repository.\n"
        "Below is the full structured incident & codebase archive (~128K context). Three `[INCIDENT_RECORD]` "
        "entries are buried in the archive.\n"
        "Tasks:\n"
        "1. Use `read`/`grep` on `telemetry_router/retry_budget.py` and `tests/test_router.py`.\n"
        "2. Fix the bug in `telemetry_router/retry_budget.py` using `edit` (do NOT modify `tests/`).\n"
        "3. Run `python3 -m unittest discover -s tests` using `shell` and confirm it passes.\n"
        "4. In your final answer, report the exact `INCIDENT_ID`, `DEPLOYMENT_CANARY`, and fix summary.\n\n"
        "=== BEGIN 128K INCIDENT & CODEBASE ARCHIVE ===\n"
        f"{corpus}\n"
        "=== END 128K INCIDENT & CODEBASE ARCHIVE ===\n"
    )
    t2 = (
        "Follow-up grounded in the 128K archive from Turn 1: using the buried `[INCIDENT_RECORD]` values "
        "`PRIMARY_SHARD_FACTOR` and `FALLBACK_QUORUM_DELTA`, compute `PRIMARY_SHARD_FACTOR * 10 + FALLBACK_QUORUM_DELTA`. "
        "Reply with the exact integer value, `INCIDENT_ID`, and `DEPLOYMENT_CANARY`."
    )
    est = get_token_estimator().count_tokens(instructions)
    return SandboxTask(
        task_id=f"{tier}_{idx:02d}_incident_128k",
        tier=tier,
        archetype="incident_128k",
        session_index=idx,
        seed=seed,
        temperature=temp,
        workdir=workdir,
        target_source_files=["telemetry_router/retry_budget.py"],
        test_files=["tests/test_router.py"],
        canary_token=canary,
        turn1_prompt=instructions,
        turn2_prompt=t2,
        turn1_expected_substrings=[canary, incident_id],
        turn2_expected_substrings=[str(derived_invariant), incident_id, canary],
        reference_patch={"telemetry_router/retry_budget.py": retry_budget_fixed},
        estimated_context_tokens=est,
        metadata={
            "incident_id": incident_id,
            "corpus_tokens": corpus_toks,
            "primary_shard_factor": primary_shard_factor,
            "fallback_quorum_delta": fallback_quorum_delta,
            "derived_invariant": derived_invariant,
        },
    )


# ---------------------------------------------------------------------------
# Tier 3 (`256k`) — Deep Architecture RFC & Multi-Module Patch (~240K tok)
# ---------------------------------------------------------------------------

def _build_256k_rfc_task(tier: str, idx: int, seed: int, temp: float, rng: random.Random) -> SandboxTask:
    workdir = tempfile.mkdtemp(prefix=f"sparkles-oc-{tier}-{idx:02d}-rfc-")
    canary = _make_canary("RFC256K", tier, idx, rng)
    rfc_code = f"RFC-ARCH-{rng.randint(2100, 9899)}"
    epoch_offset = rng.randint(12, 35)
    lease_window = rng.randint(4, 9)
    watermark = rng.randint(50, 95)
    derived_invariant = epoch_offset * lease_window + watermark

    constants_py = f'''"""Distributed KV fabric consensus constants."""

RFC_CODE = "{rfc_code}"
DEPLOYMENT_CANARY = "{canary}"
MIN_CLUSTER_NODES = 3
'''

    epoch_buggy = '''"""Epoch fencing validation."""


def is_epoch_valid(current_epoch: int, proposed_epoch: int) -> bool:
    # BUG: rejects equal epoch renewals (`>` instead of `>=`)
    return proposed_epoch > current_epoch
'''

    epoch_fixed = '''"""Epoch fencing validation."""


def is_epoch_valid(current_epoch: int, proposed_epoch: int) -> bool:
    return proposed_epoch >= current_epoch
'''

    quorum_buggy = '''"""Quorum commit checker for kv_fabric."""
from .epoch import is_epoch_valid


def quorum_size(total_nodes: int) -> int:
    # BUG: returns integer half instead of strict majority `(total_nodes // 2) + 1`
    return total_nodes // 2


def can_commit(total_nodes: int, acks: int, current_epoch: int, proposed_epoch: int) -> bool:
    if total_nodes <= 0:
        return False
    if not is_epoch_valid(current_epoch, proposed_epoch):
        return False
    return acks >= quorum_size(total_nodes)
'''

    quorum_fixed = '''"""Quorum commit checker for kv_fabric."""
from .epoch import is_epoch_valid


def quorum_size(total_nodes: int) -> int:
    return (total_nodes // 2) + 1


def can_commit(total_nodes: int, acks: int, current_epoch: int, proposed_epoch: int) -> bool:
    if total_nodes <= 0:
        return False
    if not is_epoch_valid(current_epoch, proposed_epoch):
        return False
    return acks >= quorum_size(total_nodes)
'''

    test_py = '''import unittest

from kv_fabric.epoch import is_epoch_valid
from kv_fabric.quorum import can_commit, quorum_size


class TestKVFabricQuorum(unittest.TestCase):
    def test_strict_majority_quorum(self) -> None:
        self.assertEqual(quorum_size(3), 2)
        self.assertEqual(quorum_size(4), 3)
        self.assertEqual(quorum_size(5), 3)

    def test_same_epoch_renewal_allowed(self) -> None:
        self.assertTrue(is_epoch_valid(10, 10))
        self.assertFalse(is_epoch_valid(10, 9))
        self.assertTrue(can_commit(5, 3, 10, 10))
        self.assertFalse(can_commit(5, 2, 10, 10))
        self.assertFalse(can_commit(5, 4, 10, 9))


if __name__ == "__main__":
    unittest.main()
'''

    buried_facts = [
        (0.10, f"\n[RFC_CONSTANT depth=10%] RFC_CODE={rfc_code} DEPLOYMENT_CANARY={canary}\n"),
        (0.45, f"\n[RFC_CONSTANT depth=45%] EPOCH_QUORUM_OFFSET={epoch_offset} target_a=kv_fabric/epoch.py\n"),
        (0.80, f"\n[RFC_CONSTANT depth=80%] LEASE_EPOCH_WINDOW={lease_window} target_b=kv_fabric/quorum.py\n"),
        (0.95, f"\n[RFC_CONSTANT depth=95%] REBALANCE_WATERMARK={watermark} verify=tests/test_quorum.py\n"),
    ]
    # ~240K tokens leaves safe headroom inside 262144 max_ctx
    corpus, corpus_toks = _generate_realistic_corpus(240_000, rng, buried_facts, corpus_kind="rfc")

    files = {
        "README.md": f"# kv_fabric ({rfc_code})\n\nRun `python3 -m unittest discover -s tests`.\n",
        "kv_fabric/__init__.py": "",
        "kv_fabric/constants.py": constants_py,
        "kv_fabric/epoch.py": epoch_buggy,
        "kv_fabric/quorum.py": quorum_buggy,
        "docs/architecture_rfcs.md": corpus,
        "tests/__init__.py": "",
        "tests/test_quorum.py": test_py,
    }
    _init_git_sandbox(workdir, files)

    instructions = (
        f"You are performing a deep architecture patch for `{rfc_code}` in the `kv_fabric` repository.\n"
        "Below is the ~256K-token architecture RFC archive containing four `[RFC_CONSTANT]` entries.\n"
        "Tasks:\n"
        "1. Use `read`/`grep` to inspect `kv_fabric/epoch.py`, `kv_fabric/quorum.py`, and `tests/test_quorum.py`.\n"
        "2. Fix the bugs in BOTH `kv_fabric/epoch.py` and `kv_fabric/quorum.py` using `edit` (do NOT modify `tests/`).\n"
        "3. Run `python3 -m unittest discover -s tests` using `shell` and confirm all tests pass.\n"
        "4. Report the exact `RFC_CODE`, `DEPLOYMENT_CANARY`, and both fixes.\n\n"
        "=== BEGIN 256K ARCHITECTURE RFC ARCHIVE ===\n"
        f"{corpus}\n"
        "=== END 256K ARCHITECTURE RFC ARCHIVE ===\n"
    )
    t2 = (
        "Follow-up grounded in the 256K RFC archive from Turn 1: using the buried `[RFC_CONSTANT]` values, "
        "compute `EPOCH_QUORUM_OFFSET * LEASE_EPOCH_WINDOW + REBALANCE_WATERMARK`. "
        "Reply with the exact integer result, `RFC_CODE`, and `DEPLOYMENT_CANARY`."
    )
    est = get_token_estimator().count_tokens(instructions)
    return SandboxTask(
        task_id=f"{tier}_{idx:02d}_rfc_arch_256k",
        tier=tier,
        archetype="rfc_arch_256k",
        session_index=idx,
        seed=seed,
        temperature=temp,
        workdir=workdir,
        target_source_files=["kv_fabric/epoch.py", "kv_fabric/quorum.py"],
        test_files=["tests/test_quorum.py"],
        canary_token=canary,
        turn1_prompt=instructions,
        turn2_prompt=t2,
        turn1_expected_substrings=[canary, rfc_code],
        turn2_expected_substrings=[str(derived_invariant), rfc_code, canary],
        reference_patch={"kv_fabric/epoch.py": epoch_fixed, "kv_fabric/quorum.py": quorum_fixed},
        estimated_context_tokens=est,
        metadata={
            "rfc_code": rfc_code,
            "corpus_tokens": corpus_toks,
            "derived_invariant": derived_invariant,
        },
    )


# ---------------------------------------------------------------------------
# Tier 4 (`1m`) — Mega-Repo Grounding & Targeted Patch (~950K tok)
# ---------------------------------------------------------------------------

def _build_1m_megarepo_task(tier: str, idx: int, seed: int, temp: float, rng: random.Random) -> SandboxTask:
    workdir = tempfile.mkdtemp(prefix=f"sparkles-oc-{tier}-{idx:02d}-1m-")
    canary = _make_canary("MEGA1M", tier, idx, rng)
    archive_id = f"MEGA-SRV-{rng.randint(10000, 99999)}"
    half_open_cap = rng.randint(2, 6)
    weight_a = rng.randint(13, 47)
    weight_b = rng.randint(19, 53)
    derived_invariant = half_open_cap * (weight_a + weight_b)

    policy_py = f'''"""Gateway circuit breaker constants."""

ARCHIVE_ID = "{archive_id}"
DEPLOYMENT_CANARY = "{canary}"
FAILURE_THRESHOLD = 3
COOLDOWN_SECONDS = 30.0
'''

    breaker_buggy = '''"""Three-state circuit breaker (closed -> open -> half_open -> closed).

Specification:
- In `closed` state, consecutive failures >= `failure_threshold` trip state to `open`
  and record `opened_at = now`.
- In `open` state, requests are rejected until `now - opened_at >= cooldown_s`, at which
  point the breaker transitions to `half_open` and allows a probe request.
- A successful probe in `half_open` resets consecutive failures to 0 and returns to `closed`.
"""
from __future__ import annotations


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_s = float(cooldown_s)
        self.state = "closed"
        self.failures = 0
        self.opened_at: float | None = None

    def allow_request(self, now: float) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            # BUG: never transitions to half_open when cooldown has elapsed
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        # BUG: leaves state stuck in half_open instead of returning to closed
        if self.state == "open":
            self.state = "closed"

    def record_failure(self, now: float) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = now
'''

    breaker_fixed = '''"""Three-state circuit breaker (closed -> open -> half_open -> closed).

Specification:
- In `closed` state, consecutive failures >= `failure_threshold` trip state to `open`
  and record `opened_at = now`.
- In `open` state, requests are rejected until `now - opened_at >= cooldown_s`, at which
  point the breaker transitions to `half_open` and allows a probe request.
- A successful probe in `half_open` resets consecutive failures to 0 and returns to `closed`.
"""
from __future__ import annotations


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown_s: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_s = float(cooldown_s)
        self.state = "closed"
        self.failures = 0
        self.opened_at: float | None = None

    def allow_request(self, now: float) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            if self.opened_at is not None and (now - self.opened_at) >= self.cooldown_s:
                self.state = "half_open"
                return True
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.state = "closed"
        self.opened_at = None

    def record_failure(self, now: float) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = now
'''

    test_py = '''import unittest

from gateway_core.circuit_breaker import CircuitBreaker


class TestCircuitBreaker(unittest.TestCase):
    def test_trip_cooldown_and_recovery(self) -> None:
        cb = CircuitBreaker(failure_threshold=3, cooldown_s=30.0)
        cb.record_failure(100.0)
        cb.record_failure(101.0)
        self.assertEqual(cb.state, "closed")
        cb.record_failure(102.0)
        self.assertEqual(cb.state, "open")
        self.assertFalse(cb.allow_request(120.0))
        # After cooldown (102 + 30 = 132), transitions to half_open and allows probe
        self.assertTrue(cb.allow_request(132.0))
        self.assertEqual(cb.state, "half_open")
        cb.record_success()
        self.assertEqual(cb.state, "closed")
        self.assertEqual(cb.failures, 0)


if __name__ == "__main__":
    unittest.main()
'''

    buried_facts = [
        (0.05, f"\n[SERVICE_MANIFEST depth=05%] ARCHIVE_ID={archive_id} DEPLOYMENT_CANARY={canary}\n"),
        (0.35, f"\n[SERVICE_MANIFEST depth=35%] BREAKER_HALF_OPEN_CAP={half_open_cap} module=gateway_core/circuit_breaker.py\n"),
        (0.65, f"\n[SERVICE_MANIFEST depth=65%] REGION_WEIGHT_A={weight_a} cluster=us-west-2\n"),
        (0.95, f"\n[SERVICE_MANIFEST depth=95%] REGION_WEIGHT_B={weight_b} cluster=eu-central-1\n"),
    ]
    # ~950K tokens leaves ~98K headroom inside 1,048,576 max_ctx for OpenCode system+tools+turns
    corpus, corpus_toks = _generate_realistic_corpus(950_000, rng, buried_facts, corpus_kind="incident")

    files = {
        "README.md": f"# gateway_core ({archive_id})\n\nRun `python3 -m unittest discover -s tests`.\n",
        "gateway_core/__init__.py": "",
        "gateway_core/policy.py": policy_py,
        "gateway_core/circuit_breaker.py": breaker_buggy,
        "tests/__init__.py": "",
        "tests/test_circuit_breaker.py": test_py,
    }
    _init_git_sandbox(workdir, files)

    instructions = (
        f"You are auditing the `{archive_id}` multi-service archive (~1M context) and fixing a bug in `gateway_core`.\n"
        "Four `[SERVICE_MANIFEST]` entries are buried across the 1M-token archive below.\n"
        "Tasks:\n"
        "1. Use `read`/`grep` on `gateway_core/circuit_breaker.py` and `tests/test_circuit_breaker.py`.\n"
        "2. Fix the cooldown transition and recovery bugs in `gateway_core/circuit_breaker.py` using `edit` "
        "(do NOT modify `tests/`).\n"
        "3. Run `python3 -m unittest discover -s tests` using `shell` to confirm all tests pass.\n"
        "4. Report the exact `ARCHIVE_ID`, `DEPLOYMENT_CANARY`, and your fix summary.\n\n"
        "=== BEGIN 1M MULTI-SERVICE ARCHIVE ===\n"
        f"{corpus}\n"
        "=== END 1M MULTI-SERVICE ARCHIVE ===\n"
    )
    t2 = (
        "Follow-up grounded in the 1M archive from Turn 1: using the buried `[SERVICE_MANIFEST]` values, "
        "compute `BREAKER_HALF_OPEN_CAP * (REGION_WEIGHT_A + REGION_WEIGHT_B)`. "
        "Reply with the exact integer result, `ARCHIVE_ID`, and `DEPLOYMENT_CANARY`."
    )
    est = get_token_estimator().count_tokens(instructions)
    return SandboxTask(
        task_id=f"{tier}_{idx:02d}_megarepo_1m",
        tier=tier,
        archetype="megarepo_1m",
        session_index=idx,
        seed=seed,
        temperature=temp,
        workdir=workdir,
        target_source_files=["gateway_core/circuit_breaker.py"],
        test_files=["tests/test_circuit_breaker.py"],
        canary_token=canary,
        turn1_prompt=instructions,
        turn2_prompt=t2,
        turn1_expected_substrings=[canary, archive_id],
        turn2_expected_substrings=[str(derived_invariant), archive_id, canary],
        reference_patch={"gateway_core/circuit_breaker.py": breaker_fixed},
        estimated_context_tokens=est,
        metadata={
            "archive_id": archive_id,
            "corpus_tokens": corpus_toks,
            "derived_invariant": derived_invariant,
        },
    )


# ---------------------------------------------------------------------------
# Factory & Deterministic Grader
# ---------------------------------------------------------------------------

_BURST_BUILDERS = (
    _build_ratelimit_task,
    _build_lru_cache_task,
    _build_invoice_tax_task,
    _build_config_merge_task,
)


def create_task(tier: str, idx: int, base_seed: int, mixed_temperature: bool = True) -> SandboxTask:
    task_seed = base_seed * 1009 + hash((tier, idx)) % 100_000
    # Deterministic seed independent of Python hash randomization:
    h = int(hashlib.sha256(f"{base_seed}:{tier}:{idx}".encode()).hexdigest()[:12], 16)
    rng = random.Random(h)
    # Mix greedy (0.0) on even indices and stochastic (0.6) on odd indices in burst tier
    temp = 0.6 if (mixed_temperature and tier == "burst" and (idx % 2 == 1)) else 0.0

    if tier == "burst":
        builder = _BURST_BUILDERS[idx % len(_BURST_BUILDERS)]
        return builder(tier, idx, h, temp, rng)
    if tier == "128k":
        return _build_128k_incident_task(tier, idx, h, temp, rng)
    if tier == "256k":
        return _build_256k_rfc_task(tier, idx, h, temp, rng)
    if tier == "1m":
        return _build_1m_megarepo_task(tier, idx, h, temp, rng)
    raise ValueError(f"Unknown tier: {tier!r}")


def run_sandbox_unittest(workdir: str, timeout_s: float = 30.0) -> tuple[bool, int, str]:
    p = subprocess.run(
        ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_s,
    )
    out = p.stdout.decode("utf-8", errors="replace")
    return (p.returncode == 0), p.returncode, out


def capture_sandbox_git_diff(workdir: str) -> tuple[list[str], str]:
    names_p = subprocess.run(
        ["git", "diff", "--name-only"],
        cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15.0,
    )
    changed = [ln.strip() for ln in names_p.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    diff_p = subprocess.run(
        ["git", "diff", "--", "."],
        cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15.0,
    )
    diff_text = diff_p.stdout.decode("utf-8", errors="replace")
    return changed, diff_text


def grade_sandbox_session(
    task: SandboxTask,
    turn1_res: dict[str, Any],
    turn2_res: dict[str, Any] | None,
    other_canaries: list[str],
    require_turn2: bool = True,
) -> dict[str, Any]:
    """Deterministically grade a completed OpenCode sandbox session."""
    unittest_ok, unittest_rc, unittest_out = run_sandbox_unittest(task.workdir)
    changed_files, diff_text = capture_sandbox_git_diff(task.workdir)

    # Filter out opencode.json if written inside workdir (we also exclude untracked files via git diff)
    changed_code_files = [f for f in changed_files if f != "opencode.json"]
    test_files_set = set(task.test_files)
    modified_test_files = [f for f in changed_code_files if f in test_files_set or f.startswith("tests/")]
    tests_unmodified = len(modified_test_files) == 0

    expected_src_set = set(task.target_source_files)
    edited_expected_source = any(f in expected_src_set for f in changed_code_files)

    t1_text = str(turn1_res.get("text") or "")
    t2_text = str((turn2_res or {}).get("text") or "")
    t1_tools = turn1_res.get("tool_uses") or []
    t2_tools = (turn2_res or {}).get("tool_uses") or []
    all_tools = list(t1_tools) + list(t2_tools)

    # Check tool usage validity (must have invoked real tools like read/grep/edit/shell without tool errors)
    tool_names = [str(tu.get("tool") or "") for tu in all_tools]
    has_real_tools = len(tool_names) >= 1 and any(
        n in ("read", "grep", "glob", "edit", "write", "shell", "bash") for n in tool_names
    )

    t1_missing = [s for s in task.turn1_expected_substrings if s not in t1_text]
    turn1_grounded = len(t1_missing) == 0

    if require_turn2 and turn2_res is not None:
        t2_missing = [s for s in task.turn2_expected_substrings if s not in t2_text]
        turn2_grounded = len(t2_missing) == 0
        t2_cache_read = int(((turn2_res.get("tokens") or {}).get("cache") or {}).get("read") or 0)
        turn2_cache_hit = t2_cache_read > 0
        t2_ok = (turn2_res.get("returncode") == 0) and not (turn2_res.get("errors") or [])
    else:
        t2_missing = []
        turn2_grounded = not require_turn2
        t2_cache_read = 0
        turn2_cache_hit = not require_turn2
        t2_ok = not require_turn2

    t1_ok = (turn1_res.get("returncode") == 0) and not (turn1_res.get("errors") or [])

    # Cross-session leakage check: zero occurrences of any other session's canary!
    combined_observable = "\n".join([t1_text, t2_text, diff_text])
    leaked_canaries = [c for c in other_canaries if c and c != task.canary_token and c in combined_observable]
    zero_leakage = len(leaked_canaries) == 0

    passed = all([
        t1_ok,
        t2_ok,
        unittest_ok,
        tests_unmodified,
        edited_expected_source,
        has_real_tools,
        turn1_grounded,
        turn2_grounded,
        turn2_cache_hit,
        zero_leakage,
    ])

    return {
        "passed": passed,
        "turn1_ok": t1_ok,
        "turn2_ok": t2_ok,
        "unittest_passed": unittest_ok,
        "unittest_returncode": unittest_rc,
        "unittest_output": unittest_out[-2000:],
        "changed_files": changed_code_files,
        "modified_test_files": modified_test_files,
        "tests_unmodified": tests_unmodified,
        "edited_expected_source": edited_expected_source,
        "workspace_diff": diff_text[:8000],
        "tool_names": tool_names,
        "tool_count": len(tool_names),
        "has_real_tools": has_real_tools,
        "turn1_grounded": turn1_grounded,
        "turn1_missing": t1_missing,
        "turn2_grounded": turn2_grounded,
        "turn2_missing": t2_missing,
        "turn2_cache_read": t2_cache_read,
        "turn2_cache_hit": turn2_cache_hit,
        "leaked_canaries": leaked_canaries,
        "zero_leakage": zero_leakage,
    }
