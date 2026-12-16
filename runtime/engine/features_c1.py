"""#97 task-conditioned features: V/R plus decision-time feedback and indices.

Visible block V and read-gated R are unchanged in role from #87.
Feedback block F uses only already-observed executor feedback tokens
(action-name pieces + ok/fail) paired with candidate tokens — no future peek.
Index block I is within-category rank among currently legal candidates.
Lexical overlap is not value: weights start at 0.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

PAIR_BUCKETS = 256
FEEDBACK_BUCKETS = 64
CATEGORY_BUCKETS = 64
FEEDBACK_CATEGORY_BUCKETS = 32
INDEX_DIMS = 4
WORD = re.compile(r"[a-z0-9]{3,}")


def _hash(salt: str, left: str, right: str) -> int:
    return int.from_bytes(
        hashlib.blake2b("{0}\x1f{1}\x1f{2}".format(salt, left, right).encode("utf-8"), digest_size=8).digest(),
        "big",
    )


def pair_vector(task_tokens: set[str], candidate_tokens: set[str], buckets: int = PAIR_BUCKETS, salt: str = "pair") -> list[float]:
    vector = [0.0] * buckets
    if not task_tokens or not candidate_tokens:
        return vector
    scale = 1.0 / math.sqrt(len(task_tokens) * len(candidate_tokens))
    for left in sorted(task_tokens):
        for right in sorted(candidate_tokens):
            value = _hash(salt, left, right)
            vector[value % buckets] += scale if (value >> 40) & 1 else -scale
    return vector


def category_vector(task_tokens: set[str], category: str, buckets: int = CATEGORY_BUCKETS, salt: str = "category") -> list[float]:
    vector = [0.0] * buckets
    if not task_tokens:
        return vector
    scale = 1.0 / math.sqrt(len(task_tokens))
    for token in sorted(task_tokens):
        value = _hash(salt, token, category)
        vector[value % buckets] += scale if (value >> 40) & 1 else -scale
    return vector


def feedback_tokens(feedback_cells: list[list[dict[str, Any]]]) -> set[str]:
    """Only cells already appended after prior executor turns — no lookahead."""
    tokens: set[str] = set()
    for cell in feedback_cells:
        for item in cell:
            action = str(item.get("action") or "").lower()
            tokens.update(WORD.findall(action))
            tokens.add("fb_ok" if item.get("success") else "fb_fail")
    return tokens


def index_features(rank: int, size: int) -> list[float]:
    if size <= 0:
        return [0.0] * INDEX_DIMS
    denom = float(max(1, size - 1))
    return [
        float(rank) / denom,
        1.0 / float(size),
        1.0 if rank == 0 else 0.0,
        1.0 if rank == size - 1 else 0.0,
    ]


class TaskConditioner:
    """Per-episode cache of V vectors; holds no state across tasks."""

    def __init__(self, index: Any, task_id: str) -> None:
        self.index = index
        self.task_id = task_id
        self.task_tokens = set(index.query(task_id))
        self._visible: dict[str, list[float]] = {}
        self._category: dict[str, list[float]] = {}

    def node_tokens(self, node: str) -> set[str]:
        kind, _, name = node.partition(":")
        if kind == "tool":
            return self.index._clean(self.index.tool_tokens.get(name) or set())
        if kind == "app":
            tokens: set[str] = set()
            for tool_id in self.index.app_tools.get(name) or []:
                tokens |= self.index._clean(self.index.tool_tokens.get(tool_id) or set())
            return tokens
        if kind == "case":
            record = self.index.records.get(name)
            return self.index._clean(set(record.get("action_tokens") or [])) if record else set()
        return set()

    def node_tools(self, node: str) -> set[str]:
        kind, _, name = node.partition(":")
        if kind == "tool":
            return {name}
        if kind == "app":
            return set(self.index.app_tools.get(name) or [])
        if kind == "case":
            return set(self.index.card_tools(name))
        return set()

    def visible(self, node: str) -> list[float]:
        if node not in self._visible:
            self._visible[node] = pair_vector(self.task_tokens, self.node_tokens(node))
        return self._visible[node]

    def category(self, name: str) -> list[float]:
        if name not in self._category:
            self._category[name] = category_vector(self.task_tokens, name)
        return self._category[name]

    def feedback_category(self, name: str, fb: set[str]) -> list[float]:
        if not fb:
            return [0.0] * FEEDBACK_CATEGORY_BUCKETS
        return category_vector(fb, name, buckets=FEEDBACK_CATEGORY_BUCKETS, salt="fb_category")

    def feedback_candidate(self, node: str, fb: set[str]) -> list[float]:
        if not fb:
            return [0.0] * FEEDBACK_BUCKETS
        return pair_vector(fb, self.node_tokens(node), buckets=FEEDBACK_BUCKETS, salt="fb_cand")

    def read_gate(self, node: str, read_tools: set[str]) -> float:
        if not read_tools:
            return 0.0
        return 1.0 if self.node_tools(node) & read_tools else 0.0
