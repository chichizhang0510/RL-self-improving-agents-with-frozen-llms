"""Public-text relevance between a task and a candidate, before it is opened.

Only the public instruction tokens, public API documentation tokens and the
card index (action names, tools, outcome) of the frozen snapshot are used.
Relevance is a learnable input. It is not a label, a reward or a rule, and it
misses synonyms (for example "payments" against "transactions").
"""

from __future__ import annotations

import math
from typing import Any

STOP = frozenset(
    """
    the and for with all from that this have has are you your my me our any each which what how who whom into
    list show get set give make using use also would should can will one two three not but out off per via
    string integer number boolean bool optional required true false none null type value values given
    api app apps please task tasks then than them they their there here when where about over under after before
    """.split()
)


class Index:
    def __init__(self, snapshot: dict[str, Any]) -> None:
        self.tool_tokens = {key: set(value) for key, value in (snapshot.get("tool_tokens") or {}).items()}
        self.app_names = {key.split(".", 1)[0] for key in self.tool_tokens}
        self.records = {str(record["case_id"]): record for record in snapshot.get("records") or []}
        self.task_tokens = {key: set(value) for key, value in (snapshot.get("task_tokens") or {}).items()}
        documents = [self._clean(tokens) for tokens in self.tool_tokens.values()]
        documents += [self._clean(set(record.get("action_tokens") or [])) for record in self.records.values()]
        counts: dict[str, int] = {}
        for document in documents:
            for token in document:
                counts[token] = counts.get(token, 0) + 1
        total = len(documents)
        self.idf = {token: math.log((1 + total) / (1 + count)) + 1.0 for token, count in counts.items()}
        self.default_idf = math.log(1 + total) + 1.0
        self.app_tools: dict[str, list[str]] = {}
        for tool_id in self.tool_tokens:
            self.app_tools.setdefault(tool_id.split(".", 1)[0], []).append(tool_id)
        self._cache: dict[tuple[str, str], float] = {}

    def _clean(self, tokens: set[str]) -> set[str]:
        return {token for token in tokens if token not in STOP and token not in self.app_names and not token.isdigit()}

    def query(self, task_id: str) -> set[str]:
        return self._clean(self.task_tokens.get(task_id) or set())

    def _overlap(self, query: set[str], tokens: set[str]) -> float:
        if not query:
            return 0.0
        total = sum(self.idf.get(token, self.default_idf) for token in query)
        shared = sum(self.idf.get(token, self.default_idf) for token in query & self._clean(tokens))
        return shared / total if total else 0.0

    def tool(self, task_id: str, tool_id: str) -> float:
        key = (task_id, "tool:" + tool_id)
        if key not in self._cache:
            self._cache[key] = self._overlap(self.query(task_id), self.tool_tokens.get(tool_id) or set())
        return self._cache[key]

    def app(self, task_id: str, app: str) -> float:
        key = (task_id, "app:" + app)
        if key not in self._cache:
            self._cache[key] = max([self.tool(task_id, tool_id) for tool_id in self.app_tools.get(app) or []] or [0.0])
        return self._cache[key]

    def card_direct(self, task_id: str, case_id: str) -> float:
        record = self.records.get(case_id)
        if not record:
            return 0.0
        return self._overlap(self.query(task_id), set(record.get("action_tokens") or []))

    def card_twohop(self, task_id: str, case_id: str) -> float:
        record = self.records.get(case_id)
        if not record:
            return 0.0
        return max([self.tool(task_id, tool_id) for tool_id in record.get("tools") or []] or [0.0])

    def card_tools(self, case_id: str) -> list[str]:
        record = self.records.get(case_id)
        return list(record.get("tools") or []) if record else []

    def card_outcome(self, case_id: str) -> str:
        record = self.records.get(case_id)
        return str(record.get("outcome") or "unknown") if record else "unknown"

    def node(self, task_id: str, node: str) -> float:
        kind, _, name = node.partition(":")
        if kind == "tool":
            return self.tool(task_id, name)
        if kind == "app":
            return self.app(task_id, name)
        if kind == "case":
            return max(self.card_direct(task_id, name), self.card_twohop(task_id, name))
        return 0.0
