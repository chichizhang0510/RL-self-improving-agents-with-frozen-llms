"""Navigation state of one task episode, advanced at real execution triggers.

A Session is created per episode and discarded afterwards. Frontier, opened
nodes and read cards persist across the triggers of that episode only, never
across tasks. At each trigger the navigator may follow several existing edges,
then choose SKIP (return to execution, query again at the next trigger) or
END (no more queries in this episode). Flat, fixed graph, zero weights and
the trained policy share the trigger schedule, visible cards, caps and
delivery function. Edge ids are never created or rewritten.
"""

from __future__ import annotations

import hashlib
import importlib.util
import random
import time
from pathlib import Path
from typing import Any

import plan
import policy

HERE = Path(__file__).resolve().parent
FORM = HERE.parent
_LOCAL: dict[str, Any] = {}
RELATION_RANK = {
    "recorded_field_transfer": 0,
    "episode_call_order": 1,
    "call_association": 2,
    "episode_called_tool": 2,
    "schema_tool": 3,
    "memory_episode": 4,
    "task_mentions_app": 4,
}
STRUCTURE = {"call_association", "episode_call_order", "episode_called_tool", "recorded_field_transfer"}


def deliver85():
    import deliver
    return deliver


def observe85():
    import observe
    return observe


def facts():
    import facts
    return facts


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def edge_ids(outgoing: dict[str, list[dict[str, Any]]]) -> tuple[str, ...]:
    return tuple(sorted(edge["id"] for edges in outgoing.values() for edge in edges))


def graph_nodes(outgoing: dict[str, list[dict[str, Any]]]) -> set[str]:
    nodes = set(outgoing)
    for edges in outgoing.values():
        for edge in edges:
            nodes.add(str(edge.get("src") or ""))
            nodes.add(str(edge.get("dst") or ""))
    nodes.discard("")
    return nodes


def public_feedback(cell: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for call in cell.get("calls") or []:
        if not isinstance(call, dict):
            continue
        app = str(call.get("app") or "")
        action = str(call.get("action") or "")
        if app in {"api_docs", "supervisor", "agent"} or not action:
            continue
        rows.append({"action": "{0}.{1}".format(app, action), "success": bool(call.get("success"))})
    return rows


def growth_record(episode_id: str, task_id: str, outcome: str, actions: list[str]) -> dict[str, Any]:
    return {
        "actions": list(actions),
        "applied_to_snapshot": False,
        "episode_id": episode_id,
        "family": task_id.rsplit("_", 1)[0],
        "outcome": outcome if outcome in {"passed", "failed"} else "unknown",
    }


def _schema_line(tool_id: str, tools: dict[str, Any]) -> str:
    tool = tools.get(tool_id)
    if not tool:
        return ""
    params = ", ".join("{0}:{1}".format(item["name"], item["type"]) for item in tool["parameters"])
    return "{0} ({1})".format(tool_id, params)


class Session:
    def __init__(self, arm: str, view: dict[str, Any], snapshot: dict[str, Any], task_id: str, cards: dict[str, Any], tools: dict[str, Any], weights: dict[str, list[float]] | None, rng: random.Random, index: Any, feature_task_id: str | None = None) -> None:
        self.arm = arm
        self.task_id = task_id
        self.feature_task_id = feature_task_id or task_id
        self.family = task_id.rsplit("_", 1)[0]
        self.outgoing = view["outgoing"]
        self.frozen_edges = edge_ids(self.outgoing)
        self.nodes = graph_nodes(self.outgoing)
        self.apps = set(view.get("apps") or [])
        self.index = index
        self.tool_meta = tools
        self.weights = weights if weights is not None else policy.zeros()
        self.text_cap = plan.text_cap(arm)
        self.rng = rng
        for record in snapshot.get("records") or []:
            family = str(record.get("family") or "")
            if family == self.family or family in plan.WITHHELD_FAMILIES:
                raise RuntimeError("held-out family is visible to the policy")
        indexed = {str(record["case_id"]) for record in snapshot.get("records") or []}
        self.cards = {}
        for case_id, card in cards.items():
            if not isinstance(card, dict) or case_id not in indexed:
                continue
            family = str(card.get("family") or "")
            if family == self.family or family in plan.WITHHELD_FAMILIES:
                continue
            self.cards[case_id] = card
        self.frontier = {"start", "entrance:memory"}
        self.opened = set(self.frontier)
        self.cases: list[str] = []
        self.tools: list[str] = []
        self.parts: list[str] = []
        self.follows = 0
        self.ended = False
        self.ended_at: int | None = None
        self.trigger_count = 0
        self.decisions = 0
        self.skips = 0
        self.feedback: dict[str, Any] | None = None
        self.called: list[str] = []
        self.frontier_grew = 0
        self.candidates_scored = 0
        self.flat_scanned = 0
        self.flat_items = 0
        self.nav_seconds = 0.0
        self.cap_hits = {"case_cap": 0, "follow_cap": 0, "text_cap": 0, "trigger_cap": 0}
        self._blocked = {"case_cap": False, "text_cap": False}
        self.grad_category = [0.0] * len(policy.CATEGORY_FEATURES)
        self.grad_candidate = [0.0] * len(policy.CANDIDATE_FEATURES)
        self.log: list[dict[str, Any]] = []

    # delivery -------------------------------------------------------------
    def prompt_text(self) -> str:
        body = "\n\n".join(self.parts)
        return plan.HEADER if not body else plan.HEADER + "\n" + body

    def characters(self) -> int:
        return len("\n\n".join(self.parts)) if self.parts else 0

    def _room(self) -> int:
        return self.text_cap - self.characters() - (2 if self.parts else 0)

    def _case_text(self, case_id: str) -> str:
        room = min(plan.CASE_CHARS, self._room())
        if room < 120:
            return ""
        body = dict(self.cards[case_id])
        body["case_id"] = case_id
        text = deliver85()._compact_one(body, self.apps, room)["text"]
        return text if len(text) <= room else ""

    def _piece(self, node: str) -> tuple[str, bool]:
        kind, _, name = node.partition(":")
        if kind == "case":
            text = self._case_text(name)
            return text, bool(text)
        if kind == "tool":
            line = _schema_line(name, self.tool_meta)
            return line, (not line) or len(line) <= self._room()
        return "", True

    def _deliver(self, node: str, text: str) -> None:
        kind, _, name = node.partition(":")
        if kind == "case" and name not in self.cases:
            self.cases.append(name)
        if kind == "tool" and name not in self.tools:
            self.tools.append(name)
        if text.strip():
            if len(text) > self._room():
                raise RuntimeError("delivery exceeded the text cap")
            self.parts.append(text)

    # graph actions --------------------------------------------------------
    def _follows(self) -> list[dict[str, Any]]:
        self._blocked = {"case_cap": False, "text_cap": False}
        if self.follows >= plan.FOLLOW_CAP:
            return []
        rows = []
        case_blocked = False
        text_blocked = False
        for node in sorted(self.frontier):
            for edge in self.outgoing.get(node, []):
                destination = str(edge["dst"])
                if destination in self.opened:
                    continue
                kind, _, name = destination.partition(":")
                if kind == "case":
                    if name not in self.cards:
                        continue
                    if len(self.cases) >= plan.CASE_CAP:
                        case_blocked = True
                        continue
                piece, fits = self._piece(destination)
                if not fits:
                    text_blocked = True
                    continue
                rows.append({"edge": edge, "kind": "FOLLOW", "piece": piece})
        self._blocked = {"case_cap": case_blocked, "text_cap": text_blocked}
        return rows

    def _commit(self, action: dict[str, Any]) -> None:
        destination = str(action["edge"]["dst"])
        self.follows += 1
        self.opened.add(destination)
        self.frontier.add(destination)
        self._deliver(destination, action["piece"])
        if edge_ids(self.outgoing) != self.frozen_edges:
            raise RuntimeError("a follow rewrote an edge")

    def _opened_counts(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for row in observe85().opened(self.cases, self.cards, self.apps):
            for action, slot in row["counts"].items():
                merged = counts.setdefault(action, {"failure": 0, "success": 0, "unknown": 0})
                for key in ("failure", "success", "unknown"):
                    merged[key] += int(slot.get(key) or 0)
        return counts

    def contexts(self, actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        opened_counts = self._opened_counts()
        relevance = [self.index.node(self.feature_task_id, str(action["edge"]["dst"])) if action["kind"] == "FOLLOW" else 0.0 for action in actions]
        follow_relevance = [value for value, action in zip(relevance, actions) if action["kind"] == "FOLLOW"]
        ranks = iter(policy.rank_values(follow_relevance))
        rows = []
        called = set(self.called)
        for action in actions:
            rank = next(ranks) if action["kind"] == "FOLLOW" else 0.0
            rows.append({"called": called, "feedback": self.feedback, "index": self.index, "opened_counts": opened_counts, "piece_len": len(action.get("piece") or ""), "rank": rank, "task_query_id": self.feature_task_id})
        return rows

    def state(self, depth: int, actions: list[dict[str, Any]]) -> dict[str, float]:
        best = max([self.index.node(self.feature_task_id, str(action["edge"]["dst"])) for action in actions if action["kind"] == "FOLLOW"] or [0.0])
        return {
            "best_task_rel": best,
            "feedback_failure": 1.0 if self.feedback and not self.feedback.get("success") else 0.0,
            "feedback_seen": 1.0 if self.feedback else 0.0,
            "follow_frac": self.follows / float(plan.FOLLOW_CAP),
            "text_frac": self.characters() / float(self.text_cap),
            "trigger_depth": depth / float(plan.TRIGGER_CAP),
            "trigger_index": min(1.0, (self.trigger_count - 1) / 10.0),
        }

    # triggers -------------------------------------------------------------
    def start(self) -> None:
        self._trigger("before_execution", False)

    def after_cell(self, feedbacks: list[dict[str, Any]]) -> None:
        if not feedbacks:
            return
        self.called.extend(item["action"] for item in feedbacks)
        self.feedback = {"action": feedbacks[-1]["action"], "success": bool(feedbacks[-1]["success"])}
        grew = self._open_existing_tool(self.feedback["action"])
        if grew:
            self.frontier_grew += 1
        self._trigger("after_feedback", grew)

    def _open_existing_tool(self, action: str) -> bool:
        node = "tool:" + action
        if node not in self.nodes or node in self.opened:
            return False
        before = {row["edge"]["id"] for row in self._follows()}
        self.opened.add(node)
        self.frontier.add(node)
        after = {row["edge"]["id"] for row in self._follows()}
        if edge_ids(self.outgoing) != self.frozen_edges:
            raise RuntimeError("feedback changed an edge id")
        return after != before

    def _trigger(self, phase: str, grew: bool) -> None:
        began = time.perf_counter()
        self.trigger_count += 1
        if self.arm == "NO_QUERY":
            self._note(phase, "none", grew)
        elif self.ended:
            self._note(phase, "ended_earlier", grew)
        elif self.arm == "STATIC_RL" and phase != "before_execution":
            self._note(phase, "masked", grew)
        elif self.arm.startswith("DYNAMIC_FLAT"):
            self._flat(phase, grew)
        elif self.arm == "DYNAMIC_FIXED":
            self._fixed(phase, grew)
        else:
            self._policy(phase, grew)
        self.nav_seconds += time.perf_counter() - began

    def _policy(self, phase: str, grew: bool) -> None:
        limit = plan.FOLLOW_CAP if self.arm == "STATIC_RL" else plan.TRIGGER_CAP
        depth = 0
        while True:
            follows = self._follows()
            if self.follows >= plan.FOLLOW_CAP:
                self.cap_hits["follow_cap"] += 1
                self._note(phase, "follow_cap", grew)
                return
            if depth >= limit:
                self.cap_hits["trigger_cap"] += 1
                self._note(phase, "trigger_cap", grew)
                return
            actions = [{"edge": None, "kind": "SKIP", "piece": ""}, {"edge": None, "kind": "END", "piece": ""}] + follows
            for key, blocked in self._blocked.items():
                if blocked:
                    self.cap_hits[key] += 1
            contexts = self.contexts(actions)
            scored = policy.score_step(actions, contexts, self.state(depth, actions), self.weights)
            choice = policy.choose_action(scored, actions, self.rng)
            self.candidates_scored += len(actions)
            self.decisions += 1
            for position, value in enumerate(choice["grad_category"]):
                self.grad_category[position] += float(value)
            for position, value in enumerate(choice["grad_candidate"]):
                self.grad_candidate[position] += float(value)
            action = actions[choice["index"]]
            categories = [{"name": item["name"], "probability": round(item["probability"], 6)} for item in scored["categories"]]
            if action["kind"] == "FOLLOW":
                self._commit(action)
                self._note(phase, "FOLLOW", grew, action["edge"]["relation"], choice["probability"], len(actions), categories)
                depth += 1
                continue
            if action["kind"] == "END":
                self.ended = True
                self.ended_at = self.trigger_count
            else:
                self.skips += 1
            self._note(phase, action["kind"], grew, "", choice["probability"], len(actions), categories)
            return

    def _structure(self, node: str) -> int:
        return sum(1 for edge in self.outgoing.get(node, []) if edge["relation"] in STRUCTURE)

    def _fixed(self, phase: str, grew: bool) -> None:
        for _ in range(plan.TRIGGER_CAP):
            follows = self._follows()
            if not follows:
                kind = "follow_cap" if self.follows >= plan.FOLLOW_CAP else "no_legal"
                if kind == "follow_cap":
                    self.cap_hits["follow_cap"] += 1
                self._note(phase, kind, grew)
                return
            self.candidates_scored += len(follows)
            follows.sort(key=lambda row: (RELATION_RANK[row["edge"]["relation"]], -self._structure(row["edge"]["dst"]), -int(row["edge"].get("evidence") or 0), row["edge"]["id"]))
            action = follows[0]
            self._commit(action)
            self._note(phase, "FOLLOW", grew, action["edge"]["relation"], None, len(follows) + 1)
            if action["piece"].strip():
                self.skips += 1
                self._note(phase, "SKIP", grew)
                return
        self.cap_hits["trigger_cap"] += 1
        self._note(phase, "trigger_cap", grew)

    def flat_candidates(self) -> list[dict[str, Any]]:
        feedback_action = str(self.feedback.get("action") or "") if self.feedback else ""
        rows = []
        for case_id in sorted(self.cards):
            if case_id in self.cases:
                continue
            tools = self.index.card_tools(case_id)
            hit = 1.0 if feedback_action and feedback_action in tools else 0.0
            score = self.index.card_direct(self.task_id, case_id) + 0.5 * self.index.card_twohop(self.task_id, case_id) + 0.5 * hit
            rows.append({"id": case_id, "node": "case:" + case_id, "score": score})
        for app in sorted(self.apps):
            for tool_id in sorted(self.index.app_tools.get(app) or []):
                if tool_id in self.tools:
                    continue
                hit = 1.0 if tool_id == feedback_action else 0.0
                rows.append({"id": tool_id, "node": "tool:" + tool_id, "score": self.index.tool(self.task_id, tool_id) + 0.5 * hit})
        rows.sort(key=lambda row: (-row["score"], row["id"]))
        return rows

    def _flat(self, phase: str, grew: bool) -> None:
        rows = self.flat_candidates()
        self.flat_scanned += len(rows)
        if not rows or rows[0]["score"] <= 0:
            self.skips += 1
            self._note(phase, "SKIP", grew)
            return
        floor = plan.FLAT_RELATIVE * rows[0]["score"]
        taken = 0
        for row in rows:
            if row["score"] < floor or row["score"] <= 0:
                break
            if taken >= plan.TRIGGER_CAP:
                self.cap_hits["trigger_cap"] += 1
                break
            if self.follows >= plan.FOLLOW_CAP:
                self.cap_hits["follow_cap"] += 1
                break
            if row["node"].startswith("case:") and len(self.cases) >= plan.CASE_CAP:
                self.cap_hits["case_cap"] += 1
                continue
            piece, fits = self._piece(row["node"])
            if not fits or not piece:
                self.cap_hits["text_cap"] += 1
                continue
            self.follows += 1
            self.flat_items += 1
            taken += 1
            self._deliver(row["node"], piece)
            self._note(phase, "FLAT_ITEM", grew, row["node"].split(":", 1)[0])
        self.skips += 1
        self._note(phase, "SKIP", grew)

    def _note(self, phase: str, kind: str, grew: bool, relation: str = "", probability: float | None = None, legal: int | None = None, categories: list[dict[str, Any]] | None = None) -> None:
        self.log.append(
            {
                "categories": categories or [],
                "characters": self.characters(),
                "feedback_action": None if not self.feedback else self.feedback["action"],
                "feedback_success": None if not self.feedback else bool(self.feedback["success"]),
                "follows": self.follows,
                "frontier_grew": grew,
                "kind": kind,
                "legal_count": legal,
                "phase": phase,
                "probability": probability,
                "relation": relation,
                "trigger": self.trigger_count,
            }
        )

    def public_summary(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "called_actions": list(self.called),
            "candidates_scored": self.candidates_scored,
            "cap_hits": dict(self.cap_hits),
            "cases": list(self.cases),
            "characters": self.characters(),
            "decisions": self.decisions,
            "delivery_sha256": sha_text(self.prompt_text()),
            "ended": self.ended,
            "ended_at_trigger": self.ended_at,
            "feature_task_id": self.feature_task_id,
            "flat_items": self.flat_items,
            "flat_scanned": self.flat_scanned,
            "follows": self.follows,
            "frontier_grew": self.frontier_grew,
            "grad_candidate": list(self.grad_candidate),
            "grad_category": list(self.grad_category),
            "nav_seconds": round(self.nav_seconds, 4),
            "nodes_opened": len(self.opened) - 2,
            "skips": self.skips,
            "text_cap": self.text_cap,
            "tools": list(self.tools),
            "trigger_log": list(self.log),
            "triggers": self.trigger_count,
        }


def bind(holder: dict[str, Any]) -> None:
    from experiments.code.recoma.react_controller import AppworldReactController

    if not hasattr(bind, "original"):
        bind.original = AppworldReactController.next_step_and_action_input
    original = bind.original

    def with_note(self: Any, state: Any, last_child: Any) -> tuple[Any, str]:
        kind, prompt = original(self, state, last_child)
        holder["turn_chars"].append(len(holder["text"]))
        return kind, prompt + "\n\n" + holder["text"] + "\n"

    AppworldReactController.next_step_and_action_input = with_note


def unbind() -> None:
    if hasattr(bind, "original"):
        from experiments.code.recoma.react_controller import AppworldReactController

        AppworldReactController.next_step_and_action_input = bind.original
