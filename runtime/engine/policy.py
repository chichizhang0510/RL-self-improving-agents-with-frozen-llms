"""Hierarchical softmax over SKIP, END and existing graph edges.

Category layer: which kind of action (skip this trigger, end querying for the
episode, or follow one relation family). Candidate layer: which edge inside
the chosen family. Features available before a node is opened come from edge
metadata, the card index and public documentation. Features from read content
come only from cards already opened in this episode. There is no fixed prior:
zero weights give a uniform category choice and a uniform edge choice.
"""

from __future__ import annotations

import math
import random
from typing import Any

CATEGORY_NAMES = ("skip", "end", "tool_entry", "memory_entry", "call_association", "field", "call_order", "called_case", "other")
STATE_NAMES = ("trigger_depth", "follow_frac", "text_frac", "feedback_seen", "feedback_failure", "trigger_index", "best_task_rel")
CATEGORY_FEATURES = (
    "bias",
    *CATEGORY_NAMES,
    "log_count",
    "max_task_rel",
    "max_feedback_hit",
    *tuple("{0}_x_{1}".format(category, state) for state in STATE_NAMES for category in CATEGORY_NAMES),
)
CANDIDATE_FEATURES = (
    "bias",
    "task_rel",
    "task_twohop",
    "task_rank",
    "card_passed",
    "card_failed",
    "edge_success_rate",
    "feedback_same_tool",
    "feedback_same_app",
    "feedback_in_card",
    "feedback_fail_x_hit",
    "already_called",
    "opened_has_action",
    "opened_action_succeeded",
    "card_redundancy",
    "piece_cost",
)
TASK_FEATURES = ("task_rel", "task_twohop", "task_rank")


def zeros() -> dict[str, list[float]]:
    return {"candidate": [0.0] * len(CANDIDATE_FEATURES), "category": [0.0] * len(CATEGORY_FEATURES)}


def softmax(scores: list[float]) -> list[float]:
    peak = max(scores)
    shifted = [math.exp(score - peak) for score in scores]
    total = sum(shifted)
    return [item / total for item in shifted]


def _dot(weights: list[float], values: list[float]) -> float:
    return sum(weight * value for weight, value in zip(weights, values))


def category_of(action: dict[str, Any]) -> str:
    if action["kind"] == "SKIP":
        return "skip"
    if action["kind"] == "END":
        return "end"
    relation = action["edge"]["relation"]
    if relation in {"task_mentions_app", "schema_tool"}:
        return "tool_entry"
    if relation == "memory_episode":
        return "memory_entry"
    if relation == "call_association":
        return "call_association"
    if relation == "recorded_field_transfer":
        return "field"
    if relation == "episode_call_order":
        return "call_order"
    if relation == "episode_called_tool":
        return "called_case"
    return "other"


def candidate_features(action: dict[str, Any], context: dict[str, Any]) -> list[float]:
    """`context` keys: index, task_query_id, feedback, called, opened_counts, opened_actions, piece_len, rank."""
    values = dict.fromkeys(CANDIDATE_FEATURES, 0.0)
    values["bias"] = 1.0
    edge = action.get("edge") or {}
    node = str(edge.get("dst") or "")
    kind, _, name = node.partition(":")
    index = context["index"]
    task = context["task_query_id"]
    values["task_rel"] = index.node(task, node)
    values["task_rank"] = float(context.get("rank", 0.0))
    feedback = context.get("feedback") or None
    feedback_action = str(feedback.get("action") or "") if feedback else ""
    failure = 1.0 if feedback and not feedback.get("success") else 0.0
    rate = edge.get("success_rate")
    values["edge_success_rate"] = float(rate) if isinstance(rate, (int, float)) else 0.0
    opened_counts = context.get("opened_counts") or {}
    tools: list[str] = []
    if kind == "case":
        values["task_twohop"] = index.card_twohop(task, name)
        outcome = index.card_outcome(name)
        values["card_passed"] = 1.0 if outcome == "passed" else 0.0
        values["card_failed"] = 1.0 if outcome == "failed" else 0.0
        tools = index.card_tools(name)
        if tools:
            seen = sum(1 for tool_id in tools if tool_id in opened_counts)
            values["card_redundancy"] = seen / len(tools)
    elif kind == "tool":
        tools = [name]
    elif kind == "app":
        values["feedback_same_app"] = 1.0 if feedback_action.split(".", 1)[0] == name else 0.0
    if kind == "tool":
        values["feedback_same_tool"] = 1.0 if feedback_action == name else 0.0
        values["feedback_same_app"] = 1.0 if feedback_action and feedback_action.split(".", 1)[0] == name.split(".", 1)[0] else 0.0
        values["already_called"] = 1.0 if name in (context.get("called") or set()) else 0.0
        slot = opened_counts.get(name)
        values["opened_has_action"] = 1.0 if slot else 0.0
        values["opened_action_succeeded"] = 1.0 if slot and int(slot.get("success") or 0) > 0 else 0.0
    if kind == "case" and feedback_action:
        values["feedback_in_card"] = 1.0 if feedback_action in tools else 0.0
    hit = max(values["feedback_same_tool"], values["feedback_in_card"])
    values["feedback_fail_x_hit"] = failure * hit
    values["piece_cost"] = min(1.0, float(context.get("piece_len", 0)) / 1000.0)
    return [values[key] for key in CANDIDATE_FEATURES]


def category_features(name: str, members: list[list[float]], state: dict[str, float]) -> list[float]:
    values = dict.fromkeys(CATEGORY_FEATURES, 0.0)
    values["bias"] = 1.0
    values[name] = 1.0
    values["log_count"] = math.log1p(len(members)) / math.log1p(100.0)
    if name not in {"skip", "end"}:
        rel = CANDIDATE_FEATURES.index("task_rel")
        same = CANDIDATE_FEATURES.index("feedback_same_tool")
        inside = CANDIDATE_FEATURES.index("feedback_in_card")
        values["max_task_rel"] = max(row[rel] for row in members)
        values["max_feedback_hit"] = max(max(row[same], row[inside]) for row in members)
    for key in STATE_NAMES:
        values["{0}_x_{1}".format(name, key)] = float(state[key])
    return [values[key] for key in CATEGORY_FEATURES]


def rank_values(relevance: list[float]) -> list[float]:
    """1.0 for the most task-relevant follow candidate, 0.0 for the least; ties share."""
    if not relevance:
        return []
    ordered = sorted(set(relevance))
    if len(ordered) == 1:
        return [0.0] * len(relevance)
    return [ordered.index(value) / (len(ordered) - 1) for value in relevance]


def score_step(actions: list[dict[str, Any]], contexts: list[dict[str, Any]], state: dict[str, float], weights: dict[str, list[float]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for position, (action, context) in enumerate(zip(actions, contexts)):
        features = candidate_features(action, context) if action["kind"] == "FOLLOW" else [1.0] + [0.0] * (len(CANDIDATE_FEATURES) - 1)
        grouped.setdefault(category_of(action), []).append({"candidate": features, "index": position})
    names = [name for name in CATEGORY_NAMES if name in grouped]
    vectors = [category_features(name, [item["candidate"] for item in grouped[name]], state) for name in names]
    category_probabilities = softmax([_dot(weights["category"], vector) for vector in vectors])
    probability = [0.0] * len(actions)
    local: dict[str, Any] = {}
    for name, category_probability, vector in zip(names, category_probabilities, vectors):
        members = grouped[name]
        local_probabilities = softmax([_dot(weights["candidate"], item["candidate"]) for item in members])
        local[name] = {"features": [item["candidate"] for item in members], "indices": [item["index"] for item in members], "probabilities": local_probabilities}
        for item, local_probability in zip(members, local_probabilities):
            probability[item["index"]] = category_probability * local_probability
    return {
        "categories": [{"name": name, "probability": value, "vector": vector} for name, value, vector in zip(names, category_probabilities, vectors)],
        "grouped": local,
        "probability": probability,
        "state": dict(state),
    }


def _draw(probabilities: list[float], rng: random.Random) -> int:
    draw = rng.random()
    acc = 0.0
    for position, probability in enumerate(probabilities):
        acc += probability
        if draw <= acc:
            return position
    return len(probabilities) - 1


def gradient_for(scored: dict[str, Any], actions: list[dict[str, Any]], picked: int) -> dict[str, Any]:
    chosen_name = category_of(actions[picked])
    names = [item["name"] for item in scored["categories"]]
    chosen = scored["categories"][names.index(chosen_name)]
    grad_category = []
    for dim in range(len(CATEGORY_FEATURES)):
        expected = sum(item["probability"] * item["vector"][dim] for item in scored["categories"])
        grad_category.append(chosen["vector"][dim] - expected)
    group = scored["grouped"][chosen_name]
    local = group["indices"].index(picked)
    grad_candidate = []
    for dim in range(len(CANDIDATE_FEATURES)):
        expected = sum(probability * vector[dim] for probability, vector in zip(group["probabilities"], group["features"]))
        grad_candidate.append(group["features"][local][dim] - expected)
    return {"grad_candidate": grad_candidate, "grad_category": grad_category, "index": picked, "probability": scored["probability"][picked]}


def choose_action(scored: dict[str, Any], actions: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    if min(scored["probability"]) <= 0.0 or any(math.isnan(item) for item in scored["probability"]):
        raise RuntimeError("a legal action has zero probability")
    return gradient_for(scored, actions, _draw(scored["probability"], rng))


def leave_one_out(returns: list[float]) -> list[float]:
    if len(returns) < 2:
        return []
    total = sum(returns)
    count = len(returns) - 1
    return [item - (total - item) / count for item in returns]


def apply_group(weights: dict[str, list[float]], rows: list[dict[str, Any]], learning_rate: float) -> dict[str, Any]:
    usable = [row for row in rows if row.get("reward") is not None and row.get("grad_category") is not None]
    updated = {"candidate": list(weights["candidate"]), "category": list(weights["category"])}
    if len(usable) < 2:
        return {"advantages": [], "delta": 0.0, "update_applied": False, "weights": updated}
    returns = [float(row["reward"]) for row in usable]
    advantages = leave_one_out(returns)
    scale = learning_rate / len(usable)
    for advantage, row in zip(advantages, usable):
        for position, value in enumerate(row["grad_category"]):
            updated["category"][position] += scale * advantage * float(value)
        for position, value in enumerate(row["grad_candidate"]):
            updated["candidate"][position] += scale * advantage * float(value)
    delta = max(abs(a - b) for a, b in zip(updated["category"] + updated["candidate"], weights["category"] + weights["candidate"]))
    return {"advantages": advantages, "delta": delta, "update_applied": True, "weights": updated}


def total_variation(left: list[float], right: list[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(left, right))


def cosine(left: list[float], right: list[float]) -> float:
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return sum(a * b for a, b in zip(left, right)) / norm if norm else 0.0
