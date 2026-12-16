"""Portable 140b joint navigation policy over an already visible frontier.

Callers provide deduplicated legal actions in sampling order. Each action is
a mapping with kind SKIP, END or FOLLOW. FOLLOW carries an edge with relation
and dst (e.g. "app:music"). Aligned context mappings contain the numeric
features in BASE, goal (task overlap), node_tokens and read (whether any
associated tool has been read). Supply already filtered token sets and
decision-time observations only. No simulator or model client is needed.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from typing import Iterable, Mapping, Sequence

from .learning import VectorMap

CATEGORIES = ("skip", "end", "tool_entry", "memory_entry", "call_association",
              "field", "call_order", "called_case", "other")
STATE = ("trigger_depth", "follow_frac", "text_frac", "feedback_seen",
         "feedback_failure", "trigger_index", "best_task_rel")
BASE = ("bias", "task_rel", "task_twohop", "task_rank", "card_passed", "card_failed",
        "edge_success_rate", "feedback_same_tool", "feedback_same_app", "feedback_in_card",
        "feedback_fail_x_hit", "already_called", "opened_has_action",
        "opened_action_succeeded", "card_redundancy", "piece_cost")
RELATIONS = {
    "task_mentions_app": "tool_entry", "schema_tool": "tool_entry",
    "memory_episode": "memory_entry", "call_association": "call_association",
    "recorded_field_transfer": "field", "verified_field_source": "field",
    "episode_call_order": "call_order", "episode_called_tool": "called_case",
    "observed_recovery": "called_case",
}
N_CANDIDATE = len(BASE) + 2 * 256 + 64 + 4
N_CATEGORY = 4 + len(CATEGORIES) * (1 + len(STATE)) + 64 + 32


def zeros() -> dict[str, list[float]]:
    """Use the checkpoint layout, including the unused 30-coordinate gate."""
    return {"candidate": [0.0] * N_CANDIDATE, "category": [0.0] * N_CATEGORY,
            "gate": [0.0] * 30}


def category_of(action: Mapping) -> str:
    """Map each legal action to the feature slot used in the study."""
    if action.get("end_after_credit"):
        return "other"
    kind = action["kind"]
    if kind in ("SKIP", "END"):
        return kind.lower()
    if kind != "FOLLOW":
        raise ValueError(f"unsupported navigation action {kind!r}")
    return RELATIONS.get(action["edge"]["relation"], "other")


def _hashed(left, right, width, salt):
    """Normalized signed pair hashing, with order fixed across processes."""
    out = [0.0] * width
    if not left or not right:
        return out
    scale = 1.0 / math.sqrt(len(left) * len(right))
    for x in sorted(left):
        for y in sorted(right):
            key = "\x1f".join((salt, x, y)).encode("utf-8")
            h = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
            out[h % width] += scale if (h >> 40) & 1 else -scale
    return out


def category_features(name, members, state, task_tokens=(), feedback_tokens=()):
    """Encode category identity, count, candidate maxima and state interactions."""
    if not members or name not in CATEGORIES:
        raise ValueError("category must be nonempty and known")
    identity = [float(k == name) for k in CATEGORIES]
    row = [1.0] + identity + [
        math.log1p(len(members)) / math.log1p(100),
        max(v[1] for v in members),
        max(max(v[7], v[9]) for v in members),
    ]
    for k in STATE:
        row.extend(float(state.get(k, 0)) * bit for bit in identity)
    return (row + _hashed(set(task_tokens), {name}, 64, "category")
            + _hashed(set(feedback_tokens), {name}, 32, "fb_category"))


def _candidate(action, ctx, rank, size, task, feedback):
    if action["kind"] != "FOLLOW":
        return [1.0] + [0.0] * (N_CANDIDATE - 1)
    edge = action["edge"]
    base = [1.0] + [float(ctx.get(k, 0.0)) for k in BASE[1:]]
    if isinstance(edge.get("success_rate"), (float, int)):
        base[BASE.index("edge_success_rate")] = float(edge["success_rate"])
    if "piece_len" in ctx:
        base[-1] = min(1.0, ctx["piece_len"] / 1000.0)

    goal = float(ctx.get("goal", 0.0))
    if edge.get("condition_match"):
        base[BASE.index("feedback_fail_x_hit")] = 1.0
    tokens = set(ctx.get("node_tokens", ()))
    visible = _hashed(task, tokens, 256, "pair")
    read = visible if ctx.get("read") else [0.0] * 256
    fb = _hashed(feedback, tokens, 64, "fb_cand")
    index = [rank / max(1, size - 1), 1.0 / size, float(rank == 0), goal]
    return base + visible + read + fb + index


def _dot(weights, row):
    if len(weights) != len(row):
        raise ValueError("weight and feature dimensions differ")
    return math.fsum(w * x for w, x in zip(weights, row) if x)


def score_step(actions: Sequence[Mapping], contexts: Sequence[Mapping], state: Mapping,
               weights: VectorMap, *, task_tokens: Iterable[str] = (),
               feedback_tokens: Iterable[str] = (), before_read: bool = True) -> dict:
    """Score all actions under one softmax and return their feature matrices.

    The log-count correction divides the prior mass within each category.
    Until the first renderable read, FOLLOW gets an additional factor of 8.
    Set before_read=False on subsequent decisions. The returned probability
    already includes that adjustment and is the actual sampling distribution.
    """
    if len(actions) != len(contexts) or not actions:
        raise ValueError("a nonempty set of actions and aligned contexts is required")
    task, feedback = set(task_tokens), set(feedback_tokens)
    groups = defaultdict(list)
    for j, action in enumerate(actions):
        groups[category_of(action)].append(j)
    xf, xc = [None] * len(actions), [None] * len(actions)
    for name, indices in groups.items():
        size = len(indices)
        for rank, i in enumerate(indices):
            xf[i] = _candidate(actions[i], contexts[i], rank, size, task, feedback)
        shared = category_features(name, [xf[i] for i in indices], state, task, feedback)
        for i in indices:
            xc[i] = shared
    edges = [a.get("edge") or {} for a in actions]
    return score_features(xf, xc, [category_of(a) for a in actions], weights,
                          before_read=before_read,
                          destinations=[e.get("dst", "") for e in edges],
                          condition_matches=[e.get("condition_match", False) for e in edges])


def score_features(xf: Sequence, xc: Sequence, categories: Sequence[str],
                   weights: VectorMap, *, before_read: bool = True,
                   destinations=None, condition_matches=None, goals=None) -> dict:
    """Replay scoring from one candidate row and one category row per action.

    For the initial choice the only FOLLOW destinations are app and case
    nodes. For deeper actions supply destination labels with prefixes such
    as tool: or case:, and flags for condition matches. Goal similarity
    occupies the last candidate coordinate unless supplied explicitly.
    """
    n = len(categories)
    if not n or len(xf) != n or len(xc) != n:
        raise ValueError("unaligned policy features")
    if destinations is None:
        destinations = ["case:" if c == "memory_entry" else "app:" if c == "tool_entry"
                        else "" for c in categories]
    if condition_matches is None:
        condition_matches = [False] * n
    if goals is None:
        goals = [v[-1] for v in xf]
    if any(len(x) != n for x in (destinations, condition_matches, goals)):
        raise ValueError("unaligned navigation metadata")
    groups = defaultdict(list)
    for i, name in enumerate(categories):
        if name not in CATEGORIES:
            raise ValueError(f"unknown action category {name!r}")
        groups[name].append(i)
    logits = []
    for i, name in enumerate(categories):
        bonus = 0.0
        if destinations[i].startswith("case:"):
            bonus = 8.0 * (goals[i] - 0.5)
        elif destinations[i].startswith("tool:"):
            bonus = 2.0 * (xf[i][1] - 0.5)
        if condition_matches[i]:
            bonus += 2.0
        logit = _dot(weights["candidate"], xf[i]) + _dot(weights["category"], xc[i])
        logits.append(logit + bonus - math.log(len(groups[name])))

    peak = max(logits)
    masses = [math.exp(x - peak) for x in logits]
    total = sum(masses)
    probs = [m / total for m in masses]
    if before_read and n > 2:
        masses = [p * (8 if dest else 1) for dest, p in zip(destinations, probs)]
        total = math.fsum(masses)
        probs = [m / total for m in masses]
    if not all(math.isfinite(p) and p > 0 for p in probs):
        raise ValueError("each legal action must have a finite positive probability")
    return {"probability": probs, "xf": xf, "xc": xc,
            "categories": [{"name": name,
                            "probability": math.fsum(probs[i] for i in groups[name])}
                           for name in CATEGORIES if name in groups]}


def gradient_for(scored: Mapping, picked: int) -> dict[str, list[float]]:
    """Gradient of log probability for the action at index picked."""
    probs = scored["probability"]
    if not 0 <= picked < len(probs):
        raise IndexError("selected action out of range")

    def gradient(rows):
        return [v - math.fsum(p * x for p, x in zip(probs, col))
                for v, col in zip(rows[picked], zip(*rows))]

    return {"candidate": gradient(scored["xf"]), "category": gradient(scored["xc"])}


def choose_action(scored: Mapping, rng) -> int:
    """Draw a legal action index with a supplied random.Random instance."""
    u = rng.random()
    cumulative = 0.0
    for i, p in enumerate(scored["probability"]):
        cumulative += p
        if u <= cumulative:
            return i
    return len(scored["probability"]) - 1
