"""#98 exploration: all-legal mix with destination + category visit rarity.

π_beh = (1-ε) π_θ + ε q
q(FOLLOW dst) ∝ 1/(1+visit_dst) * 1/(1+visit_category)
q(SKIP/END) = mean of FOLLOW weights (or 1)

Score-function uses mix_factor = (1-ε)π_θ(a)/π_beh(a) so the sampled
probability matches the REINFORCE behavior log-prob. ε→0 recovers π_θ.
No tool-target reward; no off-policy PPO.
"""

from __future__ import annotations

import math
from typing import Any

import env87

V2 = env87.v2("policy")

EPS_DEFAULT = 0.25


class VisitBook:
    def __init__(self) -> None:
        self.dst_counts: dict[str, int] = {}
        self.cat_counts: dict[str, int] = {}
        self._frozen_dst: dict[str, int] | None = None
        self._frozen_cat: dict[str, int] | None = None
        self.episode_dst: list[str] = []
        self.episode_cat: list[str] = []

    def begin_group(self) -> None:
        self._frozen_dst = dict(self.dst_counts)
        self._frozen_cat = dict(self.cat_counts)
        self.episode_dst = []
        self.episode_cat = []

    def end_group(self) -> None:
        for node in self.episode_dst:
            self.dst_counts[node] = self.dst_counts.get(node, 0) + 1
        for cat in self.episode_cat:
            self.cat_counts[cat] = self.cat_counts.get(cat, 0) + 1
        self.episode_dst = []
        self.episode_cat = []
        self._frozen_dst = None
        self._frozen_cat = None

    def note_open(self, node: str, category: str | None = None) -> None:
        if node:
            self.episode_dst.append(node)
        if category:
            self.episode_cat.append(category)

    def snapshot(self) -> tuple[dict[str, int], dict[str, int]]:
        dst = self._frozen_dst if self._frozen_dst is not None else self.dst_counts
        cat = self._frozen_cat if self._frozen_cat is not None else self.cat_counts
        return dict(dst), dict(cat)

    def reset_episode_buffer(self) -> None:
        self.episode_dst = []
        self.episode_cat = []


def q_weights(actions: list[dict[str, Any]], dst_counts: dict[str, int], cat_counts: dict[str, int]) -> list[float]:
    follow_w: list[float | None] = []
    for action in actions:
        if action["kind"] == "FOLLOW":
            dst = str(action["edge"]["dst"])
            cat = V2.category_of(action)
            follow_w.append((1.0 / (1.0 + float(dst_counts.get(dst, 0)))) * (1.0 / (1.0 + float(cat_counts.get(cat, 0)))))
        else:
            follow_w.append(None)
    mean_f = (
        sum(w for w in follow_w if w is not None) / max(1, sum(1 for w in follow_w if w is not None))
        if any(w is not None for w in follow_w)
        else 1.0
    )
    weights = [float(w) if w is not None else float(mean_f) for w in follow_w]
    total = sum(weights)
    if total <= 0:
        return [1.0 / len(actions)] * len(actions)
    return [w / total for w in weights]


def mix_probs(pi: list[float], q: list[float], eps: float) -> list[float]:
    if eps <= 0:
        return list(pi)
    if eps >= 1:
        return list(q)
    mixed = [(1.0 - eps) * a + eps * b for a, b in zip(pi, q)]
    total = sum(mixed)
    return [x / total for x in mixed]


def coverage_stats(
    actions: list[dict[str, Any]],
    pi: list[float],
    mixed: list[float],
    dst_counts: dict[str, int],
    cat_counts: dict[str, int],
) -> dict[str, Any]:
    follow_idx = [i for i, a in enumerate(actions) if a["kind"] == "FOLLOW"]
    rare = []
    for i in follow_idx:
        dst = str(actions[i]["edge"]["dst"])
        cat = V2.category_of(actions[i])
        rare.append((dst, cat, dst_counts.get(dst, 0), cat_counts.get(cat, 0), pi[i], mixed[i]))
    rare.sort(key=lambda row: (row[2] + row[3], row[2]))
    return {
        "n_follow": len(follow_idx),
        "mean_pi_follow": sum(pi[i] for i in follow_idx) / max(1, len(follow_idx)),
        "mean_mix_follow": sum(mixed[i] for i in follow_idx) / max(1, len(follow_idx)),
        "p_end_pi": next((pi[i] for i, a in enumerate(actions) if a["kind"] == "END"), 0.0),
        "p_end_mix": next((mixed[i] for i, a in enumerate(actions) if a["kind"] == "END"), 0.0),
        "lowest_count_boosts": [
            {
                "dst": dst,
                "category": cat,
                "dst_count": dc,
                "cat_count": cc,
                "pi": round(p, 6),
                "mix": round(m, 6),
                "ratio": round(m / p, 4) if p > 0 else None,
            }
            for dst, cat, dc, cc, p, m in rare[:5]
        ],
    }


def choose_mixed(
    scored: dict[str, Any],
    actions: list[dict[str, Any]],
    rng: Any,
    dst_counts: dict[str, int],
    cat_counts: dict[str, int],
    eps: float,
    policy: Any,
) -> dict[str, Any]:
    pi = list(scored["probability"])
    if min(pi) <= 0.0 or any(math.isnan(x) for x in pi):
        raise RuntimeError("a legal action has zero probability under π_θ")
    q = q_weights(actions, dst_counts, cat_counts)
    mixed = mix_probs(pi, q, eps)
    if min(mixed) <= 0.0 or abs(sum(mixed) - 1.0) > 1e-8:
        raise RuntimeError("illegal mixture probabilities")
    u = rng.random()
    cum = 0.0
    picked = len(mixed) - 1
    for index, value in enumerate(mixed):
        cum += value
        if u <= cum:
            picked = index
            break
    base = policy.gradient_for(scored, actions, picked)
    factor = 1.0 if eps <= 0 else ((1.0 - eps) * pi[picked] / mixed[picked])
    return {
        "index": picked,
        "probability": mixed[picked],
        "pi_probability": pi[picked],
        "q_probability": q[picked],
        "mix_probs": mixed,
        "mix_factor": factor,
        "grad_category": [factor * g for g in base["grad_category"]],
        "grad_candidate": [factor * g for g in base["grad_candidate"]],
        "eps": eps,
        "coverage": coverage_stats(actions, pi, mixed, dst_counts, cat_counts),
    }


def log_probability_mixed(mix_prob: float) -> float:
    return math.log(mix_prob)
