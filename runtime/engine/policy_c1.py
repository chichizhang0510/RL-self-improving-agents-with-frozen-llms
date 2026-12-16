"""#98 C1 unified softmax: #87 layout + feedback F + within-category index I.

Sampling uses the same probabilities that enter the REINFORCE score function
(after optional on-policy mix_factor). No PPO; no off-policy correction beyond
the documented ε-mix factor.
"""

from __future__ import annotations

import math
import random
from typing import Any

import env87
import features_c1 as features87

V2 = env87.v2("policy")
V_NAMES = tuple("v_pair_{0}".format(i) for i in range(features87.PAIR_BUCKETS))
R_NAMES = tuple("r_pair_{0}".format(i) for i in range(features87.PAIR_BUCKETS))
F_NAMES = tuple("f_pair_{0}".format(i) for i in range(features87.FEEDBACK_BUCKETS))
I_NAMES = tuple("idx_{0}".format(i) for i in range(features87.INDEX_DIMS))
C_NAMES = tuple("tc_category_{0}".format(i) for i in range(features87.CATEGORY_BUCKETS))
FC_NAMES = tuple("fb_category_{0}".format(i) for i in range(features87.FEEDBACK_CATEGORY_BUCKETS))
CATEGORY_FEATURES = tuple(V2.CATEGORY_FEATURES) + C_NAMES + FC_NAMES
CANDIDATE_FEATURES = tuple(V2.CANDIDATE_FEATURES) + V_NAMES + R_NAMES + F_NAMES + I_NAMES[:-1] + ("goal_similarity",)
BASE_CATEGORY = len(V2.CATEGORY_FEATURES)
BASE_CANDIDATE = len(V2.CANDIDATE_FEATURES)
BLOCKS = {
    "category_v2": (0, BASE_CATEGORY),
    "category_task": (BASE_CATEGORY, BASE_CATEGORY + len(C_NAMES)),
    "category_feedback": (BASE_CATEGORY + len(C_NAMES), len(CATEGORY_FEATURES)),
    "candidate_v2": (0, BASE_CANDIDATE),
    "candidate_visible": (BASE_CANDIDATE, BASE_CANDIDATE + len(V_NAMES)),
    "candidate_read": (BASE_CANDIDATE + len(V_NAMES), BASE_CANDIDATE + len(V_NAMES) + len(R_NAMES)),
    "candidate_feedback": (
        BASE_CANDIDATE + len(V_NAMES) + len(R_NAMES),
        BASE_CANDIDATE + len(V_NAMES) + len(R_NAMES) + len(F_NAMES),
    ),
    "candidate_index": (BASE_CANDIDATE + len(V_NAMES) + len(R_NAMES) + len(F_NAMES), len(CANDIDATE_FEATURES)),
}
_category_of_v2 = V2.category_of
END_AFTER_CATEGORY = "other"  # #105: unused category slot (never offered in #103/#104/#104b logs) reused for END after a delivery


def category_of(action: dict[str, Any]) -> str:
    if action.get("end_after_credit"):
        return END_AFTER_CATEGORY
    relation = (action.get("edge") or {}).get("relation")
    if relation == "observed_recovery":
        return "called_case"
    if relation == "verified_field_source":
        return "field"
    return _category_of_v2(action)
softmax = V2.softmax
leave_one_out = V2.leave_one_out
apply_group = V2.apply_group
rank_values = V2.rank_values


def zeros() -> dict[str, list[float]]:
    return {"candidate": [0.0] * len(CANDIDATE_FEATURES), "category": [0.0] * len(CATEGORY_FEATURES)}


def _merged(members: list[dict[str, Any]]) -> dict[str, Any]:
    kept = min(members, key=lambda action: str(action["edge"]["id"]))
    if len(members) == 1:
        return kept
    rated = [
        (float(action["edge"]["success_rate"]), max(1, int(action["edge"].get("evidence") or 0)))
        for action in members
        if isinstance(action["edge"].get("success_rate"), (int, float))
    ]
    edge = dict(kept["edge"])
    if rated:
        edge["success_rate"] = math.fsum(rate * weight for rate, weight in rated) / sum(weight for _rate, weight in rated)
    edge["merged_edge_ids"] = sorted(str(action["edge"]["id"]) for action in members)
    return dict(kept, edge=edge)


def dedupe(actions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    order: list[tuple[str, str]] = []
    rest = []
    for action in actions:
        if action["kind"] != "FOLLOW":
            rest.append(action)
            continue
        key = (category_of(action), str(action["edge"]["dst"]))
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(action)
    follows = [_merged(grouped[key]) for key in order]
    return rest + follows, len(actions) - len(rest) - len(follows)


def candidate_core(action: dict[str, Any], context: dict[str, Any]) -> list[float]:
    """V2 + V + R + F without index (index filled in score_step)."""
    base = V2.candidate_features(action, context)
    if (action.get("edge") or {}).get("condition_match"):
        base[V2.CANDIDATE_FEATURES.index("feedback_fail_x_hit")] = 1.0
    conditioner = context["conditioner"]
    node = str((action.get("edge") or {}).get("dst") or "")
    visible = conditioner.visible(node)
    gate = conditioner.read_gate(node, context["read_tools"])
    read = [gate * value for value in visible] if gate else [0.0] * len(visible)
    fb = context.get("feedback_tokens") or set()
    feedback = conditioner.feedback_candidate(node, fb)
    return base + list(visible) + read + feedback


def _empty_candidate() -> list[float]:
    return [1.0] + [0.0] * (len(CANDIDATE_FEATURES) - 1)


def _dot(weights: list[float], values: list[float]) -> float:
    return math.fsum(weight * value for weight, value in zip(weights, values) if value)


def score_step(
    actions: list[dict[str, Any]],
    contexts: list[dict[str, Any]],
    state: dict[str, float],
    weights: dict[str, list[float]],
    conditioner: Any,
) -> dict[str, Any]:
    fb = set()
    if contexts:
        fb = set(contexts[0].get("feedback_tokens") or set())
    grouped: dict[str, list[dict[str, Any]]] = {}
    for position, (action, context) in enumerate(zip(actions, contexts)):
        core = candidate_core(action, context) if action["kind"] == "FOLLOW" else None
        grouped.setdefault(category_of(action), []).append({"core": core, "index": position, "kind": action["kind"]})
    names = [name for name in V2.CATEGORY_NAMES if name in grouped]
    vectors = []
    for name in names:
        members = grouped[name]
        base_cands = [(item["core"][:BASE_CANDIDATE] if item["core"] is not None else _empty_candidate()[:BASE_CANDIDATE]) for item in members]
        vectors.append(
            V2.category_features(name, base_cands, state) + conditioner.category(name) + conditioner.feedback_category(name, fb)
        )
    # One global normalization. Correct for larger groups, no extra votes for duplicates.
    features=[None]*len(actions)
    cat=[None]*len(actions)
    logits=[0.]*len(actions)
    for name,vector in zip(names,vectors):
        members=grouped[name]
        for rank,item in enumerate(members):
            j=item['index']
            feat=_empty_candidate() if item['core'] is None else item['core']+features87.index_features(rank,len(members))
            goal=contexts[j]['goal']
            # Replace one order feature with public goal similarity.
            feat[-1]=goal
            features[j],cat[j]=feat,vector
            bonus=0.
            if actions[j]['kind']=='FOLLOW':
                dst=actions[j]['edge']['dst']
                if dst.startswith('case:'):bonus=8*(goal-.5)
                elif dst.startswith('tool:'):bonus=2*(feat[1]-.5)
                if actions[j]['edge'].get('condition_match'):bonus+=2.
            logits[j]=_dot(weights['candidate'],feat)+_dot(weights['category'],vector)+bonus-math.log(len(members))
    probability=softmax(logits)
    return dict(probability=probability,xf=features,xc=cat,
        categories=[dict(name=k,probability=sum(probability[m['index']] for m in grouped[k])) for k in names])

def log_probability(scored,picked):
    return math.log(scored['probability'][picked])

def gradient_for(scored,actions,picked):
    prob=scored['probability']
    def grad(rows):
        return [v-math.fsum(p*x for p,x in zip(prob,col)) for v,col in zip(rows[picked],zip(*rows))]
    return dict(grad_category=grad(scored['xc']),grad_candidate=grad(scored['xf']),index=picked,probability=prob[picked])

def choose_action(scored: dict[str, Any], actions: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    if min(scored["probability"]) <= 0.0 or any(math.isnan(item) for item in scored["probability"]):
        raise RuntimeError("a legal action has zero probability")
    return gradient_for(scored, actions, V2._draw(scored["probability"], rng))


def block_norms(weights: dict[str, list[float]]) -> dict[str, float]:
    rows = {}
    for name, (low, high) in BLOCKS.items():
        part = weights["category" if name.startswith("category") else "candidate"][low:high]
        rows[name] = math.sqrt(math.fsum(value * value for value in part))
    return rows
