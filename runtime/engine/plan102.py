from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import env87
import layouts

V2PLAN = env87.v2("plan")
OUT = env87.OUT
FORM = env87.FORM
CATS = ("SP", "VE", "AM", "GM")
CAT_APPS: dict[str, tuple[str, ...]] = {
    "SP": ("spotify",),
    "VE": ("venmo",),
    "AM": ("amazon",),
    "GM": ("gmail",),
}
ARMS = ("R", "NO_QUERY", "C0", "BX", "B", "L", "E")
ARM_LOOP = {arm: "TC_RL_C1" for arm in ARMS}
ARM_LOOP["NO_QUERY"] = "NO_QUERY"
ARM_DELIVERY = {arm: "relation" for arm in ARMS}
EPS = 0
CONTRACT = "gap137"


def is_forbidden_task(task_id):
    return task_id not in registered_tasks()


SAMPLE_SALT = "appworld-joint-dual-103-relation-sample-20261214"
SEED_SALT = "appworld-joint-dual-103-relation-seed-20261214"
ZERO_SHARED_SEED_SALT = "appworld-joint-dual-103-zero-shared-20261214"

DEFAULT_EPS = 0.1
LEARNING_RATE = V2PLAN.LEARNING_RATE
CHARS_PER_TOKEN = 4.0  # v3: T = graph-delivery chars / 4
PRICE_INPUT = V2PLAN.PRICE_INPUT
PRICE_OUTPUT = V2PLAN.PRICE_OUTPUT
NODE_PENALTY = 0.01  # #104b: one third of v3 (0.03)
TOKEN_PENALTY_DENOM = 60000.0  # #104b: three times v3 (20000), i.e. one third of the token term
PENALTY_CAP = 0.5

def legacy_reward_104b(checker: float, n_unique_nodes: float, t_graph_tokens: float) -> float:
    """#104b reward, kept for logging/comparison only (never used for the update in #105)."""
    penalty = min(PENALTY_CAP, NODE_PENALTY * float(n_unique_nodes) + float(t_graph_tokens) / TOKEN_PENALTY_DENOM)
    return float(checker) - penalty


def usd(prompt: float, completion: float) -> float:
    return prompt / 1e6 * PRICE_INPUT + completion / 1e6 * PRICE_OUTPUT


def tasklists_dir() -> Path:
    return OUT / "tasklists"


def load_tasklist(cat: str) -> list[dict[str, Any]]:
    path = tasklists_dir() / (cat + ".json")
    body = json.loads(path.read_text(encoding="utf-8"))
    return list(body["tasks"])


def all_task_ids() -> tuple[str, ...]:
    ids: list[str] = []
    for cat in CATS:
        ids.extend(item["task_id"] for item in load_tasklist(cat))
    return tuple(dict.fromkeys(ids))


def registered_tasks() -> tuple[str, ...]:
    return all_task_ids()


def cat_dir(cat: str) -> Path:
    return OUT / cat


def graph_path(cat: str) -> Path:
    return cat_dir(cat) / "graph_state.json"


def weights_path(cat: str) -> Path:
    return cat_dir(cat) / "weights.json"


def task_record_path(cat: str, task_id: str) -> Path:
    return cat_dir(cat) / "tasks" / (task_id + ".json")


def sample_seed(cat: str, task_id: str, arm: str) -> int:
    """ZERO_NODE and ZERO_REL share one seed; others are arm-specific."""
    if arm in {"ZERO_NODE", "ZERO_REL"}:
        key = "{0}:{1}:{2}".format(ZERO_SHARED_SEED_SALT, cat, task_id)
    else:
        key = "{0}:{1}:{2}:{3}".format(SAMPLE_SALT, cat, task_id, arm)
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def episode_id(cat: str, task_id: str, arm: str) -> str:
    return "d105_{0}_{1}_{2}".format(cat.lower(), arm.lower(), task_id)


def arm_job(cat: str, task_id: str, arm: str, order: int, graph_snapshot: str, weights_snapshot: str) -> dict[str, Any]:
    if is_forbidden_task(task_id):
        raise RuntimeError("forbidden task: " + task_id)
    loop_arm = ARM_LOOP[arm]
    explore = "c1" if arm in {"ZERO_NODE", "ZERO_REL", "RL_REL"} else "none"
    eps = EPS if explore == "c1" else 0.0
    return {
        "arm": loop_arm,
        "arm_label": arm,
        "cat": cat,
        "delivery_mode": ARM_DELIVERY[arm],
        "episode_id": episode_id(cat, task_id, arm),
        "explore_mode": explore,
        "graph_path": graph_snapshot,
        "order": order,
        "sample_seed": sample_seed(cat, task_id, arm),
        "task_id": task_id,
        "weights_path": weights_snapshot if arm == "RL_REL" else None,
        "eps": eps,
        "contract": CONTRACT,
    }


def separate_end_credit():
    return True
