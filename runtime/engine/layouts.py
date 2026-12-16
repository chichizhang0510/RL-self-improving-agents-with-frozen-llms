"""#99 C1-only layout (frozen #98 C1 method; no C2)."""

from __future__ import annotations

from typing import Any

import features_c1
import policy_c1

LAYOUTS = {
    "C1": {"features": features_c1, "policy": policy_c1, "label": "full V/R/F/I/C/FC from #98"},
}


def for_algo(algo: str) -> dict[str, Any]:
    if algo not in LAYOUTS:
        raise KeyError("unknown layout algo: " + algo)
    return LAYOUTS[algo]


def for_arm(arm: str, seed: int | None = None) -> dict[str, Any]:
    if arm in {"TC_RL_C1", "C1_ZERO", "NO_QUERY", "DYNAMIC_FLAT", "TOOL_ONLY", "MEMORY_ONLY", "TC_ZERO"}:
        return LAYOUTS["C1"]
    raise KeyError("arm layout: " + arm)


def dims() -> dict[str, dict[str, int]]:
    body = LAYOUTS["C1"]
    return {
        "C1": {
            "candidate": len(body["policy"].CANDIDATE_FEATURES),
            "category": len(body["policy"].CATEGORY_FEATURES),
            "pair": body["features"].PAIR_BUCKETS,
            "feedback": body["features"].FEEDBACK_BUCKETS,
            "category_buckets": body["features"].CATEGORY_BUCKETS,
            "fb_category": body["features"].FEEDBACK_CATEGORY_BUCKETS,
        }
    }
