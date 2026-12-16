"""Public summary of a case, built only for cases the navigator has opened.

The summary uses the audit card's action name, call outcome, source, and
episode outcome. It does not read parameter values, responses, or the current
task's hidden feedback.
"""

from __future__ import annotations

from typing import Any


def _outcome(value: object) -> str:
    if value in {"success", "failure"}:
        return str(value)
    return "unknown"


def summarize(card: dict[str, Any], apps: set[str]) -> dict[str, Any]:
    matched = []
    other = 0
    for index, step in enumerate(card.get("steps") or []):
        if not isinstance(step, dict) or not step.get("action"):
            continue
        action = str(step["action"])
        app = action.split(".", 1)[0]
        if apps and app not in apps:
            other += 1
            continue
        matched.append({"action": action, "call_outcome": _outcome(step.get("call_outcome")), "index": index})
    counts: dict[str, dict[str, int]] = {}
    distinct: list[str] = []
    for row in matched:
        slot = counts.get(row["action"])
        if slot is None:
            slot = {"failure": 0, "first_index": row["index"], "success": 0, "unknown": 0}
            counts[row["action"]] = slot
            distinct.append(row["action"])
        slot[row["call_outcome"]] += 1
    episode = card.get("episode_outcome")
    if episode not in {"passed", "failed"}:
        episode = "unknown"
    return {
        "case_id": str(card.get("case_id") or ""),
        "counts": counts,
        "distinct_actions": distinct,
        "episode_outcome": episode,
        "matched_calls": len(matched),
        "other_app_calls": other,
        "source": card.get("source"),
    }


def opened(case_ids: list[str], cards: dict[str, Any], apps: set[str]) -> list[dict[str, Any]]:
    rows = []
    for case_id in case_ids:
        card = cards.get(case_id)
        if isinstance(card, dict):
            rows.append(summarize(card, apps))
    return rows
