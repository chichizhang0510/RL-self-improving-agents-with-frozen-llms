from typing import Any
import observe

def _line(action: str, slot: dict[str, int]) -> str:
    return "{0} first:{1} success:{2} failure:{3} unknown:{4}".format(action, slot["first_index"], slot["success"], slot["failure"], slot["unknown"])


def _compact_one(card: dict[str, Any], apps: set[str], budget: int) -> dict[str, Any]:
    summary = observe.summarize(card, apps)
    header = [
        "[Case {0}]".format(summary["case_id"]),
        "Source: {0}".format(summary["source"]),
        "Episode outcome: {0}".format(summary["episode_outcome"]),
        "Matched calls: {0}".format(summary["matched_calls"]),
        "Other-app calls omitted: {0}".format(summary["other_app_calls"]),
        "Repeated calls collapsed: {0}".format(summary["matched_calls"] - len(summary["distinct_actions"])),
        "Distinct actions:",
    ]
    kept: list[str] = []
    body = "\n".join(header)
    for action in summary["distinct_actions"]:
        trial = body + "\n" + _line(action, summary["counts"][action])
        if len(trial) > budget and kept:
            break
        if len(trial) > budget and not kept:
            break
        kept.append(action)
        body = trial
    dropped = [action for action in summary["distinct_actions"] if action not in kept]
    if dropped:
        note = "Dropped distinct actions: {0}".format(len(dropped))
        if len(body) + 1 + len(note) <= budget:
            body = body + "\n" + note
    return {
        "budget_truncated": bool(dropped),
        "dropped_actions": dropped,
        "episode_outcome": summary["episode_outcome"],
        "kept_actions": kept,
        "other_app_calls": summary["other_app_calls"],
        "repeated_calls_collapsed": summary["matched_calls"] - len(summary["distinct_actions"]),
        "source": summary["source"],
        "text": body,
    }
