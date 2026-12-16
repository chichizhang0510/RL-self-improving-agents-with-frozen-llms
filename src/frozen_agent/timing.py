"""Conditional draft reviews and early warnings in study 140b.

The timing bank stores outcomes of eligible matched comparisons. Its keys
identify an API, an undeclared field and the possible public alternatives.
Reviews and early warnings have separate evidence for the same key.
"""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, Mapping, Sequence

from .learning import advantage


def context_key(api: str, bad: str, links: Iterable[str]) -> str:
    """Identify a gap using field names, without storing argument values."""
    payload = json.dumps([api, bad, sorted(links)], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def value(bank: Iterable[Mapping], kind: str, key: str) -> dict:
    """Return counts and a decision (+1 send, -1 suppress, 0 use default).

    A pass difference takes priority. With no pass differences at all,
    efficiency can break a tie only after at least two joint successes,
    each with a normalized saving strictly beyond 0.025 in one direction.
    """
    data = [x for x in bank if x["kind"] == kind and x["key"] == key]
    net = sum(x["win"] for x in data)
    savings = [x["eff"] for x in data if x["both"]]
    decision = (net > 0) - (net < 0)
    if not any(x["win"] for x in data) and len(savings) >= 2:
        if min(savings) > 0.025:
            decision = 1
        elif max(savings) < -0.025:
            decision = -1
    return {"n": len(data), "net": net, "joint": len(savings),
            "eff": sum(savings), "decision": decision}


def review_action(arm: str, gap: Mapping, estimate: Mapping) -> bool:
    """Choose whether to review a linked draft gap at its first occurrence.

    The caller screens named writes for an undeclared field linked to an
    absent public parameter. The 'required' flag describes missing required
    fields in the same call. C0 and the fixed-graph G use the initial rule.
    """
    if arm in ("NO_QUERY", "B", "BX"):
        return False
    if arm in ("L", "E"):
        return True
    if arm == "R" and estimate["decision"]:
        return estimate["decision"] > 0
    return bool(gap["required"])


def early_action(arm: str, estimate: Mapping, *, ready: bool, fit: float,
                 known: bool, used: bool, already_offered: bool = False) -> bool:
    """Test a historical gap when its app becomes ready for the first time.

    Fit is the maximum token overlap with an earlier source task. Mark an
    opportunity as offered on first consideration after readiness even if
    it was suppressed. E sends all eligible warnings. R requires support.
    """
    eligible = ready and not already_offered and not known and not used and fit >= 0.20
    return eligible and (arm == "E" or (arm == "R" and estimate["decision"] > 0))


def _trace(summary: Mapping) -> list:
    return [(r["hash"], r["response"], r["input"], r["output"])
            for r in summary["request_trace"]]


def contrast(main: Mapping, ref: Mapping, kind: str, prior, allowed: set) -> dict:
    """Attribute a change to L versus B (review) or E versus L (early).

    Inputs contain request fingerprints, counts, gap events and final
    checker labels. prior(summary, n) returns an opaque representation of
    the executed cells through turn n. allowed contains gap keys already
    observed by the writer or recorded in the pre-task graph. Only results
    carrying a key should enter the bank. Rejections explain missing credit.
    """
    if kind not in ("review", "early"):
        raise ValueError("unknown timing decision")
    if any(s["checker"] not in ("passed", "failed") for s in (main, ref)):
        raise ValueError("two scored branches required")
    a, b = _trace(main), _trace(ref)
    if a == b:
        if main["checker"] != ref["checker"]:
            raise ValueError("identical requests and replies have conflicting outcomes")
        return {"reason": "identical"}
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if k is None:
        return {"reason": "no_unique_anchor", "k": min(len(a), len(b))}
    sent = [e for e in main["gap_events"] if e["send"] and e["kind"] == kind]
    at_change = [e for e in sent if e["calls"] == k]
    if len(at_change) != 1:
        return {"reason": "no_unique_anchor", "k": k}
    event = at_change[0]
    key = event["key"]
    if kind == "review" and (k == 0 or main["request_trace"][k]["kind"] != "review"):
        raise ValueError("review must follow a common draft")
    if key not in allowed:
        return {"reason": "unobserved_by_writer", "k": k}
    if any(e["key"] != key for e in sent):
        return {"reason": "multiple_options", "k": k}
    turn = event["turn"] - 1
    if prior(main, turn) != prior(ref, turn):
        raise ValueError("executed histories diverged before the intervention")

    x, y = (int(s["checker"] == "passed") for s in (main, ref))
    ta, tb = (sum(row[2] + row[3] for row in trace[k:]) for trace in (a, b))
    return {"kind": kind, "key": key, "api": event["api"], "k": k,
            "win": x - y, "both": bool(x and y),
            "eff": advantage(x, y, ta, tb) if x and y else 0.0,
            "tokens": [ta, tb]}


def update_bank(bank: Sequence[Mapping], branches: Mapping, task: str,
                prior, allowed: set) -> tuple[list, list]:
    """Return a new evidence bank and both diagnostic comparison records."""
    records = [contrast(branches[a], branches[b], kind, prior, allowed)
               for a, b, kind in (("L", "B", "review"), ("E", "L", "early"))]
    new = [dict(record, task=task) for record in records if "key" in record]
    return list(bank) + new, records
