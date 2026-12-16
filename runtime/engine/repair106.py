"""#106 repair-card layer (FIXED retrieval rule, not RL).

Error signature = API + HTTP status + normalized message (emails, paths, quoted strings and numbers
replaced by placeholders). Repair instance = a failed call followed later in the same episode by a
successful call of the same API; recorded as names only (intervening API names, argument KEY names
added / removed / whose value changed). Never stores or prints argument values, return values, code,
answers or ground truth.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

SKIP_APPS = {"api_docs", "supervisor"}
STATUS = re.compile(r"Response status code is (\d+):\s*(\{.*?\})", re.S)


def norm_msg(msg: str) -> str:
    s = str(msg)
    s = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<email>", s)
    s = re.sub(r"(?:/[\w.\-]+)+/?", "<path>", s)
    s = re.sub(r'"[^"]*"', "<s>", s)
    s = re.sub(r"'[^'\n]*'", "<s>", s)
    s = re.sub(r"\$?\d+(?:\.\d+)?", "<n>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:240]


def msg_class(nmsg: str) -> str:
    if nmsg.startswith("Validation error"):
        reasons = sorted(set(re.findall(r":\s*([a-z][a-z ]+?)(?=\s+[a-z_]+:|$)", nmsg.split("Reason:", 1)[-1])))
        return "Validation error: " + "; ".join(r.strip() for r in reasons)
    return nmsg


def _messages(output: str) -> list[tuple[str, str]]:
    rows = []
    import json as _json
    for m in STATUS.finditer(output or ""):
        try:
            body = _json.loads(m.group(2))
            text = body.get("message", "") if isinstance(body, dict) else str(body)
        except Exception:
            text = m.group(2)
        rows.append((m.group(1), norm_msg(text)))
    return rows


def cell_failures(cell: dict[str, Any]) -> list[dict[str, Any]]:
    """Failed non-trivial calls of one cell with their signature (pairs messages in order when counts match)."""
    calls = [c for c in (cell.get("calls") or []) if isinstance(c, dict)]
    fails = [i for i, c in enumerate(calls) if not c.get("success") and str(c.get("app") or "") not in SKIP_APPS and c.get("action")]
    if not fails:
        return []
    msgs = _messages(cell.get("output") or "")
    out = []
    for pos, i in enumerate(fails):
        if len(msgs) == len(fails):
            code, nm = msgs[pos]
        elif pos == len(fails) - 1 and msgs:
            code, nm = msgs[-1]
        else:
            code, nm = "?", "unparsed"
        api = "{0}.{1}".format(calls[i]["app"], calls[i]["action"])
        out.append({"call_index": i, "api": api, "status": code, "nmsg": nm, "cls": msg_class(nm), "sig": api + " | " + code + " | " + nm})
    return out
