from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import env87
import plan102

FORM = env87.FORM
TASKS = env87.TASKS
SKIP_APPS = frozenset({"api_docs", "supervisor", "agent"})
WRITEBACK_SOURCE = "rl_writeback_episode"

_PATH: Path | None = None


def _bundle_tools() -> dict[str, Any]:
    return env87.bundle().get("tools") or {}


def _apps_with_tools() -> set[str]:
    return {str(tool_id).split(".", 1)[0] for tool_id in _bundle_tools()}


def task_apps(task_id: str, cat: str) -> list[str]:
    """Category app(s) U detected public-instruction apps (only apps that have schema tools)."""
    found = set(env87.detect_apps(task_id)) & _apps_with_tools()
    return sorted(found | set(plan102.CAT_APPS[cat]))


def category_apps(cat: str) -> list[str]:
    apps = set(plan102.CAT_APPS[cat])
    for item in plan102.load_tasklist(cat):
        apps |= set(task_apps(item["task_id"], cat))
    return sorted(apps)


def _schema_for_apps(apps: tuple[str, ...] | list[str]) -> list[dict[str, Any]]:
    allowed = set(apps)
    rows: list[dict[str, Any]] = []
    for tool_id, meta in sorted(_bundle_tools().items()):
        if str(tool_id).split(".", 1)[0] in allowed:
            rows.append({"parameters": meta.get("parameters") or [], "source": meta.get("source") or "bundle", "tool_id": tool_id})
    return rows


def _snap_from_state(body: dict[str, Any]) -> dict[str, Any]:
    return {"cards": body.get("cards") or {}, "edges": list(body.get("edges") or []), "tools": body.get("tools") or {}}


def init_graph(cat: str, path: Path | None = None) -> dict[str, Any]:
    apps = category_apps(cat)
    schema = _schema_for_apps(apps)
    tools = {t["tool_id"]: {"parameters":t["parameters"], "source":t["source"]} for t in schema}
    edges = []
    for tool in tools:
        app = tool.split(".",1)[0]
        edges.append(dict(cases=[],dst="tool:"+tool,evidence=1,field_type="",id="schema:"+tool,
                          overlap_apps=[app],relation="schema_tool",source="public_api_schema",
                          src="app:"+app,success_rate=None,support=[]))
    snap = dict(cards={},tools=tools,edges=edges)
    body = {
        "cat": cat,
        "apps": list(apps),
        "cards": snap["cards"],
        "edges": snap["edges"],
        "experience_count": 0,
        "note": "Schema-tool edges only at start; RL writeback adds episode_called_tool/episode_call_order. Observational, not causal.",
        "records": [],
        "tools": snap["tools"],
        "version": "103-v3",
        "writeback_log": [],
        "note_v3": "pass_support/fail_support on order/called edges; same-family experience allowed",
    }
    save_graph(body, path or plan102.graph_path(cat))
    return body


def load_graph(path: Path | None = None) -> dict[str, Any]:
    global _PATH
    target = path or _PATH
    if target is None:
        raise RuntimeError("graph path unset")
    _PATH = target
    if not target.is_file():
        raise RuntimeError("graph_state missing: " + str(target))
    return json.loads(target.read_text(encoding="utf-8"))


def save_graph(body: dict[str, Any], path: Path | None = None) -> None:
    """Atomic write (tmp + fsync + rename)."""
    target = path or _PATH
    if target is None:
        raise RuntimeError("graph path unset")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp" + str(os.getpid()))
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(target)


def bind_path(path: Path) -> None:
    global _PATH
    _PATH = path


def public_steps(package: dict[str, Any]) -> list[dict[str, Any]]:
    """API names + public success flags only. Arguments / outputs are never read."""
    steps: list[dict[str, Any]] = []
    for cell in package.get("cells") or []:
        for call in cell.get("calls") or []:
            if not isinstance(call, dict):
                continue
            action = str(call.get("action") or "")
            app = str(call.get("app") or "")
            if not action:
                continue
            tool_id = action if "." in action else "{0}.{1}".format(app, action)
            if tool_id.split(".", 1)[0] in SKIP_APPS:
                continue
            steps.append({"action": tool_id, "call_outcome": "success" if call.get("success") else "failure"})
    return steps


def case_id_for(episode_id: str) -> str:
    return "ep_" + episode_id.replace("/", "_")[:80]


def writeback_from_rl(
    graph_body: dict[str, Any],
    *,
    task_id: str,
    episode_id: str,
    outcome: str,
    package: dict[str, Any],
) -> dict[str, Any]:
    """Mutate the graph in place from one evaluable RL trajectory (idempotent per case)."""
    case_id = case_id_for(episode_id)
    if outcome not in {"passed", "failed"}:
        return {"applied": False, "case_id": case_id, "skip_reason": "unevaluable_not_written_back"}
    cards = graph_body.setdefault("cards", {})
    if case_id in cards:
        return {"applied": False, "case_id": case_id, "skip_reason": "already_written_back"}
    steps = public_steps(package)
    if not steps:
        return {"applied": False, "case_id": case_id, "skip_reason": "no_public_api_steps"}
    tools_known = set(graph_body.get("tools") or {})
    family = task_id.rsplit("_", 1)[0]
    actions = [step["action"] for step in steps]
    card = {
        "case_id": case_id,
        "episode_id": episode_id,
        "episode_outcome": outcome,
        "family": family,
        "source": WRITEBACK_SOURCE,
        "steps": steps,
        "task_id": task_id,
    }
    edges = graph_body.setdefault("edges", [])
    by_id = {edge["id"]: edge for edge in edges}
    added: list[str] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for step in steps:
        if step["action"] in tools_known:
            grouped.setdefault(step["action"], []).append(step)
    support_key = "pass_support" if outcome == "passed" else "fail_support"
    for tool_id, rows in sorted(grouped.items()):
        edge_id = "called:{0}:{1}".format(tool_id, case_id)
        if edge_id in by_id:
            continue
        api_errors = sum(1 for row in rows if row["call_outcome"] != "success")
        edge = {
            "api_error_calls": api_errors,
            "cases": [case_id],
            "dst": "case:" + case_id,
            "evidence": 1,
            "fail_support": [case_id] if outcome == "failed" else [],
            "families": [family],
            "field_type": "",
            "id": edge_id,
            "not_causal_claim": True,
            "overlap_apps": [tool_id.split(".", 1)[0]],
            "pass_support": [case_id] if outcome == "passed" else [],
            "relation": "episode_called_tool",
            "source": [WRITEBACK_SOURCE],
            "src": "tool:" + tool_id,
            # Episode-level rate for this single supporting episode
            "success_rate": 1.0 if outcome == "passed" else 0.0,
            "support": [case_id],
            "task_ids": [task_id],
        }
        edges.append(edge)
        by_id[edge_id] = edge
        added.append(edge_id)
    sequence = [action for action in actions if action in tools_known]
    pairs = []
    for left, right in zip(sequence, sequence[1:]):
        if left != right and (left, right) not in pairs:
            pairs.append((left, right))
    for left, right in pairs:
        edge_id = "order:{0}:{1}".format(left, right)
        edge = by_id.get(edge_id)
        if edge is None:
            edge = {
                "api_error_calls": 0,
                "cases": [],
                "dst": "tool:" + right,
                "evidence": 0,
                "fail_support": [],
                "families": [],
                "field_type": "",
                "id": edge_id,
                "not_causal_claim": True,
                "overlap_apps": sorted({left.split(".", 1)[0], right.split(".", 1)[0]}),
                "pass_support": [],
                "relation": "episode_call_order",
                "source": [WRITEBACK_SOURCE],
                "src": "tool:" + left,
                "success_rate": None,
                "support": [],
                "task_ids": [],
            }
            edges.append(edge)
            by_id[edge_id] = edge
        # One count per distinct task_id on this edge (trajectory-internal dedupe already by pairs list)
        if task_id not in (edge.get("task_ids") or []):
            edge.setdefault("task_ids", []).append(task_id)
            edge.setdefault(support_key, []).append(case_id)
            if case_id not in edge["support"]:
                edge["support"].append(case_id)
            edge["cases"] = sorted(set(edge["support"]))
            edge["evidence"] = len(set(edge.get("task_ids") or []))
            if family not in (edge.get("families") or []):
                edge.setdefault("families", []).append(family)
            px = len(set(edge.get("pass_support") or []))
            fy = len(set(edge.get("fail_support") or []))
            if px + fy > 0:
                edge["success_rate"] = px / float(px + fy)
            else:
                edge["success_rate"] = None
            added.append(edge_id)
    cards[case_id] = card
    record = {
        "action_tokens": env87.tokenize(" ".join(action.replace(".", " ").replace("_", " ") for action in actions)),
        "case_id": case_id,
        "family": family,
        "outcome": outcome,
        "source": WRITEBACK_SOURCE,
        "task_id": task_id,
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tools": sorted(grouped),
    }
    graph_body.setdefault("records", []).append(record)
    graph_body["experience_count"] = int(graph_body.get("experience_count") or 0) + 1
    graph_body.setdefault("writeback_log", []).append({"case_id": case_id, "edges": added, "outcome": outcome, "task_id": task_id})
    return {
        "applied": True,
        "added_edges": added,
        "case_id": case_id,
        "not_causal_claim": True,
        "outcome": outcome,
        "source_episode_id": episode_id,
        "tools_called": sorted(grouped),
    }


def _view_for_103(task_id: str, apps: list[str], snap: dict[str, Any]) -> dict[str, Any]:
    """Like joint_nav view_for but allows same-family prior episodes (v3 §8)."""
    cards = snap["cards"]
    kept = []
    for edge in snap["edges"]:
        rel = edge.get("relation")
        if rel == "schema_tool":
            src = str(edge.get("src") or "")
            app = src.split(":", 1)[1] if src.startswith("app:") else src.split(".", 1)[0]
            if app not in apps:
                continue
            kept.append(edge)
            continue
        # Drop only the *current* task's own episode card; keep same-family earlier tasks.
        support = []
        for case_id in edge.get("support") or []:
            card = cards.get(case_id) or {}
            if str(card.get("task_id") or "") == task_id:
                continue
            support.append(case_id)
        if rel in {"recorded_field_transfer", "episode_call_order"}:
            if not support:
                continue
            copied = dict(edge)
            copied["support"] = support
            copied["cases"] = sorted(set(support))
            # Recompute pass/fail lists excluding current task
            for key in ("pass_support", "fail_support"):
                if key in copied:
                    copied[key] = [cid for cid in copied[key] if cid in support]
            px = len(copied.get("pass_support") or [])
            fy = len(copied.get("fail_support") or [])
            if px + fy > 0:
                copied["success_rate"] = px / float(px + fy)
            copied["evidence"] = len(set(copied.get("task_ids") or support))
            kept.append(copied)
            continue
        if rel == "episode_called_tool":
            case_id = (edge.get("cases") or [None])[0]
            card = cards.get(case_id) or {}
            if str(card.get("task_id") or "") == task_id:
                continue
            if not any(str(step.get("action") or "").split(".", 1)[0] in set(apps) for step in card.get("steps") or []):
                continue
            kept.append(edge)
            continue
    for app in apps:
        kept.append(
            {
                "cases": [],
                "dst": "app:" + app,
                "evidence": 1,
                "field_type": "",
                "id": "task:" + app,
                "overlap_apps": [app],
                "relation": "task_mentions_app",
                "source": "public_instruction",
                "src": "start",
                "success_rate": None,
                "support": [],
            }
        )
    outgoing: dict[str, list[dict[str, Any]]] = {}
    for edge in kept:
        outgoing.setdefault(str(edge["src"]), []).append(edge)
    for rows in outgoing.values():
        rows.sort(key=lambda edge: edge["id"])
    return {"apps": list(apps), "outgoing": outgoing, "task_id": task_id}


def load_view(task_id: str, graph_path: Path | None = None) -> dict[str, Any]:
    body = load_graph(graph_path) if graph_path else load_graph()
    snap = _snap_from_state(body)
    apps = task_apps(task_id, body["cat"])
    view = _view_for_103(task_id, apps, snap)
    bundle = env87.bundle()
    cards = dict(bundle.get("cards") or {})
    # G0 must not inherit 102b experience; only schema tools from bundle + local writebacks
    cards.update(body.get("cards") or {})
    return {
        "apps": list(view.get("apps") or apps),
        "cards": cards,
        "tools": {**(bundle.get("tools") or {}), **(body.get("tools") or {})},
        "view": {"apps": list(view.get("apps") or apps), "outgoing": copy.deepcopy(view["outgoing"])},
    }
