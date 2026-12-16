"""#104 wide English relation-view renderer: all episode edges touching opened path nodes (observational wording)."""

from __future__ import annotations

from typing import Any


HEADER = "Retrieved graph relations for this task."
BLURB = (
    "Observed call relations from earlier completed tasks in this category, "
    "including earlier tasks from the same scenario. Correlational, not rules. "
    "Earlier episodes overall: {p} passed / {f} failed."
)


def _tool_name(node: str) -> str:
    if node.startswith("tool:"):
        return node.split(":", 1)[1]
    if node.startswith("case:"):
        return node
    if node.startswith("app:"):
        return node.split(":", 1)[1]
    return node


STRUCTURAL_RELATIONS = frozenset({"schema_tool", "task_mentions_app"})


def _endpoint_name(node: str, cards: dict[str, Any]) -> str:
    """Tool nodes by API name; case nodes as 'episode(<task_id>)' (no arm-specific ids)."""
    if node.startswith("case:"):
        case_id = node.split(":", 1)[1]
        tid = str((cards.get(case_id) or {}).get("task_id") or case_id)
        return "episode({0})".format(tid)
    return _tool_name(node)


def _dedupe_seq(actions: list[str]) -> list[str]:
    out: list[str] = []
    for action in actions:
        if not out or out[-1] != action:
            out.append(action)
    return out


def _pass_fail(edge: dict[str, Any], cards: dict[str, Any]) -> tuple[int, int]:
    """Count distinct task_ids in pass_support / fail_support (fallback via cards)."""
    pass_ids = list(edge.get("pass_support") or [])
    fail_ids = list(edge.get("fail_support") or [])
    if pass_ids or fail_ids:
        pass_tasks = {
            str((cards.get(cid) or {}).get("task_id") or cid)
            for cid in pass_ids
            if cid in cards or True
        }
        fail_tasks = {
            str((cards.get(cid) or {}).get("task_id") or cid)
            for cid in fail_ids
            if cid in cards or True
        }
        # Prefer task_id when card exists
        pass_tasks = set()
        for cid in pass_ids:
            card = cards.get(cid) or {}
            pass_tasks.add(str(card.get("task_id") or cid))
        fail_tasks = set()
        for cid in fail_ids:
            card = cards.get(cid) or {}
            fail_tasks.add(str(card.get("task_id") or cid))
        return len(pass_tasks), len(fail_tasks)
    # Legacy fallback: join support → card.episode_outcome
    p = f = 0
    seen: set[str] = set()
    for cid in edge.get("support") or []:
        card = cards.get(cid) or {}
        tid = str(card.get("task_id") or cid)
        if tid in seen:
            continue
        seen.add(tid)
        outcome = str(card.get("episode_outcome") or card.get("outcome") or "")
        if outcome == "passed":
            p += 1
        elif outcome == "failed":
            f += 1
    return p, f


def _overall(cards: dict[str, Any]) -> tuple[int, int]:
    p = f = 0
    for card in cards.values():
        if not isinstance(card, dict):
            continue
        if str(card.get("source") or "") not in {"rl_writeback_episode", "rl_writeback"} and not str(
            card.get("case_id") or ""
        ).startswith("ep_"):
            # only experience cards
            if "episode_outcome" not in card and "outcome" not in card:
                continue
        outcome = str(card.get("episode_outcome") or card.get("outcome") or "")
        if outcome == "passed":
            p += 1
        elif outcome == "failed":
            f += 1
    return p, f


def _schema_line(tool_id: str, tools: dict[str, Any]) -> str:
    tool = tools.get(tool_id)
    if not tool:
        return "- {0}".format(tool_id)
    params = tool.get("parameters") or []
    if any(str(item.get("name") or "").lower() == "unknown" or str(item.get("type") or "").lower() == "unknown" for item in params):
        return "- {0}".format(tool_id)
    joined = ", ".join("{0}:{1}".format(item.get("name"), item.get("type")) for item in params)
    return "- {0} ({1})".format(tool_id, joined) if joined else "- {0}".format(tool_id)


def _path_tools(path_nodes: list[str]) -> list[str]:
    return [_tool_name(n) for n in path_nodes if n.startswith("tool:")]


def render(
    *,
    path_nodes: list[str],
    outgoing: dict[str, list[dict[str, Any]]],
    cards: dict[str, Any],
    tools: dict[str, Any],
) -> dict[str, Any]:
    """Build English relation view for the walked path. Returns text + telemetry."""
    blocks: list[str] = [HEADER]
    p_all, f_all = _overall(cards)
    blocks.append(BLURB.format(p=p_all, f=f_all))

    tool_path = _path_tools(path_nodes)
    if tool_path:
        blocks.append("Walked path: " + " -> ".join(tool_path))

    # #104 wide view: every tool:/case: node opened on the walked path contributes its direct
    # outgoing AND incoming episode edges (any episode relation type); the other endpoint need NOT
    # be opened. Structural edges without episode evidence (schema_tool, task_mentions_app) are not
    # relations about outcomes and are skipped. No row cap (user decision 2026-12-14): all deduped rows are shown, sorted by support.
    path_set = set(tool_path)
    opened = {n for n in path_nodes if n.startswith("tool:") or n.startswith("case:")}
    all_edges: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for _node, edges in (outgoing or {}).items():
        for edge in edges or []:
            eid = str(edge.get("id") or "{0}|{1}|{2}".format(edge.get("src"), edge.get("dst"), edge.get("relation")))
            if eid in seen_ids:
                continue
            seen_ids.add(eid)
            all_edges.append(edge)
    rows_by_key: dict[tuple[str, str, str], tuple[int, str, str, str, int, int]] = {}
    api_pass: dict[str, set[str]] = {}
    api_fail: dict[str, set[str]] = {}
    for edge in all_edges:
        relation = str(edge.get("relation") or "")
        if relation in STRUCTURAL_RELATIONS or not relation:
            continue
        src_node = str(edge.get("src") or "")
        dst_node = str(edge.get("dst") or "")
        if src_node not in opened and dst_node not in opened:
            continue
        x, y = _pass_fail(edge, cards)
        if x + y <= 0:
            continue
        src = _endpoint_name(src_node, cards)
        dst = _endpoint_name(dst_node, cards)
        key = (src, dst, relation)
        prev = rows_by_key.get(key)
        if prev is None or x + y > prev[0]:
            rows_by_key[key] = (x + y, src, dst, relation, x, y)
        # Observational-note bookkeeping keeps the #103 rule: order edges with both ends on the path.
        if relation == "episode_call_order":
            s_t, d_t = _tool_name(src_node), _tool_name(dst_node)
            if s_t in path_set and d_t in path_set:
                for cid in edge.get("pass_support") or []:
                    card = cards.get(cid) or {}
                    api_pass.setdefault(s_t, set()).add(str(card.get("task_id") or cid))
                    api_pass.setdefault(d_t, set()).add(str(card.get("task_id") or cid))
                for cid in edge.get("fail_support") or []:
                    card = cards.get(cid) or {}
                    api_fail.setdefault(s_t, set()).add(str(card.get("task_id") or cid))
                    api_fail.setdefault(d_t, set()).add(str(card.get("task_id") or cid))
                if not edge.get("pass_support") and not edge.get("fail_support"):
                    for cid in edge.get("support") or []:
                        card = cards.get(cid) or {}
                        tid = str(card.get("task_id") or cid)
                        outcome = str(card.get("episode_outcome") or card.get("outcome") or "")
                        bucket = api_pass if outcome == "passed" else api_fail if outcome == "failed" else None
                        if bucket is not None:
                            bucket.setdefault(s_t, set()).add(tid)
                            bucket.setdefault(d_t, set()).add(tid)

    ordered = sorted(
        rows_by_key.values(),
        key=lambda row: (-row[0], 0 if row[3] == "episode_call_order" else 1, row[1], row[2], row[3]),
    )
    rel_rows = ordered  # no row cap
    if rel_rows:
        blocks.append("Relations:")
        for _n, src, dst, relation, x, y in rel_rows:
            blocks.append("- {0} -> {1} ({2}): {3} passed / {4} failed episodes".format(src, dst, relation, x, y))

    # Observational notes: 0 passed and >=3 failed for a single API on the path.
    # #104 fix: episode_called_tool edges are stored per episode (tool -> case, one support each);
    # the previous loop overwrote xp/yf with each edge, so the last single edge (0/1 or 1/0) decided
    # and yf >= 3 almost never held. Now union distinct task_ids over ALL episode_called_tool edges
    # of that API (incoming direction case -> tool handled too), then apply the same rule.
    called_pass: dict[str, set[str]] = {}
    called_fail: dict[str, set[str]] = {}
    called_seen: set[str] = set()
    called_apis: set[str] = set()
    for api in path_set:
        called_pass[api] = set()
        called_fail[api] = set()
    for _node, edges in (outgoing or {}).items():
        for edge in edges or []:
            if edge.get("relation") != "episode_called_tool":
                continue
            eid = str(edge.get("id") or "{0}|{1}|{2}".format(edge.get("src"), edge.get("dst"), edge.get("relation")))
            if eid in called_seen:
                continue
            called_seen.add(eid)
            src_node = str(edge.get("src") or "")
            dst_node = str(edge.get("dst") or "")
            if src_node.startswith("tool:"):
                api = _tool_name(src_node)
            elif dst_node.startswith("tool:"):
                api = _tool_name(dst_node)
            else:
                continue
            if api not in called_pass:
                continue
            called_apis.add(api)
            if edge.get("pass_support") or edge.get("fail_support"):
                for cid in edge.get("pass_support") or []:
                    called_pass[api].add(str((cards.get(cid) or {}).get("task_id") or cid))
                for cid in edge.get("fail_support") or []:
                    called_fail[api].add(str((cards.get(cid) or {}).get("task_id") or cid))
            else:
                for cid in edge.get("support") or []:
                    card = cards.get(cid) or {}
                    tid = str(card.get("task_id") or cid)
                    outcome = str(card.get("episode_outcome") or card.get("outcome") or "")
                    if outcome == "passed":
                        called_pass[api].add(tid)
                    elif outcome == "failed":
                        called_fail[api].add(tid)
    notes: list[str] = []
    for api in sorted(path_set):
        if api in called_apis:
            xp = len(called_pass.get(api) or set())
            yf = len(called_fail.get(api) or set())
        else:
            # No episode_called_tool evidence for this API: fall back to order-edge bookkeeping.
            xp = len(api_pass.get(api) or [])
            yf = len(api_fail.get(api) or [])
        if xp == 0 and yf >= 3:
            notes.append(
                "Observational note: {0} appeared only in failed episodes (0 passed / {1} failed). "
                "Observation, not proof of harm.".format(api, yf)
            )
    blocks.extend(notes)

    if tool_path:
        blocks.append("Signatures:")
        for api in sorted(tool_path):
            blocks.append(_schema_line(api, tools))

    # Experience lines for case nodes on path
    exp_lines: list[tuple[str, str]] = []
    for node in path_nodes:
        if not node.startswith("case:"):
            continue
        case_id = node.split(":", 1)[1]
        card = cards.get(case_id) or {}
        outcome = str(card.get("episode_outcome") or card.get("outcome") or "")
        steps = card.get("steps") or []
        actions = _dedupe_seq([str(step.get("action") or "") for step in steps if step.get("action")])
        if not actions:
            continue
        seq = " -> ".join(actions)
        time_key = str(card.get("time") or card.get("episode_id") or case_id)
        if outcome == "failed":
            exp_lines.append((time_key, "Past episode (failed, do not copy): " + seq))
        else:
            exp_lines.append((time_key, "Past episode (passed): " + seq))
    exp_lines.sort(key=lambda item: item[0])
    blocks.extend(line for _t, line in exp_lines)

    text = "\n".join(blocks)
    if "OTHER tasks" in text:
        raise RuntimeError("forbidden OTHER tasks wording in relation view")
    unique_nodes = list(dict.fromkeys(path_nodes))
    return {
        "text": text,
        "chars": len(text),
        "t_tokens": len(text) / 4.0,
        "n_unique_nodes": len(unique_nodes),
        "unique_nodes": unique_nodes,
        "path_tools": tool_path,
        "relation_rows": len(rel_rows),
    }


def node_header() -> str:
    return "Retrieved public notes for this task. An empty body means nothing was delivered."
