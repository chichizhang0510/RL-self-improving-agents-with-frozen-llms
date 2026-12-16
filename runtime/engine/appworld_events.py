"""Conditioned recovery evidence derived from observed calls in earlier AppWorld runs."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
from collections import Counter, defaultdict
from pathlib import Path

import repair106
from recovery import SYMBOL, source_rows as collect_source_rows


def condition(error):
    """The normalized error is compared by hash and is never delivered as text."""
    tag = hashlib.sha256(error["nmsg"].encode()).hexdigest()
    return (error["api"], error["status"], tag)


def visible_failures(cell):
    failures = repair106.cell_failures(cell)
    if len(failures) != len(repair106._messages(cell.get("output") or "")):
        return {}
    return {f["call_index"]: condition(f) for f in failures if f["status"] != "?"}


def api(call):
    return f"{call['app']}.{call['action']}"


def _api_expr(node):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    app = node.func.value
    if isinstance(app, ast.Attribute) and isinstance(app.value, ast.Name) and app.value.id == "apis":
        return (app.attr, node.func.attr)
    return None


def explicit_bindings(cells, limit, consumer):
    """Track simple, unambiguous top-level API result assignments and aliases.

    Complex statements invalidate names they write. Values, dynamic indexing,
    and code are never copied into evidence.
    """
    bindings = {}
    seen = defaultdict(set)
    for ci, cell in enumerate(cells[:limit + 1]):
        try:
            statements = ast.parse(cell.get("code") or "").body
        except SyntaxError:
            bindings.clear()
            continue
        call_counts = defaultdict(list)
        for call in cell.get("calls", ()):
            call_counts[api(call)].append(call.get("success"))
        successful = {tool for tool, flags in call_counts.items() if flags == [True]}

        def source(expr):
            provider = _api_expr(expr)
            if provider and ".".join(provider) in successful:
                return (".".join(provider), ())
            if isinstance(expr, ast.Name):
                return bindings.get(expr.id)
            if isinstance(expr, ast.Subscript):
                key = expr.slice
                parent = source(expr.value)
                if parent and isinstance(key, ast.Constant) and isinstance(key.value, str) and SYMBOL.fullmatch(key.value):
                    return (parent[0], parent[1] + (key.value,))
            return None

        for stmt in statements:
            val = stmt.value if isinstance(stmt, (ast.Assign, ast.Expr)) else None
            if ci == limit and _api_expr(val) and ".".join(_api_expr(val)) == consumer:
                for kw in val.keywords:
                    origin = source(kw.value)
                    if kw.arg and origin and origin[1]:
                        seen[kw.arg].add(origin)
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                target = stmt.targets[0].id
                origin = source(val)
                if origin:
                    bindings[target] = origin
                else:
                    bindings.pop(target, None)
            else:
                writes = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
                for name in writes:
                    bindings.pop(name, None)
                # Restrict verified bindings to straight-line code across cells.
                if any(isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(n.ctx, (ast.Store, ast.Del))
                       for n in ast.walk(stmt)):
                    bindings.clear()
    return [
        {"parameter": arg, "tool": tool, "field": list(field)}
        for arg, origins in sorted(seen.items()) if len(origins) == 1
        for tool, field in sorted(origins)
    ]


def observations(cell):
    failures = visible_failures(cell)
    return [(api(call), failures.get(i)) for i, call in enumerate(cell.get("calls", ()))]


def events(package):
    cells = package["cells"]
    for ci, cell in enumerate(cells):
        errors = visible_failures(cell)
        calls = cell.get("calls", ())
        counts = Counter(map(api, calls))
        for ki, call in enumerate(calls):
            tool = api(call)
            yield {
                "tool": tool, "success": bool(call.get("success")), "condition": errors.get(ki),
                "cell": ci, "call": ki, "arguments": call.get("arguments") or {},
                "unambiguous": counts[tool] == 1,
                "bindings": lambda ci=ci, tool=tool: explicit_bindings(cells, ci, tool),
            }


def source_rows(package, task, episode, outcome, completed_at):
    return collect_source_rows(events(package), task, episode, outcome, completed_at)
