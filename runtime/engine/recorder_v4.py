"""Runtime field provenance.

A reusable value is bound only when the call that returned it succeeds and the
result is captured. Variable names and the last business call are not sources.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import dataclass
from typing import Any

AUTH_FIELDS = {
    "access_token",
    "api_key",
    "auth_token",
    "authorization",
    "password",
    "refresh_token",
    "secret",
    "session_id",
    "token",
}
SKIP_APPS = {"api_docs", "supervisor"}
UNKNOWN = "UNKNOWN_PROVENANCE"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _fingerprint(value: Any) -> str | None:
    if isinstance(value, str):
        if len(value) < 8:
            return None
        payload = "s:" + value
    elif isinstance(value, bool) or value is None:
        return None
    elif isinstance(value, int):
        if abs(value) < 100:
            return None
        payload = "i:" + str(value)
    else:
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _leaf(path: str) -> str:
    name = path.split(".")[-1]
    return name.split("[", 1)[0]


def field_class(path: str) -> str:
    return "AUTH" if _leaf(path) in AUTH_FIELDS else "BUSINESS"


def _leaves(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        found = []
        for key in sorted(value):
            child = f"{prefix}.{key}" if prefix else str(key)
            found.extend(_leaves(value[key], child))
        return found
    if isinstance(value, list):
        found = []
        for index, item in enumerate(value[:20]):
            found.extend(_leaves(item, f"{prefix}[{index}]"))
        return found
    return [(prefix or "$", value)]


def _is_api_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return False
    owner = node.func.value
    return isinstance(owner, ast.Attribute) and isinstance(owner.value, ast.Name) and owner.value.id == "apis"


def _captured(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    current = node
    while current in parents:
        parent = parents[current]
        if isinstance(parent, (ast.Subscript, ast.Attribute, ast.Tuple, ast.List)):
            current = parent
            continue
        if isinstance(parent, ast.Assign) and parent.value is current:
            return True
        if isinstance(parent, ast.AnnAssign) and parent.value is current:
            return True
        if isinstance(parent, ast.NamedExpr) and parent.value is current:
            return True
        return False
    return False


def assignment_flags(code: str) -> list[bool] | None:
    """Captured-or-not for each API call in execution order.

    Control flow, nested functions, and syntax errors make the call count
    ambiguous. Those cells return None and cannot create an edge.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    uncertain = (
        ast.For,
        ast.While,
        ast.If,
        ast.Try,
        ast.With,
        ast.IfExp,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.Lambda,
        ast.ClassDef,
    )
    if any(isinstance(node, uncertain) for node in ast.walk(tree)):
        return None
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    flags: list[bool] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Call):
            for arg in node.args:
                visit(arg)
            for keyword in node.keywords:
                if keyword.value is not None:
                    visit(keyword.value)
            if _is_api_call(node):
                flags.append(_captured(node, parents))
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return flags


@dataclass
class Binding:
    fingerprint: str
    source_app: str
    source_entity_ref: str
    source_field_path: str
    source_registered_action_id: str
    source_step_id: int


class RecorderV4:
    def __init__(self) -> None:
        self.step_id = 0
        self.calls: list[dict[str, Any]] = []
        self.links: list[dict[str, Any]] = []
        self.unknowns: list[dict[str, Any]] = []
        self.sources: list[dict[str, Any]] = []
        self.cell_bounds: list[dict[str, int]] = []
        self._bindings: dict[str, list[Binding]] = {}
        self._entities: dict[str, str] = {}
        self._entity_count = 0
        self._values: dict[str, Any] = {}
        self._private_calls: list[dict[str, Any]] = []
        self._private_codes: list[str] = []
        self._flags: list[bool] | None = None
        self._flag_index = 0
        self._cell_calls = 0
        self._precise = False
        self._cell_link_start = 0
        self._cell_unknown_start = 0
        self._cell_source_start = 0
        self._binding_sizes: dict[str, int] = {}
        self._cell_start_step = 0
        self._in_cell = False

    def begin_code(self, code: str) -> None:
        self._in_cell = True
        self._flags = assignment_flags(code)
        self._flag_index = 0
        self._cell_calls = 0
        self._cell_link_start = len(self.links)
        self._cell_unknown_start = len(self.unknowns)
        self._cell_source_start = len(self.sources)
        self._binding_sizes = {key: len(items) for key, items in self._bindings.items()}
        self._cell_start_step = self.step_id
        self._precise = self._flags is not None
        self._private_codes.append(code)

    def end_code(self) -> None:
        if self._flags is not None and self._cell_calls != len(self._flags):
            self._rollback_cell()
            self.unknowns.append(
                {
                    "destination_step_id": self.step_id,
                    "provenance_confidence": UNKNOWN,
                    "reason": "call_count_mismatch",
                }
            )
        self.cell_bounds.append(
            {"end_step": self.step_id, "index": len(self.cell_bounds), "start_step": self._cell_start_step}
        )
        self._flags = None
        self._precise = False
        self._in_cell = False

    def observe_call(self, app: str, action: str, arguments: dict[str, Any], success: bool, result: Any) -> None:
        if not self._in_cell or (app == "supervisor" and action == "show_active_task"):
            return
        self._cell_calls += 1
        assigned = False
        precise = False
        if self._flags is not None and self._flag_index < len(self._flags):
            assigned = bool(self._flags[self._flag_index])
            self._flag_index += 1
            precise = True
        self.step_id += 1
        step_id = self.step_id
        action_id = f"{app}.{action}"
        reusable = bool(success) and precise and assigned and app not in SKIP_APPS
        self.calls.append(
            {
                "app": app,
                "registered_action_id": action_id,
                "reusable_output": reusable,
                "runtime_success": bool(success),
                "step_id": step_id,
            }
        )
        self._private_calls.append(
            {
                "action": action,
                "app": app,
                "arguments": arguments,
                "cell_index": len(self.cell_bounds),
                "runtime_success": bool(success),
                "step_id": step_id,
            }
        )
        if precise and app not in SKIP_APPS:
            self._match_arguments(step_id, action_id, arguments)
        if not reusable:
            return
        for path, value in _leaves(result):
            fingerprint = _fingerprint(value)
            if fingerprint is None:
                continue
            entity_ref = self._entity(fingerprint)
            self._values.setdefault(fingerprint, value)
            self._bindings.setdefault(fingerprint, []).append(
                Binding(fingerprint, app, entity_ref, path, action_id, step_id)
            )
            self.sources.append(
                {
                    "field_class": field_class(path),
                    "field_type": _leaf(path),
                    "registered_action_id": action_id,
                    "runtime_success": True,
                    "source_app": app,
                    "source_entity_ref": entity_ref,
                    "source_field_path": path,
                    "source_step_id": step_id,
                }
            )

    def public_links(self) -> list[dict[str, Any]]:
        exported = []
        for link in self.links:
            exported.append(
                {
                    "destination_parameter_path": link["destination_parameter_path"],
                    "destination_registered_action_id": link["destination_registered_action_id"],
                    "destination_step_id": link["destination_step_id"],
                    "evidence_sha256": link["evidence_sha256"],
                    "field_class": link["field_class"],
                    "field_type": link["field_type"],
                    "provenance_confidence": link["provenance_confidence"],
                    "source_app": link["source_app"],
                    "source_entity_ref": link["source_entity_ref"],
                    "source_field_path": link["source_field_path"],
                    "source_registered_action_id": link["source_registered_action_id"],
                    "source_step_id": link["source_step_id"],
                    "source_success_status": link["source_success_status"],
                }
            )
        return exported

    def public_calls(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self.calls]

    def public_sources(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self.sources]

    def public_unknowns(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self.unknowns]

    def alternate_value(self, source_field_path: str, source_entity_ref: str) -> Any | None:
        leaf = _leaf(source_field_path)
        current = None
        chosen = None
        for items in self._bindings.values():
            for binding in items:
                if binding.source_entity_ref == source_entity_ref and _leaf(binding.source_field_path) == leaf:
                    current = binding.fingerprint
        if current is None:
            return None
        for fingerprint, items in self._bindings.items():
            if fingerprint == current:
                continue
            for binding in items:
                if field_class(binding.source_field_path) != "BUSINESS":
                    continue
                if _leaf(binding.source_field_path) != leaf:
                    continue
                if chosen is None:
                    chosen = fingerprint
                elif chosen != fingerprint:
                    return None
        if chosen is None:
            return None
        return self._values.get(chosen)

    def private_prefix(self, step_id: int) -> list[str]:
        for bound in self.cell_bounds:
            if bound["start_step"] < step_id <= bound["end_step"]:
                return list(self._private_codes[: bound["index"]])
        return []

    def private_call(self, step_id: int) -> dict[str, Any] | None:
        for item in self._private_calls:
            if item["step_id"] == step_id:
                return item
        return None

    def seal_private(self) -> None:
        self._values.clear()
        self._private_calls.clear()
        self._private_codes.clear()
        self._bindings.clear()

    def _entity(self, fingerprint: str) -> str:
        if fingerprint not in self._entities:
            self._entity_count += 1
            self._entities[fingerprint] = f"entity_{self._entity_count:04d}"
        return self._entities[fingerprint]

    def _match_arguments(self, step_id: int, action_id: str, arguments: dict[str, Any]) -> None:
        for path, value in _leaves(arguments):
            fingerprint = _fingerprint(value)
            if fingerprint is None:
                self._unknown(step_id, action_id, path)
                continue
            found = self._bindings.get(fingerprint) or []
            if len(found) != 1:
                self._unknown(step_id, action_id, path)
                continue
            binding = found[0]
            record = {
                "destination_parameter_path": path,
                "destination_registered_action_id": action_id,
                "destination_step_id": step_id,
                "field_class": field_class(binding.source_field_path),
                "field_type": _leaf(binding.source_field_path),
                "provenance_confidence": "exact",
                "source_app": binding.source_app,
                "source_entity_ref": binding.source_entity_ref,
                "source_field_path": binding.source_field_path,
                "source_registered_action_id": binding.source_registered_action_id,
                "source_step_id": binding.source_step_id,
                "source_success_status": "success",
            }
            record["evidence_sha256"] = hashlib.sha256(_canonical(record).encode("utf-8")).hexdigest()
            self.links.append(record)

    def _unknown(self, step_id: int, action_id: str, path: str) -> None:
        self.unknowns.append(
            {
                "destination_parameter_path": path,
                "destination_registered_action_id": action_id,
                "destination_step_id": step_id,
                "provenance_confidence": UNKNOWN,
            }
        )

    def _rollback_cell(self) -> None:
        del self.links[self._cell_link_start :]
        del self.unknowns[self._cell_unknown_start :]
        del self.sources[self._cell_source_start :]
        for key, items in list(self._bindings.items()):
            keep = self._binding_sizes.get(key, 0)
            if keep <= 0:
                self._bindings.pop(key, None)
            elif keep < len(items):
                del items[keep:]


def install_request_hook(requester: Any, recorder: RecorderV4) -> None:
    """Record the request that actually reached the app runtime."""
    current = getattr(requester, "request", None)
    if not callable(current) or getattr(current, "_v4_wrapped", False):
        return

    def wrapped(
        _app_name: str,
        _api_name: str,
        client: Any = None,
        raise_on_failure: bool | None = None,
        show: bool = False,
        track: bool = True,
        **data: Any,
    ) -> Any:
        try:
            result = current(
                _app_name=_app_name,
                _api_name=_api_name,
                client=client,
                raise_on_failure=raise_on_failure,
                show=show,
                track=track,
                **data,
            )
        except Exception:
            recorder.observe_call(_app_name, _api_name, data, False, None)
            raise
        recorder.observe_call(_app_name, _api_name, data, True, result)
        return result

    wrapped._v4_wrapped = True  # type: ignore[attr-defined]
    requester.request = wrapped


def install_tracer(apis: Any, recorder: RecorderV4) -> None:
    """Wrap the live API object used by the shell. The wrapper records the call that actually returned."""
    items = getattr(apis, "items", None)
    if not callable(items):
        return
    for app_name, app in list(items()):
        if str(app_name).startswith("_") or not hasattr(app, "items"):
            continue
        app_items = app.items
        if not callable(app_items):
            continue
        for api_name, function in list(app_items()):
            if str(api_name).startswith("_") or not callable(function) or getattr(function, "_v4_wrapped", False):
                continue

            def make(function: Any = function, app_name: str = str(app_name), api_name: str = str(api_name)) -> Any:
                def wrapped(**kwargs: Any) -> Any:
                    try:
                        result = function(**kwargs)
                    except Exception:
                        recorder.observe_call(app_name, api_name, kwargs, False, None)
                        raise
                    recorder.observe_call(app_name, api_name, kwargs, True, result)
                    return result

                wrapped._v4_wrapped = True  # type: ignore[attr-defined]
                return wrapped

            app[api_name] = make()
