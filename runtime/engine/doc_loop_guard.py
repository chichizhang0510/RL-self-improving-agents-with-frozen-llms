"""Repeat-documentation guard. It does not choose a business tool."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from typing import Any, Callable

SUPPRESS_MESSAGE = (
    "This documentation request has already been completed. Do not repeat it. "
    "Choose a different available action that advances the user task, or end the task "
    "if no further action is appropriate."
)
QUOTA_MESSAGE = (
    "The documentation request quota for this episode is used. Do not request more documentation. "
    "Choose a different available action that advances the user task, or end the task "
    "if no further action is appropriate."
)
DOC_LOOP = "AGENT_POLICY_DOC_LOOP"
MAX_DISTINCT_DOCS = 4


@dataclass
class Decision:
    kind: str
    output: str = ""
    signature: str = ""
    duplicate_documentation_request: bool = False
    duplicate_documentation_suppressed: bool = False


def signature_text(action_id: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return action_id + " " + payload


def parse_calls(code: str) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        if not isinstance(owner, ast.Attribute) or not isinstance(owner.value, ast.Name) or owner.value.id != "apis":
            continue
        arguments: dict[str, Any] = {}
        for keyword in node.keywords:
            name = keyword.arg or "positional"
            if isinstance(keyword.value, ast.Constant) and isinstance(keyword.value.value, (str, int, float, bool, type(None))):
                arguments[name] = keyword.value.value
            else:
                arguments[name] = "non_literal"
        found.append({"action_id": f"{owner.attr}.{node.func.attr}", "app": owner.attr, "arguments": arguments})
    return found


def build_model_prompt(goal: str, observations: list[str], output_signature: dict[str, str]) -> str:
    """Keep the task goal and replace repeated document bodies with signatures."""
    collapsed = collapse_prompt_observations(observations, output_signature)
    return goal + "\n" + "\n".join(collapsed)


def collapse_prompt_observations(observations: list[str], output_signature: dict[str, str]) -> list[str]:
    """Keep the first copy of a cached document and replace later copies with a signature."""
    seen: set[str] = set()
    collapsed = []
    for text in observations:
        signature = output_signature.get(text)
        if signature is None:
            collapsed.append(text)
            continue
        if signature in seen:
            collapsed.append("[REPEATED DOCUMENTATION OMITTED] " + signature)
        else:
            seen.add(signature)
            collapsed.append(text)
    return collapsed


class DocLoopGuard:
    def __init__(self) -> None:
        self.cache: dict[str, str] = {}
        self.output_signature: dict[str, str] = {}
        self.order: list[str] = []
        self.last: str | None = None
        self.streak = 0
        self.suppressed = False
        self.duplicate_requests = 0
        self.suppressions = 0

    def apply(
        self,
        code: str,
        execute: Callable[[], str],
    ) -> tuple[Decision, str]:
        calls = parse_calls(code)
        business = any(not call["action_id"].startswith("api_docs.") for call in calls)
        if not calls or business:
            output = execute()
            return Decision("passthrough"), output
        call = calls[0]
        decision = self._decide(call["action_id"], call["arguments"])
        if decision.kind == "execute":
            output = execute()
            self._commit(decision.signature, output)
            return decision, output
        if decision.kind == "terminate":
            return decision, ""
        return decision, decision.output

    def _decide(self, action_id: str, arguments: dict[str, Any]) -> Decision:
        signature = signature_text(action_id, arguments)
        if signature not in self.cache:
            if len(self.cache) >= MAX_DISTINCT_DOCS:
                return Decision("quota", QUOTA_MESSAGE, signature)
            return Decision("execute", signature=signature)
        if self.suppressed:
            return Decision("terminate", signature=signature)
        if self.last == signature and self.streak >= 2:
            self.streak += 1
            self.suppressed = True
            self.suppressions += 1
            self.last = signature
            return Decision(
                "suppress",
                SUPPRESS_MESSAGE,
                signature,
                duplicate_documentation_suppressed=True,
            )
        if self.last == signature:
            self.streak += 1
        else:
            self.streak = 1
        self.last = signature
        self.duplicate_requests += 1
        return Decision(
            "cache",
            self.cache[signature],
            signature,
            duplicate_documentation_request=True,
        )

    def _commit(self, signature: str, output: str) -> None:
        if signature in self.cache:
            return
        if output.startswith("Execution failed") or output.startswith("No code"):
            return
        self.cache[signature] = output
        self.output_signature[output] = signature
        self.order.append(signature)
        self.last = signature
        self.streak = 1
