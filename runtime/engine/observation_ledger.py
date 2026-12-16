"""Record when a public tool observation enters a later model-visible prompt.

Presence in the prompt is not evidence that the model used the observation internally.
"""

from __future__ import annotations

import hashlib
import json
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
UNKNOWN = "UNKNOWN_PROVENANCE"
WITHHELD = "[PRE-REGISTERED BUSINESS OBSERVATION WITHHELD]"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


_HASH = hashlib.sha256


def _sha256(value: Any) -> str:
    text = value if isinstance(value, str) else _canonical(value)
    return _HASH(text.encode("utf-8")).hexdigest()


def _categories(field_names: list[str]) -> tuple[list[str], bool]:
    business = []
    auth = False
    for name in field_names:
        leaf = str(name).split(".")[-1].split("[", 1)[0]
        if leaf in AUTH_FIELDS:
            auth = True
            continue
        if leaf and leaf not in business:
            business.append(leaf)
    return sorted(business), auth


class ObservationLedger:
    def __init__(self, provenance: str, model: str, controller_sha256: str, recorder_sha256: str) -> None:
        self.provenance = provenance
        self.model = model
        self.controller_sha256 = controller_sha256
        self.recorder_sha256 = recorder_sha256
        self.prompt_turn = 0
        self.prompt_hashes: list[str] = []
        self._entries: list[dict[str, Any]] = []
        self._decisions: list[dict[str, Any]] = []
        self._cell_calls: list[dict[str, Any]] = []
        self._in_cell = False

    def begin_cell(self) -> None:
        self._in_cell = True
        self._cell_calls = []

    def note_runtime(self, app: str, action: str, success: bool, field_names: list[str]) -> None:
        if not self._in_cell or app in {"api_docs", "supervisor"}:
            return
        categories, auth = _categories(field_names)
        self._cell_calls.append(
            {
                "action_id": f"{app}.{action}",
                "app": app,
                "auth_context": auth,
                "field_categories": categories,
                "success": bool(success),
            }
        )

    def finish_cell(self, observation_text: str) -> None:
        self._in_cell = False
        calls = list(self._cell_calls)
        self._cell_calls = []
        if not calls:
            return
        for call in calls:
            visible = [name for name in call["field_categories"] if name in observation_text]
            summary = {
                "action_id": call["action_id"],
                "auth_context": call["auth_context"],
                "error_class": "none" if call["success"] else "failed",
                "field_categories": call["field_categories"],
            }
            business_source = bool(call["success"]) and not call["auth_context"] and bool(visible)
            self._entries.append(
                {
                    "auth_context": call["auth_context"],
                    "business_source": business_source,
                    "fields_visible_in_text": visible,
                    "controller_sha256": self.controller_sha256,
                    "entered_model_visible_context": False,
                    "field_categories": call["field_categories"],
                    "first_prompt_turn": None,
                    "masked": False,
                    "model": self.model,
                    "model_internal_use_claimed": False,
                    "observation_step_id": len(self._entries) + 1,
                    "private_text": observation_text,
                    "prompt_sha256": None,
                    "provenance": self.provenance,
                    "recorder_sha256": self.recorder_sha256,
                    "registered_action_id": call["action_id"],
                    "replaced": False,
                    "runtime_success": call["success"],
                    "source_status": "exact" if call["success"] else UNKNOWN,
                    "summary_sha256": _sha256(summary),
                    "truncated": False,
                }
            )

    def observe_prompt(self, prompt: str) -> str:
        self.prompt_turn += 1
        prompt_hash = _sha256(prompt)
        self.prompt_hashes.append(prompt_hash)
        for entry in self._entries:
            text = str(entry.get("private_text") or "")
            if text and text in prompt:
                entry["entered_model_visible_context"] = True
                if entry["first_prompt_turn"] is None:
                    entry["first_prompt_turn"] = self.prompt_turn
                    entry["prompt_sha256"] = prompt_hash
                continue
            if text and ("[NOT SHOWN FOR BREVITY]" in prompt or WITHHELD in prompt):
                if WITHHELD in prompt and entry.get("replaced"):
                    entry["masked"] = True
                    entry["entered_model_visible_context"] = True
                    if entry["first_prompt_turn"] is None:
                        entry["first_prompt_turn"] = self.prompt_turn
                        entry["prompt_sha256"] = prompt_hash
                elif entry["first_prompt_turn"] is None and "[NOT SHOWN FOR BREVITY]" in prompt:
                    entry["truncated"] = True
        return prompt_hash

    def record_decision(
        self,
        action_id: str,
        parameter_names: list[str],
        entity_refs: list[dict[str, str]] | None = None,
    ) -> None:
        safe_refs = []
        for item in entity_refs or []:
            safe_refs.append(
                {
                    "entity_ref": str(item.get("entity_ref") or ""),
                    "parameter": str(item.get("parameter") or ""),
                }
            )
        self._decisions.append(
            {
                "decision_turn": self.prompt_turn,
                "entity_refs": safe_refs,
                "parameter_names": sorted(set(parameter_names)),
                "registered_action_id": action_id,
            }
        )

    def replace_slot(self, observation_text: str) -> str:
        for entry in self._entries:
            if entry.get("private_text") == observation_text and entry.get("business_source"):
                entry["replaced"] = True
                entry["masked"] = True
                entry["private_text"] = WITHHELD
                return WITHHELD
        return observation_text

    def public_entries(self) -> list[dict[str, Any]]:
        exported = []
        for entry in self._entries:
            exported.append({key: value for key, value in entry.items() if key != "private_text"})
        return exported

    def decisions(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._decisions]

    def seal_private(self) -> None:
        for entry in self._entries:
            entry["private_text"] = ""

    def observation_effects(self, downstream_app: str) -> list[dict[str, Any]]:
        """Label only observations that actually reached a later prompt."""
        effects = []
        for entry in self._entries:
            if not entry["business_source"] or entry["source_status"] != "exact":
                continue
            if not entry["fields_visible_in_text"]:
                continue
            if not entry["entered_model_visible_context"] or entry["first_prompt_turn"] is None:
                continue
            later = [
                decision
                for decision in self._decisions
                if decision["decision_turn"] >= int(entry["first_prompt_turn"])
                and str(decision["registered_action_id"]).startswith(downstream_app + ".")
            ]
            if not later:
                continue
            effects.append(
                {
                    "downstream_action": later[0]["registered_action_id"],
                    "downstream_parameter_names": later[0]["parameter_names"],
                    "entered_prompt_turn": entry["first_prompt_turn"],
                    "graph_eligible": False,
                    "model_internal_use_claimed": False,
                    "prompt_sha256": entry["prompt_sha256"],
                    "relation_type": "OBSERVATION_TO_DECISION",
                    "source_action": entry["registered_action_id"],
                    "status": "OBSERVED",
                    "summary_sha256": entry["summary_sha256"],
                }
            )
        return effects
