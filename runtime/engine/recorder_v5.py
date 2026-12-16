"""Recorder v5 entry layer.

v4 provenance and the observation ledger stay in place. This layer adds a
write-once episode seal, the decision input that was actually executed, and
the literal output of nondeterministic calls. Secrets stay out of the public
seal. Replay substitutes recorded random literals and does not read them back
from the public file.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import traceback
import uuid
from pathlib import Path
from typing import Any

from observation_ledger import ObservationLedger
from recorder_v4 import RecorderV4, install_request_hook
from trace_contract import pack_replay_value

RECORDER_VERSION = "recorder-v5-20261120"
RANDOM_FUNCTIONS = ("random.choice", "random.randint", "random.sample", "random.shuffle", "uuid.uuid4")


def canonical(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


_HASH = hashlib.sha256


def sha256_text(text: str) -> str:
    return _HASH(text.encode("utf-8")).hexdigest()


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


class SealExists(RuntimeError):
    pass


class RandomCapture:
    """Record the actual output of random calls. Restore the originals after the cell."""

    def __init__(self, sink: list[dict[str, Any]], namespace: dict[str, Any] | None = None) -> None:
        self.sink = sink
        self.namespace = namespace
        self._saved: list[tuple[Any, str, Any]] = []
        self._names: list[tuple[str, Any]] = []

    def __enter__(self) -> "RandomCapture":
        import datetime

        sample = random.sample
        choice = random.choice
        randint = random.randint
        shuffle = random.shuffle
        uuid4 = uuid.uuid4
        now = datetime.datetime.now
        today = datetime.date.today

        def record(function: str, population: Any, output: Any) -> None:
            for frame in reversed(traceback.extract_stack()):
                if frame.filename.endswith("recorder_v5.py"):
                    continue
                if "site-packages" in frame.filename:
                    return
                break
            self.sink.append(
                {
                    "function": function,
                    "output": pack_replay_value(output),
                    "population": pack_replay_value(population),
                }
            )

        def wrapped_sample(population: Any, k: int, *args: Any, **kwargs: Any) -> Any:
            output = sample(population, k, *args, **kwargs)
            record("random.sample", list(population), list(output))
            return output

        def wrapped_choice(population: Any, *args: Any, **kwargs: Any) -> Any:
            output = choice(population, *args, **kwargs)
            record("random.choice", list(population), output)
            return output

        def wrapped_randint(a: int, b: int) -> int:
            output = randint(a, b)
            record("random.randint", [a, b], output)
            return output

        def wrapped_shuffle(population: list[Any]) -> None:
            before = list(population)
            shuffle(population)
            record("random.shuffle", before, list(population))

        def wrapped_uuid4() -> uuid.UUID:
            output = uuid4()
            record("uuid.uuid4", [], str(output))
            return output

        def wrapped_now(*args: Any, **kwargs: Any) -> datetime.datetime:
            output = now(*args, **kwargs)
            record("datetime.datetime.now", [], output.isoformat())
            return output

        def wrapped_today() -> datetime.date:
            output = today()
            record("datetime.date.today", [], output.isoformat())
            return output

        original_datetime = datetime.datetime
        original_date = datetime.date

        class CapturedDateTime(original_datetime):
            @classmethod
            def now(cls, tz=None):
                output = now() if tz is None else now(tz)
                record("datetime.datetime.now", [], output.isoformat())
                return output

        class CapturedDate(original_date):
            @classmethod
            def today(cls):
                output = today()
                record("datetime.date.today", [], output.isoformat())
                return output

        self._saved = [
            (random, "sample", sample),
            (random, "choice", choice),
            (random, "randint", randint),
            (random, "shuffle", shuffle),
            (uuid, "uuid4", uuid4),
            (datetime, "datetime", original_datetime),
            (datetime, "date", original_date),
        ]
        random.sample = wrapped_sample
        random.choice = wrapped_choice
        random.randint = wrapped_randint
        random.shuffle = wrapped_shuffle
        uuid.uuid4 = wrapped_uuid4
        datetime.datetime = CapturedDateTime
        datetime.date = CapturedDate
        if self.namespace is not None:
            installed = (
                (sample, wrapped_sample),
                (choice, wrapped_choice),
                (randint, wrapped_randint),
                (shuffle, wrapped_shuffle),
                (uuid4, wrapped_uuid4),
                (now, CapturedDateTime.now),
                (today, CapturedDate.today),
                (original_datetime, CapturedDateTime),
                (original_date, CapturedDate),
            )
            for key, value in list(self.namespace.items()):
                for original, wrapper in installed:
                    if value is original:
                        self.namespace[key] = wrapper
                        self._names.append((key, original))
                        break
        return self

    def __exit__(self, *exc: object) -> None:
        if self.namespace is not None:
            for key, original in self._names:
                self.namespace[key] = original
            self._names.clear()
        for owner, name, original in self._saved:
            setattr(owner, name, original)
        self._saved.clear()


class RecorderV5:
    def __init__(
        self,
        episode_id: str,
        task_id: str,
        provenance: str,
        model: str = "frozen_fixture",
        controller_sha256: str | None = None,
    ) -> None:
        self.episode_id = episode_id
        self.task_id = task_id
        self.provenance = provenance
        self.model = model
        self.v4 = RecorderV4()
        self.ledger = ObservationLedger(
            provenance,
            model,
            controller_sha256 or sha256_text("fixed-action"),
            sha256_text(RECORDER_VERSION),
        )
        self.random_ops: list[dict[str, Any]] = []
        self.decisions: list[dict[str, Any]] = []
        self.model_turns: list[dict[str, str]] = []
        self.cells: list[dict[str, Any]] = []
        self.initial_environment: dict[str, Any] = {}
        self._cell_random: list[dict[str, Any]] = []
        self._pending: list[dict[str, Any]] = []
        self._attached = False
        self.sealed = False

    def begin_cell(self, code: str) -> None:
        self._cell_random = []
        self.v4.begin_code(code)
        self.ledger.begin_cell()

    def end_cell(self, code: str, message: str, calls: list[dict[str, Any]], link_prompt: bool = True) -> None:
        self.v4.end_code()
        for call in calls:
            self.ledger.note_runtime(call["app"], call["action"], bool(call["success"]), list(call["field_names"]))
        feedback = "execution:" + ("ok" if str(message).startswith("Execution successful") else "error")
        self.ledger.finish_cell(str(message))
        if link_prompt:
            self.ledger.observe_prompt(code)
        self.decisions.append(
            {
                "action_ids": [f"{call['app']}.{call['action']}" for call in calls],
                "action_source": "agent_controller" if not link_prompt else "frozen_fixture",
                "code_sha256": sha256_text(code),
                "feedback_sha256": sha256_text(feedback),
                "input_sha256": sha256_text(code),
                "parameter_names": sorted({name for call in calls for name in call["parameter_names"]}),
                "random_output_sha256": [sha256_text(canonical(item["output"])) for item in self._cell_random],
            }
        )
        self.random_ops.extend(self._cell_random)

    def attach(self, world: Any, initial_environment: dict[str, Any] | None = None) -> None:
        if self._attached:
            return
        install(world, self)
        current = world.requester.request

        def wrapped(
            _app_name: str,
            _api_name: str,
            client: Any = None,
            raise_on_failure: bool | None = None,
            show: bool = False,
            track: bool = True,
            **data: Any,
        ) -> Any:
            snapshot = copy.deepcopy(data)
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
                if _api_name != "show_active_task":
                    self._pending.append(
                        {
                            "action": _api_name,
                            "app": _app_name,
                            "arguments": snapshot,
                            "result": None,
                            "success": False,
                        }
                    )
                raise
            if _api_name != "show_active_task":
                self._pending.append(
                    {
                        "action": _api_name,
                        "app": _app_name,
                        "arguments": snapshot,
                        "result": copy.deepcopy(result),
                        "success": True,
                    }
                )
            return result

        wrapped._v5_wrapped = True  # type: ignore[attr-defined]
        world.requester.request = wrapped
        self._world = world
        if initial_environment:
            self.initial_environment.update(initial_environment)
        task = world.task
        self.initial_environment.setdefault("db_version", str(getattr(task, "db_version", "")))
        self.initial_environment.setdefault("task_id", self.task_id)
        seed = getattr(world, "random_seed", None)
        self.initial_environment.setdefault("world_random_seed", int(seed) if isinstance(seed, int) else 100)
        self._attached = True

    def note_model_turn(self, messages: Any, response: Any) -> None:
        prompt = _prompt_text(messages)
        output = _model_output(response)
        self.model_turns.append({"model_output": output, "prompt": prompt})
        prompt_hash = self.ledger.observe_prompt(prompt)
        self.decisions.append(
            {
                "action_source": "agent_controller",
                "model_output_sha256": sha256_text(output),
                "prompt_retained_in_restricted_store": True,
                "prompt_sha256": prompt_hash,
            }
        )

    def run_cell(self, code: str, thunk: Any) -> Any:
        self.begin_cell(code)
        self._pending.clear()
        self._cell_random = []
        produced: Any = None
        try:
            world = getattr(self, "_world", None)
            shell = getattr(world, "shell", None) if world is not None else None
            namespace = getattr(shell, "user_ns", None) if shell is not None else None
            with self.capture_random(namespace):
                produced = thunk()
            return produced
        finally:
            message = "" if produced is None else str(produced)
            calls = []
            for item in self._pending:
                calls.append(
                    {
                        "action": item["action"],
                        "app": item["app"],
                        "field_names": sorted(item["arguments"]),
                        "parameter_names": sorted(item["arguments"]),
                        "success": item["success"],
                    }
                )
            self.cells.append(
                {
                    "calls": [_plain(item) for item in self._pending],
                    "code": code,
                    "output": message,
                    "random_ops": [_plain(item) for item in self._cell_random],
                }
            )
            self.end_cell(code, message, calls, link_prompt=False)
            self._pending.clear()

    def capture_random(self, namespace: dict[str, Any] | None = None) -> RandomCapture:
        return RandomCapture(self._cell_random, namespace)

def _prompt_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return canonical(messages)
    parts = []
    for message in messages:
        if not isinstance(message, dict):
            parts.append(str(message))
            continue
        content = message.get("content")
        if not isinstance(content, str):
            content = canonical(content)
        parts.append(f"{message.get('role') or 'user'}\n{content}")
    return "\n".join(parts)


def _model_output(response: Any) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except Exception:
        content = response
    return content if isinstance(content, str) else canonical(content)


def restricted_body(recorder: RecorderV5) -> dict[str, Any]:
    return {
        "cells": recorder.cells,
        "episode_id": recorder.episode_id,
        "initial_environment": recorder.initial_environment,
        "model_turns": recorder.model_turns,
        "task_id": recorder.task_id,
    }


def install(world: Any, recorder: RecorderV5) -> None:
    install_request_hook(world.requester, recorder.v4)
