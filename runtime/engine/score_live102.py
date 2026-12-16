"""Live official scoring on the agent world before close (#102).

Contract live_v1: agent runs with load_ground_truth=False. Immediately before
world.close(), attach Task.ground_truth in minimal mode and call the same
AppWorld.evaluate path used by the replay checker. GT is not present during
the agent loop (no answer leak into the interactive namespace).

Old episodes scored only via restricted replay remain labeled scoring_contract
replay_v0; this module does not rewrite them.
"""

from __future__ import annotations

import io
import os
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

_HOLDER: dict[str, Any] = {}
_INSTALLED = False
# #102b: evaluator stderr goes to a restricted (0600) per-episode file, never to the arm log.
_STDERR_LOG: dict[str, Any] = {"path": None}


def set_stderr_log(path: Any) -> None:
    _STDERR_LOG["path"] = str(path) if path else None


def holder() -> dict[str, Any]:
    return _HOLDER


def reset() -> dict[str, Any]:
    _HOLDER.clear()
    _HOLDER.update(
        {
            "scored": None,
            "method": None,
            "score_error": None,
            "gt_attached_only_at_score": False,
            "ns_suspect_before_score": [],
        }
    )
    return _HOLDER


def _evaluate(world: object) -> bool:
    import appworld.evaluator as evaluator

    original = evaluator.evaluate_task

    def quiet(*args: object, **kwargs: object) -> object:
        kwargs = dict(kwargs)
        kwargs["save_report"] = False
        return original(*args, **kwargs)

    evaluator.evaluate_task = quiet
    sink = io.StringIO()
    log_path = _STDERR_LOG.get("path")
    err = io.StringIO()
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        err = os.fdopen(fd, "a", encoding="utf-8")
    try:
        with redirect_stdout(sink), redirect_stderr(err):
            tracker = world.evaluate()
        # counts only (no test text / values): lets a failed score be diagnosed safely
        if os.environ.get("D102B_DIAG_STATE_DIR"):
            import traceback as _tb
            import appworld.evaluator as _ev
            try:
                with redirect_stdout(io.StringIO()):
                    _ev.evaluate_task(task_id=world.task_id, experiment_name=world.experiment_name, suppress_errors=False, save_report=False)
                _HOLDER["diag_strict"] = "no_exception"
            except BaseException as exc:  # noqa: BLE001 — type + frame locations only
                frames = ["{0}:{1}:{2}".format(os.path.basename(f.filename), f.lineno, f.name) for f in _tb.extract_tb(exc.__traceback__)]
                _HOLDER["diag_strict"] = {"type": type(exc).__name__, "frames": frames[-8:]}
        _HOLDER["diag_pass_count"] = int(len(tracker.passes))
        _HOLDER["diag_fail_count"] = int(len(tracker.failures))
        return bool(tracker.success)
    finally:
        sink.close()
        err.close()
        evaluator.evaluate_task = original


def _score_world(world: object) -> None:
    if _HOLDER.get("scored") is not None or _HOLDER.get("score_error"):
        return
    try:
        _score_world_inner(world)
    except Exception as exc:  # noqa: BLE001 — #102b: type only, never the message
        _HOLDER["score_error"] = "score_exception:" + type(exc).__name__
        _HOLDER["scored"] = None
        try:
            world.task.ground_truth = None
        except Exception:
            pass


def _score_world_inner(world: object) -> None:
    from appworld.task import Task

    ns = getattr(getattr(world, "shell", None), "user_ns", None) or {}
    # Only flag GT-like bindings; avoid false positives on ordinary API keys
    # containing substrings like "answer" / "expected".
    banned = {
        "ground_truth",
        "_ground_truth",
        "groundtruth",
        "task_ground_truth",
        "solution",
        "solutions",
        "expected_output",
        "expected_outputs",
    }
    suspect = [str(k) for k in ns if str(k).lower() in banned or str(k).lower().startswith("ground_truth")]
    _HOLDER["ns_suspect_before_score"] = suspect
    if suspect:
        _HOLDER["score_error"] = "ns_suspect_before_score"
        return
    if getattr(world.task, "ground_truth", None) is not None:
        _HOLDER["score_error"] = "ground_truth_present_before_score_attach"
        return
    task_id = str(getattr(world, "task_id", "") or getattr(world.task, "id", ""))
    gt_task = Task.load(task_id, load_ground_truth=True, ground_truth_mode="minimal")
    if gt_task.ground_truth is None:
        _HOLDER["score_error"] = "minimal_ground_truth_missing"
        return
    try:
        _HOLDER["diag_task_completed"] = bool(world.task_completed())
    except Exception as exc:  # noqa: BLE001
        _HOLDER["diag_task_completed"] = "exception:" + type(exc).__name__
    _HOLDER["diag_world_id"] = id(world)
    try:
        _HOLDER["diag_open_worlds"] = len(type(world).id_to_time_freezer)
    except Exception:  # noqa: BLE001
        _HOLDER["diag_open_worlds"] = None
    _HOLDER["diag_experiment_name"] = str(getattr(world, "experiment_name", ""))
    # Standard AppWorld flow: persist the end state to this experiment's on-disk dbs
    # (what evaluate_task falls back to) right before evaluating.
    world._save_state(world.output_db_home_path_on_disk)
    diag_dir = os.environ.get("D102B_DIAG_STATE_DIR")  # zero-cost diagnostics only; unset in real runs
    if diag_dir:
        world._save_state(os.path.join(diag_dir, "state"))
        import sys as _sys
        with open(os.path.join(diag_dir, "modules.txt"), "w") as handle:
            handle.write("\n".join(sorted("{0} {1}".format(k, getattr(v, "__file__", "")) for k, v in list(_sys.modules.items()))))
    world.task.ground_truth = gt_task.ground_truth
    _HOLDER["gt_attached_only_at_score"] = True
    try:
        _HOLDER["scored"] = _evaluate(world)
        _HOLDER["method"] = "live_world_evaluate_minimal_gt"
    except Exception as exc:  # noqa: BLE001 — record and allow replay fallback
        _HOLDER["score_error"] = "evaluate_exception:" + type(exc).__name__  # #102b: no message text
        _HOLDER["scored"] = None
    finally:
        # Drop GT reference before close/persist so agent artifacts stay GT-free.
        try:
            world.task.ground_truth = None
        except Exception:
            pass


def install() -> None:
    """Wrap RecorderV5.attach so world.close() live-scores once."""
    global _INSTALLED
    from recorder_v5 import RecorderV5

    if _INSTALLED and getattr(RecorderV5.attach, "_d102_live", False):
        return
    original = RecorderV5.attach

    def attach(self: Any, world: Any, initial_environment: dict[str, Any] | None = None) -> None:
        original(self, world, initial_environment)
        if getattr(world, "_d102_live_score_wrapped", False):
            return
        world._d102_live_score_wrapped = True
        real_close = world.close

        def close(*args: Any, **kwargs: Any) -> Any:
            _score_world(world)
            return real_close(*args, **kwargs)

        world.close = close  # type: ignore[method-assign]

    attach._d102_live = True  # type: ignore[attr-defined]
    RecorderV5.attach = attach  # type: ignore[method-assign]
    _INSTALLED = True
