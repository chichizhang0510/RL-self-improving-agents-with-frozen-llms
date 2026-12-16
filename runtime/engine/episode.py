"""Separate AppWorld runner for the conditioned-recovery and measured-cost study."""

from __future__ import annotations

import faulthandler

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
faulthandler.enable(all_threads=True)
# AppWorld freezes time (freezegun) from world creation to close inside this arm
# process; keep a reference to the real clock in a dict (freezegun only rewrites
# module attributes) for stage markers, wall time and the usage refresh.
_REAL_CLOCK = {"time": time.time}
HERE = Path(__file__).resolve().parent
import env87  # noqa: E402
import explore98  # noqa: E402
import graph_bridge  # noqa: E402
import plan102  # noqa: E402
import score_live102  # noqa: E402

from appworld_events import observations
import reward as measured_reward
import loop98  # noqa: E402
import layouts
import policy_c1  # noqa: E402

REPO = env87.REPO
APPWORLD_ROOT = Path(os.environ["APPWORLD_ROOT"])
OUT = env87.OUT

V2LOOP = env87.v2("loop")
MODEL = "deepseek-flash"
URL = "https://api.deepseek.com/chat/completions"
MAX_TOKENS = 400
RETRIES = 1
MANIFEST = OUT / "manifest.json"
USAGE = {"calls": 0, "completion_tokens": 0, "http_errors": 0, "prompt_tokens": 0}
GLOBAL = {"checked": 0.0, "calls": 0, "completion_tokens": 0, "prompt_tokens": 0}
CAPS: dict[str, Any] = {}
_LOCAL: dict[str, Any] = {}
USAGE_REFRESH_SEC = 5


def code_fingerprint(job: dict[str, Any]) -> None:
    """#102b: sha256 of every repo .py module loaded by this arm (lets the manifest list be audited)."""
    rows = {}
    for module in list(sys.modules.values()):
        path = str(getattr(module, "__file__", "") or "")
        if path.endswith(".py") and path.startswith(str(REPO)) and os.path.isfile(path):
            rows[path[len(str(REPO)) + 1:]] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    name = job.get("episode_id") or "unknown"
    write_json(OUT / "episodes" / name / "code_fingerprint.json", {"modules": dict(sorted(rows.items()))})


def stage(name: str) -> None:
    """Stage marker (no content) so a crash log shows how far the arm got."""
    sys.stderr.write("[d102b stage] {0} pid={1} t={2:.1f}\n".format(name, os.getpid(), _REAL_CLOCK["time"]()))
    sys.stderr.flush()


def patch_diskcache() -> str:
    # Per-process cache dir avoids SQLite lock storms under many concurrent AppWorlds.
    alt = str(OUT / ".gpt3cache" / ("pid_" + str(os.getpid())))
    os.makedirs(alt, exist_ok=True)
    try:
        import diskcache
        import diskcache.core as core
    except Exception:
        return alt
    if getattr(core.Cache, "_patched_102", False):
        return alt
    Orig = core.Cache

    class Patched(Orig):  # type: ignore[misc,valid-type]
        _patched_102 = True

        def __init__(self, directory=None, *args, **kwargs):
            text = str(directory) if directory is not None else ""
            if directory is not None and ("gpt3calls" in text or "litellmcalls" in text or "/.cache/" in text or "diskcache" in text):
                directory = alt
            super().__init__(directory, *args, **kwargs)

    core.Cache = Patched
    diskcache.Cache = Patched
    return alt


def acquire_world_slot(max_slots: int = 12, wait_sec: float = 1.0) -> Path | None:
    """Optional soft marker only — #102 runs 4×3 arms in parallel by contract.

    Root-cause evidence showed RetryError came from caps KeyError, not slot pressure.
    Slot files are retained for observability; they do not gate startup.
    """
    del max_slots, wait_sec
    lock_dir = OUT / ".world_slots"
    lock_dir.mkdir(parents=True, exist_ok=True)
    path = lock_dir / ("slot_pid_{0}.lock".format(os.getpid()))
    path.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    return path


def release_world_slot(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except Exception:
        pass


def query_module():
    import provider
    return provider


def write_json(path: Path, body: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if V2LOOP.facts().leak(text, []):
        raise query_module().Pause("leak")
    temporary = path.with_suffix(path.suffix + ".tmp" + str(os.getpid()))
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def caps() -> dict[str, Any]:
    """Load stop-line caps. Missing/partial manifest must NOT KeyError inside LLM complete.

    Historical failure mode (#97/#102): KeyError('estimate') → tenacity RetryError →
    ENVIRONMENT_EXCEPTION with llm_calls=0. That is not an AppWorld/API root cause.
    """
    if not CAPS and MANIFEST.is_file():
        try:
            body = json.loads(MANIFEST.read_text(encoding="utf-8"))
            loaded = ((body.get("estimate") or {}).get("caps")) or {}
            if isinstance(loaded, dict) and loaded:
                CAPS.update(loaded)
        except Exception:
            CAPS.clear()
    if not CAPS:
        raise RuntimeError("Registered spending limits are required")
    # Guarantee keys complete_for reads, even if an old estimate shape is present.
    CAPS.setdefault("calls", 10**9)
    CAPS.setdefault("completion_tokens_stop", 10**9)
    CAPS.setdefault("prompt_tokens_stop", 10**9)
    return CAPS


def global_usage(force: bool = False) -> dict[str, int]:
    if not force and _REAL_CLOCK["time"]() - GLOBAL["checked"] < USAGE_REFRESH_SEC:
        return GLOBAL
    totals = {"calls": 0, "completion_tokens": 0, "prompt_tokens": 0}
    for path in (OUT / "usage").glob("provider_usage_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                totals["calls"] += 1
                totals["prompt_tokens"] += int(item["prompt_tokens"])
                totals["completion_tokens"] += int(item["completion_tokens"])
    GLOBAL.update(totals)
    GLOBAL["checked"] = _REAL_CLOCK["time"]()
    return GLOBAL


def ledger_path(worker: str) -> Path:
    return OUT / "usage" / "provider_usage_{0}.jsonl".format(worker)


_STUB_APPS = {"sp": "spotify", "ve": "venmo", "am": "amazon", "gm": "gmail"}
_STUB_STATE = {"turn": 0}


def _stub_script(episode_id: str, messages: list[dict[str, Any]]) -> str:
    """D103_STUB_LLM only: scripted zero-cost policy that calls real public app APIs (names read from api_docs)."""
    import re as _re

    parts = str(episode_id).split("_")
    app = _STUB_APPS[next(x for x in parts if x in _STUB_APPS)]
    turn = _STUB_STATE["turn"]
    _STUB_STATE["turn"] += 1
    if turn == 0:
        code = "print(apis.api_docs.show_api_descriptions(app_name={0!r}))".format(app)
    elif turn <= 3:
        text = " ".join(str(item.get("content") or "") for item in messages)
        names = []
        for name in _re.findall(r"['\"]name['\"]\s*:\s*['\"]([a-z_]+)['\"]", text):
            if name.startswith(("show_", "search_")) and name not in names:
                names.append(name)
        name = names[(turn - 1) % len(names)] if names else "show_account"
        code = "try:\n    print(type(apis.{0}.{1}()).__name__)\nexcept Exception as exc:\n    print(type(exc).__name__)".format(app, name)
    else:
        code = "apis.supervisor.complete_task()"
    return "\u0060\u0060\u0060python\n" + code + "\n\u0060\u0060\u0060"


def complete_for(episode_id: str, key: str, worker: str, prefix=None):
    served = 0
    def complete(**kwargs: Any) -> Any:
        nonlocal served
        import adapter

        messages = [
            {"role": item.get("role") or "user", "content": adapter.message_text(item.get("content"))}
            for item in kwargs.get("messages") or []
            if isinstance(item, dict)
        ]
        if not messages:
            raise RuntimeError("deepseek_no_messages")
        if prefix and served < len(prefix):
            content = prefix[served]
            served += 1
            stage("fork_prefix_call")
            return adapter.AdapterResponse(content, adapter.Usage(0, 0))
        # Zero-cost stub: no network, no DeepSeek. Used only by accept_e2e_stub103.
        if os.environ.get("D103_STUB_LLM") == "1":
            stage("llm_stub_call")
            prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
            prompt_tokens = max(1, prompt_chars // 4)
            completion_tokens = 8
            USAGE["calls"] += 1
            USAGE["prompt_tokens"] += prompt_tokens
            USAGE["completion_tokens"] += completion_tokens
            path = ledger_path(worker)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "completion_tokens": completion_tokens,
                            "episode": episode_id,
                            "prompt_tokens": prompt_tokens,
                            "stub": True,
                        }
                    )
                    + "\n"
                )
            # Minimal valid AppWorld agent step: end the episode without solving.
            content = _stub_script(episode_id, messages)
            return adapter.AdapterResponse(content, adapter.Usage(prompt_tokens, completion_tokens))
        if "--allow-paid" not in sys.argv or not key:
            raise RuntimeError("Paid mode requires explicit opt-in and a credential")
        limit = caps()
        usage_now = global_usage()
        if (
            usage_now["calls"] + 1 > limit["calls"]
            or usage_now["prompt_tokens"] >= limit["prompt_tokens_stop"]
            or usage_now["completion_tokens"] >= limit["completion_tokens_stop"]
        ):
            raise query_module().Pause("cap")
        payload = {
            "max_tokens": min(int(kwargs.get("max_tokens") or MAX_TOKENS), MAX_TOKENS),
            "messages": messages,
            "model": MODEL,
            "stream": False,
            "temperature": 0,
            "thinking": {"type": "disabled"},
        }
        data = json.dumps(payload).encode()
        import spending
        reserve=plan102.usd(len(json.dumps(payload,ensure_ascii=False).encode())+1024,MAX_TOKENS)
        if not spending.change(OUT,limit,reserve):raise query_module().Pause("cap")
        stage("llm_call_attempt")
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        body = None
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(urllib.request.Request(URL, data=data, headers=headers), timeout=120) as response:
                    body = json.loads(response.read())
                break
            except urllib.error.HTTPError as exc:
                USAGE["http_errors"] += 1
                if exc.code in (401, 402, 403):
                    raise query_module().Pause("charge") from None
                if exc.code in (400, 422) or attempt == RETRIES - 1:
                    raise RuntimeError("deepseek_http_{0}".format(exc.code)) from None
                time.sleep(5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError):
                USAGE["http_errors"] += 1
                if attempt == RETRIES - 1:
                    raise RuntimeError("deepseek_unreachable") from None
                time.sleep(5 * (attempt + 1))
        usage = body.get("usage") if isinstance(body, dict) else None
        if not isinstance(usage, dict) or "prompt_tokens" not in usage or "completion_tokens" not in usage:
            raise query_module().Pause("usage_missing")
        prompt_tokens = int(usage["prompt_tokens"])
        completion_tokens = int(usage["completion_tokens"])
        spending.change(OUT,limit,reserve,plan102.usd(prompt_tokens,completion_tokens))
        USAGE["calls"] += 1
        USAGE["prompt_tokens"] += prompt_tokens
        USAGE["completion_tokens"] += completion_tokens
        path = ledger_path(worker)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"completion_tokens": completion_tokens, "episode": episode_id, "prompt_tokens": prompt_tokens}) + "\n")
        content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return adapter.AdapterResponse(content, adapter.Usage(prompt_tokens, completion_tokens))

    return complete


def explore_for(job: dict[str, Any]) -> tuple[str, float]:
    return str(job.get("explore_mode") or "none"), float(job.get("eps") or 0.0)


def load_weights(job: dict[str, Any]) -> dict[str, list[float]] | None:
    arm = job["arm"]
    if arm == "NO_QUERY":
        return None
    if arm == "C1_ZERO":
        return policy_c1.zeros()
    path_text = job.get("weights_path")
    if not path_text:
        return policy_c1.zeros()
    body = json.loads(Path(path_text).read_text(encoding="utf-8"))
    if "weights" in body:
        body = body["weights"]
    return {"candidate": [float(x) for x in body["candidate"]], "category": [float(x) for x in body["category"]]}


def load_visit_book(path: str | None) -> explore98.VisitBook | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        book = explore98.VisitBook()
        book.begin_group()
        return book
    body = json.loads(p.read_text(encoding="utf-8"))
    book = explore98.VisitBook()
    book.dst_counts = {str(k): int(v) for k, v in (body.get("visit_dst") or {}).items()}
    book.cat_counts = {str(k): int(v) for k, v in (body.get("visit_cat") or {}).items()}
    # Freeze rarity baseline after loading cumulative counts (group-local explore).
    book.begin_group()
    return book


def save_visit_book(book: explore98.VisitBook | None, path: str | None) -> None:
    if book is None or not path:
        return
    write_json(
        Path(path),
        {"visit_dst": dict(book.dst_counts), "visit_cat": dict(book.cat_counts)},
    )


def run_episode(job: dict[str, Any], key: str, allowed: set[str]) -> dict[str, Any]:
    import agent_rollout as rollout
    from recorder_v5 import RecorderV5, restricted_body

    query = query_module()
    worker = "ep_{0}".format(os.getpid())
    name = job.get("episode_id") or plan102.episode_id(job["cat"], job["task_id"], job.get("arm_label", "RL"))
    folder = OUT / "episodes" / name
    summary_path = folder / "summary.json"
    if summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing.get("reward_contract") != os.environ.get("JOINT_REWARD", "whole_task_tokens_v1"):
            raise RuntimeError("existing episode uses a different reward contract")
        return existing
    graph_bridge.install(job["graph_path"])
    began = _REAL_CLOCK["time"]()
    slot = acquire_world_slot(max_slots=3)
    if slot is None:
        raise query_module().Pause("world_slot_timeout")
    try:
        return _run_episode_with_slot(job, key, allowed, name, folder, summary_path, began, slot, rollout, RecorderV5, restricted_body, query, worker)
    finally:
        release_world_slot(slot)
        controller = APPWORLD_ROOT / "experiments/outputs" / "d102b_controller_{0}".format(os.getpid())
        if controller.exists():
            shutil.rmtree(controller, ignore_errors=True)


def _run_episode_with_slot(job, key, allowed, name, folder, summary_path, began, slot, rollout, RecorderV5, restricted_body, query, worker):
    refused_before = len(env87.violations())
    mode, eps = explore_for(job)
    visit_book = explore98.VisitBook()
    visit_book.begin_group()
    weights = load_weights(job)
    delivery_mode = str(job.get("delivery_mode") or plan102.ARM_DELIVERY.get(job.get("arm_label") or "", "node"))
    session = loop98.make_session(
        job["task_id"],
        job["arm"],
        weights,
        int(job.get("sample_seed") or plan102.sample_seed(job["cat"], job["task_id"], job.get("arm_label", "RL"))),
        visit_book,
        eps,
        mode,
        layout_algo="C1",
        delivery_mode=delivery_mode,
    )
    from progress_evidence import detect,render
    sent=[]
    restored=[]
    prefix = None
    session.split_end_credit = bool(plan102.separate_end_credit())
    stage("session_built")
    holder: dict[str, Any] = {"text": "", "turn_chars": []}
    session.turns = lambda: len(holder["turn_chars"])
    faults: dict[str, str] = {}
    try:
        session.start()
    except Exception:
        raise query.Pause("navigation") from None
    holder["text"] = session.prompt_text()
    if V2LOOP.facts().leak(holder["text"], session.cases):
        raise query.Pause("leak")
    stage("policy_started")
    before = dict(USAGE)
    if rollout.RUNTIME.get("system") is None:
        rollout.SCRATCH = "d102b_controller_{0}".format(os.getpid())
        rollout._prepare()
    stage("appworld_system_prepared")
    rollout.SCRATCH = name
    rollout.RUNTIME["doc_guard"] = rollout.DocLoopGuard()
    complete = complete_for(name, key, worker, prefix)
    query.install_complete(complete)
    rollout.RUNTIME["base_completion"] = complete
    os.environ["APPWORLD_ROOT"] = str(APPWORLD_ROOT)
    recorder = RecorderV5(
        name,
        job["task_id"],
        "agent_controller_recorder_v5",
        model=MODEL,
        controller_sha256=query.sha_file(Path(rollout.__file__)),
    )
    recorder.initial_environment = {
        "arm": job["arm"],
        "eps": eps,
        "explore_mode": mode,
        "load_ground_truth_during_agent": False,
        "max_env_calls": 40,
        "max_llm_calls": 40,
        "model": MODEL,
        "task_id": job["task_id"],
        "temperature": 0,
        "thinking": "disabled",
        "world_random_seed": rollout.SEED,
    }
    rollout.RUNTIME["recorder_v5"] = recorder
    live_score = score_live102.reset()
    score_live102.set_stderr_log(folder / "restricted" / "score_stderr.log")
    score_live102.install()
    V2LOOP.bind(holder)
    if delivery_mode == "relation":
        # A fresh graph addition goes on the current model turn; old relations
        # are never reinserted by the graph into later turns.
        from experiments.code.recoma.react_controller import AppworldReactController
        def with_delta(controller, state, last_child):
            kind, prompt = V2LOOP.bind.original(controller, state, last_child)
            pending=list(session.delivery.pending)
            delta = session.take_graph_text()
            if job.get("online"):
                if delta:
                    sent.append(dict(turn=len(holder["turn_chars"])+1, chars=len(delta),
                        sha=hashlib.sha256(delta.encode()).hexdigest(),nodes=list(pending)))
                if recorder.cells and not restored:
                    event_now=detect(recorder.cells[-1],prompt)
                    if event_now:
                        state_hint=render(event_now,None,"status")
                        restored.append(dict(turn=len(holder["turn_chars"])+1,chars=len(state_hint)))
                        prompt+="\n\n"+state_hint+"\n"
            if delta and V2LOOP.facts().leak(delta, session.cases):
                raise query.Pause("leak")
            holder["turn_chars"].append(len(delta))
            return (kind, prompt + "\n\n" + delta + "\n") if delta else (kind, prompt)
        AppworldReactController.next_step_and_action_input = with_delta
    original_run_cell = recorder.run_cell

    def wrapped(code: str, thunk: Any) -> Any:
        output = original_run_cell(code, thunk)
        cell = recorder.cells[-1]
        if delivery_mode == "relation":
            session.observe_cell(cell)
        feedback = V2LOOP.public_feedback(cell)
        if feedback:
            try:
                session.after_cell(feedback)
            except Exception as exc:
                faults["navigation"] = type(exc).__name__
                raise
            holder["text"] = session.prompt_text()
            if V2LOOP.facts().leak(holder["text"], session.cases):
                raise query.Pause("leak")
        return output

    recorder.run_cell = wrapped
    scratch = APPWORLD_ROOT / "experiments/outputs" / rollout.SCRATCH
    natural: dict[str, Any] = {}
    package = None
    result = None
    error = ""
    stage("agent_start")
    try:
        result = rollout._run_agent(
            rollout.RUNTIME["system"],
            {"family": job["task_id"].rsplit("_", 1)[0], "task_id": job["task_id"]},
            {"calls": 0},
            name,
        )
        natural = {
            "llm_calls": int(result["episode"].get("llm_calls") or 0),
            "termination_reason": str(result["episode"].get("termination_reason") or ""),
        }
        package = restricted_body(recorder)
    except query.Pause:
        raise
    except RuntimeError as exc:
        if "ground truth" in str(exc):
            raise query.Pause("contamination") from None
        error = "runtime"
    except Exception:
        error = "exception"
    finally:
        V2LOOP.unbind()
        recorder.run_cell = original_run_cell
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
    if len(env87.violations()) > refused_before:
        raise query.Pause("isolation")
    if faults:
        raise query.Pause("navigation")
    if int(natural.get("llm_calls") or 0) == 0 and natural.get("termination_reason") == "environment_exception":
        # Infra-class: leave no summary so orchestrate_cat can retry once; keep exception evidence.
        evidence = {
            "episode_exception_type": (result or {}).get("episode", {}).get("exception_type") if isinstance(result, dict) else None,
            "episode_termination": natural.get("termination_reason"),
            "audit": (result or {}).get("audit") if isinstance(result, dict) else None,
            "llm_calls": natural.get("llm_calls"),
            "pid": os.getpid(),
            "task_id": job["task_id"],
            "caps_probe": {k: caps().get(k) for k in ("calls", "prompt_tokens_stop", "completion_tokens_stop")},
            "manifest_has_estimate": bool((json.loads(MANIFEST.read_text(encoding="utf-8")).get("estimate") if MANIFEST.is_file() else None)),
        }
        write_json(folder / "infra_exception.json", evidence)
        print(json.dumps({"infra": "environment_exception", "pid": os.getpid(), "task_id": job["task_id"], "exception_type": evidence["episode_exception_type"]}, ensure_ascii=False), flush=True)
        raise query.Pause("runner_exception")
    stage("agent_done")
    scored = {"reason": error, "task_outcome": "unevaluable"}
    scoring_contract = "live_v1"
    profile = {"called_complete_task": False, "call_count": 0, "sequence_sha256": ""}
    if package and package.get("cells"):
        restricted = folder / "restricted" / "replay.json"
        restricted.parent.mkdir(parents=True, exist_ok=True)
        restricted.write_text(json.dumps(package, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        os.chmod(restricted, 0o600)
        profile = query.action_profile(package)
    # #102b: live_v1 is the only reward contract, for every arm, cells or not.
    if error:
        scored = {"reason": "harness_" + error, "task_outcome": "unevaluable"}
    elif live_score.get("ns_suspect_before_score"):
        scored = {"reason": "ns_suspect_before_score", "task_outcome": "unevaluable"}
    elif live_score.get("scored") is not None:
        scored = {"reason": "", "task_outcome": "passed" if live_score["scored"] else "failed"}
    else:
        scored = {"reason": "live_score_unavailable:" + str(live_score.get("score_error") or "world_not_closed"), "task_outcome": "unevaluable"}
    write_json(
        folder / "scoring_diag.json",
        {
            "live": {key: live_score.get(key) for key in ("method", "scored", "score_error", "gt_attached_only_at_score", "diag_task_completed", "diag_pass_count", "diag_fail_count", "diag_open_worlds", "diag_experiment_name", "diag_strict")},
            "ns_suspect_count": len(live_score.get("ns_suspect_before_score") or []),
            "scoring_contract": scoring_contract,
            "replay_used_for_reward": False,
            "note": "live_v1: minimal GT attached only inside world.close(), after the agent loop; standard AppWorld evaluate on this arm's in-memory end state",
        },
    )
    outcome = str(scored.get("task_outcome") or "unevaluable")
    public = session.public_summary()
    checker_pass = 1.0 if outcome == "passed" else 0.0 if outcome == "failed" else None
    scoring_class = "natural_pass" if outcome == "passed" else "natural_fail" if outcome == "failed" else "live_unevaluable"
    # Billable controller-turn estimate (not used in v3 reward T).
    delivery_tokens = sum(holder["turn_chars"]) / plan102.CHARS_PER_TOKEN
    n_unique = int(public.get("n_unique_nodes") or len(set(public.get("path_nodes") or [])) or 0)
    t_graph = float(public.get("t_graph_tokens") or 0.0)
    if delivery_mode == "none":
        header = "Retrieved public notes for this task. An empty body means nothing was delivered."
        t_graph = len(header) / 4.0 if holder.get("turn_chars") else 0.0
        n_unique = 0
    used = {
        "completion_tokens": USAGE["completion_tokens"] - before["completion_tokens"],
        "prompt_tokens": USAGE["prompt_tokens"] - before["prompt_tokens"],
        "sends": USAGE["calls"] - before["calls"],
    }
    reward_contract = os.environ.get("JOINT_REWARD", "whole_task_tokens_v1")
    reward_value = checker_pass if reward_contract == "checker_v1" else measured_reward.score(checker_pass, used)
    wall = round(_REAL_CLOCK["time"]() - began, 2)
    failures = [] if not package else [
        f"{call.get('app')}.{call.get('action')}" for cell in package.get("cells", [])
        for call in cell.get("calls", [])
        if not call.get("success") and call.get("app") not in {"api_docs", "supervisor", "agent"}
    ]
    summary = dict(public)
    summary.update(
        {
            "algo": "C1" if job["arm"] in {"TC_RL_C1", "C1_ZERO"} else None,
            "arm": job.get("arm"),
            "arm_label": job.get("arm_label"),
            "cat": job.get("cat"),
            "call_count": profile["call_count"],
            "called_complete_task": profile["called_complete_task"],
            "checker": outcome,
            "checker_reason": scored.get("reason") or "",
            "scoring_class": scoring_class,
            "scoring_contract": scoring_contract,
            "live_score": {
                "method": live_score.get("method"),
                "scored": live_score.get("scored"),
                "score_error": live_score.get("score_error"),
                "gt_attached_only_at_score": live_score.get("gt_attached_only_at_score"),
                "ns_suspect_count": len(live_score.get("ns_suspect_before_score") or []),
            },
            "checkpoint_source": job.get("arm_label"),
            "delivery_tokens": delivery_tokens,
            "delivery_mode": delivery_mode,
            "n_unique_nodes": n_unique,
            "t_graph_tokens": t_graph,
            "graph_delivery_chars": public.get("graph_delivery_chars"),
            "path_nodes": public.get("path_nodes"),
            "first_delivery_nodes": public.get("first_delivery_nodes"),
            "relation_rows": public.get("relation_rows"),
            "path_tools": public.get("path_tools"),
            "path_tools_count": public.get("path_tools_count"),
            "hit_follow_cap": public.get("hit_follow_cap"),
            "hit_trigger_cap": public.get("hit_trigger_cap"),
            "graph_snapshot_sha256": __import__("hashlib").sha256(Path(job["graph_path"]).read_bytes()).hexdigest() if job.get("graph_path") else None,
            "weights_snapshot_sha256": __import__("hashlib").sha256(Path(job["weights_path"]).read_bytes()).hexdigest() if job.get("weights_path") else None,
            "episode_id": name,
            "error": error,
            "fresh_os_process_per_episode": True,
            "full_task_cost": {
                "delivery_characters_added": sum(holder["turn_chars"]),
                "attributed_delivery": None if delivery_mode == "relation" else loop98.attributed_cost(
                    public["deliveries"], holder["turn_chars"]
                ),
                "completion_tokens": used["completion_tokens"],
                "estimated_usd": round(plan102.usd(used["prompt_tokens"], used["completion_tokens"]), 6),
                "model_calls": used["sends"],
                "prompt_tokens": used["prompt_tokens"],
                "wall_seconds": wall,
            },
            # #105: the update uses the summed gradient; the end_after bucket is also stored separately for inspection.
            "grad_candidate": [a + b for a, b in zip(session.grad_candidate, getattr(session, "grad_candidate_end_after", None) or session.grad_candidate)],
            "grad_category": [a + b for a, b in zip(session.grad_category, getattr(session, "grad_category_end_after", None) or session.grad_category)],
            "grad_candidate_main": list(session.grad_candidate),
            "grad_category_main": list(session.grad_category),
            "grad_candidate_end_after": list(getattr(session, "grad_candidate_end_after", [])),
            "grad_category_end_after": list(getattr(session, "grad_category_end_after", [])),
            "end_kinds": list(getattr(session, "end_kinds", [])),
            "split_end_credit": bool(getattr(session, "split_end_credit", False)),
            "legacy_reward_104b": None if checker_pass is None else plan102.legacy_reward_104b(checker_pass, n_unique, t_graph),
            "group": "{0}_{1}".format(job.get("cat"), job["task_id"]),
            "llm_calls": natural.get("llm_calls", 0),
            "log_probability": public.get("log_probability"),
            "order": job.get("order"),
            "phase": "online",
            "pid": os.getpid(),
            "repeat": None,
            "reward": reward_value,
            "reward_contract": reward_contract,
            "diagnostic_trigger": session.diagnostic_trigger,
            "sent":sent,"restored":restored,
            "failed_business_calls": len(failures),
            "repeated_failed_business_calls": len(failures) - len(set(failures)),
            "conditioned_recovery_deliveries": session.delivery.delivered_sources,
            "recovery_log": session.recovery_log,
            "seed": job.get("sample_seed"),
            "sequence_sha256": profile["sequence_sha256"],
            "stratum": "online_cat_{0}".format(job.get("cat")),
            "task_id": job["task_id"],
            "termination_reason": natural.get("termination_reason", error),
            "usage": used,
            "visit_episode_cat": list(visit_book.episode_cat) if visit_book is not None else [],
            "visit_episode_dst": list(visit_book.episode_dst) if visit_book is not None else [],
            "wall_seconds": wall,
            "worker": worker,
        }
    )
    write_json(summary_path, summary)
    stage("summary_written")
    return summary


def main() -> None:
    if "--one-job" not in sys.argv:
        raise RuntimeError("expected --one-job PATH.json")
    stage("process_start")
    patch_diskcache()
    path = Path(sys.argv[sys.argv.index("--one-job") + 1])
    job = json.loads(path.read_text(encoding="utf-8"))
    if plan102.is_forbidden_task(job["task_id"]):
        raise RuntimeError("forbidden task")
    env87.install(plan102.registered_tasks(), "runtime")
    query = query_module()  # also puts the recorder/ledger folders on sys.path
    key = os.environ.pop("DEEPSEEK_API_KEY", "")
    if os.environ.get("D103_STUB_LLM") != "1" and ("--allow-paid" not in sys.argv or not key):
        raise RuntimeError("Use the public CLI to authorize model usage.")
    allowed = set(plan102.registered_tasks())
    stage("env_installed")
    try:
        summary = run_episode(job, key, allowed)
    except query_module().Pause as exc:
        print(json.dumps({"paused": exc.code, "pid": os.getpid()}), flush=True)
        code_fingerprint(job)
        sys.exit(2)
    code_fingerprint(job)
    print(
        json.dumps(
            {
                "checker": summary.get("checker"),
                "episode_id": summary.get("episode_id"),
                "phase": summary.get("phase"),
                "pid": os.getpid(),
            },
            ensure_ascii=False,
        )
    )
