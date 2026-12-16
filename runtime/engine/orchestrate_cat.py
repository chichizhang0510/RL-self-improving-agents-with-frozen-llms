from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
import env87  # noqa: E402
import graph_store  # noqa: E402
import plan102  # noqa: E402
import policy_c1  # noqa: E402
import writeback

OUT = env87.OUT
PYTHON = sys.executable
PROGRESS = OUT / "progress.jsonl"
JOBS_DIR = OUT / "jobs"
DEADLINE_FILE = OUT / "orchestrate_deadline.json"
ARM_PIDS_DIR = OUT / "arm_pids"
RUNNING: dict[int, subprocess.Popen] = {}
CURRENT: dict[str, Any] = {"cat": None}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def note(event: str, fields: dict[str, Any]) -> None:
    row = {"event": event, "time": now(), **fields}
    line = json.dumps(row, ensure_ascii=False, sort_keys=True)
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    with PROGRESS.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
    # Mirror to stdout so category logs are non-empty under python -u.
    print(line, flush=True)


def write_json(path: Path, body: dict[str, Any]) -> None:
    """Atomic JSON write (tmp + fsync + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp" + str(os.getpid()))
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_cat_state(cat: str) -> None:
    plan102.cat_dir(cat).mkdir(parents=True, exist_ok=True)
    gpath = plan102.graph_path(cat)
    wpath = plan102.weights_path(cat)
    if not gpath.is_file():
        graph_store.init_graph(cat, gpath)
    if not wpath.is_file():
        write_json(wpath, policy_c1.zeros())


def _save_arm_pids(cat: str) -> None:
    write_json(ARM_PIDS_DIR / (cat + ".json"), {"cat": cat, "pids": sorted(RUNNING)})


# Keep log file handles open for the life of the child (closing parent fd can truncate diagnostics).
_LOG_HANDLES: dict[int, Any] = {}


def spawn_arm(job: dict[str, Any]) -> subprocess.Popen:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    job_path = JOBS_DIR / (job["episode_id"] + ".json")
    write_json(job_path, job)
    log_path = OUT / "logs" / (job["episode_id"] + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONFAULTHANDLER"] = "1"
    # Limit BLAS threads when many AppWorld workers run concurrently.
    for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        env[_k] = "1"
    log_handle = log_path.open("a", encoding="utf-8", buffering=1)
    log_handle.write("[spawn] {0} arm={1} task={2}\n".format(now(), job.get("arm_label"), job.get("task_id")))
    log_handle.flush()
    proc = subprocess.Popen(
        [PYTHON, "-u", str(HERE / "worker.py"), "--one-job", str(job_path)] + (["--allow-paid"] if "--allow-paid" in sys.argv else []),
        cwd=str(OUT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
        close_fds=True,
    )
    _LOG_HANDLES[proc.pid] = log_handle
    RUNNING[proc.pid] = proc
    _save_arm_pids(job["cat"])
    return proc


def terminate_running(signum: int | None = None, _frame: Any = None) -> None:
    for pid, proc in list(RUNNING.items()):
        if proc.poll() is None:
            try:
                os.killpg(pid, signal.SIGTERM)
            except OSError:
                pass
    deadline_kill = time.time() + 20
    for pid, proc in list(RUNNING.items()):
        try:
            proc.wait(timeout=max(0.1, deadline_kill - time.time()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
    if signum is not None:
        note("cat_signal_terminate", {"cat": CURRENT["cat"], "signal": int(signum), "arms_terminated": sorted(RUNNING)})
        RUNNING.clear()
        if CURRENT["cat"]:
            _save_arm_pids(CURRENT["cat"])
        sys.exit(143)


def snapshot_task(cat: str, task_id: str) -> tuple[Path, Path]:
    """Freeze graph+weights for this task once; a resumed task reuses its snapshot."""
    snap_dir = plan102.cat_dir(cat) / "snapshots" / task_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    graph_snap = snap_dir / "graph_state.json"
    weights_snap = snap_dir / "weights.json"
    if not (graph_snap.is_file() and weights_snap.is_file()):
        for source, target in ((plan102.graph_path(cat), graph_snap), (plan102.weights_path(cat), weights_snap)):
            temporary = target.with_name(target.name + ".tmp" + str(os.getpid()))
            shutil.copy2(source, temporary)
            temporary.replace(target)
    return graph_snap, weights_snap
