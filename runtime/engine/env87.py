from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
FORM = HERE
REPO = HERE.parent
V2 = HERE
OUT = Path(os.environ["D103_OUT"]).resolve()
BUNDLE = OUT / "bundle" / "bundle.json"
TASKS = Path(os.environ["APPWORLD_ROOT"]) / "data" / "tasks"
LEXICON = (
    ("simple note", "simple_note"),
    ("text message", "phone"),
    ("voice message", "phone"),
    ("spotify", "spotify"),
    ("venmo", "venmo"),
    ("phone", "phone"),
    ("file system", "file_system"),
)
EXTRA_APP_LEXICON = (("amazon", "amazon"), ("gmail", "gmail"), ("e-mail", "gmail"), ("email", "gmail"))
_GRAPH_RECORDS: dict[str, Any] = {"path": None}
WORD = re.compile(r"[a-z0-9]{3,}")
FAMILY = re.compile(r'"family":\s*"([0-9a-f]+)"')
STATE: dict[str, Any] = {"mode": "runtime", "tasks": (), "violations": [], "opened": []}


def registered_tasks() -> tuple[str, ...]:
    return tuple(STATE["tasks"])


def _path_of(args: tuple) -> str:
    if not args:
        return ""
    head = args[0]
    if isinstance(head, bytes):
        return head.decode(errors="ignore")
    if isinstance(head, (str, Path)):
        return str(head)
    return ""


def _refusal(path: str) -> str:
    tasks = str(TASKS)
    if path.startswith(tasks + os.sep):
        rest = path[len(tasks) + 1:].split(os.sep)
        task = rest[0]
        if task not in STATE["tasks"]:
            return "unregistered task directory"
        if STATE["mode"] == "build" and rest[1:] != ["specs.json"]:
            return "build mode reads only the public specs"
        return ""
    return ""


def _guard(event: str, args: tuple) -> None:
    if event != "open":
        return
    path = _path_of(args)
    if not path:
        return
    path = os.path.abspath(path)
    reason = _refusal(path)
    if reason:
        STATE["violations"].append({"path": path[len(str(REPO)) + 1:] if path.startswith(str(REPO)) else path, "reason": reason})
        raise PermissionError(reason + ": " + path)
    if path.startswith(str(REPO)) and not path.endswith((".pyc", ".py")):
        STATE["opened"].append(path[len(str(REPO)) + 1:])


def install(tasks: tuple[str, ...], mode: str = "runtime") -> None:
    if mode not in {"build", "runtime"}:
        raise ValueError(mode)
    STATE["tasks"] = tuple(tasks)
    STATE["mode"] = mode
    if not STATE.get("installed"):
        sys.addaudithook(_guard)
        STATE["installed"] = True


def violations() -> list[dict[str, str]]:
    return list(STATE["violations"])


def _load_as(name: str, path: Path) -> Any:
    existing = sys.modules.get(name)
    if existing is not None and str(getattr(existing, "__file__", "")) == str(path):
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(name + " missing")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


V2_MODULES: dict[str, Any] = {}
for _name in ("plan", "policy", "features", "loop"):
    V2_MODULES[_name] = _load_as(_name, V2 / (_name + ".py"))
def v2(name: str) -> Any:
    module = V2_MODULES[name]
    if sys.modules.get(name) is not module:
        raise RuntimeError("v2 module was shadowed: " + name)
    return module


def detect_apps(task_id):
    spec = json.loads((TASKS / task_id / "specs.json").read_text())
    lowered = str(spec["instruction"]).lower()
    return sorted({app for word, app in LEXICON + EXTRA_APP_LEXICON if word in lowered})


def bind_graph_records(path: Any) -> None:
    """#102b: experience records written back into the category graph join the policy index."""
    _GRAPH_RECORDS["path"] = str(path) if path else None


def tokenize(text: str) -> list[str]:
    return sorted(set(WORD.findall(str(text).lower())))


def sha_body(body: Any) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


_BUNDLE: dict[str, Any] = {}


def bundle() -> dict[str, Any]:
    if "body" not in _BUNDLE:
        body = json.loads(BUNDLE.read_text(encoding="utf-8"))
        digest = body.pop("sha256")
        if sha_body(body) != digest:
            raise RuntimeError("bundle hash mismatch")
        body["sha256"] = digest
        _BUNDLE["body"] = body
    return _BUNDLE["body"]


def scoped_snapshot(task_id: str) -> dict[str, Any]:
    """#103 v3: same-family *prior* tasks are visible; only the current task_id is held out.

    Legacy V2 withheld-family exclusion remains (cleared to empty in #102b/#103).
    Bundle/history records without task_id still follow the old family!=current rule
    so pre-#103 corpus cards do not re-enter as same-family leakage.
    """
    plan = v2("plan")
    family = task_id.rsplit("_", 1)[0]
    body = dict(bundle()["snapshot"])
    records = list(body["records"])
    path = _GRAPH_RECORDS.get("path")
    if path:
        graph = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {str(record["case_id"]) for record in records}
        records += [record for record in graph.get("records") or [] if str(record["case_id"]) not in known]

    def keep(record: dict[str, Any]) -> bool:
        rec_family = str(record.get("family") or "")
        if rec_family in plan.WITHHELD_FAMILIES:
            return False
        rec_task = str(record.get("task_id") or "")
        if rec_task and rec_task == task_id:
            return False  # never the current task's own episode
        if rec_family == family:
            # Same-family allowed only for prior tasks with an explicit other task_id
            # (RL writebacks). Bundle rows without task_id stay excluded.
            return bool(rec_task) and rec_task != task_id
        return True

    body["records"] = [record for record in records if keep(record)]
    return body


def context_for(task_id):
    raise RuntimeError("No pre-task snapshot is bound")
