"""Inject per-process graph_state path into loop98 sessions."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import graph_store

_ACTIVE = False
_GRAPH_PATH: Path | None = None


def install(graph_path: str | Path) -> None:
    global _ACTIVE, _GRAPH_PATH
    _GRAPH_PATH = Path(graph_path)
    graph_store.bind_path(_GRAPH_PATH)
    graph_store.env87.bind_graph_records(_GRAPH_PATH)  # #102b: writeback records join the policy index
    _ACTIVE = True
    os.environ["GRAPH_STATE_PATH"] = str(_GRAPH_PATH)


def active() -> bool:
    return _ACTIVE and _GRAPH_PATH is not None


def context_for(task_id: str) -> dict[str, Any]:
    if _GRAPH_PATH is None:
        raise RuntimeError("graph_bridge not installed")
    return graph_store.load_view(task_id, _GRAPH_PATH)
