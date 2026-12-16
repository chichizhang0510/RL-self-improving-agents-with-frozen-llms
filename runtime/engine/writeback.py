"""Commit observed recovery evidence alongside the completed episode."""
from datetime import datetime, timezone

from appworld_events import source_rows
from recovery import merge


def commit(store, path, *, task_id, episode_id, outcome, package, completed_at=None):
    graph = store.load_graph(path)
    result = store.writeback_from_rl(
        graph, task_id=task_id, episode_id=episode_id, outcome=outcome, package=package
    )
    if result["applied"]:
        rows = source_rows(
            package, task_id, episode_id, outcome,
            completed_at or datetime.now(timezone.utc).isoformat(),
        )
        graph["conditioned_recovery"] = merge(graph.get("conditioned_recovery", []) + rows)
        result["conditioned_recovery_count"] = len(rows)
        from progress_evidence import batch, writeback
        evidence = graph.setdefault("batch_evidence", {"nodes": {}, "edges": {}})
        cid = result["case_id"]
        for i, cell in enumerate(package["cells"],1):
            writeback(evidence,batch(cell),dict(task=task_id,episode=episode_id,case=cid,
                turn=i,time=graph["records"][-1]["time"],outcome=outcome))
        graph["cards"][cid]["batch_modes"] = sorted(n for n,refs in evidence["nodes"].items()
            if any(r["case"]==cid for r in refs.values()))
        result["batch_modes"]=graph["cards"][cid]["batch_modes"]
        store.save_graph(graph, path)
    return result
