"""Graph overlay and turn-scoped delivery for condition-matched evidence."""
from __future__ import annotations

from datetime import datetime

from recovery import evidence_line


def augment(outgoing, cards, rows, task_id, cutoff):
    outgoing = {node: list(edges) for node, edges in outgoing.items()}
    cards = dict(cards)
    nodes = {}
    added = {}
    case_by_episode = {c["episode_id"]: cid for cid, c in cards.items()
                       if isinstance(c, dict) and c.get("episode_id")}

    def edge(src, dst, relation, conditional=None):
        key = f"{src}|{dst}|{relation}"
        old = added.get(key)
        if old is None:
            old = {"id": key, "src": src, "dst": dst, "relation": relation,
                   "evidence": 1, "conditions": set()}
            added[key] = old
            outgoing.setdefault(src, []).append(old)
        if conditional:
            old["conditions"].add(conditional)

    for row in rows:
        refs=[s for s in row['sources'] if s['task']!=task_id and
              datetime.fromisoformat(s['completed_at'])<cutoff and s['episode'] in case_by_episode]
        if not any(s['retry_ok'] for s in refs):
            continue
        condition=tuple(row['condition'])
        repair='repair:'+row['id']
        nodes[repair]=dict(condition=condition,sources=refs,text=evidence_line(dict(row,sources=refs)))
        edge('tool:'+condition[0],repair,'observed_recovery',condition)
        for ref in refs:
            edge('case:'+case_by_episode[ref['episode']],repair,'observed_recovery',condition)
        for binding in row['operation']['bindings']:
            edge(repair,'tool:'+binding['tool'],'verified_field_source',condition)
    return outgoing, cards, nodes


class Delivery:
    def __init__(self, nodes):
        self.repairs = nodes
        self.active = set()
        self.read = set()
        self.pending = {}
        self.delivered_sources = []

    def observe(self, observations):
        # Use the last visible event for each API in the cell.
        for tool, condition in observations:
            self.active = {cond for cond in self.active if cond[0] != tool}
            if condition:
                self.active.add(condition)
        for node in list(self.pending):
            if node in self.repairs and self.repairs[node]["condition"] not in self.active:
                # Keep it eligible for a future explicit read if it was never sent.
                del self.pending[node]

    def allowed(self, edge):
        conditions = edge.get("conditions")
        return not conditions or bool(conditions & self.active)

    def read_node(self, node, signature):
        if node in self.read:
            return
        repair = self.repairs.get(node)
        if repair:
            if repair["condition"] in self.active:
                self.pending[node] = repair["text"]
        elif node.startswith(("tool:", "case:")) and signature:
            self.pending[node] = signature

    def take(self):
        selected = dict(self.pending)
        self.pending.clear()
        self.read.update(selected)
        self.delivered_sources.extend(
            {"node": node, "sources": self.repairs[node]["sources"]}
            for node in selected if node in self.repairs
        )
        return "\n".join(dict.fromkeys(selected.values()))
