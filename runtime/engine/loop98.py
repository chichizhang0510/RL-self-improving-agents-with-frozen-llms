"""#103 session: C1 layouts + relation/node delivery (v3)."""

from __future__ import annotations

import random
from typing import Any, Callable

import env87
import explore98
import layouts
import relation_view
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from graph_patch import Delivery, augment
from appworld_events import observations

LOOP = env87.v2("loop")
PLAN = env87.v2("plan")
POLICY_ARMS = frozenset({"TC_ZERO", "C1_ZERO", "C2_ZERO", "TC_RL_C1", "TC_RL_C2", "TOOL_ONLY", "MEMORY_ONLY"})
V2_ARMS = frozenset({"NO_QUERY", "DYNAMIC_FLAT", "DYNAMIC_FIXED"})


class Session98(LOOP.Session):
    def __init__(
        self,
        arm: str,
        view: dict[str, Any],
        snapshot: dict[str, Any],
        task_id: str,
        cards: dict[str, Any],
        tools: dict[str, Any],
        weights: dict[str, list[float]] | None,
        rng: random.Random,
        index: Any,
        layout: dict[str, Any],
        visit_book: Any | None = None,
        eps: float = 0.0,
        explore_mode: str = "none",
        side_mask: str = "both",
        delivery_mode: str = "node",
        repair_nodes: dict[str, Any] | None = None,
    ) -> None:
        if arm not in POLICY_ARMS | V2_ARMS:
            raise ValueError("unknown #98 arm: " + arm)
        if explore_mode not in {"none", "c1"}:
            raise ValueError("explore_mode")
        if side_mask not in {"both", "tool", "memory"}:
            raise ValueError("side_mask")
        if delivery_mode not in {"none", "node", "relation"}:
            raise ValueError("delivery_mode")
        # V2 Session raises if same-family records appear in snapshot and also drops
        # same-family cards. Pass a V2-safe snapshot to super, then restore priors.
        family = task_id.rsplit("_", 1)[0]
        safe_snapshot = dict(snapshot or {})
        safe_snapshot["records"] = [
            record
            for record in (snapshot.get("records") or [])
            if str(record.get("family") or "") != family
        ]
        super().__init__(arm, view, safe_snapshot, task_id, cards, tools, None, rng, index, None)
        # v3 §8: restore same-family prior-task experience cards (not current task).
        for case_id, card in cards.items():
            if not isinstance(card, dict):
                continue
            if str(card.get("task_id") or "") == task_id:
                continue
            self.cards[case_id] = card
        # Raise TEXT_CAP for relation mode (no content truncation); keep follow/trigger caps.
        if delivery_mode == "relation":
            self.text_cap = 10**9
        self.layout_name = "C1" if "C1" in layouts.LAYOUTS and layout["policy"] is layouts.LAYOUTS["C1"]["policy"] else ("C2" if "C2" in layouts.LAYOUTS else "C1")
        self.policy = layout["policy"]
        self.features = layout["features"]
        self.weights = weights if weights is not None else self.policy.zeros()
        if len(self.weights["candidate"]) != len(self.policy.CANDIDATE_FEATURES) or len(self.weights["category"]) != len(self.policy.CATEGORY_FEATURES):
            raise RuntimeError("weights do not match the feature layout")
        self.grad_category = [0.0] * len(self.policy.CATEGORY_FEATURES)
        self.grad_candidate = [0.0] * len(self.policy.CANDIDATE_FEATURES)
        # #105: END chosen after a delivery accumulates into its own bucket when split_end_credit is on.
        self.split_end_credit = False
        self.grad_category_end_after = [0.0] * len(self.policy.CATEGORY_FEATURES)
        self.grad_candidate_end_after = [0.0] * len(self.policy.CANDIDATE_FEATURES)
        self.end_kinds: list[str] = []
        self.conditioner = self.features.TaskConditioner(index, task_id)
        self.turns: Callable[[], int] = lambda: 0
        self.deliveries: list[dict[str, Any]] = []
        self.decision_log: list[dict[str, Any]] = []
        self.duplicates_removed = 0
        self.log_probability = 0.0
        self.feedback_cells: list[list[dict[str, Any]]] = []
        self.visit_book = visit_book
        self.eps = float(eps)
        self.explore_mode = explore_mode
        self.side_mask = side_mask
        self.coverage_logs: list[dict[str, Any]] = []
        self.delivery_mode = delivery_mode
        self.delivery = Delivery(repair_nodes or {})
        self.sent_graph_chars = 0
        self.diagnostic_delivery = None
        self.diagnostic_trigger = None
        self.recovery_review = set()
        self.recovery_seen = set()
        self.recovery_log = []
        self.path_nodes: list[str] = []
        self.first_delivery_nodes: list[str] | None = None
        self.graph_delivery_chars = 0
        self.n_unique_nodes = 0
        self.t_graph_tokens = 0.0
        self.relation_rows = 0
        self.path_tools: list[str] = []

    def after_cell(self, feedbacks: list[dict[str, Any]]) -> None:
        if feedbacks:
            self.feedback_cells.append([{"action": item["action"], "success": bool(item["success"])} for item in feedbacks])
        # A new exact condition permits one focused decision even after END.
        matched=self.recovery_review
        if not matched:
            return super().after_cell(feedbacks)
        was_ended=self.ended
        self.ended=False
        start=len(self.decision_log)
        try:
            super().after_cell(feedbacks)
            self.recovery_log.append(dict(turn=self.turns(),previously_ended=was_ended,
                choices=sorted(matched),actions=[x['chosen_kind'] for x in self.decision_log[start:]],
                pending=sorted(matched & self.delivery.pending.keys())))
        finally:
            self.recovery_seen.update(matched)
            self.recovery_review=set()
            self.ended=was_ended or self.ended

    def observe_cell(self, cell):
        obs=observations(cell)
        self.delivery.observe(obs)
        fresh={cond for _,cond in obs if cond and cond in self.delivery.active}
        if self.arm in POLICY_ARMS and self.side_mask=='both':
            self.recovery_review={k for k,v in self.delivery.repairs.items()
                if v['condition'] in fresh and k not in self.recovery_seen and k not in self.delivery.read}
        for api, _, _ in sorted(self.delivery.active):
            if self._open_existing_tool(api):
                self.frontier_grew += 1

    def take_graph_text(self):
        text = self.delivery.take()
        self.sent_graph_chars += len(text)
        self.t_graph_tokens = self.sent_graph_chars / PLAN.CHARS_PER_TOKEN
        return text

    def read_tools(self) -> set[str]:
        return set(self._opened_counts()) | set(self.tools)

    def _case_text(self, case_id):
        c=self.cards[case_id]
        seq=list(dict.fromkeys(z["action"]+" ("+z["call_outcome"]+")" for z in c["steps"]
                              if z["action"].split(".")[0] in self.apps))
        modes=", ".join(c.get("batch_modes",[]))
        return ("Earlier task "+c["episode_outcome"]+". Observed calls, not requirements: "+
                "; ".join(seq[:10])+(". Batch output: "+modes if modes else ""))[:PLAN.CASE_CHARS]

    def goal_match(self,node):
        if not node.startswith("case:"):return 0.
        old=self.cards[node[5:]]['task_id']
        assert old!=self.task_id
        q=self.index.task_tokens.get(self.task_id,set())
        h=self.index.task_tokens.get(old,set())
        return len(q&h)/(len(q)*len(h))**.5 if q and h else 0.

    def flat_candidates(self):
        rows=super().flat_candidates()
        for item in rows:item["score"]+=self.goal_match(item["node"])
        for key,r in self.delivery.repairs.items():
            if r["condition"] in self.delivery.active and key not in self.path_nodes:
                rows.append(dict(id=key,node=key,score=2.0))
        return sorted(rows,key=lambda r:(-r["score"],r["id"]))

    def _piece(self, node):
        if node in self.delivery.repairs:
            return self.delivery.repairs[node]["text"], True
        return super()._piece(node)

    def _follows(self) -> list[dict[str, Any]]:
        """v3: candidates from graph structure only — rendering length must not filter."""
        self._blocked = {"case_cap": False, "text_cap": False}
        if self.follows >= PLAN.FOLLOW_CAP:
            return []
        rows = []
        case_blocked = False
        for node in sorted(self.frontier):
            for edge in self.outgoing.get(node, []):
                if not self.delivery.allowed(edge):
                    continue
                destination = str(edge["dst"])
                if self.recovery_review and destination not in self.recovery_review:
                    continue
                if destination in self.opened:
                    continue
                kind, _, name = destination.partition(":")
                if kind == "case":
                    if name not in self.cards:
                        continue
                    if len(self.cases) >= PLAN.CASE_CAP:
                        case_blocked = True
                        continue
                # Annotate cold-start success_rate for feature use
                edge_view = dict(edge)
                edge_view["condition_match"] = bool(edge.get("conditions"))
                if edge_view.get("success_rate") is None and not (edge_view.get("pass_support") or edge_view.get("fail_support") or edge_view.get("support")):
                    edge_view["success_rate"] = 0.5
                    edge_view["unsupported"] = True
                elif edge_view.get("success_rate") is None:
                    px = len(edge_view.get("pass_support") or [])
                    fy = len(edge_view.get("fail_support") or [])
                    if px + fy == 0:
                        edge_view["success_rate"] = 0.5
                        edge_view["unsupported"] = True
                repair = self.delivery.repairs.get(destination)
                if repair:
                    piece = repair["text"]
                elif kind=="case":
                    piece=self._case_text(name)
                elif self.delivery_mode == "relation":
                    piece = relation_view._schema_line(destination[5:], self.tool_meta) if destination.startswith("tool:") else ""
                else:
                    piece, _fits = self._piece(destination)
                rows.append({"edge": edge_view, "kind": "FOLLOW", "piece": piece or " "})
        self._blocked = {"case_cap": case_blocked, "text_cap": False}
        return rows

    def _deliver(self, node: str, text: str) -> None:
        kind, _, name = node.partition(":")
        if kind == "case" and name not in self.cases:
            self.cases.append(name)
        if kind == "tool" and name not in self.tools:
            self.tools.append(name)
        if self.delivery_mode == "none":
            return
        if node not in self.path_nodes:
            self.path_nodes.append(node)
        if self.delivery_mode == "relation":
            signature = relation_view._schema_line(name, self.tool_meta) if kind == "tool" else ""
            self.delivery.read_node(node, self._case_text(name) if kind=="case" else signature)
            if kind=="case": assert node in self.delivery.pending or node in self.delivery.read
            self.n_unique_nodes = len(self.path_nodes)
            self.path_tools = [n[5:] for n in self.path_nodes if n.startswith("tool:")]
            self.relation_rows = 0
            self.graph_delivery_chars = len("\n".join(self.delivery.pending.values()))
            self.t_graph_tokens = self.sent_graph_chars / PLAN.CHARS_PER_TOKEN
            self.deliveries.append(
                {
                    "chars": self.graph_delivery_chars,
                    "first_turn": int(self.turns()),
                    "node": node,
                    "trigger": self.trigger_count,
                    "relation_rows": 0,
                    "path_tools": len(self.path_tools),
                }
            )
            if self.first_delivery_nodes is None and self.path_nodes:
                self.first_delivery_nodes = list(self.path_nodes)
            return
        if text and text.strip():
            room = self._room()
            if room >= 0 and len(text) > room and self.text_cap < 10**8:
                text = text[:room]
            if text.strip():
                self.parts.append(text)
                self.deliveries.append(
                    {
                        "chars": len(text),
                        "first_turn": int(self.turns()),
                        "node": node,
                        "trigger": self.trigger_count,
                        "relation_rows": 0,
                        "path_tools": len([n for n in self.path_nodes if n.startswith("tool:")]),
                    }
                )
        if self.first_delivery_nodes is None and self.path_nodes:
            self.first_delivery_nodes = list(self.path_nodes)
        self.n_unique_nodes = len(set(self.path_nodes))
        self.path_tools = [n.split(":", 1)[1] for n in self.path_nodes if n.startswith("tool:")]
        self.relation_rows = 0
        body = self.prompt_text()
        self.graph_delivery_chars = len(body)
        self.t_graph_tokens = len(body) / 4.0

    def _commit(self, action: dict[str, Any]) -> None:
        destination = str(action["edge"]["dst"])
        self.follows += 1
        self.opened.add(destination)
        self.frontier.add(destination)
        self._deliver(destination, action.get("piece") or "")
        if self.visit_book is not None and action.get("edge") is not None:
            self.visit_book.note_open(str(action["edge"]["dst"]), self.policy.category_of(action))

    def contexts(self, actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = super().contexts(actions)
        read = self.read_tools()
        fb = self.features.feedback_tokens(self.feedback_cells)
        fb.update(f"http_{cond[1]}" for cond in self.delivery.active)
        for row,act in zip(rows,actions):
            row['goal']=self.goal_match((act.get('edge') or {}).get('dst',''))
            row["conditioner"] = self.conditioner
            row["read_tools"] = read
            row["feedback_tokens"] = fb
        return rows

    def _side_ok(self, dst: str) -> bool:
        kind = str(dst).split(":", 1)[0]
        if self.side_mask == "both":
            return True
        if self.side_mask == "tool":
            return kind in {"tool", "app"}
        if self.side_mask == "memory":
            return kind == "case"
        return False

    def legal_actions(self) -> tuple[list[dict[str, Any]], int]:
        follows = [action for action in self._follows() if self._side_ok(str(action["edge"]["dst"]))]
        actions = [{"edge": None, "kind": "SKIP", "piece": ""}, {"edge": None, "kind": "END", "piece": ""}] + follows
        return self.policy.dedupe(actions)

    def _fixed_delivery_probe(self):
        """Use the same first eligible error and destination rule for the two renderers."""
        if self.diagnostic_trigger is not None:
            return
        for api, _, _ in sorted(self.delivery.active):
            tool = "tool:" + api
            candidates = [
                edge for edge in self.outgoing.get(tool, [])
                if edge["relation"] == "observed_recovery" and self.delivery.allowed(edge)
            ]
            if not candidates:
                continue
            edge = min(candidates, key=lambda e: (-len(self.delivery.repairs[e["dst"]]["sources"]), e["dst"]))
            self.diagnostic_trigger = {"tool": api, "turn": int(self.turns()), "destination": edge["dst"]}
            if self.diagnostic_delivery == "conditioned":
                self._commit({"edge": edge, "kind": "FOLLOW", "piece": ""})
            else:
                rendered = relation_view.render(
                    path_nodes=[tool], outgoing=self.outgoing, cards=self.cards, tools=self.tool_meta
                )
                self.delivery.pending[tool] = rendered["text"]
                self.relation_rows = rendered["relation_rows"]
            break

    def _policy(self, phase: str, grew: bool) -> None:
        if self.diagnostic_delivery is not None:
            self._fixed_delivery_probe()
            return
        depth = 0
        while True:
            actions, removed = self.legal_actions()
            if self.follows >= PLAN.FOLLOW_CAP:
                self.cap_hits["follow_cap"] += 1
                self._note(phase, "follow_cap", grew)
                return
            if depth >= PLAN.TRIGGER_CAP:
                self.cap_hits["trigger_cap"] += 1
                self._note(phase, "trigger_cap", grew)
                return
            for key, blocked in self._blocked.items():
                if blocked:
                    self.cap_hits[key] += 1
            if self.split_end_credit and self.path_nodes:
                for item in actions:
                    if item["kind"] == "END":
                        item["end_after_credit"] = True
            contexts = self.contexts(actions)
            scored = self.policy.score_step(actions, contexts, self.state(depth, actions), self.weights, self.conditioner)
            use_mix = self.eps > 0.0 and self.visit_book is not None and self.explore_mode == "c1"
            if use_mix:
                dst_counts, cat_counts = self.visit_book.snapshot()
                choice = explore98.choose_mixed(scored, actions, self.rng, dst_counts, cat_counts, self.eps, self.policy)
                self.coverage_logs.append(choice["coverage"])
                self.log_probability += explore98.log_probability_mixed(choice["probability"])
            else:
                choice = self.policy.choose_action(scored, actions, self.rng)
                self.log_probability += self.policy.log_probability(scored, choice["index"])
            self.duplicates_removed += removed
            self.candidates_scored += len(actions)
            self.decisions += 1
            picked_kind = actions[choice["index"]]["kind"]
            delivered_before = bool(self.path_nodes)
            end_kind = None
            if picked_kind == "END":
                end_kind = "end_after_delivery" if delivered_before else "end_first"
                self.end_kinds.append(end_kind)
            to_after = self.split_end_credit and end_kind == "end_after_delivery"
            target_c = self.grad_category_end_after if to_after else self.grad_category
            target_a = self.grad_candidate_end_after if to_after else self.grad_candidate
            for position, value in enumerate(choice["grad_category"]):
                target_c[position] += float(value)
            for position, value in enumerate(choice["grad_candidate"]):
                target_a[position] += float(value)
            read = contexts[0]["read_tools"]
            fb = contexts[0]["feedback_tokens"]
            pi_list = scored["probability"]
            self.decision_log.append(
                {
                    "actions": [
                        [self.policy.V2.category_of(action), "" if action["edge"] is None else str(action["edge"]["dst"]), round(float(pi_list[index]), 6)]
                        for index, action in enumerate(actions)
                    ],
                    "chosen": choice["index"],
                    "edge": {k:v for k,v in (actions[choice["index"]].get("edge") or {}).items() if k in ("src","dst","relation","id")},
                    "chosen_kind": picked_kind,
                    "end_kind": end_kind,
                    "delivered_before": delivered_before,
                    "credit_bucket": "end_after" if to_after else "main",
                    "depth": depth,
                    "duplicates_removed": removed,
                    "eps": self.eps,
                    "explore_mode": self.explore_mode,
                    "layout": self.layout_name,
                    "side_mask": self.side_mask,
                    "mix_factor": round(float(choice.get("mix_factor", 1.0)), 6),
                    "mix_prob": round(float(choice.get("probability", pi_list[choice["index"]])), 6),
                    "pi_prob": round(float(choice.get("pi_probability", pi_list[choice["index"]])), 6),
                    "feedback_token_count": len(fb),
                    "read_gated": sum(1 for action in actions if action["kind"] == "FOLLOW" and self.conditioner.read_gate(str(action["edge"]["dst"]), read)),
                    "read_tools": len(read),
                    "trigger": self.trigger_count,
                    "turns_sent": int(self.turns()),
                }
            )
            action = actions[choice["index"]]
            categories = [{"name": item["name"], "probability": round(item["probability"], 6)} for item in scored["categories"]]
            note_prob = float(choice.get("probability", choice.get("pi_probability", 0.0)))
            if action["kind"] == "FOLLOW":
                self._commit(action)
                self._note(phase, "FOLLOW", grew, action["edge"]["relation"], note_prob, len(actions), categories)
                if self.recovery_review:
                    return
                depth += 1
                continue
            if action["kind"] == "END":
                self.ended = True
                self.ended_at = self.trigger_count
            else:
                self.skips += 1
            self._note(phase, action["kind"], grew, "", note_prob, len(actions), categories)
            return

    def public_summary(self) -> dict[str, Any]:
        body = super().public_summary()
        body["recovery_log"]=self.recovery_log
        body["decision_log"] = list(self.decision_log)
        body["end_kinds"] = list(self.end_kinds)
        body["split_end_credit"] = bool(self.split_end_credit)
        body["grad_category_end_after"] = list(self.grad_category_end_after)
        body["grad_candidate_end_after"] = list(self.grad_candidate_end_after)
        body["deliveries"] = list(self.deliveries)
        body["duplicates_removed"] = self.duplicates_removed
        body["feedback_cells"] = [list(cell) for cell in self.feedback_cells]
        body["log_probability"] = self.log_probability
        body["eps"] = self.eps
        body["explore_mode"] = self.explore_mode
        body["side_mask"] = self.side_mask
        body["coverage_logs"] = list(self.coverage_logs)
        body["layout"] = self.layout_name
        body["visit_snapshot_size"] = len(self.visit_book.snapshot()[0]) if self.visit_book else 0
        body["feature_layout"] = {
            "candidate": len(self.policy.CANDIDATE_FEATURES),
            "category": len(self.policy.CATEGORY_FEATURES),
            "blocks": {k: list(v) for k, v in self.policy.BLOCKS.items()},
            "layout": self.layout_name,
        }
        body["delivery_mode"] = self.delivery_mode
        body["path_nodes"] = list(self.path_nodes)
        body["first_delivery_nodes"] = list(self.first_delivery_nodes or [])
        body["n_unique_nodes"] = self.n_unique_nodes
        body["t_graph_tokens"] = self.t_graph_tokens
        body["graph_delivery_chars"] = self.sent_graph_chars if self.delivery_mode == "relation" else self.graph_delivery_chars
        body["conditioned_recovery_count"] = len(self.delivery.delivered_sources)
        body["relation_rows"] = int(self.relation_rows)
        body["path_tools"] = list(self.path_tools)
        body["path_tools_count"] = len(self.path_tools)
        body["hit_follow_cap"] = bool(self.cap_hits.get("follow_cap"))
        body["hit_trigger_cap"] = bool(self.cap_hits.get("trigger_cap"))
        return body


def make_session(
    task_id: str,
    arm: str,
    weights: dict[str, list[float]] | None,
    seed: int,
    visit_book: Any | None = None,
    eps: float = 0.0,
    explore_mode: str = "none",
    layout_algo: str | None = None,
    delivery_mode: str = "node",
) -> Session98:
    side_mask = "both"
    if arm == "TOOL_ONLY":
        side_mask = "tool"
    elif arm == "MEMORY_ONLY":
        side_mask = "memory"
    if layout_algo:
        layout = layouts.for_algo(layout_algo)
    else:
        layout = layouts.for_arm(arm)
    if weights is None and arm in {"TOOL_ONLY", "MEMORY_ONLY", "C1_ZERO", "C2_ZERO"}:
        weights = layout["policy"].zeros()
    try:
        import graph_bridge as _graph_bridge  # noqa: WPS433
    except ImportError:
        _graph_bridge = None
    if _graph_bridge is not None and _graph_bridge.active():
        context = _graph_bridge.context_for(task_id)
    else:
        context = env87.context_for(task_id)
    repairs = {}
    if delivery_mode == "relation" and arm != "NO_QUERY":
        import graph_store
        graph = graph_store.load_graph()
        rows = list(graph.get("conditioned_recovery", []))
        outgoing=context["view"]["outgoing"]
        for cid,c in context["cards"].items():
            assert c["task_id"]!=task_id
            case="case:"+cid
            def connect(src,dst,rel):
                outgoing.setdefault(src,[]).append(dict(id=src+"|"+dst,src=src,dst=dst,
                    relation=rel,support=[cid],cases=[cid],evidence=1,success_rate=float(c["episode_outcome"]=="passed")))
            connect("entrance:memory",case,"memory_episode")
            for tool in sorted({z["action"] for z in c["steps"]} & set(context["tools"])):
                connect(case,"tool:"+tool,"call_association")
        archive = None
        if archive:
            rows = json.loads(Path(archive).read_text()) + rows
        context["view"]["outgoing"], context["cards"], repairs = augment(
            context["view"]["outgoing"], context["cards"], rows, task_id, datetime.now(timezone.utc)
        )
    visible = env87.scoped_snapshot(task_id)
    index = env87.v2("features").Index(visible)
    return Session98(
        arm,
        context["view"],
        visible,
        task_id,
        context["cards"],
        context["tools"],
        weights,
        random.Random(seed),
        index,
        layout,
        visit_book,
        eps,
        explore_mode,
        side_mask,
        delivery_mode,
        repairs,
    )


def attributed_cost(deliveries: list[dict[str, Any]], turn_chars: list[int]) -> dict[str, Any]:
    turns = len(turn_chars)
    rows = []
    for item in deliveries:
        carried = max(0, turns - int(item["first_turn"]))
        rows.append({"carried_turns": carried, "node_kind": str(item["node"]).split(":", 1)[0], "tokens": item["chars"] * carried / PLAN.CHARS_PER_TOKEN})
    by_kind: dict[str, float] = {}
    for row in rows:
        by_kind[row["node_kind"]] = by_kind.get(row["node_kind"], 0.0) + row["tokens"]
    return {"by_kind_tokens": by_kind, "pieces": rows, "turns": turns}
