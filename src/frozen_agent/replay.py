"""Verify the recorded streams by regenerating the policy decisions and updates.

The inputs are numeric features, the realized branch outcomes, and eligibility
diagnostics. No text, API credentials, simulator or model are needed. This
does not re-execute language-model interactions.
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

from . import learning, nav_policy, timing

APPS = dict(GM="Gmail", VE="Venmo", AM="Amazon", SP="Spotify")
ARMS = ("R", "NO_QUERY", "C0", "B", "BX", "L", "E")
CONTROL = {"R": "online", "C0": "static", "NO_QUERY": "alone"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(x, y, message):
    require(math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=1e-10),
            f"{message}: got {x}, expected {y}")


def table(file):
    with file.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def dense(pairs, n):
    vector = [0.] * n
    last = -1
    for i, x in pairs:
        require(last < i < n and math.isfinite(x), "invalid sparse vector")
        vector[i] = x
        last = i
    return vector


def check_manifest(rows):
    require(len(rows) == len({r["task_sha256"] for r in rows}) == 160, "task coverage")
    families = set()
    for i, r in enumerate(rows):
        for key in ["task_sha256", "family_sha256"]:
            require(len(r[key]) == 64 and all(c in "0123456789abcdef" for c in r[key]), key)
        require((int(r["order"]), int(r["step"]), r["category"]) ==
                (i+1, i//4+1, list(APPS)[i%4]), f"invalid stream position {i+1}")
        revisit = r["family_sha256"] in families
        require(revisit == (r["category"] == "VE" and i//4 >= 30), "family schedule")
        families.add(r["family_sha256"])
    require(len(families)==150, "family count")


def verify_branch(row, record):
    require(row["category"] == record["category"] and row["step"] == record["step"],
            "branch has different task position")
    y = int(row["passed"])
    tokens = int(row["input"]) + int(row["output"])
    require(y in (0, 1) and tokens > 0 and int(row["calls"]) > 0, "unscored branch")
    same(learning.terminal_score(y, tokens), row["reward"], "terminal score")
    return y, tokens


def navigation(weights, nav, branches, task, expected):
    names = nav["groups"]
    categories = {k: dense(v, len(weights["category"])) for k, v in nav["category_vectors"].items()}
    xc = [categories[k] for k in names]
    xf = [dense(v, len(weights["candidate"])) for v in nav["candidate_vectors"]]
    scored = nav_policy.score_features(xf, xc, names, weights)
    err = max(abs(x-y) for x,y in zip(scored["probability"], nav["probabilities"], strict=True))
    require(err < 1e-10, f"probabilities differ by {err}")
    pick = nav_policy.choose_action(scored, random.Random(nav["seed"]))
    require(pick == nav["picked"], "sampled index")
    classes = dict(memory_entry="memory", tool_entry="app", skip="skip", end="end")
    require(classes[names[pick]] == task["choice"], "first action")
    totals = {e["name"]:e["probability"] for e in scored["categories"]}
    for group, column in classes.items():
        same(totals.get(group,0), task["p_"+column], column)
    zero = nav_policy.score_features(xf, xc, names, nav_policy.zeros())
    same(sum(p for name,p in zip(names,zero["probability"]) if name=="memory_entry"),
         task["p_memory_zero"], "same graph with zero navigation weights")
    y, u = branches["B"]
    z, v = branches["BX"]
    advantage = learning.advantage(y, z, u, v)
    grad = nav_policy.gradient_for(scored, pick)
    after, info = learning.update(weights, grad, advantage)
    delta = math.sqrt(math.fsum((x-y)**2 for k in after for x,y in zip(after[k], weights[k])))
    for k, val in dict(B=y, BX=z, tokens_B=u, tokens_BX=v, advantage=advantage,
                       scale=info["scale"], clipped=info["clipped"], gradient_norm=info["grad_norm"],
                       delta_norm=delta, changed=after!=weights,
                       candidate_change=after["candidate"]!=weights["candidate"],
                       category_change=after["category"]!=weights["category"]).items():
        same(val, expected[k], "update "+k)
    maxdiff = max(abs(x-y) for k in ("candidate","category")
                  for x,y in zip(after[k],dense(nav["after"][k],len(after[k])),strict=True))
    require(maxdiff < 1e-10 and not any(after["gate"]), f"weight mismatch {maxdiff}")
    return after, delta, err, maxdiff


def timing_decisions(bank, row, branches, expected, stats):
    same(len(bank), expected["bank_before"], "pre-task bank size")
    for e in row["events"]:
        stats["timing_decisions"] += 1
        v = timing.value(bank,e["kind"],e["key"])
        require(v["decision"]==e["decision"], "timing decision")
        if e["kind"] == "review":
            send = timing.review_action("R",e,v)
        else:
            require(e["kind"]=="early","timing kind")
            eligible = not e["known"] and not e["attempted"] and e["fit"] >= .20
            require(eligible==e["eligible"],"early event eligibility")
            send = timing.early_action("R", v, ready=True, fit=e["fit"],
                                       known=e["known"], used=e["attempted"])
        require(bool(send)==e["sent"],"timing send flag")
    # Writer visibility and unique-anchor checks were performed on private
    # traces. Replay only the retained pairs, and count exclusions separately.
    for rec, (a,b,kind) in zip(row["feedback"], [("L","B","review"),("E","L","early")], strict=True):
        same("key" in rec,expected["add_"+kind],"evidence acceptance")
        if "reason" in rec:
            require(rec["reason"] in {"identical","multiple_options","no_unique_anchor","unobserved_by_writer"},
                    "unknown exclusion")
            stats["excluded_"+rec["reason"]] += 1
            continue
        y,u = branches[a]
        z,v = branches[b]
        prefix = rec["prefix_tokens"]
        require(0<=prefix<=min(u,v),"prefix length")
        eff = learning.advantage(y,z,u-prefix,v-prefix) if y and z else 0.
        same(eff,rec["eff"],"suffix cost")
        same(y-z,rec["win"],"option win")
        bank.append(dict(kind=kind,key=rec["key"],win=y-z,both=bool(y*z),eff=eff))
        stats[kind+"_evidence"] += 1


def replay(root: Path):
    data = root/"data"
    manifest = table(root/"configs/stream.csv")
    check_manifest(manifest)
    with (data/"replay.jsonl").open() as file:
        logged = [json.loads(line) for line in file]
    inputs = {}
    for file in ["updates", "tasks", "observations"]:
        rows = table(data/(file+".csv"))
        inputs[file] = {(r["app"],int(r["step"])):r for r in rows}
        require(len(inputs[file])==len(rows)==160,file+" coverage")
    arms = table(data/"branches.csv")
    index = {(int(r["order"]),r["arm"]):r for r in arms}
    require(len(arms)==len(index)==1120,"seven branches per task")
    weights = {k:nav_policy.zeros() for k in APPS}
    banks = {k:[] for k in APPS}
    stats = Counter()
    max_p = max_w = 0.
    for record, obs in zip(manifest,logged,strict=True):
        i = int(record["order"])
        app = record["category"]
        key = (APPS[app],int(record["step"]))
        require(i==obs["order"],"out-of-order decision trace")
        task, change, summary = (inputs[k][key] for k in ("tasks","updates","observations"))
        branches = {a:verify_branch(index[i,a],record) for a in ARMS}
        for a,name in CONTROL.items():
            y,u = branches[a]
            study = "no_graph" if a == "NO_QUERY" else name
            for k,v in (("ok",y),("tokens",u),("calls",index[i,a]["calls"])):
                same(v,task[name+"_"+k],str(key)+" "+k)
                same(v,summary[study+"_"+k],str(key)+" "+study+" "+k)
            for k in ("input","output"):
                same(index[i,a][k],summary[study+"_"+k],k)
            stats[name+"_passed"] += y
        for k in ("input","output","calls"):
            same(sum(int(index[i,a][k]) for a in ("B","BX","L","E")),summary["training_comparison_"+k],k)
        same(sum(branches[a][1] for a in ("B","BX","L","E")),task["aux_tokens"],"aux tokens")
        require(task["g_ok"]==summary["same_graph_zero_ok"],"same-graph outcome")
        for flag in ("nav_changes_request","both_changes_request","timing_changes_request"):
            same(task[flag],summary[flag],flag)
        try:
            weights[app],delta,p,w = navigation(weights[app],obs["nav"],branches,task,change)
            timing_decisions(banks[app],obs,branches,change,stats)
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError(f"{key} replay error: {exc}") from exc
        max_p, max_w = max(max_p,p), max(max_w,w)
        stats["verified_updates"] += 1
        stats["branch_scores"] += len(branches)
        if delta:
            stats["nonzero_updates"] += 1
            label = "outcome" if branches["B"][0]!=branches["BX"][0] else "tokens"
            stats[label+"_updates"] += 1
            stats[label+"_length"] += delta
        stats["clipped"] += int(change["clipped"])
    return dict(stats, max_probability_error=max_p, max_weight_error=max_w)

