"""Resolve opaque manifest hashes against the user's local AppWorld install."""
import csv, hashlib, json, os
from pathlib import Path
from stream import ORDER, OUT, initial, plan, read, runner, sha_file, write_json
import env87
from env87 import tokenize

DOCS = Path(os.environ["APPWORLD_ROOT"]) / "data/api_docs/standard"

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def resolve(manifest):
    ids = {digest(p.name):p.name for p in env87.TASKS.iterdir() if p.is_dir()}
    rows = []
    with manifest.open(encoding='utf-8') as file:
        for i,row in enumerate(csv.DictReader(file)):
            task = ids.get(row["task_sha256"])
            if not task:
                raise ValueError(f"AppWorld task missing for row {i+1}")
            family = task.rsplit("_",1)[0]
            if (int(row["order"])!=i+1 or int(row["step"])!=i//4+1 or
                row["category"]!=ORDER[i%4] or digest(family)!=row["family_sha256"]):
                raise ValueError(f"Invalid stream row {i+1}")
            rows.append(dict(order=i+1,category=ORDER[i%4],task_id=task,family=family))
    if len(rows)!=160 or len({r["task_id"] for r in rows})!=160 or len({r["family"] for r in rows})!=150:
        raise ValueError("Expected 160 unique tasks in 150 families")
    return rows

def _clean(text: str, canary: str) -> str:
    body = str(text or "")
    if canary:
        body = body.replace(canary, " ")
    return body


def tool_tables() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    tokens: dict[str, list[str]] = {}
    params: dict[str, list[str]] = {}
    banned: set[str] = set()
    for path in sorted(DOCS.glob("*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))
        for spec in body.values():
            if not isinstance(spec, dict) or "api_name" not in spec:
                continue
            canary = str(spec.get("canary_string") or "")
            banned.update(tokenize(canary))
            pieces = [_clean(spec.get("app_name"), canary), _clean(spec.get("api_name"), canary), _clean(spec.get("description"), canary)]
            names = []
            for item in spec.get("parameters") or []:
                if not isinstance(item, dict):
                    continue
                name = _clean(item.get("name"), canary)
                names.append(name)
                pieces.append(name)
                pieces.append(_clean(item.get("description"), canary))
                pieces.append(_clean(item.get("type"), canary))
            tool_id = "{0}.{1}".format(spec.get("app_name"), spec.get("api_name"))
            tokens[tool_id] = tokenize(" ".join(pieces))
            params[tool_id] = tokenize(" ".join(names))
    if banned:
        for tool_id, values in list(tokens.items()):
            tokens[tool_id] = [token for token in values if token not in banned]
        for tool_id, values in list(params.items()):
            params[tool_id] = [token for token in values if token not in banned]
    return tokens, params



def build(rows):
    tasks = [row['task_id'] for row in rows]
    docs = {}
    tools = {}
    for path in sorted(DOCS.glob("*.json")):
        if path.stem in {"supervisor","api_docs","agent"}:
            continue
        for name,api in read(path).items():
            if not isinstance(api,dict) or 'parameters' not in api:
                continue
            key = f"{path.stem}.{name}"
            docs[key] = {k:api[k] for k in ("description","parameters","method")}
            tools[key] = dict(source="public_api_schema",parameters=[
                {"name":p["name"], "type":p["type"]} for p in api["parameters"]])
    if len(tools)!=447:
        raise RuntimeError(f"Expected 447 business APIs, found {len(tools)}")
    tokens,params = tool_tables()
    snapshot = dict(records=[],task_tokens={t:tokenize(read(env87.TASKS/t/"specs.json")["instruction"]) for t in tasks},
                    tool_tokens=tokens,tool_params=params)
    body = dict(snapshot=snapshot,tools=tools,tasks=tasks,views={},cards={},memory_families=[])
    body["sha256"] = env87.sha_body(body)
    write_json(env87.BUNDLE,body)
    write_json(OUT/"docs.json",docs)
    locked=[env87.BUNDLE,OUT/"docs.json"]
    for cat in ORDER:
        path=OUT/"tasklists"/(cat+".json")
        write_json(path,dict(tasks=[r for r in rows if r["category"]==cat]))
        locked.append(path)
    for cat in ORDER:
        runner.ensure_cat_state(cat)
        graph=read(plan.graph_path(cat))
        if graph["cards"] or graph["records"]:
            raise RuntimeError("Expected an empty graph")
        static=OUT/cat/"static"
        write_json(static/"graph_state.json",graph)
        write_json(static/"nav.json",initial()["nav"])
        locked.extend([static/"graph_state.json",static/"nav.json"])
    return {str(p.relative_to(OUT)):sha_file(p) for p in locked}
