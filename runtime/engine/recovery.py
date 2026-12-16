"""Observed retry transitions. No argument values and no causal attribution."""
import hashlib
import json
import re

SYMBOL = re.compile(r"[A-Za-z_]\w*\Z", re.ASCII)
PRIVATE = re.compile(r"token|secret|password|credential|authorization|api_key|cookie|user_?name|login|email|passcode|session_id", re.I)

def digest(payload):
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:20]

def extract(events):
    previous = {}
    rows = []
    for event in events:
        tool = event['tool']
        prev = previous.pop(tool, None)
        if not event['success'] and event['condition'] and event['unambiguous']:
            previous[tool] = event
        if not prev or event['cell']<=prev['cell'] or not event['unambiguous']:
            continue
        a,b=prev['arguments'],event['arguments']
        altered={k for k in a.keys()|b.keys() if k not in a or k not in b or a[k]!=b[k]}
        if not altered or any(not SYMBOL.fullmatch(k) or PRIVATE.search(k) for k in altered):
            continue
        op=dict(add=sorted(b.keys()-a.keys()),remove=sorted(a.keys()-b.keys()),
                changed=sorted(altered & a.keys() & b.keys()),
                bindings=[v for v in event['bindings']() if v['parameter'] in altered and
                          not any(PRIVATE.search(k) for k in v['field'])])
        cond=prev['condition']
        rows.append(dict(id=digest([cond,op]),condition=list(cond),operation=op,
            failure=[prev['cell'],prev['call']],retry=[event['cell'],event['call']],
            retry_ok=event['success']))
    return rows

def source_rows(events,task,episode,outcome,completed_at):
    return [dict(row,task=task,episode=episode,outcome=outcome,completed_at=completed_at)
            for row in extract(events)]

def merge(rows):
    groups={}
    for r in rows:
        group=groups.setdefault(r['id'],dict(id=r['id'],condition=r['condition'],operation=r['operation'],sources={}))
        assert group['condition']==r['condition'] and group['operation']==r['operation']
        for ref in r.get('sources',[r]):
            key=digest([ref['episode'],ref['failure'],ref['retry']])
            group['sources'].setdefault(key,{k:ref[k] for k in
                ('episode','task','outcome','completed_at','failure','retry','retry_ok')})
    return [dict(g,sources=list(g['sources'].values())) for g in groups.values()]

def evidence_line(row):
    api,status,_=row['condition']
    op=row['operation']
    changes=', '.join(label+' '+', '.join(op[k]) for k,label in
        [('add','added'),('remove','removed'),('changed','changed')] if op[k])
    ok=sum(s['retry_ok'] for s in row['sources'])
    return (f"Prior {api} error ({status}). Observed retries {changes}. "
            f"Call succeeded {ok}/{len(row['sources'])} times. Check current constraints. "
            "No guarantee of task success.")
