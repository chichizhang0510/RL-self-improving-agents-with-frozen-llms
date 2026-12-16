"""One isolated world, with request reuse scoped to identical task, turn and payload."""
import sys
from pathlib import Path
import fcntl, hashlib, json, os
from gap import install, digest, review_message
import episode as r
OUT = r.OUT
def read(path):
    return json.loads(path.read_text())

job=read(Path(sys.argv[sys.argv.index('--one-job')+1]))
assert job['contract']=="gap137" and job['online']
assert all(k not in job for k in ['pilot_fork','natural_probe','progress_probe','diagnostic_delivery'])
os.umask(0o077)
requests=[]
scope0=r.env87.scoped_snapshot
def visible(task):
    body=scope0(task)
    known={task}|{row["task_id"] for row in body["records"]}
    body["task_tokens"]={k:v for k,v in body["task_tokens"].items() if k in known}
    return body
r.env87.scoped_snapshot=visible
selective_class=install(r.loop98,job,requests,read(Path(job['graph_path'])),read(OUT/'docs.json'))
make0=r.loop98.make_session
def make(*args,**kwargs):
    global session
    session=make0(*args,**kwargs)
    return session
r.loop98.make_session=make
complete0=r.complete_for
def complete_for(episode_id,key,worker,prefix=None):
    assert not prefix
    raw=complete0(episode_id,key,worker)
    scope=OUT/'restricted_cache'/job['task_id']
    scope.mkdir(exist_ok=True,parents=True,mode=0o700)
    def shared(kwargs,turn,kind,line=''):
        import adapter
        messages=[dict(role=m.get('role') or 'user',content=adapter.message_text(m.get('content'))) for m in kwargs['messages'] if isinstance(m,dict)]
        emissions=[e for e in session.emissions if e[0]==turn and kind=='draft']
        assert len(emissions)<=1 and all(e[2] in messages[-1]["content"] for e in emissions)
        delivered=[hashlib.sha256(e[2].encode()).hexdigest() for e in emissions]
        kh=digest([r.MODEL,turn,kind,messages,min(int(kwargs.get('max_tokens') or r.MAX_TOKENS),r.MAX_TOKENS)])
        file=scope/(kh+'.json')
        with (scope/(kh+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            hit=file.exists()
            if hit:
                data=read(file)
                answer=adapter.AdapterResponse(data['response'],adapter.Usage(data['input'],data['output']))
                r.USAGE['calls']+=1
                r.USAGE['prompt_tokens']+=data['input']
                r.USAGE['completion_tokens']+=data['output']
            else:
                if (OUT/"PAUSE").exists():raise r.query_module().Pause("paused")
                r._STUB_STATE["turn"] = turn-1
                answer=raw(**kwargs)
                data=dict(response=answer['choices'][0]['message']['content'],input=answer.usage.prompt_tokens,output=answer.usage.completion_tokens)
                tmp=file.with_suffix('.tmp')
                tmp.write_text(json.dumps(data))
                tmp.replace(file)
            requests.append(dict(hash=kh,turn=turn,kind=kind,cache_hit=hit,delivered=delivered,
                response=digest(data['response']),input=data['input'],output=data['output']))
            return answer
    turns=0
    def complete(**kwargs):
        nonlocal turns
        turns=1+sum(e['kind']=='draft' for e in requests)
        draft=shared(kwargs,turns,'draft')
        original=draft['choices'][0]['message']['content']
        fact=session.inspect_draft(original,turns)
        if not fact:return draft
        msg=review_message(fact)
        messages=list(kwargs['messages'])+[dict(role='assistant',content=original),dict(role='user',content=msg)]
        revised=shared(dict(kwargs,messages=messages),turns,'review')
        session.receipts.append(dict(turn=turns,original=digest(original),fact=digest(fact),
                                     message=digest(msg),final=requests[-1]['response']))
        return revised
    return complete
r.complete_for=complete_for
r.main()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
