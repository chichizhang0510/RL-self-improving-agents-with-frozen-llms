"""Seven-arm task execution, validation, and strictly post-score updates."""
from pathlib import Path
import json,time,os
from gap import write_gaps,contrast,zero,paired,prefix,digest
import orchestrate_cat as runner
from orchestrate_cat import plan102 as plan,write_json,sha_file,env87,graph_store,policy_c1
OUT = env87.OUT
TAG = 'stub' if os.environ.get('D103_STUB_LLM')=='1' else 'live'
def read(file):
    return json.loads(file.read_text())

def initial():
    return dict(nav=zero(policy_c1), bank=[])

def replay(s):return read(OUT/'episodes'/s['episode_id']/'restricted/replay.json')
def prior(s,k):return [(z['code'],z['output']) for z in replay(s)['cells'][:k]]
def validate(s,job):
    assert s['checker'] in ('passed','failed') and not s['error'] and s['scoring_contract']=='live_v1',s['episode_id']
    assert s['graph_snapshot_sha256']==sha_file(Path(job['graph_path']))
    assert s['theta_hash']==digest(job['theta']) and s['bank_hash']==digest(job['bank'])
    assert s['task_id']==job['task_id'] and s['episode_id']==job['episode_id']
    grade=s['live_score']
    assert grade['method']=='live_world_evaluate_minimal_gt' and not grade['ns_suspect_count']
    assert grade['scored']==(s['checker']=='passed') and grade['gt_attached_only_at_score'] and not grade['score_error']
    tr=s['request_trace']
    assert tr and len(tr)==s['usage']['sends']
    assert [(e['turn'],h) for e in tr for h in e['delivered']]==[(x['turn'],x['sha']) for x in s['sent']]
    for k,key in [('input','prompt_tokens'),('output','completion_tokens')]:
        assert sum(e[k] for e in tr)==s['usage'][key]
    sources={v['task_id'] for v in read(Path(job['graph_path']))['cards'].values()}
    assert job['task_id'] not in sources and all(not e['source'] or e['source'] in sources for e in s['reads'])
    assert len(s['receipts'])==sum(z['kind']=='review' for z in tr)
    return dict(ok=int(s['checker']=='passed'),tokens=sum(e[2]+e[3] for e in prefix(s)),calls=len(tr),sent=len(s['sent']),
                early=sum(e['kind']=='early' and e['send'] and e['turn']<=sum(q['kind']=='draft' for q in tr) for e in s['gap_events']),
                review=len(s['receipts']),wall=s['wall_seconds'])
def learn(sums,state,graph):
    theta,credit=paired(state['nav'],sums['B'],sums['BX'],prior)
    allowed=set(graph.get('gaps',{}))|{e['key'] for e in sums['R']['seen_gaps']}
    updates=[contrast(sums[a],sums[b],kind,prior,allowed) for a,b,kind in [('L','B','review'),('E','L','early')]]
    bank=state['bank']+[dict(item,task=sums['R']['task_id']) for item in updates if 'key' in item]
    return dict(nav=theta,bank=bank),dict(nav=credit,options=updates)

plan.episode_id=lambda c,t,a:f'stream4_{TAG}_{c.lower()}_{a.lower()}_{t}'
ARMS=('R','NO_QUERY','C0','BX','B','L','E')
ORDER=('GM','VE','AM','SP')

def make_jobs(item,state):
    c,t=item['category'],item['task_id']
    n=(item['order']-1)//4+1
    jobs={}
    for a in ARMS:
        cold=a in ('C0','NO_QUERY')
        graphdir=OUT/c/'static' if cold else OUT/c/'snapshots'/t
        label='R' if a=='C0' else a
        j=plan.arm_job(c,t,label,n,str(graphdir/'graph_state.json'),'')
        j.update(episode_id=plan.episode_id(c,t,a),contract='gap137',
            theta=initial()['nav'] if cold else state['nav'],
            weights_path=str(graphdir/'nav.json') if a!='NO_QUERY' else None,
            bank=state['bank'] if a=='R' else [],train=not cold,online=True,
            explore_initial=True,sample_seed=plan.sample_seed(c,t,'ZERO_REL'),eps=0.,
            explore_mode='none',anchor='nav' if a in ('B','BX') else None)
        jobs[a]=j
    return jobs

def prepare(item,state):
    c,t=item['category'],item['task_id']
    n=(item['order']-1)//4+1
    assert not plan.task_record_path(c,t).exists()
    gs,_=runner.snapshot_task(c,t)
    graph=read(gs)
    hist=[r['task_id'] for r in plan.load_tasklist(c)[:n-1]]
    assert [r['task_id'] for r in graph['records']]==hist
    assert all(z['task'] in hist for z in state['bank'])
    assert {v['episode_id'] for v in graph['cards'].values()}=={plan.episode_id(c,u,'R') for u in hist}
    write_json(gs.with_name('nav.json'),state['nav'])
    return make_jobs(item,state)

def finish(item,state,batch):
    c,t=item['category'],item['task_id']
    gs=Path(batch['R']['graph_path'])
    graph=read(gs)
    assert sha_file(gs)==sha_file(plan.graph_path(c))
    sums={a:read(OUT/'episodes'/j['episode_id']/'summary.json') for a,j in batch.items()}
    vals={a:validate(sums[a],j) for a,j in batch.items()}
    assert not sums['NO_QUERY']['sent'] and not sums['NO_QUERY']['reads']
    assert not read(Path(batch['C0']['graph_path']))['records']
    if not graph['records']:assert prefix(sums['R'])==prefix(sums['C0'])
    for a in ('R','E','L'):
        if not vals[a]['review'] and not vals[a]['early']:assert prefix(sums[a])==prefix(sums['B'])
    after,credit=learn(sums,state,graph)
    h=sums['R']
    staged=gs.with_name('committed.json')
    write_json(staged,graph)
    result=runner.writeback.commit(graph_store,staged,task_id=t,episode_id=h['episode_id'],outcome=h['checker'],package=replay(h))
    assert result['applied']
    g=graph_store.load_graph(staged)
    write_gaps(g,result['case_id'],h)
    graph_store.save_graph(g,staged)
    row=dict(**item,step=len(g['records']),before=state,after=after,credit=credit,observed=vals,
             graph_before=sha_file(gs),graph_after=sha_file(staged),completed=runner.now())
    graph_store.save_graph(g,plan.graph_path(c))
    write_json(plan.task_record_path(c,t),row)
    print('committed',runner.now(),c,row['step'],t,{a:v['ok'] for a,v in vals.items()},flush=True)
    return after
