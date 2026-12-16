"""State- and goal-conditioned options on the task/tool/case graph. No task labels or argument values."""
import ast,math,re
from collections import defaultdict
from selective import digest,prefix,advantage,install as install135,paired,zero

def words(text):
    return {w.rstrip('s') for w in re.findall('[a-z]{3,}',text.lower())} - set('the with for you and that this have from'.split())

def draft_actions(text):
    block=re.search(r'```python\n(.*?)```',text,re.S) or re.match(r'.*```python\n(.*)',text,re.S)
    if not block:return
    try:tree=ast.parse(block.group(1).strip())
    except (ValueError,SyntaxError):return
    yield from calls_in(tree)

def calls_in(tree):
    for n in sorted((v for v in ast.walk(tree) if isinstance(v,ast.Call)),key=lambda v:(v.lineno,v.col_offset)):
        if n.args or any(k.arg is None for k in n.keywords):continue
        m=re.fullmatch(r'apis\.(\w+\.\w+)',ast.unparse(n.func))
        if m:yield m.group(1),{k.arg for k in n.keywords}

def gaps(api,fields,spec):
    d=spec.get(api)
    if not d or d['method'] not in ('POST','PUT','PATCH'):return []
    pars=d['parameters']
    valid={p['name'] for p in pars}
    missing=sorted({p['name'] for p in pars if p['required']}-fields)
    out=[]
    for bad in sorted(fields-valid):
        x=words(bad)
        links=sorted(p['name'] for p in pars if p['name'] not in fields and x and
                     x<=words(p['name']+' '+p['description']))
        if not links:continue
        out.append(dict(api=api,bad=bad,links=links,missing=missing,
                        key=digest([api,bad,links]),required=bool(missing)))
    return out

def render(g,spec,early=False):
    api=g['api']
    pars=spec[api]['parameters']
    focus=set(g['links'])|set(g.get('missing',[]))
    desc=' '.join(p['name']+': '+p['description'] for p in pars if p['name'] in focus)
    public=', '.join(p['name']+(' (required)' if p['required'] else '') for p in pars)
    if early:
        head=f"If you use {api}, a previous draft used the undocumented name {g['bad']}. Check the current task before using any field."
    else:
        head=f"Proposed {api} uses undocumented field {g['bad']}. Missing required names: {g['missing']}."
    return f"{head} Public parameters: {public}. {desc}"

def overlap(q,h):
    return len(q&h)/math.sqrt(len(q)*len(h)) if q and h else 0.

def value(bank,kind,key):
    # Contextual action values. Accuracy and elapsed cost are never traded against one another.
    data=[z for z in bank if z['kind']==kind and z['key']==key]
    net=sum(z['win'] for z in data)
    common=[z for z in data if z['both']]
    econ=sum(z['eff'] for z in common)
    # Near-zero cost cannot flip a decision. An efficiency preference needs replicated evidence.
    decide=1 if net>0 else -1 if net<0 else 0
    if not decide and not any(z['win'] for z in data) and len(common)>=2:
        if all(z['eff']>.025 for z in common):decide=1
        if all(z['eff']<-.025 for z in common):decide=-1
    return dict(n=len(data),net=net,joint=len(common),eff=econ,decision=decide)

def review_action(arm,g,val):
    if arm in ('NO_QUERY','B','BX'):return False
    if arm in ('L','E'):return True
    if arm=='R' and val['decision']:return val['decision']>0
    return g['required']

def install(loop,job,requests,graph,spec):
    parent=install135(loop,job,requests)
    arm=job['arm_label']
    class Session(parent):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            assert not self.selective
            self.ready=set();self.known=set();self.used=set()
            self.fields_seen=set();self.noted=set();self.offered=set()
            self.events_gap=[];self.proposals_seen=[];self.receipts=[]
            self.query=set(self.index.task_tokens.get(self.task_id,set()))
            self.bank=job['bank'] if arm=='R' else []
            self.refs=defaultdict(list)
            self.fact_nodes={e['dst'][5:] for e in graph['edges'] if e['relation']=='schema_tool' and e['dst'].startswith('tool:')}
            # Explicitly traverse membership, observation, and schema links. Never use the prior task's values.
            for cid,card in graph['cards'].items():
                assert card['task_id']!=self.task_id
                match=overlap(self.query,set(self.index.task_tokens.get(card['task_id'],set())))
                for key in card.get('gap_refs',[]):
                    g=graph['gaps'][key]
                    assert cid in g['cases'] and g['api'] in self.fact_nodes
                    self.refs[key].append((match,cid))
        def observe_cell(self,cell):
            super().observe_cell(cell)
            for call in cell.get('calls',[]):
                app=call['app'];api=app+'.'+call['action']
                self.used.add(api)
                if not call['success']:continue
                result=call.get('result')
                if isinstance(result,dict):
                    self.fields_seen.update(result.keys())
                    if 'access_token' in result:self.ready.add(app)
                if api=='api_docs.show_api_doc':
                    z=call.get('arguments') or {}
                    self.known.add(str(z.get('app_name'))+'.'+str(z.get('api_name')))
        def _trigger(self,phase,grew):
            super()._trigger(phase,grew)
            if arm not in ('Z','L','E','R','G'):return
            for key,refs in sorted(self.refs.items()):
                g=graph['gaps'][key];api=g['api']
                if key in self.offered or api.split('.')[0] not in self.ready:continue
                self.offered.add(key)
                # Read all earlier examples, retain provenance, suppress stale, redundant and irrelevant warnings.
                fit=max(x[0] for x in refs)
                eligible=api not in self.known|self.used and fit>=.20
                v=value(self.bank,'early',key)
                send=eligible and (arm=='E' or (arm=='R' and v['decision']>0))
                label='precondition:'+key
                if send:self.delivery.pending[label]=render(g,spec,True)
                self.events_gap.append(dict(kind='early',key=key,api=api,fit=fit,turn=self.turns()+1,
                    sources=[c for m,c in refs],paths=[['entrance:memory','case:'+c,'gap:'+key,'tool:'+api] for m,c in refs],
                    eligible=eligible,known=api in self.known,attempted=api in self.used,send=send,estimate=v,
                    calls=len(requests),prior_cells=list(self.cell_hashes)))
        def review(self):
            # Parent invokes this only in #135 selective arms, disabled here.
            raise RuntimeError('unexpected gate')
        def inspect_draft(self,text,turn):
            items=[]
            for api,fields in draft_actions(text):
                if api not in self.fact_nodes:continue
                for g in gaps(api,fields,spec):
                    key=g['key']
                    self.proposals_seen.append(dict(**g,turn=turn,draft=digest(text)))
                    marker=(key,tuple(g['missing']))
                    if marker in self.noted:continue
                    self.noted.add(marker)
                    v=value(self.bank,'review',key)
                    send=review_action(arm,g,v)
                    sources=[c for m,c in self.refs.get(key,())]
                    self.events_gap.append(dict(kind='review',**g,turn=turn,draft=digest(text),send=send,estimate=v,
                        paths=[['proposal','tool:'+api,'parameter:'+p] for p in g['links']]+
                              [['tool:'+api,'gap:'+key,'case:'+cid] for cid in sources],
                        sources=sources,prior_doc=api in self.known,attempted=api in self.used,
                        appeared_in_results=sorted(self.fields_seen & (set(g['missing'])|set(g['links']))),
                        calls=len(requests),prior_cells=list(self.cell_hashes)))
                    if send:items.append(render(g,spec))
            return '\n'.join(dict.fromkeys(items))
        def public_summary(self):
            return dict(super().public_summary(),gap_events=self.events_gap,seen_gaps=self.proposals_seen,
                        receipts=self.receipts,bank_hash=digest(self.bank))
    loop.Session98=Session
    return Session

def write_gaps(graph,cid,s):
    card=graph['cards'][cid];assert card['episode_id']==s['episode_id']
    card['gap_refs']=sorted({e['key'] for e in s['seen_gaps']})
    for e in s['seen_gaps']:
        # Save the observed draft/schema conflict, never claim a successful remedy.
        entry=graph.setdefault('gaps',{}).setdefault(e['key'],dict(api=e['api'],bad=e['bad'],
            key=e['key'],links=e['links'],cases=[]))
        if cid not in entry['cases']:entry['cases'].append(cid)

def contrast(main,ref,kind,prior,allowed):
    # Reward for the whole conditional option, only if a single gap explains the contrast.
    a=prefix(main);b=prefix(ref)
    if a==b:
        assert main['checker']==ref['checker']
        return dict(reason='identical')
    k=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
    hit=[e for e in main['gap_events'] if e['send'] and e['kind']==kind and e['calls']==k]
    if len(hit)!=1:return dict(reason='no_unique_anchor',k=k)
    e=hit[0];key=e['key']
    if kind=='review':
        assert k>0 and a[k-1]==b[k-1] and main['request_trace'][k]['kind']=='review'
    if key not in allowed:return dict(reason='unobserved_by_writer',k=k)
    if any(y['key']!=key and y['send'] and y['kind']==kind for y in main['gap_events']):
        return dict(reason='multiple_options',k=k)
    # Compare actual code and outputs before the intervention.
    assert prior(main,e['turn']-1)==prior(ref,e['turn']-1)
    x,y=[int(s['checker']=='passed') for s in (main,ref)]
    ta,tb=[sum(r[2]+r[3] for r in p[k:]) for p in (a,b)]
    return dict(kind=kind,key=key,api=e['api'],k=k,win=x-y,both=bool(x*y),
                eff=advantage(x,y,ta,tb) if x*y else 0.,tokens=[ta,tb])

def review_message(fact):
    return ('The proposed code has NOT been executed. '+fact+
            ' Check the intended operation and its prerequisites. Return one complete executable response. Do not report success yet.')
