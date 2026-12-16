"""Selective delivery over the full C1 policy. The environment never reads the private buffer."""
import hashlib
import json
import math
import random

OPTIONS = ('SEND', 'HOLD', 'DROP')
WIDTH = 10
LR, MAX_STEP = 1.0, .5

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def zero(policy):
    return dict(**policy.zeros(), gate=[0.]*(WIDTH*len(OPTIONS)))

def probabilities(x, w):
    logits = [sum(a*b for a,b in zip(x,w[k:k+WIDTH],strict=True)) for k in range(0,len(w),WIDTH)]
    masses = [math.exp(v-max(logits)) for v in logits]
    return [v/sum(masses) for v in masses]

def gate_grad(x,p,j):
    return [v*((i==j)-q) for i,q in enumerate(p) for v in x]

def draw(p,u):
    for i,v in enumerate(p):
        u -= v
        if u < 0:
            return i
    return len(p)-1

class Navigator:
    def __init__(self,base,session):
        self.base, self.session = base, session

    def __getattr__(self,k):
        return getattr(self.base,k)

    def score_step(self,actions,*args,**kwargs):
        out=self.base.score_step(actions,*args,**kwargs)
        if not self.session.explore_initial or self.session.read_log or len(actions)<=2:
            return out
        # A fixed log(8) bonus for following any edge before the first renderable read.
        # This prior is shared by all graph policies and independent of their weights.
        raw=[p*(8 if a["kind"]=="FOLLOW" else 1) for a,p in zip(actions,out["probability"])]
        total=math.fsum(raw)
        out["probability"]=[p/total for p in raw]
        for c in out["categories"]:
            c["probability"]=math.fsum(p for a,p in zip(actions,out["probability"]) if self.category_of(a)==c["name"])
        return out

    def choose_action(self,scored,actions,rng):
        # Keep the original RNG stream independent of delivery draws.
        orig = self.base.choose_action(scored,actions,rng)
        labels = [(a.get('edge') or {}).get('dst',a['kind']) for a in actions]
        s = self.session
        j = s.pick('nav',labels,scored['probability'],orig['index'],
                   digest([scored['xc'],scored['xf'],sorted(s.frontier),list(s.waiting)]))
        choice = self.base.gradient_for(scored,actions,j)
        if s.events[-1]['target']:
            s.events[-1]['grad']={k:choice['grad_'+k] for k in ('candidate','category')}
        return choice

def install(loop,job,requests):
    class Selective(loop.Session98):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.events, self.read_log, self.waiting = [], [], {}
            self.selective = job['arm_label'] in ('C','D','DX')
            self.gate_rng = random.Random(digest([job['sample_seed'],'gate']))
            self.policy = Navigator(self.policy,self)
            self.w = job['theta']
            assert all(self.weights[k]==self.w[k] for k in ('candidate','category'))
            self.target_seen = False
            self.explore_initial = job.get("explore_initial",False)
            self.emissions = []
            self.cell_hashes = []

        def observe_cell(self,cell):
            self.cell_hashes.append(digest([cell.get("code"),cell.get("output")]))
            return super().observe_cell(cell)

        def pick(self,head,labels,p,j,state,**extra):
            target = head==job.get('anchor') and not self.target_seen
            self.target_seen |= target
            if target and job['arm_label'].endswith('X'):
                j = labels.index('SKIP' if head=='nav' else 'DROP')
            self.events.append(dict(head=head,target=target,labels=list(labels),p=list(p),
                state=state,cells=list(self.cell_hashes),j=j,choice=labels[j],turn=self.turns()+1,requests=len(requests),**extra))
            return j

        def _deliver(self,node,text):
            # Keep the existing renderer, path expansion and visit statistics.
            super()._deliver(node,text)
            if node not in self.delivery.pending:
                return
            body = self.delivery.pending[node]
            source = self.cards[node[5:]]['task_id'] if node.startswith('case:') else None
            self.read_log.append(dict(node=node,turn=self.turns()+1,sha=digest(body),source=source))
            if self.selective:
                self.waiting[node] = (self.delivery.pending.pop(node),self.turns())

        def _trigger(self,phase,grew):
            super()._trigger(phase,grew)
            # A held item can be reconsidered after new feedback, even if expansion ended.
            if self.selective:
                self.review()

        def review(self):
            seen = set(self.delivery.pending.values())
            for node,(body,when) in list(self.waiting.items()):
                repair = self.delivery.repairs.get(node)
                if repair and repair['condition'] not in self.delivery.active:
                    del self.waiting[node]
                    continue
                case = node.startswith('case:')
                passed = case and self.cards[node[5:]]['episode_outcome']=='passed'
                x = list(map(float,[1,case,node.startswith('tool:'),bool(repair),self.goal_match(node),
                    passed, bool(self.delivery.active),when<self.turns(),bool(seen),min(len(body)/800,1)]))
                p = probabilities(x,self.w['gate'])
                state = digest([node,body,x,list(self.waiting),sorted(seen),list(self.path_nodes)])
                j = self.pick('gate',list(OPTIONS),p,draw(p,self.gate_rng.random()),state,
                              node=node,sha=digest(body),x=x,held=when<self.turns())
                if self.events[-1]['target']:
                    self.events[-1]['grad'] = {'gate':gate_grad(x,p,j)}
                if OPTIONS[j]=='SEND':
                    self.delivery.pending[node]=body
                    seen.add(body)
                if OPTIONS[j]!='HOLD':
                    del self.waiting[node]

        def take_graph_text(self):
            nodes=list(self.delivery.pending)
            delta=super().take_graph_text()
            if delta:
                self.emissions.append((self.turns()+1,nodes,delta))
            return delta

        def public_summary(self):
            out=super().public_summary()
            out.update(request_trace=requests,policy_trace=self.events,reads=self.read_log,
                       theta_hash=digest(self.w),held_end=list(self.waiting))
            return out
    loop.Session98=Selective
    return Selective

def advantage(a,b,ta,tb):
    if a!=b:
        return int(a)-int(b)
    return .5*(tb-ta)/(ta+tb) if a and ta+tb else 0.

def update(w,grad,value):
    norm=math.sqrt(sum(v*v for row in grad.values() for v in row))
    raw=LR*value
    step=raw*min(1.,MAX_STEP/(abs(raw)*norm or 1))
    return {k:[v+step*g for v,g in zip(row,grad.get(k,[0.]*len(row)),strict=True)]
            for k,row in w.items()},dict(scale=step,grad_norm=norm,clipped=step!=raw)

def prefix(s):
    return [(r['hash'],r['response'],r['input'],r['output']) for r in s['request_trace']]

def paired(w,a,b,cells):
    assert a['theta_hash']==b['theta_hash']==digest(w)
    assert a['graph_snapshot_sha256']==b['graph_snapshot_sha256'] and a['task_id']==b['task_id']
    traces=[s['policy_trace'] for s in (a,b)]
    targets=[[i for i,e in enumerate(tr) if e['target']] for tr in traces]
    assert targets[0]==targets[1] and len(targets[0])<=1
    if not targets[0]:
        assert traces[0]==traces[1] and prefix(a)==prefix(b) and a['checker']==b['checker']
        return w,dict(reason='unreached',value=0)
    i=targets[0][0]
    assert traces[0][:i]==traces[1][:i]
    x,y=[tr[i] for tr in traces]
    assert all(x[k]==y[k] for k in x if k not in ('grad','j','choice'))
    k=x['requests']
    assert prefix(a)[:k]==prefix(b)[:k] and cells(a,k)==cells(b,k)
    suffix=[sum(t[2]+t[3] for t in prefix(s)[k:]) for s in (a,b)]
    same=prefix(a)==prefix(b)
    if x['j']==y['j']:
        assert same and traces[0]==traces[1]
    if same:
        assert a['checker']==b['checker']
    val=advantage(a['checker']=='passed',b['checker']=='passed',*suffix)
    after,detail=update(w,x['grad'],val)
    return after,dict(index=i,head=x['head'],prefix=k,main=x['choice'],reference=y['choice'],
                      same_requests=same,suffix=suffix,value=val,**detail)
