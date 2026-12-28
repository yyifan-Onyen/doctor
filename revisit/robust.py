"""Select a policy under linked or fully crossed paraphrases.

Under passage-local relabeling, correctness on the four original records plus
key agreement across the paraphrases predicts 16-way correctness exactly.
The selector receives only original action feedback and the reader's own
signals. No additional item labels are requested during fitting.
"""
from dataclasses import dataclass
from collections import Counter
from statistics import mean
import itertools
import json
import math
import random

from . import fusion,policy
from .engine import cached,RUN,atomic,checksum
from .infer import key
from .record import grade,public,read,passages
from .strong_rules import comparative
from .search import SEEDS,LIMIT,Outcomes,eligible,audit,joint
from .make import load

KEYS=(('index',),('pairing',),('pairing','check','match'),('index','check','pairing'))
STORIES=(('index',),('index','contrast','rename'))
RULES=tuple(itertools.product(range(len(KEYS)),range(len(STORIES)),(False,True)))
OBJECTIVES=('individual','four','cross')
ROOT=RUN/'factor'
ANCHOR=(0,0,False)


def pool(vec,indices):
    x=math.fsum(vec[k] for k in indices)
    return x/len(indices) if x else vec[indices[0]]


def observe(b,part,turns):
    zs=policy.read_columns(b,turns,part,(('key','index'),)+tuple(('account',x) for x in STORIES[1]))
    for s in fusion.KEYS:
        col=cached(b,part,'check-'+s)
        for t,x,v in zip(turns,col,zs,strict=True):
            v['key',s]=fusion.key_check(t,s).value(x['score'])
    return [features(v,comparative(passages(t.opening,t.response))) for v,t in zip(zs,turns,strict=True)]


def features(x,numeric):
    priors=tuple(pool({v:q for (axis,v),q in x.items() if axis=='key'},k) for k in KEYS)
    stories=tuple(pool({v:q for (axis,v),q in x.items() if axis=='account'},k) for k in STORIES)
    return (priors,stories,None if numeric is None else 1-2*numeric)


def signs(row,rule):
    i,j,math_rule=rule
    keys,accounts,num=row
    a=keys[i]
    b=num if math_rule and num is not None else accounts[j]
    return a,b


def positions(observed,rule):
    return [int((a<0)!=(b<0)) for a,b in map(lambda x:signs(x,rule),observed)]


def evaluate(inputs,obs,rule):
    return [read(t).legal()[i] for t,i in zip(inputs,positions(obs,rule),strict=True)]


@dataclass
class Choice:
    row:Outcomes
    keys:list
    strength:list

    def robust(self):
        assert len(self.keys)==len(self.strength)==len(self.row.hit)
        return [int(ok and self.keys[4*i]==self.keys[4*i+1] and self.keys[4*i+2]==self.keys[4*i+3])
                for i,ok in enumerate(joint(self.row.hit))]

    def score(self,target,indices):
        assert target in OBJECTIVES
        scores=self.row.hit
        if target=='individual':
            hit=sum(scores[4*i+j] for i in indices for j in range(4))
        else:
            group=self.robust() if target=='cross' else joint(scores)
            hit=sum(group[i] for i in indices)
        confidence=math.fsum(self.strength[4*i+j]*(2*scores[4*i+j]-1) for i in indices for j in range(4))
        return (hit,confidence)


class Population:
    def __init__(self,b):
        self.b=b
        self.values={}
        self.records={}
        for split in ('fit','screen','confirm'):
            data=load(split)
            t=list(map(public,data))
            self.values[split]=(data,t,observe(b,split,t))

    def compute(self,phase,rule):
        if (phase,rule) not in self.records:
            data,t,x=self.values[phase]
            choices=evaluate(t,x,rule)
            v=[grade(r,y) for r,y in zip(data,choices,strict=True)]
            coords=[signs(o,rule) for o in x]
            row=Outcomes([r['hit'] for r in v],[r['unsupported'] for r in v])
            self.records[phase,rule]=Choice(row,[int(a<0) for a,b in coords],[abs(a*b) for a,b in coords])
        return self.records[phase,rule]


def choose(data,trial,target):
    ledger=[]
    def request(phase,rule):
        values=data.compute(phase,rule)
        z=values.row
        ledger.append(dict(n=len(z.hit),phase=phase,rule=rule,receipt=checksum([rule,z.hit,z.harm])))
        assert sum(r['n'] for r in ledger)<=LIMIT
        return values
    rand=random.Random(key('factor-bootstrap',trial))
    weights=rand.choices(range(320),k=320)
    ranking=rand.sample(RULES,len(RULES))
    fit={r:request('fit',r) for r in ranking}
    grade0={r:w.score(target,weights) for r,w in fit.items()}
    shortlist=sorted([r for r in ranking if r!=ANCHOR],key=grade0.get,reverse=True)[:5]
    original=request('screen',ANCHOR)
    candidates=[]
    for rule in shortlist:
        z=request('screen',rule)
        valid=eligible(original.row,z.row)
        candidates.append(dict(eligible=valid,rule=rule,score=z.score(target,range(256))))
    winner=max(candidates,key=lambda z:(z['eligible'],z['score']))
    key0=winner['rule']
    certificate=audit(request('confirm',ANCHOR).row,request('confirm',key0).row)
    feedback=sum(r['n'] for r in ledger)
    assert feedback==LIMIT
    ok=certificate['accepted'] and winner['eligible']
    return dict(size=data.b,seed=trial,target=target,labels=ledger,feedback=feedback,weights=weights,
                ranking=[(r,grade0[r]) for r in ranking],screen=candidates,certificate=certificate,
                winner=key0,final=key0 if ok else ANCHOR,accepted=ok)


def fit(b):
    data=Population(b)
    for t in SEEDS:
        results=[]
        for kind in OBJECTIVES:
            result=choose(data,t,kind)
            target=ROOT/str(b)/f'{kind}-{t}.json'
            if target.exists():assert checksum(json.loads(target.read_text()))==checksum(result)
            else:atomic(target,result)
            print(b,t,kind,result['winner'],result['final'],result['certificate'],flush=True)
            if results:
                assert results[0]['labels'][:16]==result['labels'][:16]
                assert results[0]['weights']==result['weights']
            results.append(result)


def predict(b,part,turns):
    x=observe(b,part,turns)
    out={m:fusion.predict(b,part,turns,m) for m in fusion.ARMS}
    for i,rule in enumerate(RULES):
        out['factor-view'+str(i)]=evaluate(turns,x,rule)
    for t,target in itertools.product(SEEDS,OBJECTIVES):
        record=json.loads((ROOT/str(b)/f'{target}-{t}.json').read_text())
        for k in ('winner','final'):
            label=f'factor-{target}-{k}-{t}'
            out[label]=evaluate(turns,x,record[k])
    return out


def crossed_check(b,rows,turns):
    """Check the algebra directly against all 16 decisions on dev."""
    from .orbit import dataset,summary
    expanded=dataset('dev')
    generated=list(map(public,expanded))
    full=observe(b,'dev-orbit',generated)
    for rule in RULES:
        acts=evaluate(generated,full,rule)
        history=summary(expanded,acts)['groups']
        assert all(z['responsive'] and z['stable'] for z in history)
        marker=[i for i in range(len(expanded)) if i%16<4]
        a=[grade(expanded[i],acts[i]) for i in marker]
        nominal=Choice(Outcomes([z['hit'] for z in a],[z['unsupported'] for z in a]),
                 [int(signs(full[i],rule)[0]<0) for i in marker],[0]*len(marker))
        assert nominal.robust()==[z['all16'] for z in history],rule
    print(b,'crossed success contract verified',len(rows)//4,len(RULES),flush=True)


def run(engine,part):
    from .heuristics import decision_stats
    from .orbit import dataset
    for name in (('fit','screen','confirm') if part=='dev' else ())+(part,part+'-orbit'):
        records=dataset(part) if name.endswith('orbit') else load(name)
        turns=list(map(public,records))
        fusion.prepare(engine,name,turns)
    if part=='dev':
        fit(engine.b)
        data=load(part)
        ts=list(map(public,data))
        crossed_check(engine.b,data,ts)
        for m,y in predict(engine.b,part,ts).items():
            print(m,decision_stats(data,y)['groups'],flush=True)
