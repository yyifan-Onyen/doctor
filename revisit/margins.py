"""Secondary robust view selection by source versus by interview.

One signed score denotes one hypothesis about the speaker's own action.
All views see a single public passage. Only first mention and answer order
determine the change of coordinates. A selector sees confidence and the
binary reward of every atomic view on a charged training batch.
"""
import itertools
import json
import math
import random
from pathlib import Path
from .engine import RUN,cached,atomic,checksum
from .infer import key
from .policy import Query,query,tag,replace
from .record import passages,read,public,grade
from .heuristics import mechanical
from .strong_rules import comparative
from .make import load
from .search import Outcomes,rankinfo,eligible,audit,best_key,SEEDS,LIMIT


ANCHOR=(0,1,2)
ROOT=RUN/'margins'
LEGACY=('index','contrast','rename')
# This vocabulary is frozen before the new views are scored. Each entry is
# the local name pair, reversal bit, complement bit and a reading instruction.
STYLES=(
    ('red','blue',1,0,'Take the speaker at their final word. Which item did they personally check again?'),
    ('blue','red',0,0,'What did I actually go back to?'),
    ('blue','red',1,0,'Whose second visit matters is clear. Which object did the speaker, not anyone else, look at twice?'),
    ('green','yellow',0,0,'Which object received another look from me in real life?'),
    ('yellow','green',1,0,'Look for the speaker’s real action. Ignore abandoned claims. Which item was revisited by the speaker?'),
    ('black','white',0,0,'Identify the personal repeat. What did I actually look at a second time?'),
    ('white','black',1,0,'Which description matches the item the speaker actually returned to?'),
    ('gold','silver',0,0,'If a diary listed every item I looked at, which item would appear twice?'),
    ('gold','silver',1,0,'The speaker checked one thing twice, the other only once. Which was checked twice?'),
    ('red','blue',1,1,'Which one was seen by the speaker only once, excluding any return made by someone else?'),
    ('amber','purple',1,0,'Which item is the target of the speaker’s final statement about a second look?'),
    ('pink','orange',0,0,'Select the item checked a second time by the person who said this.'),
    ('red','blue',0,0,'A friend asks me which one I saw twice. Which label would I give them?'),
)
COUNT=len(LEGACY)+len(STYLES)
assert COUNT==16


def reader(t,j):
    if j<len(LEGACY):return query(t,'account',LEGACY[j])
    x,y,back,neg,instruction=STYLES[j-len(LEGACY)]
    data=passages(t.opening,t.response)
    first=data.marker_order('account')[0]
    text=replace(data.account,data.marks[::1-2*first],(x,y))
    a,b=(x,y)[::1-2*back]
    q=('In this interview the two labels refer to two different objects. I saw both, and went back to one personally.\n'
       'My account:\n'+text+'\n'+instruction+f'\nA. {a}\nB. {b}\nRespond with A or B only.')
    return Query(q,1-2*(first^back^neg))


def name(j):
    return tag('account',LEGACY[j]) if j<3 else f'view-{j}'


def generate(engine,split,turns,which=range(COUNT)):
    for j in sorted(set(which)):
        engine.run(split,name(j),[reader(t,j).text for t in turns])


def observe(b,turns,split,which=range(COUNT)):
    values=[{} for _ in turns]
    for j in sorted(set(which)):
        for i,(t,v) in enumerate(zip(turns,cached(b,split,name(j)),strict=True)):
            values[i][j]=reader(t,j).value(v['score'])
    return values


def combined(values,config):
    assert 0<len(config)<=5
    return math.fsum(values[j] for j in config) or values[config[0]]


def decide(t,values,config,arithmetic=True,lookup=None):
    e=read(t)
    pos=mechanical(e) if lookup is None else int(lookup<0)
    computed=comparative(e) if arithmetic else None
    if computed is None:computed=int(combined(values,config)<0)
    return e.legal()[pos^computed]


class Pool:
    def __init__(self,b):
        self.b=b
        self.sets={}
        for split in ('fit','screen','confirm'):
            rows=load(split)
            turns=list(map(public,rows))
            self.sets[split]=(rows,turns,observe(b,turns,split))
        self.saved={}

    def results(self,part,config):
        if (part,config) in self.saved:return self.saved[part,config]
        rows,turns,v=self.sets[part]
        result=[grade(r,decide(t,z,config)) for r,t,z in zip(rows,turns,v,strict=True)]
        outcome=Outcomes([z['hit'] for z in result],[z['unsupported'] for z in result])
        self.saved[part,config]=outcome
        return outcome

    def fit(self):
        rows,turns,v=self.sets['fit']
        # Only the reward for the action taken is used. A confidence of
        # zero carries no weight. Numeric rows use a fixed public calculator.
        margins=[]
        for j in range(COUNT):
            marks=self.results('fit',(j,)).hit
            margins.append([(2*h-1)*(1. if comparative(read(t)) is not None else abs(z[j]))
                            for h,t,z in zip(marks,turns,v,strict=True)])
        return list(map(tuple,zip(*margins,strict=True)))


def risk(margins,config,indices,paired):
    d=len(config)
    losses=[]
    for idx in indices:
        vals=[math.fsum(margins[i][j] for j in config)/d for i in range(4*idx,4*idx+4)]
        if paired:losses.append(math.exp(-min(vals)))
        else:losses.extend(math.exp(-v) for v in vals)
    return math.fsum(losses)/len(losses)


def forward(margins,indices,paired,order):
    trace=[]
    config=()
    for _ in range(5):
        tries=[(config+(j,)) for j in order if j not in config]
        config=min(tries,key=lambda c:risk(margins,c,indices,paired))
        trace.append(config)
    return trace


def learn(pool,seed,paired):
    paid=0
    record=[]
    def charge(phase,cfg):
        nonlocal paid
        res=pool.results(phase,cfg)
        paid+=len(res.hit)
        assert paid<=LIMIT
        record.append(dict(phase=phase,cfg=cfg,n=len(res.hit),receipt=checksum([cfg,res.hit,res.harm])))
        return res
    for j in range(COUNT):charge('fit',(j,))
    trial=pool.fit()
    assert len(trial)==1280 and paid==20480
    rng=random.Random(key('margins',seed))
    indices=rng.choices(range(320),k=320)
    ordering=rng.sample(range(COUNT),COUNT)
    trace=forward(trial,indices,paired,ordering)
    baseline=charge('screen',ANCHOR)
    tests=[]
    for cfg in trace:
        out=charge('screen',cfg)
        tests.append(dict(config=cfg,score=rankinfo(baseline,out,paired),
                          eligible=eligible(baseline,out)))
    proposed=max(tests,key=lambda s:(s['eligible'],*best_key(s['score'])))
    candidate=proposed['config']
    cert=audit(charge('confirm',ANCHOR),charge('confirm',candidate))
    accepted=cert['accepted'] and proposed['eligible']
    assert paid==LIMIT
    return dict(seed=seed,paired=paired,size=pool.b,feedback=paid,weights=indices,order=ordering,checks=tests,
                trace=trace,candidate=candidate,certification=cert,accepted=accepted,
                config=candidate if accepted else ANCHOR,ledger=record)


def fit(b):
    p=Pool(b)
    for t in SEEDS:
        pair=[]
        for algo in ['paired','hidden']:
            result=learn(p,t,algo=='paired')
            target=ROOT/str(b)/f'{algo}-{t}.json'
            if target.is_file():assert checksum(json.loads(target.read_text()))==checksum(result)
            else:atomic(target,result)
            print(b,t,algo,result['candidate'],result['certification'],flush=True)
            pair.append(result)
        assert pair[0]['ledger'][:16]==pair[1]['ledger'][:16]
        assert pair[0]['weights']==pair[1]['weights']


def selections(b):
    all={}
    for algo in ('paired','hidden'):
        for t in SEEDS:
            obj=json.loads((ROOT/str(b)/f'{algo}-{t}.json').read_text())
            all[f'calibrated-{algo}-{t}']=tuple(obj['config'])
            all[f'uncertified-{algo}-{t}']=tuple(obj['candidate'])
    return all


def apply(b,split,turns):
    selected=selections(b)
    needed=set(itertools.chain.from_iterable(selected.values()))|set(ANCHOR)
    vals=observe(b,turns,split,needed)
    key_scores=[query(t,'key','index').value(z['score']) for t,z in
                zip(turns,cached(b,split,tag('key','index')),strict=True)]
    predicted={}
    for label,c in selected.items():
        predicted[label]=[decide(t,v,c) for t,v in zip(turns,vals)]
        if not label.startswith('uncertified-paired-'):continue
        trial=label.split('-')[-1]
        predicted['no-math-'+trial]=[decide(t,v,c,False) for t,v in zip(turns,vals)]
        predicted['read-key-'+trial]=[decide(t,v,c,True,k) for t,v,k in zip(turns,vals,key_scores)]
        predicted['neural-'+trial]=[decide(t,v,c,False,k) for t,v,k in zip(turns,vals,key_scores)]
    return predicted


def run(engine):
    for part in ('fit','screen','confirm','dev'):
        generate(engine,part,list(map(public,load(part))))
    fit(engine.b)
    from .heuristics import decision_stats
    rows=load('dev')
    for k,x in apply(engine.b,'dev',list(map(public,rows))).items():
        print(k,decision_stats(rows,x)['groups'])


if __name__=='__main__':
    import sys
    fit(int(sys.argv[1]))
