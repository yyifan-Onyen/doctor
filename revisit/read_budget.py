"""A signed, bounded reader and its one-turn, on-demand implementation.

The policy maps a single turn and access to single-prompt readings to
one legal action. It never sees a different interview at inference. A
paired request here means two assignments of *names in the input*.
"""
import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import probe_deploy as online, probe_scalar as scalar, probe_solution as controls
from . import probe_votes as votes, read_order as order, swap_clauses as clauses, swap_restate as extra
from .engine import checksum
from .record import public,read

pm,st,f=votes.pm,votes.st,votes.f
FORMS=(*pm.DIRECT,"notes","check")
GLOBAL=2
SHAPES=(2,4)
ALIGNED="added-cues-scalars-both-check"
MODES=("adaptive","constant","forward","backward","always","reference")
TRAIN=("fit","screen")
COSTS=("tokens","calls")


def gains(size):
    params=scalar.verify(size)
    weights=np.array(params["params"]["cues-scalars"])
    assert weights.ndim==1 and len(weights)==len(pm.qualified.NAMES)+GLOBAL
    # The control averages each margin across the two name assignments
    # before scaling the first two by 4 * sqrt(2). The last two are averaged.
    return weights[:-2],np.r_[weights[-2:]/(8*math.sqrt(2)),.25,.25]


@dataclass(frozen=True)
class Examples:
    initial:np.ndarray
    terms:np.ndarray
    cost:np.ndarray
    kinds:np.ndarray

    def summary(self):
        return checksum([x.tolist() for x in (self.initial,self.terms,self.cost,self.kinds)])


def table(size,part):
    w,g=gains(size)
    margins,counts,ix=scalar.scores(size,part)
    initial=(pm.cues(part)@w)[ix]+3*controls.cues(part)
    other=[extra.collect(size,part,s)for s in FORMS[2:]]
    assert np.array_equal(other[0].accepted,other[1].accepted)
    arrays=[margins[s][ix]for s in pm.DIRECT]+[x.scores for x in other]
    terms=g*np.column_stack([x[:,0].astype(float)-x[:,1].astype(float) for x in arrays])
    unchanged=scalar.decisions(size,part)["cues-scalars"]+3*controls.cues(part)+sum(v.odd for v in other)/2
    np.testing.assert_allclose(unchanged,initial+terms.sum(1),atol=1e-10,rtol=0)
    cost=np.column_stack([counts[s][ix].sum(1) for s in pm.DIRECT]+[x.costs.sum(1)for x in other]).astype(int)
    numeric=np.array([x is not None for x in votes.presentation(part)[2]])
    kinds=np.where(numeric,0,np.where(other[0].accepted,4,2))
    cost[numeric]=0
    assert np.array_equal(cost>0,np.arange(4)[None,:]<kinds[:,None])
    return Examples(initial,terms,cost,kinds)


def extract(cases,k):
    use=cases.kinds==k
    return cases.initial[use],np.clip(cases.terms[use,:k],-order.RADIUS,order.RADIUS),cases.cost[use,:k]


def plans(size):
    data=[table(size,part) for part in TRAIN]
    policy={}
    for k in SHAPES:
        z,x,c=(np.concatenate(vals)for vals in zip(*(extract(y,k) for y in data),strict=True))
        item=order.fit(z,x,c)
        observed=sum(order.route(v,a,u,item["table"]).tokens for v,a,u in zip(z,x,c,strict=True))
        assert observed==item["cost"]<=item["static"]
        policy[str(k)]=item
    return dict(parts=TRAIN,fingerprints=[x.summary() for x in data],policy=policy,
                coefficients=checksum([x.tolist() for x in gains(size)]))


def policy(schedules,k,mode):
    detail=schedules["policy"][str(k)]["table"]
    if mode=="adaptive":return detail
    if mode=="constant":return tuple(detail["backoff"])
    if mode=="backward":return tuple(reversed(range(k)))
    if mode=="forward":return tuple(range(k))
    raise KeyError(mode)


def questions(t,key):
    if key in pm.DIRECT:
        return tuple(st.questions(st.canon(t),key))
    return clauses.pair(t,key)


class Signed:
    """No use of the cached campaigns or source identifiers here."""
    def __init__(self,size,schedule):
        self.w,self.g=gains(size)
        self.plan=schedule
        assert self.plan["coefficients"]==checksum([self.w.tolist(),self.g.tolist()])

    def decide(self,turn,request,mode="adaptive"):
        assert mode in MODES
        e=read(turn)
        number=online.comparative(e)
        if number is not None:
            return f.choose(turn,0,True),0,(),0.
        desc=clauses.form(turn)
        k=2 if desc is None else 4
        initial=float(online.language(e)@self.w+3*online.ph.vote(desc))
        values=[None]*k
        path=[]
        tokens=0
        for _ in range(k):
            if mode in ("always","reference"):
                j=len(path)
            else:
                j=order.choose(values,initial,policy(self.plan,k,mode))
                if j is None:break
            key=FORMS[j]
            item=request(key,questions(turn,key))
            assert item.margin.shape==item.lengths.shape==(2,) and np.all(item.lengths>0)
            value=self.g[j]*(float(item.margin[0])-float(item.margin[1]))
            assert math.isfinite(value)
            if mode!="reference":
                value=min(max(value,-order.RADIUS),order.RADIUS)
            values[j]=value
            path.append(j)
            tokens+=int(sum(item.lengths))
        z=order.partial(initial,values)
        assert mode=="reference" or order.closed(z,k-len(path))
        return f.choose(turn,z,False),tokens,tuple(path),z


class Recordings:
    """An exact prompt-keyed stand-in for the local frozen engine."""
    def __init__(self,size,part):
        self.data={}
        self.trail=[]
        seen,_=st.index(part)
        m,c,_=scalar.scores(size,part)
        for key in pm.DIRECT:
            for i,v in enumerate(seen):
                self.store(key,tuple(st.questions(v,key)),m[key][i],c[key][i])
        for key in FORMS[2:]:
            batch=extra.collect(size,part,key)
            for i,row in enumerate(st.corpus(part)):
                pair=questions(public(row),key)
                assert bool(pair)==batch.accepted[i]
                if pair is not None:self.store(key,pair,batch.scores[i],batch.costs[i])

    def store(self,key,pair,scores,costs):
        old=self.data.setdefault((key,pair),online.Response(None,scores,costs))
        assert np.array_equal(old.margin,scores) and np.array_equal(old.lengths,costs)

    def __call__(self,key,pair):
        value=self.data[key,pair]
        self.trail.append((key,int(sum(value.lengths))))
        return value


def evaluate(size,part,schedule):
    """Compare two implementations. The first consumes public input one at a time."""
    reader=Signed(size,schedule)
    cache=Recordings(size,part)
    rows=st.corpus(part)
    examples=table(size,part)
    clipped=np.clip(examples.terms,-order.RADIUS,order.RADIUS)
    all_terms=examples.initial+np.sum(clipped,axis=1)
    _,_,numeric,legal=votes.presentation(part)
    pred,_=votes.underlying(part,all_terms)
    parallel=legal[np.arange(len(rows)),pred]
    if part=="dev":
        tuning=False
    else:tuning=part in TRAIN
    outcome={}
    for mode in MODES:
        acts=[]
        paths=[]
        charges=[]
        pairs=[]
        for i,r in enumerate(rows):
            t=public(r)
            cache.trail.clear()
            action,n,path,margin=reader.decide(t,cache,mode=mode)
            assert list(map(lambda j:FORMS[j],path))==[a for a,b in cache.trail]
            assert sum(u for _,u in cache.trail)==n
            if numeric[i] is not None:
                assert not path and n==0
            elif mode!="reference":
                assert (margin<0)==(all_terms[i]<0)
            if mode!="reference":
                assert action==parallel[i],(size,part,i,mode)
            acts.append(int(action))
            paths.append("".join(map(str,path)))
            charges.append(n)
            pairs.append(2*len(path))
        assert set(acts)<=set(range(6))
        outcome[mode]=dict(acts=acts,tokens=charges,calls=pairs,
                           paths=dict(Counter(paths)),trace=checksum(paths))
    # Per-turn lower bound, never used to select a reading.
    lower=np.zeros((len(rows),2),int)
    for i,k in enumerate(examples.kinds):
        if k:
            bounds=order.oracle(examples.initial[i],clipped[i,:k],examples.cost[i,:k])
            lower[i]=bounds[0],2*bounds[1]
            for mode in MODES[:4]:
                assert bounds[0]<=outcome[mode]["tokens"][i]
    return dict(size=size,part=part,known=tuning,reference=ALIGNED,
                lower=lower.tolist(),source=examples.summary(),schedule=checksum(schedule),output=outcome)


def trial(size):
    schedule=plans(size)
    print(size,[(k,d["size"],d["visited"],d["cost"],d["static"])for k,d in schedule["policy"].items()])
    for part in ("dev","confirm"):
        result=evaluate(size,part,schedule)
        print(size,part,"floor",np.mean(result["lower"],axis=0),flush=True)
        for key,v in result["output"].items():
            score=f.score(part,v["acts"])
            print(size,part,key,*(round(t,4)for t in (score["joint"],np.mean(v["calls"]),np.mean(v["tokens"]))),flush=True)


if __name__=="__main__":
    for b in (4,8):trial(b)

