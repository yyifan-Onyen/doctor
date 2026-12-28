"""Decisions from probabilities of sets of recorded actions.

The class is a pair in {A,B,C,D,missing}^2 except (missing,missing).
For a decision (i,j), each singleton event earns a point if the recorded
action agrees, whereas a full event requires both matches. The expected
utility is p(i,-) + p(-,j) + p(i,j). Each training row gets one vote.
This differs from the MAP pair rule and from marginal decoding.
"""
from collections import Counter
from functools import lru_cache
import itertools
import argparse

import numpy as np

from drsi import sharc_eval as ev
from . import sharc as dataset
from . import sharc_code as code

TABLES=(code.PAIRED,code.RANDOM)
ARMNAME={
    "base":"base",
    "checklist":"checklist",
    "direct":code.SINGLE,
    "direct-link":code.SINGLE,
    "separate":code.SEPARATE,
    "separate-link":code.SEPARATE,
    **{arm+tag:arm for arm in TABLES for tag in ("","-marginal","-half","-only","-independent")},
}
NAMES=tuple(ARMNAME)


def bounded_softmax(x):
    assert np.isfinite(x).all()
    raw=np.exp(x-np.max(x,axis=-1,keepdims=True))
    return raw/raw.sum(axis=-1,keepdims=True)


def actions(x):
    assert x.ndim==3 and x.shape[1:]==(4,4)
    j=np.argmax(x.reshape(-1,16),axis=1)
    return np.column_stack((j//4,j%4))


def utilities(prob,option):
    """Score all 16 possible complete response functions, including ties."""
    assert prob.ndim==2 and prob.shape[1]==24
    assert np.all(prob>=0) and np.isfinite(prob).all()
    yes=prob[:,:4,None]
    no=prob[:,None,4:8]
    both=prob[:,8:].reshape(-1,4,4)
    if option=="only":
        return both
    if option=="complete":
        return yes+no+both
    if option=="independent":
        # Keep total mass and both marginals of the full events intact.
        # Replace only dependence by its conditional-independence projection.
        total=both.sum((1,2),keepdims=True)
        outside=both.sum(2,keepdims=True)*both.sum(1,keepdims=True)
        return yes+no+np.divide(outside,total,out=np.zeros_like(outside),where=total>0)
    assert option in ("marginal","half")
    weight=1.0 if option=="marginal" else .5
    return yes+no+weight*(both.sum(2,keepdims=True)+both.sum(1,keepdims=True))


@lru_cache(maxsize=1)
def dependence():
    """One prior from train for a two-pass scalar and a one-pass separate control."""
    rows=dataset.records("train")
    p=np.full((4,4),1.,dtype=float)
    for i,j in dataset.siblings(rows)[0]:
        p[rows[i].outcome,rows[j].outcome]+=1
    p=p/p.sum()
    return np.sqrt(p/(p.sum(1,keepdims=True)*p.sum(0,keepdims=True)))


def decide(name,logits,slots):
    """No training text or label needed at inference. Separate-link and
    direct-link use a 4 by 4 matrix computed before evaluation."""
    arm=ARMNAME[name]
    assert logits.ndim==2 and logits.shape[1]==24
    idx=np.array([pair[0][0] for pair in slots],dtype=int)
    use=np.array([len(pair)==2 for pair in slots])
    out=np.repeat(logits[idx,:4].argmax(1)[:,None],2,axis=1)
    if not np.any(use):
        return out
    if arm in TABLES:
        policy="complete" if name==arm else name[len(arm)+1:]
        assert all(j[0][0]==j[-1][0] for j in slots)
        prob=bounded_softmax(logits[idx[use]])
        out[use]=actions(utilities(prob,policy))
    else:
        first=logits[idx[use],:4]
        if arm==code.SEPARATE:
            assert all(j[0][0]==j[-1][0] for j in slots)
            second=logits[idx[use],4:8]
        else:
            second=logits[[j[-1][0] for j in slots if len(j)==2],:4]
        # Omit symbols with no applicable labels in separate training.
        if name.endswith("-link"):
            out[use]=actions(first[:,:,None]+second[:,None,:]+np.log(dependence())[None])
        else:
            out[use]=np.column_stack((first.argmax(1),second.argmax(1)))
    return out


def decode(b,part,name,trial,view="ordinary"):
    arm=ARMNAME[name]
    logits,_,_=ev.columns(b,part,arm,trial,view)
    _,slots,_=ev.inputs(part,arm,view)
    turns=dataset.public(part)
    table=decide(name,logits,slots)
    assert table.shape==(len(turns),2)
    own=[t.observed() if t.history else 0 for t in turns]
    return table,table[np.arange(len(turns)),own]


def sample_cost(b,part,arm,trial,view):
    scores,cost,sig=ev.columns(b,part,arm,trial,view)
    root=ev.folder(b,part,arm,trial,view)
    spec=ev.meta(b,part,arm,trial,view)
    values=[r["input"] for i,j in ev.blocks(spec["total"],spec["actual"])
            for r in ev.read(root/f"{i}.json")["rows"]]
    _,slots,_=ev.inputs(part,arm,view)
    assert len(scores)==len(values)
    factual,other=0,0
    for t,opts in zip(dataset.public(part),slots,strict=True):
        here=t.observed() if len(opts)==2 else 0
        factual+=values[opts[here][0]]
        if len(opts)==2 and opts[1][0]!=opts[0][0]:
            other+=values[opts[1-here][0]]
    return dict(columns=sig,batch=cost,online=dict(n=len(slots),actual=factual,total=factual+other))


def summary(b,part,name,trial,view):
    table,pred=decode(b,part,name,trial,view)
    rows=dataset.records(part)
    pairs,_=dataset.siblings(rows)
    assert all(np.array_equal(table[i],table[j]) for i,j in pairs)
    m=dataset.metrics(rows,pred)
    return m


def check():
    rng=np.random.default_rng(4417)
    xx=bounded_softmax(rng.normal(size=(200,24)))
    options=("complete","marginal","half","only","independent")
    for option in options:
        u=utilities(xx,option)
        assert u.shape==(len(xx),4,4)
        for i,j in itertools.product(range(4),repeat=2):
            if option=="independent":
                b=xx[:,8:].reshape(-1,4,4)
                pair=b[:,i,:].sum(1)*b[:,:,j].sum(1)/b.sum((1,2))
                expected=xx[:,i]+xx[:,4+j]+pair
            else:
                def reward(a,b):
                    if a is not None and b is not None:
                        if option in ("marginal","half"):
                            return ((a==i)+(b==j))*(1. if option=="marginal" else .5)
                        return float((a,b)==(i,j))
                    return float(option!="only" and (a==i or b==j))
                expected=xx@np.array([reward(a,b) for a,b in code.CELLS])
            np.testing.assert_allclose(u[:,i,j],expected)
    for s,p in zip(actions(utilities(xx,"marginal")),xx,strict=True):
        assert all(np.argmax(code.distribution(np.log(p),side))==s[side] for side in range(2))
    trials=Counter()
    for name,arm in ARMNAME.items():
        queries,slots,count=ev.inputs("dev",arm,"ordinary")
        raw=rng.standard_normal((len(queries),24))
        table=decide(name,raw,slots)
        assert all(np.array_equal(table[i],table[j]) for i,j in dataset.siblings(dataset.records("dev"))[0])
        assert table.shape==(2270,2) and np.isin(table,list(range(4))).all()
        for i,t in enumerate(dataset.public("dev")):
            if not t.history:
                assert table[i,0]==table[i,1]==raw[slots[i][0][0],:4].argmax()
        trials[name]+=len(table)
    print("oracle comparisons",len(xx)*16*len(options),"development checks",sum(trials.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("check","dev","test"))
    p.add_argument("--sizes",nargs="+",choices=dataset.SIZES,type=int,default=dataset.SIZES)
    p.add_argument("--arms",nargs="+",choices=NAMES,default=NAMES)
    p.add_argument("--seeds",nargs="+",choices=dataset.TRIALS,type=int,default=dataset.TRIALS)
    p.add_argument("--view",choices=ev.VIEWS,default=ev.VIEWS[0])
    a=p.parse_args()
    if a.stage=="check":
        check()
    else:
        for b,name in itertools.product(a.sizes,a.arms):
            for t in ((0,) if ARMNAME[name] in ev.FROZEN else a.seeds):
                results=summary(b,a.stage,name,t,a.view)
                print(b,name,t,a.view,*[round(z*100,2) if z is not None else "NA" for z in
                    (results["micro"],results["macro"],*(results["pairs"][k]["accuracy"]
                    for k in ("all","change","stable","ask")))],flush=True)
