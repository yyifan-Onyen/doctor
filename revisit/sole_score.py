"""Prespecified contrasts for one row per prefix. Only histories are scored."""
import argparse
from itertools import product

import numpy as np

from drsi import sole_eval as ev
from . import sharc as data, sharc_policy as policy, sharc_stats as stats, sole_reply as few
from .engine import checksum
from .seal import commit

ALTS=("copied","omitted")
TESTS=tuple((f"{b}/linked",f"{b}/{arm}")for b,arm in product(data.SIZES,ALTS))
SAMPLES=20000
FLIPS=99999
SEED=743946
SLICES=("history","pairs","ask","stable","change")


def decode(x,arm):
    assert x.ndim==2 and x.shape[1]==24 and np.isfinite(x).all()
    if arm=="omitted":
        return {"omitted":np.column_stack((x[:,:4].argmax(1),x[:,4:8].argmax(1)))}
    assert arm in ("linked","copied")
    j=policy.bounded_softmax(x[:,8:]).reshape(-1,4,4)
    full=policy.actions(j)
    marg=np.column_stack((j.sum(2).argmax(1),j.sum(1).argmax(1)))
    return {arm:full,arm+"-marginal":marg}


def data_axes(part):
    rows=data.records(part)
    whole=stats.groups(rows)
    mark=np.array([bool(r.turn.history) for r in rows])
    records=[r for r in rows if r.turn.history]
    group=whole[mark]
    _,order=ev.inputs(part)
    assert len(records)==len(group)==len(order)
    pairs=np.array(data.siblings(records)[0],dtype=int).reshape(-1,2)
    assert len(pairs) and len(pairs)==len(data.siblings(rows)[0])
    assert (group[pairs[:,0]]==group[pairs[:,1]]).all()
    assert (np.array(order)[pairs[:,0]]==np.array(order)[pairs[:,1]]).all()
    y=np.array([r.outcome for r in records])
    side=np.array([r.turn.observed() for r in records])
    assert (side[pairs]==[0,1]).all()
    return group,int(whole.max())+1,pairs,y,side


def readouts(part,dummy):
    rng=np.random.default_rng(SEED)
    texts,order=ev.inputs(part)
    polls={}
    job={}
    for b,t,arm in product(data.SIZES,data.TRIALS,few.ARMS):
        if dummy:
            x=rng.normal(size=(len(texts),24))[list(order)]
            cost={}
        else:
            x,cost=ev.columns(b,arm,t,part)
        job[f"{b}/{t}/{arm}"]=cost
        for name,v in decode(x,arm).items():
            polls.setdefault(f"{b}/{name}",[]).append(v)
    assert len(job)==18 and len(polls)==10
    return {k:np.stack(v,axis=0) for k,v in polls.items()},job


def evaluate(part,choices,synthetic=False):
    group,g,pairs,y,side=data_axes(part)
    groups=group[pairs[:,0]]
    ask=(y[pairs]==2).sum(1)==1
    stable=y[pairs[:,0]]==y[pairs[:,1]]
    masks=dict(pairs=np.ones(len(pairs),bool),ask=ask,stable=stable,change=~stable)
    support={"history":group,**{k:groups[v]for k,v in masks.items()}}
    draws=256 if synthetic else SAMPLES
    weights=np.random.default_rng(SEED+1).multinomial(g,np.full(g,1./g),size=draws)
    scores={}
    for name,z in choices.items():
        assert z.shape==(3,len(y),2)
        assert np.array_equal(z[:,pairs[:,0]],z[:,pairs[:,1]])
        own=z[:,np.arange(len(y)),side]
        single=(own==y[None])
        correct=single[:,pairs].all(axis=2)
        assert np.array_equal(correct,(z[:,pairs[:,0],:]==y[pairs][None]).all(axis=2))
        scores[name]=dict(history=single.astype(float),**{k:correct[:,v].astype(float)for k,v in masks.items()})

    def summarize(v,k):
        assert v.shape==(3,len(support[k]))
        if v.shape[1]==0:
            return None,None,None
        count=np.bincount(support[k],minlength=g)
        total=np.bincount(support[k],weights=v.mean(axis=0),minlength=g)
        resampled=stats.fraction(weights@total,weights@count)
        seeds=v.mean(axis=1)
        assert np.isclose(total.sum()/count.sum(),seeds.mean())
        mean=float(seeds.mean())
        ans=dict(n=int(count.sum()),groups=int((count>0).sum()),peak=int(count.max()),
                 value=mean,seed=seeds.tolist(),spread=float(seeds.std(ddof=1)),
                 leave_one_out=((seeds.sum()-seeds)/2).tolist(),bootstrap=stats.bounds(resampled))
        return ans,total,count

    all_scores={key:{k:summarize(v[k],k)[0]for k in SLICES}for key,v in scores.items()}
    tests=[]
    for i,(a,b) in enumerate(TESTS):
        comparison={}
        for k in SLICES:
            difference=scores[a][k]-scores[b][k]
            out,total,count=summarize(difference,k)
            if out is None:
                comparison[k]=None
                continue
            out["gain"]=(difference>0).sum(1).tolist()
            out["loss"]=(difference<0).sum(1).tolist()
            if k=="ask":
                keep=count>0
                p,nz,n=stats.signflip(total[keep],FLIPS,SEED+i+2)
                flat=bool(keep.sum()<2 or np.ptp(total[keep]/count[keep])<1.e-10)
                out.update(raw=p,p=1. if flat else p,flat=flat,nonzero=nz,reps=n)
            comparison[k]=out
        tests.append(dict(ours=a,other=b,delta=comparison))
    for row,q in zip(tests,stats.holm([(t["delta"]["ask"] or {}).get("p",1.)for t in tests]),strict=True):
        row["adjusted"]=q
        delta=row["delta"]["ask"]
        row["positive"]=bool(delta and q<.05 and delta["value"]>0)
    return dict(clusters=g,systems=all_scores,contrasts=tests,pass_all=all(x["positive"]for x in tests))


def score(part,dummy=False):
    assert not dummy or part=="dev"
    from . import sole_plan as registry
    design="dummy" if dummy else registry.verify() if part=="dev" else registry.test_entry()
    tree,jobs=readouts(part,dummy)
    out=evaluate(part,tree,dummy)
    rec=dict(protocol=design,dummy=dummy,part=part,runs=jobs,analysis=out,
             labels={k:checksum(v.tolist())for k,v in tree.items()})
    if not dummy:
        commit(few.ROOT/f"report-{part}.json",rec)
    print("Synthetic" if dummy else part,checksum(rec),flush=True)
    for row in out["contrasts"]:
        print(row["ours"],row["other"],row["adjusted"],(row["delta"]["ask"]or {}).get("value"))
    return rec


def test():
    # Independent singleton and marginal optima, tie order, and a reversal.
    x=np.full((4,24),-20.)
    x[:,2]=3.
    x[:,7]=4.
    x[:,8]=np.log(.38)
    x[:,9]=np.log(.32)
    x[:,13]=np.log(.3)
    x[3,:]=0
    for arm in ("linked","copied"):
        pred=decode(x,arm)
        assert (pred[arm]==0).all() and (pred[arm+"-marginal"][:3]==[0,1]).all()
        assert (pred[arm+"-marginal"][3]==[0,0]).all()
    assert (decode(x,"omitted")["omitted"][:3]==[2,3]).all()
    data=score("dev",True)
    report=data["analysis"]
    for values in report["systems"].values():
        assert values["history"]["n"]==1509 and values["pairs"]["n"]==283 and values["ask"]["n"]==91
    group,g,pairs,y,side=data_axes("dev")
    perfect=np.zeros((3,len(y),2),int)
    perfect[:,np.arange(len(y)),side]=y
    perfect[:,pairs[:,0]]=perfect[:,pairs[:,1]]=y[pairs]
    bad=(perfect+1)%4
    values={k:perfect if k.endswith("/linked") else bad for k in data["labels"]}
    upper=evaluate("dev",values,True)
    assert not upper["pass_all"]
    for z in upper["contrasts"]:
        assert z["adjusted"]==1. and z["delta"]["ask"]["value"]==1.
    print("Passed one-row analysis tests.")


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("part",choices=("dev","test","check"))
    a=cmd.parse_args()
    if a.part=="check":
        test()
    else:
        score(a.part)

