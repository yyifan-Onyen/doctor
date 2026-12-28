"""Separate analyses of unadapted readers and systems with development labels."""
import argparse
from itertools import product

import numpy as np
from drsi import possible_eval as ev
from . import possible as task, possible_fit as fit, context_views as base, context_study as original
from . import sharc as d, sharc_stats as s
from .engine import checksum
from .seal import read,commit

N=20000
SIGNS=99999
SEED=72461
FIXED=tuple((r+"/raw-decode",r+"/raw-legal") for r in task.READERS)
COMBINED=tuple((k+"/with-joint/supported",alt) for k in fit.PANELS for alt in (
    str(fit.SIZES[k])+"/baseline/supported",k+"/with-direct/supported",k+"/shuffle/supported"))
HIST={"micro":.779,"macro":.812}
FROZEN=task.ROOT/"fits.json"


def destination(part):
    return task.ROOT/f"estimates-{part}.json"


def evaluate(rows,pred,m=N,flips=SIGNS):
    # Draws are identical across all systems and outcomes.
    q=list(pred)
    num,den=s.scores(rows,pred)
    g=len(den["micro"])
    w=np.random.default_rng(SEED).multinomial(g,np.full(g,1./g),size=m)
    boot=s.measures(num,den,w)
    points=s.measures(num,den,np.ones((1,g)))
    fields=("micro","macro","ask-stop","all","ask","stable","change")
    families={}
    for label,pairs in (("frozen",FIXED),("combined",COMBINED)):
        out=[]
        shifts=[]
        for l,(a,b) in enumerate(pairs):
            ia,ib=q.index(a),q.index(b)
            doc={}
            for k in fields:
                obs=points[k][0,ia]-points[k][0,ib]
                delta=boot[k][:,ia]-boot[k][:,ib]
                doc[k]=dict(value=float(obs) if np.isfinite(obs) else None,**s.bounds(delta))
                if k=="micro":shifts.append(delta-obs)
            raw=num["micro"][:,ia]-num["micro"][:,ib]
            p,nz,reps=s.signflip(raw,flips,SEED+l+1)
            out.append(dict(a=a,b=b,delta=doc,p=p,nz=nz,reps=reps))
        scale,cut,n=simultaneous(shifts)
        for z,qval,sd in zip(out,s.holm([r["p"]for r in out]),scale,strict=True):
            x=z["delta"]["micro"]["value"]
            sim=[x-cut*sd,x+cut*sd] if sd>1.e-10 else None
            passed=bool(sim and sim[0]>0. and qval<.05)
            z.update(q=qval,interval=sim,passed=passed)
        families[label]=dict(rows=out,sim=cut,n=n,positive=all(z["passed"]for z in out))
    offsets=[]
    historic=[]
    for a,k in product((fit.SECOND,fit.DESIGNATED),HIST):
        ix=q.index(a)
        observed=float(points[k][0,ix])
        offsets.append(boot[k][:,ix]-observed)
        historic.append(dict(model=a,metric=k,value=observed,reference=HIST[k],delta=observed-HIST[k]))
    scale,cut,n=simultaneous(offsets)
    for row,sd in zip(historic,scale,strict=True):
        centre=row["value"]
        row["range"]=[centre-cut*sd,centre+cut*sd] if sd>1.e-10 else None
    return dict(families=families,descriptive=dict(rows=historic,cut=cut,n=n))


def simultaneous(shifts):
    z=np.column_stack(shifts)
    keep=np.isfinite(z).all(1)
    assert keep.mean()>.90
    sd=z[keep].std(0,ddof=1)
    v=np.divide(abs(z[keep]),sd,out=np.zeros_like(z[keep]),where=sd>1.e-10)
    return sd,float(np.quantile(v.max(1),.95)),int(keep.sum())


def data(part,dummy=False):
    sizes={b:base.Bank.read(b,part,dummy)for b in d.SIZES}
    stamps={k:v for obj in sizes.values()for k,v in obj.receipts.items()}
    if not dummy:assert read(original.destination(part))["columns"]==stamps
    table={}
    costs={}
    rng=np.random.default_rng(SEED)
    for name in task.READERS:
        if dummy:
            items,indices=task.sequence(part)
            table[name]=rng.normal(size=(len(items),8,4))[list(indices)]
            costs[name]={}
        else:
            table[name],costs[name]=ev.columns(name,part)
    return sizes,table,costs,stamps


def compute(part,dummy=False):
    from . import possible_plan as plan
    assert part in ("dev","test") and (not dummy or part=="dev")
    if dummy:
        tag=checksum(plan.design())
    elif part=="dev":
        plan.before()
        tag=plan.verify()
    else:
        tag=plan.gate()
    rows=d.records(part)
    banks,panel,budget,stamps=data(part,dummy)
    par=read(FROZEN)["parameters"] if part=="test" else None
    pred,p,diag=fit.run(part,rows,panel,banks,par)
    if part=="test":assert p==par
    labels={name:checksum(value.tolist())for name,value in pred.items()}
    if not dummy:
        other=read(original.destination(part))["labels"]
        for b,rule in product(d.SIZES,fit.FACETS):
            target=f"{b}/context/"+("free" if rule=="free" else "allow")
            assert labels[f"{b}/baseline/{rule}"]==other[target]
    bill={}
    for key,(b,c,models,family) in fit.settings().items():
        prior=dict(sequences=0,input=0,seconds=0.) if b is None else banks[b].cost(c,b)
        usage={}
        if not dummy:
            for r in models:
                block=budget[r]["tokens"]
                j=4 if family!="joint" else 8
                usage[r]=dict(sequences=budget[r]["calls"]*j//8,
                    input=sum(block[:4] if family=="direct" else block[4:] if family=="binary" else block))
        bill[key]=dict(contracts=prior,readers=usage)
    reps=160 if dummy else N
    flips=512 if dummy else SIGNS
    ans=s.analyze(rows,pred,n=reps,flips=flips,seed=SEED)
    check=evaluate(rows,pred,reps,flips)
    doc=dict(part=part,plan=tag,estimate=ans,contrast=check,columns=stamps,panel=budget,
             dummy=dummy,diagnostics=diag,parameters=checksum(p),labels=labels,costs=bill)
    if not dummy:
        if part=="dev":commit(FROZEN,dict(protocol=tag,parameters=p))
        commit(destination(part),doc)
    print(part,dummy,len(pred),len(p),len(stamps),checksum(doc))
    for r in check["descriptive"]["rows"]:
        print(r["model"],r["metric"],round(100*r["value"],3),r["range"])
    for family,v in check["families"].items():
        print(family,v["positive"],len(v["rows"]))
    return doc


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("part",choices=("dev","test","mock"))
    arg=a.parse_args()
    compute("dev" if arg.part=="mock" else arg.part,arg.part=="mock")
