"""Diagnostics for the consequence of pooling answers before deciding to ask."""
import argparse
from collections import Counter
from itertools import product

import numpy as np
from drsi import sharc_eval as ev
from . import hurdle as h, possible as probes, possible_fit as old, possible_score as archive
from . import sharc as d, sharc_stats as stats, sharc_tables as table, sharc_results as core
from .engine import checksum
from .seal import commit,read

ROOT=d.ROOT/"group-pooling"
MODEL=ROOT/"development.json"
SEED=481079
BOOT=20_000
SIGNS=99_999
FIXED=tuple((f"{b}/nested",f"{b}/flat","need-nll") for b in d.SIZES)
FITS=tuple((p+"/"+left,p+"/"+right,"micro") for p,(left,right) in product(
    h.PANELS,(("bridge","original"),("bridge","restricted"),("separate","restricted"),("price","separate"))))
FOCUS=("8/bridge","large/bridge")
RECORD=dict(micro=.779,macro=.812)


def path(part):
    return ROOT/("results-"+part+".json")


def experts(b,part,bank,dummy):
    ids=[]
    queries=[]
    probs=[]
    turns=d.public(part)
    rng=np.random.default_rng(SEED+b)
    ix=table.branch_indices(turns)
    for arm,head in h.ARM_HEAD.items():
        _,slots,_=ev.inputs(part,arm,"ordinary")
        draws=[]
        for t in d.TRIALS:
            index=core.index(b,arm,t,"ordinary")
            if dummy:
                n=max(z[0] for s in slots for z in s)+1
                scores=rng.normal(size=(n,24))
            else:
                scores,_,stamp=ev.columns(b,part,arm,t,"ordinary")
                assert stamp==bank.receipts[index]
            values=table.parts(arm,scores,slots)[head]
            lp=table.own(np.log(values),ix)
            np.testing.assert_allclose(np.exp(lp).sum(1),1.,atol=1.e-12)
            draws.append(np.exp(lp))
            probs.append(lp)
            ids.append(index)
            queries.append(bank.effort[index])
        if not dummy:
            z=np.log(np.mean(draws,axis=0))
            np.testing.assert_allclose(z-z.mean(1)[:,None],bank.features[head]["factual"],atol=1.e-10)
    assert len(ids)==len(set(ids))==9
    bill={k:sum(s[k]for s in queries) for k in ("sequences","input","seconds")}
    return np.stack(probs,axis=1),dict(inputs=ids,effort=bill)


def group(observations,index):
    return np.bincount(index,weights=observations)


def evaluate(rows,post,shadow,boot,flips):
    """One paired resample per source draw across every system and score."""
    y=np.array([r.outcome for r in rows])
    pages=stats.groups(rows)
    keys=list(post)
    pred={k:v.argmax(1)[None] for k,v in post.items()}
    assert len(keys)==2*len(h.FIXED)+3*len(h.METHODS)
    num,den=stats.scores(rows,pred)
    for kind in ("need-nll","nll","need-brier"):
        def data(p):
            assert np.isfinite(p).all() and p.min()>=0.
            np.testing.assert_allclose(p.sum(1),1.,atol=1.e-11)
            if kind=="nll":
                return -np.log(np.maximum(h.SMALL,p[np.arange(len(y)),y]))
            truth=(y==2).astype(float)
            q=p[:,2]
            if kind=="need-brier":return (truth-q)**2
            return -np.log(np.maximum(h.SMALL,np.where(truth,q,1.-q)))
        num[kind]=np.column_stack([group(data(post[key]),pages) for key in keys])
        den[kind]=den["micro"]
    g=len(den["micro"])
    samples=np.random.default_rng(SEED).multinomial(g,np.full(g,1./g),size=boot)
    m=stats.measures(num,den,np.ones((1,g)))
    vals=stats.measures(num,den,samples)
    output={}
    for i,key in enumerate(keys):
        conf=np.bincount(4*y+pred[key][0],minlength=16).reshape(4,4)
        result=d.metrics(rows,pred[key][0])
        for k in ("micro","macro"):
            np.testing.assert_allclose(result[k],m[k][0,i],atol=1.e-12)
        info={}
        for k,score in m.items():
            point=float(score[0,i])
            info[k]=dict(value=point if np.isfinite(point) else None,**stats.bounds(vals[k][:,i]))
        output[key]=dict(confusion=conf.tolist(),scores=info)
    shift={}
    for b,z in shadow.items():
        name=lambda x:f"{b}/{x}"
        f=post[name("flat")]
        n=post[name("nested")]
        left=f.argmax(1)
        right=n.argmax(1)
        diff=left!=right
        swaps=diff&(left!=2)
        # Allow numerical ties only. Any non-tie reversal invalidates the implementation.
        if swaps.any():
            a=f[swaps]
            assert (np.ptp(np.sort(a,1)[:,-2:],axis=1)<1.e-10).all()
        price=f[:,2]-n[:,2]
        limit=np.tanh(z/4.)
        assert np.all(price>=-1.e-10) and np.all(price-limit<=1.e-10)
        hits=Counter()
        for i in np.flatnonzero(diff):
            flag="gain" if right[i]==y[i] else "loss" if left[i]==y[i] else "tie"
            hits[flag]+=1
        assert sum(hits.values())==diff.sum()
        tr=group(price,pages)
        shift[str(b)]=dict(changed=int(diff.sum()),numeric=int(swaps.sum()),outcomes=dict(hits),
            mean=float(price.mean()),p95=float(np.quantile(price,.95)),max=float(price.max()),
            upper=float(limit.mean()),d=float(z.mean()),range=stats.bounds((samples@tr)/(samples@den["micro"])))
    families={}
    for j,(label,checks) in enumerate((("fixed",FIXED),("trained",FITS))):
        signs=[]
        changes=[]
        for i,(a,b,k) in enumerate(checks):
            ia,ib=keys.index(a),keys.index(b)
            sense=-1. if k=="need-nll" else 1.
            raw=sense*(num[k][:,ia]-num[k][:,ib])
            assert np.array_equal(den[k],den["micro"])
            obs=float(raw.sum()/len(rows))
            np.testing.assert_allclose(obs,sense*(m[k][0,ia]-m[k][0,ib]),atol=1.e-12)
            signs.append(sense*(vals[k][:,ia]-vals[k][:,ib])-obs)
            p,nz,reps=stats.signflip(raw,flips,SEED+1+100*j+i)
            # Worst and best differences over deletion of one full source.
            leave=(raw.sum()-raw)/(len(rows)-den[k])
            changes.append(dict(a=a,b=b,metric=k,delta=obs,p=p,nonzero=nz,flips=reps,
                                leave=[float(leave.min()),float(leave.max())]))
        sd,cut,n=archive.simultaneous(signs)
        for z,q,sigma in zip(changes,stats.holm([r["p"]for r in changes]),sd,strict=True):
            radius=float(cut*sigma)
            ci=[z["delta"]-radius,z["delta"]+radius] if sigma>1.e-10 else None
            z.update(interval=ci,adjusted=q,passed=bool(ci and ci[0]>0 and q<.05))
        families[label]=dict(rows=changes,multiplier=cut,draws=n)
    comp=[]
    residual=[]
    for key,k in product(FOCUS,RECORD):
        i=keys.index(key)
        obs=float(m[k][0,i])
        comp.append(dict(key=key,metric=k,ours=obs,reported=RECORD[k],difference=obs-RECORD[k]))
        residual.append(vals[k][:,i]-obs)
    sd,cut,n=archive.simultaneous(residual)
    for z,sigma in zip(comp,sd,strict=True):
        z["interval"]=[z["ours"]-float(cut*sigma),z["ours"]+float(cut*sigma)] if sigma>1.e-10 else None
    return dict(stats=output,shift=shift,rows=len(rows),pages=g,unsupported=int(sum(
            not h.view.informative(r.turn) and r.outcome<2 or h.view.informative(r.turn) and r.outcome==3
            for r in rows)),families=families,history=dict(rows=comp,draws=n,multiplier=cut),
            decisions={k:checksum(x.tolist())for k,x in pred.items()})


def experiment(part,dummy=False):
    from . import hurdle_plan as plan
    assert __debug__ and part in ("dev","test") and (not dummy or part=="dev")
    if dummy:tag="simulation"
    elif part=="dev":
        plan.before()
        tag=plan.verify()
        plan.old.pinned()
    else:
        tag=plan.gate()
    banks,panel,budget,columns=archive.data(part,dummy)
    turns=d.public(part)
    support,_=h.view.prior(turns)
    active=support[:,0]
    if not dummy:
        previous=read(archive.destination(part))
        assert previous["columns"]==columns and previous["panel"]==budget
        parameters=read(archive.FROZEN)["parameters"]
        assert checksum(parameters)==previous["parameters"]
    else:
        _,parameters,_=old.run(part,d.records(part),panel,banks)
    if part=="dev":
        rows=d.records(part)
        supervision=np.array([r.outcome for r in rows]),h.cv.folds(rows)
        trained={}
    else:
        supervision=None
        trained=read(MODEL)["weights"]
    signals={r:probes.signals(z,support)[0]for r,z in panel.items()}
    shadow={}
    cost={}
    post={}
    for b,bank in banks.items():
        logits,charge=experts(b,part,bank,dummy)
        results,shadow[b]=h.pool(logits,active)
        post.update({f"{b}/"+k:v for k,v in results.items()})
        cost[f"fixed-{b}"]=charge
    for label in h.PANELS:
        key=label+"/with-joint"
        preds,settings=h.assess(label,banks,signals,shadow,parameters[key],trained.get(label),supervision)
        if supervision is not None:trained[label]=settings
        else:assert trained[label]==settings
        assert tuple(preds)==h.METHODS
        post.update({label+"/"+k:v for k,v in preds.items()})
        if not dummy:
            assert previous["labels"][key+"/supported"]==checksum(preds["original"].argmax(1)[None].tolist())
            cost[label]=previous["costs"][key]
    # Separate prediction receipts from summary statistics.
    hashes={k:checksum(x.tolist())for k,x in post.items()}
    report=evaluate(d.records(part),post,shadow,160 if dummy else BOOT,600 if dummy else SIGNS)
    doc=dict(plan=tag,dummy=dummy,split=part,columns=columns,panel=budget,scores=report,
             predictions=hashes,fit=checksum(trained),costs=cost)
    if not dummy:
        if part=="dev":commit(MODEL,dict(plan=tag,weights=trained))
        commit(path(part),doc)
    print(part,checksum(doc),len(post),len(columns),report["unsupported"])
    print("Changed",[(k,v["changed"],v["outcomes"])for k,v in report["shift"].items()])
    for z in report["history"]["rows"]:
        print(z["key"],z["metric"],round(z["ours"],5),z["interval"])
    return doc


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("mock","dev","test"))
    args=p.parse_args()
    experiment("dev" if args.part=="mock" else args.part,args.part=="mock")
