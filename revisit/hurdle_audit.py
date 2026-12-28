"""Rebuild single-turn terminal forecasts from the archived 24-token scores.

Pilot uses the single existing 8B seed after the design was fixed. Full
audit enumerates raw, conditional and combined decisions against the
public records a second time. This does not release any utterances.
"""
import argparse
import numpy as np

from drsi import sharc_eval as ev
from . import hurdle as h, hurdle_plan as plan, hurdle_score as job
from . import page_audit as ref, sharc as d
from .engine import identity,checksum
from .seal import commit,read
from pathlib import Path


def normalize(p):
    assert np.all(p>0)
    return p/p.sum(-1,keepdims=True)


def exponentiate(scores):
    z=scores-scores.max(-1,keepdims=True)
    return normalize(np.exp(z))


def recover(scores,a,b,mode,has_second,right):
    L=scores[a]
    U=exponentiate(L[:,:4])
    V=U.copy()
    if mode=="direct":
        V=exponentiate(scores[b,:4])
    elif mode=="separate":
        V[has_second]=exponentiate(L[has_second,4:8])
    else:
        assert mode=="coupled"
        w=exponentiate(L)
        T=w[:,8:].reshape(-1,4,4)
        U[has_second]=normalize(w[:,:4]+T.sum(2))[has_second]
        V[has_second]=normalize(w[:,4:8]+T.sum(1))[has_second]
    cells=np.maximum(U[:,:,None]*V[:,None,:],1.e-7)
    p=normalize(np.where(right[:,None],cells.sum(1),cells.sum(2)))
    return p


def ballots(part,b,trials):
    turns=d.public(part)
    active=np.array([bool(t.scenario.strip() or t.history) for t in turns])
    actual=np.array([False if not t.history else t.history[-1][-1]=="No"for t in turns])
    valid=np.column_stack((active,active,np.ones(len(active),bool),~active))
    readers=[]
    evidence=[]
    for mode in ("direct","separate","coupled"):
        _,indices,_=ev.inputs(part,mode,"ordinary")
        a=np.array([i[0][0] for i in indices])
        b2=np.array([i[-1][0] for i in indices])
        has_second=np.array([len(i)==2 for i in indices])
        for t in trials:
            raw,_,tag=ev.columns(b,part,mode,t,"ordinary")
            readers.append(recover(raw,a,b2,mode,has_second,actual))
            evidence.append(tag)
    p=np.asarray(readers)
    clean=np.where(valid[None,:,:],p,0.)
    p=clean/clean.sum(2,keepdims=True)
    flat=np.prod(p,axis=0)**(1./len(p))
    flat/=flat.sum(1,keepdims=True)
    other=flat.copy()
    z=p[:,active]
    stop=np.prod(z[:,:,0]+z[:,:,1],axis=0)**(1./len(p))
    ask=flat[active,2]*(np.prod(z,axis=0)**(1./len(p))).sum(1)
    # Rescale final-mass columns of the fine pool, keeping their ratio.
    other[active,2]=ask/(ask+stop)
    other[active,:2]=normalize(flat[active,:2])*(stop/(ask+stop))[:,None]
    foils=dict(flat=flat,nested=other,arithmetic=p.mean(0))
    control,price=h.pool(np.log(np.swapaxes(np.asarray(readers),0,1)),active)
    for key,r in foils.items():
        np.testing.assert_allclose(r,control[key],rtol=1.e-9,atol=1.e-11)
    assert len(evidence)==len(set(evidence))
    return foils,price,evidence


def check(part,pilot=False):
    if pilot:
        assert part=="dev"
        tag=plan.verify()
        sizes=(8,)
        trials=(27,)
    else:
        tag=plan.gate() if part=="test" else plan.pinned()
        sizes=d.SIZES
        trials=d.TRIALS
    truth,sets=ref.archive(part)
    rows=d.records(part)
    y=np.array([r.outcome for r in rows])
    items={}
    sources={}
    for b in sizes:
        p,price,inputs=ballots(part,b,trials)
        sources[str(b)]=inputs
        items.update({f"{b}/"+k:v for k,v in p.items()})
        gap=p["flat"][:,2]-p["nested"][:,2]
        mask=p["flat"].argmax(1)!=p["nested"].argmax(1)
        v=mask.sum()
        fix=int(sum(mask & (p["nested"].argmax(1)==y)))
        cost=int(sum(mask & (p["flat"].argmax(1)==y)))
        print(b,"drop",round(float(gap.mean()),6),"upper",round(float(np.mean(np.tanh(price/4))),6),
              "changes gain cost other",v,fix,cost,v-fix-cost)
    if not pilot:
        orig=read(job.path(part))
        assert not orig["dummy"] and orig["split"]==part
        banks,panel,_,resp=job.archive.data(part)
        assert orig["columns"]==resp
        fit=read(job.MODEL)["weights"]
        par=read(job.archive.FROZEN)["parameters"]
        fold=h.cv.folds(rows) if part=="dev" else None
        support=banks[8].support
        signals={k:job.probes.signals(z,support)[0]for k,z in panel.items()}
        penalties={b:job.experts(b,part,banks[b],False)[0]for b in sizes}
        penalties={b:h.pool(v,support[:,0])[1]for b,v in penalties.items()}
        for name in h.PANELS:
            # Reuse feature construction and weights. Apply them independently per fold.
            key=name+"/with-joint"
            cfg=job.old.settings()[key]
            columns,x=job.old.design(cfg,banks,signals)
            level,_,people,_=cfg
            assert np.array_equal(support,banks[level].support)
            for option in ("original","restricted","separate","price"):
                w=par[key] if option=="original" else fit[name][option]
                scores=np.zeros((len(rows),4))
                if option in ("separate","price"):
                    block=h.design(banks[level],signals,people,penalties[level] if option=="price" else None)
                    assert block.names==w["names"]
                else:assert columns==w["names"]
                for f in range(h.cv.N if part=="dev" else 1):
                    coeff=np.asarray(w["split"][f] if part=="dev" else w["full"])
                    idx=np.flatnonzero(fold==f) if fold is not None else np.arange(len(rows))
                    if coeff.ndim==1:
                        out=np.exp(x[idx]@coeff)*support[idx]
                        scores[idx]=out/out.sum(1,keepdims=True)
                    else:
                        z=(block.array[idx]*coeff[None]).sum(2)
                        presence,need,polarity=(1./(1.+np.exp(-z))).T
                        on=support[idx,0]
                        scores[idx]=np.where(on[:,None],np.column_stack((polarity*(1.-need),
                            (1.-polarity)*(1.-need),need,need*0)),np.column_stack((need*0,need*0,1.-presence,presence)))
                items[name+"/"+option]=scores
            items[name+"/bridge"]=(items[name+"/restricted"]+items[name+"/price"])/2.
        assert len(items)==len(orig["predictions"])==21
    audit={}
    for label,p in items.items():
        choices=np.argmax(p,axis=1)
        response={r.uid:ref.TAGS[i]for r,i in zip(rows,choices,strict=True)}
        obs,metrics=ref.rates(truth,sets,response)
        prob=np.where(y==2,p[:,2],1.-p[:,2])
        metrics["need-nll"]=-np.log(np.maximum(prob,1.e-9)).mean()
        metrics["need-brier"]=np.mean((prob-1.)**2)
        metrics["nll"]=-np.log(np.maximum(p[np.arange(len(rows)),y],1.e-9)).mean()
        scalar={k:None if v is None else float(v) for k,v in metrics.items()}
        mark=checksum(choices[None,:].tolist())
        if not pilot:
            reference=orig["scores"]["stats"][label]
            assert obs["confusion"]==reference["confusion"]
            assert set(scalar)==set(reference["scores"])
            assert mark==orig["scores"]["decisions"][label],label
            for k,v in scalar.items():
                z=reference["scores"][k]["value"]
                if v is None:assert z is None
                else:np.testing.assert_allclose(v,z,rtol=1.e-9,atol=1.e-10)
        print(label,*[round(scalar[k],6) for k in ("micro","macro","need-nll","ask-stop")])
        audit[label]=dict(metrics=scalar,digest=mark)
    rec=dict(pilot=pilot,split=part,decisions=audit,plan=tag,readers=sources,
             check=identity(Path(__file__)))
    commit(job.ROOT/("pilot" if pilot else part)/("recount-"+checksum(rec)+".json"),rec)
    print("Checked",len(items),checksum(rec))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scope",choices=("pilot","dev","test"))
    a=p.parse_args()
    check("dev" if a.scope=="pilot" else a.scope,a.scope=="pilot")
