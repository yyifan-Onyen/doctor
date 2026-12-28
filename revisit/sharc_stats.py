"""Independent page-level statistics for released ShARC decisions.

No model or prediction depends on this file. All inputs and judgments
are counted in their original positions, except that the paired analysis
uses one observation per prefix with uniquely determined decisions.
"""
from collections import defaultdict,Counter
import argparse

import numpy as np

from . import sharc as data
from . import sharc_plan as plan
from . import sharc_surface as surface
from .seal import read,commit
from .engine import identity,checksum

LABEL=("yes","no","more","irrelevant")
PAIR=("all","change","stable","ask")
NAMES=("micro","macro",*LABEL,"ask-stop",*PAIR)


def identities(r):
    return tuple((k,x) for k,x in [("page",r.source),("tree",r.tree),("text",r.turn.rule)] if x)


def groups(rows):
    links={}
    parents=list(range(len(rows)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    for i,r in enumerate(rows):
        assert r.turn.rule.strip()
        for k in identities(r):
            a=root(links.setdefault(k,i))
            b=root(i)
            if a!=b:parents[b]=a
    idx={}
    grouped=np.array([idx.setdefault(root(i),len(idx)) for i in range(len(rows))])
    assert all(grouped[links[k]]==grouped[i] for i,r in enumerate(rows) for k in identities(r))
    return grouped


def inventory(part):
    rows=data.records(part)
    group=groups(rows)
    counts=data.counts(rows)
    by_turn=defaultdict(list)
    for r in rows:by_turn[r.turn].append(r.outcome)
    conflicts=[Counter(ys) for ys in by_turn.values() if len(set(ys))>1]
    other=() if part=="train" else ("train",) if part=="dev" else ("train","dev")
    old={k for x in other for r in data.records(x) for k in identities(r)}
    old_turns={r.turn for x in other for r in data.records(x)}
    old_ids={r.uid for x in other for r in data.records(x)}
    overlap={group[i] for i,r in enumerate(rows) if old.intersection(identities(r))}
    clean=np.array([k not in overlap for k in group],dtype=bool)
    pages=Counter(group.tolist())
    pair_index=np.asarray(data.siblings(rows)[0],dtype=int).reshape(-1,2)
    assert np.array_equal(group[pair_index[:,0]],group[pair_index[:,1]])
    stats=dict(summary=counts,inputs=data.metadata(part),conflicts=len(conflicts),
               conflicting_rows=sum(sum(c.values()) for c in conflicts),
               min_errors=sum(sum(c.values())-max(c.values()) for c in conflicts),
               uid_overlap=sum(x.uid in old_ids for x in rows),
               shared_turns=sum(x.turn in old_turns for x in rows),
               components=len(pages),largest=max(pages.values()),shared_components=len(overlap),
               disjoint_rows=int(clean.sum()),response_balance=Counter(
                   ("initial" if not r.turn.history else str(r.turn.observed()))+":"+LABEL[r.outcome] for r in rows))
    return stats,clean


def scores(rows,predictions):
    y=np.array([r.outcome for r in rows])
    g=groups(rows)
    n=int(g.max())+1
    pairs=np.asarray(data.siblings(rows)[0],dtype=int).reshape(-1,2)
    assert len(pairs)
    both=g[pairs[:,0]]
    assert np.array_equal(both,g[pairs[:,1]])
    kinds=y[pairs]
    difference=kinds[:,0]!=kinds[:,1]
    asks=(kinds==2).sum(1)==1
    ballots=[]
    for name,zz in predictions.items():
        z=np.asarray(zz)
        assert z.ndim==2 and z.shape[1]==len(rows) and np.isin(z,np.arange(4)).all()
        ballots.append(z)
    den={}
    num={}
    def count(key,idx,mask,values):
        assert key not in den and len(idx)==len(mask)
        den[key]=np.bincount(idx[mask],minlength=n)
        num[key]=np.column_stack([np.bincount(idx[mask],weights=x[mask],minlength=n) for x in values])
    correct=[v==y[None] for v in ballots]
    marg=[x.mean(0) for x in correct]
    all_rows=np.ones(len(rows),dtype=bool)
    count("micro",g,all_rows,marg)
    for i,k in enumerate(LABEL):count(k,g,y==i,marg)
    count("ask-stop",g,all_rows,[((v==2)==(y==2)[None]).mean(0) for v in ballots])
    exact=[x[:,pairs].all(2).mean(0) for x in correct]
    masks=(np.ones(len(pairs),dtype=bool),difference,~difference,asks)
    for k,m in zip(PAIR,masks,strict=True):count(k,both,m,exact)
    assert set(den)==set(num)==set(NAMES)-{"macro"}
    return num,den


def fraction(x,y):
    return np.divide(x,y,out=np.full(x.shape,np.nan,dtype=float),where=y>0)


def measures(numer,denom,w):
    t={k:fraction(w@numer[k],(w@denom[k])[:,None]) for k in numer}
    t["macro"]=np.mean([t[k] for k in LABEL],axis=0)
    return t


def holm(values):
    p=np.array(values,dtype=float)
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    o=np.argsort(p,kind="stable")
    q=np.zeros_like(p)
    q[o]=np.minimum(1,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)))
    return q.tolist()


def signflip(raw,m,seed):
    """Two-sided randomization, exact when nonzero clusters number at most 16."""
    x=np.array(raw,dtype=float)
    nz=x[abs(x)>1.e-12]
    obs=abs(x.sum())-1.e-9
    if len(nz)==0:return 1.,0,1
    if len(nz)<=16:
        z=np.arange(1<<len(nz),dtype=np.int64)[:,None]
        signs=(z>>np.arange(len(nz)))%2*2.-1
        return float((abs(signs@nz)>=obs).mean()),len(nz),len(signs)
    rng=np.random.default_rng(seed)
    ge=0
    for j in range(0,m,1000):
        signs=2.*rng.integers(0,2,(min(1000,m-j),len(nz)))-1
        ge+=int(np.sum(abs(signs@nz)>=obs))
    return (ge+1)/(m+1),len(nz),m


def bounds(x):
    arr=np.atleast_1d(x)
    finite=arr[np.isfinite(arr)]
    if len(finite)==0:return dict(n=0,interval=None)
    return dict(n=len(finite),interval=np.quantile(finite,[.025,.975]).tolist())


def analyze(rows,predictions,tests=(),n=plan.BOOT,flips=plan.SIGNS,seed=plan.SEED):
    assert len(set(tests))==len(tests)
    labels=list(predictions)
    num,den=scores(rows,predictions)
    g=len(den["micro"])
    means=measures(num,den,np.ones((1,g)))
    rng=np.random.default_rng(seed)
    boot=measures(num,den,rng.multinomial(g,np.full(g,1/g),size=n))
    stats={}
    for j,name in enumerate(labels):
        indiv=[data.metrics(rows,u) for u in predictions[name]]
        def gold(run):
            return [run["micro"],run["macro"],*run["recall"],run["ask_vs_stop"],
                      *(run["pairs"][k]["accuracy"] for k in PAIR)]
        ref=np.array([gold(r) for r in indiv],dtype=float)
        values={}
        for i,k in enumerate(NAMES):
            z=means[k][0,j]
            np.testing.assert_allclose([z],[ref[:,i].mean()],rtol=1.e-11,equal_nan=True)
            values[k]=dict(value=float(z) if np.isfinite(z) else None,
                            **bounds(boot[k][:,j]))
        stats[name]=dict(sizes=len(indiv),seeds=indiv,results=values)
    tests_out=[]
    for i,(a,b) in enumerate(tests):
        ia,ib=labels.index(a),labels.index(b)
        k=plan.ENDPOINT
        keep=den[k]>0
        diff=(num[k][:,ia]-num[k][:,ib])[keep]
        counts=den[k][keep]
        p,nz,reps=signflip(diff,flips,seed+i+1)
        constant=len(diff)<2 or float(np.ptp(diff/counts))<1.e-10
        delta={}
        for key in NAMES:
            val=means[key][0,ia]-means[key][0,ib]
            delta[key]=dict(value=float(val) if np.isfinite(val) else None,
                            **bounds(boot[key][:,ia]-boot[key][:,ib]))
        tests_out.append(dict(a=a,b=b,delta=delta,clusters=len(diff),nonzero=nz,flips=reps,
                              constant=constant,p_raw=p,p=1. if constant else p))
    for rec,q in zip(tests_out,holm([s["p"] for s in tests_out]),strict=True):
        rec["adjusted"]=q
        score=rec["delta"][plan.ENDPOINT]["value"]
        rec["improved"]=q<.05 and score is not None and score>0 and not rec["constant"]
    summary={k:dict(n=int(v.sum()),groups=int((v>0).sum()),peak=int(v.max()),
             effective=float(v.sum()**2/(v@v)) if v.sum() else 0.) for k,v in den.items()}
    return dict(groups=g,methods=stats,contrasts=tests_out,summary=summary,seed=seed,
                bootstrap=n,flips=flips,replicated=bool(tests_out) and len(tests_out)==6
                and all(z["improved"] for z in tests_out))


def shallow(part,keep=None):
    assert part in ("dev","test")
    preds={}
    for mode in surface.MODES:
        spec=read(surface.ROOT/part/f"{mode}.json")
        assert spec["code"]==surface.version(mode) and spec["model"]==checksum(surface.load(mode))
        assert spec["meta"]==data.metadata(part)
        p=np.array(spec["prob"])
        pred=p.argmax(1)[None]
        assert data.metrics(data.records(part),pred[0])==spec["summary"]
        preds[mode]=pred if keep is None else pred[:,keep]
    return preds


def tests():
    np.testing.assert_allclose(holm([.01,.04,.03,.90,.005]),[.04,.09,.09,.9,.025])
    assert signflip([1,1,1,0,1],999,1)==(.125,4,16)
    assert signflip([1,-1,0,0],999,1)==(1.,2,4)
    assert signflip([0,0,0,0],999,1)==(1.,0,1)
    assert signflip([1]*17,999,1)==(.001,17,999)
    rows=data.records("dev")
    g=groups(rows)
    assert len(set(g))==24
    linked=(rows[0],data.replace(rows[1],source=rows[0].source),
            data.replace(rows[2],source="another",tree=rows[1].tree))
    assert len(set(groups(linked)))==1
    y=np.array([r.outcome for r in rows])
    pred={"ideal":y[None],"none":(y[None]+1)%4,
          "disagree":np.stack([y,(y+1)%4,(y+2)%4])}
    test=analyze(rows,pred,[("ideal","none"),("disagree","none")],n=1024)
    assert all(x["constant"] and x["p"]==1 for x in test["contrasts"])
    for measure,stat in test["methods"]["disagree"]["results"].items():
        if measure=="ask-stop":
            # A negative answer and a positive answer both stop the interview.
            z=pred["disagree"]
            binary=np.array([np.equal(s==2,y==2).mean() for s in z])
            np.testing.assert_allclose(stat["value"],binary.mean())
            assert stat["interval"][0] < stat["value"] < stat["interval"][1]
            continue
        np.testing.assert_allclose(stat["value"],1/3)
        np.testing.assert_allclose(stat["interval"],[1/3,1/3])
    print("Exact and Monte Carlo tests, component linking and proportions passed")


def pilot(part):
    design=plan.check()
    rows=data.records(part)
    stats,clean=inventory(part)
    report=analyze(rows,shallow(part))
    print("Features",stats["components"],stats["conflicts"],stats["disjoint_rows"])
    print("Size",report["summary"])
    for m,info in report["methods"].items():
        print(m,*[tuple(round(x*100,2) for x in (z["value"],*z["interval"])) for k in
                     ("micro","macro","all","ask") if (z:=info["results"][k])["value"] is not None])
    rec=dict(plan=design,corpus=stats,output=report,code=identity(__file__),partition=checksum(clean.tolist()))
    commit(data.ROOT/"surface"/part/f"{checksum(rec)}.json",rec)
    print(checksum(rec))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("mode",choices=("check","dev","test"))
    args=a.parse_args()
    if args.mode=="check":tests()
    else:pilot(args.mode)
