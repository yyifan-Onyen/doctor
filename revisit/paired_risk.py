"""Learning to read two wordings using only final-action rewards.

D is the mean reward-aligned prediction direction, M the contrast between
wordings. A failed set entails D w <= |M w|. The score at inference time
remains a linear function of the checks on one visible interview.
"""

import argparse
from collections import defaultdict
from statistics import mean

import numpy as np
from scipy.optimize import minimize

from . import aggregate
from .engine import RUN, cached, checksum, identity
from .infer import key
from .measure import inference, summarize
from .seal import commit, finished, read
from .search import SEEDS

ROOT=RUN/"paired-risk"
FEATURES=("neural","hybrid","legend","legend-minimal","symbolic")
MODES=("unit","global","global-null","local","local-null")
REGULARIZER=1.e-3
SMOOTH=1.e-6


def matrices(x, perm):
    """Only permute second wordings. Preserve both marginals exactly."""
    assert np.array_equal(np.sort(perm),np.arange(len(x))) and x.shape[1]==2
    a,b=x[:,0],x[perm,1]
    return (a+b)/2.,(a-b)/2.


def criterion(w,D,M,kind,reg=REGULARIZER):
    r=D@w-1.
    s=M@w
    n=len(r)
    if kind=="unit":
        # Half the pointwise empirical quadratic upper bound.
        val=.5*(r@r+s@s)/n
        grad=(D.T@r+M.T@s)/n
    elif kind=="global":
        # Minkowski once, applied across matched sources.
        a=np.sqrt(r@r/n+SMOOTH)
        b=np.sqrt(s@s/n+SMOOTH)
        val=.5*(a+b)**2
        grad=(a+b)*(D.T@r/a+M.T@s/b)/n
    else:
        assert kind=="local"
        # Smooth the two absolute values within each source.
        a=np.sqrt(r*r+SMOOTH)
        b=np.sqrt(s*s+SMOOTH)
        val=.5*((a+b)@(a+b))/n
        grad=(D.T@((a+b)*r/a)+M.T@((a+b)*s/b))/n
    return val+reg*.5*(w@w),grad+reg*w


def verify(x, perm):
    rng=np.random.default_rng(34279)
    plain,swap=matrices(x,np.arange(len(x))),matrices(x,perm)
    A,B=plain
    C,D=swap
    assert np.max(np.abs(A.mean(0)-C.mean(0)))<1.e-10
    assert np.max(np.abs(A.T@A+B.T@B-C.T@C-D.T@D))<1.e-9
    for w in [np.zeros(x.shape[2]),rng.normal(size=x.shape[2]),rng.uniform(size=x.shape[2])]:
        v0,g0=criterion(w,*plain,"unit")
        v1,g1=criterion(w,*swap,"unit")
        assert abs(v0-v1)<1.e-10 and np.max(np.abs(g0-g1))<1.e-10
        for kind in ("unit","global","local"):
            v,g=criterion(w,*plain,kind)
            u=rng.normal(size=len(w))
            u/=np.linalg.norm(u)
            delta=1.e-6
            p=criterion(w+delta*u,*plain,kind)[0]
            m=criterion(w-delta*u,*plain,kind)[0]
            assert abs((p-m)/(2*delta)-g@u)<2.e-6
        check(w,*plain)
        check(w,*swap)


def check(w,D,M):
    v,q=D@w,M@w
    fail=np.mean(v<=np.abs(q))
    local=2*criterion(w,D,M,"local",0.)[0]
    total=2*criterion(w,D,M,"global",0.)[0]
    unit=2*criterion(w,D,M,"unit",0.)[0]
    bound=np.mean((np.abs(1-v)+np.abs(q))**2)
    assert abs(bound-np.maximum((1-v+q)**2,(1-v-q)**2).mean())<1.e-9
    assert fail<=bound+1.e-12 and unit<=bound+1.e-12
    assert bound<=local+1.e-12 and local<=total+1.e-12
    return dict(nonpositive=fail, mean_square=unit, envelope=bound, local=local, pooled=total)


def optimize(D,M,method):
    choice=method.partition("-")[0]
    res=minimize(criterion,np.zeros(D.shape[1]),args=(D,M,choice),method="L-BFGS-B",jac=True,
                 bounds=[(0,None)]*D.shape[1],
                 options=dict(gtol=1.e-8,ftol=1.e-14,maxiter=2000,maxls=80))
    kkt=np.abs(np.where(res.x>1.e-8,res.jac,np.minimum(res.jac,0.))).max()
    assert res.success and kkt<2.e-5 and np.isfinite(res.x).all(),(res.message,kkt)
    return dict(weights=res.x.tolist(), kkt=kkt, value=res.fun, steps=res.nit)


def permutation(n,trial):
    random=np.random.default_rng(key("paired-risk",trial))
    p=np.arange(n)
    while (p==np.arange(n)).any():
        p=random.permutation(n)
    return p


def fit(b,branch):
    task=aggregate.build(b,"fit",branch)
    ledger=[]
    z=task.examples(ledger)
    u=z.reshape(len(z)//4,2,2,z.shape[-1])
    assert np.array_equal(u[:,0],u[:,1])
    assert sum(x["n"] for x in ledger)==1280
    models={}
    for trial in SEEDS:
        rng=np.random.default_rng(key("aggregate",trial))
        idx=np.sort(rng.choice(len(u),size=256,replace=False))
        x=u[idx,0]
        p=permutation(len(x),trial)
        verify(x,p)
        true=matrices(x,np.arange(len(x)))
        placebo=matrices(x,p)
        cols={}
        for mode in MODES:
            arg=placebo if mode.endswith("null") else true
            model=optimize(*arg,mode)
            w=np.array(model["weights"])
            cols[mode]=dict(**model,paired=check(w,*true),unpaired=check(w,*placebo))
        models[str(trial)]=dict(subset=idx.tolist(),partners=p.tolist(),results=cols)
    d=dict(spec=spec(),size=b,branch=branch,log=ledger,examples=checksum(z.tolist()),fits=models)
    commit(ROOT/"fit"/f"{b}-{branch}.json",d)
    print("fit",b,branch,"residual",max(c["kkt"] for m in models.values() for c in m["results"].values()))


def spec():
    return dict(code=identity(__file__),aggregate=identity(aggregate.__file__),seeds=list(SEEDS), arms=list(FEATURES),
                methods=list(MODES),regularization=REGULARIZER,smoothing=SMOOTH,
                feedback=1280, sizes=[4,8], split="fit",interviews=4,unit="source")


def load_models(b,branch):
    d=read(ROOT/"fit"/f"{b}-{branch}.json")
    assert d["spec"]==spec() and d["size"]==b and d["branch"]==branch
    return d["fits"]


def evaluate(b,part,branch):
    data=aggregate.build(b,part,branch)
    post=cached(b,part,"end")
    weights=load_models(b,branch)
    entries={}
    lookup=defaultdict(dict)
    for trial,fit_result in weights.items():
        for method,w in fit_result["results"].items():
            decisions=data.predict(w)
            digest=checksum(decisions)
            lookup[method][trial]=digest
            if digest not in entries:
                result=summarize(data.rows,decisions,post)
                assert result["means"]["flips_item"]==1.
                entries[digest]=result
    def groups(method,trial,k):
        return [r[k] for r in entries[lookup[method][str(trial)]]["groups"]]
    scores={}
    contrasts={}
    for method in MODES:
        def matrix(k):
            return np.array([groups(method,s,k) for s in SEEDS],float)
        scores[method]={k:matrix(k).mean() for k in ("joint","full","target","unsupported","post_unsupported")}
        if method.endswith("null") or method=="unit":
            continue
        for baseline in (method+"-null","unit"):
            t={}
            for k in ("joint","target","unsupported","full"):
                contrast=matrix(k)-np.asarray([groups(baseline,s,k) for s in SEEDS])
                t[k]=inference(contrast.mean(0))|dict(seeds=contrast.mean(1).tolist())
            contrasts[method+"-"+baseline]=t
    print(part,b,branch,*[round(scores[m]["joint"]*100,2) for m in MODES],flush=True)
    commit(ROOT/part/f"{b}-{branch}.json",dict(keys=dict(lookup),outcomes=entries,scores=scores,effects=contrasts))


def run(part,sizes):
    if part=="fit":
        if not (ROOT/"design.json").exists():
            assert not (RUN/"analysis"/"test").exists()
        commit(ROOT/"design.json",spec())
        print("design",checksum(spec()))
    assert spec()==read(ROOT/"design.json")
    for b in sizes:
        if part=="test":
            assert finished(b)
        for name in FEATURES:
            if part=="fit":
                fit(b,name)
            else:
                evaluate(b,part,name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("fit","dev","test"))
    p.add_argument("sizes",nargs="*",type=int)
    a=p.parse_args()
    run(a.part,a.sizes or (4,8))

