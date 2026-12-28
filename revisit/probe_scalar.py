"""Small readout controls using the same 320 paid actions.

The first linear model gets just indicators of language cues, the second
also gets the two margin differences, and the third has just those two
margin differences. They have the same expansion, tilt and penalty as
the residual readout. There is no lookup of neighboring test examples.
"""
import argparse
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize

from . import probe_models as pm
from .engine import identity, checksum
from .seal import commit,read

f,st=pm.f,pm.st
ROOT=st.ROOT/"scalar"
OPTIONS=("cues","scalars","cues-scalars","cues-bounded","cues-first")
FIT="fit"


@lru_cache(maxsize=12)
def scores(b,part):
    tick=None
    channels={}
    lengths={}
    for name in pm.DIRECT:
        _,p,l,inv,_=st.collect(b,part,name)
        if tick is not None:
            assert np.array_equal(tick,inv)
        tick=inv
        channels[name]=p.astype(float)
        lengths[name]=l
    return channels,lengths,tick


def matrix(b,part,kind):
    assert kind in OPTIONS
    pieces=[]
    if kind.startswith("cues"):
        pieces.append(pm.cues(part))
    if kind!="cues":
        data,_,_=scores(b,part)
        q=np.column_stack([f.margins(data[k]) for k in pm.DIRECT])
        if kind.endswith("first"):
            q=np.column_stack([data[k][:,0] for k in pm.DIRECT])
        if kind.endswith("bounded"):
            q=np.tanh(.5*q)
        else:
            q/=4.
        pieces.append(q/np.sqrt(q.shape[1]))
    return np.concatenate(pieces,axis=1)


def stamp(b):
    ref=pm.stamp(b,"structured")
    return dict(source=ref,code=identity(__file__),domains=OPTIONS)


def path(b):
    return ROOT/f"{b}.json"


def fit(b):
    recipe=pm.BOTH
    idx,y,ledger=f.fitting((FIT,),True)
    assert len(ledger)==320
    weights={}
    details={}
    for name in OPTIONS:
        x=matrix(b,FIT,name)[idx]*y[:,None]
        init=np.zeros(x.shape[1])
        zero=np.zeros(len(y))
        best=minimize(f.criterion,init,args=(x,zero,recipe.tilt,recipe.penalty),
                      method="L-BFGS-B",jac=True,options=dict(maxiter=512,ftol=1.e-14,gtol=1.e-9))
        error=float(np.max(abs(best.jac)))
        assert np.isfinite(best.x).all() and best.success and error<1.e-5
        weights[name]=best.x.tolist()
        details[name]=dict(n=len(y),err=error,steps=int(best.nit),loss=float(best.fun))
    pack=dict(stamp=stamp(b),ledger=checksum(ledger),params=weights,details=details)
    commit(path(b),pack)


@lru_cache(maxsize=2)
def verify(b):
    report=read(path(b))
    assert checksum(report["stamp"])==checksum(stamp(b))
    assert report["ledger"]==pm.Model.load(b,"structured").details["ledger"]
    assert set(report["params"])==set(OPTIONS)
    return report


def decisions(b,part):
    params=verify(b)["params"]
    results={}
    channel,cost,inv=scores(b,part)
    for name in OPTIONS:
        x=matrix(b,part,name)
        w=np.array(params[name])
        results[name]=(x@w)[inv]
    for key,z in channel.items():
        results[key+"-right"]=z[inv,0]
        results[key+"-left"]=-z[inv,1]
        results[key+"-raw"]=f.margins(z)[inv]
    results["vocabulary"]=sum(results[k+"-raw"] for k in pm.DIRECT)/2
    results["vocabulary-right"]=sum(results[k+"-right"] for k in pm.DIRECT)/2
    return results


def check(b):
    rep=verify(b)
    for part in ("dev","screen"):
        if not (st.directory(b,part,"verify")/"log.json").exists():
            continue
        z=decisions(b,part)
        print("model",b,part,len(z),checksum(rep))
        for k,p in z.items():
            assert np.array_equal(p.reshape(-1,4)[:,:2],p.reshape(-1,4)[:,2:])
            r=f.assess(part,p)
            print(b,part,k,round(r["joint"]*100,3),round(r["hit"]*100,3),
                  round(r["unsupported"]*100,3),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("fit","check"))
    ap.add_argument("size",choices=(4,8),type=int)
    args=ap.parse_args()
    if args.action=="fit": fit(args.size)
    check(args.size)
