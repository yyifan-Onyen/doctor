"""Read the two immutable replay grids and pair every contrast by source."""
import argparse

import numpy as np

from . import order_effects as base, predictive_orders as runner, validation, seal
from .engine import checksum, identity
from .order_sweep import read, ORDERS, ARMS, compact
from .search import config_tuple

CONTRASTS=("predicted","linked","turn","interaction")
M=base.METRICS
OLD=runner.net


def inputs(b):
    first=read(b)
    refs,initial=base.validate_paths(first,b)
    record=seal.read(runner.dest(b))
    assert record["plan"]==runner.spec()
    cfg=list(map(config_tuple,record["configs"]))
    checked=seal.read(validation.filename(b))["sequences"]
    paths=np.array(record["paths"],int)
    assert initial.shape==paths.shape==(259,2,24,24,3)
    assert len(set(cfg))==len(cfg) and set(np.unique(paths[...,0]))==set(range(len(cfg)))
    n=np.array([sum(map(len,key))-2 for key in cfg])
    np.testing.assert_array_equal(n[paths[...,0]],paths[...,2])
    assert paths[...,1].max()<=32768 and paths[...,1].min()>0
    for i,seed in enumerate(ORDERS):
        assert checked[i]["seed"]==seed
        for j,arm in enumerate(ARMS):
            key,pay,accepted=paths[i,j,0,0]
            outcome=compact(checked[i][arm])
            assert cfg[key]==outcome["config"] and accepted==outcome["accepted"] and pay==outcome["feedback"]
    unique=list(dict.fromkeys(refs+cfg))
    ids={key:i for i,key in enumerate(unique)}
    return unique,np.stack([np.array([ids[z]for z in names])[matrix[...,0]]
                            for names,matrix in [(refs,initial),(cfg,paths)]])


def file(b,part):
    return runner.ROOT/f"{part}-{b}-contrast.json"


def transform(m):
    # Expected shape (ranking rule, arm, ...).
    old,new=m
    u=new[0]-new[1]
    v,w=new-old
    diff=u-(old[0]-old[1])
    np.testing.assert_allclose(diff,v-w,atol=1e-10)
    return np.stack([u,v,w,diff])


def calculate(b,part):
    cfg,choices=inputs(b)
    print(b,part,len(cfg),"unique final readers",flush=True)
    ids,vector=base.readout(b,part,cfg)
    means=vector.mean(axis=1)
    levels=means[choices].swapaxes(1,2)
    assert levels.shape==(2,2,259,24,24,4)
    prev=seal.read(base.location(b,part))
    assert ids==prev["src"] and prev["grid"]==identity(OLD.dest(b))
    official=seal.read(validation.ROOT/f"{b}-{part}-scores.json")
    summaries={}
    for key,label,section in (("registered","three",slice(0,3)),("diagnostic","orders",slice(3,None))):
        restricted=levels[:,:,section]
        means_by_seed=restricted[:,:,:,0,0,:]
        for j,rule in enumerate(("original","predict")):
            reference=official[rule+"-"+label]
            np.testing.assert_allclose(means_by_seed[j,0]-means_by_seed[j,1],reference["by_order"],atol=1e-12)
        n=len(range(259)[section])*576
        operands=np.stack([np.bincount(choices[i,section,j].ravel(),minlength=len(cfg))
                          for i in (0,1) for j in (0,1)]).reshape(2,2,-1)
        assert np.all(operands.sum(-1)==n)
        raw=np.einsum("eak,ksm->easm",operands/n,vector)
        np.testing.assert_allclose(raw[0,0]-raw[0,1],prev["observations"][key],atol=1e-11)
        per_case=transform(raw)
        effects=transform(restricted)
        np.testing.assert_allclose(effects.mean((1,2,3)),per_case.mean(1),atol=1e-11)
        scores={arm:list(map(float,av))for arm,av in zip(
            ["original-linked","original-turn","predicted-linked","predicted-turn"],
            raw.mean(2).reshape(4,-1),strict=True)}
        summaries[key]=dict(methods=scores,n=n,empirical=per_case.tolist(),grid={
            contrast:{m:base.describe(effects[i,...,j])for j,m in enumerate(M)}
            for i,contrast in enumerate(CONTRASTS)})
        print(b,part,key,[(h,round(100*r[0],3))for h,r in scores.items()],flush=True)
    result=dict(part=part,size=b,version=runner.spec(),program=identity(__file__),
                grid=identity(runner.dest(b)),raw=checksum(prev),readers=cfg,ids=ids,groups=summaries)
    seal.commit(file(b,part),result)
    print("Complete",b,part,checksum(result),flush=True)

def combined(part):
    return runner.ROOT/f"{part}-bounds.json"


def inference(part):
    raw=[seal.read(file(b,part))for b in (4,8)]
    assert raw[0]["ids"]==raw[1]["ids"]
    assert all(z["version"]==runner.spec() and z["program"]==identity(__file__) for z in raw)
    n=len(raw[0]["ids"])
    key=[(b,t,m)for b in (4,8)for t in CONTRASTS for m in M]
    matrix=np.concatenate([np.array(v["groups"]["diagnostic"]["empirical"]).transpose(1,0,2).reshape(n,-1)
                           for v in raw],axis=1)
    assert matrix.shape==(n,32)
    rng=np.random.default_rng(92718)
    mean=matrix.mean(axis=0)
    estimates=np.vstack([rng.multinomial(n,np.full(n,1/n),size=500)@matrix/n for _ in range(40)])
    sd=estimates.std(axis=0,ddof=1)
    assert sd.min()>1e-12
    c=float(np.quantile(np.max(abs((estimates-mean)/sd),axis=1),.95))
    bands={}
    for j,(b,t,m) in enumerate(key):
        rec=raw[int(b==8)]["groups"]["diagnostic"]["grid"][t][m]
        assert abs(mean[j]-rec["average"])<1e-11
        lo,hi=mean[j]-c*sd[j],mean[j]+c*sd[j]
        bands[f"{b}-{t}-{m}"]=dict(mean=float(mean[j]),low=float(lo),high=float(hi),
                                   sign=[rec["block_averages"][k]for k in ("win","tie","loss")])
        if m=="joint":
            print(b,t,m,round(100*mean[j],2),round(100*lo,2),round(100*hi,2),bands[f"{b}-{t}-{m}"]["sign"])
    record=dict(part=part,critical=c,contrasts=bands,records=[checksum(z)for z in raw],program=identity(__file__))
    seal.commit(combined(part),record)
    print(checksum(record))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("4","8","combine"))
    cli.add_argument("part",choices=("dev","test"))
    x=cli.parse_args()
    if x.action=="combine":inference(x.part)
    else:calculate(int(x.action),x.part)

