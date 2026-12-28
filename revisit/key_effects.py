"""Post hoc accounting for simultaneous changes in two fitted readers.

Use per-source binary tensors from the rendering study. No selection or
additional search here. All contrasts retain seed, source and view pairing.
"""
import argparse

import numpy as np

from . import key_outcomes as raw, key_switch as keys, lineage, seal
from .engine import checksum, identity

SAMPLES=20000
TAG="409a3b86b9c5fa82cf7bd79e1f5cacc951de399dc985c4c20485eb99ae187829"
TARGET=keys.ROOT/"effects"
NAMES=["gap","key","account"]


def contrast(a):
    assert a.shape[:2]==(2,2) and a.ndim==3
    turn,ak,ka,both=a.reshape(4,-1)
    key=((ka-turn)+(both-ak))*.5
    account=((ak-turn)+(both-ka))*.5
    np.testing.assert_allclose(key+account,both-turn,rtol=0,atol=1e-12)
    return np.array([both-turn,key,account])


def digest(z,level):
    assert z.shape==(3,len(level))
    return {"all":z.mean(1).tolist(),"family":[z[:,level==i].mean(1).tolist()for i in range(4)]}


def prepare(record,part):
    cols={}
    m=keys.ORIGINAL[part]
    level=np.array(record["level"])
    def add(k,z):
        for h,v in zip(NAMES,z,strict=True):
            cols[k+"-"+h]=v
        return digest(z,level)
    assert np.array_equal(np.bincount(level),[len(level)//4]*4)
    a=np.asarray(record["flags"],dtype=float)
    v=np.asarray(record["prior"],dtype=float)
    assert a.shape==(3,2,2,3,3,len(level)) and v.shape==(3,2,2,len(level))
    assert np.isin(a,[0,1]).all() and np.isin(v,[0,1]).all()
    a,v=100*a.mean(0),100*v.mean(0)
    out={"vllm":add("vllm",contrast(v))}
    np.testing.assert_allclose(out["vllm"]["all"],100*np.array(record["raw"]["average"]),atol=1e-12)
    dif=a[1,1]-a[0,0]
    for i in keys.STYLES:
        g=add(f"style{i}",contrast(a[:,:,i,i]))
        g["joint"]=a[:,:,i,i].mean(-1).tolist()
        r=record["conditions"][str(i)]
        np.testing.assert_allclose(g["all"],100*np.array(r["average"]),atol=1e-12)
        np.testing.assert_allclose(g["family"],100*np.array(r["by_key"]),atol=1e-12)
        w=contrast(dif[np.ix_([m,i],[m,i])])
        np.testing.assert_allclose(w[0],dif[i,i]-dif[m,m],atol=1e-12)
        g["shift"]=digest(w,level) if i==m else add(f"move{i}",w)
        np.testing.assert_allclose(g["shift"]["all"],100*np.array(r["wording"]["average"]),atol=1e-12)
        out[str(i)]=g
    cols["drift"]=dif[m,m]-cols["vllm-gap"]
    out["changed"]=record["disagreements"]
    out["decisions"]=record["denominator"]
    return cols,out


def joint(cols,labels,seed):
    # Studentize the deviations using the resampling SD of each marginal.
    x=np.stack(list(cols.values()),axis=1)
    n,d=x.shape
    assert n==len(labels)
    group,idx=np.unique(labels,return_inverse=True)
    k=len(group)
    summed=np.zeros((k,d))
    np.add.at(summed,idx,x)
    weights=np.bincount(idx,minlength=k)
    mean=x.mean(0)
    rng=np.random.default_rng(seed)
    boots=[]
    for j in range(0,SAMPLES,250):
        counts=rng.multinomial(k,np.full(k,1/k),size=min(250,SAMPLES-j))
        boots.append((counts@summed)/(counts@weights)[:,None])
    draws=np.concatenate(boots,axis=0)
    sd=draws.std(0,ddof=1)
    std=np.divide(draws-mean,sd,out=np.zeros_like(draws),where=sd>1e-10)
    bound=np.quantile(np.abs(std).max(1),.95,method="higher")
    bands=np.stack([mean,mean-bound*sd,mean+bound*sd],axis=1)
    assert np.isfinite(bands).all()
    return dict(n=k,seed=seed,samples=SAMPLES,maximum=bound,count=d,
                intervals=dict(zip(cols,bands.tolist(),strict=True)))


def report(data,part):
    c={}
    summary={}
    ids=data[4]["part"][part]["ids"]
    for b in keys.SIZES:
        row=data[b]["part"][part]
        cols,summary[str(b)]=prepare(row,part)
        assert row["ids"]==ids and len(set(ids))==len(ids)
        c.update({str(b)+"-"+k:v for k,v in cols.items()})
    for i in ["vllm","style0","style1","style2"]:
        c["contrast-"+i]=c["4-"+i+"-gap"]-c["8-"+i+"-gap"]
    assert len(c)==42
    source=joint(c,ids,9027+len(ids))
    out=dict(summary=summary,source=source)
    if part=="test":
        rows=seal.read(lineage.HERE/"test.json")
        assert [x["source"] for x in rows]==ids
        out["topic"]=joint(c,[x["topic"]for x in rows],19027)
        assert out["topic"]["n"]==87
        for k in c:
            np.testing.assert_allclose(source["intervals"][k][0],out["topic"]["intervals"][k][0])
    return out


def calculate():
    assert checksum(seal.read(keys.SPEC))==TAG
    data={b:seal.read(raw.ROOT/f"{b}.json")for b in keys.SIZES}
    for b,d in data.items():
        assert d["plan"]==TAG and d["size"]==b and d["code"]==identity(raw.__file__)
    out=dict(script=identity(__file__),design=TAG,inputs={str(b):checksum(d) for b,d in data.items()},
             parts={p:report(data,p)for p in keys.ORIGINAL})
    seal.commit(TARGET/(checksum(out)+".json"),out)
    print("Computed rendering effects",checksum(out))


def check():
    rng=np.random.default_rng(113)
    for n in (8,128):
        a=rng.integers(0,2,size=(3,2,2,3,3,n))
        v=a[:,:,:,1,1]
        f=np.arange(n)%4
        for part,m in keys.ORIGINAL.items():
            h={}
            for i in keys.STYLES:
                q=raw.parts(a[:,:,:,i,i])
                g=np.stack([[raw.parts(a[:,:,:,r,t])[0]for t in (m,i)] for r in (m,i)])
                h[str(i)]=raw.profile(q,f)
                h[str(i)]["wording"]=raw.profile(raw.parts(g.transpose(2,0,1,3)),f)
            record=dict(prior=v,flags=a,raw=raw.profile(raw.parts(v),f),level=f,disagreements=[0,0],
                        denominator=n*12,conditions=h)
            c,out=prepare(record,part)
            assert len(c)==19 and len(out)==6
            obs=joint(c,np.arange(n)%8,27)
            assert obs["n"]==8 and obs["count"]==19
    print("Checked both reference styles, crossing channels and constant columns",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("check","results"))
    args=ap.parse_args()
    check()
    if args.mode=="results":calculate()
