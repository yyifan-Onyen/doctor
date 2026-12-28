"""ShARC controls restricted to response patterns and sparse lexical cues.

A deterministic baseline reuses a training response histogram. The other
controls use a finite vocabulary learned on train and ridge multinomial
regression via SciPy. Features use neither IDs nor sibling membership.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import itertools
import math
import re

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import softmax, logsumexp

from . import sharc as d
from .engine import checksum, identity
from .seal import commit, read

MODES=("latest","pattern","dialogue","lexical")
ROOT=d.ROOT/"controls"
STOP=set("i we the my if of and or a have has do does can could should am to at in for but it this you your any is are was an be that on as from with by at not had may who him she they their".split())
GATES=set("unless except all must any if first either need only apply more least also may both one some every not until and or whether no never none after before also when over without other only another including provided alternative cannot".split())


def pattern(t):
    moves="".join(v[0] for q,v in t.history)
    return moves[-1:] or "_",moves or "_",int(bool(t.scenario.strip()))


def words(x):
    return re.findall(r"[\w]+|[<>%]+",x.lower())


def make(mode,t):
    assert type(t) is d.Turn and mode in MODES[1:]
    last,moves,setup=pattern(t)
    depth=len(t.history)
    prev=moves[-2] if depth>1 else "_"
    count=moves.count("Y")
    turn=f"{last}|{setup}"
    first="initial" if not depth else "later"
    g=set()
    for feature in ("1",f"latest:{last}",f"scenario:{setup}",f"size:{depth}",
                    f"full:{moves}",f"run:{turn}",f"nY:{count}",f"size:{depth}|{last}",
                    f"size:{depth}|{turn}",f"sequence:{moves}|{setup}",f"previous:{prev}|{turn}",
                    f"count:{depth}|{count}|{turn}"):
        g.add("S:"+feature)
    if mode=="pattern":
        return g
    q=words(t.question)
    m=words(t.scenario)
    h=[(words(a),z[0]) for a,z in t.history]
    recent=h[-1][0] if h else []
    before=list(itertools.chain.from_iterable(a for a,z in h[:-1]))

    def ngrams(prefix,w,scale=False):
        if not w:
            return
        sub=[v for v in w if v not in STOP or v in GATES]
        for v in set(sub):
            g.add(f"w:{prefix}:{v}")
            if scale or v in GATES:
                g.add(f"x:{prefix}:{last}:{v}")
        for v,u in set(zip(w,w[1:])):
            g.add(f"b:{prefix}:{v}.{u}")
        g.add(f"lead:{prefix}:{w[0]}:{turn}")
        g.add(f"start:{prefix}:{'.'.join(w[:2])}:{last}")
        buck=int(math.log2(len(w))*2)
        g.add(f"L:{prefix}:{buck}:{first}")
        g.add(f"L:{prefix}:{buck}:{last}")
        for op in set(w).intersection(GATES):
            g.add(f"G:{prefix}:{op}:{last}")

    def overlap(prefix,base,signal):
        items=set(base)-STOP
        if not items: return
        agree=items.intersection(signal)
        n=len(agree)
        share=n*10//len(items)
        g.add(f"share:{prefix}:{share}:{turn}")
        g.add(f"match:{prefix}:{min(n,10)}:{first}")
        g.add(f"share:{prefix}:{share//3}:{first}")
        g.add(f"none:{prefix}:{n==0}:{last}")
        g.add(f"all:{prefix}:{n==len(items)}:{last}")

    visible=m+before+recent
    for key,x in (("Q",q),("S",m),("F",recent),("P",before)):
        ngrams(key,x,key=="F")
    for key,x,y in (("qs",q,m),("fs",recent,m),("fq",recent,q),("fp",recent,before)):
        overlap(key,x,y)
    if mode=="lexical":
        w=words(t.rule)
        ngrams("rule",w)
        for key,x in (("q",q),("f",recent),("a",q+visible),("s",m)):
            overlap(key+"r",x,w)
            overlap("r"+key,w,x)
        for cue in ("*","•",";","\n",":"," if "," or "," and "," unless "," all "," must "):
            n=t.rule.lower().count(cue)
            if not n:continue
            g.add(f"marker:{cue}:{min(n,7)}:{last}")
            left=max(-1,min(n-depth,5))
            g.add(f"remain:{cue}:{left}:{turn}")
            g.add(f"positive:{cue}:{left>0}:{turn}")
        seen=set(q+visible)
        missing=[i for i,z in enumerate(w) if z not in STOP and z not in seen]
        g.add(f"unseen:{min(len(missing)//3,15)}:{turn}")
    return g


def matrix(rows,index):
    indices=[]
    ptr=[0]
    for x in rows:
        indices.extend(sorted(index[t] for t in x if t in index))
        ptr.append(len(indices))
    return csr_matrix((np.ones(len(indices)),np.array(indices),np.array(ptr)),shape=(len(rows),len(index)))


def train(mode):
    assert mode in MODES
    examples=d.records("train")
    rows=[x.turn for x in examples]
    y=np.array([x.outcome for x in examples])
    if mode=="latest":
        hist=defaultdict(lambda:np.ones(4,dtype=int))
        for turn,z in zip(rows,y,strict=True):
            hist[pattern(turn)[0]][z]+=1
        return dict(counts={k:v.tolist() for k,v in hist.items()})
    counter=Counter()
    for t in rows:
        counter.update(make(mode,t))
    keys=sorted(k for k,c in counter.items() if c>=4 or k.startswith("S:"))
    index={k:i for i,k in enumerate(keys)}
    X=matrix([make(mode,t) for t in rows],index)
    weighted=4.0
    ref=np.eye(4)[y]
    def loss(w):
        mat=w.reshape(-1,4)
        s=X@mat
        z=logsumexp(s,axis=1,keepdims=True)
        residual=np.exp(s-z)-ref
        value=(z.sum()-(s*ref).sum())+weighted*np.dot(w,w)*.5
        grad=(X.T@residual).reshape(-1)+weighted*w
        return value,grad
    res=minimize(loss,np.zeros(X.shape[1]*4),jac=True,method="L-BFGS-B",
                 options=dict(maxiter=600,ftol=2.e-10,gtol=1.e-7,maxcor=15))
    assert res.success, (res.message,res.nit)
    return dict(vocabulary=keys,coef=res.x.reshape(-1,4).tolist(),loss=float(res.fun),
                it=int(res.nit),ridge=weighted,features=len(keys),active=int(X.nnz))


def version(mode):
    return dict(source=d.SHA,features=identity(__file__),inputs=identity(d.__file__),kind=mode)


@lru_cache(maxsize=4)
def load(mode):
    assert mode in MODES
    frozen=read(ROOT/f"fit-{mode}.json")
    assert frozen["manifest"]==version(mode)
    return frozen["classifier"]


def fit(mode):
    name=ROOT/f"fit-{mode}.json"
    if not name.exists():
        commit(name,dict(manifest=version(mode),classifier=train(mode)))
    classifier=load(mode)
    print("Trained",mode,classifier.get("it"),classifier.get("features"),checksum(classifier),flush=True)


def predict(turns,mode):
    params=load(mode)
    if mode=="latest":
        raw=np.array([params["counts"][pattern(t)[0]] for t in turns])
        return raw/raw.sum(1)[:,None]
    index={k:i for i,k in enumerate(params["vocabulary"])}
    X=matrix([make(mode,t) for t in turns],index)
    return softmax(X@np.array(params["coef"]),axis=1)


def measure(part,mode):
    turns=d.public(part)
    val=predict(turns,mode)
    assert val.shape==(len(turns),4) and np.isfinite(val).all()
    r=d.metrics(d.records(part),val.argmax(1))
    info=dict(meta=d.metadata(part),model=checksum(load(mode)),code=version(mode),prob=val.tolist(),summary=r)
    commit(ROOT/part/f"{mode}.json",info)
    print(part,mode,*(round(100*z,2) for z in (r["micro"],r["macro"],r["pairs"]["all"]["accuracy"],
                                              r["pairs"]["stable"]["accuracy"])),checksum(info),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("fit","dev","test"))
    p.add_argument("what",choices=(*MODES,"all"))
    args=p.parse_args()
    for kind in MODES if args.what=="all" else [args.what]:
        if args.action=="fit":fit(kind)
        else:measure(args.action,kind)
