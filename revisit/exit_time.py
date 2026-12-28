"""One actual held-independent decision at a time, including the CPU checks."""
import argparse
from collections import Counter
import itertools
import math
import os
from statistics import mean
import time

from . import aggregate, contrast_terms, efficient, experts, policy, seal, timing
from .engine import Engine, checksum, identity
from .heuristics import mechanical
from .infer import key
from .make import load
from .record import public, read, passages
from .search import SEEDS
from .strong_rules import comparative

METHODS = ("fixed","simultaneous","sequential")
ROOT = efficient.ROOT/"latency"


def prepare(turn):
    e=read(turn)
    linguistic=tuple(map(aggregate.direction,experts.observe(e)))
    additional=tuple(map(aggregate.direction,contrast_terms.observe(e)))
    # Intentionally leave the tuple of model observations empty.
    return efficient.Observation(e.legal(),mechanical(e),comparative(e),(),linguistic,additional),e.marker_order("account")[0]


def execute(engine,turn,stamp,w,method):
    if method=="fixed":
        return timing.execute(engine,turn,"key_numbers",None,None,stamp)
    info,first=prepare(turn)
    fetched=[]
    def call(j):
        q=policy.query(turn,"account",efficient.VIEWS[j])
        (output,)=list(engine.gen([(q.text,stamp)],"AB"))
        fetched.append(output)
        return q.value(output["score"])
    if method=="simultaneous":
        if info.numeric is not None:
            choice=info.select(info.numeric)
        else:
            qs=[policy.query(turn,"account",v) for v in efficient.VIEWS]
            fetched.extend(engine.gen([(q.text,stamp) for q in qs],"AB"))
            x=tuple(q.value(v["score"]) for q,v in zip(qs,fetched,strict=True))
            z=math.fsum(a*b for a,b in zip(info.features()+x,w,strict=True))
            choice=info.select(int(z<0) if z else first)
    elif method=="sequential":
        choice=efficient.orientation(info,w,call)
        if choice is None:
            choice=info.select(first)
    else:
        raise ValueError(method)
    assert 0<=len(fetched)<=3 and choice in range(6)
    return choice,fetched


def scope():
    indices=timing.choose()
    assert len(indices)==32 and len(set(indices))==len(indices)
    return dict(code=identity(__file__),closure=checksum(efficient.scope()),timing=identity(timing.__file__),
                tests=indices,methods=METHODS,trials=SEEDS,policy="both-joint",
                models={f"{b}-{t}":identity(efficient.path(b,"both","joint",t))
                        for b,t in itertools.product((4,8),SEEDS)})


def benchmark(engine):
    b=engine.b
    turns=list(map(public,load("dev")))
    ids=timing.choose()
    plans={}
    for t in SEEDS:
        doc=seal.read(efficient.path(b,"both","joint",t))
        assert doc["accepted"]
        plans[t]=doc["model"]["weights"]
    logs={k:[] for k in METHODS}
    stamps=0
    for j,i in enumerate(ids[-3:]+ids):
        for t in sorted(SEEDS,key=lambda x:key("temporal",i,x)):
            for m in sorted(METHODS,key=lambda x:key("speed",i,t,x)):
                stamp=key("single",i)
                flushed=bool(engine.llm.reset_prefix_cache())
                # Keep regex and tokenizer state warm, discard every
                # item-specific CPU result and all model prefix caches.
                for f in (read,passages,contrast_terms.cues,experts.votes):
                    f.cache_clear()
                start=time.perf_counter()
                answer,requests=execute(engine,turns[i],stamp,plans[t],m)
                elapsed=time.perf_counter()-start
                if j<3:continue
                logs[m].append(dict(id=i,seed=t,decision=answer,ms=1000*elapsed,flushed=flushed,
                                    calls=len(requests),tokens=sum(q["input"]+q["output"] for q in requests)))
                stamps+=1
                if stamps%36==0:print("Observations",stamps,flush=True)
    assert len(logs["sequential"])==3*32
    diff=[]
    for left,right in zip(logs["simultaneous"],logs["sequential"],strict=True):
        assert (left["id"],left["seed"])==(right["id"],right["seed"])
        if left["decision"]!=right["decision"]:diff.append([left["id"],left["seed"]])
    summaries={}
    for k,v in logs.items():
        summaries[k]=timing.summary(v)|dict(mean_ms=mean(r["ms"] for r in v),mean_tokens=mean(r["tokens"] for r in v),
                          mean_calls=mean(r["calls"] for r in v),flushed=sum(r["flushed"] for r in v))
    record=dict(logs=logs,summary=summaries,device=os.environ["CUDA_VISIBLE_DEVICES"],size=b,differences=diff,
                specification=checksum(scope()))
    seal.commit(ROOT/f"{b}.json",record)
    print(b,summaries,"differences",diff,flush=True)


def checks():
    class Mock:
        def gen(self,batch,letters):
            assert letters=="AB" and len(batch)<=3
            for q,t in batch:
                z=(key("fixed",q,t)%100-50)/10.
                yield {"score":[z,-z]}
    rows=load("dev")
    count=Counter()
    for i,row in enumerate(rows):
        for t in SEEDS:
            w=seal.read(efficient.path(4,"both","joint",t))["model"]["weights"]
            turn=public(row)
            a,b=[execute(Mock(),turn,i,w,m) for m in METHODS[1:]]
            assert a[0]==b[0] and len(b[1])<=len(a[1])
            count[len(b[1])]+=1
    print("Adaptive and simultaneous agreement with fixed mock",count)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("stage",choices=("check","register","run"))
    arg.add_argument("b",type=int,choices=(4,8),nargs="?")
    args=arg.parse_args()
    if args.stage=="check":
        checks()
    else:
        seal.commit(ROOT/"design.json",scope())
        print(checksum(scope()),flush=True)
        if args.stage=="run":
            assert args.b in (4,8)
            benchmark(Engine(args.b,window=4096))
