"""Latency for the compiled local readers. Test outcomes are never used.

Both implementations see the same turn. The adaptive implementation
does not request a log probability for a view it could skip. The
simultaneous implementation receives all three scores in a single call.
"""

import argparse
import itertools
import os
import time
from statistics import mean

from . import contrast_terms, efficient, exit_time, experts, live_vote as live, policy, seal, timing
from .engine import Engine, checksum, identity
from .infer import key
from .make import load
from .record import public, read, passages
from .search import SEEDS, SIZES

OUTPUT = live.ROOT / "latency"
STRATEGIES = ("all", "adaptive")


def plan():
    return dict(sizes=list(SIZES),seeds=list(SEEDS),decoding=list(STRATEGIES),models=list(live.METHODS),
                ids=timing.choose(),code=identity(__file__),warmup=3,base=checksum(live.scope()),
                archive=identity(timing.__file__),prior=checksum(exit_time.scope()),weights={
                    f"{b}-{name}-{t}":identity(live.entry(b,name,t))
                    for b,name,t in itertools.product(SIZES,live.METHODS,SEEDS)})


def ask(engine,model,turn,stamp,strategy):
    rule = model.prepare(turn)
    requests = []

    def get(columns):
        views=[policy.query(turn,"account",efficient.VIEWS[j]) for j in columns]
        responses=list(engine.gen([(v.text,stamp) for v in views],"AB"))
        requests.extend(responses)
        return [q.value(y["score"]) for q,y in zip(views,responses,strict=True)]

    def issue(j):
        return get([j])[0]

    if strategy=="all":
        values=get(range(3)) if rule.values else []
        output,n = rule.decide(values.__getitem__,dense=True)
        assert n<=len(values)
    else:
        output,n = rule.decide(issue)
        assert n==len(requests)
    assert output in range(6) and len(requests)<=3
    return output,requests


def schedule():
    ids=timing.choose()
    assert len(set(ids))==len(ids)==32
    for j,i in enumerate(ids[-3:]+ids):
        methods=itertools.product(live.METHODS,SEEDS,STRATEGIES)
        for m,t,style in sorted(methods,key=lambda x:key("latency-order",i,*x)):
            yield j,i,m,t,style


def verify():
    class Mock:
        @staticmethod
        def gen(batch,alphabet):
            assert alphabet=="AB" and 1<=len(batch)<=3
            for text,s in batch:
                yield dict(score=[-.11, -1.2] if key(text,s)%2 else [-1.2,-.11])
    turns=list(map(public,load("dev")))
    for b in SIZES:
        seen={}
        models={(m,t):live.Reader.load(b,m,t) for m,t in itertools.product(live.METHODS,SEEDS)}
        for j,i,m,t,style in schedule():
            decision,requests=ask(Mock(),models[m,t],turns[i],key("single",i),style)
            assert seen.setdefault((j,m,t),decision)==decision
        assert len(seen)==35*len(models)
        print("Single-request consistency",b,len(seen),flush=True)


def run(engine):
    b=engine.b
    dest=OUTPUT/f"{b}.json"
    params=checksum(plan())
    if dest.exists():
        assert seal.read(dest)["study"]==params
        return
    turns=list(map(public,load("dev")))
    models={(m,t):live.Reader.load(b,m,t) for m,t in itertools.product(live.METHODS,SEEDS)}
    logs={m+"-"+s:[] for m,s in itertools.product(live.METHODS,STRATEGIES)}
    seen={}
    for j,i,m,t,style in schedule():
        stamp=key("single",i)
        flushed=bool(engine.llm.reset_prefix_cache())
        for cache in (read,passages,contrast_terms.cues,experts.votes):
            cache.cache_clear()
        started=time.perf_counter_ns()
        action,replies=ask(engine,models[m,t],turns[i],stamp,style)
        elapsed=(time.perf_counter_ns()-started)*1.e-6
        if j<3:
            continue
        seen.setdefault((i,m,t),{})[style]=action
        record=dict(id=i,seed=t,decision=action,ms=elapsed,flushed=flushed,calls=len(replies),
                    tokens=sum(y["input"]+y["output"] for y in replies))
        logs[f"{m}-{style}"].append(record)
    assert len(seen)==len(models)*32 and all(set(x)==set(STRATEGIES) for x in seen.values())
    discrepancies=[list(k) for k,x in seen.items() if x["adaptive"]!=x["all"]]
    summaries={}
    for k,records in logs.items():
        assert len(records)==3*32
        summaries[k]=timing.summary(records)|dict(
            mean_ms=mean(r["ms"] for r in records),mean_tokens=mean(r["tokens"] for r in records),
            mean_calls=mean(r["calls"] for r in records),flushed=sum(r["flushed"] for r in records))
    seal.commit(dest,dict(logs=logs,summary=summaries,device=os.environ["CUDA_VISIBLE_DEVICES"],
                          size=b,differences=discrepancies,study=params))
    print("Executed",b,summaries,"differences",discrepancies,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("check","run"))
    cli.add_argument("size",type=int,choices=SIZES,nargs="?")
    a=cli.parse_args()
    if a.mode=="check":
        verify()
        seal.commit(OUTPUT/"study.json",plan())
        print(checksum(plan()))
    else:
        assert a.size and plan()==seal.read(OUTPUT/"study.json")
        seal.commit(exit_time.ROOT/"design.json",exit_time.scope())
        e=Engine(a.size,window=4096)
        if not (exit_time.ROOT/f"{a.size}.json").exists():
            exit_time.benchmark(e)
        else:
            old=seal.read(exit_time.ROOT/f"{a.size}.json")
            assert old["specification"]==checksum(exit_time.scope())
        run(e)
