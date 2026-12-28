"""Single-decision latency on synthetic development inputs.

Model loading, adapter warm-up and the between-turn prefix flush are all
outside the timer. Cache state is probed at every boundary and recorded.
"""
import argparse
import json
import math
import itertools
import os
import time

import numpy as np

from .engine import RUN,Engine,identity,weights
from .frontier import ARMS,history
from .heuristics import mechanical
from .infer import key
from .make import load
from .panel import cohort
from .policy import SYMMETRIC,AXES,CANON,query,render,menu
from .record import LETTERS,public,read,passages
from .search import SEEDS
from .strong_rules import answer,comparative

FOLDER=RUN/"timing"


def choose():
    rows=load("dev")
    selected=[i+(key("timed",r["source"])%4) for i in cohort(rows,"dev")[::4] for r in (rows[i],)]
    ordered=sorted(selected,key=lambda i:key("warm-time",rows[i]["source"]))
    assert len(ordered)==len({(rows[i]["kind"],rows[i]["status"]) for i in ordered})==32
    return ordered


def settings(b):
    plans={"base":None,"rules":None,"key_numbers":None,"canonical":CANON,"symmetric":SYMMETRIC}
    for t,arm in itertools.product(SEEDS,ARMS):
        plans[f"{arm}-{t}"]=history(b,arm,t)[-1]["cfg"]
    for t,method in itertools.product(SEEDS,("sft","grpo","ppo")):
        plans[f"{method}-{t}"]=None
    return plans


def execute(engine,turn,method,cfg,adapter,stamp):
    if method=="rules":return answer(turn),[]
    if method=="key_numbers":
        e=read(turn)
        value=comparative(e)
        out=[]
        if value is None:
            requests=[query(turn,"account",name) for name in SYMMETRIC[1]]
            out=list(engine.gen([(p.text,stamp) for p in requests],"AB"))
            scores=[p.value(x["score"]) for p,x in zip(requests,out,strict=True)]
            value=int((math.fsum(scores) or scores[0])<0)
        return e.legal()[mechanical(e)^value],out
    if cfg:
        parts={(axis,w):query(turn,axis,w) for axis,items in zip(AXES,cfg,strict=True) for w in items}
        out=list(engine.gen([(p.text,stamp) for p in parts.values()],"AB"))
        views={k:q.value(x["score"]) for (k,q),x in zip(parts.items(),out,strict=True)}
        return render(turn,views,cfg),out
    out=list(engine.gen([(menu(turn),stamp)],LETTERS,adapter=adapter))
    return LETTERS.index(out[0]["text"]),out


def summary(data):
    return dict(count=len(data),zero_model_turns=sum(not x["calls"] for x in data),**{
        k:[float(a) for a in np.percentile([x[k] for x in data],[50,95])]
        for k in ("ms","calls","tokens")})


def benchmark(engine):
    from .seal import commit
    b=engine.b
    rows=load("dev")
    indices=choose()
    turns=list(map(public,rows))
    plans=settings(b)
    total={}
    for method in sorted(plans,key=lambda x:key("method-latency",x)):
        path=FOLDER/str(b)/(method+".json")
        if path.exists():
            rep=json.loads(path.read_text())
            assert rep["implementation"]==identity(__file__)
            total[method]=rep["summary"]
            continue
        adapter=None
        if plans[method] is None and "-" in method:
            arm,t=method.split("-")
            p=RUN/"adaptation"/f"{arm}-{b}-{t}"/"done.json"
            train=json.loads(p.read_text())
            adapter=train["adapter"]
            assert train["weights"]==weights(adapter)
        observations=[]
        for number,i in enumerate(indices[-3:]+indices):
            flushed=bool(engine.llm.reset_prefix_cache())
            read.cache_clear()
            passages.cache_clear()
            started=time.perf_counter()
            decision,calls=execute(engine,turns[i],method,plans[method],adapter,key("single",i))
            ms=(time.perf_counter()-started)*1000
            assert decision in range(6)
            if number>=3:
                observations.append(dict(id=i,ms=ms,flushed=flushed,calls=len(calls),
                 tokens=sum(o["input"]+o["output"] for o in calls),decision=decision))
        stats=summary(observations)
        record=dict(implementation=identity(__file__),obs=observations,summary=stats,method=method,
                 b=b,device=os.environ["CUDA_VISIBLE_DEVICES"],weights=weights(adapter))
        commit(path,record)
        print("latency",b,method,stats,flush=True)
        total[method]=stats
    commit(FOLDER/f"{b}.json",total)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("size",type=int,choices=(4,8))
    cli.add_argument("--check",action="store_true")
    a=cli.parse_args()
    if a.check:print(a.size,len(choose()),len(settings(a.size)))
    else:benchmark(Engine(a.size,4096))
