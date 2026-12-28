"""Matched checkpoints from sampled or complete collections of positive actions."""

import argparse
import time

from .scope import validate
from revisit import coverage32 as study
from revisit.engine import Engine, checksum, weights
from revisit.infer import key
from revisit.make import load
from revisit.policy import menu
from revisit.record import LETTERS, public
from revisit.seal import commit, read


def predict(engine,part,arm,trial,texts):
    path=study.location(engine.b,part,arm,trial)
    adapter=study.resolve(engine.b,arm,trial)
    tag=dict(arm=arm,seed=trial,prompts=checksum(texts),adapter=weights(adapter),part=part,b=engine.b)
    if path.exists():
        d=read(path)
        assert d["tag"]==tag and len(d["results"])==len(texts)
        return
    t0=time.monotonic()
    found={}
    for i in range(0,len(texts),512):
        batch=[(t,key("inference",0,t)) for t in dict.fromkeys(texts[i:i+512]) if t not in found]
        if batch:
            for (t,_),r in zip(batch,engine.gen(batch,LETTERS,adapter=adapter),strict=True):
                found[t]=r
    results=[found[t] for t in texts]
    secs=time.monotonic()-t0
    assert max(r["input"] for r in results)<engine.window
    assert all(r["finish"]=="menu" and r["output"]==1 for r in results)
    commit(path,dict(tag=tag,results=results,seconds=secs,unique=len(found)))
    print(part,engine.b,arm,trial,len(results),len(found),round(secs,2),flush=True)


def run():
    p=argparse.ArgumentParser()
    p.add_argument("size",type=int,choices=(4,8))
    p.add_argument("splits",nargs="+",choices=("dev","test"))
    a=p.parse_args()
    validate()
    engine=None
    for part in a.splits:
        study.ready(a.size,part)
        texts=[menu(public(r),"base") for r in load(part)]
        if engine is None:
            engine=Engine(a.size)
        for arm,s in study.pairs():
            predict(engine,part,arm,s,texts)
        study.certify(a.size,part)
        print("Complete",part,a.size,flush=True)


if __name__=="__main__":
    run()
