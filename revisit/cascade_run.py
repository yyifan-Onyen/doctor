"""Verify a one-input cascade, then time it on the established development sample."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import itertools
import os
from statistics import mean
import time

from . import attachment, cascade, contrast_terms, efficient, exit_time, experts, live_time, live_vote, orbit
from . import policy, qualified, seal, timing
from .engine import Engine, cached, checksum, identity
from .heuristics import mechanical
from .infer import key
from .make import load
from .measure import summarize
from .record import passages, public, read
from .search import SEEDS, SIZES
from .strong_rules import comparative

ROOT=cascade.ROOT/"direct"
MODES=("fixed","full-certain")


@dataclass
class Interpreter:
    rules: cascade.Prefix
    fallback: live_vote.Reader

    @classmethod
    def build(cls,b,t):
        checks,books=cascade.initial(b,t,cascade.protocol("read"))
        assert checks["full-certain"]["accept"]
        return cls(books["full"],live_vote.Reader.load(b,"constant",t))

    def act(self,turn,request,mode):
        assert mode in MODES
        if mode=="full-certain":
            doc=read(turn)
            number=comparative(doc)
            if number is not None:
                return doc.legal()[number ^ mechanical(doc)],0,"numeric"
            vector=qualified.observe(doc)
            possibilities=self.rules.engine.results(tuple(vector[k] for k in self.rules.columns))
            if len(possibilities)==1 and None not in possibilities:
                which,=possibilities
                return doc.legal()[which ^ mechanical(doc)],0,"same"
        action,calls=self.fallback.prepare(turn).decide(request)
        return action,calls,"late"


def evaluated(model,mode,turns,opinions):
    actions=[]
    calls=[]
    exits=[]
    assert len(turns)==len(opinions)
    for turn,obs in zip(turns,opinions,strict=True):
        seen=[]
        def request(j):
            assert j not in seen
            seen.append(j)
            return obs.signals[j]
        choice,n,reason=model.act(turn,request,mode)
        assert n==len(seen) and (not seen or reason=="late")
        calls.append(n)
        actions.append(choice)
        exits.append(reason)
    return actions,calls,exits


def replay(b,part):
    if part=="test":
        assert seal.finished(b)
    result=seal.read(cascade.ROOT/part/f"{b}.json")
    assert result["run"]==cascade.protocol("read")
    held=efficient.data(b,part)
    turns=list(map(public,held.rows))
    variants=orbit.dataset(part)
    crossed=list(map(public,variants))
    cols=policy.read_columns(b,crossed,part+"-orbit",[("account",v) for v in efficient.VIEWS])
    opinions=[efficient.observe(t,r) for t,r in zip(crossed,cols,strict=True)]
    posts=cached(b,part,"end")
    table={}
    for j,t in enumerate(SEEDS):
        model=Interpreter.build(b,t)
        current={}
        for name in MODES:
            pred,counts,exits=evaluated(model,name,turns,held.obs)
            expected=result["policies"][name][j]
            assert expected["actions"]==checksum(pred)
            assert mean(counts)==expected["nums"]["calls"]
            assert exits.count("same")==expected["early"]
            main=summarize(held.rows,pred,posts)
            assert all(abs(main["means"][k]-expected["nums"][k])<1e-12
                       for k in ("joint","full","unsupported","hit"))
            p,calls,methods=evaluated(model,name,crossed,opinions)
            orbit_out=orbit.summary(variants,p)
            assert orbit_out["means"]["responsive"]==orbit_out["means"]["stable"]==1.
            assert len(orbit_out["groups"])==len(main["groups"])
            summaries=defaultdict(list)
            for h,(a,x) in enumerate(zip(main["groups"],orbit_out["groups"],strict=True)):
                assert a["source"]==x["source"] and a["joint"]==x["joint"]
                summaries[str(a["kind"])].append(dict(joint=a["joint"],all16=x["all16"],error=a["unsupported"],
                      calls=mean(counts[h*4:h*4+4]),fraction=exits[h*4:h*4+4].count("same")/4))
            assert len(summaries)==8
            detail={k:dict(n=len(v),**{f:mean(r[f] for r in v) for f in v[0]}) for k,v in summaries.items()}
            current[name]=dict(checksum=checksum(pred),alternative=checksum(p),original_calls=mean(counts),
                       calls=mean(calls),early=methods.count("same"),by_kind=detail,
                       all16=[r["all16"] for r in orbit_out["groups"]],scores=orbit_out["means"])
        assert current["full-certain"]["calls"]<=current["fixed"]["calls"]
        table[str(t)]=current
        print(b,part,t,len(turns),len(crossed),*(round(current[k]["scores"]["all16"]*100,3) for k in MODES),flush=True)
    seal.commit(ROOT/part/f"{b}.json",dict(metrics=table,code=identity(__file__),raw=checksum(result)))


def plan():
    return dict(code=identity(__file__),earlier=checksum(live_time.plan()),procedure=cascade.protocol("read"),
        configs={f"{b}-{t}":identity(cascade.filename(b,t)) for b,t in itertools.product(SIZES,SEEDS)},
        modes=list(MODES),ids=timing.choose(),warmup=3,cache="clear prefix, extraction, cue and reachability caches")


def benchmark(engine):
    b=engine.b
    spec=plan()
    dest=ROOT/"timing"/f"{b}.json"
    if dest.is_file():
        assert seal.read(dest)["study"]==checksum(spec)
        return
    turns=list(map(public,load("dev")))
    models={t:Interpreter.build(b,t) for t in SEEDS}
    logs=defaultdict(list)
    ids=spec["ids"]
    for j,i in enumerate(ids[-3:]+ids):
        turn=turns[i]
        stamp=key("single",i)
        for name,t in sorted(itertools.product(MODES,SEEDS),key=lambda x:key("prefix-latency",i,*x)):
            model=models[t]
            flushed=bool(engine.llm.reset_prefix_cache())
            for f in (read,passages,contrast_terms.cues,experts.votes,qualified.masked,attachment.cues,
                      model.rules.engine.attainable):
                f.cache_clear()
            outputs=[]
            def prompt(v):
                q=policy.query(turn,"account",efficient.VIEWS[v])
                reply,=engine.gen([(q.text,stamp)],"AB")
                outputs.append(reply)
                return q.value(reply["score"])
            start=time.perf_counter_ns()
            action,n,reason=model.act(turn,prompt,name)
            elapsed=(time.perf_counter_ns()-start)*1e-6
            assert n==len(outputs)
            if j>=3:
                logs[name].append(dict(id=i,trial=t,ms=elapsed,flushed=flushed,decision=action,reason=reason,
                    calls=n,tokens=sum(r["input"]+r["output"] for r in outputs)))
    assert set(logs)==set(MODES) and all(len(v)==96 for v in logs.values())
    stats={k:dict(**timing.summary(v),mean_ms=mean(x["ms"] for x in v),
                  flushed=sum(x["flushed"] for x in v),mean_calls=mean(x["calls"] for x in v))
           for k,v in logs.items()}
    seal.commit(dest,dict(size=b,study=checksum(spec),card=os.environ["CUDA_VISIBLE_DEVICES"],
               results=dict(logs),summary=stats))
    print("Latency",b,stats,flush=True)


def all_timing(b):
    # Keep the two existing protocols and run all three after one load.
    assert seal.finished(b)
    assert live_time.plan()==seal.read(live_time.OUTPUT/"study.json")
    assert seal.read(ROOT/"plan.json")==plan()
    seal.commit(exit_time.ROOT/"design.json",exit_time.scope())
    e=Engine(b,window=4096)
    if not (exit_time.ROOT/f"{b}.json").exists():
        exit_time.benchmark(e)
    else:
        assert seal.read(exit_time.ROOT/f"{b}.json")["specification"]==checksum(exit_time.scope())
    live_time.run(e)
    benchmark(e)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=["register","dev","test","time"])
    p.add_argument("--sizes",nargs="+",type=int,choices=SIZES,default=SIZES)
    args=p.parse_args()
    if args.part=="register":
        seal.commit(ROOT/"plan.json",plan())
        print(checksum(plan()))
    else:
        assert seal.read(ROOT/"plan.json")==plan()
        for size in args.sizes:
            if args.part=="time":
                assert len(args.sizes)==1
                all_timing(size)
            else:
                replay(size,args.part)
