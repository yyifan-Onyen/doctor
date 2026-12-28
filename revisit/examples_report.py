"""Score the registered local demonstration study independently of the primary comparisons."""
import argparse
from collections import defaultdict
import math
from statistics import mean

from . import induction, pair_examples as study
from .engine import cached, checksum, identity
from .heuristics import mechanical
from .measure import inference, summarize
from .policy import Query
from .record import public, read
from .seal import commit, read as load_json
from .strong_rules import comparative


def combine(values):
    z=math.fsum(values)
    return z if z else values[0]


def keys(b,part,turns):
    # Read only the prescribed in-context configuration already used by the
    # induction experiment. The key is evaluated independently of the account.
    bits=[]
    for j in range(3):
        x=cached(b,part,f"induce-demonstrated-{j}")
        bits.append([induction.query(b,t,"demonstrated",j).value(r["score"])
                     for t,r in zip(turns,x,strict=True)])
    return {"demonstrated":[int(combine(a)<0) for a in zip(*bits,strict=True)],
            "parsed":[mechanical(read(t)) for t in turns]}


def study_one(b,part):
    stamp=load_json(study.ROOT/f"{part}-{b}.json")
    assert stamp["spec"]==study.verify(b,part)
    data=study.load(part)
    turns=list(map(public,data))
    originals=study.texts(part)
    unique=list(dict.fromkeys(originals))
    post=cached(b,part,"end")
    evidence=keys(b,part,turns)
    flip=[induction.coo(t).who_flip for t in turns]
    numeric=[comparative(read(t)) for t in turns]
    allowed=[read(t).legal() for t in turns]
    table={}
    links=defaultdict(dict)
    costs={}
    for mode in study.ARMS:
        readings={}
        for seed in study.SEEDS:
            label=f"{mode}-{seed}"
            file=study.filename(b,part,mode,seed)
            assert identity(file)==stamp["outputs"][label]
            d=load_json(file)
            tag,prompts=study.batch(b,part,mode,seed)
            assert tag==d["tag"] and len(prompts)==len(unique)
            rows=dict(zip(unique,d["results"],strict=True))
            signals=[Query("",1-2*a).value(rows[t]["score"]) for t,a in zip(originals,flip,strict=True)]
            assert len(signals)==len(data)
            readings[str(seed)]=signals
            costs[label]=dict(physical_tokens=sum(v["input"]+v["output"] for v in rows.values()),
                              logical_tokens=sum(rows[t]["input"]+rows[t]["output"] for t in originals),
                              n=len(rows),wall_seconds=d["seconds"])
        readings["joint"]=[combine(r) for r in zip(*readings.values(),strict=True)]
        for header,vals in evidence.items():
            for rule in ("model","numeric"):
                branch=header+"-"+rule
                for trial,signed in readings.items():
                    decisions=[]
                    for pos,s,known,legal in zip(vals,signed,numeric,allowed,strict=True):
                        who=known if rule=="numeric" and known is not None else int(s<0)
                        decisions.append(legal[pos^who])
                    h=checksum(decisions)
                    if h not in table:
                        table[h]=summarize(data,decisions,post)
                        assert table[h]["means"]["flips_item"]==1.
                    links[branch][mode+"-"+trial]=h
    rates={}
    stats={}
    for branch,cells in links.items():
        for style in ("single","joint"):
            trials=study.SEEDS if style=="single" else ("joint",)
            def fetch(m,t):
                return table[cells[m+"-"+str(t)]]
            run=branch+"-"+style
            rates[run]={m:{k:mean(fetch(m,t)["means"][k] for t in trials)
                           for k in ("joint","full","target","unsupported","post_unsupported")} for m in study.ARMS}
            stats[run]={}
            for control in ("nearest","reordered","rewired"):
                d=[]
                for t in trials:
                    l,r=fetch("linked",t)["groups"],fetch(control,t)["groups"]
                    assert [x["source"] for x in l]==[x["source"] for x in r]
                    d.append([x["joint"]-y["joint"] for x,y in zip(l,r,strict=True)])
                stats[run][control]=inference([mean(c) for c in zip(*d,strict=True)])|dict(trials=[mean(c) for c in d])
            print(part,b,run,*[round(rates[run][m]["joint"]*100,2) for m in study.ARMS],flush=True)
    commit(study.ROOT/"summary"/f"{part}-{b}.json",
           dict(costs=costs,table=table,lookup=dict(links),scores=rates,comparisons=stats))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test"))
    p.add_argument("sizes",nargs="*",type=int)
    a=p.parse_args()
    for b in a.sizes or (4,8):
        study_one(b,a.part)

