"""Stress tests and source-wise estimates for the context comparison.

Compare the prespecified conditional reader, the constant version,
the static rule mixture and the default. Choosing to examine the constant
mixture here followed the development comparison. All contrasts are exploratory.
"""
import argparse
from functools import lru_cache
import itertools
from statistics import mean

import numpy as np

from . import (closing, efficient as e, exit_checks as old, local_vote as lv,
               oral, oral_eval, orbit, plain, policy, seal, transfer)
from .engine import RUN, cached, checksum, identity
from .make import load
from .measure import inference, summarize
from .record import passages, public, read
from .search import SEEDS

ROOT=lv.ROOT/"check"
STUDIES=("joint","post","orbit","plain","oral")
VARIANTS=("conditional-joint","conditional-individual","constant-joint",
          "constant-individual","voters-joint")
MODELS=("reference","static")+VARIANTS


@lru_cache(maxsize=2)
def fitting(b):
    return lv.Cases.init(b,"fit")


def leaders(b,case):
    gram=lv.Features.build(case,fitting(b))
    default=case.block.evaluate(None)
    for family in MODELS:
        for seed in SEEDS:
            if family=="reference":
                out=default
            elif family=="static":
                spec=seal.read(e.path(b,"both","joint",seed))
                out=case.block.evaluate(spec["model"]["weights"]) if spec["accepted"] else default
            else:
                spec=seal.read(lv.filename(b,*family.split("-"),seed))
                out=gram.predict(spec) if spec["accepted"] else default
            acts,cost,_=out
            yield family,seed,list(acts),mean(cost)


def check_turns(b,part):
    case=lv.Cases.init(b,part)
    data=seal.read(lv.ROOT/part/f"{b}.json")["rows"]
    col=cached(b,part,"end")
    table={}
    for method,t,actions,n in leaders(b,case):
        if method in VARIANTS:
            record=data[method][SEEDS.index(t)]["approved"]
            assert checksum(actions)==record["actions"] and n==record["mean_calls"]
        rows=summarize(case.block.rows,actions,col)
        assert rows["means"]["flips_item"]==1.
        val={f:[g[f] for g in rows["groups"]] for f in ("joint","full","unsupported","hit")}
        table.setdefault(method,[]).append(dict(seed=t,calls=n,decisions=checksum(actions),scores=val))
    contrasts={}
    for left,right in itertools.product(("conditional-joint","constant-joint"),MODELS):
        if left==right:
            continue
        comparisons={}
        for f in ("joint","full","unsupported","hit"):
            diffs=np.array([np.subtract(x["scores"][f],y["scores"][f])
                             for x,y in zip(table[left],table[right],strict=True)])
            comparisons[f]=dict(inference(diffs.mean(axis=0),safety=f=="unsupported"),
                      trials=diffs.mean(axis=1).tolist(),repairs=(diffs>0).sum(axis=1).tolist(),
                      breaks=(diffs<0).sum(axis=1).tolist())
        contrasts[f"{left} vs {right}"]=comparisons
    for method in MODELS:
        print(part,b,method,*(round(100*mean(mean(r["scores"][f]) for r in table[method]),2)
                   for f in ("joint","full","unsupported")),round(mean(r["calls"] for r in table[method]),2))
    return dict(table=table,comparisons=contrasts)


def closing_performance(b,part):
    case=lv.Cases.init(b,part)
    plans,_=closing.panel(b,part)
    endings={k:closing.metrics(case.block.rows,plans,k)[1] for k in ("menu","object","average","syntax")}
    table={}
    for method,trial,y,cost in leaders(b,case):
        detail={k:closing.compose(case.block.rows,r,y) for k,r in endings.items()}
        table.setdefault(method,[]).append(dict(seed=trial,calls=cost,decisions=checksum(y),scores=detail))
    return table


def square(b,part):
    rows=orbit.dataset(part)
    turns=list(map(public,rows))
    evidence=[read(t) for t in turns]
    cols=policy.read_columns(b,turns,part+"-orbit",[("account",v) for v in e.VIEWS])
    block=e.Block(rows,[e.observe(t,r) for t,r in zip(turns,cols,strict=True)],
                  [t.marker_order("account")[0] for t in evidence])
    case=lv.Cases(block,[lv.words(t.account,t.marks) for t in evidence])
    table={}
    for method,trial,y,cost in leaders(b,case):
        detail=orbit.summary(rows,y)
        for k in ("responsive","stable"):
            assert detail["means"][k]==1.
        table.setdefault(method,[]).append(dict(seed=trial,calls=cost,decisions=checksum(y),
            scores=detail["means"],outcomes=[z["all16"] for z in detail["groups"]]))
    return table


def text_only(b,turns,get,ids,rows):
    block,options,status=old.evidence(turns,get)
    transformed=[old.first_mentions(passages(t.opening,t.response)) for t in oral_eval.assign(turns)]
    assert all(t.marker_order("account")[0]==r for t,r in zip(transformed,block.first,strict=True))
    case=lv.Cases(block,[lv.words(t.account,t.marks) for t in transformed])
    table={}
    for family,trial,target,cost in leaders(b,case):
        for classifier,levels in status.items():
            decisions=[-1]*len(rows)
            for idx,m,result,opt in zip(ids,target,levels,options,strict=True):
                decisions[idx]=opt.get(m,result[m])
            scores=old.evaluate(rows,decisions)
            table.setdefault(family+"-"+classifier,[]).append(dict(seed=trial,calls=cost,
               actions=decisions,scores=scores))
    return table


def unmarked(b,part):
    turns=list(map(transfer.visible,plain.dataset(part)))
    return text_only(b,turns,lambda tag: cached(b,part+"-plain",tag),range(len(turns)),load(part))


def rewritten(b,part):
    oral_eval.authorization(b,part)
    d=oral_eval.ROOT/part/str(b)
    files=seal.read(d/"completed.json")
    def get(tag):
        path=d/(tag+".json")
        assert identity(path)==files[tag]
        return seal.read(path)["outputs"]
    source=oral.cohort(part)[1]
    same=set.intersection(*[{j for j,x in enumerate(oral.ratings(part,a)["rewrite"]) if x=="same"}
                            for a in oral.CHECKS])
    rows=load(part)
    turns,ids=oral_eval.rowset(part)
    data=text_only(b,[turns[i] for i in ids],get,ids,[rows[i] for i in source])
    original=seal.read(ROOT/"plain"/part/f"{b}.json")
    for name,results in data.items():
        for raw,r in zip(original[name],results,strict=True):
            assert raw["seed"]==r["seed"]
            r["original"]=old.evaluate([rows[i] for i in source],[raw["actions"][i] for i in source])
    all_sources=list(range(len(source)//4))
    sel={"all":all_sources,"formed":[i for i in all_sources if all(i*4+j in ids for j in range(4))],
         "same":[i for i in all_sources if all((i*4+j in same and i*4+j in ids) for j in range(4))]}
    return dict(subsets=sel,rows=data)


def register():
    lv.register()
    plan=dict(parent=identity(lv.ROOT/"design.json"),methods=list(MODELS),tasks=list(STUDIES),
              programs={a:identity("revisit/"+a+".py") for a in (
                  "local_checks","exit_checks","orbit","closing","oral","oral_eval","transfer","plain")},
              model={f"{b}/{v}/{t}":identity(lv.filename(b,*v.split("-"),t))
                     for b,v,t in itertools.product((4,8),VARIANTS,SEEDS)})
    if not (ROOT/"study.json").exists():
        assert not any((RUN/"columns"/str(b)/"test").exists() for b in (4,8))
    seal.commit(ROOT/"study.json",plan)
    print("Registered",checksum(plan))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("part",choices=("register","dev","test"))
    cli.add_argument("tasks",nargs="*")
    cli.add_argument("--sizes",type=int,nargs="+",choices=(4,8),default=(4,8))
    args=cli.parse_args()
    assert set(args.tasks)<=set(STUDIES)
    register()
    if args.part!="register":
        assert args.tasks
        for b in args.sizes:
            if args.part=="test":
                seal.finished(b)
            for task in args.tasks:
                fn=dict(zip(STUDIES,(check_turns,closing_performance,square,unmarked,rewritten),strict=True))[task]
                result=fn(b,args.part)
                seal.commit(ROOT/task/args.part/f"{b}.json",result)
                print("Done",b,task,args.part,flush=True)
