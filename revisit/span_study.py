"""Test static word similarity at identical training and prompt budgets.

Use the frozen local reader, its exact algebraic exit criterion and the
same fit, screen, confirmation and seed orders. The only change is a
positive semidefinite addition to the signed span kernel. The matched
one-hot control changes the vocabulary geometry only.
"""
import argparse
from dataclasses import replace
import itertools
import os
from statistics import mean

import numpy as np

from . import local_vote as m, span_vectors as embed, seal
from .engine import RUN, cached, checksum, identity
from .infer import key
from .measure import inference, summarize
from .record import public, read
from .search import audit, eligible, SEEDS

ROOT=RUN/"span-geometry"
SIZES=(4,8)
ARMS={
    "types":("constant","hard"),
    "vectors":("constant","soft"),
    "lookup":("span_rules","soft"),
}
GOALS=("individual","joint")
PRIMARY="vectors-joint"
METRICS=("joint","full","unsupported","hit")


def design():
    for b in SIZES:
        seal.attest(b)
    return dict(code={k:identity("revisit/"+k+".py") for k in
                   ("span_study","span_vectors","local_vote","efficient","aggregate",
                    "experts","contrast_terms","measure","search","seal")},
                model={str(b):identity(str(seal.ROOT/f"checkpoint-{b}.json")) for b in SIZES},
                seeds=list(SEEDS),arms={k:list(x) for k,x in ARMS.items()},goals=list(GOALS),
                registration=identity(str(m.ROOT/"design.json")),target=PRIMARY,charges=9472,
                rationale="Exploratory after development errors and before any held interview predictions.")


def registered():
    stamp=seal.read(ROOT/"plan.json")
    assert stamp==design()
    return checksum(stamp)


def signed(cases):
    z=[read(public(r)) for r in cases.block.rows]
    return [embed.segments(x.account,x.marks) for x in z]


def features(vectors,used,train):
    base=m.Features.build(used,train)
    x,y=embed.grams(vectors,signed(train),signed(used))
    return dict(hard=replace(base,span=base.span+x),soft=replace(base,span=base.span+y))


def file(b,arm,goal,seed):
    return ROOT/"fit"/str(b)/f"{arm}-{goal}-{seed}.json"


def fit(b):
    version=registered()
    vectors=embed.Vectors(b)
    train=m.Cases.init(b,"fit")
    cases={"screen":m.Cases.init(b,"screen"),"confirm":m.Cases.init(b,"confirm")}
    matched=features(vectors,train,train)
    bank={phase:features(vectors,subset,train) for phase,subset in cases.items()}
    initial=[]
    status=train.paid(train.reference(),"fit",initial)
    targets=np.asarray([x.truth(y) for x,y in zip(train.block.obs,status.hit,strict=True)])
    numeric=np.asarray([x.numeric is not None for x in train.block.obs]).reshape(-1,4)
    assert np.all(numeric==numeric[:,0,None])
    for arm,(name,kernel) in ARMS.items():
        gram=matched[kernel].kernel(name)
        for t in SEEDS:
            rng=np.random.default_rng(key("early-exit",t))
            group=np.sort(rng.choice(len(numeric),size=256,replace=False))
            chosen=group[~numeric[group,0]]
            idx=(chosen[:,None]*4+np.arange(4)).ravel()
            for goal in GOALS:
                old=seal.read(m.filename(b,name,goal,t))
                assert old["sample"]==group.tolist()
                ix=rng.permutation(idx) if goal=="individual" else idx
                beta,stats=m.solve(gram[np.ix_(ix,ix)],targets[ix],goal=="joint")
                dual=np.zeros(len(gram))
                dual[ix]=beta
                candidate=dict(seed=t,size=b,arm=arm,goal=goal,design=name,order=checksum(ix.tolist()),
                               dual=dual.tolist(),stats=stats,registration=version,comparison=checksum(old))
                ledger=initial.copy()
                gate=[]
                for part,block in cases.items():
                    before=block.paid(block.reference(),part,ledger)
                    decisions=bank[part][kernel].predict(candidate)[0]
                    after=block.paid(decisions,part,ledger)
                    gate.append(eligible(before,after) if part=="screen" else audit(before,after))
                assert [x["n"] for x in ledger]==[1280,1024,1024,3072,3072]
                candidate.update(ledger=ledger,feedback=9472,gate=gate,accepted=bool(gate[0] and gate[1]["accepted"]))
                seal.commit(file(b,arm,goal,t),candidate)
                print(b,arm,t,goal,gate[1]["net"],gate[1]["breaks"],candidate["accepted"],flush=True)


def result(b,part):
    if part=="test":
        assert all(seal.finished(k) for k in SIZES)
    version=registered()
    vectors=embed.Vectors(b)
    train=m.Cases.init(b,"fit")
    held=m.Cases.init(b,part)
    basis=features(vectors,held,train)
    original=seal.read(m.ROOT/part/f"{b}.json")["rows"]
    base=m.Features.build(held,train)
    end=cached(b,part,"end")
    table={}

    def save(x,cost,_):
        choices=list(x)
        digest=checksum(choices)
        if digest not in table:
            scores=summarize(held.block.rows,choices,end)
            assert all(row["flips_item"]==1 for row in scores["groups"])
            table[digest]=dict(scores={k:scores["means"][k] for k in METRICS},
                               per={k:[row[k] for row in scores["groups"]] for k in METRICS})
        return dict(actions=digest,calls=mean(cost))

    anchor=save(*held.block.evaluate(None))
    assert anchor["actions"]==original["reference"]["actions"]
    methods={}
    for arm,goal in itertools.product((*ARMS,"standard"),GOALS):
        runs=[]
        for i,t in enumerate(SEEDS):
            if arm=="standard":
                trial=seal.read(m.filename(b,"constant",goal,t))
                raw=save(*base.predict(trial))
                assert raw["actions"]==original["constant-"+goal][i]["raw"]["actions"]
            else:
                trial=seal.read(file(b,arm,goal,t))
                assert trial["registration"]==version and trial["feedback"]==9472
                raw=save(*basis[ARMS[arm][1]].predict(trial))
            after=raw if trial["accepted"] else anchor
            runs.append(dict(seed=t,accepted=trial["accepted"],raw=raw,approved=after))
        methods[arm+"-"+goal]=runs
        print(b,part,arm,goal,sum(t["accepted"] for t in runs),
              *(round(100*mean(table[x[f]["actions"]]["scores"]["joint"] for x in runs),3)
                for f in ("raw","approved")),flush=True)
    contrasts={}
    for name,group in methods.items():
        if name==PRIMARY:
            continue
        contrasts[name]={}
        for metric in METRICS:
            def values(z,field=metric):
                return table[z["approved"]["actions"]]["per"][field]
            matrix=np.asarray([np.subtract(values(x),values(y)) for x,y in zip(methods[PRIMARY],group,strict=True)])
            contrasts[name][metric]=inference(matrix.mean(0),safety=metric=="unsupported")|dict(
                seeds=matrix.mean(1).tolist())
    seal.commit(ROOT/part/f"{b}.json",dict(registered=version,size=b,split=part,methods=methods,
                                         contrasts=contrasts,table=table))


if __name__=="__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("register","fit","dev","test"))
    cli.add_argument("--sizes",nargs="+",choices=SIZES,type=int,default=SIZES)
    a=cli.parse_args()
    if a.phase=="register":
        if not (ROOT/"plan.json").exists():
            assert not any((seal.ROOT/f"seal-{b}.json").exists() for b in SIZES)
        seal.commit(ROOT/"plan.json",design())
        print(registered())
    else:
        for b in a.sizes:
            if a.phase=="fit":
                fit(b)
            else:
                result(b,a.phase)
