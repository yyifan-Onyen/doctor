"""One dev-selected reference vs every alternative on the original menu.

This audit leaves the original rank family, tests and selection rules untouched.
It reports one upper endpoint for the gap from a fixed reference to the
best population mean. It does not return a simultaneous band for every pair.
"""
import argparse
from itertools import product
import math
from pathlib import Path

import numpy as np

from . import bounded, coverage32, efficient, local_vote, pair_examples, rankings, seal
from .engine import RUN, atomic, checksum, identity
from .make import load
from .search import SEEDS, SIZES

ROOT = RUN / "fixed-reference"
REFERENCE = "local/constant-joint"
LEVEL = .025
BRANCHES = tuple("-".join(x) for x in product(("demonstrated", "parsed"), ("model", "numeric")))
MODES = ("single", "joint")
DOC = Path("docs/paper/revisit")


def new_names():
    return (
        *(f"early/{x}-{y}" for x,y in product(efficient.FAMILIES, efficient.OBJECTIVES)),
        *(f"local/{x}-{y}" for x,y in product(local_vote.DESIGNS,local_vote.GOALS)),
    )


def added():
    return (
        *(f"coverage/{s}" for s in coverage32.ARMS),
        *(f"examples/{branch}/{j}/{mode}" for branch, j, mode in product(BRANCHES,pair_examples.ARMS,MODES)),
    )


def register():
    assert rankings.spec() == seal.read(rankings.ROOT / "design.json")
    names = rankings.spec()["compared"] + list(new_names())
    extended = names + list(added())
    assert len(names) == 137 and len(set(extended)) == len(extended) == 171
    assert REFERENCE in names
    plan = dict(
        reference = REFERENCE, selection = "one common reference for both sizes, after development",
        paired_unit = "source", part = "test", outcome = "joint", seeds = list(SEEDS),
        conditions = "fixed weights, source independence, frozen method list, paired draws",
        alpha = LEVEL, sizes = list(SIZES), methods = names, sensitivity = extended,
        prior = checksum(rankings.spec()), code={
            k: identity("revisit/"+k+".py") for k in (
                "upper_gap","rankings","bounded","efficient","local_vote","pair_examples",
                "examples_report","coverage32","measure","make")
        },
    )
    path=ROOT/"plan.json"
    if not path.exists():
        assert not any((RUN/"columns"/str(b)/"test").exists() for b in SIZES)
    seal.commit(path,plan)
    return plan


def vector(cells, keys):
    assert len(cells) in (1,len(SEEDS))
    rows=[]
    for z in cells:
        if "groups" in z:
            if "source" in z["groups"][0]:
                assert [item["source"] for item in z["groups"]]==keys
            y=[item["joint"] for item in z["groups"]]
            stats=z["means"]
        else:
            y=z["outcomes"]["joint"]
            stats=z["scores"]
        assert len(keys)==len(y) and set(y)<={0,1}
        assert abs(np.mean(y)-stats["joint"])<1.e-12
        rows.append(y)
    return np.mean(rows,axis=0)


def early(b,part,keys):
    data=seal.read(efficient.ROOT/part/f"{b}.json")
    lv=seal.read(local_vote.ROOT/part/f"{b}.json")["rows"]
    assert data["origin"]["actions"]==lv["reference"]["actions"]
    assert np.array_equal(vector([data["origin"]],keys),vector([lv["reference"]],keys))
    for k,x in data["results"].items():
        yield "early/"+k,vector(x["approved"],keys)
    for k,x in lv.items():
        if k=="reference":
            continue
        assert tuple(y["seed"] for y in x)==tuple(SEEDS)
        for r in x:
            assert r["approved"] == (r["raw"] if r["accepted"] else lv["reference"])
        yield "local/"+k,vector([y["approved"] for y in x],keys)


def extra_systems(b,part,keys):
    cov=seal.read(coverage32.HERE/"summary"/f"{part}-{b}.json")
    for k in coverage32.ARMS:
        yield "coverage/"+k,vector([cov["results"][f"{k}-{t}"] for t in SEEDS],keys)
    d=seal.read(pair_examples.ROOT/"summary"/f"{part}-{b}.json")
    assert set(d["lookup"])==set(BRANCHES)
    for branch,name,style in product(BRANCHES,pair_examples.ARMS,MODES):
        trials=SEEDS if style=="single" else ("joint",)
        y=vector([d["table"][d["lookup"][branch][name+"-"+str(t)]] for t in trials],keys)
        assert abs(y.mean()-d["scores"][branch+"-"+style][name]["joint"])<1.e-12
        yield f"examples/{branch}/{name}/{style}",y


def interval(table):
    gold=table[REFERENCE]
    scores={}
    for name,values in table.items():
        d=values-gold
        # The reference compared to itself has an identically zero gap.
        upper=0. if name==REFERENCE else bounded.upper(d,LEVEL)
        scores[name]=dict(
            estimate=float(values.mean()), gap=float(d.mean()), upper=upper,
            better=int((d>0).sum()),worse=int((d<0).sum()), source_checksum=checksum(values.tolist()))
    bound=max(scores,key=lambda k:scores[k]["upper"])
    first=max(scores,key=lambda k:scores[k]["estimate"])
    return dict(results=scores, upper=scores[bound]["upper"], driver=bound, best=first, gap=scores[first]["gap"])


def validate_math():
    # For binary, heterogeneous contributions the arithmetic--geometric
    # mean argument is exact to numerical precision. Check that using the
    # maximum bound works with two dependent rivals and a shared reference.
    for k in (3,7,50,192,1024):
        u=bounded.upper(np.zeros(k), LEVEL)
        assert 1.-LEVEL**(1./k) <= u+1.e-13 <= 1.-(.5*LEVEL)**(1./k)+1.e-12
        assert bounded.upper(np.ones(k), LEVEL)==1.
    for n in (4,7):
        prob=np.linspace(.35,.85,n)
        for shift in (False,True):
            coverage=0.
            for z in product((0.,1.),repeat=n):
                r=np.array(z)
                weight=math.prod(np.where(r,prob,1.-prob))
                left=r-(1.-r) if shift else r
                right=1.-r if not shift else -left
                u=max(bounded.upper(left,LEVEL),bounded.upper(right,LEVEL))
                mu=max(prob.mean(),1.-prob.mean()) if not shift else abs(2.*prob.mean()-1.)
                coverage+=weight*int(u+1.e-12>=mu)
            assert coverage>=1.-LEVEL-1.e-10
    print("Checked boundary, shared-reference and heterogeneous examples.")


def report(b,part,expanded,plan):
    if part=="test":
        assert all(seal.finished(size) for size in SIZES)
    keys=[r["source"] for r in load(part)[::4]]
    assert len(keys)==len(set(keys))
    base=rankings.data(b,part,keys)
    values={k:np.asarray([v[q] for q in keys]) for k,v in base.items()}
    # Use the same turn ordering as the cached local and early readers.
    assert [v["source"] for v in efficient.data(b,part).rows[::4]] == keys
    values.update(early(b,part,keys))
    if expanded:
        values.update(extra_systems(b,part,keys))
    family="sensitivity" if expanded else "methods"
    if part=="test":
        assert set(values)==set(plan[family])
    else:
        assert set(new_names())<=set(values)<=set(plan[family])
    result=interval(values)
    result.update(size=b,part=part,candidates=len(values),plan=checksum(plan),source_key=checksum(keys))
    (seal.commit if part=="test" else atomic)(ROOT/part/f"{family}-{b}.json",result)
    print(part,b,len(values),REFERENCE,round(100*values[REFERENCE].mean(),3),result["best"],
          round(100*result["gap"],3),result["driver"],round(100*result["upper"],3),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("register","checks","dev","test"))
    parser.add_argument("--extended",action="store_true")
    args=parser.parse_args()
    if args.part=="checks":
        validate_math()
    else:
        plan=register()
        print(checksum(plan),len(plan["methods"]),len(plan["sensitivity"]))
        if args.part!="register":
            for b in SIZES:
                report(b,args.part,args.extended,plan)
