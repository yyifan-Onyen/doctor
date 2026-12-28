"""Validate all 76 generation receipts before computing registered ShARC decisions.

Versioned separately from the coupled-decision design. The synthetic test
uses only development prompts and independent random vectors.
"""
import argparse
import math

import numpy as np

from drsi import sharc_eval as ev
from . import sharc as d, sharc_plan as p
from . import sharc_stats as stats, sharc_policy as model
from .engine import identity, checksum
from .seal import commit, read


ROOT=d.ROOT/"analysis"
TESTS=tuple((f"{b}/{a}/ordinary", f"{b}/{m}/ordinary") for b,a,m in p.TESTS)


def registry():
    return dict(design=p.check(), stats=identity(stats.__file__), report=identity(__file__),
                tests=TESTS, endpoint=p.ENDPOINT)


def jobs(sizes=d.SIZES):
    for b in sizes:
        for view, arms in p.VIEWS.items():
            for arm in arms:
                for trial in ((0,) if arm in ev.FROZEN else d.TRIALS):
                    yield b,arm,trial,view


def file(part):
    assert part in ("dev","test")
    return ROOT/f"{part}.json"


def index(b,arm,t,view):
    return f"{b}/{arm}/{t}/{view}"


def ballots(part, fake=False, sizes=d.SIZES):
    assert not fake or part=="dev"
    rows=d.records(part)
    turns=d.public(part)
    pairs=d.siblings(rows)[0]
    observed=np.array([r.observed() if r.history else 0 for r in turns], dtype=int)
    values=stats.shallow(part)
    receipt={}
    rng=np.random.default_rng(9871)
    for b,arm,t,view in jobs(sizes):
        texts,slots,actual=ev.inputs(part,arm,view)
        assert len(turns)==len(slots)
        if fake:
            logits=rng.normal(size=(len(texts),24))
        else:
            logits,_,digest=ev.columns(b,part,arm,t,view)
            receipt[index(b,arm,t,view)]=cost=model.sample_cost(b,part,arm,t,view)
            assert cost["columns"]==digest
            assert cost["batch"]["actual"]["sequences"]==actual
            assert cost["batch"]["total"]["sequences"]==len(texts)
        for name in model.NAMES:
            if model.ARMNAME[name]!=arm:
                continue
            k=f"{b}/{name}/{view}"
            table=model.decide(name,logits,slots)
            assert table.shape==(len(turns),2) and np.all((table>=0)&(table<4))
            assert all(np.array_equal(table[i],table[j]) for i,j in pairs)
            z=table[np.arange(len(turns)),observed]
            if name in ("direct","base","checklist"):
                # Factual actions cannot depend on additional scalar calls.
                actual_row=[slot[t if len(slot)==2 else 0][0] for slot,t in zip(slots,observed,strict=True)]
                assert max(actual_row)<actual
                assert np.array_equal(z,np.argmax(logits[actual_row,:4],axis=1))
            if view=="no-history":
                ordinary=[slot[0][0] for slot in slots]
                assert np.array_equal(z,np.argmax(logits[ordinary,:4],axis=1))
            values.setdefault(k,[]).append(z)
    cards={k:np.asarray(v,dtype=int) for k,v in values.items()}
    assert len(cards)==len(p.surface.MODES)+len(sizes)*(
        len(model.NAMES)+2*(len(model.NAMES)-len(ev.FROZEN)))
    for k,v in cards.items():
        n=1 if "/" not in k or k.split("/")[1] in ev.FROZEN else len(d.TRIALS)
        assert v.shape==(n,len(rows)),(k,v.shape,n)
    return cards,receipt


def paired_sensitivity(rows, values, tests):
    """Extra displays condition on each training run and leave one run out."""
    y=np.array([r.outcome for r in rows])
    pairs=np.array(d.siblings(rows)[0],dtype=int).reshape(-1,2)
    assert len(pairs)
    sub=pairs[(y[pairs]==2).sum(1)==1]
    out={}
    for a,b in tests:
        def pass_both(name):
            return (values[name][:,sub]==y[sub][None]).all(axis=2).astype(float)
        gain=pass_both(a)-pass_both(b)
        assert gain.shape==(3,len(sub))
        if len(sub):
            v=gain.mean(axis=1)
            txt=dict(seed=v.tolist(), leave_one_out=((v.sum()-v)/2).tolist(),
                     sample_sd=float(v.std(ddof=1)), repaired=(gain>0).sum(1).tolist(),
                     broken=(gain<0).sum(1).tolist())
        else:
            txt=None
        out[a+" vs "+b]=dict(pairs=len(sub),delta=txt)
    return out


def compute(part,fake=False):
    p.check()
    meta,keep=stats.inventory(part)
    values,receipt=ballots(part,fake)
    rows=d.records(part)
    bootstrap=256 if fake else p.BOOT
    signs=250 if fake else p.SIGNS
    analysis=stats.analyze(rows,values,TESTS,n=bootstrap,flips=signs)
    assert len(analysis["contrasts"])==len(TESTS)==6
    aux=paired_sensitivity(rows,values,TESTS)
    for z in analysis["contrasts"]:
        roll=aux[z["a"]+" vs "+z["b"]]["delta"]
        if roll is not None:
            assert math.isclose(z["delta"]["ask"]["value"],np.mean(roll["seed"]),abs_tol=1.e-10)
    # Disjoint pages are descriptive only. Excluding a component never
    # splits a sibling pair. No rule rejects a test case on its label.
    clean=None
    if not keep.all() and keep.any():
        filtered=[r for r,k in zip(rows,keep) if k]
        if len({r.outcome for r in filtered})==4:
            clean=stats.analyze(filtered,{k:v[:,keep] for k,v in values.items()},n=bootstrap)
        else:
            clean={"counts":d.counts(filtered),"comment":"fewer than four represented classes"}
    summary=dict(registered=registry(),part=part,sanity=fake,metadata=meta,receipt=receipt,
                 signals={k:checksum(v.tolist()) for k,v in values.items()},
                 all=analysis,independent_pages=clean,seeds=aux)
    if not fake:
        commit(file(part),summary)
    print("count",len(values),len(receipt),analysis["summary"]["ask"],"replicated",analysis["replicated"])
    print("synthetic" if fake else part,checksum(summary))
    for rr in analysis["contrasts"]:
        print(rr["a"],rr["b"],rr["delta"]["ask"]["value"],rr["adjusted"])
    return summary


def check():
    assert len(set(jobs()))==len(list(jobs()))==76
    assert len(TESTS)==6
    assert not (d.ROOT/"scores"/"test").exists()
    x=compute("dev",True)
    assert x["all"]["summary"]["ask"]["n"]==91 and len(x["signals"])==92
    print("synthetic summary verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("check","dev","test"))
    args=parser.parse_args()
    if args.part=="check":
        check()
    else:
        compute(args.part)
