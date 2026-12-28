"""Isolate collection coverage at the first matched SFT checkpoint.

This diagnostic compares two data collection policies. It cannot change
the primary rankings, the development-selected policy or the test panels.
"""

import argparse
import itertools
from statistics import mean

from drsi.coverage32 import HERE, STEPS, TRIALS, label, spec, verify
from .engine import RUN, WEIGHTS, cached, checksum, column, identity, weights
from .make import load
from .measure import compare, summarize
from .policy import menu
from .record import LETTERS, public
from .seal import attest, commit, finished, read


ARMS=("observed","enumerated")
METRICS=("joint","hit","full","unsupported","post_unsupported","flips_item","invariant")


def register():
    if not (HERE/"design.json").exists():
        assert not (RUN/"analysis"/"test").exists()
        assert not any((RUN/"columns").glob("*/test*/*.jsonl"))
        assert not any(HERE.glob("coverage32-*/collection.json"))
    commit(HERE/"design.json",spec())
    print("Locked supervision study",checksum(spec()))


def pairs():
    return itertools.product(ARMS,TRIALS)


def resolve(b,arm,t):
    assert arm in ARMS
    if arm=="enumerated":
        return WEIGHTS/label(b,t)
    return WEIGHTS/f"sft-{b}-{t}"/f"checkpoint-{STEPS}"


def location(b,part,arm,t):
    assert part in ("dev","test")
    return HERE/"eval"/part/str(b)/f"{arm}-{t}.json"


def configuration(path):
    cfg=read(path/"adapter_config.json")
    cfg["target_modules"]=sorted(cfg["target_modules"])
    return cfg


def validate(b):
    verify()
    record=dict(design=checksum(spec()),backbone=identity(attest(b)),arms={})
    for t in TRIALS:
        data=HERE/label(b,t)
        control=RUN/"adaptation"/f"sft-{b}-{t}"
        logs=read(data/"done.json")
        assert logs["collection"]==identity(data/"collection.json")
        assert logs["config"]==record["design"] and logs["steps"]==STEPS
        ref=read(control/"spec.json")
        assert ref["draws"]==32768 and ref["args"]["steps"]==128
        assert ref["args"]["micro"]=={4:8,8:4}[b] and ref["args"]["lr"]==3.e-5
        assert ref["args"]["seed"]==t and ref["args"]["b"]==b
        assert ref["data"]==spec()["source"]
        left,right=[resolve(b,a,t) for a in ARMS]
        assert configuration(left)==configuration(right)
        assert logs["observed"]==weights(left) and logs["weights"]==weights(right)
        assert weights(left)[0]!=weights(right)[0]
        record["arms"][str(t)]=dict(reference=identity(control/"spec.json"),new=identity(data/"done.json"))
    return record


def ready(b,part):
    record=validate(b)
    lock=HERE/f"weights-{b}.json"
    if part=="dev":
        commit(lock,record)
    if part=="test":
        assert finished(b)
        assert read(HERE/f"dev-{b}.json")==manifest(b,"dev")
    assert record==read(lock)


def manifest(b,part):
    return dict(weights=identity(HERE/f"weights-{b}.json"),part=part,size=b,
                outputs={f"{a}-{t}":identity(location(b,part,a,t)) for a,t in pairs()})


def certify(b,part):
    ready(b,part)
    commit(HERE/f"{part}-{b}.json",manifest(b,part))


def report(b,part):
    ready(b,part)
    assert manifest(b,part)==read(HERE/f"{part}-{b}.json")
    rows=load(part)
    digest=checksum([menu(public(r),"base") for r in rows])
    common=cached(b,part,"end")
    results={}
    costs={}
    steps={}
    for arm,t in pairs():
        rec=read(location(b,part,arm,t))
        assert rec["tag"]==dict(arm=arm,seed=t,prompts=digest,
                adapter=weights(resolve(b,arm,t)),part=part,b=b)
        ref=column(b,part,f"sft-{b}-{t}").with_suffix(".json")
        assert read(ref)["digest"]==digest
        assert len(rec["results"])==len(rows)
        decisions=[LETTERS.index(x["text"]) for x in rec["results"]]
        key=f"{arm}-{t}"
        results[key]=summarize(rows,decisions,common)
        costs[key]=dict(seconds=rec["seconds"],logical_tokens=sum(r["input"]+r["output"] for r in rec["results"]))
        logs=read(resolve(b,arm,t)/"trainer_state.json")
        assert logs["global_step"]==STEPS
        steps[key]=[z["loss"] for z in logs["log_history"] if "grad_norm" in z]
        assert len(steps[key])==STEPS
    tests={k:compare(results,"enumerated","observed",k,trials=TRIALS) for k in METRICS}
    scores={arm:{k:mean(results[f"{arm}-{t}"]["means"][k] for t in TRIALS) for k in METRICS} for arm in ARMS}
    commit(HERE/"summary"/f"{part}-{b}.json",dict(results=results,scores=scores,tests=tests,steps=steps,costs=costs))
    for k in METRICS:
        v=tests[k]
        print(part,b,k,*[round(100*r,3) for r in (scores["observed"][k],scores["enumerated"][k],
                                                 v["delta"],v["lo"],v["hi"],*v["deltas"])])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("register","dev","test","check"))
    p.add_argument("sizes",nargs="*",type=int)
    a=p.parse_args()
    if a.action=="register":
        register()
    else:
        for size in a.sizes or (4,8):
            if a.action=="check":
                print(size,checksum(validate(size)))
            else:
                report(size,a.action)
