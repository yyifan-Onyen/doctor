"""Source-level follow-up inference after recording all predictions.

Group conditioning is used only in evaluation. Single policies yield one
decision per interview. Three frozen versions of older policies yield
three separate series of outcomes, averaged after scoring each source.
"""
from argparse import ArgumentParser
from collections import defaultdict
import numpy as np

from . import measure, probe_replay as legacy, probe_reference as readers
from . import seal, swap_state as st
from .engine import checksum,identity
from .record import public, grade
from .search import SEEDS

PRIMARY="resolve-structured"
BASE="full-certain"
SECONDARY=("fixed","calibrated-paired","renderings","resolve-vocabulary","resolve-cues-scalars",
            "expanded-diverse-320","expanded-random-320","expanded-cover-320",
            "expanded-spread-320","structured","lex-structured","unsigned-structured",
            "resolve-odd","resolve-full-structured","orig-paired","route-resolve-structured")
TESTS=(BASE,*SECONDARY)
STATS=("joint","full","hit","unsupported","post_unsupported","overask","early","flips_item","invariant")
STOP=("joint","full","unsupported")
HERE=st.ROOT/"results"
SIZES=(4,8)


def group(names):
    # Canonical triplet for legacy policies. Budget suffixes are not seeds.
    names=set(names)
    out={}
    for key in sorted(names):
        stem,_,value=key.rpartition("-")
        if value in set(map(str,SEEDS)):
            tags=[f"{stem}-{i}" for i in SEEDS]
            assert set(tags)<=names and stem not in names
            out[stem]=tags
        else:
            out[key]=[key]
    assert sum(map(len,out.values()))==len(names)
    return out


def effects(delta):
    result=measure.inference(delta)
    result["wins"]=int(np.sum(delta>1.e-9))
    result["losses"]=int(np.sum(delta<-1.e-9))
    assert result["wins"]+result["losses"]<=len(delta)
    return result


def paired(a,b,cols=STOP):
    assert a.keys()==b.keys()
    result={}
    for k in cols:
        z=a[k]-b[k]
        if k=="unsupported":
            result[k]=measure.inference(z,safety=True)
        else:
            result[k]=effects(z)
    return result


def signals(task,answers,posts):
    # Validate the first-decision scorer against the separate completer.
    outcome=measure.summarize(task,answers,posts)
    groups=outcome["groups"]
    assert [g["source"] for g in groups]==[r["source"] for r in task[::4]]
    x={k:np.array([g[k] for g in groups],dtype=float) for k in STATS}
    fast=np.array([grade(r,y)["hit"] for r,y in zip(task,answers,strict=True)]).reshape(-1,4)
    assert np.array_equal(x["joint"],fast.min(1))
    assert np.array_equal(x["hit"],fast.mean(1))
    assert all(np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in x.values())
    assert np.all(x["full"]<=x["joint"])
    return x


def collapse(series,cols):
    return {k:np.stack([series[t][k] for t in cols]).mean(0) for k in STATS}


def metrics(arr,kind):
    return dict(rates={k:float(z.mean()) for k,z in arr.items()},
                kinds={str(int(k)):dict(n=int((kind==k).sum()),joint=float(arr["joint"][kind==k].mean()),
                                   full=float(arr["full"][kind==k].mean()),
                                   unsupported=float(arr["unsupported"][kind==k].mean()))
                       for k in np.unique(kind)})


def issue(b,part):
    if part=="dev":
        controls={}
        posts=measure.cached(b,"dev","end")
        signature=identity(measure.column(b,"dev","end"))
    else:
        controls,posts,signature=legacy.retrieve(b)
    c,execution=readers.actions(b,part)
    assert not set(c)&set(controls)
    choices={k:[int(t) for t in z.actions] for k,z in c.items()}
    charges={k:dict(calls=float(z.calls.mean()),tokens=float(z.tokens.mean()),
                  max_calls=int(z.calls.max()),free=float((z.calls==0).mean()))
             for k,z in c.items()}
    choices.update(controls)
    return choices,charges,execution,posts,signature


def summarize(b,part):
    choices,charges,execution,posts,signature=issue(b,part)
    rows=st.corpus(part)
    source=[r["source"] for r in rows]
    assert len(set(source))==len(rows)//4
    assert all(len(set(source[i:i+4]))==1 for i in range(0,len(rows),4))
    kinds=np.asarray([d["kind"] for d in rows[::4]])
    assert all(len(set(public(r) for r in rows[j:j+4]))==4 for j in range(0,len(rows),4))
    score={k:signals(rows,a,posts) for k,a in choices.items()}
    if part=="reserve":
        assert len(kinds)==768 and not np.any(score["orig-blank"]["joint"])
    labels=group(choices)
    systems={k:collapse(score,cols) for k,cols in labels.items()}
    summary={}
    for k,v in systems.items():
        cols=labels[k]
        info=metrics(v,kinds)
        info.update(counts={name:float(np.mean([charges[col][name] for col in cols]))
                      for name in charges[cols[0]]} if cols[0] in charges else {},
                    seeds=[{key:float(z[key].mean()) for key in STOP} for z in [score[t] for t in cols]],
                    versions=cols)
        summary[k]=info
    assert len(labels[PRIMARY])==1 and len(labels[BASE])==3
    for k in (PRIMARY,*TESTS):
        assert k in summary or (part=="dev" and k.startswith("orig-"))
    diffs={k:paired(systems[PRIMARY],systems[k]) for k in TESTS if k in systems}
    for k in (BASE, PRIMARY,"resolve-vocabulary","resolve-cues-scalars","expanded-diverse-320"):
        print(b,part,k,*(round(100*summary[k]["rates"][n],3) for n in STOP),
              round(summary[k]["counts"]["calls"],3),flush=True)
    print(len(choices),"columns",len(labels),"systems",flush=True)
    return dict(part=part,size=b,pipeline=identity(__file__),categories=kinds.tolist(),
         episodes=len(kinds),sources=checksum(source),post=signature,execution=execution,
         summary=summary,deltas=diffs,choices=checksum(choices),
         arrays={k:{z:x.tolist() for z,x in v.items() if z in STOP} for k,v in systems.items()}),choices


def path(b,part):
    return HERE/f"all-{b}-{part}.json"


def run(b,part):
    rec,actions=summarize(b,part)
    if part=="reserve":
        from .probe_plan import verify
        rec["plan"]=verify()
    seal.commit(HERE/f"actions-{b}-{part}.json",actions)
    seal.commit(path(b,part),rec)
    print("summary",b,part,checksum(rec),flush=True)

def correction(data,keys):
    pairs=[(b,k) for b in SIZES for k in keys if k in data[b]["deltas"]]
    p=measure.holm([data[b]["deltas"][k]["joint"]["p"] for b,k in pairs])
    return {f"{b}/{k}":v for (b,k),v in zip(pairs,p,strict=True)}


def combined(part):
    info={b:seal.read(path(b,part)) for b in SIZES}
    for b,v in info.items():
        assert (v["size"],v["part"],v["pipeline"])==(b,part,identity(__file__))
        assert checksum(seal.read(HERE/f"actions-{b}-{part}.json"))==v["choices"]
        if part=="reserve":
            from .probe_plan import verify
            assert v["plan"]==verify()
    assert info[4]["sources"]==info[8]["sources"]
    primary=correction(info,(BASE,))
    secondary=correction(info,SECONDARY)
    assert len(primary)==2
    decisions={}
    for b,v in info.items():
        a=v["deltas"][BASE]
        decisions[str(b)]=bool(a["joint"]["delta"]>0 and primary[f"{b}/{BASE}"]<.05 and
                        a["full"]["delta"]>0 and a["unsupported"]["upper"]<=.01)
        print(part,b,"joint",a["joint"],"full",a["full"]["delta"],
              "unsupported U",a["unsupported"]["upper"],decisions[str(b)],flush=True)
    result=dict(primary=primary,subsidiary=secondary,
                 prereq=decisions,source={str(b):checksum(z) for b,z in info.items()})
    seal.commit(HERE/f"comparison-{part}.json",result)
    print(checksum(result))


def unit():
    assert group(["lite","paid-40","read-27","read-37","read-47"])=={
        "lite":["lite"],"paid-40":["paid-40"],"read":["read-27","read-37","read-47"]}
    n=33
    a=np.arange(n)%2
    p={k:a for k in STATS}
    z={k:np.zeros(n) for k in STATS}
    up=paired(p,z)
    assert up["joint"]["wins"]==n//2 and up["joint"]["losses"]==0
    same=paired(p,p)
    assert same["joint"]["p"]==1 and same["unsupported"]["upper"]>0
    test={"base":up,"close":same}
    data={b:{"deltas":test} for b in SIZES}
    result=correction(data,("base","close"))
    assert result["4/base"]==4*up["joint"]["p"]<.05 and result["8/close"]==1
    print("Grouping, null, directed differences, Holm and safety edge cases passed")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("part",choices=("unit","dev","reserve"))
    p.add_argument("--size",type=int,choices=SIZES)
    a=p.parse_args()
    if a.part=="unit": unit()
    elif a.size is not None: run(a.size,a.part)
    else: combined(a.part)
